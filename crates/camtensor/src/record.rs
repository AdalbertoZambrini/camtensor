//! Event clip recording without re-encoding.
//!
//! * Every stream with recording enabled keeps a **pre-event buffer**: the
//!   compressed packets (refcounted [`Bytes`], never copied) of the last
//!   `pre` seconds, starting at a keyframe, bounded by time and bytes. It
//!   sees every packet, also those the motion gate never decodes.
//! * A trigger ([`crate::Engine::record_clip`], motion, metadata) starts a
//!   clip: the buffered packets from the last keyframe at or before
//!   `now - pre`, then the live packets until `post` seconds after the last
//!   trigger. Overlapping triggers extend the same clip.
//! * A writer thread per clip collects the samples and writes a faststart
//!   MP4 (`moov` before `mdat`) plus a JSON sidecar when the clip ends.
//!   A reconnect or a parameter change (resolution, codec settings) closes
//!   the current file and continues the clip in a new segment file.

use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Weak};
use std::time::Duration;

use bytes::Bytes;
use parking_lot::{Condvar, Mutex};
use serde::Serialize;

use camtensor_bitstream::mp4::{self, FileInfo, SampleEntry, SampleInfo, TrackInfo};
use camtensor_core::metadata::rfc3339;
use camtensor_core::time::{PTS_CLOCK_HZ, now_ns};
use camtensor_core::{Codec, EncodedPacket, Error, MetadataMessage, RecordConfig, Result};

/// A pts jump larger than this (either direction) is a discontinuity.
const MAX_PTS_JUMP: i64 = 10 * PTS_CLOCK_HZ;
/// Metadata messages kept in the pre-event buffer.
const MAX_META_BUFFER: usize = 4096;
/// A clip whose stream stopped delivering packets ends this long after its
/// deadline.
const EXPIRE_GRACE_NS: u64 = 2_000_000_000;
/// A clip ends at the latest this long after its wall-clock deadline.
const HARD_EXPIRE_NS: u64 = 30_000_000_000;

fn ticks(d: Duration) -> i64 {
    (d.as_secs_f64() * PTS_CLOCK_HZ as f64).round() as i64
}

// ------------------------------------------------------ pre-event buffer ---

/// A packet as kept by the recorder (no stream id, refcounted payload).
#[derive(Clone)]
pub(crate) struct RecPacket {
    pub(crate) data: Bytes,
    pub(crate) codec: Codec,
    pub(crate) pts: i64,
    pub(crate) keyframe: bool,
    pub(crate) loss: bool,
    pub(crate) recv_time_ns: u64,
    pub(crate) capture_time_ns: Option<u64>,
}

impl From<&EncodedPacket> for RecPacket {
    fn from(p: &EncodedPacket) -> Self {
        Self {
            data: p.data.clone(),
            codec: p.codec,
            pts: p.pts,
            keyframe: p.keyframe,
            loss: p.loss,
            recv_time_ns: p.recv_time_ns,
            capture_time_ns: p.capture_time_ns,
        }
    }
}

/// Ring of compressed packets: starts at a keyframe, holds at least `span`
/// ticks before the newest packet (whole GOPs, so up to one GOP more) and at
/// most `max_bytes` payload bytes.
pub(crate) struct PreBuffer {
    q: VecDeque<RecPacket>,
    /// Absolute index of `q[0]`.
    front: u64,
    /// Absolute indices of the keyframes in `q`.
    keys: VecDeque<u64>,
    bytes: usize,
    newest_pts: Option<i64>,
    span: i64,
    max_bytes: usize,
}

impl PreBuffer {
    pub(crate) fn new(span: Duration, max_bytes: u64) -> Self {
        Self {
            q: VecDeque::new(),
            front: 0,
            keys: VecDeque::new(),
            bytes: 0,
            newest_pts: None,
            span: ticks(span),
            max_bytes: usize::try_from(max_bytes).unwrap_or(usize::MAX),
        }
    }

    pub(crate) fn push(&mut self, p: RecPacket) {
        if self.q.is_empty() && !p.keyframe {
            return; // always start at a keyframe
        }
        if let Some(n) = self.newest_pts
            && (p.pts - n).abs() > MAX_PTS_JUMP
        {
            // Timestamp discontinuity: what we hold cannot be timed
            // against the new packets.
            self.clear();
            if !p.keyframe {
                return;
            }
        }
        self.newest_pts = Some(self.newest_pts.map_or(p.pts, |n| n.max(p.pts)));
        if p.keyframe {
            self.keys.push_back(self.front + self.q.len() as u64);
        }
        self.bytes += p.data.len();
        self.q.push_back(p);
        self.trim();
    }

    fn drop_first_gop(&mut self) -> bool {
        let Some(&next) = self.keys.get(1) else { return false };
        let n = (next - self.front) as usize;
        for p in self.q.drain(..n) {
            self.bytes -= p.data.len();
        }
        self.front = next;
        self.keys.pop_front();
        true
    }

    fn trim(&mut self) {
        let newest = self.newest_pts.unwrap_or(0);
        // Time: drop the oldest GOP while the next keyframe is old enough.
        while let Some(&k) = self.keys.get(1) {
            let kp = self.q[(k - self.front) as usize].pts;
            if newest - kp >= self.span && self.drop_first_gop() {
                continue;
            }
            break;
        }
        // Bytes: whole GOPs from the front; a single GOP larger than the cap
        // is dropped too (the buffer restarts at the next keyframe).
        while self.bytes > self.max_bytes {
            if !self.drop_first_gop() {
                self.clear();
                break;
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        self.front += self.q.len() as u64;
        self.q.clear();
        self.keys.clear();
        self.bytes = 0;
        self.newest_pts = None;
    }

    /// Packets from the last keyframe at or before `newest - pre` (or the
    /// oldest keyframe), in decode order.
    pub(crate) fn select(&self, pre: Duration) -> impl Iterator<Item = &RecPacket> {
        let target = self.newest_pts.unwrap_or(0) - ticks(pre);
        let start = self
            .keys
            .iter()
            .rev()
            .find(|&&k| self.q[(k - self.front) as usize].pts <= target)
            .or(self.keys.front())
            .map_or(self.q.len(), |&k| (k - self.front) as usize);
        self.q.range(start..)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) fn len(&self) -> usize {
        self.q.len()
    }

    /// Time covered, in seconds (oldest to newest pts).
    pub(crate) fn seconds(&self) -> f64 {
        match (self.q.front(), self.newest_pts) {
            (Some(f), Some(n)) => (n - f.pts).max(0) as f64 / PTS_CLOCK_HZ as f64,
            _ => 0.0,
        }
    }
}

// ------------------------------------------------------------ clip handle ---

/// Summary of a finished clip (also the core of its JSON sidecar).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ClipInfo {
    /// Clip name (file stem), unique in the clips directory.
    pub name: String,
    /// Stream id.
    pub stream: String,
    /// MP4 files, in order (more than one after a reconnect or a
    /// parameter change).
    pub files: Vec<PathBuf>,
    /// JSON sidecar.
    pub sidecar: PathBuf,
    /// Trigger reasons, in order (`api`, `motion`, `metadata:person`, ...).
    pub reasons: Vec<String>,
    /// Wall-clock time of the first frame (ns since the Unix epoch): the
    /// RTCP capture time when known, else the receive time.
    pub start_time_ns: Option<u64>,
    /// Total duration of the files in seconds.
    pub duration_s: f64,
    /// Frames written.
    pub frames: u64,
    /// Bytes written (MP4 files).
    pub bytes: u64,
    /// Why the clip ended: `completed`, `max_duration`, `max_bytes`,
    /// `expired` (the stream stopped delivering), `shutdown`.
    pub end_reason: String,
    /// Error that prevented writing (if any).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Default)]
struct ClipStatus {
    files: Vec<PathBuf>,
    done: Option<ClipInfo>,
}

pub(crate) struct ClipShared {
    name: String,
    stream: String,
    dir: PathBuf,
    status: Mutex<ClipStatus>,
    cv: Condvar,
}

/// A clip being recorded (returned by [`crate::Engine::record_clip`]).
///
/// The clip completes asynchronously: [`ClipHandle::wait`] blocks until its
/// files are written. Triggers that arrive while the clip is recording
/// extend it and return a handle to the same clip.
#[derive(Clone)]
pub struct ClipHandle {
    shared: Arc<ClipShared>,
}

impl std::fmt::Debug for ClipHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClipHandle")
            .field("name", &self.shared.name)
            .field("done", &self.is_done())
            .finish()
    }
}

impl ClipHandle {
    /// Clip name (file stem).
    pub fn name(&self) -> &str {
        &self.shared.name
    }

    /// Stream id.
    pub fn stream(&self) -> &str {
        &self.shared.stream
    }

    /// Path of the (first) MP4 file; it exists once the clip is done.
    pub fn path(&self) -> PathBuf {
        self.shared.dir.join(format!("{}.mp4", self.shared.name))
    }

    /// Path of the JSON sidecar; it exists once the clip is done.
    pub fn sidecar_path(&self) -> PathBuf {
        self.shared.dir.join(format!("{}.json", self.shared.name))
    }

    /// MP4 files written so far.
    pub fn files(&self) -> Vec<PathBuf> {
        self.shared.status.lock().files.clone()
    }

    /// `true` once every file of the clip is written.
    pub fn is_done(&self) -> bool {
        self.shared.status.lock().done.is_some()
    }

    /// The summary, once the clip is done.
    pub fn info(&self) -> Option<ClipInfo> {
        self.shared.status.lock().done.clone()
    }

    /// Waits until the clip is written (`None`: no timeout).
    pub fn wait(&self, timeout: Option<Duration>) -> Result<ClipInfo> {
        let deadline = timeout.and_then(|t| std::time::Instant::now().checked_add(t));
        let mut st = self.shared.status.lock();
        loop {
            if let Some(info) = &st.done {
                return match &info.error {
                    Some(e) if info.files.is_empty() => {
                        Err(Error::Io(std::io::Error::other(format!("clip {}: {e}", info.name))))
                    }
                    _ => Ok(info.clone()),
                };
            }
            match deadline {
                Some(d) => {
                    if self.shared.cv.wait_until(&mut st, d).timed_out() && st.done.is_none() {
                        return Err(Error::Timeout);
                    }
                }
                None => self.shared.cv.wait(&mut st),
            }
        }
    }
}

// --------------------------------------------------------------- recorder ---

enum Msg {
    Packet(RecPacket),
    Meta(Arc<str>),
    Trigger {
        reason: String,
        time_ns: u64,
    },
    /// The stream disconnected: close the current file.
    Gap(&'static str),
    Finish(&'static str),
}

struct ActiveClip {
    id: u64,
    shared: Arc<ClipShared>,
    tx: mpsc::Sender<Msg>,
    post: i64,
    /// Stream-clock deadline (pts), set by the first packet when unknown.
    end_pts: Option<i64>,
    /// `max_clip` limit, from the first packet (moved, not reset, by a
    /// timestamp discontinuity).
    limit_pts: Option<i64>,
    end_wall_ns: u64,
    /// Wall-clock `max_clip` limit (plus a grace period), whatever the
    /// packets' pts say.
    limit_wall_ns: u64,
    last_packet_ns: u64,
    bytes: u64,
}

impl ActiveClip {
    /// Why the clip must end at wall-clock time `now` (packets flowing or
    /// not): its pts lag far behind real time, or it reached `max_clip`.
    fn wall_clock_end(&self, now: u64) -> Option<&'static str> {
        if now > self.limit_wall_ns {
            Some("max_duration")
        } else if now > self.end_wall_ns.saturating_add(HARD_EXPIRE_NS) {
            Some("expired")
        } else {
            None
        }
    }
}

struct State {
    ring: Option<PreBuffer>,
    meta: VecDeque<(i64, Arc<str>)>,
    newest_pts: Option<i64>,
    codec: Option<Codec>,
    clip: Option<ActiveClip>,
    next_id: u64,
    writers: Vec<std::thread::JoinHandle<()>>,
}

/// Recording state of one stream (always present; inert unless a pre-event
/// buffer is configured or a clip is being recorded).
pub(crate) struct Recorder {
    stream: Arc<str>,
    dir: PathBuf,
    /// Effective settings (engine defaults merged with the stream's).
    cfg: RecordConfig,
    /// Pre-event buffer configured.
    buffered: bool,
    /// Buffer on or clip active: checked without locking on every packet.
    armed: AtomicBool,
    clips: AtomicU64,
    buffer_bytes: AtomicU64,
    buffer_packets: AtomicU64,
    buffer_ms: AtomicU64,
    state: Mutex<State>,
}

/// Recording counters of a stream (see [`crate::StreamStats`]).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RecorderStats {
    pub(crate) buffer_bytes: u64,
    pub(crate) buffer_packets: u64,
    pub(crate) buffer_seconds: f64,
    pub(crate) clips: u64,
    pub(crate) recording: bool,
}

impl Recorder {
    /// `cfg`: the stream's effective settings, `None` without a pre-event
    /// buffer (clips then start at the next keyframe); `defaults` supplies
    /// the directory and the clip limits in that case.
    pub(crate) fn new(
        stream: Arc<str>,
        cfg: Option<RecordConfig>,
        defaults: &RecordConfig,
    ) -> Self {
        let buffered = cfg.is_some();
        let cfg =
            cfg.unwrap_or_else(|| RecordConfig { pre: Default::default(), ..defaults.clone() });
        let ring = buffered.then(|| PreBuffer::new(cfg.pre.duration(), cfg.max_bytes.0));
        Self {
            stream,
            dir: PathBuf::from(&defaults.dir),
            buffered,
            armed: AtomicBool::new(buffered),
            clips: AtomicU64::new(0),
            buffer_bytes: AtomicU64::new(0),
            buffer_packets: AtomicU64::new(0),
            buffer_ms: AtomicU64::new(0),
            state: Mutex::new(State {
                ring,
                meta: VecDeque::new(),
                newest_pts: None,
                codec: None,
                clip: None,
                next_id: 0,
                writers: Vec::new(),
            }),
            cfg,
        }
    }

    pub(crate) fn motion_trigger(&self) -> bool {
        self.cfg.triggers.motion
    }

    pub(crate) fn stats(&self) -> RecorderStats {
        RecorderStats {
            buffer_bytes: self.buffer_bytes.load(Ordering::Relaxed),
            buffer_packets: self.buffer_packets.load(Ordering::Relaxed),
            buffer_seconds: self.buffer_ms.load(Ordering::Relaxed) as f64 / 1000.0,
            clips: self.clips.load(Ordering::Relaxed),
            recording: self.armed.load(Ordering::Relaxed) && self.state.lock().clip.is_some(),
        }
    }

    fn rearm(&self, st: &State) {
        self.armed.store(self.buffered || st.clip.is_some(), Ordering::Relaxed);
    }

    /// Called by the decode thread for every packet, before gating.
    pub(crate) fn push(&self, pkt: &EncodedPacket) {
        if !self.armed.load(Ordering::Relaxed) {
            return;
        }
        let now = now_ns();
        let mut st = self.state.lock();
        st.codec = Some(pkt.codec);
        let prev_pts = st.newest_pts;
        let jumped = prev_pts.is_some_and(|n| (pkt.pts - n).abs() > MAX_PTS_JUMP);
        st.newest_pts = Some(match st.newest_pts {
            Some(n) if !jumped => n.max(pkt.pts),
            _ => pkt.pts,
        });
        let rp = RecPacket::from(pkt);
        if let Some(ring) = st.ring.as_mut() {
            ring.push(rp.clone());
            self.buffer_bytes.store(ring.bytes() as u64, Ordering::Relaxed);
            self.buffer_packets.store(ring.len() as u64, Ordering::Relaxed);
            self.buffer_ms.store((ring.seconds() * 1000.0) as u64, Ordering::Relaxed);
        }
        let mut end: Option<&'static str> = None;
        if let Some(clip) = st.clip.as_mut() {
            if jumped && let Some(prev) = prev_pts {
                // Timestamp discontinuity (camera clock reset): keep the
                // remaining wall-clock time of the clip and the remaining
                // `max_clip` budget on the new timeline.
                let left = clip.end_wall_ns.saturating_sub(now);
                clip.end_pts = Some(pkt.pts + ticks(Duration::from_nanos(left)));
                clip.limit_pts = clip.limit_pts.map(|l| pkt.pts + l.saturating_sub(prev).max(0));
            }
            let end_pts = *clip.end_pts.get_or_insert(pkt.pts + clip.post);
            let limit =
                *clip.limit_pts.get_or_insert(pkt.pts + ticks(self.cfg.max_clip.duration()));
            if let Some(why) = clip.wall_clock_end(now) {
                end = Some(why);
            } else if pkt.pts >= end_pts {
                end = Some("completed");
            } else if pkt.pts >= limit {
                end = Some("max_duration");
            } else if clip.bytes + pkt.data.len() as u64 > self.cfg.max_clip_bytes.0 {
                end = Some("max_bytes");
            } else {
                clip.bytes += pkt.data.len() as u64;
                clip.last_packet_ns = now;
                if clip.tx.send(Msg::Packet(rp)).is_err() {
                    end = Some("writer_failed");
                }
            }
        }
        if let Some(reason) = end {
            self.finish(&mut st, reason);
        }
    }

    /// The stream disconnected: the buffer restarts with the next session;
    /// an active clip closes its file and continues in a new segment if the
    /// stream comes back before the clip's deadline.
    pub(crate) fn on_disconnect(&self) {
        if !self.armed.load(Ordering::Relaxed) {
            return;
        }
        let mut st = self.state.lock();
        if let Some(ring) = st.ring.as_mut() {
            ring.clear();
        }
        st.newest_pts = None;
        if let Some(clip) = st.clip.as_mut() {
            let _ = clip.tx.send(Msg::Gap("disconnected"));
            // pts continue after a reconnect (advanced by the time spent
            // reconnecting), so the pts deadline stays valid.
        }
    }

    /// Published metadata for this stream: buffered for the sidecar and
    /// checked against the class triggers.
    pub(crate) fn on_metadata(self: &Arc<Self>, msg: &MetadataMessage) {
        let t = &self.cfg.triggers;
        let hit = (!t.classes.is_empty())
            .then(|| {
                msg.objects.iter().find_map(|o| {
                    let class = o.label.clone().or_else(|| o.class_id.map(|c| c.to_string()))?;
                    let ok = t.classes.contains(&class) && o.score.is_none_or(|s| s >= t.min_score);
                    ok.then_some(class)
                })
            })
            .flatten();
        if let Some(class) = hit {
            let _ = self.trigger(None, None, &format!("metadata:{class}"));
        }
        if !self.armed.load(Ordering::Relaxed) {
            return;
        }
        let json: Arc<str> = Arc::from(msg.to_json());
        let mut st = self.state.lock();
        if self.buffered {
            let pre = ticks(self.cfg.pre.duration()) + 10 * PTS_CLOCK_HZ;
            st.meta.push_back((msg.pts, json.clone()));
            while st.meta.len() > MAX_META_BUFFER
                || st.meta.front().is_some_and(|(p, _)| msg.pts - p > pre)
            {
                st.meta.pop_front();
            }
        }
        if let Some(clip) = st.clip.as_ref() {
            let _ = clip.tx.send(Msg::Meta(json));
        }
    }

    /// Starts a clip, or extends the active one.
    pub(crate) fn trigger(
        self: &Arc<Self>,
        pre: Option<Duration>,
        post: Option<Duration>,
        reason: &str,
    ) -> Result<ClipHandle> {
        let reason = sanitize_reason(reason);
        let post = post.unwrap_or(self.cfg.post.duration());
        let max = self.cfg.max_clip.duration();
        let post = ticks(post.min(max));
        let now = now_ns();
        let mut st = self.state.lock();
        if st.codec == Some(Codec::RawVideo) {
            return Err(Error::unavailable(format!(
                "stream '{}': raw video (capture devices delivering decoded frames) cannot be \
                 recorded without encoding",
                self.stream
            )));
        }
        let newest = st.newest_pts;
        if let Some(clip) = st.clip.as_mut() {
            if let Some(n) = newest {
                let e = n + post;
                clip.end_pts = Some(clip.end_pts.map_or(e, |x| x.max(e)));
            }
            clip.end_wall_ns = clip.end_wall_ns.max(now + post as u64 * 1_000_000_000 / 90_000);
            let _ = clip.tx.send(Msg::Trigger { reason, time_ns: now });
            return Ok(ClipHandle { shared: clip.shared.clone() });
        }

        std::fs::create_dir_all(&self.dir).map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!("cannot create clips directory {}: {e}", self.dir.display()),
            ))
        })?;
        let name = unique_name(&self.dir, &self.stream, now);
        let shared = Arc::new(ClipShared {
            name: name.clone(),
            stream: self.stream.to_string(),
            dir: self.dir.clone(),
            status: Mutex::new(ClipStatus::default()),
            cv: Condvar::new(),
        });
        let (tx, rx) = mpsc::channel();
        let _ = tx.send(Msg::Trigger { reason, time_ns: now });
        // Pre-event packets and metadata.
        let pre = pre.unwrap_or(self.cfg.pre.duration());
        let mut first_pts = None;
        let mut pre_bytes = 0u64;
        if let Some(ring) = st.ring.as_ref() {
            for p in ring.select(pre) {
                first_pts.get_or_insert(p.pts);
                pre_bytes += p.data.len() as u64;
                let _ = tx.send(Msg::Packet(p.clone()));
            }
        }
        if let Some(fp) = first_pts {
            for (pts, m) in &st.meta {
                if *pts >= fp {
                    let _ = tx.send(Msg::Meta(m.clone()));
                }
            }
        }
        st.next_id += 1;
        let id = st.next_id;
        let weak = Arc::downgrade(self);
        let writer = Writer::new(shared.clone(), self.cfg.max_metadata, pre, post);
        let thread = std::thread::Builder::new()
            .name(format!("ct-rec-{}", self.stream))
            .spawn(move || writer.run(rx, weak, id))
            .map_err(Error::Io)?;
        st.writers.retain(|h| !h.is_finished());
        st.writers.push(thread);
        // The pre-event part counts against `max_clip`.
        let pre_ns = match (newest, first_pts) {
            (Some(n), Some(f)) => (n - f).max(0) as u64 * 1_000_000_000 / PTS_CLOCK_HZ as u64,
            _ => 0,
        };
        let max_ns = u64::try_from(max.as_nanos()).unwrap_or(u64::MAX);
        st.clip = Some(ActiveClip {
            id,
            shared: shared.clone(),
            tx,
            post,
            end_pts: newest.map(|n| n + post),
            limit_pts: first_pts.map(|f| f + ticks(max)),
            end_wall_ns: now + post as u64 * 1_000_000_000 / 90_000,
            limit_wall_ns: now
                .saturating_sub(pre_ns)
                .saturating_add(max_ns)
                .saturating_add(EXPIRE_GRACE_NS),
            last_packet_ns: now,
            bytes: pre_bytes,
        });
        self.clips.fetch_add(1, Ordering::Relaxed);
        self.rearm(&st);
        tracing::info!(stream = %self.stream, clip = %name, "recording clip");
        Ok(ClipHandle { shared })
    }

    fn finish(&self, st: &mut State, reason: &'static str) {
        if let Some(clip) = st.clip.take() {
            let _ = clip.tx.send(Msg::Finish(reason));
        }
        self.rearm(st);
    }

    /// Ends the clip `id` if its stream stopped delivering packets past the
    /// deadline, or on a wall-clock limit (checked periodically by the
    /// writer whether packets flow or not). Returns `true` when the clip is
    /// no longer active.
    fn expire(&self, id: u64) -> bool {
        let mut st = self.state.lock();
        let Some(clip) = st.clip.as_ref() else { return true };
        if clip.id != id {
            return true;
        }
        let now = now_ns();
        let stalled = now.saturating_sub(clip.last_packet_ns) > EXPIRE_GRACE_NS;
        let why = if stalled && now > clip.end_wall_ns.saturating_add(EXPIRE_GRACE_NS) {
            Some("expired")
        } else {
            // Packets keep coming but their pts lag far behind the wall
            // clock (a stream paced much slower than real time).
            clip.wall_clock_end(now)
        };
        if let Some(why) = why {
            self.finish(&mut st, why);
            return true;
        }
        false
    }

    /// Ends the active clip and waits for every writer (stream removed or
    /// engine shut down).
    pub(crate) fn shutdown(&self) {
        let writers = {
            let mut st = self.state.lock();
            self.finish(&mut st, "shutdown");
            if let Some(r) = st.ring.as_mut() {
                r.clear();
            }
            std::mem::take(&mut st.writers)
        };
        for w in writers {
            let _ = w.join();
        }
    }
}

fn sanitize_reason(r: &str) -> String {
    let r: String = r.chars().filter(|c| !c.is_control()).take(200).collect();
    if r.trim().is_empty() { "api".into() } else { r }
}

/// `cam1-20261201T100000040Z` (stream id made file-name safe), with a
/// numeric suffix if a clip of that name exists.
fn unique_name(dir: &Path, stream: &str, now: u64) -> String {
    let safe: String = stream
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let ts: String = rfc3339(now).chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let base = format!("{safe}-{ts}");
    let taken = |n: &str| {
        dir.join(format!("{n}.mp4")).exists()
            || dir.join(format!("{n}.json")).exists()
            || dir.join(format!("{n}.mp4.part")).exists()
    };
    if !taken(&base) {
        return base;
    }
    (2..).map(|i| format!("{base}-{i}")).find(|n| !taken(n)).expect("unbounded")
}

// ----------------------------------------------------------------- writer ---

struct Segment {
    file: PathBuf,
    entry: SampleEntry,
    width: u32,
    height: u32,
    codec: Codec,
    samples: Vec<RecPacket>,
    start_time_ns: u64,
    capture_clock: bool,
}

#[derive(Serialize)]
struct SegmentInfo {
    file: String,
    start_time: String,
    start_time_ns: u64,
    start_time_source: &'static str,
    first_pts: i64,
    duration_s: f64,
    frames: u64,
    bytes: u64,
    width: u32,
    height: u32,
    codec: String,
    end: &'static str,
}

#[derive(Serialize)]
struct TriggerInfo {
    reason: String,
    time: String,
    time_ns: u64,
}

struct Writer {
    shared: Arc<ClipShared>,
    max_metadata: usize,
    pre: Duration,
    post: i64,
    segment: Option<Segment>,
    segments: Vec<SegmentInfo>,
    triggers: Vec<TriggerInfo>,
    metadata: Vec<Arc<str>>,
    need_key: bool,
    last_pts: Option<i64>,
    skipped: u64,
    error: Option<String>,
}

impl Writer {
    fn new(shared: Arc<ClipShared>, max_metadata: usize, pre: Duration, post: i64) -> Self {
        Self {
            shared,
            max_metadata,
            pre,
            post,
            segment: None,
            segments: Vec::new(),
            triggers: Vec::new(),
            metadata: Vec::new(),
            need_key: true,
            last_pts: None,
            skipped: 0,
            error: None,
        }
    }

    fn run(mut self, rx: mpsc::Receiver<Msg>, recorder: Weak<Recorder>, id: u64) {
        // Deadlines are checked on this timer, also while messages flow.
        const TICK: Duration = Duration::from_millis(500);
        let mut next_check = std::time::Instant::now() + TICK;
        let end = loop {
            let now = std::time::Instant::now();
            if now >= next_check {
                next_check = now + TICK;
                match recorder.upgrade() {
                    // Expiry finishes the clip through the channel.
                    Some(r) => {
                        r.expire(id);
                    }
                    None => break "shutdown",
                }
            }
            match rx.recv_timeout(next_check.saturating_duration_since(now)) {
                Ok(Msg::Packet(p)) => self.packet(p),
                Ok(Msg::Meta(m)) => {
                    if self.metadata.len() < self.max_metadata {
                        self.metadata.push(m);
                    }
                }
                Ok(Msg::Trigger { reason, time_ns }) => {
                    self.triggers.push(TriggerInfo { reason, time: rfc3339(time_ns), time_ns })
                }
                Ok(Msg::Gap(why)) => {
                    self.close_segment(why);
                    self.need_key = true;
                    self.last_pts = None;
                }
                Ok(Msg::Finish(why)) => break why,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break "shutdown",
            }
        };
        self.close_segment("end");
        self.write_sidecar(end);
    }

    fn packet(&mut self, p: RecPacket) {
        if let Some(last) = self.last_pts
            && (p.pts - last).abs() > MAX_PTS_JUMP
        {
            self.close_segment("discontinuity");
            self.need_key = true;
        }
        self.last_pts = Some(p.pts);
        if p.loss && !p.keyframe {
            // Pictures after a loss reference missing data: skip to the
            // next keyframe (the file shows the last good frame meanwhile).
            self.need_key = true;
        }
        if p.keyframe {
            let entry = SampleEntry::from_annexb(p.codec, &p.data);
            // MJPEG has no parameter sets: compare the picture size instead.
            let same_jpeg_size = |s: &Segment| {
                s.codec != Codec::Mjpeg
                    || camtensor_bitstream::jpeg::FrameHeader::parse(&p.data)
                        .is_ok_and(|h| (h.width, h.height) == (s.width, s.height))
            };
            match (entry, self.segment.as_ref()) {
                (Ok(e), Some(s)) if e == s.entry && p.codec == s.codec && same_jpeg_size(s) => {}
                (Ok(e), _) => {
                    self.close_segment("parameters_changed");
                    let info = camtensor_bitstream::probe_params(p.codec, &p.data);
                    match info {
                        Ok(i) => self.open_segment(&p, e, i.width, i.height),
                        Err(err) => {
                            self.skipped += 1;
                            tracing::debug!(clip = %self.shared.name, "keyframe without usable parameters: {err}");
                            return;
                        }
                    }
                }
                // Keyframe without in-band parameter sets: keep the current
                // configuration if there is one.
                (Err(_), Some(_)) => {}
                (Err(err), None) => {
                    self.skipped += 1;
                    tracing::debug!(clip = %self.shared.name, "keyframe without parameter sets: {err}");
                    return;
                }
            }
            self.need_key = false;
        }
        if self.need_key {
            self.skipped += 1;
            return;
        }
        if let Some(s) = self.segment.as_mut() {
            s.samples.push(p);
        }
    }

    fn open_segment(&mut self, p: &RecPacket, entry: SampleEntry, width: u32, height: u32) {
        let n = self.segments.len() + 1;
        let stem =
            if n == 1 { self.shared.name.clone() } else { format!("{}-s{n}", self.shared.name) };
        self.segment = Some(Segment {
            file: self.shared.dir.join(format!("{stem}.mp4")),
            entry,
            width,
            height,
            codec: p.codec,
            samples: Vec::new(),
            start_time_ns: p.capture_time_ns.unwrap_or(p.recv_time_ns),
            capture_clock: p.capture_time_ns.is_some(),
        });
    }

    fn close_segment(&mut self, why: &'static str) {
        let Some(seg) = self.segment.take() else { return };
        if seg.samples.is_empty() {
            return;
        }
        match write_segment(&seg, &self.shared, self.triggers.first().map(|t| t.reason.as_str())) {
            Ok((bytes, duration_s)) => {
                self.shared.status.lock().files.push(seg.file.clone());
                self.segments.push(SegmentInfo {
                    file: seg
                        .file
                        .file_name()
                        .map(|f| f.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    start_time: rfc3339(seg.start_time_ns),
                    start_time_ns: seg.start_time_ns,
                    start_time_source: if seg.capture_clock { "capture" } else { "receive" },
                    first_pts: seg.samples[0].pts,
                    duration_s,
                    frames: seg.samples.len() as u64,
                    bytes,
                    width: seg.width,
                    height: seg.height,
                    codec: seg.codec.to_string(),
                    end: why,
                });
            }
            Err(e) => {
                tracing::warn!(clip = %self.shared.name, "cannot write {}: {e}", seg.file.display());
                self.error = Some(e.to_string());
            }
        }
    }

    fn write_sidecar(&mut self, end: &'static str) {
        let files: Vec<PathBuf> = self.shared.status.lock().files.clone();
        let sidecar = self.shared.dir.join(format!("{}.json", self.shared.name));
        let first = self.segments.first();
        let info = ClipInfo {
            name: self.shared.name.clone(),
            stream: self.shared.stream.clone(),
            files: files.clone(),
            sidecar: sidecar.clone(),
            reasons: self.triggers.iter().map(|t| t.reason.clone()).collect(),
            start_time_ns: first.map(|s| s.start_time_ns),
            duration_s: self.segments.iter().map(|s| s.duration_s).sum(),
            frames: self.segments.iter().map(|s| s.frames).sum(),
            bytes: self.segments.iter().map(|s| s.bytes).sum(),
            end_reason: end.to_string(),
            error: self.error.clone().or_else(|| {
                self.segments.is_empty().then(|| "no keyframe received during the clip".to_string())
            }),
        };
        let metadata: Vec<serde_json::Value> =
            self.metadata.iter().filter_map(|m| serde_json::from_str(m).ok()).collect();
        let doc = serde_json::json!({
            "v": 1,
            "name": info.name,
            "stream": info.stream,
            "reason": info.reasons.first(),
            "triggers": self.triggers,
            "start_time": first.map(|s| s.start_time.clone()),
            "start_time_ns": info.start_time_ns,
            "start_time_source": first.map(|s| s.start_time_source),
            "duration_s": info.duration_s,
            "frames": info.frames,
            "bytes": info.bytes,
            "pre_s": self.pre.as_secs_f64(),
            "post_s": self.post as f64 / PTS_CLOCK_HZ as f64,
            "end_reason": end,
            "segments": self.segments,
            "skipped_packets": self.skipped,
            "error": info.error,
            "metadata": metadata,
        });
        if let Err(e) = write_atomic(&sidecar, |w| {
            serde_json::to_writer_pretty(&mut *w, &doc).map_err(std::io::Error::other)?;
            w.write_all(b"\n")
        }) {
            tracing::warn!(clip = %self.shared.name, "cannot write sidecar: {e}");
        }
        tracing::info!(clip = %info.name, files = info.files.len(), frames = info.frames,
            duration_s = info.duration_s, end, "clip written");
        let mut st = self.shared.status.lock();
        st.done = Some(info);
        self.shared.cv.notify_all();
    }
}

/// Writes `path` through `path.part` and a rename, so readers never see a
/// partial file.
fn write_atomic(
    path: &Path,
    f: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut part = path.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let res = (|| {
        let mut w = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&part)?);
        f(&mut w)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()
    })();
    match res {
        Ok(()) => std::fs::rename(&part, path),
        Err(e) => {
            let _ = std::fs::remove_file(&part);
            Err(e)
        }
    }
}

/// Writes one MP4 file; returns `(bytes, duration in seconds)`.
fn write_segment(
    seg: &Segment,
    clip: &ClipShared,
    reason: Option<&str>,
) -> std::io::Result<(u64, f64)> {
    let codec = seg.codec;
    let samples: Vec<SampleInfo> = seg
        .samples
        .iter()
        .map(|p| SampleInfo {
            size: mp4::sample_size(codec, &p.data) as u32,
            pts: p.pts,
            keyframe: p.keyframe,
        })
        .collect();
    let mut tags = vec![
        ("com.apple.quicktime.creationdate".to_string(), rfc3339(seg.start_time_ns)),
        ("camtensor.stream".to_string(), clip.stream.clone()),
        ("camtensor.clip".to_string(), clip.name.clone()),
        ("camtensor.start_time_ns".to_string(), seg.start_time_ns.to_string()),
        (
            "camtensor.start_time_source".to_string(),
            if seg.capture_clock { "capture" } else { "receive" }.to_string(),
        ),
    ];
    if let Some(r) = reason {
        tags.push(("camtensor.reason".to_string(), r.to_string()));
    }
    let info = FileInfo { creation_time_ns: Some(seg.start_time_ns), tags, last_duration: None };
    let track = TrackInfo { entry: seg.entry.clone(), width: seg.width, height: seg.height };
    let header = mp4::faststart_header(&track, &samples, &info).map_err(std::io::Error::other)?;
    let duration =
        mp4::Timing::from_pts(&samples.iter().map(|s| s.pts).collect::<Vec<_>>(), None).duration;
    let mut total = header.len() as u64;
    write_atomic(&seg.file, |w| {
        w.write_all(&header)?;
        for p in &seg.samples {
            match codec {
                Codec::H264 | Codec::H265 => {
                    for nal in mp4::sample_nals(codec, &p.data) {
                        w.write_all(&(nal.len() as u32).to_be_bytes())?;
                        w.write_all(nal)?;
                    }
                }
                _ => w.write_all(&p.data)?,
            }
        }
        Ok(())
    })?;
    total += samples.iter().map(|s| u64::from(s.size)).sum::<u64>();
    Ok((total, duration as f64 / PTS_CLOCK_HZ as f64))
}

// -------------------------------------------------------------- clip files ---

/// A file in the clips directory (see [`crate::Engine::list_clips`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClipFile {
    /// File name (`cam1-20261201T100000040Z.mp4`).
    pub name: String,
    /// Size in bytes.
    pub bytes: u64,
    /// Last modification (ns since the Unix epoch).
    pub modified_ns: u64,
}

/// Lists the finished clip files (`.mp4`, `.json`) in `dir`, newest first.
pub(crate) fn list_clips(dir: &Path) -> Result<Vec<ClipFile>> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(Error::Io(e)),
    };
    let mut out = Vec::new();
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if valid_clip_file_name(&name).is_err() {
            continue;
        }
        let Ok(md) = e.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        let modified_ns = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64);
        out.push(ClipFile { name, bytes: md.len(), modified_ns });
    }
    out.sort_by(|a, b| b.modified_ns.cmp(&a.modified_ns).then(a.name.cmp(&b.name)));
    Ok(out)
}

/// Accepts only plain clip file names: `[A-Za-z0-9][A-Za-z0-9._-]*` ending
/// in `.mp4` or `.json`, no `..`, at most 255 bytes.
pub(crate) fn valid_clip_file_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 255
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        && !name.contains("..")
        && (name.ends_with(".mp4") || name.ends_with(".json"));
    if ok { Ok(()) } else { Err(Error::config(format!("invalid clip file name {name:?}"))) }
}

/// Resolves a clip file name inside `dir`; refuses anything that is not a
/// plain clip file name or that resolves outside `dir` (symbolic links).
pub(crate) fn clip_file_path(dir: &Path, name: &str) -> Result<PathBuf> {
    valid_clip_file_name(name)?;
    let not_found = || Error::NotFound(format!("clip file '{name}'"));
    let root = dir.canonicalize().map_err(|_| not_found())?;
    let path = root.join(name).canonicalize().map_err(|_| not_found())?;
    if !path.starts_with(&root) || !path.is_file() {
        return Err(not_found());
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(pts_frames: i64, key: bool, size: usize) -> RecPacket {
        RecPacket {
            data: Bytes::from(vec![0u8; size]),
            codec: Codec::H264,
            pts: pts_frames * 3600,
            keyframe: key,
            loss: false,
            recv_time_ns: 0,
            capture_time_ns: None,
        }
    }

    #[test]
    fn prebuffer_starts_at_keyframe_and_trims_by_time() {
        // 25 fps, GOP of 25 frames (1 s), 3 s span.
        let mut b = PreBuffer::new(Duration::from_secs(3), u64::MAX);
        b.push(pkt(0, false, 10)); // no keyframe yet: dropped
        assert_eq!(b.len(), 0);
        for i in 1..=250 {
            b.push(pkt(i, i % 25 == 0, 10));
        }
        // Newest pts = frame 250; the oldest kept keyframe is the last one
        // at or before 250 - 75 = 175.
        assert!(b.q.front().unwrap().keyframe);
        assert_eq!(b.q.front().unwrap().pts, 175 * 3600);
        assert!(b.seconds() >= 3.0 && b.seconds() < 4.0);
        assert_eq!(b.bytes(), b.len() * 10);
        // Selection: last keyframe at or before newest - pre.
        let first = |pre: u64| b.select(Duration::from_millis(pre)).next().unwrap().pts / 3600;
        assert_eq!(first(0), 250);
        assert_eq!(first(1000), 225);
        assert_eq!(first(2000), 200);
        assert_eq!(first(60_000), 175, "never older than what is buffered");
        assert_eq!(b.select(Duration::from_secs(1)).count(), 26);
    }

    #[test]
    fn prebuffer_bytes_bound_and_shared_payloads() {
        let mut b = PreBuffer::new(Duration::from_secs(3600), 1000);
        for i in 0..100 {
            b.push(pkt(i, i % 10 == 0, 30)); // 300 bytes per GOP
        }
        assert!(b.bytes() <= 1000);
        assert!(b.q.front().unwrap().keyframe);
        assert_eq!(b.q.front().unwrap().pts / 3600 % 10, 0);
        // A single GOP over the cap empties the buffer until the next keyframe.
        let mut b = PreBuffer::new(Duration::from_secs(3600), 100);
        b.push(pkt(0, true, 60));
        b.push(pkt(1, false, 60));
        assert_eq!(b.len(), 0);
        b.push(pkt(2, false, 10));
        assert_eq!(b.len(), 0);
        b.push(pkt(3, true, 10));
        assert_eq!(b.len(), 1);
        // Payloads are shared, not copied.
        let data = Bytes::from(vec![1u8; 64]);
        let mut b = PreBuffer::new(Duration::from_secs(1), u64::MAX);
        b.push(RecPacket { data: data.clone(), ..pkt(0, true, 0) });
        assert_eq!(b.q[0].data.as_ptr(), data.as_ptr());
    }

    /// Cost of `Recorder::push` per packet (run with `--release --ignored
    /// --nocapture`): 1080p25 with a 2 s GOP and a 10 s buffer.
    #[test]
    #[ignore = "measurement"]
    fn push_cost() {
        let cfg = RecordConfig { pre: camtensor_core::Seconds(10.0), ..Default::default() };
        let r = Recorder::new("bench".into(), Some(cfg.clone()), &cfg);
        let payload = Bytes::from(vec![0u8; 6000]);
        let key = Bytes::from(vec![0u8; 60_000]);
        let n = 250_000u64;
        let id: Arc<str> = "bench".into();
        let packets: Vec<EncodedPacket> = (0..n)
            .map(|i| {
                let keyframe = i % 50 == 0;
                EncodedPacket {
                    stream_id: id.clone(),
                    codec: Codec::H264,
                    data: if keyframe { key.clone() } else { payload.clone() },
                    pts: i as i64 * 3600,
                    keyframe,
                    seq: i,
                    recv_time_ns: 0,
                    capture_time_ns: None,
                    rtp_timestamp: None,
                    loss: false,
                }
            })
            .collect();
        let t = std::time::Instant::now();
        for p in &packets {
            r.push(p);
        }
        let per = t.elapsed().as_nanos() as f64 / n as f64;
        let st = r.stats();
        eprintln!(
            "push: {per:.0} ns/packet; buffer {} packets, {:.1} s",
            st.buffer_packets, st.buffer_seconds
        );
        assert!(st.buffer_seconds >= 10.0 && st.buffer_seconds <= 12.0);
    }

    fn enc(pts: i64, key: bool) -> EncodedPacket {
        EncodedPacket {
            stream_id: "t".into(),
            codec: Codec::H264,
            data: Bytes::from_static(&[0u8; 16]),
            pts,
            keyframe: key,
            seq: 0,
            recv_time_ns: 0,
            capture_time_ns: None,
            rtp_timestamp: None,
            loss: false,
        }
    }

    /// A recorder without pre-event buffer writing to a fresh directory.
    fn recorder(tag: &str, max_clip: f64) -> (Arc<Recorder>, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ct-rec-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let defaults = RecordConfig {
            dir: dir.display().to_string(),
            max_clip: camtensor_core::Seconds(max_clip),
            ..Default::default()
        };
        (Arc::new(Recorder::new("t".into(), None, &defaults)), dir)
    }

    fn end_reason(h: &ClipHandle) -> String {
        let _ = h.wait(Some(Duration::from_secs(10)));
        h.info().expect("clip done").end_reason
    }

    #[test]
    fn wall_clock_limits_apply_while_packets_flow() {
        // Packets keep coming (pts far behind real time): the hard expiry
        // and the wall-clock max_clip end the clip at the next packet, not
        // only when the stream goes quiet.
        for (field, want) in [("end_wall", "expired"), ("limit_wall", "max_duration")] {
            let (r, dir) = recorder(field, 300.0);
            r.push(&enc(0, true));
            let h = r.trigger(None, None, "test").unwrap();
            r.push(&enc(1, false));
            {
                let mut st = r.state.lock();
                let clip = st.clip.as_mut().unwrap();
                match field {
                    "end_wall" => clip.end_wall_ns = 1,
                    _ => clip.limit_wall_ns = 1,
                }
            }
            r.push(&enc(2, false));
            assert!(r.state.lock().clip.is_none(), "{field}: still recording");
            assert_eq!(end_reason(&h), want);
            r.shutdown();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn pts_jump_keeps_the_max_clip_budget() {
        let (r, dir) = recorder("jump", 10.0);
        r.push(&enc(0, true));
        let h = r.trigger(None, None, "test").unwrap();
        let s = PTS_CLOCK_HZ;
        r.push(&enc(0, true)); // limit: 10 s
        r.push(&enc(4 * s, false)); // 6 s left
        let base = 1_000_000 * s;
        r.push(&enc(base, true)); // camera clock reset
        assert_eq!(r.state.lock().clip.as_ref().unwrap().limit_pts, Some(base + 6 * s));
        r.push(&enc(base + 5 * s, false));
        assert!(r.state.lock().clip.is_some());
        r.push(&enc(base + 6 * s, false));
        assert!(r.state.lock().clip.is_none(), "max_clip exceeded across the jump");
        assert_eq!(end_reason(&h), "max_duration");
        r.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prebuffer_discontinuity_restarts() {
        let mut b = PreBuffer::new(Duration::from_secs(5), u64::MAX);
        for i in 0..50 {
            b.push(pkt(i, i % 25 == 0, 10));
        }
        b.push(pkt(100_000, false, 10)); // jump forward: cleared, waits for a key
        assert_eq!(b.len(), 0);
        b.push(pkt(100_001, true, 10));
        assert_eq!(b.len(), 1);
    }

    #[test]
    fn clip_names_are_safe() {
        assert!(valid_clip_file_name("cam1-20261201T100000040Z.mp4").is_ok());
        assert!(valid_clip_file_name("cam1-20261201T100000040Z-s2.mp4").is_ok());
        assert!(valid_clip_file_name("a.json").is_ok());
        for bad in [
            "../x.mp4",
            "..\\x.mp4",
            "/etc/passwd",
            "C:\\x.mp4",
            "x/../../y.mp4",
            ".hidden.mp4",
            "x.mp4.part",
            "x.txt",
            "",
            "x..mp4",
            "%2e%2e%2fx.mp4",
            "x.mp4\0",
            "a b.mp4",
        ] {
            assert!(valid_clip_file_name(bad).is_err(), "{bad:?} accepted");
        }
        let dir = std::env::temp_dir().join(format!("ct-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let n = unique_name(&dir, "site/cam 1", 1_796_119_200_040_000_000);
        assert_eq!(n, "site_cam_1-20261201T100000040Z");
        std::fs::write(dir.join(format!("{n}.mp4")), b"x").unwrap();
        assert_eq!(unique_name(&dir, "site/cam 1", 1_796_119_200_040_000_000), format!("{n}-2"));
        assert!(clip_file_path(&dir, &format!("{n}.mp4")).is_ok());
        assert!(matches!(clip_file_path(&dir, "missing.mp4"), Err(Error::NotFound(_))));
        assert_eq!(list_clips(&dir).unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
