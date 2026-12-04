//! ByteTrack-style multi-object tracker, one state per stream.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use camtensor_core::{Coords, Detection, Error, FrameMeta, Keypoint, Result};

use super::assign;
use super::kalman::{Kalman, KalmanConfig};
use super::stats::TrackerCounters;

/// Association algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Matching {
    /// Optimal assignment (Hungarian algorithm per connected component).
    #[default]
    Hungarian,
    /// Cheapest pairs first.
    Greedy,
}

/// Tracker parameters. Defaults follow ByteTrack, with times in seconds
/// instead of frames.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrackerConfig {
    /// Detections with `score >= high_thresh` take part in the first
    /// association and may start tracks.
    pub high_thresh: f32,
    /// Detections with `low_thresh <= score < high_thresh` can only extend
    /// existing tracks (second association); lower scores are ignored.
    pub low_thresh: f32,
    /// Minimum score of an unmatched detection to start a new track.
    pub new_track_thresh: f32,
    /// Maximum cost (`1 - IoU`, times the detection score with
    /// `fuse_score`) of the first association.
    pub match_thresh: f32,
    /// Maximum cost (`1 - IoU`) of the second (low-score) association.
    pub second_match_thresh: f32,
    /// Maximum cost of matching tentative tracks.
    pub tentative_match_thresh: f32,
    /// Weight the IoU with the detection score in the first association.
    pub fuse_score: bool,
    /// Consecutive matches before a track is confirmed (1: immediately).
    pub min_hits: u32,
    /// Seconds a confirmed track survives without detections (ByteTrack's
    /// 30-frame buffer at 30 fps).
    pub max_lost: f64,
    /// A time step larger than this (seconds) or going backwards resets the
    /// stream's tracks (reconnects, seeking).
    pub max_time_gap: f64,
    /// Only match detections of the same class.
    pub per_class: bool,
    /// Association algorithm.
    pub matching: Matching,
    /// Kalman filter noise.
    pub kalman: KalmanConfig,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            high_thresh: 0.5,
            low_thresh: 0.1,
            new_track_thresh: 0.6,
            match_thresh: 0.8,
            second_match_thresh: 0.5,
            tentative_match_thresh: 0.7,
            fuse_score: true,
            min_hits: 2,
            max_lost: 1.0,
            max_time_gap: 10.0,
            per_class: true,
            matching: Matching::Hungarian,
            kalman: KalmanConfig::default(),
        }
    }
}

impl TrackerConfig {
    /// Checks the parameters.
    pub fn validate(&self) -> Result<()> {
        let unit = |v: f32, n: &str| {
            if (0.0..=1.0).contains(&v) {
                Ok(())
            } else {
                Err(Error::config(format!("tracker: {n} must be in 0..=1")))
            }
        };
        unit(self.high_thresh, "high_thresh")?;
        unit(self.low_thresh, "low_thresh")?;
        unit(self.match_thresh, "match_thresh")?;
        unit(self.second_match_thresh, "second_match_thresh")?;
        unit(self.tentative_match_thresh, "tentative_match_thresh")?;
        if self.low_thresh > self.high_thresh {
            return Err(Error::config("tracker: low_thresh must be <= high_thresh"));
        }
        if !(self.max_lost >= 0.0 && self.max_time_gap > 0.0) {
            return Err(Error::config("tracker: max_lost must be >= 0 and max_time_gap > 0"));
        }
        if !(self.kalman.reference_fps > 0.0
            && self.kalman.std_position > 0.0
            && self.kalman.std_velocity > 0.0)
        {
            return Err(Error::config("tracker: kalman parameters must be > 0"));
        }
        Ok(())
    }
}

/// One detection given to [`Tracker::update`], in source pixels.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TrackDetection {
    /// Box `[x1, y1, x2, y2]`.
    pub bbox: [f32; 4],
    /// Detector confidence.
    pub score: f32,
    /// Class id (`None`: matches any class).
    pub class_id: Option<i64>,
    /// Keypoints (optional), carried through to the published metadata.
    pub keypoints: Vec<Keypoint>,
}

impl TrackDetection {
    /// A box with a score.
    pub fn new(bbox: [f32; 4], score: f32) -> Self {
        Self { bbox, score, ..Default::default() }
    }
}

/// Lifecycle state of a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrackState {
    /// Started, not yet matched `min_hits` times; not reported as an object.
    Tentative,
    /// Matched in the current update.
    Confirmed,
    /// Confirmed earlier, not matched now; predicted until `max_lost`.
    Lost,
    /// Ended (reported once in [`TrackUpdate::ended`]).
    Removed,
}

/// A track as reported by [`Tracker::update`] (source pixels).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Track {
    /// Track id, unique within the tracker (all streams).
    pub id: u64,
    /// Stream.
    pub stream_id: Arc<str>,
    /// Lifecycle state.
    pub state: TrackState,
    /// Filtered box `[x1, y1, x2, y2]` (Kalman state after this update).
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// Index of the matched detection in this update's input.
    pub det_index: Option<usize>,
    /// Score of the last matched detection.
    pub score: f32,
    /// Class id of the track.
    pub class_id: Option<i64>,
    /// Number of matched detections.
    pub hits: u32,
    /// `true` once the track has been confirmed.
    pub confirmed: bool,
    /// Time of the first detection (seconds, stream clock).
    pub start_time: f64,
    /// Time of the last matched detection.
    pub last_seen: f64,
    /// Velocity of the box centre in pixels per second.
    pub velocity: [f32; 2],
}

/// Result of one [`Tracker::update`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct TrackUpdate {
    /// Stream.
    pub stream_id: Arc<str>,
    /// Time of the update (seconds, stream clock).
    pub time: f64,
    /// Live tracks after the update (tentative, confirmed, lost).
    pub tracks: Vec<Track>,
    /// Per input detection: the id of the confirmed track it belongs to.
    pub det_track_ids: Vec<Option<u64>>,
    /// Tracks that ended in this update (state `Removed`), including
    /// tentative ones that were never confirmed (`confirmed == false`).
    pub ended: Vec<Track>,
    /// `true` when the stream clock jumped and the stream was reset.
    pub reset: bool,
}

impl TrackUpdate {
    /// Confirmed tracks matched in this update.
    pub fn confirmed(&self) -> impl Iterator<Item = &Track> {
        self.tracks.iter().filter(|t| t.state == TrackState::Confirmed)
    }

    /// The confirmed tracks as detections for [`crate::Engine::publish_with`]
    /// with `coords: Coords::Source` (filtered boxes, track ids, class ids).
    /// With `dets`, the matched detections' keypoints are attached too.
    pub fn to_detections(&self, dets: Option<&[TrackDetection]>) -> Vec<Detection> {
        self.confirmed()
            .map(|t| Detection {
                bbox: t.bbox,
                score: Some(t.score),
                class_id: t.class_id,
                track_id: Some(t.id as i64),
                keypoints: match (dets, t.det_index) {
                    (Some(d), Some(i)) => d.get(i).map(|d| d.keypoints.clone()).unwrap_or_default(),
                    _ => Vec::new(),
                },
                ..Default::default()
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
struct Live {
    kf: Kalman,
    t: Track,
}

#[derive(Debug, Default)]
struct StreamState {
    tracks: Vec<Live>,
    last_time: Option<f64>,
}

/// Multi-object tracker (ByteTrack-style): Kalman prediction of every
/// track to the frame time, association of high-score detections, then of
/// low-score detections with the remaining confirmed tracks, then of
/// tentative tracks; new tracks from unmatched high-score detections.
///
/// Every stream has its own tracks; ids are unique across streams. Boxes
/// are in source pixels (see [`Tracker::update_frame`] for tensor
/// coordinates).
///
/// ```
/// use camtensor::track::{TrackDetection, Tracker, TrackerConfig};
/// let mut tracker = Tracker::new(TrackerConfig { min_hits: 1, ..Default::default() })?;
/// let u = tracker.update("cam1", 0.0, &[TrackDetection::new([10.0, 10.0, 50.0, 90.0], 0.9)]);
/// let id = u.det_track_ids[0].unwrap();
/// let u = tracker.update("cam1", 0.04, &[TrackDetection::new([12.0, 10.0, 52.0, 90.0], 0.9)]);
/// assert_eq!(u.det_track_ids[0], Some(id));
/// # Ok::<(), camtensor::Error>(())
/// ```
#[derive(Debug)]
pub struct Tracker {
    cfg: TrackerConfig,
    streams: HashMap<Arc<str>, StreamState>,
    next_id: u64,
    counters: Arc<TrackerCounters>,
}

/// Intersection over union of two `[x1, y1, x2, y2]` boxes.
pub fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let area = |r: [f32; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
    let union = area(a) + area(b) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

impl Tracker {
    /// Creates a tracker.
    pub fn new(cfg: TrackerConfig) -> Result<Self> {
        cfg.validate()?;
        Ok(Self {
            cfg,
            streams: HashMap::new(),
            next_id: 1,
            counters: Arc::new(TrackerCounters::default()),
        })
    }

    /// Parameters.
    pub fn config(&self) -> &TrackerConfig {
        &self.cfg
    }

    /// Shared counters (see [`crate::Engine::register_tracker`]).
    pub fn counters(&self) -> &Arc<TrackerCounters> {
        &self.counters
    }

    /// Number of live tracks (all streams, tentative and lost included).
    pub fn active(&self) -> usize {
        self.streams.values().map(|s| s.tracks.len()).sum()
    }

    /// Updates the tracks of `stream` with the detections of the frame at
    /// `time` (seconds, any origin, per stream), in source pixels.
    pub fn update(&mut self, stream: &str, time: f64, dets: &[TrackDetection]) -> TrackUpdate {
        let started = Instant::now();
        let cfg = self.cfg;
        let key: Arc<str> = match self.streams.get_key_value(stream) {
            Some((k, _)) => k.clone(),
            None => Arc::from(stream),
        };
        let st = self.streams.entry(key.clone()).or_default();
        let mut ended = Vec::new();
        let mut reset = false;
        if let Some(last) = st.last_time {
            let dt = time - last;
            if !(dt >= 0.0 && dt <= cfg.max_time_gap) {
                for l in st.tracks.drain(..) {
                    ended.push(Track { state: TrackState::Removed, ..l.t });
                }
                reset = true;
            }
        }
        let dt = st.last_time.map_or(0.0, |l| (time - l).max(0.0));
        st.last_time = Some(time);

        for l in &mut st.tracks {
            if l.t.state != TrackState::Confirmed {
                l.kf.freeze_size();
            }
            l.kf.predict(dt, &cfg.kalman);
            l.t.det_index = None;
        }

        let valid = |d: &TrackDetection| {
            d.bbox.iter().all(|v| v.is_finite())
                && d.score.is_finite()
                && d.bbox[2] > d.bbox[0]
                && d.bbox[3] > d.bbox[1]
        };
        let high: Vec<usize> = (0..dets.len())
            .filter(|&i| valid(&dets[i]) && dets[i].score >= cfg.high_thresh)
            .collect();
        let low: Vec<usize> = (0..dets.len())
            .filter(|&i| {
                valid(&dets[i])
                    && dets[i].score >= cfg.low_thresh
                    && dets[i].score < cfg.high_thresh
            })
            .collect();
        let mut det_used = vec![false; dets.len()];

        let class_ok = |t: &Track, d: &TrackDetection| {
            !cfg.per_class
                || t.class_id.is_none()
                || d.class_id.is_none()
                || t.class_id == d.class_id
        };
        let associate = |tracks: &[Live], ti: &[usize], di: &[usize], fuse: bool, limit: f32| {
            let mut edges = Vec::new();
            for (r, &t) in ti.iter().enumerate() {
                let tb = tracks[t].kf.bbox();
                for (c, &d) in di.iter().enumerate() {
                    let det = &dets[d];
                    if !class_ok(&tracks[t].t, det) {
                        continue;
                    }
                    let o = iou(tb, det.bbox);
                    if o <= 0.0 {
                        continue;
                    }
                    let cost = if fuse { 1.0 - o * det.score } else { 1.0 - o };
                    if cost <= limit {
                        edges.push((r, c, cost as f64));
                    }
                }
            }
            let pairs = match cfg.matching {
                Matching::Hungarian => assign::hungarian(ti.len(), di.len(), &edges, limit as f64),
                Matching::Greedy => assign::greedy(ti.len(), di.len(), &edges),
            };
            pairs.into_iter().map(|(r, c)| (ti[r], di[c])).collect::<Vec<_>>()
        };
        let apply = |l: &mut Live, di: usize, time: f64| {
            let d = &dets[di];
            l.kf.update(d.bbox, &cfg.kalman);
            l.t.det_index = Some(di);
            l.t.score = d.score;
            l.t.hits += 1;
            l.t.last_seen = time;
            if l.t.class_id.is_none() {
                l.t.class_id = d.class_id;
            }
        };

        // 1. Confirmed and lost tracks vs high-score detections.
        let pool: Vec<usize> = (0..st.tracks.len())
            .filter(|&i| matches!(st.tracks[i].t.state, TrackState::Confirmed | TrackState::Lost))
            .collect();
        let m1 = associate(&st.tracks, &pool, &high, cfg.fuse_score, cfg.match_thresh);
        let mut track_matched = vec![false; st.tracks.len()];
        for &(t, d) in &m1 {
            apply(&mut st.tracks[t], d, time);
            st.tracks[t].t.state = TrackState::Confirmed;
            track_matched[t] = true;
            det_used[d] = true;
        }
        // 2. Remaining tracks that were tracked in the previous update vs
        //    low-score detections.
        let rest: Vec<usize> = pool
            .iter()
            .copied()
            .filter(|&t| !track_matched[t] && st.tracks[t].t.state == TrackState::Confirmed)
            .collect();
        let m2 = associate(&st.tracks, &rest, &low, false, cfg.second_match_thresh);
        for &(t, d) in &m2 {
            apply(&mut st.tracks[t], d, time);
            track_matched[t] = true;
            det_used[d] = true;
        }
        for &t in &pool {
            if !track_matched[t] {
                st.tracks[t].t.state = TrackState::Lost;
            }
        }
        // 3. Tentative tracks vs the remaining high-score detections.
        let tentative: Vec<usize> = (0..st.tracks.len())
            .filter(|&i| st.tracks[i].t.state == TrackState::Tentative)
            .collect();
        let high_left: Vec<usize> = high.iter().copied().filter(|&d| !det_used[d]).collect();
        let m3 = associate(
            &st.tracks,
            &tentative,
            &high_left,
            cfg.fuse_score,
            cfg.tentative_match_thresh,
        );
        for &(t, d) in &m3 {
            apply(&mut st.tracks[t], d, time);
            track_matched[t] = true;
            det_used[d] = true;
            if st.tracks[t].t.hits >= cfg.min_hits {
                st.tracks[t].t.state = TrackState::Confirmed;
                st.tracks[t].t.confirmed = true;
                self.counters.tracks_total.fetch_add(1, Ordering::Relaxed);
            }
        }
        // 4. Remove unmatched tentative tracks and expired lost tracks.
        let mut keep = Vec::with_capacity(st.tracks.len());
        for (i, l) in st.tracks.drain(..).enumerate() {
            let expired = match l.t.state {
                TrackState::Tentative => !track_matched[i],
                TrackState::Lost => time - l.t.last_seen > cfg.max_lost,
                _ => false,
            };
            if expired {
                ended.push(Track { state: TrackState::Removed, bbox: l.kf.bbox(), ..l.t });
            } else {
                keep.push(l);
            }
        }
        st.tracks = keep;
        // 5. New tracks.
        for &d in &high {
            if det_used[d] || dets[d].score < cfg.new_track_thresh {
                continue;
            }
            let det = &dets[d];
            let confirmed = cfg.min_hits <= 1;
            let id = self.next_id;
            self.next_id += 1;
            if confirmed {
                self.counters.tracks_total.fetch_add(1, Ordering::Relaxed);
            }
            st.tracks.push(Live {
                kf: Kalman::new(det.bbox, &cfg.kalman),
                t: Track {
                    id,
                    stream_id: key.clone(),
                    state: if confirmed { TrackState::Confirmed } else { TrackState::Tentative },
                    bbox: det.bbox,
                    det_index: Some(d),
                    score: det.score,
                    class_id: det.class_id,
                    hits: 1,
                    confirmed,
                    start_time: time,
                    last_seen: time,
                    velocity: [0.0, 0.0],
                },
            });
        }

        let mut det_track_ids = vec![None; dets.len()];
        let tracks: Vec<Track> = st
            .tracks
            .iter_mut()
            .map(|l| {
                l.t.bbox = l.kf.bbox();
                l.t.velocity = [l.kf.x[4] as f32, l.kf.x[5] as f32];
                if l.t.state == TrackState::Confirmed {
                    l.t.confirmed = true;
                    if let Some(d) = l.t.det_index {
                        det_track_ids[d] = Some(l.t.id);
                    }
                }
                l.t.clone()
            })
            .collect();
        self.counters.updates_total.fetch_add(1, Ordering::Relaxed);
        self.counters.detections_total.fetch_add(dets.len() as u64, Ordering::Relaxed);
        self.counters.active.store(self.active() as u64, Ordering::Relaxed);
        self.counters
            .update_ns_total
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        TrackUpdate { stream_id: key, time, tracks, det_track_ids, ended, reset }
    }

    /// Like [`Tracker::update`] for an item of a batch: detections are in
    /// `coords` (tensor pixels by default, converted with the frame's
    /// transform) and the time is the frame's presentation time.
    pub fn update_frame(
        &mut self,
        meta: &FrameMeta,
        dets: &[TrackDetection],
        coords: Coords,
    ) -> Result<TrackUpdate> {
        let dets = to_source(meta, dets, coords)?;
        Ok(self.update(&meta.stream_id, frame_time(meta), &dets))
    }

    /// Ends every track of `stream` (e.g. when it is removed) and forgets
    /// its state.
    pub fn remove_stream(&mut self, stream: &str) -> Vec<Track> {
        let ended = self
            .streams
            .remove(stream)
            .map(|s| {
                s.tracks.into_iter().map(|l| Track { state: TrackState::Removed, ..l.t }).collect()
            })
            .unwrap_or_default();
        self.counters.active.store(self.active() as u64, Ordering::Relaxed);
        ended
    }

    /// Ends every track of every stream (end of input).
    pub fn flush(&mut self) -> Vec<Track> {
        let ids: Vec<Arc<str>> = self.streams.keys().cloned().collect();
        ids.iter().flat_map(|s| self.remove_stream(s)).collect()
    }
}

/// Stream time of a frame in seconds (presentation time).
pub fn frame_time(meta: &FrameMeta) -> f64 {
    meta.pts as f64 / camtensor_core::time::PTS_CLOCK_HZ as f64
}

/// Converts detections from `coords` to source pixels of `meta`'s frame.
pub fn to_source(
    meta: &FrameMeta,
    dets: &[TrackDetection],
    coords: Coords,
) -> Result<Vec<TrackDetection>> {
    let (w, h) = (meta.src_width as f32, meta.src_height as f32);
    let map: Box<dyn Fn(f32, f32) -> (f32, f32)> = match coords {
        Coords::Source => return Ok(dets.to_vec()),
        Coords::Normalized => Box::new(move |x, y| (x * w, y * h)),
        Coords::Tensor => {
            let inv = meta
                .transform
                .invert()
                .ok_or_else(|| Error::config("tracker: the frame transform is not invertible"))?;
            Box::new(move |x, y| inv.apply(x, y))
        }
    };
    Ok(dets
        .iter()
        .map(|d| {
            let (x1, y1) = map(d.bbox[0], d.bbox[1]);
            let (x2, y2) = map(d.bbox[2], d.bbox[3]);
            TrackDetection {
                bbox: [x1.min(x2), y1.min(y2), x1.max(x2), y1.max(y2)],
                score: d.score,
                class_id: d.class_id,
                keypoints: d
                    .keypoints
                    .iter()
                    .map(|k| {
                        let (x, y) = map(k.x, k.y);
                        Keypoint { x, y, score: k.score }
                    })
                    .collect(),
            }
        })
        .collect())
}
