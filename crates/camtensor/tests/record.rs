//! Event clip recording end to end: MediaMTX + FFmpeg publishers → engine
//! → MP4 clips, verified with ffprobe and by decoding them again through a
//! `file:` source.
//!
//! Skipped (with a message) when MediaMTX or FFmpeg are not available.

#[path = "../../camtensor-ingest/tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use camtensor::core::{ByteSize, Seconds};
use camtensor::{
    Backpressure, ClipInfo, DType, Device, Engine, EngineConfig, GatingConfig, GatingMode, Layout,
    OutputConfig, PlaybackConfig, RecordConfig, StreamConfig, StreamRecordConfig, TensorSpec,
};

/// MediaMTX ports and the CPU are shared: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn ffmpeg_dir() {
    if std::env::var_os("CAMTENSOR_FFMPEG_DIR").is_none() {
        let dev = r"D:\github\portfolio\.devdeps\ffmpeg-n8.1-latest-win64-lgpl-shared-8.1\bin";
        if Path::new(dev).is_dir() {
            // SAFETY: set at test start before the engine reads it.
            unsafe { std::env::set_var("CAMTENSOR_FFMPEG_DIR", dev) };
        }
    }
}

fn ffprobe_exe(ffmpeg: &Path) -> PathBuf {
    let name = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };
    ffmpeg.with_file_name(name)
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ct-record-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn out() -> OutputConfig {
    OutputConfig {
        tensor: TensorSpec {
            width: 64,
            height: 64,
            dtype: DType::U8,
            layout: Layout::Nhwc,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// `ffprobe -count_frames` summary of a file.
#[derive(Debug)]
struct Probe {
    codec: String,
    width: u64,
    height: u64,
    frames: u64,
    duration: f64,
    tags: serde_json::Value,
}

fn ffprobe(exe: &Path, file: &Path) -> Probe {
    let o = Command::new(exe)
        .args(["-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json"])
        .arg(file)
        .output()
        .expect("run ffprobe");
    assert!(o.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&o.stderr));
    assert!(o.stderr.is_empty(), "ffprobe complained: {}", String::from_utf8_lossy(&o.stderr));
    let v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    let s = &v["streams"][0];
    let num = |x: &serde_json::Value| x.as_str().and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
    Probe {
        codec: s["codec_name"].as_str().unwrap_or_default().to_string(),
        width: s["width"].as_u64().unwrap_or(0),
        height: s["height"].as_u64().unwrap_or(0),
        frames: num(&s["nb_read_frames"]) as u64,
        duration: num(&v["format"]["duration"]),
        tags: v["format"]["tags"].clone(),
    }
}

/// `(picture type, presentation time)` of every decoded frame, in output
/// order.
fn frames(exe: &Path, file: &Path) -> Vec<(String, f64)> {
    let o = Command::new(exe)
        .args(["-v", "error", "-show_entries", "frame=pict_type,pts_time", "-of", "csv=p=0"])
        .arg(file)
        .output()
        .expect("run ffprobe");
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| {
            let mut it = l.split(',');
            let t: f64 = it.next()?.parse().ok()?;
            Some((it.next()?.trim().to_string(), t))
        })
        .collect()
}

/// Decodes a clip with camtensor's own `file:` source; returns the number
/// of frames delivered.
fn decode_with_camtensor(file: &Path) -> u64 {
    let mut cfg = EngineConfig { device: Device::Cpu, ..Default::default() };
    cfg.outputs.insert("o".into(), OutputConfig { backpressure: Backpressure::Block, ..out() });
    let mut s = StreamConfig::new("check", format!("file:{}", file.display()), &["o"]);
    s.playback = PlaybackConfig { realtime: false, looped: false };
    cfg.streams.push(s);
    let e = Engine::new(cfg).unwrap();
    let mut n = 0u64;
    let mut last = Instant::now();
    while last.elapsed() < Duration::from_secs(3) {
        if let Ok(b) = e.recv("o", Some(Duration::from_millis(100))) {
            last = Instant::now();
            n += b.items().iter().filter(|i| i.valid).count() as u64;
        }
    }
    let st = e.stats();
    assert_eq!(st.streams[0].decode_errors, 0, "{:?}", st.streams[0].last_error);
    e.shutdown();
    n
}

fn engine_with(dir: &Path, streams: Vec<StreamConfig>) -> Engine {
    let mut cfg = EngineConfig { device: Device::Cpu, ..Default::default() };
    cfg.outputs.insert("o".into(), out());
    cfg.record = Some(RecordConfig {
        dir: dir.display().to_string(),
        pre: Seconds(2.0),
        post: Seconds(3.0),
        max_bytes: ByteSize(32 << 20),
        ..Default::default()
    });
    cfg.streams = streams;
    Engine::new(cfg).unwrap()
}

fn wait_buffered(e: &Engine, id: &str, seconds: f64) {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let st = e.stats().streams.into_iter().find(|s| s.id == id).unwrap();
        if st.record_buffer_seconds >= seconds {
            return;
        }
        assert!(Instant::now() < deadline, "pre-event buffer never filled: {st:?}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Checks one recorded clip: ffprobe, sidecar and a camtensor decode.
fn verify(ffprobe_exe: &Path, info: &ClipInfo, codec: &str, expect_s: f64, gop_s: f64) -> Probe {
    assert_eq!(info.files.len(), 1, "{info:?}");
    let p = ffprobe(ffprobe_exe, &info.files[0]);
    eprintln!("{}: {p:?}", info.name);
    assert_eq!(p.codec, codec);
    assert_eq!((p.width, p.height), (1280, 720));
    // Duration: pre (rounded back to a keyframe, so up to one GOP more) + post.
    assert!(
        p.duration >= expect_s - 0.3 && p.duration <= expect_s + gop_s + 0.3,
        "duration {} not within [{expect_s}, {expect_s} + 1 GOP]",
        p.duration
    );
    let fps = p.frames as f64 / p.duration;
    assert!((fps - 25.0).abs() < 1.5, "{} frames over {} s", p.frames, p.duration);
    assert_eq!(p.frames, info.frames, "ffprobe and recorder disagree");
    assert!((p.duration - info.duration_s).abs() < 0.05);
    // Capture-time metadata in the file and in the sidecar.
    assert_eq!(p.tags["camtensor.stream"], info.stream.as_str());
    assert!(p.tags["com.apple.quicktime.creationdate"].as_str().unwrap().ends_with('Z'));
    assert!(p.tags["creation_time"].is_string());
    let side: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&info.sidecar).unwrap()).unwrap();
    assert_eq!(side["stream"], info.stream.as_str());
    assert_eq!(side["frames"], info.frames);
    assert!(side["start_time_ns"].as_u64().unwrap() > 1_700_000_000_000_000_000);
    assert_eq!(side["segments"][0]["codec"], if codec == "hevc" { "h265" } else { codec });
    // camtensor decodes its own clip completely.
    let n = decode_with_camtensor(&info.files[0]);
    assert_eq!(n, p.frames, "camtensor decoded {n} of {} frames", p.frames);
    p
}

#[test]
fn records_h264_h265_and_b_frames_from_mediamtx() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some((mtx_exe, ffmpeg)) = common::tools("record") else { return };
    ffmpeg_dir();
    let probe = ffprobe_exe(&ffmpeg);
    if !probe.is_file() {
        eprintln!("skipping record: ffprobe not found next to ffmpeg");
        return;
    }
    let dir = tmpdir("codecs");
    let mtx = common::MediaMtx::start(&mtx_exe, 19310);
    let _p1 = common::publish(&ffmpeg, &mtx.url("h264"), "1280x720", common::H264);
    let _p2 = common::publish(&ffmpeg, &mtx.url("h265"), "1280x720", common::H265);
    // B-frames: x264 without zerolatency, two B-frames, 1 s GOP.
    let bframes: &[&str] =
        &["-c:v", "libx264", "-preset", "veryfast", "-bf", "2", "-g", "25", "-pix_fmt", "yuv420p"];
    let _p3 = common::publish(&ffmpeg, &mtx.url("bframes"), "1280x720", bframes);
    for p in ["h264", "h265", "bframes"] {
        mtx.wait_ready(p, Duration::from_secs(15));
    }
    let mut streams = Vec::new();
    for p in ["h264", "h265", "bframes"] {
        let mut s = StreamConfig::new(p, mtx.url(p), &["o"]);
        // The H.265 stream only decodes keyframes: clips must still hold
        // every packet.
        if p == "h265" {
            s.gating = GatingConfig { mode: GatingMode::Keyframes, ..Default::default() };
        }
        streams.push(s);
    }
    let e = engine_with(&dir, streams);
    for p in ["h264", "h265", "bframes"] {
        wait_buffered(&e, p, 2.5);
    }
    let clips: Vec<_> = ["h264", "h265", "bframes"]
        .iter()
        .map(|p| e.record_clip(p, Some(Duration::from_secs(2)), None, "test").unwrap())
        .collect();
    // Overlapping trigger: same clip, extended by one second.
    std::thread::sleep(Duration::from_secs(1));
    let again = e.record_clip("h264", None, Some(Duration::from_secs(3)), "again").unwrap();
    assert_eq!(again.name(), clips[0].name());
    let infos: Vec<ClipInfo> =
        clips.iter().map(|c| c.wait(Some(Duration::from_secs(30))).unwrap()).collect();
    let st = e.stats();
    let h265 = st.streams.iter().find(|s| s.id == "h265").unwrap();
    assert!(h265.skipped_packets > 0, "gating skipped nothing: {h265:?}");
    e.shutdown();

    assert_eq!(infos[0].reasons, vec!["test", "again"]);
    verify(&probe, &infos[0], "h264", 6.0, 1.0);
    let p = verify(&probe, &infos[1], "hevc", 5.0, 1.0);
    assert_eq!(p.tags["camtensor.reason"], "test");
    verify(&probe, &infos[2], "h264", 5.0, 1.0);
    // B-frames: presentation starts at 0 and advances one frame at a time
    // although packets arrive in decode order.
    let f = frames(&probe, &infos[2].files[0]);
    assert!(f.iter().any(|(t, _)| t == "B"), "no B-frames: {f:?}");
    assert_eq!(f[0], ("I".to_string(), 0.0));
    for w in f.windows(2) {
        assert!((w[1].1 - w[0].1 - 0.04).abs() < 1e-3, "pts not monotonic: {w:?}");
    }
    // Listing and file resolution.
    let names: Vec<String> = e.list_clips().unwrap().into_iter().map(|c| c.name).collect();
    for i in &infos {
        assert!(names.contains(&format!("{}.mp4", i.name)), "{names:?}");
        assert!(names.contains(&format!("{}.json", i.name)), "{names:?}");
    }
    assert!(e.clip_file("../Cargo.toml").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn reconnect_and_resolution_change_start_new_segments() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some((mtx_exe, ffmpeg)) = common::tools("record") else { return };
    ffmpeg_dir();
    let probe = ffprobe_exe(&ffmpeg);
    if !probe.is_file() {
        return;
    }
    let dir = tmpdir("segments");
    let mtx = common::MediaMtx::start(&mtx_exe, 19320);
    let mut publisher = common::publish(&ffmpeg, &mtx.url("cam"), "1280x720", common::H264);
    mtx.wait_ready("cam", Duration::from_secs(15));
    let mut s = StreamConfig::new("cam", mtx.url("cam"), &["o"]);
    s.max_reconnect_ms = 500;
    s.record = Some(StreamRecordConfig { pre: Some(Seconds(1.0)), ..Default::default() });
    let e = engine_with(&dir, vec![s]);
    wait_buffered(&e, "cam", 1.0);
    let clip = e.record_clip("cam", None, Some(Duration::from_secs(20)), "reconnect").unwrap();
    std::thread::sleep(Duration::from_secs(2));
    // The camera goes away and comes back at another resolution.
    publisher.kill();
    std::thread::sleep(Duration::from_millis(500));
    let _p = common::publish(&ffmpeg, &mtx.url("cam"), "640x360", common::H264);
    let info = clip.wait(Some(Duration::from_secs(60))).unwrap();
    e.shutdown();
    eprintln!("{info:?}");
    assert_eq!(info.files.len(), 2, "{info:?}");
    let a = ffprobe(&probe, &info.files[0]);
    let b = ffprobe(&probe, &info.files[1]);
    assert_eq!((a.width, a.height), (1280, 720));
    assert_eq!((b.width, b.height), (640, 360));
    assert!(a.frames > 25 && b.frames > 25, "{a:?} {b:?}");
    let side: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&info.sidecar).unwrap()).unwrap();
    assert_eq!(side["segments"].as_array().unwrap().len(), 2);
    assert_eq!(side["segments"][0]["end"], "disconnected");
    assert_eq!(decode_with_camtensor(&info.files[1]), b.frames);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn mjpeg_clips_and_metadata_triggers() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some((mtx_exe, ffmpeg)) = common::tools("record") else { return };
    ffmpeg_dir();
    let probe = ffprobe_exe(&ffmpeg);
    if !probe.is_file() {
        return;
    }
    let dir = tmpdir("mjpeg");
    let mtx = common::MediaMtx::start(&mtx_exe, 19330);
    let _p = common::publish(&ffmpeg, &mtx.url("mj"), "640x360", common::MJPEG);
    mtx.wait_ready("mj", Duration::from_secs(15));
    let mut s = StreamConfig::new("mj", mtx.url("mj"), &["o"]);
    s.record = Some(StreamRecordConfig {
        post: Some(Seconds(2.0)),
        triggers: Some(camtensor::RecordTriggers {
            classes: vec!["person".into()],
            min_score: 0.5,
            ..Default::default()
        }),
        ..Default::default()
    });
    let e = engine_with(&dir, vec![s]);
    wait_buffered(&e, "mj", 1.5);
    // A frame of the stream, then results for it.
    let b = e.recv("o", Some(Duration::from_secs(10))).unwrap();
    let meta = b.items()[0].meta.clone();
    drop(b);
    let low = camtensor::Detection::new([1.0, 1.0, 10.0, 10.0], 0.2, "person");
    e.publish(&meta, &[low]).unwrap();
    assert_eq!(e.stats().streams[0].clips, 0, "score below min_score must not trigger");
    let car = camtensor::Detection::new([1.0, 1.0, 10.0, 10.0], 0.9, "car");
    e.publish(&meta, &[car]).unwrap();
    assert_eq!(e.stats().streams[0].clips, 0, "other classes must not trigger");
    let person = camtensor::Detection::new([1.0, 1.0, 10.0, 10.0], 0.9, "person");
    e.publish(&meta, &[person]).unwrap();
    assert_eq!(e.stats().streams[0].clips, 1);
    // The clip is the one the trigger started.
    let clip = e.record_clip("mj", None, None, "manual").unwrap();
    let info = clip.wait(Some(Duration::from_secs(30))).unwrap();
    e.shutdown();
    assert_eq!(info.reasons, vec!["metadata:person", "manual"]);
    let p = ffprobe(&probe, &info.files[0]);
    assert_eq!((p.codec.as_str(), p.width, p.height), ("mjpeg", 640, 360));
    assert_eq!(p.frames, info.frames);
    assert!(p.duration > 2.5, "{p:?}");
    let side: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&info.sidecar).unwrap()).unwrap();
    let md = side["metadata"].as_array().unwrap();
    assert!(
        md.iter().any(|m| m["objects"][0]["class"] == "person"),
        "published metadata missing from the sidecar: {md:?}"
    );
    assert_eq!(decode_with_camtensor(&info.files[0]), p.frames);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn motion_trigger_starts_a_clip() {
    let _g = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let Some((mtx_exe, ffmpeg)) = common::tools("record") else { return };
    ffmpeg_dir();
    let dir = tmpdir("motion");
    let mtx = common::MediaMtx::start(&mtx_exe, 19340);
    let _p = common::publish(&ffmpeg, &mtx.url("cam"), "640x360", common::H264);
    mtx.wait_ready("cam", Duration::from_secs(15));
    let mut s = StreamConfig::new("cam", mtx.url("cam"), &["o"]);
    s.gating = GatingConfig { mode: GatingMode::Auto, warmup_frames: 25, ..Default::default() };
    s.record = Some(StreamRecordConfig {
        post: Some(Seconds(1.0)),
        triggers: Some(camtensor::RecordTriggers { motion: true, ..Default::default() }),
        ..Default::default()
    });
    let e = engine_with(&dir, vec![s]);
    // Wait for the gate to settle, then simulate activity (an activation
    // is what the gate reports when packet sizes jump).
    let deadline = Instant::now() + Duration::from_secs(20);
    while e.stats().streams[0].gate != "idle" && e.stats().streams[0].clips == 0 {
        assert!(Instant::now() < deadline, "gate never idle: {:?}", e.stats().streams[0]);
        std::thread::sleep(Duration::from_millis(100));
    }
    e.force_active("cam", Duration::from_millis(500)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let sidecar = loop {
        let found = e.list_clips().unwrap().into_iter().find(|c| c.name.ends_with(".json"));
        if let Some(f) = found {
            break dir.join(f.name);
        }
        assert!(Instant::now() < deadline, "no motion clip: {:?}", e.stats().streams[0]);
        std::thread::sleep(Duration::from_millis(200));
    };
    e.shutdown();
    let side: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    assert_eq!(side["reason"], "motion");
    assert!(side["frames"].as_u64().unwrap() > 25, "{side}");
    let _ = std::fs::remove_dir_all(&dir);
}
