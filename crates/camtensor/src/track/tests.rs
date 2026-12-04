//! Tracker tests on synthetic data (CPU only).

use std::sync::Arc;

use camtensor_core::{Affine2, Coords, EngineConfig, FrameMeta};

use super::*;
use crate::Engine;

fn det(cx: f32, cy: f32, w: f32, h: f32, score: f32) -> TrackDetection {
    TrackDetection::new([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], score)
}

fn tracker(cfg: TrackerConfig) -> Tracker {
    Tracker::new(cfg).unwrap()
}

#[test]
fn straight_line_keeps_one_id() {
    let mut t = tracker(TrackerConfig::default());
    let mut ids = Vec::new();
    for f in 0..60 {
        let time = f as f64 / 30.0;
        let u = t.update("cam", time, &[det(100.0 + 200.0 * time as f32, 200.0, 60.0, 120.0, 0.9)]);
        if f == 0 {
            // Tentative on the first frame (min_hits = 2): no id yet.
            assert_eq!(u.det_track_ids, vec![None]);
            assert_eq!(u.tracks[0].state, TrackState::Tentative);
        } else {
            ids.push(u.det_track_ids[0].unwrap());
        }
    }
    assert!(ids.iter().all(|&i| i == ids[0]));
    let last = t.update("cam", 2.0, &[]);
    let tr = &last.tracks[0];
    assert_eq!(tr.state, TrackState::Lost);
    assert!((tr.velocity[0] - 200.0).abs() < 15.0, "{:?}", tr.velocity);
    assert_eq!(t.counters().snapshot().tracks_total, 1);
}

#[test]
fn crossing_objects_keep_their_ids() {
    for matching in [Matching::Hungarian, Matching::Greedy] {
        let mut t = tracker(TrackerConfig { matching, ..Default::default() });
        let (mut id_a, mut id_b) = (None, None);
        for f in 0..90 {
            let time = f as f64 / 30.0;
            // A moves right, B moves left; they overlap around t = 1.5 s.
            let xa = 100.0 + 200.0 * time as f32;
            let xb = 700.0 - 200.0 * time as f32;
            let dets = [det(xa, 300.0, 60.0, 140.0, 0.9), det(xb, 310.0, 60.0, 140.0, 0.85)];
            let u = t.update("cam", time, &dets);
            if f >= 1 {
                let (a, b) = (u.det_track_ids[0], u.det_track_ids[1]);
                if f == 1 {
                    id_a = a;
                    id_b = b;
                }
                // During the overlap one detection may be swallowed, but no
                // detection may take the other object's id.
                assert!(a != id_b || a.is_none(), "frame {f} {matching:?}: swap");
                assert!(b != id_a || b.is_none(), "frame {f} {matching:?}: swap");
            }
        }
        let u = t.update("cam", 3.0, &[det(700.0, 300.0, 60.0, 140.0, 0.9)]);
        assert_eq!(u.det_track_ids[0], id_a, "{matching:?}");
    }
}

#[test]
fn occlusion_is_bridged_and_long_gaps_end_tracks() {
    let mut t = tracker(TrackerConfig::default());
    let pos = |time: f64| det(100.0 + 150.0 * time as f32, 200.0, 50.0, 100.0, 0.9);
    let mut id = None;
    for f in 0..30 {
        let u = t.update("cam", f as f64 / 30.0, &[pos(f as f64 / 30.0)]);
        id = u.det_track_ids[0].or(id);
    }
    // Hidden for 0.6 s: the track is lost, predicted, then re-acquired.
    for f in 30..48 {
        let u = t.update("cam", f as f64 / 30.0, &[]);
        assert_eq!(u.tracks[0].state, TrackState::Lost);
    }
    let u = t.update("cam", 1.6, &[pos(1.6)]);
    assert_eq!(u.det_track_ids[0], id);
    assert_eq!(u.tracks[0].state, TrackState::Confirmed);
    // Hidden for longer than max_lost (1 s): ended, then a new id.
    let mut ended = Vec::new();
    for f in 49..90 {
        ended.extend(t.update("cam", f as f64 / 30.0, &[]).ended);
    }
    assert_eq!(ended.len(), 1);
    assert_eq!(Some(ended[0].id), id);
    assert_eq!(ended[0].state, TrackState::Removed);
    assert!(ended[0].confirmed);
    t.update("cam", 3.0, &[pos(3.0)]);
    let u = t.update("cam", 3.033, &[pos(3.033)]);
    assert!(u.det_track_ids[0].is_some() && u.det_track_ids[0] != id);
}

#[test]
fn irregular_frame_intervals_use_timestamps() {
    // 0.5 s at 30 fps, then keyframes only (motion gating) every second:
    // the object moves 120 px between updates, more than its width, so only
    // a time-based prediction keeps the IoU high.
    let mut t = tracker(TrackerConfig { max_lost: 1.5, ..Default::default() });
    let pos = |time: f64| det(100.0 + 120.0 * time as f32, 200.0, 80.0, 160.0, 0.9);
    let mut times: Vec<f64> = (0..15).map(|f| f as f64 / 30.0).collect();
    times.extend([1.5, 2.5, 3.5, 3.533, 4.5]);
    let mut ids = Vec::new();
    for &time in &times {
        let u = t.update("cam", time, &[pos(time)]);
        ids.extend(u.det_track_ids[0]);
    }
    assert_eq!(ids.len(), times.len() - 1);
    assert!(ids.iter().all(|&i| i == ids[0]), "{ids:?}");
}

#[test]
fn low_score_detections_only_extend_tracks() {
    let mut t = tracker(TrackerConfig::default());
    let mut id = None;
    for f in 0..10 {
        id = t.update("cam", f as f64 * 0.04, &[det(200.0, 200.0, 50.0, 100.0, 0.9)]).det_track_ids
            [0];
    }
    // Partially occluded: score 0.3, still the same track (second stage).
    let u = t.update("cam", 0.4, &[det(201.0, 200.0, 50.0, 100.0, 0.3)]);
    assert_eq!(u.det_track_ids[0], id);
    // A lone low-score detection never starts a track.
    let mut t = tracker(TrackerConfig::default());
    for f in 0..10 {
        let u = t.update("cam", f as f64 * 0.04, &[det(200.0, 200.0, 50.0, 100.0, 0.3)]);
        assert!(u.tracks.is_empty() && u.det_track_ids[0].is_none());
    }
    // Below new_track_thresh (but above high_thresh): no new track either.
    let u = t.update("cam", 1.0, &[det(200.0, 200.0, 50.0, 100.0, 0.55)]);
    assert!(u.tracks.is_empty());
}

#[test]
fn streams_classes_and_resets() {
    let mut t = tracker(TrackerConfig { min_hits: 1, ..Default::default() });
    let a = t.update("a", 0.0, &[det(100.0, 100.0, 40.0, 40.0, 0.9)]);
    let b = t.update("b", 50.0, &[det(100.0, 100.0, 40.0, 40.0, 0.9)]);
    assert_ne!(a.det_track_ids[0], b.det_track_ids[0]);
    // Stream b's clock does not affect stream a.
    let a2 = t.update("a", 0.04, &[det(101.0, 100.0, 40.0, 40.0, 0.9)]);
    assert_eq!(a2.det_track_ids[0], a.det_track_ids[0]);
    assert!(!a2.reset);
    // A class change starts another track.
    let mut d = det(102.0, 100.0, 40.0, 40.0, 0.9);
    d.class_id = Some(1);
    let mut t2 = tracker(TrackerConfig { min_hits: 1, ..Default::default() });
    let mut d0 = det(100.0, 100.0, 40.0, 40.0, 0.9);
    d0.class_id = Some(0);
    let x = t2.update("a", 0.0, &[d0]);
    let y = t2.update("a", 0.04, std::slice::from_ref(&d));
    assert_ne!(x.det_track_ids[0], y.det_track_ids[0]);
    // The clock going backwards (file loop, reconnect) resets the stream.
    let r = t.update("a", 0.0, &[det(101.0, 100.0, 40.0, 40.0, 0.9)]);
    assert!(r.reset);
    assert_eq!(r.ended.len(), 1);
    assert_ne!(r.det_track_ids[0], a.det_track_ids[0]);
    // Flush ends everything.
    let ended = t.flush();
    assert_eq!(ended.len(), 2);
    assert_eq!(t.active(), 0);
}

#[test]
fn update_frame_converts_tensor_coordinates() {
    let mut t = tracker(TrackerConfig { min_hits: 1, ..Default::default() });
    // 1920x1080 letterboxed into 640x640: scale 1/3, offset y 140.
    let meta =
        meta_for("cam", 0, 1920, 1080, Affine2([1.0 / 3.0, 0.0, 0.0, 0.0, 1.0 / 3.0, 140.0]));
    let u = t
        .update_frame(
            &meta,
            &[TrackDetection::new([100.0, 240.0, 200.0, 340.0], 0.9)],
            Coords::Tensor,
        )
        .unwrap();
    let b = u.tracks[0].bbox;
    assert!((b[0] - 300.0).abs() < 1e-3 && (b[1] - 300.0).abs() < 1e-3, "{b:?}");
    assert!((b[2] - 600.0).abs() < 1e-3 && (b[3] - 600.0).abs() < 1e-3, "{b:?}");
    let d = u.to_detections(None);
    assert_eq!(d[0].track_id, Some(u.tracks[0].id as i64));
}

#[test]
fn config_validation() {
    assert!(Tracker::new(TrackerConfig { low_thresh: 0.9, ..Default::default() }).is_err());
    assert!(Tracker::new(TrackerConfig { match_thresh: 2.0, ..Default::default() }).is_err());
}

#[test]
fn engine_stats_report_registered_trackers() {
    let e = Engine::new(EngineConfig::from_yaml("device: cpu").unwrap()).unwrap();
    let t = tracker(TrackerConfig::default());
    e.register_tracker("objects", t.counters());
    assert!(e.stats().trackers.contains_key("objects"));
    assert!(
        e.stats().to_prometheus().contains("camtensor_tracker_tracks_active{tracker=\"objects\"}")
    );
    drop(t);
    assert!(e.stats().trackers.is_empty());
}

fn meta_for(stream: &str, seq: u64, w: u32, h: u32, transform: Affine2) -> FrameMeta {
    FrameMeta {
        stream_id: Arc::from(stream),
        seq,
        pts: (seq as i64) * 3000,
        keyframe: false,
        src_width: w,
        src_height: h,
        transform,
        capture_time_ns: None,
        rtp_timestamp: None,
        recv_time_ns: 0,
        ready_time_ns: 0,
        dropped_since_last: 0,
    }
}
