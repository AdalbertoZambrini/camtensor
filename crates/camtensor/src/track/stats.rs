//! Tracker counters, exported through [`crate::EngineStats`]
//! (JSON, Prometheus) once registered with [`crate::Engine::register_tracker`].

use std::sync::atomic::{AtomicU64, Ordering};

use serde::Serialize;

/// Live counters shared between a tracker and the engine statistics.
#[derive(Debug, Default)]
pub struct TrackerCounters {
    pub(crate) active: AtomicU64,
    pub(crate) tracks_total: AtomicU64,
    pub(crate) updates_total: AtomicU64,
    pub(crate) detections_total: AtomicU64,
    pub(crate) update_ns_total: AtomicU64,
}

impl TrackerCounters {
    /// Current values.
    pub fn snapshot(&self) -> TrackerStats {
        let g = |a: &AtomicU64| a.load(Ordering::Relaxed);
        let dets = g(&self.detections_total);
        TrackerStats {
            tracks_active: g(&self.active),
            tracks_total: g(&self.tracks_total),
            updates_total: g(&self.updates_total),
            detections_total: dets,
            update_us_per_100_detections: if dets > 0 {
                g(&self.update_ns_total) as f64 / 1e3 / dets as f64 * 100.0
            } else {
                0.0
            },
        }
    }
}

/// Statistics of one tracker.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct TrackerStats {
    /// Live tracks (tentative, confirmed and lost) over all streams.
    pub tracks_active: u64,
    /// Tracks confirmed since the start.
    pub tracks_total: u64,
    /// Calls to `update` (one per frame).
    pub updates_total: u64,
    /// Detections given to `update`.
    pub detections_total: u64,
    /// Average tracker CPU time per 100 detections, in microseconds.
    pub update_us_per_100_detections: f64,
}
