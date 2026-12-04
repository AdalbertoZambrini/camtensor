//! Multi-object tracking: a ByteTrack-style [`Tracker`] (Kalman filter
//! with real time steps, two-stage association of high- and low-score
//! detections, tentative / confirmed / lost / removed lifecycle), one state
//! per stream, boxes in source pixels. Track ids can be published with the
//! metadata ([`crate::Engine::publish_tracks`]) and the tracker's counters
//! reported in the engine statistics ([`crate::Engine::register_tracker`]).
//!
//! ```no_run
//! use camtensor::track::{TrackDetection, Tracker, TrackerConfig};
//! use camtensor::{Coords, Engine};
//! # let engine: Engine = unimplemented!();
//! # fn detect(_: &camtensor::Batch) -> Vec<Vec<TrackDetection>> { vec![] }
//! let mut tracker = Tracker::new(TrackerConfig::default())?;
//! engine.register_tracker("objects", tracker.counters());
//! for batch in engine.subscribe("det")? {
//!     for (item, dets) in batch.items().iter().zip(detect(&batch)) {
//!         // Detections in tensor pixels -> source pixels, then track.
//!         let dets = camtensor::track::to_source(&item.meta, &dets, Coords::Tensor)?;
//!         let update = tracker.update_frame(&item.meta, &dets, Coords::Source)?;
//!         engine.publish_tracks(&item.meta, &update, Some(&dets))?;
//!     }
//! }
//! # Ok::<(), camtensor::Error>(())
//! ```

mod assign;
mod kalman;
mod stats;
mod tracker;

#[cfg(test)]
mod tests;

pub use kalman::KalmanConfig;
pub use stats::{TrackerCounters, TrackerStats};
pub use tracker::{
    Matching, Track, TrackDetection, TrackState, TrackUpdate, Tracker, TrackerConfig, frame_time,
    iou, to_source,
};
