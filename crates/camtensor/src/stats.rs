//! Runtime statistics exposed by the engine (and by the service as JSON and
//! Prometheus metrics).

use serde::Serialize;
use std::collections::BTreeMap;

use crate::output::OutputStats;
use crate::profile::{Latency, StageLatencies};

/// Statistics of one stream.
#[derive(Debug, Clone, Default, Serialize)]
pub struct StreamStats {
    /// Stream id.
    pub id: String,
    /// URL with credentials removed.
    pub url: String,
    /// Device the stream runs on (multi-GPU placement).
    pub device: String,
    /// `true` while the RTSP session is playing.
    pub connected: bool,
    /// Codec once known.
    pub codec: Option<String>,
    /// Stream (camera) width.
    pub width: u32,
    /// Stream (camera) height.
    pub height: u32,
    /// Width of the decoded frames (smaller than `width` with decode-time
    /// scaling; 0 until the first frame).
    pub decode_width: u32,
    /// Height of the decoded frames, see `decode_width`.
    pub decode_height: u32,
    /// Decoder in use (`nvdec`, `ffmpeg`, `jpeg`).
    pub decoder: Option<String>,
    /// Gate state (`warmup`, `idle`, `active`).
    pub gate: String,
    /// Packets received.
    pub packets: u64,
    /// Bytes received.
    pub bytes: u64,
    /// Packets dropped by ingest backpressure.
    pub ingest_dropped: u64,
    /// Packets fed to the decoder.
    pub decoded_packets: u64,
    /// Packets skipped by gating (never decoded).
    pub skipped_packets: u64,
    /// Frames emitted by the decoder.
    pub frames: u64,
    /// Decoder errors.
    pub decode_errors: u64,
    /// Reconnections.
    pub reconnects: u64,
    /// Received packets per second (smoothed).
    pub input_fps: f64,
    /// Decoded frames per second (smoothed).
    pub decode_fps: f64,
    /// Average time from packet receipt to image ready, in milliseconds.
    pub avg_latency_ms: f64,
    /// Last error, if any.
    pub last_error: Option<String>,
    /// Per-stage latencies of this stream's frames (cumulative since the
    /// stream started; see [`crate::profile`]).
    pub stages: StageLatencies,
    /// Bytes held by the pre-event recording buffer (shared with ingest,
    /// not copied).
    pub record_buffer_bytes: u64,
    /// Packets held by the pre-event recording buffer.
    pub record_buffer_packets: u64,
    /// Seconds covered by the pre-event recording buffer.
    pub record_buffer_seconds: f64,
    /// `true` while a clip is being recorded.
    pub recording: bool,
    /// Clips started on this stream.
    pub clips: u64,
}

/// Statistics of the whole engine.
#[derive(Debug, Clone, Default, Serialize)]
pub struct EngineStats {
    /// Primary device (first of `devices`).
    pub device: String,
    /// Every device of the engine.
    pub devices: Vec<String>,
    /// Per-stream statistics.
    pub streams: Vec<StreamStats>,
    /// Per-output statistics.
    pub outputs: BTreeMap<String, OutputStats>,
    /// Metadata channel.
    pub metadata: MetadataStats,
    /// Trackers registered with `Engine::register_tracker`, by name.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub trackers: BTreeMap<String, crate::track::TrackerStats>,
}

/// Statistics of the metadata channel.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MetadataStats {
    /// Messages published.
    pub published: u64,
    /// Current subscribers (WebSocket clients, MQTT, in-process receivers).
    pub subscribers: usize,
    /// Messages skipped by slow subscribers (each subscriber counts).
    pub dropped: u64,
}

impl EngineStats {
    /// Renders the statistics in Prometheus text exposition format.
    pub fn to_prometheus(&self) -> String {
        use std::fmt::Write;
        let mut s = String::new();
        let mut metric = |name: &str, help: &str, kind: &str, rows: Vec<(String, f64)>| {
            let _ = writeln!(s, "# HELP camtensor_{name} {help}");
            let _ = writeln!(s, "# TYPE camtensor_{name} {kind}");
            for (labels, v) in rows {
                if labels.is_empty() {
                    let _ = writeln!(s, "camtensor_{name} {v}");
                } else {
                    let _ = writeln!(s, "camtensor_{name}{{{labels}}} {v}");
                }
            }
        };
        let st = |f: &dyn Fn(&StreamStats) -> f64| -> Vec<(String, f64)> {
            self.streams.iter().map(|x| (format!("stream=\"{}\"", esc(&x.id)), f(x))).collect()
        };
        metric(
            "stream_connected",
            "1 when the RTSP session is playing",
            "gauge",
            st(&|x| x.connected as u8 as f64),
        );
        metric("stream_packets_total", "Packets received", "counter", st(&|x| x.packets as f64));
        metric("stream_bytes_total", "Bytes received", "counter", st(&|x| x.bytes as f64));
        metric(
            "stream_decoded_packets_total",
            "Packets decoded",
            "counter",
            st(&|x| x.decoded_packets as f64),
        );
        metric(
            "stream_skipped_packets_total",
            "Packets skipped by gating",
            "counter",
            st(&|x| x.skipped_packets as f64),
        );
        metric("stream_frames_total", "Frames decoded", "counter", st(&|x| x.frames as f64));
        metric(
            "stream_decode_errors_total",
            "Decoder errors",
            "counter",
            st(&|x| x.decode_errors as f64),
        );
        metric(
            "stream_ingest_dropped_total",
            "Packets dropped by ingest backpressure",
            "counter",
            st(&|x| x.ingest_dropped as f64),
        );
        metric("stream_reconnects_total", "Reconnections", "counter", st(&|x| x.reconnects as f64));
        metric("stream_input_fps", "Received packets per second", "gauge", st(&|x| x.input_fps));
        metric("stream_decode_fps", "Decoded frames per second", "gauge", st(&|x| x.decode_fps));
        metric(
            "stream_latency_ms",
            "Average receive-to-ready latency",
            "gauge",
            st(&|x| x.avg_latency_ms),
        );
        metric(
            "stream_record_buffer_bytes",
            "Bytes held by the pre-event recording buffer",
            "gauge",
            st(&|x| x.record_buffer_bytes as f64),
        );
        metric(
            "stream_recording",
            "1 while a clip is being recorded",
            "gauge",
            st(&|x| x.recording as u8 as f64),
        );
        metric("stream_clips_total", "Clips started", "counter", st(&|x| x.clips as f64));
        let out = |f: &dyn Fn(&OutputStats) -> f64| -> Vec<(String, f64)> {
            self.outputs.iter().map(|(k, v)| (format!("output=\"{}\"", esc(k)), f(v))).collect()
        };
        metric("output_batches_total", "Batches delivered", "counter", out(&|x| x.batches as f64));
        metric("output_images_total", "Images delivered", "counter", out(&|x| x.images as f64));
        metric(
            "output_dropped_images_total",
            "Images dropped by backpressure",
            "counter",
            out(&|x| x.dropped_images as f64),
        );
        metric(
            "output_queued_batches",
            "Batches waiting for the consumer",
            "gauge",
            out(&|x| x.queued as f64),
        );
        let md = &self.metadata;
        metric(
            "metadata_published_total",
            "Metadata messages published",
            "counter",
            vec![(String::new(), md.published as f64)],
        );
        metric(
            "metadata_subscribers",
            "Metadata subscribers",
            "gauge",
            vec![(String::new(), md.subscribers as f64)],
        );
        metric(
            "metadata_dropped_total",
            "Metadata messages skipped by slow subscribers",
            "counter",
            vec![(String::new(), md.dropped as f64)],
        );
        if !self.trackers.is_empty() {
            let tr = |f: &dyn Fn(&crate::track::TrackerStats) -> f64| -> Vec<(String, f64)> {
                self.trackers
                    .iter()
                    .map(|(k, v)| (format!("tracker=\"{}\"", esc(k)), f(v)))
                    .collect()
            };
            metric(
                "tracker_tracks_active",
                "Live tracks",
                "gauge",
                tr(&|x| x.tracks_active as f64),
            );
            metric(
                "tracker_tracks_total",
                "Tracks confirmed",
                "counter",
                tr(&|x| x.tracks_total as f64),
            );
            metric(
                "tracker_detections_total",
                "Detections given to the tracker",
                "counter",
                tr(&|x| x.detections_total as f64),
            );
            metric(
                "tracker_update_us_per_100_detections",
                "Average tracker CPU time per 100 detections in microseconds",
                "gauge",
                tr(&|x| x.update_us_per_100_detections),
            );
        }
        let mut hist = |name: &str, help: &str, rows: Vec<(String, &Latency)>| {
            let _ = writeln!(s, "# HELP camtensor_{name} {help}");
            let _ = writeln!(s, "# TYPE camtensor_{name} histogram");
            for (labels, h) in rows {
                for (le, n) in h.cumulative_buckets() {
                    let _ = writeln!(s, "camtensor_{name}_bucket{{{labels},le=\"{le}\"}} {n}");
                }
                let n = h.count();
                let _ = writeln!(s, "camtensor_{name}_bucket{{{labels},le=\"+Inf\"}} {n}");
                let _ = writeln!(s, "camtensor_{name}_sum{{{labels}}} {}", h.sum_seconds());
                let _ = writeln!(s, "camtensor_{name}_count{{{labels}}} {n}");
            }
        };
        let rows = |key: &str, id: &str, st: &StageLatencies| -> Vec<(String, Latency)> {
            st.iter()
                .into_iter()
                .map(|(stage, h)| (format!("{key}=\"{}\",stage=\"{stage}\"", esc(id)), h.clone()))
                .collect()
        };
        let stream_rows: Vec<(String, Latency)> =
            self.streams.iter().flat_map(|x| rows("stream", &x.id, &x.stages)).collect();
        hist(
            "stream_stage_seconds",
            "Time spent in each pipeline stage per stream",
            stream_rows.iter().map(|(l, h)| (l.clone(), h)).collect(),
        );
        let output_rows: Vec<(String, Latency)> =
            self.outputs.iter().flat_map(|(k, v)| rows("output", k, &v.stages)).collect();
        hist(
            "output_stage_seconds",
            "Time spent in each pipeline stage per output",
            output_rows.iter().map(|(l, h)| (l.clone(), h)).collect(),
        );
        s
    }
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// Removes credentials (`user:pass@`, `password=`) from a URL for display.
pub fn redact_url(url: &str) -> String {
    camtensor_core::redact::redact_url(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_credentials() {
        assert_eq!(redact_url("rtsp://u:p@host:554/x"), "rtsp://***@host:554/x");
        assert_eq!(redact_url("rtsp://host/x"), "rtsp://host/x");
    }

    #[test]
    fn prometheus_output() {
        let s = EngineStats {
            device: "cpu".into(),
            devices: vec!["cpu".into()],
            streams: vec![StreamStats { id: "cam\"1".into(), packets: 5, ..Default::default() }],
            outputs: [("det".to_string(), OutputStats { images: 3, ..Default::default() })].into(),
            metadata: MetadataStats { published: 4, ..Default::default() },
            trackers: [(
                "objects".to_string(),
                crate::track::TrackerStats { tracks_total: 2, ..Default::default() },
            )]
            .into(),
        };
        let text = s.to_prometheus();
        assert!(text.contains("camtensor_stream_packets_total{stream=\"cam\\\"1\"} 5"));
        assert!(text.contains("camtensor_output_images_total{output=\"det\"} 3"));
        assert!(text.contains("camtensor_metadata_published_total 4"));
        assert!(text.contains("# TYPE camtensor_stream_stage_seconds histogram"));
        assert!(text.contains(
            "camtensor_stream_stage_seconds_bucket{stream=\"cam\\\"1\",stage=\"gate\",le=\"+Inf\"} 0"
        ));
        assert!(
            text.contains("camtensor_output_stage_seconds_count{output=\"det\",stage=\"total\"} 0")
        );
        assert!(text.contains("camtensor_tracker_tracks_total{tracker=\"objects\"} 2"));
    }
}
