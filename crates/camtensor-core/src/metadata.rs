//! Metadata channel schema: results of the user's model for one frame,
//! converted to normalised source coordinates and stamped with the frame's
//! timing (sequence, pts, RTP timestamp, capture time) so that a viewer can
//! draw them on the matching video frame.
//!
//! ```json
//! {"v":1,"type":"objects","stream":"cam1","seq":812,"pts":2923200,
//!  "rtp_timestamp":1739920145,"capture_time":"2026-12-01T10:00:00.040Z",
//!  "capture_time_ns":1795950000040000000,"publish_time":"2026-12-01T10:00:00.071Z",
//!  "publish_time_ns":1795950000071000000,"width":1920,"height":1080,
//!  "objects":[{"class":"person","class_id":0,"box":[0.41,0.22,0.08,0.31],
//!              "score":0.91,"track_id":7,"keypoints":[[0.44,0.25,0.9]],
//!              "attributes":{"helmet":true}}],
//!  "extra":{"model":"yolo11n"}}
//! ```

use serde::{Deserialize, Serialize};

use crate::meta::FrameMeta;
use crate::time::now_ns;
use crate::{Error, Result};

/// Version of the message schema (`"v"`). Bumped on incompatible changes;
/// fields may be added without a bump.
pub const SCHEMA_VERSION: u32 = 1;

/// Coordinate system of the boxes and keypoints given to `publish`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Coords {
    /// Pixels of the output tensor the model ran on (default). Converted
    /// with the frame's transform (letterbox, crop, region of interest).
    #[default]
    Tensor,
    /// Pixels of the full source (camera) frame.
    Source,
    /// Already normalised to the source frame (`0..1`).
    Normalized,
}

/// A keypoint: position and optional confidence. Serialised as `[x, y]` or
/// `[x, y, score]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Keypoint {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Confidence, if the model gives one.
    pub score: Option<f32>,
}

impl Serialize for Keypoint {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        match self.score {
            Some(c) => [self.x, self.y, c].serialize(s),
            None => [self.x, self.y].serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Keypoint {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let v: Vec<f32> = Vec::deserialize(d)?;
        match v.as_slice() {
            [x, y] => Ok(Keypoint { x: *x, y: *y, score: None }),
            [x, y, c] => Ok(Keypoint { x: *x, y: *y, score: Some(*c) }),
            _ => Err(serde::de::Error::custom("keypoint must be [x, y] or [x, y, score]")),
        }
    }
}

/// One detection as produced by a model: input of `Engine::publish`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Detection {
    /// Box corners `[x1, y1, x2, y2]` in the publish coordinates.
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// Confidence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    /// Class label (e.g. `"person"`).
    #[serde(rename = "class", alias = "label", skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Numeric class id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_id: Option<i64>,
    /// Tracker id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_id: Option<i64>,
    /// Keypoints in the publish coordinates.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keypoints: Vec<Keypoint>,
    /// Free-form attributes (`{"helmet": true, "age": 31}`).
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub attributes: serde_json::Map<String, serde_json::Value>,
}

impl Detection {
    /// A box `[x1, y1, x2, y2]` with a score and a label.
    pub fn new(bbox: [f32; 4], score: f32, label: impl Into<String>) -> Self {
        Self { bbox, score: Some(score), label: Some(label.into()), ..Default::default() }
    }
}

/// One object of a [`MetadataMessage`], in normalised source coordinates.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ObjectMeta {
    /// Class label (the numeric id as text when only `class_id` is known).
    #[serde(rename = "class", skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Numeric class id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_id: Option<i64>,
    /// `[x, y, w, h]`, fractions (`0..1`) of the source frame, clipped to it.
    #[serde(rename = "box")]
    pub bbox: [f32; 4],
    /// Confidence.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
    /// Tracker id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub track_id: Option<i64>,
    /// Keypoints as fractions of the source frame (not clipped).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub keypoints: Vec<Keypoint>,
    /// Free-form attributes.
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub attributes: serde_json::Map<String, serde_json::Value>,
}

/// A metadata message: everything the model found in one frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetadataMessage {
    /// Schema version ([`SCHEMA_VERSION`]).
    pub v: u32,
    /// Message type: `"objects"`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Stream id.
    pub stream: String,
    /// Frame sequence number within the stream (`FrameMeta::seq`).
    pub seq: u64,
    /// Presentation timestamp, 90 kHz ticks (`FrameMeta::pts`).
    pub pts: i64,
    /// RTP timestamp of the frame as sent by the camera / RTSP server (RTSP
    /// sources only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtp_timestamp: Option<u32>,
    /// Capture time (UTC, RFC 3339) from RTCP sender reports, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_time: Option<String>,
    /// Capture time in ns since the Unix epoch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_time_ns: Option<u64>,
    /// When the packet was received by camtensor (ns since the Unix epoch).
    pub recv_time_ns: u64,
    /// When the results were published (UTC, RFC 3339).
    pub publish_time: String,
    /// Publish time in ns since the Unix epoch.
    pub publish_time_ns: u64,
    /// Source frame width in pixels.
    pub width: u32,
    /// Source frame height in pixels.
    pub height: u32,
    /// Detected objects.
    pub objects: Vec<ObjectMeta>,
    /// Free-form data from the publisher.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub extra: serde_json::Value,
}

fn finite(v: &[f32]) -> bool {
    v.iter().all(|x| x.is_finite())
}

impl MetadataMessage {
    /// Builds a message for the frame described by `meta`, converting the
    /// detections from `coords` to normalised source coordinates.
    pub fn from_frame(meta: &FrameMeta, objects: &[Detection], coords: Coords) -> Result<Self> {
        let (w, h) = (meta.src_width as f32, meta.src_height as f32);
        if !(w > 0.0 && h > 0.0) {
            return Err(Error::config("publish: frame metadata has no source size"));
        }
        let inv =
            match coords {
                Coords::Tensor => Some(meta.transform.invert().ok_or_else(|| {
                    Error::config("publish: the frame transform is not invertible")
                })?),
                _ => None,
            };
        // Point in publish coordinates -> fraction of the source frame.
        let norm = |x: f32, y: f32| -> (f32, f32) {
            match coords {
                Coords::Tensor => {
                    let (sx, sy) = inv.as_ref().map_or((x, y), |m| m.apply(x, y));
                    (sx / w, sy / h)
                }
                Coords::Source => (x / w, y / h),
                Coords::Normalized => (x, y),
            }
        };
        let mut out = Vec::with_capacity(objects.len());
        for (i, d) in objects.iter().enumerate() {
            if !finite(&d.bbox) || d.score.is_some_and(|s| !s.is_finite()) {
                return Err(Error::config(format!("publish: object {i} has a non-finite value")));
            }
            let [x1, y1, x2, y2] = d.bbox;
            let (ax, ay) = norm(x1, y1);
            let (bx, by) = norm(x2, y2);
            let c = |v: f32| v.clamp(0.0, 1.0);
            let (l, t) = (c(ax.min(bx)), c(ay.min(by)));
            let (r, b) = (c(ax.max(bx)), c(ay.max(by)));
            let mut keypoints = Vec::with_capacity(d.keypoints.len());
            for k in &d.keypoints {
                if !finite(&[k.x, k.y]) || k.score.is_some_and(|s| !s.is_finite()) {
                    return Err(Error::config(format!(
                        "publish: object {i} has a non-finite keypoint"
                    )));
                }
                let (kx, ky) = norm(k.x, k.y);
                keypoints.push(Keypoint { x: kx, y: ky, score: k.score });
            }
            out.push(ObjectMeta {
                label: d.label.clone().or_else(|| d.class_id.map(|c| c.to_string())),
                class_id: d.class_id,
                bbox: [l, t, r - l, b - t],
                score: d.score,
                track_id: d.track_id,
                keypoints,
                attributes: d.attributes.clone(),
            });
        }
        let now = now_ns();
        Ok(Self {
            v: SCHEMA_VERSION,
            kind: "objects".into(),
            stream: meta.stream_id.to_string(),
            seq: meta.seq,
            pts: meta.pts,
            rtp_timestamp: meta.rtp_timestamp,
            capture_time: meta.capture_time_ns.map(rfc3339),
            capture_time_ns: meta.capture_time_ns,
            recv_time_ns: meta.recv_time_ns,
            publish_time: rfc3339(now),
            publish_time_ns: now,
            width: meta.src_width,
            height: meta.src_height,
            objects: out,
            extra: serde_json::Value::Null,
        })
    }

    /// Sets the free-form `extra` field.
    pub fn with_extra(mut self, extra: serde_json::Value) -> Self {
        self.extra = extra;
        self
    }

    /// Serialises to compact JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }
}

/// Formats ns since the Unix epoch as RFC 3339 UTC with millisecond
/// precision (`2026-12-01T10:00:00.040Z`).
pub fn rfc3339(ns: u64) -> String {
    let secs = ns / 1_000_000_000;
    let ms = (ns % 1_000_000_000) / 1_000_000;
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Affine2;
    use crate::tensor::ResizeMode;
    use std::sync::Arc;

    fn meta(transform: Affine2) -> FrameMeta {
        FrameMeta {
            stream_id: Arc::from("cam1"),
            seq: 7,
            pts: 90_000,
            keyframe: false,
            src_width: 1920,
            src_height: 1080,
            transform,
            capture_time_ns: Some(1_577_836_800_500_000_000),
            rtp_timestamp: Some(4_000_000_000),
            recv_time_ns: 1,
            ready_time_ns: 2,
            dropped_since_last: 0,
        }
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn letterbox_boxes_to_normalised_source() {
        // 1920x1080 letterboxed into 640x640: scale 1/3, 140 px bars.
        let m = meta(Affine2::fit(1920.0, 1080.0, 640.0, 640.0, ResizeMode::Letterbox));
        let d = Detection {
            bbox: [64.0, 140.0, 320.0, 320.0],
            score: Some(0.9),
            class_id: Some(0),
            keypoints: vec![Keypoint { x: 320.0, y: 320.0, score: Some(0.5) }],
            ..Default::default()
        };
        let msg = MetadataMessage::from_frame(&m, &[d], Coords::Tensor).unwrap();
        let o = &msg.objects[0];
        // x: 64*3/1920 = 0.1, y: (140-140)*3/1080 = 0, w: 256*3/1920 = 0.4, h: 180*3/1080 = 0.5
        let want = [0.1, 0.0, 0.4, 0.5];
        for (a, b) in o.bbox.iter().zip(want) {
            assert!(close(*a, b), "{:?}", o.bbox);
        }
        assert!(close(o.keypoints[0].x, 0.5) && close(o.keypoints[0].y, 0.5));
        assert_eq!(o.label.as_deref(), Some("0"));
        assert_eq!(msg.rtp_timestamp, Some(4_000_000_000));
        assert_eq!(msg.capture_time.as_deref(), Some("2020-01-01T00:00:00.500Z"));
    }

    #[test]
    fn region_of_interest_and_clipping() {
        // Right half of the frame stretched to 640x640: transform includes
        // the region offset, so boxes land in the right half.
        let roi = crate::geometry::Roi::Box { x: 960.0, y: 0.0, w: 960.0, h: 1080.0 };
        let t = roi.dst_from_src(640, 640, ResizeMode::Stretch).unwrap();
        let m = meta(t);
        let d = Detection { bbox: [0.0, 0.0, 320.0, 700.0], ..Default::default() };
        let msg = MetadataMessage::from_frame(&m, &[d], Coords::Tensor).unwrap();
        let b = msg.objects[0].bbox;
        assert!(
            close(b[0], 0.5) && close(b[1], 0.0) && close(b[2], 0.25) && close(b[3], 1.0),
            "{b:?}"
        );
    }

    #[test]
    fn source_and_normalised_coords() {
        let m = meta(Affine2::IDENTITY);
        let d = Detection { bbox: [960.0, 540.0, 480.0, 270.0], ..Default::default() };
        let s = MetadataMessage::from_frame(&m, &[d], Coords::Source).unwrap();
        assert_eq!(s.objects[0].bbox, [0.25, 0.25, 0.25, 0.25]);
        let d = Detection { bbox: [0.1, 0.2, 0.3, 0.6], ..Default::default() };
        let n = MetadataMessage::from_frame(&m, &[d], Coords::Normalized).unwrap();
        let b = n.objects[0].bbox;
        assert!(close(b[0], 0.1) && close(b[1], 0.2) && close(b[2], 0.2) && close(b[3], 0.4));
        let bad = Detection { bbox: [f32::NAN, 0.0, 1.0, 1.0], ..Default::default() };
        assert!(MetadataMessage::from_frame(&m, &[bad], Coords::Source).is_err());
    }

    #[test]
    fn schema_roundtrip() {
        let m = meta(Affine2::IDENTITY);
        let mut attrs = serde_json::Map::new();
        attrs.insert("helmet".into(), true.into());
        let d = Detection {
            bbox: [0.0, 0.0, 192.0, 108.0],
            score: Some(0.5),
            label: Some("person".into()),
            track_id: Some(3),
            attributes: attrs,
            ..Default::default()
        };
        let msg = MetadataMessage::from_frame(&m, &[d], Coords::Source)
            .unwrap()
            .with_extra(serde_json::json!({"model": "x"}));
        let v: serde_json::Value = serde_json::from_str(&msg.to_json()).unwrap();
        assert_eq!(v["v"], 1);
        assert_eq!(v["type"], "objects");
        assert_eq!(v["stream"], "cam1");
        assert_eq!(v["rtp_timestamp"], 4_000_000_000u32);
        assert_eq!(v["objects"][0]["class"], "person");
        assert_eq!(v["objects"][0]["track_id"], 3);
        assert_eq!(v["objects"][0]["attributes"]["helmet"], true);
        assert!(v["objects"][0].get("keypoints").is_none());
        assert_eq!(v["extra"]["model"], "x");
        let back: MetadataMessage = serde_json::from_value(v).unwrap();
        assert_eq!(back, msg);
        // Detections accept `label` or `class`, and [x, y] keypoints.
        let d: Detection = serde_json::from_str(
            r#"{"box":[1,2,3,4],"label":"car","keypoints":[[1,2],[3,4,0.5]]}"#,
        )
        .unwrap();
        assert_eq!(d.label.as_deref(), Some("car"));
        assert_eq!(d.keypoints[1].score, Some(0.5));
        assert!(serde_json::from_str::<Detection>(r#"{"box":[1,2,3,4],"bogus":1}"#).is_err());
    }

    #[test]
    fn rfc3339_dates() {
        assert_eq!(rfc3339(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(rfc3339(951_782_400_123_000_000), "2000-02-29T00:00:00.123Z");
        assert_eq!(rfc3339(1_795_950_000_040_000_000), "2026-11-29T11:00:00.040Z");
    }
}
