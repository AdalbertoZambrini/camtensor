//! Configuration of event clip recording (pre-event buffer, clip length,
//! automatic triggers).
//!
//! ```yaml
//! record:
//!   dir: clips/
//!   pre: 5s          # kept before the trigger (pre-event buffer)
//!   post: 10s        # recorded after the (last) trigger
//!   max_bytes: 64MiB # pre-event buffer cap per stream
//!   triggers: { motion: true, classes: [person, car], min_score: 0.5 }
//! streams:
//!   - { id: door, url: ..., outputs: [det], record: { pre: 10s } }
//!   - { id: lobby, url: ..., outputs: [det], record: { enabled: false } }
//! ```

use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::{Error, Result};

/// A duration in seconds, written as a number (`5`, `0.5`) or with a unit
/// (`"500ms"`, `"5s"`, `"2m"`, `"1h"`).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Default)]
pub struct Seconds(pub f64);

impl Seconds {
    /// As a [`Duration`] (negative and non-finite values become zero).
    pub fn duration(self) -> Duration {
        Duration::try_from_secs_f64(self.0.max(0.0)).unwrap_or_default()
    }

    /// Parses `"5s"`, `"500ms"`, `"2m"`, `"1h"` or a plain number of seconds.
    pub fn parse(s: &str) -> Result<Self> {
        let t = s.trim();
        let (num, scale) = if let Some(n) = t.strip_suffix("ms") {
            (n, 1e-3)
        } else if let Some(n) = t.strip_suffix('s') {
            (n, 1.0)
        } else if let Some(n) = t.strip_suffix("min").or_else(|| t.strip_suffix('m')) {
            (n, 60.0)
        } else if let Some(n) = t.strip_suffix('h') {
            (n, 3600.0)
        } else {
            (t, 1.0)
        };
        let v: f64 =
            num.trim().parse().map_err(|_| Error::config(format!("invalid duration {s:?}")))?;
        if !v.is_finite() || v < 0.0 {
            return Err(Error::config(format!("invalid duration {s:?}")));
        }
        Ok(Self(v * scale))
    }
}

impl From<Duration> for Seconds {
    fn from(d: Duration) -> Self {
        Self(d.as_secs_f64())
    }
}

impl fmt::Display for Seconds {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}s", self.0)
    }
}

impl Serialize for Seconds {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Seconds {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Num(f64),
            Text(String),
        }
        match Raw::deserialize(d)? {
            Raw::Num(v) if v.is_finite() && v >= 0.0 => Ok(Self(v)),
            Raw::Num(v) => Err(serde::de::Error::custom(format!("invalid duration {v}"))),
            Raw::Text(t) => Self::parse(&t).map_err(serde::de::Error::custom),
        }
    }
}

/// A size in bytes, written as a number or with a unit (`"64MiB"`, `"64MB"`,
/// `"512k"`, `"1GiB"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct ByteSize(pub u64);

impl ByteSize {
    /// Parses a size with an optional unit (k/KiB = 1024, KB = 1000, ...).
    pub fn parse(s: &str) -> Result<Self> {
        let t = s.trim();
        let split = t.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(t.len());
        let (num, unit) = t.split_at(split);
        let v: f64 = num.parse().map_err(|_| Error::config(format!("invalid size {s:?}")))?;
        let scale: f64 = match unit.trim().to_ascii_lowercase().as_str() {
            "" | "b" => 1.0,
            "k" | "kib" => 1024.0,
            "kb" => 1e3,
            "m" | "mib" => 1024.0 * 1024.0,
            "mb" => 1e6,
            "g" | "gib" => 1024.0 * 1024.0 * 1024.0,
            "gb" => 1e9,
            _ => return Err(Error::config(format!("invalid size unit in {s:?}"))),
        };
        Ok(Self((v * scale).round() as u64))
    }
}

impl fmt::Display for ByteSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MIB: u64 = 1 << 20;
        if self.0 >= MIB && self.0.is_multiple_of(MIB) {
            write!(f, "{}MiB", self.0 / MIB)
        } else {
            write!(f, "{}", self.0)
        }
    }
}

impl Serialize for ByteSize {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ByteSize {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Num(u64),
            Text(String),
        }
        match Raw::deserialize(d)? {
            Raw::Num(v) => Ok(Self(v)),
            Raw::Text(t) => Self::parse(&t).map_err(serde::de::Error::custom),
        }
    }
}

/// Automatic clip triggers.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordTriggers {
    /// Start (or extend) a clip when the motion gate switches from idle to
    /// active (needs `gating.mode: auto`).
    pub motion: bool,
    /// Start (or extend) a clip when published metadata contains an object
    /// of one of these classes (label, or class id as text). Empty: off.
    pub classes: Vec<String>,
    /// Minimum score of a matching object (objects without a score match).
    pub min_score: f32,
}

impl RecordTriggers {
    /// `true` if any automatic trigger is configured.
    pub fn any(&self) -> bool {
        self.motion || !self.classes.is_empty()
    }
}

/// Engine-wide recording settings (`record:` at the top level). Every
/// stream keeps a pre-event buffer unless `enabled` is false or the stream
/// overrides it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RecordConfig {
    /// Pre-event buffer on every stream (streams can override).
    pub enabled: bool,
    /// Directory for clips (created if missing). Clips are only ever
    /// written inside it.
    pub dir: String,
    /// Seconds kept before the trigger.
    pub pre: Seconds,
    /// Seconds recorded after the last trigger.
    pub post: Seconds,
    /// Cap of the pre-event buffer per stream (whole GOPs are dropped from
    /// its front beyond it).
    pub max_bytes: ByteSize,
    /// Longest clip; a clip that keeps being extended ends here (later
    /// triggers start a new clip).
    pub max_clip: Seconds,
    /// Largest clip held in memory before it is written.
    pub max_clip_bytes: ByteSize,
    /// Most metadata messages copied into a clip's sidecar.
    pub max_metadata: usize,
    /// Automatic triggers.
    pub triggers: RecordTriggers,
}

impl Default for RecordConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            dir: "clips".into(),
            pre: Seconds(5.0),
            post: Seconds(10.0),
            max_bytes: ByteSize(64 << 20),
            max_clip: Seconds(300.0),
            max_clip_bytes: ByteSize(512 << 20),
            max_metadata: 10_000,
            triggers: RecordTriggers::default(),
        }
    }
}

/// Upper bound of `pre`, `post` and `max_clip`.
const MAX_SECONDS: f64 = 24.0 * 3600.0;

impl RecordConfig {
    /// Validates value ranges.
    pub fn validate(&self) -> Result<()> {
        if self.dir.trim().is_empty() {
            return Err(Error::config("record.dir must not be empty"));
        }
        for (name, v) in [("pre", self.pre), ("post", self.post), ("max_clip", self.max_clip)] {
            if !(v.0.is_finite() && (0.0..=MAX_SECONDS).contains(&v.0)) {
                return Err(Error::config(format!("record.{name} must be in 0..=24h")));
            }
        }
        if self.max_clip.0 < 1.0 {
            return Err(Error::config("record.max_clip must be at least 1s"));
        }
        if self.max_clip_bytes.0 < 1 << 20 {
            return Err(Error::config("record.max_clip_bytes must be at least 1MiB"));
        }
        if !(self.triggers.min_score.is_finite() && (0.0..=1.0).contains(&self.triggers.min_score))
        {
            return Err(Error::config("record.triggers.min_score must be in 0..=1"));
        }
        Ok(())
    }

    /// Effective settings of a stream: these defaults with the stream's
    /// overrides; `None` when the stream has no pre-event buffer.
    pub fn for_stream(&self, s: Option<&StreamRecordConfig>) -> Option<RecordConfig> {
        let enabled = s.and_then(|s| s.enabled).unwrap_or(match s {
            Some(_) => true, // a `record:` block on the stream turns it on
            None => self.enabled,
        });
        if !enabled {
            return None;
        }
        let mut c = self.clone();
        if let Some(s) = s {
            c.pre = s.pre.unwrap_or(c.pre);
            c.post = s.post.unwrap_or(c.post);
            c.max_bytes = s.max_bytes.unwrap_or(c.max_bytes);
            if let Some(t) = &s.triggers {
                c.triggers = t.clone();
            }
        }
        Some(c)
    }
}

/// Per-stream overrides (`streams[].record`). A `record:` block turns the
/// pre-event buffer on for the stream (also without a top-level `record:`);
/// `enabled: false` turns it off.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StreamRecordConfig {
    /// Pre-event buffer for this stream.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enabled: Option<bool>,
    /// Seconds kept before the trigger.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pre: Option<Seconds>,
    /// Seconds recorded after the last trigger.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post: Option<Seconds>,
    /// Pre-event buffer cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_bytes: Option<ByteSize>,
    /// Automatic triggers (replace the engine's).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triggers: Option<RecordTriggers>,
}

impl StreamRecordConfig {
    /// Validates value ranges.
    pub fn validate(&self) -> Result<()> {
        let c = RecordConfig::default().for_stream(Some(self)).unwrap_or_default();
        c.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units() {
        assert_eq!(Seconds::parse("5s").unwrap(), Seconds(5.0));
        assert_eq!(Seconds::parse("500ms").unwrap(), Seconds(0.5));
        assert_eq!(Seconds::parse("2m").unwrap(), Seconds(120.0));
        assert_eq!(Seconds::parse("1h").unwrap(), Seconds(3600.0));
        assert_eq!(Seconds::parse("7").unwrap(), Seconds(7.0));
        assert!(Seconds::parse("-1s").is_err() && Seconds::parse("soon").is_err());
        assert_eq!(ByteSize::parse("64MiB").unwrap(), ByteSize(64 << 20));
        assert_eq!(ByteSize::parse("64MB").unwrap(), ByteSize(64_000_000));
        assert_eq!(ByteSize::parse("512k").unwrap(), ByteSize(512 * 1024));
        assert_eq!(ByteSize::parse("1000").unwrap(), ByteSize(1000));
        assert!(ByteSize::parse("1 parsec").is_err());
        assert_eq!(ByteSize(64 << 20).to_string(), "64MiB");
        assert_eq!(Seconds(0.5).duration(), Duration::from_millis(500));
    }

    #[test]
    fn merge() {
        let base = RecordConfig { enabled: false, ..Default::default() };
        assert_eq!(base.for_stream(None), None);
        let s = StreamRecordConfig { pre: Some(Seconds(2.0)), ..Default::default() };
        let c = base.for_stream(Some(&s)).unwrap();
        assert_eq!((c.pre, c.post), (Seconds(2.0), Seconds(10.0)));
        let off = StreamRecordConfig { enabled: Some(false), ..Default::default() };
        assert_eq!(RecordConfig::default().for_stream(Some(&off)), None);
        assert!(RecordConfig::default().for_stream(None).is_some());
        let bad = RecordConfig { pre: Seconds(1e9), ..Default::default() };
        assert!(bad.validate().is_err());
    }
}
