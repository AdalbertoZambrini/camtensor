//! Decode-time scaling: how large the decoder's output picture is.
//!
//! NVDEC can resize inside the decoder (its post-processing step), so a
//! detection pipeline that only needs 640×640 tensors from a 4K camera can
//! decode straight to a smaller output surface. Reference surfaces keep the
//! coded size, so the saving is modest (a few MiB per stream) and [`Auto`]
//! stops at half size, below which NVDEC's scaler costs more memory than it
//! saves. CPU decoders ignore the option and always output full-resolution
//! frames.
//!
//! [`Auto`]: DecodeSize::Auto
//!
//! Coordinates seen by users never change: frames carry the size of the
//! picture they were scaled from ([`crate::Frame::scaled_from`]) and the
//! engine composes that scale into every transform (`FrameMeta::transform`,
//! crops, snapshots), which therefore stay in original camera pixels.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::config::{OutputConfig, Region};
use crate::tensor::ResizeMode;
use crate::{Error, Result};

/// Size of the picture produced by the decoder (per stream, with an engine
/// default).
///
/// YAML: `full`, `auto`, `{ max_width: 960, max_height: 540 }` (either may
/// be omitted), or the string `"960x540"` (a bounding box, like the map).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(try_from = "DecodeSizeRepr", into = "DecodeSizeRepr")]
pub enum DecodeSize {
    /// Decode at the stream's full resolution (default).
    #[default]
    Full,
    /// Decode at the smallest size that loses no detail for the stream's
    /// outputs (see [`DecodePolicy`]); full resolution when an output keeps
    /// frames for crops/snapshots or does not resize.
    Auto,
    /// Fit inside this box, keeping the aspect ratio; never upscales.
    Max {
        /// Maximum width (`None` = unbounded).
        max_width: Option<u32>,
        /// Maximum height (`None` = unbounded).
        max_height: Option<u32>,
    },
}

/// Smallest accepted bound of [`DecodeSize::Max`].
const MIN_BOUND: u32 = 16;

impl DecodeSize {
    /// Validates value ranges.
    pub fn validate(&self) -> Result<()> {
        if let DecodeSize::Max { max_width, max_height } = *self {
            if max_width.is_none() && max_height.is_none() {
                return Err(Error::config("decode_size: give max_width and/or max_height"));
            }
            if max_width.into_iter().chain(max_height).any(|v| !(MIN_BOUND..=16384).contains(&v)) {
                return Err(Error::config(format!(
                    "decode_size: bounds must be in {MIN_BOUND}..=16384"
                )));
            }
        }
        Ok(())
    }
}

impl fmt::Display for DecodeSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            DecodeSize::Full => f.write_str("full"),
            DecodeSize::Auto => f.write_str("auto"),
            DecodeSize::Max { max_width, max_height } => {
                let v = |o: Option<u32>| o.map_or_else(|| "*".to_string(), |v| v.to_string());
                write!(f, "{}x{}", v(max_width), v(max_height))
            }
        }
    }
}

impl FromStr for DecodeSize {
    type Err = Error;

    /// `full`, `auto`, `WxH`, `Wx*` or `*xH` (bounding box).
    fn from_str(s: &str) -> Result<Self> {
        let t = s.trim().to_ascii_lowercase();
        let size = match t.as_str() {
            "full" | "native" => DecodeSize::Full,
            "auto" => DecodeSize::Auto,
            _ => {
                let bad = || {
                    Error::config(format!(
                        "invalid decode_size '{s}' (full, auto, WxH, Wx* or *xH)"
                    ))
                };
                let (w, h) = t.split_once('x').ok_or_else(bad)?;
                let parse = |v: &str| -> Result<Option<u32>> {
                    match v.trim() {
                        "*" | "" => Ok(None),
                        n => n.parse().map(Some).map_err(|_| bad()),
                    }
                };
                DecodeSize::Max { max_width: parse(w)?, max_height: parse(h)? }
            }
        };
        size.validate()?;
        Ok(size)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MaxRepr {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_height: Option<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum DecodeSizeRepr {
    Name(String),
    Max(MaxRepr),
}

impl TryFrom<DecodeSizeRepr> for DecodeSize {
    type Error = String;
    fn try_from(r: DecodeSizeRepr) -> std::result::Result<Self, String> {
        let size = match r {
            DecodeSizeRepr::Name(s) => return s.parse().map_err(|e: Error| e.to_string()),
            DecodeSizeRepr::Max(m) => {
                DecodeSize::Max { max_width: m.max_width, max_height: m.max_height }
            }
        };
        size.validate().map_err(|e| e.to_string())?;
        Ok(size)
    }
}

impl From<DecodeSize> for DecodeSizeRepr {
    fn from(d: DecodeSize) -> Self {
        match d {
            DecodeSize::Max { max_width, max_height } => {
                DecodeSizeRepr::Max(MaxRepr { max_width, max_height })
            }
            other => DecodeSizeRepr::Name(other.to_string()),
        }
    }
}

/// What one output needs from the decoded picture (for [`DecodeSize::Auto`]).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Need {
    /// Tensor size.
    width: f32,
    height: f32,
    resize: ResizeMode,
    /// Region of interest as fractions of the frame (`1, 1` = whole frame).
    region_w: f32,
    region_h: f32,
}

impl Need {
    /// Uniform scale (decoded / source) at which this output samples the
    /// decoded picture 1:1 along its most demanding axis.
    fn scale(&self, src_w: f32, src_h: f32) -> f32 {
        let sx = self.width / (self.region_w * src_w);
        let sy = self.height / (self.region_h * src_h);
        match self.resize {
            ResizeMode::Stretch | ResizeMode::CropCenter => sx.max(sy),
            ResizeMode::Letterbox | ResizeMode::LetterboxTopLeft => sx.min(sy),
            ResizeMode::None => 1.0,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
enum Kind {
    #[default]
    Full,
    Auto(Vec<Need>),
    Max(Option<u32>, Option<u32>),
}

/// [`DecodeSize::Auto`] keeps full resolution when the reduction would be
/// smaller than this per axis: resampling twice (decoder, then
/// preprocessing) is not worth a few percent of memory.
pub const AUTO_MAX_SCALE: f32 = 0.8;

/// [`DecodeSize::Auto`] never decodes below half the source size (per
/// axis). NVDEC scales by more than 2:1 through an intermediate buffer
/// that costs more device memory than the smaller output surfaces save:
/// with zero-copy decoding a 1080p decoder takes 25.9 MiB at full size,
/// 20.9 MiB at 960x540 but 27.9 MiB at 640x360 (4K: 82.9, 66.9 at
/// 1920x1080, 84.9 at 640x360; RTX 5070 Laptop). Preprocessing does the
/// rest of the reduction in its single sampling pass.
pub const AUTO_MIN_SCALE: f32 = 0.5;

/// Smallest scale factor ever applied (NVDEC limits down-scaling).
pub const MIN_SCALE: f32 = 1.0 / 8.0;

/// A stream's [`DecodeSize`] resolved against its outputs. Decoders evaluate
/// it with [`DecodePolicy::target`] for every sequence (resolution) they
/// see, so resolution changes and reconnects are handled.
///
/// # How `auto` decides
///
/// For each output the scale at which the preprocessing samples the decoded
/// picture 1:1 is computed from its tensor size, resize mode and the
/// stream's region of interest (letterbox: the smaller axis ratio, stretch
/// and crop-centre: the larger). The decode scale is the largest of them,
/// applied uniformly (aspect ratio kept), raised to half the source size
/// ([`AUTO_MIN_SCALE`]: scaling further costs NVDEC more memory than it
/// saves) and rounded **up** to even dimensions, so no output ever
/// up-samples the decoded picture. Full resolution is used when any output
/// keeps frames (`keep_frame`: crops and snapshots take arbitrary regions at
/// call time and need every source pixel), does not resize (`resize:
/// none`), or when the saving is under 20% per axis ([`AUTO_MAX_SCALE`]).
///
/// A 640x640 letterbox output therefore decodes 1080p at 960x540 and 4K at
/// 1920x1080. Explicit bounding boxes ([`DecodeSize::Max`]) are applied as
/// given, also below half size.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecodePolicy {
    kind: Kind,
}

impl DecodePolicy {
    /// Full resolution (no scaling).
    pub const FULL: Self = Self { kind: Kind::Full };

    /// Resolves `size` for a stream feeding `outputs` with an optional
    /// region of interest.
    pub fn new<'a>(
        size: DecodeSize,
        outputs: impl IntoIterator<Item = &'a OutputConfig>,
        region: Option<&Region>,
    ) -> Self {
        let kind = match size {
            DecodeSize::Full => Kind::Full,
            DecodeSize::Max { max_width, max_height } => Kind::Max(max_width, max_height),
            DecodeSize::Auto => {
                let (region_w, region_h) = region.map_or((1.0, 1.0), |r| (r.w, r.h));
                let mut needs = Vec::new();
                let mut full = false;
                for o in outputs {
                    if o.keep_frame || o.tensor.resize == ResizeMode::None {
                        full = true;
                        break;
                    }
                    needs.push(Need {
                        width: o.tensor.width as f32,
                        height: o.tensor.height as f32,
                        resize: o.tensor.resize,
                        region_w: region_w.clamp(1e-6, 1.0),
                        region_h: region_h.clamp(1e-6, 1.0),
                    });
                }
                if full || needs.is_empty() { Kind::Full } else { Kind::Auto(needs) }
            }
        };
        Self { kind }
    }

    /// `true` when the policy never scales.
    pub fn is_full(&self) -> bool {
        self.kind == Kind::Full
    }

    /// Decoded size for a `width x height` picture: `None` = full resolution,
    /// otherwise even dimensions strictly smaller than the source on at least
    /// one axis, with the source aspect ratio (up to the even rounding).
    pub fn target(&self, width: u32, height: u32) -> Option<(u32, u32)> {
        if width < 2 || height < 2 {
            return None;
        }
        let (w, h) = (width as f32, height as f32);
        let (scale, round_up) = match &self.kind {
            Kind::Full => return None,
            Kind::Auto(needs) => {
                let s = needs.iter().map(|n| n.scale(w, h)).fold(0.0f32, f32::max);
                if s > AUTO_MAX_SCALE {
                    return None;
                }
                (s.max(AUTO_MIN_SCALE), true)
            }
            Kind::Max(mw, mh) => {
                let sx = mw.map_or(f32::INFINITY, |v| v as f32 / w);
                let sy = mh.map_or(f32::INFINITY, |v| v as f32 / h);
                (sx.min(sy), false)
            }
        };
        // NaN-safe: anything not strictly below 1 means full resolution.
        if scale.is_nan() || scale >= 1.0 {
            return None;
        }
        let scale = scale.max(MIN_SCALE);
        // Even sizes (NVDEC and 4:2:0). Auto rounds up so that no output
        // up-samples; a bounding box rounds down to stay inside it. The
        // epsilon absorbs float noise (1920 * 640/1920 = 640.00006).
        let even = |v: f32| -> u32 {
            let half = v / 2.0;
            let n = if round_up { (half - 1e-3).ceil() } else { (half + 1e-3).floor() };
            (n.max(1.0) as u32) * 2
        };
        let (tw, th) = (even(w * scale).min(width & !1), even(h * scale).min(height & !1));
        if tw >= (width & !1) && th >= (height & !1) {
            return None;
        }
        Some((tw.max(2), th.max(2)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::TensorSpec;

    fn out(w: u32, h: u32, resize: ResizeMode) -> OutputConfig {
        OutputConfig {
            tensor: TensorSpec { width: w, height: h, resize, ..Default::default() },
            ..Default::default()
        }
    }

    fn auto(outputs: &[OutputConfig], region: Option<Region>) -> DecodePolicy {
        DecodePolicy::new(DecodeSize::Auto, outputs, region.as_ref())
    }

    #[test]
    fn parse_and_serde() {
        assert_eq!("full".parse::<DecodeSize>().unwrap(), DecodeSize::Full);
        assert_eq!(" Auto ".parse::<DecodeSize>().unwrap(), DecodeSize::Auto);
        assert_eq!(
            "960x540".parse::<DecodeSize>().unwrap(),
            DecodeSize::Max { max_width: Some(960), max_height: Some(540) }
        );
        assert_eq!(
            "*x720".parse::<DecodeSize>().unwrap(),
            DecodeSize::Max { max_width: None, max_height: Some(720) }
        );
        for bad in ["", "x", "*x*", "0x10", "big", "10x20000"] {
            assert!(bad.parse::<DecodeSize>().is_err(), "{bad}");
        }
        #[derive(Serialize, Deserialize, PartialEq, Debug)]
        struct W {
            d: DecodeSize,
        }
        let y = |s: &str| serde_norway::from_str::<W>(s).map(|w| w.d);
        assert_eq!(y("d: auto").unwrap(), DecodeSize::Auto);
        assert_eq!(
            y("d: {max_width: 1280}").unwrap(),
            DecodeSize::Max { max_width: Some(1280), max_height: None }
        );
        assert_eq!(
            y("d: 960x540").unwrap(),
            DecodeSize::Max { max_width: Some(960), max_height: Some(540) }
        );
        assert!(y("d: {}").is_err());
        assert!(y("d: {width: 3}").is_err());
        assert!(y("d: half").is_err());
        for d in [
            DecodeSize::Full,
            DecodeSize::Auto,
            DecodeSize::Max { max_width: Some(960), max_height: None },
        ] {
            let s = serde_norway::to_string(&W { d }).unwrap();
            assert_eq!(y(&s).unwrap(), d, "{s}");
        }
    }

    #[test]
    fn full_never_scales() {
        let p = DecodePolicy::new(DecodeSize::Full, &[out(64, 64, ResizeMode::Letterbox)], None);
        assert!(p.is_full());
        assert_eq!(p.target(3840, 2160), None);
        assert_eq!(DecodePolicy::default(), DecodePolicy::FULL);
    }

    #[test]
    fn auto_letterbox_picks_exact_tensor_scale() {
        let p = auto(&[out(640, 640, ResizeMode::Letterbox)], None);
        // 1080p letterboxed into 640 needs 1/3, raised to the 1/2 floor.
        assert_eq!(p.target(1920, 1080), Some((960, 540)));
        assert_eq!(p.target(3840, 2160), Some((1920, 1080)));
        assert_eq!(p.target(1080, 1920), Some((540, 960)));
        // 720p -> 640/1280 = 0.5: sampled 1:1.
        assert_eq!(p.target(1280, 720), Some((640, 360)));
        assert_eq!(p.target(1279, 719), Some((640, 360)));
        // 4:3 sources: SVGA at exactly 0.8 still scales, PAL at 0.89 does not.
        assert_eq!(p.target(800, 600), Some((640, 480)));
        assert_eq!(p.target(720, 576), None);
        assert_eq!(p.target(640, 480), None);
    }

    #[test]
    fn auto_never_upsamples_and_keeps_aspect() {
        let p = auto(&[out(416, 416, ResizeMode::Letterbox)], None);
        let (sw, sh) = (2560u32, 1440u32);
        let (tw, th) = p.target(sw, sh).unwrap();
        assert!(tw % 2 == 0 && th % 2 == 0);
        // Letterbox scale from the decoded picture must be <= 1.
        let s = (416.0 / tw as f32).min(416.0 / th as f32);
        assert!(s <= 1.0, "{tw}x{th}");
        // Aspect within one even step.
        let ar = (tw as f32 / th as f32) / (sw as f32 / sh as f32);
        assert!((ar - 1.0).abs() < 2.0 / th as f32, "{tw}x{th}");
    }

    #[test]
    fn auto_takes_the_most_demanding_output() {
        let outs = [
            out(640, 640, ResizeMode::Letterbox),
            out(224, 224, ResizeMode::Stretch),
            out(320, 320, ResizeMode::CropCenter),
        ];
        // Stretch 224 from 1920x1080 needs 224/1080 on y; crop-centre 320
        // needs 320/1080 = 0.296; letterbox 640 needs 1/3 (largest), all
        // below the 1/2 floor.
        assert_eq!(auto(&outs, None).target(1920, 1080), Some((960, 540)));
        // A larger crop-centre output dominates: 960/1080 > 0.8 -> full.
        let outs = [out(640, 640, ResizeMode::Letterbox), out(960, 960, ResizeMode::CropCenter)];
        assert_eq!(auto(&outs, None).target(1920, 1080), None);
        // Stretch 640x640 of 1920x1080: y needs 640/1080 = 0.593.
        let p = auto(&[out(640, 640, ResizeMode::Stretch)], None);
        assert_eq!(p.target(1920, 1080), Some((1138, 640)));
    }

    #[test]
    fn auto_full_for_kept_frames_and_unscaled_outputs() {
        let mut keep = out(640, 640, ResizeMode::Letterbox);
        keep.keep_frame = true;
        assert!(auto(&[out(320, 320, ResizeMode::Letterbox), keep], None).is_full());
        assert!(auto(&[out(640, 640, ResizeMode::None)], None).is_full());
        assert!(auto(&[], None).is_full());
    }

    #[test]
    fn auto_accounts_for_the_region() {
        // A 4K frame letterboxed into 1280 needs 1/3 (raised to 1/2); its
        // right half (1920x2160) needs min(1280/1920, 1280/2160) = 0.593.
        let o = [out(1280, 1280, ResizeMode::Letterbox)];
        assert_eq!(auto(&o, None).target(3840, 2160), Some((1920, 1080)));
        let r = Region { x: 0.5, y: 0.0, w: 0.5, h: 1.0 };
        let (tw, th) = auto(&o, Some(r)).target(3840, 2160).unwrap();
        assert_eq!((tw, th), (2276, 1280));
        // The region seen through the decoded picture: 1138x1280 >= 1:1.
        assert!(tw / 2 >= 1138 && th >= 1280);
        // A small region of 1080p needs full resolution.
        let r = Region { x: 0.0, y: 0.0, w: 0.25, h: 0.25 };
        assert_eq!(auto(&[out(640, 640, ResizeMode::Letterbox)], Some(r)).target(1920, 1080), None);
    }

    #[test]
    fn max_box() {
        let p = DecodePolicy::new(
            DecodeSize::Max { max_width: Some(960), max_height: Some(960) },
            &[],
            None,
        );
        assert_eq!(p.target(1920, 1080), Some((960, 540)));
        assert_eq!(p.target(3840, 2160), Some((960, 540)));
        assert_eq!(p.target(960, 540), None);
        assert_eq!(p.target(640, 480), None);
        // Rounds down to stay inside the box, keeps even sizes.
        let p = DecodePolicy::new("*x481".parse().unwrap(), &[], None);
        assert_eq!(p.target(1920, 1080), Some((854, 480)));
        // Scale floor.
        let p = DecodePolicy::new("16x16".parse().unwrap(), &[], None);
        assert_eq!(p.target(3840, 2160), Some((480, 270)));
    }

    #[test]
    fn odd_and_tiny_sources() {
        let p = DecodePolicy::new("320x320".parse().unwrap(), &[], None);
        assert_eq!(p.target(1, 1), None);
        assert_eq!(p.target(0, 1080), None);
        assert_eq!(p.target(1279, 719), Some((320, 178)));
    }
}
