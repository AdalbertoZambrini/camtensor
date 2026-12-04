//! A small ISO BMFF (MP4) writer for recorded clips: one video track, no
//! re-encoding, `moov` before `mdat` ("faststart").
//!
//! The caller keeps the compressed samples (refcounted buffers) and asks for
//! the file header once every sample is known:
//!
//! ```
//! use camtensor_bitstream::mp4::{FileInfo, SampleEntry, SampleInfo, TrackInfo, faststart_header};
//! # let jpeg_frames: Vec<Vec<u8>> = vec![vec![0xff, 0xd8, 0xff, 0xd9]; 3];
//! let track = TrackInfo { entry: SampleEntry::Jpeg, width: 640, height: 480 };
//! let samples: Vec<SampleInfo> = jpeg_frames
//!     .iter()
//!     .enumerate()
//!     .map(|(i, f)| SampleInfo { size: f.len() as u32, pts: i as i64 * 3600, keyframe: true })
//!     .collect();
//! let header = faststart_header(&track, &samples, &FileInfo::default()).unwrap();
//! let mut file = header;
//! for f in &jpeg_frames {
//!     file.extend_from_slice(f); // samples follow the header back to back
//! }
//! assert_eq!(&file[4..8], b"ftyp");
//! ```
//!
//! Scope: H.264 (`avc1` + `avcC`), H.265 (`hvc1` + `hvcC`) and Motion JPEG
//! (`mp4v` with object type 0x6C); 90 kHz media clock; samples in decode
//! order with presentation timestamps. Decode timestamps are derived from
//! the presentation timestamps (B-frames get composition offsets and an edit
//! list so that presentation starts at zero). One chunk holds every sample.
//! H.26x samples are written length-prefixed (4 bytes); use
//! [`sample_nals`] to convert Annex B access units.

use std::borrow::Cow;

use camtensor_core::Codec;

use crate::bits::remove_emulation_prevention;
use crate::{Error, Result, annexb, h264, h265};

/// Media timescale of the video track (the camtensor `pts` clock).
pub const TIMESCALE: u32 = 90_000;
/// Movie timescale (`mvhd`, `tkhd`, `elst` durations): milliseconds.
pub const MOVIE_TIMESCALE: u32 = 1000;
/// Seconds between 1904-01-01 (ISO BMFF epoch) and 1970-01-01.
const EPOCH_1904_OFFSET: u64 = 2_082_844_800;

/// Codec configuration of the track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SampleEntry {
    /// H.264: an `AVCDecoderConfigurationRecord` (see [`avcc_from_annexb`]).
    Avc {
        /// `avcC` payload.
        avcc: Vec<u8>,
    },
    /// H.265: an `HEVCDecoderConfigurationRecord` (see [`hvcc_from_annexb`]).
    Hevc {
        /// `hvcC` payload.
        hvcc: Vec<u8>,
    },
    /// Motion JPEG: every sample is a complete JPEG image.
    Jpeg,
}

impl SampleEntry {
    /// Builds the entry from the parameter sets found in `data` (Annex B,
    /// for example a keyframe with in-band parameter sets). For MJPEG,
    /// `data` is ignored.
    pub fn from_annexb(codec: Codec, data: &[u8]) -> Result<Self> {
        match codec {
            Codec::H264 => Ok(Self::Avc { avcc: avcc_from_annexb(data)? }),
            Codec::H265 => Ok(Self::Hevc { hvcc: hvcc_from_annexb(data)? }),
            Codec::Mjpeg => Ok(Self::Jpeg),
            Codec::RawVideo => Err(Error::Unsupported("raw video cannot be stored in MP4")),
        }
    }
}

/// The video track.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackInfo {
    /// Codec configuration.
    pub entry: SampleEntry,
    /// Display width in pixels.
    pub width: u32,
    /// Display height in pixels.
    pub height: u32,
}

/// One sample (access unit), in decode order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SampleInfo {
    /// Size in bytes as stored in `mdat` (length-prefixed for H.26x).
    pub size: u32,
    /// Presentation timestamp, 90 kHz ticks (any origin).
    pub pts: i64,
    /// Sync sample (IDR / IRAP / JPEG).
    pub keyframe: bool,
}

/// File-level information.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileInfo {
    /// Wall-clock time of the first presented frame (ns since the Unix
    /// epoch), written to `mvhd`/`tkhd`/`mdhd` (`creation_time`, seconds).
    pub creation_time_ns: Option<u64>,
    /// Text tags written as QuickTime `mdta` metadata (`moov/udta/meta`),
    /// shown by `ffprobe` as format tags, e.g.
    /// `("com.apple.quicktime.creationdate", "2026-12-01T10:00:00.040Z")`.
    pub tags: Vec<(String, String)>,
    /// Duration of the last sample in 90 kHz ticks (default: the previous
    /// sample's, or 1/25 s for a single sample).
    pub last_duration: Option<u32>,
}

/// Decode timeline derived from presentation timestamps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Timing {
    /// Decode timestamps relative to the first sample (strictly increasing).
    pub dts: Vec<i64>,
    /// Sample durations (decode deltas; the last one from `last_duration`).
    pub durations: Vec<u32>,
    /// Composition offsets (`pts - dts`, never negative).
    pub offsets: Vec<u32>,
    /// Media time of the first presented frame (edit list `media_time`).
    pub media_start: i64,
    /// Presentation duration in 90 kHz ticks (first frame shown to the end
    /// of the last one).
    pub duration: u64,
}

impl Timing {
    /// Derives decode timestamps from presentation timestamps in decode
    /// order. Without reordering `dts == pts`; with B-frames, `dts` is the
    /// sorted `pts` sequence shifted back by the reorder delay so that no
    /// composition offset is negative.
    pub fn from_pts(pts: &[i64], last_duration: Option<u32>) -> Self {
        let n = pts.len();
        if n == 0 {
            return Self {
                dts: Vec::new(),
                durations: Vec::new(),
                offsets: Vec::new(),
                media_start: 0,
                duration: 0,
            };
        }
        let mut sorted = pts.to_vec();
        sorted.sort_unstable();
        let shift = sorted.iter().zip(pts).map(|(s, p)| s - p).max().unwrap_or(0).max(0);
        let mut dts: Vec<i64> = sorted.iter().map(|s| s - shift).collect();
        for i in 1..n {
            if dts[i] <= dts[i - 1] {
                dts[i] = dts[i - 1] + 1; // duplicate timestamps
            }
        }
        let base = dts[0];
        for d in &mut dts {
            *d -= base;
        }
        let mut durations: Vec<u32> =
            dts.windows(2).map(|w| u32::try_from(w[1] - w[0]).unwrap_or(u32::MAX).max(1)).collect();
        let last = last_duration.or_else(|| durations.last().copied()).unwrap_or(3600).max(1);
        durations.push(last);
        let offsets: Vec<u32> = pts
            .iter()
            .zip(&dts)
            .map(|(p, d)| u32::try_from((p - base - d).max(0)).unwrap_or(u32::MAX))
            .collect();
        let presented: Vec<i64> = dts.iter().zip(&offsets).map(|(d, o)| d + *o as i64).collect();
        let media_start = presented.iter().copied().min().unwrap_or(0);
        let end = presented.iter().zip(&durations).map(|(p, d)| p + *d as i64).max().unwrap_or(0);
        Self { dts, durations, offsets, media_start, duration: (end - media_start).max(0) as u64 }
    }
}

/// Builds `ftyp` + `moov` + the `mdat` header for `samples`, whose payloads
/// must follow the returned bytes back to back, in order.
pub fn faststart_header(
    track: &TrackInfo,
    samples: &[SampleInfo],
    info: &FileInfo,
) -> Result<Vec<u8>> {
    if samples.is_empty() {
        return Err(Error::Invalid("mp4: no samples"));
    }
    if track.width == 0 || track.height == 0 || track.width > 65535 || track.height > 65535 {
        return Err(Error::Invalid("mp4: bad track size"));
    }
    let payload: u64 = samples.iter().map(|s| u64::from(s.size)).sum();
    let large = payload + 8 > u64::from(u32::MAX);
    let mdat_header = if large { 16 } else { 8 };
    let timing =
        Timing::from_pts(&samples.iter().map(|s| s.pts).collect::<Vec<_>>(), info.last_duration);
    let mut ftyp = Vec::new();
    write_ftyp(&mut ftyp, &track.entry);
    // The chunk offset depends on the size of `moov`, which does not depend
    // on the offset's value: build once to measure, then for real.
    let probe = moov(track, samples, &timing, info, 0, large);
    let offset = (ftyp.len() + probe.len() + mdat_header) as u64;
    let moov = moov(track, samples, &timing, info, offset, large);
    debug_assert_eq!(moov.len(), probe.len());
    let mut out = ftyp;
    out.extend_from_slice(&moov);
    if large {
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&(payload + 16).to_be_bytes());
    } else {
        out.extend_from_slice(&((payload + 8) as u32).to_be_bytes());
        out.extend_from_slice(b"mdat");
    }
    Ok(out)
}

/// The NAL units of an Annex B access unit that belong in an MP4 sample:
/// everything except parameter sets (carried by the sample entry), access
/// unit delimiters and filler data. Each is written as a 4-byte big-endian
/// length followed by the NAL unit; see [`sample_size`].
pub fn sample_nals(codec: Codec, annexb: &[u8]) -> impl Iterator<Item = &[u8]> {
    annexb::nal_units(annexb).filter(move |n| match codec {
        Codec::H264 => !matches!(
            h264::nal_unit_type(n),
            Some(h264::NAL_SPS | h264::NAL_PPS | h264::NAL_AUD | h264::NAL_FILLER | 13 | 15)
        ),
        Codec::H265 => !matches!(
            h265::nal_unit_type(n),
            Some(h265::NAL_VPS | h265::NAL_SPS | h265::NAL_PPS | h265::NAL_AUD | 38)
        ),
        _ => true,
    })
}

/// Size of the MP4 sample built from `annexb` (see [`sample_nals`]); the
/// JPEG image itself for MJPEG.
pub fn sample_size(codec: Codec, annexb: &[u8]) -> usize {
    match codec {
        Codec::H264 | Codec::H265 => sample_nals(codec, annexb).map(|n| 4 + n.len()).sum(),
        _ => annexb.len(),
    }
}

/// Builds an `AVCDecoderConfigurationRecord` from the SPS and PPS NAL units
/// found in `annexb` (duplicates removed, order kept).
pub fn avcc_from_annexb(annexb: &[u8]) -> Result<Vec<u8>> {
    let mut sps: Vec<&[u8]> = Vec::new();
    let mut pps: Vec<&[u8]> = Vec::new();
    for n in annexb::nal_units(annexb) {
        match h264::nal_unit_type(n) {
            Some(h264::NAL_SPS) if !sps.contains(&n) => sps.push(n),
            Some(h264::NAL_PPS) if !pps.contains(&n) => pps.push(n),
            _ => {}
        }
    }
    let first = *sps.first().ok_or(Error::Invalid("avcC: no SPS"))?;
    if pps.is_empty() {
        return Err(Error::Invalid("avcC: no PPS"));
    }
    if first.len() < 4 || sps.len() > 31 || pps.len() > 255 {
        return Err(Error::Invalid("avcC: bad parameter sets"));
    }
    let parsed = h264::Sps::parse(first)?;
    let mut out = vec![1, first[1], first[2], first[3], 0xff, 0xe0 | sps.len() as u8];
    for s in &sps {
        push_sized16(&mut out, s)?;
    }
    out.push(pps.len() as u8);
    for p in &pps {
        push_sized16(&mut out, p)?;
    }
    if matches!(first[1], 100 | 110 | 122 | 144) {
        // High profiles: chroma format and bit depths (14496-15 5.3.3.1.2).
        out.push(0xfc | (parsed.chroma_format_idc & 3));
        out.push(0xf8 | (parsed.bit_depth_luma.saturating_sub(8) & 7));
        out.push(0xf8 | (parsed.bit_depth_chroma.saturating_sub(8) & 7));
        out.push(0); // numOfSequenceParameterSetExt
    }
    Ok(out)
}

/// Builds an `HEVCDecoderConfigurationRecord` from the VPS, SPS and PPS NAL
/// units found in `annexb`.
pub fn hvcc_from_annexb(annexb: &[u8]) -> Result<Vec<u8>> {
    let mut arrays: [(u8, Vec<&[u8]>); 3] =
        [(h265::NAL_VPS, Vec::new()), (h265::NAL_SPS, Vec::new()), (h265::NAL_PPS, Vec::new())];
    for n in annexb::nal_units(annexb) {
        if let Some(t) = h265::nal_unit_type(n)
            && let Some((_, list)) = arrays.iter_mut().find(|(k, _)| *k == t)
            && !list.contains(&n)
        {
            list.push(n);
        }
    }
    if arrays.iter().any(|(_, l)| l.is_empty()) {
        return Err(Error::Invalid("hvcC: VPS, SPS and PPS are required"));
    }
    let sps_nal = arrays[1].1[0];
    let parsed = h265::Sps::parse(sps_nal)?;
    // General profile_tier_level, byte aligned right after the first SPS byte.
    let rbsp: Cow<'_, [u8]> = remove_emulation_prevention(&sps_nal[2..]);
    if rbsp.len() < 13 {
        return Err(Error::Truncated);
    }
    let temporal_nested = rbsp[0] & 1;
    let ptl = &rbsp[1..13];
    let mut out = Vec::with_capacity(64);
    out.push(1);
    out.extend_from_slice(ptl); // space/tier/profile, compat (4), constraints (6), level
    out.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc = 0
    out.push(0xfc); // parallelismType = 0 (unknown)
    out.push(0xfc | (parsed.chroma_format_idc & 3));
    out.push(0xf8 | (parsed.bit_depth_luma.saturating_sub(8) & 7));
    out.push(0xf8 | (parsed.bit_depth_chroma.saturating_sub(8) & 7));
    out.extend_from_slice(&[0, 0]); // avgFrameRate unknown
    // constantFrameRate 0, numTemporalLayers, temporalIdNested, lengthSizeMinusOne 3
    out.push(((parsed.max_sub_layers & 7) << 3) | (temporal_nested << 2) | 3);
    out.push(arrays.len() as u8);
    for (t, nals) in &arrays {
        out.push(0x80 | t); // array_completeness = 1
        out.extend_from_slice(&(nals.len() as u16).to_be_bytes());
        for n in nals {
            push_sized16(&mut out, n)?;
        }
    }
    Ok(out)
}

fn push_sized16(out: &mut Vec<u8>, data: &[u8]) -> Result<()> {
    let len = u16::try_from(data.len()).map_err(|_| Error::Invalid("parameter set too large"))?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(data);
    Ok(())
}

// ---------------------------------------------------------------- boxes ---

fn bx(out: &mut Vec<u8>, kind: &[u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    let start = out.len();
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(kind);
    body(out);
    let size = (out.len() - start) as u32;
    out[start..start + 4].copy_from_slice(&size.to_be_bytes());
}

fn full(
    out: &mut Vec<u8>,
    kind: &[u8; 4],
    version: u8,
    flags: u32,
    body: impl FnOnce(&mut Vec<u8>),
) {
    bx(out, kind, |o| {
        o.extend_from_slice(&((u32::from(version) << 24) | (flags & 0x00ff_ffff)).to_be_bytes());
        body(o);
    });
}

fn u16be(o: &mut Vec<u8>, v: u16) {
    o.extend_from_slice(&v.to_be_bytes());
}
fn u32be(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_be_bytes());
}
fn u64be(o: &mut Vec<u8>, v: u64) {
    o.extend_from_slice(&v.to_be_bytes());
}

const MATRIX: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];

fn write_ftyp(out: &mut Vec<u8>, entry: &SampleEntry) {
    bx(out, b"ftyp", |o| {
        o.extend_from_slice(b"isom");
        u32be(o, 0x200);
        o.extend_from_slice(b"isomiso2");
        match entry {
            SampleEntry::Avc { .. } => o.extend_from_slice(b"avc1"),
            SampleEntry::Hevc { .. } => o.extend_from_slice(b"hvc1"),
            SampleEntry::Jpeg => {}
        }
        o.extend_from_slice(b"mp41");
    });
}

/// Seconds since 1904 for `mvhd` & co.
fn mp4_time(info: &FileInfo) -> u64 {
    info.creation_time_ns.map_or(0, |ns| ns / 1_000_000_000 + EPOCH_1904_OFFSET)
}

fn moov(
    track: &TrackInfo,
    samples: &[SampleInfo],
    timing: &Timing,
    info: &FileInfo,
    chunk_offset: u64,
    co64: bool,
) -> Vec<u8> {
    let time = mp4_time(info);
    let movie_duration =
        (timing.duration * u64::from(MOVIE_TIMESCALE)).div_ceil(u64::from(TIMESCALE));
    let media_duration: u64 = timing.durations.iter().map(|d| u64::from(*d)).sum();
    let v1 = time > u64::from(u32::MAX)
        || movie_duration > u64::from(u32::MAX)
        || media_duration > u64::from(u32::MAX);
    let version = u8::from(v1);
    let times = |o: &mut Vec<u8>| {
        if v1 {
            u64be(o, time);
            u64be(o, time);
        } else {
            u32be(o, time as u32);
            u32be(o, time as u32);
        }
    };
    let dur = |o: &mut Vec<u8>, d: u64| {
        if v1 { u64be(o, d) } else { u32be(o, d as u32) }
    };
    let mut out = Vec::with_capacity(1024 + samples.len() * 12);
    bx(&mut out, b"moov", |o| {
        full(o, b"mvhd", version, 0, |o| {
            times(o);
            u32be(o, MOVIE_TIMESCALE);
            dur(o, movie_duration);
            u32be(o, 0x0001_0000); // rate 1.0
            u16be(o, 0x0100); // volume 1.0
            o.extend_from_slice(&[0; 10]);
            MATRIX.iter().for_each(|m| u32be(o, *m));
            o.extend_from_slice(&[0; 24]); // pre_defined
            u32be(o, 2); // next_track_ID
        });
        bx(o, b"trak", |o| {
            full(o, b"tkhd", version, 3, |o| {
                times(o);
                u32be(o, 1); // track_ID
                u32be(o, 0);
                dur(o, movie_duration);
                o.extend_from_slice(&[0; 8]);
                u16be(o, 0); // layer
                u16be(o, 0); // alternate_group
                u16be(o, 0); // volume
                u16be(o, 0);
                MATRIX.iter().for_each(|m| u32be(o, *m));
                u32be(o, track.width << 16);
                u32be(o, track.height << 16);
            });
            if timing.media_start != 0 {
                bx(o, b"edts", |o| {
                    let wide = timing.media_start > i64::from(i32::MAX) || v1;
                    full(o, b"elst", u8::from(wide), 0, |o| {
                        u32be(o, 1);
                        if wide {
                            u64be(o, movie_duration);
                            u64be(o, timing.media_start as u64);
                        } else {
                            u32be(o, movie_duration as u32);
                            u32be(o, timing.media_start as u32);
                        }
                        u32be(o, 0x0001_0000); // media_rate 1.0
                    });
                });
            }
            bx(o, b"mdia", |o| {
                full(o, b"mdhd", version, 0, |o| {
                    times(o);
                    u32be(o, TIMESCALE);
                    dur(o, media_duration);
                    u16be(o, 0x55c4); // 'und'
                    u16be(o, 0);
                });
                full(o, b"hdlr", 0, 0, |o| {
                    u32be(o, 0);
                    o.extend_from_slice(b"vide");
                    o.extend_from_slice(&[0; 12]);
                    o.extend_from_slice(b"VideoHandler\0");
                });
                bx(o, b"minf", |o| {
                    full(o, b"vmhd", 0, 1, |o| o.extend_from_slice(&[0; 8]));
                    bx(o, b"dinf", |o| {
                        full(o, b"dref", 0, 0, |o| {
                            u32be(o, 1);
                            full(o, b"url ", 0, 1, |_| {});
                        });
                    });
                    stbl(o, track, samples, timing, chunk_offset, co64);
                });
            });
        });
        if !info.tags.is_empty() {
            bx(o, b"udta", |o| write_mdta(o, &info.tags));
        }
    });
    out
}

fn stbl(
    o: &mut Vec<u8>,
    track: &TrackInfo,
    samples: &[SampleInfo],
    timing: &Timing,
    chunk_offset: u64,
    co64: bool,
) {
    bx(o, b"stbl", |o| {
        full(o, b"stsd", 0, 0, |o| {
            u32be(o, 1);
            let kind = match track.entry {
                SampleEntry::Avc { .. } => b"avc1",
                SampleEntry::Hevc { .. } => b"hvc1",
                SampleEntry::Jpeg => b"mp4v",
            };
            bx(o, kind, |o| {
                o.extend_from_slice(&[0; 6]);
                u16be(o, 1); // data_reference_index
                o.extend_from_slice(&[0; 16]); // pre_defined, reserved
                u16be(o, track.width as u16);
                u16be(o, track.height as u16);
                u32be(o, 0x0048_0000); // 72 dpi
                u32be(o, 0x0048_0000);
                u32be(o, 0);
                u16be(o, 1); // frame_count
                let mut name = [0u8; 32];
                let label = b"camtensor";
                name[0] = label.len() as u8;
                name[1..=label.len()].copy_from_slice(label);
                o.extend_from_slice(&name);
                u16be(o, 0x0018); // depth
                u16be(o, 0xffff); // pre_defined = -1
                match &track.entry {
                    SampleEntry::Avc { avcc } => bx(o, b"avcC", |o| o.extend_from_slice(avcc)),
                    SampleEntry::Hevc { hvcc } => bx(o, b"hvcC", |o| o.extend_from_slice(hvcc)),
                    SampleEntry::Jpeg => write_jpeg_esds(o, samples),
                }
            });
        });
        full(o, b"stts", 0, 0, |o| {
            let runs = runs(&timing.durations);
            u32be(o, runs.len() as u32);
            for (count, delta) in runs {
                u32be(o, count);
                u32be(o, delta);
            }
        });
        if timing.offsets.iter().any(|&c| c != 0) {
            full(o, b"ctts", 0, 0, |o| {
                let runs = runs(&timing.offsets);
                u32be(o, runs.len() as u32);
                for (count, off) in runs {
                    u32be(o, count);
                    u32be(o, off);
                }
            });
        }
        if samples.iter().any(|s| !s.keyframe) {
            full(o, b"stss", 0, 0, |o| {
                let keys: Vec<u32> = samples
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.keyframe)
                    .map(|(i, _)| i as u32 + 1)
                    .collect();
                u32be(o, keys.len() as u32);
                keys.iter().for_each(|k| u32be(o, *k));
            });
        }
        full(o, b"stsc", 0, 0, |o| {
            u32be(o, 1);
            u32be(o, 1); // first_chunk
            u32be(o, samples.len() as u32); // samples_per_chunk
            u32be(o, 1); // sample_description_index
        });
        full(o, b"stsz", 0, 0, |o| {
            u32be(o, 0);
            u32be(o, samples.len() as u32);
            samples.iter().for_each(|s| u32be(o, s.size));
        });
        if co64 {
            full(o, b"co64", 0, 0, |o| {
                u32be(o, 1);
                u64be(o, chunk_offset);
            });
        } else {
            full(o, b"stco", 0, 0, |o| {
                u32be(o, 1);
                u32be(o, chunk_offset as u32);
            });
        }
    });
}

/// `esds` for Motion JPEG in `mp4v` (object type 0x6C, ISO/IEC 10918-1).
fn write_jpeg_esds(o: &mut Vec<u8>, samples: &[SampleInfo]) {
    let max = samples.iter().map(|s| s.size).max().unwrap_or(0);
    full(o, b"esds", 0, 0, |o| {
        // DecoderConfigDescriptor (13 bytes) + SLConfigDescriptor (3 bytes).
        let dcd_len = 13u8;
        o.extend_from_slice(&[0x03, 3 + 2 + dcd_len + 3, 0x00, 0x01, 0x00]);
        o.extend_from_slice(&[0x04, dcd_len, 0x6c, 0x11]);
        let buf = max.min(0x00ff_ffff);
        o.extend_from_slice(&buf.to_be_bytes()[1..]);
        u32be(o, 0); // maxBitrate unknown
        u32be(o, 0); // avgBitrate unknown
        o.extend_from_slice(&[0x06, 0x01, 0x02]);
    });
}

/// QuickTime metadata (`meta` with an `mdta` handler, `keys` and `ilst`).
fn write_mdta(o: &mut Vec<u8>, tags: &[(String, String)]) {
    full(o, b"meta", 0, 0, |o| {
        full(o, b"hdlr", 0, 0, |o| {
            u32be(o, 0);
            o.extend_from_slice(b"mdta");
            o.extend_from_slice(&[0; 12]);
            o.push(0);
        });
        full(o, b"keys", 0, 0, |o| {
            u32be(o, tags.len() as u32);
            for (k, _) in tags {
                u32be(o, 8 + k.len() as u32);
                o.extend_from_slice(b"mdta");
                o.extend_from_slice(k.as_bytes());
            }
        });
        bx(o, b"ilst", |o| {
            for (i, (_, v)) in tags.iter().enumerate() {
                bx(o, &(i as u32 + 1).to_be_bytes(), |o| {
                    bx(o, b"data", |o| {
                        u32be(o, 1); // UTF-8
                        u32be(o, 0); // locale
                        o.extend_from_slice(v.as_bytes());
                    });
                });
            }
        });
    });
}

/// Run-length encoding `(count, value)`.
fn runs(v: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &x in v {
        match out.last_mut() {
            Some((n, y)) if *y == x => *n += 1,
            _ => out.push((1, x)),
        }
    }
    out
}

// ---------------------------------------------------------------- tests ---

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annexb::{AvcConfig, HevcConfig};
    use crate::testdata::*;

    /// Minimal box parser for the tests: `(type, payload range)` children.
    fn children(
        buf: &[u8],
        range: std::ops::Range<usize>,
    ) -> Vec<([u8; 4], std::ops::Range<usize>)> {
        let mut out = Vec::new();
        let mut i = range.start;
        while i + 8 <= range.end {
            let size = u32::from_be_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
            let kind: [u8; 4] = buf[i + 4..i + 8].try_into().unwrap();
            let (hdr, size) = if size == 1 {
                (16, u64::from_be_bytes(buf[i + 8..i + 16].try_into().unwrap()) as usize)
            } else {
                (8, size)
            };
            assert!(size >= hdr && i + size <= range.end, "box {:?} overflows", kind);
            out.push((kind, i + hdr..i + size));
            i += size;
        }
        assert_eq!(i, range.end, "trailing bytes");
        out
    }

    fn find(
        buf: &[u8],
        range: std::ops::Range<usize>,
        path: &[&[u8; 4]],
    ) -> std::ops::Range<usize> {
        let mut r = range;
        for (depth, p) in path.iter().enumerate() {
            let kids = children(buf, r.clone());
            r = kids
                .into_iter()
                .find(|(k, _)| k == *p)
                .unwrap_or_else(|| panic!("missing {:?} at depth {depth}", std::str::from_utf8(*p)))
                .1;
            // Skip FullBox headers and fixed fields of container-like boxes.
            if *p == b"stsd" || *p == b"dref" {
                r.start += 8;
            } else if *p == b"meta" {
                r.start += 4;
            }
        }
        r
    }

    fn u32_at(b: &[u8], i: usize) -> u32 {
        u32::from_be_bytes(b[i..i + 4].try_into().unwrap())
    }

    fn h264_params() -> Vec<u8> {
        let mut ed = vec![0, 0, 0, 1];
        ed.extend(hex(H264_720P_SPS));
        ed.extend([0, 0, 1]);
        ed.extend(hex(H264_720P_PPS));
        ed
    }

    fn h265_params() -> Vec<u8> {
        let mut ed = Vec::new();
        for p in [H265_720P_VPS, H265_720P_SPS, H265_720P_PPS] {
            ed.extend([0, 0, 0, 1]);
            ed.extend(hex(p));
        }
        ed
    }

    #[test]
    fn avcc_round_trip() {
        let mut ed = h264_params();
        ed.extend([0, 0, 0, 1]);
        ed.extend(hex(H264_720P_SPS)); // duplicate: kept once
        let rec = avcc_from_annexb(&ed).unwrap();
        let c = AvcConfig::parse(&rec).unwrap();
        assert_eq!((c.profile, c.level, c.length_size), (100, 31, 4));
        assert_eq!(c.sps, vec![&hex(H264_720P_SPS)[..]]);
        assert_eq!(c.pps, vec![&hex(H264_720P_PPS)[..]]);
        // High profile extension: 4:2:0, 8-bit.
        assert_eq!(&rec[rec.len() - 4..], &[0xfd, 0xf8, 0xf8, 0]);
        assert!(avcc_from_annexb(&[0, 0, 1, 0x65, 0x88]).is_err());
    }

    #[test]
    fn hvcc_round_trip() {
        let rec = hvcc_from_annexb(&h265_params()).unwrap();
        let c = HevcConfig::parse(&rec).unwrap();
        assert_eq!((c.profile, c.tier, c.level, c.length_size), (1, false, 93, 4));
        let types: Vec<u8> = c.arrays.iter().map(|(t, _)| *t).collect();
        assert_eq!(types, vec![32, 33, 34]);
        assert_eq!(c.arrays[1].1, vec![&hex(H265_720P_SPS)[..]]);
        // chroma 4:2:0, 8-bit, one temporal layer, nested, 4-byte lengths
        assert_eq!(rec[16], 0xfd);
        assert_eq!((rec[17], rec[18]), (0xf8, 0xf8));
        assert_eq!(rec[21] & 0x3b, 0b0000_1011);
        assert!(hvcc_from_annexb(&h264_params()).is_err());
    }

    #[test]
    fn sample_conversion_strips_parameter_sets() {
        let mut au = h264_params();
        au.extend([0, 0, 0, 1, 0x09, 0xf0]); // AUD
        au.extend([0, 0, 1, 0x06, 5, 1, 0xaa, 0x80]); // SEI
        au.extend([0, 0, 0, 1, 0x65, 0x88, 0x84, 0x00, 0x10]); // IDR slice
        let nals: Vec<&[u8]> = sample_nals(Codec::H264, &au).collect();
        assert_eq!(nals.len(), 2);
        assert_eq!(nals[0][0], 0x06);
        assert_eq!(nals[1], &[0x65, 0x88, 0x84, 0x00, 0x10]);
        assert_eq!(sample_size(Codec::H264, &au), 4 + 5 + 4 + 5);
        assert_eq!(sample_size(Codec::Mjpeg, &au), au.len());
    }

    #[test]
    fn timing_without_reordering() {
        let pts = [1000, 4600, 8200, 11800];
        let t = Timing::from_pts(&pts, None);
        assert_eq!(t.dts, vec![0, 3600, 7200, 10800]);
        assert_eq!(t.durations, vec![3600; 4]);
        assert_eq!(t.offsets, vec![0; 4]);
        assert_eq!((t.media_start, t.duration), (0, 14400));
        // A gap is a long sample; the last duration can be given.
        let t = Timing::from_pts(&[0, 3600, 90_000], Some(1800));
        assert_eq!(t.durations, vec![3600, 86_400, 1800]);
        assert_eq!(t.duration, 91_800);
    }

    #[test]
    fn timing_with_b_frames() {
        // Decode order I0 P3 B1 B2 P6 B4 B5 (in frames of 3600 ticks).
        let f = |v: &[i64]| v.iter().map(|x| 90_000 + x * 3600).collect::<Vec<_>>();
        let pts = f(&[0, 3, 1, 2, 6, 4, 5]);
        let t = Timing::from_pts(&pts, None);
        // dts strictly increasing, pts = dts + offset (relative), offsets >= 0
        assert!(t.dts.windows(2).all(|w| w[1] > w[0]));
        for i in 0..pts.len() {
            assert_eq!(t.dts[i] + t.offsets[i] as i64, pts[i] - pts[0] + t.media_start);
        }
        assert_eq!(t.media_start, 3600); // one frame of reorder delay
        assert_eq!(t.duration, 7 * 3600);
        // Duplicate pts still give increasing dts.
        let t = Timing::from_pts(&[0, 0, 3600], None);
        assert!(t.dts.windows(2).all(|w| w[1] > w[0]));
    }

    fn samples(n: usize, gop: usize) -> Vec<SampleInfo> {
        (0..n)
            .map(|i| SampleInfo {
                size: 100 + i as u32,
                pts: i as i64 * 3600,
                keyframe: i % gop == 0,
            })
            .collect()
    }

    #[test]
    fn box_structure_and_sample_tables() {
        let track = TrackInfo {
            entry: SampleEntry::from_annexb(Codec::H264, &h264_params()).unwrap(),
            width: 1280,
            height: 720,
        };
        let s = samples(50, 25);
        let info = FileInfo {
            creation_time_ns: Some(1_796_119_200_040_000_000),
            tags: vec![("camtensor.stream".into(), "cam1".into())],
            last_duration: None,
        };
        let hdr = faststart_header(&track, &s, &info).unwrap();
        let payload: usize = s.iter().map(|x| x.size as usize).sum();
        let mut file = hdr.clone();
        file.resize(hdr.len() + payload, 0xab);
        let top: Vec<[u8; 4]> = children(&file, 0..file.len()).iter().map(|c| c.0).collect();
        assert_eq!(top, vec![*b"ftyp", *b"moov", *b"mdat"]);

        let all = 0..file.len();
        let mvhd = find(&file, all.clone(), &[b"moov", b"mvhd"]);
        let ct = u32_at(&file, mvhd.start + 4) as u64;
        assert_eq!(ct, 1_796_119_200 + EPOCH_1904_OFFSET);
        assert_eq!(u32_at(&file, mvhd.start + 12), MOVIE_TIMESCALE);
        assert_eq!(u32_at(&file, mvhd.start + 16), 2000); // 50 frames at 25 fps
        let stbl = [b"moov", b"trak", b"mdia", b"minf", b"stbl"];
        let at = |p: &[u8; 4]| {
            let mut path: Vec<&[u8; 4]> = stbl.to_vec();
            path.push(p);
            find(&file, all.clone(), &path)
        };
        let stts = at(b"stts");
        assert_eq!(&file[stts.start + 4..stts.end], &[0, 0, 0, 1, 0, 0, 0, 50, 0, 0, 0x0e, 0x10]);
        let stss = at(b"stss");
        assert_eq!(u32_at(&file, stss.start + 4), 2);
        assert_eq!((u32_at(&file, stss.start + 8), u32_at(&file, stss.start + 12)), (1, 26));
        let stsz = at(b"stsz");
        assert_eq!(u32_at(&file, stsz.start + 8), 50);
        assert_eq!(u32_at(&file, stsz.start + 12), 100);
        let stco = at(b"stco");
        let off = u32_at(&file, stco.start + 8) as usize;
        assert_eq!(off, hdr.len(), "chunk offset points at the first sample");
        let stsd = at(b"stsd");
        let entry = children(&file, stsd.clone());
        assert_eq!(&entry[0].0, b"avc1");
        let avc1 = entry[0].1.clone();
        let kids = children(&file, avc1.start + 78..avc1.end);
        assert_eq!(&kids[0].0, b"avcC");
        assert!(AvcConfig::parse(&file[kids[0].1.clone()]).is_ok());
        assert!(children(&file, stbl_range(&file)).iter().all(|(k, _)| k != b"ctts"));
        // No edit list without reordering; metadata keys present.
        let trak = find(&file, all.clone(), &[b"moov", b"trak"]);
        assert!(children(&file, trak).iter().all(|(k, _)| k != b"edts"));
        let keys = find(&file, all.clone(), &[b"moov", b"udta", b"meta", b"keys"]);
        assert_eq!(&file[keys.start + 12..keys.start + 16], b"mdta");
        assert_eq!(&file[keys.start + 16..keys.end], b"camtensor.stream");
    }

    fn stbl_range(file: &[u8]) -> std::ops::Range<usize> {
        find(file, 0..file.len(), &[b"moov", b"trak", b"mdia", b"minf", b"stbl"])
    }

    #[test]
    fn b_frames_get_ctts_and_edit_list() {
        let track = TrackInfo {
            entry: SampleEntry::from_annexb(Codec::H265, &h265_params()).unwrap(),
            width: 1280,
            height: 720,
        };
        let order = [0i64, 3, 1, 2, 6, 4, 5];
        let s: Vec<SampleInfo> = order
            .iter()
            .enumerate()
            .map(|(i, p)| SampleInfo { size: 10, pts: p * 3600, keyframe: i == 0 })
            .collect();
        let hdr = faststart_header(&track, &s, &FileInfo::default()).unwrap();
        let mut file = hdr.clone();
        file.resize(hdr.len() + 70, 0);
        let st = stbl_range(&file);
        let kinds: Vec<[u8; 4]> = children(&file, st.clone()).iter().map(|c| c.0).collect();
        assert!(kinds.contains(b"ctts") && kinds.contains(b"stss"));
        let stsd =
            find(&file, 0..file.len(), &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"]);
        assert_eq!(&children(&file, stsd)[0].0, b"hvc1");
        let elst = find(&file, 0..file.len(), &[b"moov", b"trak", b"edts", b"elst"]);
        assert_eq!(u32_at(&file, elst.start + 4), 1);
        assert_eq!(u32_at(&file, elst.start + 12), 3600, "media_time = reorder delay");
    }

    #[test]
    fn jpeg_and_large_files() {
        let track = TrackInfo { entry: SampleEntry::Jpeg, width: 640, height: 360 };
        let s = samples(3, 1);
        let hdr = faststart_header(&track, &s, &FileInfo::default()).unwrap();
        let mut file = hdr.clone();
        file.resize(hdr.len() + 303, 0);
        let st = stbl_range(&file);
        let kinds: Vec<[u8; 4]> = children(&file, st).iter().map(|c| c.0).collect();
        assert!(!kinds.contains(b"stss"), "all samples are sync samples");
        let stsd =
            find(&file, 0..file.len(), &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"]);
        let e = children(&file, stsd);
        assert_eq!(&e[0].0, b"mp4v");
        let esds = children(&file, e[0].1.start + 78..e[0].1.end);
        assert_eq!(&esds[0].0, b"esds");
        assert_eq!(file[esds[0].1.start + 4 + 7], 0x6c);

        // > 4 GiB of payload: 64-bit mdat size and chunk offset.
        let big: Vec<SampleInfo> = (0..3)
            .map(|i| SampleInfo { size: 2_000_000_000, pts: i * 3600, keyframe: true })
            .collect();
        let hdr = faststart_header(&track, &big, &FileInfo::default()).unwrap();
        assert_eq!(&hdr[hdr.len() - 12..hdr.len() - 8], b"mdat");
        assert_eq!(u32_at(&hdr, hdr.len() - 16), 1);
        let moov = children(&hdr, 0..hdr.len() - 16);
        let st = find(&hdr, moov[1].1.clone(), &[b"trak", b"mdia", b"minf", b"stbl"]);
        assert!(children(&hdr, st).iter().any(|(k, _)| k == b"co64"));

        assert!(faststart_header(&track, &[], &FileInfo::default()).is_err());
        let bad = TrackInfo { width: 0, ..track };
        assert!(faststart_header(&bad, &s, &FileInfo::default()).is_err());
    }
}
