//! NVDEC decoder tests on bitstreams generated with ffmpeg.
//!
//! Skipped (with a message) when NVDEC or ffmpeg is unavailable. ffmpeg is
//! taken from `CAMTENSOR_FFMPEG` or the default developer path below.
#![cfg(feature = "nvdec")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use bytes::Bytes;
use camtensor_core::{
    Affine2, Codec, ColorMatrix, ColorRange, DType, DecodePolicy, DecodeSize, EncodedPacket, Error,
    Frame, FrameData, FrameDesc, Normalize, OutputConfig, PixelFormat, StreamParams, TensorSpec,
};
use camtensor_cuda::nvdec::LentSurface;
use camtensor_cuda::{CudaDevice, CudaEvent, CudaStream, DeviceBuffer, Preprocessor, SourceImage};
use camtensor_decode::Decoder;
use camtensor_decode::nvdec::NvdecDecoder;

const DEFAULT_FFMPEG: &str = r"C:\mediamtx-ffmpeg\ffmpeg\bin\ffmpeg.exe";

fn ffmpeg() -> Option<PathBuf> {
    let p = std::env::var_os("CAMTENSOR_FFMPEG")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_FFMPEG));
    p.exists().then_some(p)
}

/// Returns ffmpeg when both it and NVDEC are usable.
fn setup() -> Option<PathBuf> {
    if !camtensor_cuda::nvdec::is_available() {
        eprintln!("skipping: NVDEC not available");
        return None;
    }
    let f = ffmpeg();
    if f.is_none() {
        eprintln!("skipping: ffmpeg not found (set CAMTENSOR_FFMPEG)");
    }
    f
}

fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("nvdec-{name}"))
}

/// Runs ffmpeg with `args` (output path last) unless the output exists.
fn generate(ffmpeg: &Path, name: &str, args: &[&str]) -> PathBuf {
    // Tests run in parallel and share media files: generate under a lock
    // into a temporary name, then rename.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let out = tmp(name);
    if !out.exists() {
        let ext = out.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_default();
        let part = out.with_extension(format!("part.{ext}"));
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-y", "-loglevel", "error"]).args(args);
        let st = cmd.arg(&part).status().expect("run ffmpeg");
        assert!(st.success(), "ffmpeg failed for {name}");
        std::fs::rename(&part, &out).unwrap();
    }
    out
}

fn testsrc(size: &str, frames: u32) -> String {
    format!("testsrc2=size={size}:rate=25:duration={}", frames as f64 / 25.0)
}

fn h264(ff: &Path, name: &str, size: &str, frames: u32, extra: &[&str]) -> Vec<u8> {
    let src = testsrc(size, frames);
    let mut args =
        vec!["-f", "lavfi", "-i", &src, "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p"];
    args.extend_from_slice(extra);
    args.extend_from_slice(&["-bsf:v", "h264_mp4toannexb", "-f", "h264"]);
    std::fs::read(generate(ff, name, &args)).unwrap()
}

fn h265(ff: &Path, name: &str, size: &str, frames: u32, pix_fmt: &str) -> Vec<u8> {
    let src = testsrc(size, frames);
    let args = [
        "-f",
        "lavfi",
        "-i",
        &src,
        "-c:v",
        "libx265",
        "-pix_fmt",
        pix_fmt,
        "-x265-params",
        "keyint=25:bframes=0:log-level=error",
        "-f",
        "hevc",
    ];
    std::fs::read(generate(ff, name, &args)).unwrap()
}

/// Decodes `input` with ffmpeg to raw NV12 frames.
fn ffmpeg_nv12(ff: &Path, input: &Path, name: &str) -> Vec<u8> {
    let i = input.to_string_lossy().into_owned();
    std::fs::read(generate(ff, name, &["-i", &i, "-f", "rawvideo", "-pix_fmt", "nv12"])).unwrap()
}

/// Splits an Annex B stream into access units.
fn split_annexb(data: &[u8], codec: Codec) -> Vec<Vec<u8>> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut aus: Vec<Vec<u8>> = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    let mut cur_has_vcl = false;
    for (k, &s) in starts.iter().enumerate() {
        let mut end = starts.get(k + 1).map(|&n| n - 3).unwrap_or(data.len());
        while end > s && data[end - 1] == 0 {
            end -= 1;
        }
        let nal = &data[s..end];
        if nal.is_empty() {
            continue;
        }
        let (vcl, first_slice, au_start) = match codec {
            Codec::H264 => {
                let t = nal[0] & 0x1f;
                let vcl = (1..=5).contains(&t);
                (vcl, vcl && nal.len() > 1 && nal[1] & 0x80 != 0, matches!(t, 6..=9 | 14..=18))
            }
            _ => {
                let t = (nal[0] >> 1) & 0x3f;
                let vcl = t < 32;
                (
                    vcl,
                    vcl && nal.len() > 2 && nal[2] & 0x80 != 0,
                    matches!(t, 32..=35 | 39 | 41..=44 | 48..=55),
                )
            }
        };
        if cur_has_vcl && ((vcl && first_slice) || (!vcl && au_start)) {
            aus.push(std::mem::take(&mut cur));
            cur_has_vcl = false;
        }
        cur.extend_from_slice(&[0, 0, 0, 1]);
        cur.extend_from_slice(nal);
        cur_has_vcl |= vcl;
    }
    if !cur.is_empty() {
        aus.push(cur);
    }
    aus
}

/// Splits concatenated JPEG images (as written by `-f mjpeg`).
fn split_jpeg(data: &[u8]) -> Vec<Vec<u8>> {
    let mut starts: Vec<usize> = (0..data.len().saturating_sub(2))
        .filter(|&i| data[i..i + 3] == [0xff, 0xd8, 0xff])
        .collect();
    starts.push(data.len());
    starts.windows(2).map(|w| data[w[0]..w[1]].to_vec()).collect()
}

fn packet(codec: Codec, data: Vec<u8>, i: usize) -> EncodedPacket {
    EncodedPacket {
        stream_id: Arc::from("test"),
        codec,
        data: Bytes::from(data),
        pts: i as i64 * 3600,
        keyframe: false,
        seq: i as u64,
        recv_time_ns: 0,
        capture_time_ns: None,
        rtp_timestamp: None,
        loss: false,
    }
}

fn params(codec: Codec) -> StreamParams {
    StreamParams { codec, width: 0, height: 0, extradata: Bytes::new(), fps: Some(25.0) }
}

fn decode_all(codec: Codec, aus: Vec<Vec<u8>>) -> Vec<Frame> {
    let mut dec = NvdecDecoder::open(&params(codec), 0, 8).expect("open nvdec");
    let mut frames = Vec::new();
    for (i, au) in aus.into_iter().enumerate() {
        dec.decode(&packet(codec, au, i), true, &mut |f| frames.push(f)).expect("decode");
    }
    dec.flush(&mut |f| frames.push(f)).expect("flush");
    frames
}

fn download(frame: &Frame) -> Vec<u8> {
    let FrameData::Device(mem) = &frame.data else { panic!("expected a device frame") };
    let buf = mem.as_any().downcast_ref::<DeviceBuffer>().expect("DeviceBuffer");
    let mut v = buf.to_vec().unwrap();
    v.truncate(frame.desc.byte_len());
    v
}

/// CPU NV12 â†’ RGB letterbox reference (bilinear), `[c][y*W+x]` pixel units.
fn cpu_rgb(nv12: &[u8], desc: &FrameDesc, m: &Affine2, w: usize, h: usize) -> Vec<Vec<f32>> {
    let (sw, sh) = (desc.width as usize, desc.height as usize);
    let (cw, ch) = (sw.div_ceil(2), sh.div_ceil(2));
    let (yp, cp) = (desc.planes[0], desc.planes[1]);
    let bil =
        |off: usize, pitch: usize, pw: usize, ph: usize, step: usize, c: usize, x: f32, y: f32| {
            let at = |xi: i64, yi: i64| {
                let xi = xi.clamp(0, pw as i64 - 1) as usize;
                let yi = yi.clamp(0, ph as i64 - 1) as usize;
                nv12[off + yi * pitch + xi * step + c] as f32
            };
            let (x0, y0) = (x.floor(), y.floor());
            let (fx, fy) = (x - x0, y - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            (1.0 - fx) * (1.0 - fy) * at(x0, y0)
                + fx * (1.0 - fy) * at(x0 + 1, y0)
                + (1.0 - fx) * fy * at(x0, y0 + 1)
                + fx * fy * at(x0 + 1, y0 + 1)
        };
    let (kr, kgb, kgr, kb) = match desc.color.matrix {
        ColorMatrix::Bt601 => (1.402f32, 0.344136f32, 0.714136f32, 1.772f32),
        ColorMatrix::Bt709 => (1.5748, 0.187324, 0.468124, 1.8556),
    };
    let mut out = vec![vec![0f32; w * h]; 3];
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = m.apply(x as f32, y as f32);
            let v = if sx < -0.5 || sx > sw as f32 - 0.5 || sy < -0.5 || sy > sh as f32 - 0.5 {
                [114.0; 3]
            } else {
                let yy = bil(yp.offset, yp.pitch, sw, sh, 1, 0, sx, sy);
                let (cx, cy) = ((sx + 0.5) / 2.0 - 0.5, (sy + 0.5) / 2.0 - 0.5);
                let u = bil(cp.offset, cp.pitch, cw, ch, 2, 0, cx, cy);
                let vv = bil(cp.offset, cp.pitch, cw, ch, 2, 1, cx, cy);
                let (y1, cb, cr) = match desc.color.range {
                    ColorRange::Limited => (
                        (yy - 16.0) * 255.0 / 219.0,
                        (u - 128.0) * 255.0 / 224.0,
                        (vv - 128.0) * 255.0 / 224.0,
                    ),
                    ColorRange::Full => (yy, u - 128.0, vv - 128.0),
                };
                [
                    (y1 + kr * cr).clamp(0.0, 255.0),
                    (y1 - kgb * cb - kgr * cr).clamp(0.0, 255.0),
                    (y1 + kb * cb).clamp(0.0, 255.0),
                ]
            };
            for c in 0..3 {
                out[c][y * w + x] = v[c];
            }
        }
    }
    out
}

/// Converts a decoded frame on the GPU and checks it against the CPU
/// reference computed from the downloaded NV12 (tolerance 1.0 pixel units).
fn check_rgb(frame: &Frame) {
    let device = CudaDevice::get(0).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let pre = Preprocessor::get(&device).unwrap();
    let spec = TensorSpec {
        width: 640,
        height: 640,
        normalize: Normalize::NONE,
        dtype: DType::F32,
        ..Default::default()
    };
    let m =
        Affine2::fit(frame.desc.width as f32, frame.desc.height as f32, 640.0, 640.0, spec.resize);
    let s = Affine2::sampling_matrix(&m).unwrap();
    let out = DeviceBuffer::alloc(&device, spec.image_bytes()).unwrap();
    pre.preprocess_into(&stream, &SourceImage::from_frame(frame).unwrap(), &[s], &out, 0, &spec)
        .unwrap();
    stream.synchronize().unwrap();
    let gpu: Vec<f32> =
        out.to_vec().unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let cpu = cpu_rgb(&download(frame), &frame.desc, &s, 640, 640);
    let mut max = 0f32;
    for c in 0..3 {
        for p in 0..640 * 640 {
            max = max.max((gpu[c * 640 * 640 + p] - cpu[c][p]).abs());
        }
    }
    assert!(max <= 1.0, "GPU vs CPU RGB max diff {max}");
    // testsrc2 is colourful: the image area must not be flat.
    let row = &cpu[0][320 * 640..321 * 640];
    let (lo, hi) = row.iter().fold((255f32, 0f32), |(l, h), &v| (l.min(v), h.max(v)));
    assert!(hi - lo > 50.0, "decoded image looks flat ({lo}..{hi})");
}

/// Compares decoded frames with ffmpeg's NV12 output.
fn compare_with_ffmpeg(frames: &[Frame], reference: &[u8], max_mean_diff: f64) {
    let n = frames[0].desc.byte_len();
    assert_eq!(reference.len(), n * frames.len(), "ffmpeg frame count differs");
    for (i, f) in frames.iter().enumerate().step_by(7) {
        let ours = download(f);
        let theirs = &reference[i * n..(i + 1) * n];
        let sum: u64 = ours
            .iter()
            .zip(theirs)
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as u64)
            .sum();
        let mean = sum as f64 / n as f64;
        assert!(mean <= max_mean_diff, "frame {i}: mean abs diff {mean} vs ffmpeg");
    }
}

#[test]
fn h264_decode_matches_ffmpeg() {
    let Some(ff) = setup() else { return };
    let data = h264(&ff, "h264-720p.h264", "1280x720", 50, &["-bf", "0"]);
    let aus = split_annexb(&data, Codec::H264);
    assert_eq!(aus.len(), 50);
    let frames = decode_all(Codec::H264, aus);
    assert_eq!(frames.len(), 50);
    for (i, f) in frames.iter().enumerate() {
        assert_eq!((f.desc.width, f.desc.height, f.desc.format), (1280, 720, PixelFormat::Nv12));
        assert_eq!(f.pts, i as i64 * 3600);
        assert!(f.is_device());
    }
    assert_eq!(frames[0].desc.color.matrix, ColorMatrix::Bt709);
    assert_eq!(frames[0].desc.color.range, ColorRange::Limited);
    let reference = ffmpeg_nv12(&ff, &tmp("h264-720p.h264"), "h264-720p.nv12");
    compare_with_ffmpeg(&frames, &reference, 0.0);
    check_rgb(&frames[10]);
}

#[test]
fn h264_with_b_frames_outputs_every_picture() {
    let Some(ff) = setup() else { return };
    let data = h264(&ff, "h264-bframes.h264", "640x360", 40, &["-bf", "3"]);
    let aus = split_annexb(&data, Codec::H264);
    assert_eq!(aus.len(), 40);
    let frames = decode_all(Codec::H264, aus);
    assert_eq!(frames.len(), 40);
    // Packets carry decode-order timestamps here; the set must be complete.
    let mut pts: Vec<i64> = frames.iter().map(|f| f.pts).collect();
    pts.sort_unstable();
    assert_eq!(pts, (0..40).map(|i| i * 3600).collect::<Vec<_>>());
}

#[test]
fn h265_decode_matches_ffmpeg() {
    let Some(ff) = setup() else { return };
    let data = h265(&ff, "h265-720p.hevc", "1280x720", 50, "yuv420p");
    let aus = split_annexb(&data, Codec::H265);
    assert_eq!(aus.len(), 50);
    let frames = decode_all(Codec::H265, aus);
    assert_eq!(frames.len(), 50);
    assert!(frames.iter().all(|f| (f.desc.width, f.desc.height) == (1280, 720)));
    let reference = ffmpeg_nv12(&ff, &tmp("h265-720p.hevc"), "h265-720p.nv12");
    compare_with_ffmpeg(&frames, &reference, 0.0);
    check_rgb(&frames[3]);
}

#[test]
fn mjpeg_decode() {
    let Some(ff) = setup() else { return };
    for pix in ["yuvj420p", "yuvj422p"] {
        let name = format!("mjpeg-{pix}.mjpeg");
        let src = testsrc("640x480", 10);
        let data = std::fs::read(generate(
            &ff,
            &name,
            &[
                "-f", "lavfi", "-i", &src, "-c:v", "mjpeg", "-pix_fmt", pix, "-q:v", "3", "-f",
                "mjpeg",
            ],
        ))
        .unwrap();
        let jpegs = split_jpeg(&data);
        assert_eq!(jpegs.len(), 10);
        let frames = match NvdecDecoder::open(&params(Codec::Mjpeg), 0, 4) {
            Ok(_) => decode_all(Codec::Mjpeg, jpegs),
            Err(Error::Unavailable(e)) => {
                eprintln!("skipping MJPEG: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        assert_eq!(frames.len(), 10, "{pix}");
        let f = &frames[0];
        assert_eq!((f.desc.width, f.desc.height), (640, 480));
        assert_eq!(f.desc.color.range, ColorRange::Full);
        assert_eq!(f.desc.color.matrix, ColorMatrix::Bt601);
        // JPEG IDCTs are not bit-exact across decoders; compare luma loosely.
        let reference = ffmpeg_nv12(&ff, &tmp(&name), &format!("{name}.nv12"));
        let ours = download(f);
        let luma = 640 * 480;
        let mean = ours[..luma]
            .iter()
            .zip(&reference[..luma])
            .map(|(a, b)| (*a as i32 - *b as i32).abs() as f64)
            .sum::<f64>()
            / luma as f64;
        assert!(mean < 2.0, "{pix}: luma mean abs diff {mean}");
        check_rgb(f);
    }
}

#[test]
fn emit_false_suppresses_frames() {
    let Some(ff) = setup() else { return };
    let data = h264(&ff, "h264-720p.h264", "1280x720", 50, &["-bf", "0"]);
    let aus = split_annexb(&data, Codec::H264);
    let mut dec = NvdecDecoder::open(&params(Codec::H264), 0, 4).unwrap();
    let mut frames = Vec::new();
    for (i, au) in aus.into_iter().enumerate() {
        dec.decode(&packet(Codec::H264, au, i), i % 2 == 0, &mut |f| frames.push(f)).unwrap();
    }
    dec.flush(&mut |f| frames.push(f)).unwrap();
    let pts: Vec<i64> = frames.iter().map(|f| f.pts).collect();
    assert_eq!(pts, (0..50).step_by(2).map(|i| i * 3600).collect::<Vec<i64>>());
}

#[test]
fn flush_then_continue_and_resolution_change() {
    let Some(ff) = setup() else { return };
    let small =
        split_annexb(&h264(&ff, "h264-360p.h264", "640x360", 25, &["-bf", "0"]), Codec::H264);
    let big =
        split_annexb(&h264(&ff, "h264-720p.h264", "1280x720", 50, &["-bf", "0"]), Codec::H264);
    let mut dec = NvdecDecoder::open(&params(Codec::H264), 0, 4).unwrap();
    let mut frames = Vec::new();
    for (i, au) in small.iter().take(25).enumerate() {
        dec.decode(&packet(Codec::H264, au.clone(), i), true, &mut |f| frames.push(f)).unwrap();
    }
    dec.flush(&mut |f| frames.push(f)).unwrap();
    assert_eq!(frames.len(), 25);
    // Continue after flush with a different resolution (new keyframe).
    for (i, au) in big.iter().take(25).enumerate() {
        dec.decode(&packet(Codec::H264, au.clone(), 100 + i), true, &mut |f| frames.push(f))
            .unwrap();
    }
    // And switch back without flushing.
    for (i, au) in small.iter().take(25).enumerate() {
        dec.decode(&packet(Codec::H264, au.clone(), 200 + i), true, &mut |f| frames.push(f))
            .unwrap();
    }
    dec.flush(&mut |f| frames.push(f)).unwrap();
    assert_eq!(frames.len(), 75);
    assert!(frames[..25].iter().all(|f| f.desc.width == 640 && f.desc.height == 360));
    assert!(frames[25..50].iter().all(|f| f.desc.width == 1280 && f.desc.height == 720));
    assert!(frames[50..].iter().all(|f| f.desc.width == 640 && f.desc.height == 360));
}

#[test]
fn ten_bit_is_rejected_clearly() {
    let Some(ff) = setup() else { return };
    let data = h265(&ff, "h265-10bit.hevc", "640x360", 5, "yuv420p10le");
    let aus = split_annexb(&data, Codec::H265);
    let mut dec = NvdecDecoder::open(&params(Codec::H265), 0, 4).unwrap();
    let mut err = None;
    for (i, au) in aus.into_iter().enumerate() {
        if let Err(e) = dec.decode(&packet(Codec::H265, au, i), true, &mut |_| {}) {
            err = Some(e);
            break;
        }
    }
    match err {
        Some(Error::Decode(msg)) => assert!(msg.contains("10-bit"), "{msg}"),
        other => panic!("expected a decode error, got {other:?}"),
    }
}

#[test]
fn frame_buffers_are_pooled() {
    let Some(ff) = setup() else { return };
    let aus = split_annexb(&h264(&ff, "h264-360p.h264", "640x360", 25, &["-bf", "0"]), Codec::H264);
    let mut dec = NvdecDecoder::open(&params(Codec::H264), 0, 4).unwrap();
    let mut ptrs = std::collections::HashSet::new();
    for (i, au) in aus.into_iter().enumerate() {
        dec.decode(&packet(Codec::H264, au, i), true, &mut |f| {
            if let FrameData::Device(m) = &f.data {
                ptrs.insert(m.device_ptr());
            }
        })
        .unwrap();
    }
    // Frames are dropped right away, so very few distinct buffers are used.
    assert!(ptrs.len() <= 2, "{} distinct buffers", ptrs.len());
}

fn decode_all_with(codec: Codec, aus: &[Vec<u8>], policy: DecodePolicy) -> Vec<Frame> {
    let mut dec = NvdecDecoder::open_with(&params(codec), 0, 8, policy).expect("open nvdec");
    let mut frames = Vec::new();
    for (i, au) in aus.iter().enumerate() {
        dec.decode(&packet(codec, au.clone(), i), true, &mut |f| frames.push(f)).expect("decode");
    }
    dec.flush(&mut |f| frames.push(f)).expect("flush");
    frames
}

fn letterbox_640() -> OutputConfig {
    OutputConfig {
        tensor: TensorSpec {
            width: 640,
            height: 640,
            normalize: Normalize::NONE,
            dtype: DType::F32,
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Preprocesses `frame` on the GPU the way the engine does: plan in frame
/// pixels, transform from original pixels. Returns `(transform, rgb)`.
fn engine_preprocess(frame: &Frame, spec: &TensorSpec) -> (Affine2, Vec<f32>) {
    let device = CudaDevice::get(0).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let pre = Preprocessor::get(&device).unwrap();
    let dst_from_frame = Affine2::fit(
        frame.desc.width as f32,
        frame.desc.height as f32,
        spec.width as f32,
        spec.height as f32,
        spec.resize,
    );
    let s = Affine2::sampling_matrix(&dst_from_frame).unwrap();
    let out = DeviceBuffer::alloc(&device, spec.image_bytes()).unwrap();
    pre.preprocess_into(&stream, &SourceImage::from_frame(frame).unwrap(), &[s], &out, 0, spec)
        .unwrap();
    stream.synchronize().unwrap();
    let rgb =
        out.to_vec().unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    (dst_from_frame.compose(&frame.frame_from_source()), rgb)
}

/// Decode-time scaling for a 640x640 letterbox output (`auto`: 960x540,
/// and a 640x640 box: 640x360 for 1080p): the tensor matches full decode +
/// preprocess within a small tolerance, and the composed transform maps
/// original pixels.
#[test]
fn scaled_decode_matches_full_decode() {
    let Some(ff) = setup() else { return };
    // A smooth, camera-like source: testsrc2's one-pixel edges alias
    // differently under every down-sampling filter.
    let src = "gradients=size=1920x1080:rate=25:duration=0.4:speed=0.05,format=yuv420p";
    let data = std::fs::read(generate(
        &ff,
        "h264-1080p-gradients.h264",
        &[
            "-f",
            "lavfi",
            "-i",
            src,
            "-c:v",
            "libx264",
            "-g",
            "25",
            "-bf",
            "0",
            "-crf",
            "12",
            "-bsf:v",
            "h264_mp4toannexb",
            "-f",
            "h264",
        ],
    ))
    .unwrap();
    let aus = split_annexb(&data, Codec::H264);
    let out = letterbox_640();
    let spec = out.tensor;
    let full = decode_all_with(Codec::H264, &aus, DecodePolicy::FULL);
    let f = &full[5];
    assert_eq!((f.desc.width, f.desc.height, f.scaled_from), (1920, 1080, None));
    let (tf, rgb_full) = engine_preprocess(f, &spec);
    // `auto` stops at half size (960x540); a 640x640 box decodes at the
    // tensor scale (640x360, sampled 1:1).
    for (label, policy, size, ratio) in [
        ("auto", DecodePolicy::new(DecodeSize::Auto, [&out], None), (960, 540), 4),
        ("640x640", DecodePolicy::new("640x640".parse().unwrap(), [], None), (640, 360), 9),
    ] {
        let scaled = decode_all_with(Codec::H264, &aus, policy);
        assert_eq!(full.len(), scaled.len());
        let a = &scaled[5];
        assert_eq!((a.desc.width, a.desc.height), size, "{label}");
        assert_eq!(a.scaled_from, Some((1920, 1080)));
        assert_eq!(a.source_size(), (1920, 1080));
        assert_eq!(a.desc.byte_len() * ratio, f.desc.byte_len());

        let (ta, rgb_scaled) = engine_preprocess(a, &spec);
        // Same mapping from original pixels.
        for (x, y) in [(0.0, 0.0), (1920.0, 1080.0), (960.0, 540.0), (13.5, 1000.25)] {
            let (p, q) = (tf.apply(x, y), ta.apply(x, y));
            assert!((p.0 - q.0).abs() < 1e-3 && (p.1 - q.1).abs() < 1e-3, "{p:?} vs {q:?}");
        }
        let mut diffs: Vec<f32> =
            rgb_full.iter().zip(&rgb_scaled).map(|(a, b)| (a - b).abs()).collect();
        let mean = diffs.iter().map(|d| *d as f64).sum::<f64>() / diffs.len() as f64;
        diffs.sort_by(f32::total_cmp);
        let p99 = diffs[diffs.len() * 99 / 100];
        let max = diffs[diffs.len() - 1];
        eprintln!("{label} vs full decode: mean {mean:.3}, p99 {p99:.2}, max {max:.1} (0..255)");
        assert!(
            mean < 0.5 && p99 < 3.0 && max < 16.0,
            "{label}: mean {mean}, p99 {p99}, max {max}"
        );
        // The letterbox bands are padding in both.
        assert_eq!(rgb_scaled[0], 114.0);
    }
}

/// Preprocesses a frame like the engine's CUDA path (waiting for and
/// releasing lent surfaces) and returns the f32 tensor bytes.
fn preprocess_frame(frame: &Frame, spec: &TensorSpec, stream: &CudaStream) -> Vec<u8> {
    let device = stream.device().clone();
    let pre = Preprocessor::get(&device).unwrap();
    let m = Affine2::fit(
        frame.desc.width as f32,
        frame.desc.height as f32,
        spec.width as f32,
        spec.height as f32,
        spec.resize,
    );
    let s = Affine2::sampling_matrix(&m).unwrap();
    let out = DeviceBuffer::alloc(&device, spec.image_bytes()).unwrap();
    let lent = match &frame.data {
        FrameData::Device(m) => m.as_any().downcast_ref::<LentSurface>(),
        FrameData::Host(_) => None,
    };
    if let Some(l) = lent {
        l.wait_ready(stream).unwrap();
    }
    pre.preprocess_into(stream, &SourceImage::from_frame(frame).unwrap(), &[s], &out, 0, spec)
        .unwrap();
    if let Some(l) = lent {
        l.record_use(stream).unwrap();
    }
    stream.synchronize().unwrap();
    out.to_vec().unwrap()
}

/// Decodes `aus` and preprocesses every frame as soon as it is emitted
/// (the engine's usage); returns `(pts, tensor, lent)` per frame.
fn decode_and_preprocess(
    codec: Codec,
    aus: &[Vec<u8>],
    policy: DecodePolicy,
    zero_copy: bool,
    spec: &TensorSpec,
) -> Vec<(i64, Vec<u8>, bool)> {
    let device = CudaDevice::get(0).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let mut dec = NvdecDecoder::open_with(&params(codec), 0, 8, policy)
        .expect("open nvdec")
        .with_zero_copy(zero_copy);
    let mut out = Vec::new();
    let mut sink = |f: Frame| {
        let lent = matches!(&f.data, FrameData::Device(m)
            if m.as_any().downcast_ref::<LentSurface>().is_some());
        out.push((f.pts, preprocess_frame(&f, spec, &stream), lent));
    };
    for (i, au) in aus.iter().enumerate() {
        dec.decode(&packet(codec, au.clone(), i), true, &mut sink).expect("decode");
    }
    dec.flush(&mut sink).expect("flush");
    drop(dec);
    out
}

/// Zero-copy frames (preprocessed straight from the mapped NVDEC surface)
/// give bit-identical tensors to the copy path, with B-frame reordering,
/// 1080p cropping, decode-time scaling, H.265 and the end-of-stream flush.
#[test]
fn zero_copy_matches_copy() {
    let Some(ff) = setup() else { return };
    let spec = TensorSpec {
        width: 320,
        height: 320,
        normalize: Normalize::NONE,
        dtype: DType::F32,
        ..Default::default()
    };
    let b_frames = h264(&ff, "zc-h264-720p-b.h264", "1280x720", 30, &["-bf", "2"]);
    // 1080p: coded as 1088 lines, cropped by the SPS.
    let hd = h264(&ff, "zc-h264-1080p.h264", "1920x1080", 10, &["-bf", "0"]);
    let hevc = h265(&ff, "zc-h265-360p.hevc", "640x360", 20, "yuv420p");
    let scaled = DecodePolicy::new("320x320".parse::<DecodeSize>().unwrap(), [], None);
    let cases = [
        ("h264 b-frames", Codec::H264, b_frames, DecodePolicy::FULL),
        ("h264 1080p", Codec::H264, hd, DecodePolicy::FULL),
        (
            "h264 scaled",
            Codec::H264,
            h264(&ff, "h264-720p.h264", "1280x720", 50, &["-bf", "0"]),
            scaled,
        ),
        ("h265", Codec::H265, hevc, DecodePolicy::FULL),
    ];
    for (name, codec, data, policy) in cases {
        let aus = split_annexb(&data, codec);
        let copy = decode_and_preprocess(codec, &aus, policy.clone(), false, &spec);
        let zc = decode_and_preprocess(codec, &aus, policy, true, &spec);
        assert_eq!(copy.len(), zc.len(), "{name}");
        assert!(!copy.iter().any(|x| x.2), "{name}: copy path lent a surface");
        let lent = zc.iter().filter(|x| x.2).count();
        assert!(lent >= zc.len() / 2, "{name}: only {lent} of {} frames lent", zc.len());
        for ((pa, a, _), (pb, b, _)) in copy.iter().zip(&zc) {
            assert_eq!(pa, pb, "{name}");
            assert!(a == b, "{name}: tensors differ at pts {pa}");
        }
    }
}

/// Frames held past the next decode call (contract violation, or the
/// flush case) make the decoder fall back to copies instead of failing,
/// and every lent surface is released again once the frames are dropped.
#[test]
fn zero_copy_falls_back_when_frames_are_held() {
    let Some(ff) = setup() else { return };
    let aus = split_annexb(&h264(&ff, "h264-360p.h264", "640x360", 25, &["-bf", "0"]), Codec::H264);
    let mut dec = NvdecDecoder::open(&params(Codec::H264), 0, 4).unwrap().with_zero_copy(true);
    let is_lent = |f: &Frame| {
        matches!(&f.data, FrameData::Device(m)
            if m.as_any().downcast_ref::<LentSurface>().is_some())
    };
    let mut held = Vec::new();
    for (i, au) in aus.iter().take(10).enumerate() {
        dec.decode(&packet(Codec::H264, au.clone(), i), true, &mut |f| held.push(f)).unwrap();
    }
    assert_eq!(held.len(), 10);
    let lent = held.iter().filter(|f| is_lent(f)).count();
    assert!((1..=2).contains(&lent), "{lent} lent while held");
    drop(held);
    let mut lent_after = 0;
    for (i, au) in aus.iter().enumerate().skip(10) {
        dec.decode(&packet(Codec::H264, au.clone(), i), true, &mut |f| {
            lent_after += is_lent(&f) as usize;
        })
        .unwrap();
    }
    assert_eq!(lent_after, 15, "frames dropped right away are all lent");
}

/// H.265 with B-frames (the `h265` helper disables them).
fn h265_b(ff: &Path, name: &str, size: &str, frames: u32) -> Vec<u8> {
    let src = testsrc(size, frames);
    let args = [
        "-f",
        "lavfi",
        "-i",
        &src,
        "-c:v",
        "libx265",
        "-pix_fmt",
        "yuv420p",
        "-x265-params",
        "keyint=25:bframes=2:log-level=error",
        "-f",
        "hevc",
    ];
    std::fs::read(generate(ff, name, &args)).unwrap()
}

/// One decoded frame: `(pts, source size, tensor, lent)`.
type Decoded = (i64, (u32, u32), Vec<u8>, bool);

/// Decodes `aus` as a single stream (resolution changes without a flush).
/// Frames are preprocessed as soon as they are emitted, except the first
/// `hold` ones, which are kept until the whole stream is decoded (across
/// decoder reconfigurations). Sorted by pts.
fn decode_stream(
    codec: Codec,
    aus: &[Vec<u8>],
    policy: DecodePolicy,
    zero_copy: bool,
    hold: usize,
    spec: &TensorSpec,
) -> Vec<Decoded> {
    let device = CudaDevice::get(0).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let mut dec = NvdecDecoder::open_with(&params(codec), 0, 8, policy)
        .expect("open nvdec")
        .with_zero_copy(zero_copy);
    let summarize = |f: &Frame| -> Decoded {
        let lent = matches!(&f.data, FrameData::Device(m)
            if m.as_any().downcast_ref::<LentSurface>().is_some());
        (f.pts, f.source_size(), preprocess_frame(f, spec, &stream), lent)
    };
    let mut held = Vec::new();
    let mut out = Vec::new();
    let mut sink = |f: Frame| {
        if held.len() < hold {
            held.push(f);
        } else {
            out.push(summarize(&f));
        }
    };
    for (i, au) in aus.iter().enumerate() {
        dec.decode(&packet(codec, au.clone(), i), true, &mut sink).expect("decode");
    }
    dec.flush(&mut sink).expect("flush");
    out.extend(held.iter().map(summarize));
    drop(held);
    // The decoder still works after the held frames are released.
    let mut more = 0;
    for (i, au) in aus.iter().take(10).enumerate() {
        dec.decode(&packet(codec, au.clone(), 1000 + i), true, &mut |f| {
            more += 1;
            drop(f);
        })
        .expect("decode after release");
    }
    dec.flush(&mut |_| more += 1).expect("flush");
    assert_eq!(more, 10);
    drop(dec);
    out.sort_by_key(|x| x.0);
    out
}

/// Regression: a resolution change inside one parse call (frames of the
/// old sequence displayed, then the decoder recreated) must not unmap
/// lent surfaces still referenced by frames not yet handed out (dangling
/// pointers, CUDA_ERROR_ILLEGAL_ADDRESS), nor by frames a consumer holds.
/// H.264 and H.265 with B-frames, 720p -> 360p -> 720p without a flush.
#[test]
fn zero_copy_survives_resolution_changes() {
    let Some(ff) = setup() else { return };
    let spec = TensorSpec {
        width: 320,
        height: 320,
        normalize: Normalize::NONE,
        dtype: DType::F32,
        ..Default::default()
    };
    let h264_big = h264(&ff, "zc-h264-720p-b.h264", "1280x720", 30, &["-bf", "2"]);
    let h264_small = h264(&ff, "zc-seq-h264-360p-b.h264", "640x360", 20, &["-bf", "2"]);
    let h265_big = h265_b(&ff, "zc-seq-h265-720p-b.hevc", "1280x720", 30);
    let h265_small = h265_b(&ff, "zc-seq-h265-360p-b.hevc", "640x360", 20);
    let scaled = DecodePolicy::new("320x320".parse::<DecodeSize>().unwrap(), [], None);
    let cases = [
        ("h264", Codec::H264, &h264_big, &h264_small, DecodePolicy::FULL),
        ("h264 scaled", Codec::H264, &h264_big, &h264_small, scaled),
        ("h265", Codec::H265, &h265_big, &h265_small, DecodePolicy::FULL),
    ];
    for (name, codec, big, small, policy) in cases {
        let (big, small) = (split_annexb(big, codec), split_annexb(small, codec));
        let aus: Vec<Vec<u8>> = big.iter().chain(&small).chain(&big).cloned().collect();
        let copy = decode_stream(codec, &aus, policy.clone(), false, 0, &spec);
        assert_eq!(copy.len(), aus.len(), "{name}");
        assert!(!copy.iter().any(|x| x.3), "{name}: copy path lent a surface");
        let sizes: Vec<_> = copy.iter().map(|x| x.1).collect();
        let (n1, n2) = (big.len(), big.len() + small.len());
        assert!(sizes[..n1].iter().all(|s| *s == sizes[0]), "{name}: {sizes:?}");
        assert!(sizes[n1..n2].iter().all(|s| *s == sizes[n1]), "{name}: {sizes:?}");
        assert!(sizes[n2..].iter().all(|s| *s == sizes[0]), "{name}: {sizes:?}");
        assert_ne!(sizes[0], sizes[n1], "{name}: no resolution change");
        // Frames handed out at once; then the first segment held across both
        // reconfigurations (the old decoders must stay alive).
        for hold in [0, n1] {
            let zc = decode_stream(codec, &aus, policy.clone(), true, hold, &spec);
            assert_eq!(copy.len(), zc.len(), "{name} hold {hold}");
            assert!(zc.iter().any(|x| x.3), "{name} hold {hold}: nothing lent");
            for (a, b) in copy.iter().zip(&zc) {
                assert_eq!((a.0, a.1), (b.0, b.1), "{name} hold {hold}");
                assert!(a.2 == b.2, "{name} hold {hold}: tensors differ at pts {}", a.0);
            }
        }
    }
}

/// Every resolution change re-evaluates the policy; a bounding box keeps
/// the aspect ratio; HEVC scales too.
#[test]
fn scaled_decode_follows_resolution_changes() {
    let Some(ff) = setup() else { return };
    let small =
        split_annexb(&h264(&ff, "h264-360p.h264", "640x360", 25, &["-bf", "0"]), Codec::H264);
    let big =
        split_annexb(&h264(&ff, "h264-720p.h264", "1280x720", 50, &["-bf", "0"]), Codec::H264);
    let policy = DecodePolicy::new("480x480".parse::<DecodeSize>().unwrap(), [], None);
    let mut dec = NvdecDecoder::open_with(&params(Codec::H264), 0, 4, policy.clone()).unwrap();
    let mut frames = Vec::new();
    let aus = big.iter().take(10).chain(small.iter().take(10)).chain(big.iter().take(10));
    for (i, au) in aus.enumerate() {
        dec.decode(&packet(Codec::H264, au.clone(), i), true, &mut |f| frames.push(f)).unwrap();
    }
    dec.flush(&mut |f| frames.push(f)).unwrap();
    assert_eq!(frames.len(), 30);
    let sizes: Vec<_> =
        frames.iter().map(|f| (f.desc.width, f.desc.height, f.scaled_from)).collect();
    assert!(sizes[..10].iter().all(|s| *s == (480, 270, Some((1280, 720)))), "{sizes:?}");
    assert!(sizes[10..20].iter().all(|s| *s == (480, 270, Some((640, 360)))), "{sizes:?}");
    assert!(sizes[20..].iter().all(|s| *s == (480, 270, Some((1280, 720)))), "{sizes:?}");
    check_rgb(&frames[25]);

    let hevc = split_annexb(&h265(&ff, "h265-720p.hevc", "1280x720", 50, "yuv420p"), Codec::H265);
    let frames = decode_all_with(Codec::H265, &hevc[..10], policy);
    assert!(frames.iter().all(|f| (f.desc.width, f.desc.height) == (480, 270)));
    check_rgb(&frames[3]);
}

/// Extreme down-scaling (4K to the 1/8 floor) and MJPEG.
#[test]
fn scaled_decode_extremes() {
    let Some(ff) = setup() else { return };
    let data = h264(&ff, "h264-2160p.h264", "3840x2160", 5, &["-bf", "0", "-preset", "ultrafast"]);
    let aus = split_annexb(&data, Codec::H264);
    let policy = DecodePolicy::new("16x16".parse().unwrap(), [], None);
    let frames = decode_all_with(Codec::H264, &aus, policy);
    assert_eq!(frames.len(), 5);
    assert_eq!((frames[0].desc.width, frames[0].desc.height), (480, 270));
    check_rgb(&frames[2]);

    let src = testsrc("1280x720", 4);
    let data = std::fs::read(generate(
        &ff,
        "mjpeg-720p.mjpeg",
        &[
            "-f", "lavfi", "-i", &src, "-c:v", "mjpeg", "-pix_fmt", "yuvj420p", "-q:v", "3", "-f",
            "mjpeg",
        ],
    ))
    .unwrap();
    let jpegs = split_jpeg(&data);
    let policy = DecodePolicy::new("640x640".parse().unwrap(), [], None);
    match NvdecDecoder::open_with(&params(Codec::Mjpeg), 0, 4, policy.clone()) {
        Ok(_) => {}
        Err(Error::Unavailable(e)) => {
            eprintln!("skipping MJPEG: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    }
    let frames = decode_all_with(Codec::Mjpeg, &jpegs, policy);
    assert_eq!(frames.len(), 4);
    assert_eq!((frames[0].desc.width, frames[0].desc.height), (640, 360));
    assert_eq!(frames[0].scaled_from, Some((1280, 720)));
    check_rgb(&frames[1]);
}

/// NVDEC throughput on a generated 1080p H.264 clip:
/// `cargo test --release -p camtensor-decode --test nvdec -- --ignored --nocapture`
#[test]
#[ignore = "benchmark"]
fn bench_nvdec_1080p_h264() {
    let Some(ff) = setup() else { return };
    let data = h264(&ff, "h264-1080p.h264", "1920x1080", 250, &["-bf", "0", "-preset", "veryfast"]);
    let aus = split_annexb(&data, Codec::H264);
    let mut dec = NvdecDecoder::open(&params(Codec::H264), 0, 8).unwrap();
    let mut n = 0usize;
    // Warm-up pass, then timed passes (flush restarts the parser).
    for (i, au) in aus.iter().take(25).enumerate() {
        dec.decode(&packet(Codec::H264, au.clone(), i), true, &mut |_| {}).unwrap();
    }
    dec.flush(&mut |_| {}).unwrap();
    let t = std::time::Instant::now();
    for pass in 0..4 {
        for (i, au) in aus.iter().enumerate() {
            dec.decode(&packet(Codec::H264, au.clone(), pass * 1000 + i), true, &mut |_| n += 1)
                .unwrap();
        }
        dec.flush(&mut |_| n += 1).unwrap();
    }
    let s = t.elapsed().as_secs_f64();
    println!(
        "NVDEC 1080p H.264: {n} frames in {s:.2} s = {:.0} fps (decode + copy to pooled buffer)",
        n as f64 / s
    );
    assert_eq!(n, 4 * aus.len());
}

/// Copy vs zero-copy display path, one decoder as fast as possible, every
/// frame preprocessed to 640x640 f16 like the engine does (fence per
/// image, waited 8 images later):
/// `cargo test --release -p camtensor-decode --test nvdec zero_copy_throughput -- --ignored --nocapture`
#[test]
#[ignore = "benchmark"]
fn bench_zero_copy_throughput() {
    let Some(ff) = setup() else { return };
    let data = h264(&ff, "h264-1080p.h264", "1920x1080", 250, &["-bf", "0", "-preset", "veryfast"]);
    let aus = split_annexb(&data, Codec::H264);
    let device = CudaDevice::get(0).unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let pre = Preprocessor::get(&device).unwrap();
    let spec = TensorSpec { width: 640, height: 640, dtype: DType::F16, ..Default::default() };
    let out = DeviceBuffer::alloc(&device, spec.image_bytes() * 8).unwrap();
    let events: Vec<CudaEvent> = (0..8).map(|_| CudaEvent::new(&device, false).unwrap()).collect();
    for round in 0..3 {
        for zero_copy in [false, true] {
            let mut dec =
                NvdecDecoder::open(&params(Codec::H264), 0, 8).unwrap().with_zero_copy(zero_copy);
            let mut n = 0usize;
            let mut submit = std::time::Duration::ZERO;
            let mut sink = |f: Frame| {
                let m = Affine2::fit(1920.0, 1080.0, 640.0, 640.0, spec.resize);
                let s = Affine2::sampling_matrix(&m).unwrap();
                let lent = match &f.data {
                    FrameData::Device(m) => m.as_any().downcast_ref::<LentSurface>(),
                    FrameData::Host(_) => None,
                };
                if let Some(l) = lent {
                    l.wait_ready(&stream).unwrap();
                }
                let slot = n % 8;
                events[slot].synchronize().unwrap();
                let src = SourceImage::from_frame(&f).unwrap();
                pre.preprocess_into(&stream, &src, &[s], &out, slot * spec.image_bytes(), &spec)
                    .unwrap();
                if let Some(l) = lent {
                    l.record_use(&stream).unwrap();
                }
                events[slot].record(&stream).unwrap();
                n += 1;
            };
            for (i, au) in aus.iter().take(25).enumerate() {
                dec.decode(&packet(Codec::H264, au.clone(), i), true, &mut sink).unwrap();
            }
            let t = std::time::Instant::now();
            for pass in 0..2 {
                for (i, au) in aus.iter().enumerate() {
                    let t0 = std::time::Instant::now();
                    dec.decode(
                        &packet(Codec::H264, au.clone(), 1000 * (pass + 1) + i),
                        true,
                        &mut sink,
                    )
                    .unwrap();
                    submit += t0.elapsed();
                }
            }
            dec.flush(&mut sink).unwrap();
            stream.synchronize().unwrap();
            let s = t.elapsed().as_secs_f64();
            drop(sink);
            println!(
                "round {round} zero_copy={zero_copy:<5}: {:.0} fps, decode call {:.0} us/frame",
                (n - 25) as f64 / s,
                submit.as_secs_f64() * 1e6 / (2 * aus.len()) as f64
            );
        }
    }
}

/// Device memory per decoder and single-decoder throughput for each decode
/// size (full, `auto` for a 640x640 letterbox output, a 960x540 box), with
/// the copy path and with zero-copy, at 1080p and 4K:
/// `cargo test --release -p camtensor-decode --test nvdec decode_size -- --ignored --nocapture`
///
/// 16 decoders decode 30 frames each and drop every frame right away (as
/// the engine does after preprocessing). Memory is the device's free-memory
/// drop, so other GPU users add noise; rounds alternate to expose it.
#[test]
#[ignore = "benchmark"]
fn bench_decode_size_memory_and_throughput() {
    let Some(ff) = setup() else { return };
    let device = CudaDevice::get(0).unwrap();
    let out = letterbox_640();
    let clips = [
        (
            "1080p",
            h264(&ff, "h264-1080p.h264", "1920x1080", 250, &["-bf", "0", "-preset", "veryfast"]),
        ),
        (
            "2160p",
            h264(
                &ff,
                "h264-2160p-100.h264",
                "3840x2160",
                100,
                &["-bf", "0", "-preset", "ultrafast"],
            ),
        ),
    ];
    let open = |policy: &DecodePolicy, zero_copy: bool| {
        NvdecDecoder::open_with(&params(Codec::H264), 0, 8, policy.clone())
            .unwrap()
            .with_zero_copy(zero_copy)
    };
    for (name, data) in clips {
        let aus = split_annexb(&data, Codec::H264);
        for round in 0..2 {
            for zero_copy in [false, true] {
                for (label, policy) in [
                    ("full", DecodePolicy::FULL),
                    ("auto", DecodePolicy::new(DecodeSize::Auto, [&out], None)),
                    ("960x540", DecodePolicy::new("960x540".parse().unwrap(), [], None)),
                ] {
                    device.synchronize().unwrap();
                    let free0 = device.memory_info().unwrap().0;
                    let mut decs = Vec::new();
                    let mut size = (0, 0);
                    for _ in 0..16 {
                        let mut d = open(&policy, zero_copy);
                        for (i, au) in aus.iter().take(30).enumerate() {
                            d.decode(&packet(Codec::H264, au.clone(), i), true, &mut |f| {
                                size = (f.desc.width, f.desc.height);
                            })
                            .unwrap();
                        }
                        decs.push(d);
                    }
                    device.synchronize().unwrap();
                    let free1 = device.memory_info().unwrap().0;
                    let per = (free0 as f64 - free1 as f64) / 16.0 / 1048576.0;
                    drop(decs);
                    let mut d = open(&policy, zero_copy);
                    let mut n = 0usize;
                    let t = std::time::Instant::now();
                    for (i, au) in aus.iter().enumerate() {
                        d.decode(&packet(Codec::H264, au.clone(), i), true, &mut |_| n += 1)
                            .unwrap();
                    }
                    d.flush(&mut |_| n += 1).unwrap();
                    let fps = n as f64 / t.elapsed().as_secs_f64();
                    println!(
                        "{name} zero_copy={zero_copy:<5} {label:7} round {round}: decoded {}x{}, \
                         {per:6.1} MiB/decoder, {fps:5.0} fps",
                        size.0, size.1
                    );
                }
            }
        }
    }
}
