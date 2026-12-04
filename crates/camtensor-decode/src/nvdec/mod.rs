//! NVDEC hardware decoder (H.264, H.265, MJPEG) through the dynamically
//! loaded `nvcuvid` library.
//!
//! Pipeline per packet: `cuvidParseVideoData` → (sequence callback: create
//! or recreate the decoder) → (decode callback: `cuvidDecodePicture`) →
//! (display callback: map the surface, copy it into a pooled, tightly packed
//! device buffer on the decoder's stream, synchronise, unmap). Frames
//! produced during a call are handed to the sink after the parser returns.
//!
//! Emitted frames live in device memory (`FrameData::Device`), are NV12
//! (or YUV 4:4:4 planar when the stream is 4:4:4 and the GPU can output it)
//! and are fully written when emitted. Buffers come from a pool and are
//! reused once every clone of the frame has been dropped.
//!
//! Decode-time scaling: a [`DecodePolicy`] chooses, for every sequence
//! header (so also after resolution changes), the size of the decoder's
//! output surface. NVDEC resizes the whole display area into it during
//! post-processing; the decode (DPB) surfaces keep the coded size, while the
//! output surfaces, the frame pool and the device-to-device copy shrink.
//! Scaled frames carry their original size in [`Frame::scaled_from`].
//!
//! Zero-copy ([`NvdecDecoder::with_zero_copy`]): instead of the copy and
//! the blocking synchronisation, the mapped output surface itself is lent
//! as the frame's memory ([`LentSurface`]): an event recorded on the
//! decoder's stream tells consumers when it is ready, and the surface is
//! unmapped once no frame references it and the work the consumer recorded
//! on it has completed (checked without blocking at the next frame).
//! At most `LENT_SURFACES` surfaces are lent at once (the decoder has one
//! more output surface for the copy path); frames that cannot be lent
//! (more frames displayed by one call, e.g. at end of stream, or frames
//! still held by a consumer) fall back to a copy. MJPEG always copies.

use std::collections::VecDeque;
use std::sync::Arc;

use camtensor_core::{
    Codec, ColorMatrix, ColorRange, ColorSpec, DecodePolicy, Device, DeviceMemory, EncodedPacket,
    Error, Frame, FrameData, FrameDesc, PixelFormat, Result, StreamParams,
};
use camtensor_cuda::nvdec::{
    self as nv, CUVIDEOFORMAT, CUVIDPARSERDISPINFO, DecoderConfig, LentSurface, PacketFlags,
    ParserHandler, PictureParams, Rect, VideoDecoder, VideoParser,
};
use camtensor_cuda::{BufferPool, Copy2d, CudaDevice, CudaStream, DeviceBuffer};

use crate::{Decoder, DecoderKind};

/// Timestamp clock given to the parser (camtensor PTS are 90 kHz).
const CLOCK_RATE: u32 = 90_000;
/// Max number of pending suppressed timestamps remembered.
const MAX_SUPPRESSED: usize = 64;
/// Surfaces lent at once in zero-copy mode (the decoder gets one more
/// output surface, so the copy path can always map).
const LENT_SURFACES: usize = 2;

/// NVDEC hardware decoder.
pub struct NvdecDecoder {
    parser: Option<VideoParser<State>>,
    cuvid_codec: nv::cudaVideoCodec,
    device: Arc<CudaDevice>,
}

impl std::fmt::Debug for NvdecDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NvdecDecoder")
            .field("device", &self.device.ordinal())
            .field("codec", &self.cuvid_codec)
            .finish_non_exhaustive()
    }
}

/// Output layout of the current sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Output {
    width: u32,
    height: u32,
    /// Rows of the mapped surface's luma plane (offset of the next plane is
    /// `pitch * surface_height`).
    surface_height: u32,
    format: PixelFormat,
    color: ColorSpec,
    /// Display size when the decoder scales (decode-time scaling).
    scaled_from: Option<(u32, u32)>,
}

struct State {
    device: Arc<CudaDevice>,
    stream: CudaStream,
    codec: Codec,
    cuvid_codec: nv::cudaVideoCodec,
    policy: DecodePolicy,
    decoder: Option<VideoDecoder>,
    output: Option<Output>,
    pool: Option<BufferPool>,
    pool_size: usize,
    suppressed: VecDeque<i64>,
    pending: Vec<Frame>,
    error: Option<Error>,
    /// Lend mapped surfaces instead of copying them.
    zero_copy: bool,
    /// Surfaces currently mapped and lent, oldest first.
    lent: VecDeque<Arc<LentSurface>>,
    /// Unmapped surface slots (their events are reused).
    free: Vec<Arc<LentSurface>>,
    /// Replaced decoders kept alive (not destroyed) while frames still
    /// reference surfaces mapped from them.
    retiring: Vec<Retired>,
}

/// A replaced decoder and the surfaces still mapped from it.
struct Retired {
    decoder: VideoDecoder,
    surfaces: Vec<Arc<LentSurface>>,
}

/// The lent surface backing `frame`, if any.
fn lent_of(frame: &Frame) -> Option<&LentSurface> {
    match &frame.data {
        FrameData::Device(m) => m.as_any().downcast_ref::<LentSurface>(),
        FrameData::Host(_) => None,
    }
}

impl NvdecDecoder {
    /// Opens an NVDEC session on CUDA device `ordinal`. `surfaces` is the
    /// size of the output frame pool (frames the consumer may hold at once
    /// before extra buffers are allocated).
    ///
    /// Returns [`Error::Unavailable`] when the driver, NVDEC or codec support
    /// is missing, so callers can fall back to a CPU decoder.
    pub fn open(params: &StreamParams, ordinal: u32, surfaces: usize) -> Result<Self> {
        Self::open_with(params, ordinal, surfaces, DecodePolicy::FULL)
    }

    /// Like [`NvdecDecoder::open`], with decode-time scaling: `policy`
    /// chooses the output size for every sequence (resolution) the stream
    /// has.
    pub fn open_with(
        params: &StreamParams,
        ordinal: u32,
        surfaces: usize,
        policy: DecodePolicy,
    ) -> Result<Self> {
        nv::api()?;
        let device = CudaDevice::get(ordinal)?;
        let cuvid_codec = match params.codec {
            Codec::H264 => nv::cudaVideoCodec_H264,
            Codec::H265 => nv::cudaVideoCodec_HEVC,
            Codec::Mjpeg => nv::cudaVideoCodec_JPEG,
            Codec::RawVideo => return Err(Error::unavailable("raw video needs no decoder")),
        };
        let caps = nv::decoder_caps(&device, cuvid_codec, nv::cudaVideoChromaFormat_420, 0)?;
        if !caps.supported {
            return Err(Error::unavailable(format!(
                "NVDEC on {} does not support {} 8-bit 4:2:0",
                device.name(),
                params.codec
            )));
        }
        if params.width > 0 && params.height > 0 && !caps.fits(params.width, params.height) {
            return Err(Error::unavailable(format!(
                "NVDEC cannot decode {}x{} {} (max {}x{})",
                params.width, params.height, params.codec, caps.max_width, caps.max_height
            )));
        }
        let stream = CudaStream::new(&device)?;
        let state = State {
            device: device.clone(),
            stream,
            codec: params.codec,
            cuvid_codec,
            policy,
            decoder: None,
            output: None,
            pool: None,
            pool_size: surfaces.max(2),
            suppressed: VecDeque::new(),
            pending: Vec::new(),
            error: None,
            zero_copy: false,
            lent: VecDeque::new(),
            free: Vec::new(),
            retiring: Vec::new(),
        };
        let parser = VideoParser::new(cuvid_codec, 0, CLOCK_RATE, state)?;
        Ok(Self { parser: Some(parser), cuvid_codec, device })
    }

    /// Lends the decoder's mapped output surfaces as frame memory instead
    /// of copying them (see the module documentation). Emitted frames then
    /// hold a [`LentSurface`]: consumers must wait for it and record their
    /// use on their CUDA stream, and must not keep the frame beyond the
    /// next `decode`/`flush` call. Takes effect at the next sequence header.
    pub fn with_zero_copy(mut self, on: bool) -> Self {
        if let Some(p) = self.parser.as_mut() {
            p.handler_mut().zero_copy = on;
        }
        self
    }

    fn parser(&mut self) -> Result<&mut VideoParser<State>> {
        self.parser.as_mut().ok_or_else(|| Error::decode("NVDEC parser lost after a failed reset"))
    }

    /// Hands pending frames to `sink`; returns the first callback error.
    fn finish(&mut self, parse: Result<()>, sink: &mut dyn FnMut(Frame)) -> Result<()> {
        let state = self.parser()?.handler_mut();
        let frames = std::mem::take(&mut state.pending);
        let err = state.error.take();
        for f in frames {
            sink(f);
        }
        match err {
            Some(e) => Err(e),
            None => parse,
        }
    }
}

impl Decoder for NvdecDecoder {
    fn decode(
        &mut self,
        pkt: &EncodedPacket,
        emit: bool,
        sink: &mut dyn FnMut(Frame),
    ) -> Result<()> {
        if pkt.data.is_empty() {
            return Ok(());
        }
        let device = self.device.clone();
        let _ctx = device.bind()?;
        let parser = self.parser()?;
        // Unmap the surfaces whose readers are done.
        if let Err(e) = parser.handler_mut().reclaim() {
            tracing::debug!("NVDEC unmap: {e}");
        }
        if !emit {
            let st = parser.handler_mut();
            if st.suppressed.len() >= MAX_SUPPRESSED {
                st.suppressed.pop_front();
            }
            st.suppressed.push_back(pkt.pts);
        }
        let flags = PacketFlags { end_of_picture: true, discontinuity: false };
        let r = parser.parse(&pkt.data, Some(pkt.pts), flags);
        self.finish(r, sink)
    }

    fn flush(&mut self, sink: &mut dyn FnMut(Frame)) -> Result<()> {
        let device = self.device.clone();
        let _ctx = device.bind()?;
        let r = self.parser()?.end_of_stream();
        let r = self.finish(r, sink);
        // A parser does not accept data after end of stream: start a fresh
        // one, keeping the decoder (it is reused if the format matches).
        let mut state = self.parser.take().map(VideoParser::into_handler);
        if let Some(st) = state.as_mut() {
            st.suppressed.clear();
        }
        if let Some(st) = state {
            self.parser = Some(VideoParser::new(self.cuvid_codec, 0, CLOCK_RATE, st)?);
        }
        r
    }

    fn kind(&self) -> DecoderKind {
        DecoderKind::Nvdec
    }

    fn device(&self) -> Device {
        Device::Cuda(self.device.ordinal())
    }
}

/// Colour description of a sequence.
fn color_spec(codec: Codec, f: &CUVIDEOFORMAT) -> ColorSpec {
    if codec == Codec::Mjpeg {
        return ColorSpec { range: ColorRange::Full, matrix: ColorMatrix::Bt601 };
    }
    let sig = f.video_signal_description;
    let range = if sig.full_range() { ColorRange::Full } else { ColorRange::Limited };
    let height = (f.display_area.bottom - f.display_area.top).max(0) as u32;
    let matrix = match sig.matrix_coefficients {
        1 => ColorMatrix::Bt709,
        5 | 6 => ColorMatrix::Bt601,
        _ if height >= 720 => ColorMatrix::Bt709,
        _ => ColorMatrix::Bt601,
    };
    ColorSpec { range, matrix }
}

impl State {
    fn on_sequence(&mut self, f: &CUVIDEOFORMAT) -> Result<i32> {
        if f.bit_depth_luma_minus8 > 0 || f.bit_depth_chroma_minus8 > 0 {
            return Err(Error::decode(format!(
                "unsupported: {}-bit {} (the NVDEC backend handles 8-bit only for now)",
                f.bit_depth_luma_minus8 + 8,
                self.codec
            )));
        }
        let chroma = f.chroma_format;
        let caps = nv::decoder_caps(&self.device, self.cuvid_codec, chroma, 0)?;
        let chroma_name = match chroma {
            nv::cudaVideoChromaFormat_Monochrome => "4:0:0",
            nv::cudaVideoChromaFormat_420 => "4:2:0",
            nv::cudaVideoChromaFormat_422 => "4:2:2",
            _ => "4:4:4",
        };
        if !caps.supported {
            return Err(Error::decode(format!(
                "unsupported: {} {chroma_name} is not supported by NVDEC on {}",
                self.codec,
                self.device.name()
            )));
        }
        if !caps.fits(f.coded_width, f.coded_height) {
            return Err(Error::decode(format!(
                "unsupported: {}x{} {} exceeds NVDEC limits ({}x{})",
                f.coded_width, f.coded_height, self.codec, caps.max_width, caps.max_height
            )));
        }
        // Surface format: NV12 for 4:0:0 / 4:2:0 (and 4:2:2 when the driver
        // can downsample), planar 4:4:4 for 4:4:4.
        let (surface, format) = if chroma == nv::cudaVideoChromaFormat_444
            && caps.supports_output(nv::cudaVideoSurfaceFormat_YUV444)
        {
            (nv::cudaVideoSurfaceFormat_YUV444, PixelFormat::Yuv444p)
        } else if caps.supports_output(nv::cudaVideoSurfaceFormat_NV12)
            && chroma != nv::cudaVideoChromaFormat_444
        {
            (nv::cudaVideoSurfaceFormat_NV12, PixelFormat::Nv12)
        } else {
            return Err(Error::decode(format!(
                "unsupported: no 8-bit output surface for {} {chroma_name} (mask {:#x})",
                self.codec, caps.output_format_mask
            )));
        };

        let mut area = Rect {
            left: f.display_area.left,
            top: f.display_area.top,
            right: f.display_area.right,
            bottom: f.display_area.bottom,
        };
        if area.right <= area.left || area.bottom <= area.top {
            area = Rect {
                left: 0,
                top: 0,
                right: f.coded_width as i32,
                bottom: f.coded_height as i32,
            };
        }
        let display_w = (area.right - area.left) as u32;
        let display_h = (area.bottom - area.top) as u32;
        // Decode-time scaling: NVDEC resizes the display area into an even
        // target surface. Without it, odd sizes are padded to even ones and
        // only the visible part is copied out.
        let scaled = self.policy.target(display_w, display_h);
        let (width, height, target_w, target_h) = match scaled {
            Some((w, h)) => (w, h, w, h),
            None => (display_w, display_h, (display_w + 1) & !1, (display_h + 1) & !1),
        };
        let surfaces = (f.min_num_decode_surfaces as u32).max(1);
        let config = DecoderConfig {
            codec: self.cuvid_codec,
            chroma_format: chroma,
            bit_depth_minus8: 0,
            coded_width: f.coded_width,
            coded_height: f.coded_height,
            num_decode_surfaces: surfaces,
            num_output_surfaces: if self.lends() { LENT_SURFACES as u32 + 1 } else { 2 },
            output_format: surface,
            display_area: area,
            target_width: target_w,
            target_height: target_h,
            deinterlace: f.progressive_sequence == 0 && self.codec != Codec::Mjpeg,
        };
        let output = Output {
            width,
            height,
            surface_height: target_h,
            format,
            color: color_spec(self.codec, f),
            scaled_from: scaled.map(|_| (display_w, display_h)),
        };
        if self.decoder.as_ref().map(|d| *d.config()) != Some(config) {
            // Frames displayed earlier in this parse call may still hold
            // surfaces of the old decoder: copy them out, unmap what is
            // free, then destroy (NVDEC sessions are a limited resource).
            self.retire_decoder();
            self.decoder = Some(VideoDecoder::new(&self.device, &config)?);
            tracing::debug!(
                codec = %self.codec,
                width = display_w,
                height = display_h,
                surfaces,
                ?format,
                output = %format_args!("{width}x{height}"),
                "NVDEC decoder created"
            );
        }
        let byte_len = FrameDesc::packed(width, height, format, output.color).byte_len();
        if self.pool.as_ref().map(BufferPool::byte_len) != Some(byte_len) {
            self.pool = Some(BufferPool::new(&self.device, byte_len, self.pool_size));
        }
        self.output = Some(output);
        Ok(surfaces as i32)
    }

    /// Zero-copy applies to this stream (MJPEG post-processing runs on the
    /// legacy default stream: always copied).
    fn lends(&self) -> bool {
        self.zero_copy && self.codec != Codec::Mjpeg
    }

    /// Unmaps every lent surface that no frame references any more and
    /// whose recorded readers have completed (never blocks).
    fn reclaim(&mut self) -> Result<()> {
        if !self.retiring.is_empty() {
            self.reclaim_retired();
        }
        let Some(dec) = &self.decoder else { return Ok(()) };
        let mut i = 0;
        while i < self.lent.len() {
            let s = &self.lent[i];
            if Arc::strong_count(s) == 1 && s.is_idle()? {
                let s = self.lent.remove(i).expect("index checked");
                // SAFETY: mapped by `lend_surface` on this decoder, unmapped
                // once (removed from `lent`); no frame references it and
                // every recorded reader has completed.
                unsafe { dec.unmap_raw(s.device_ptr())? };
                self.free.push(s);
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// Makes room for one more lent surface: waits for the oldest surface
    /// nobody references any more. Returns `false` when every lent surface
    /// is still referenced (the caller copies instead).
    fn make_room(&mut self) -> Result<bool> {
        self.reclaim()?;
        if self.lent.len() < LENT_SURFACES {
            return Ok(true);
        }
        let Some(dec) = &self.decoder else { return Ok(false) };
        let Some(i) = self.lent.iter().position(|s| Arc::strong_count(s) == 1) else {
            return Ok(false);
        };
        let s = self.lent.remove(i).expect("index checked");
        s.wait_idle()?;
        // SAFETY: as in `reclaim`, after waiting for the readers.
        unsafe { dec.unmap_raw(s.device_ptr())? };
        self.free.push(s);
        Ok(true)
    }

    /// Unmaps the surfaces of retired decoders that nobody references any
    /// more, and destroys a retired decoder once all its surfaces are back.
    fn reclaim_retired(&mut self) {
        for r in &mut self.retiring {
            let mut i = 0;
            while i < r.surfaces.len() {
                let s = &r.surfaces[i];
                if Arc::strong_count(s) == 1 && s.is_idle().unwrap_or(true) {
                    let s = r.surfaces.swap_remove(i);
                    // SAFETY: mapped on this (retired) decoder, unmapped once,
                    // unreferenced and its readers have completed.
                    if let Err(e) = unsafe { r.decoder.unmap_raw(s.device_ptr()) } {
                        tracing::debug!("NVDEC unmap: {e}");
                    }
                    self.free.push(s);
                } else {
                    i += 1;
                }
            }
        }
        self.retiring.retain(|r| !r.surfaces.is_empty());
    }

    /// Replaces lent surfaces held by frames still waiting in `pending`
    /// with copies (pooled buffers), so the surfaces can be unmapped before
    /// the decoder is reconfigured or dropped. The copies run on the
    /// decoder's stream, after the post-processing that filled the
    /// surfaces.
    fn detach_pending(&mut self) -> Result<()> {
        let mut copied = false;
        for i in 0..self.pending.len() {
            let Some(lent) = lent_of(&self.pending[i]) else { continue };
            let f = &self.pending[i];
            let packed =
                FrameDesc::packed(f.desc.width, f.desc.height, f.desc.format, f.desc.color);
            let need = packed.byte_len();
            let buf = match &self.pool {
                Some(p) if p.byte_len() == need => p.get()?,
                _ => Arc::new(DeviceBuffer::alloc(&self.device, need)?),
            };
            let (w, h) = (f.desc.width as usize, f.desc.height as usize);
            let planes: Vec<(usize, usize, usize)> = match f.desc.format {
                PixelFormat::Nv12 => vec![(0, w, h), (1, w.div_ceil(2) * 2, h.div_ceil(2))],
                fmt => (0..fmt.plane_count()).map(|i| (i, w, h)).collect(),
            };
            for (p, row, rows) in planes {
                let src = f.desc.planes[p];
                let dst = packed.planes[p];
                // SAFETY: the lent surface is still mapped (we hold a
                // reference and unmap only after the synchronisation below)
                // and holds `rows` rows of `src.pitch` bytes for this plane;
                // `buf` was sized for `packed`.
                unsafe {
                    self.stream.memcpy_2d_async(&Copy2d {
                        src: lent.device_ptr() + src.offset as u64,
                        src_host: false,
                        src_pitch: src.pitch,
                        dst: buf.device_ptr() + dst.offset as u64,
                        dst_host: false,
                        dst_pitch: dst.pitch,
                        width_bytes: row,
                        height: rows,
                    })?;
                }
            }
            let f = &mut self.pending[i];
            f.desc = packed;
            // Drops this frame's reference to the lent surface (the copy is
            // queued; the surface stays mapped until we unmap it below).
            f.data = FrameData::Device(buf);
            copied = true;
        }
        if copied {
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// Takes the current decoder out (resolution change, drop): copies the
    /// surfaces pending frames still hold, unmaps every lent surface nobody
    /// references, and destroys the decoder - unless a frame outside the
    /// decoder still holds one of its surfaces (a consumer breaking the
    /// "drop right after preprocessing" contract), in which case the
    /// decoder is retired and destroyed once those references are gone.
    fn retire_decoder(&mut self) {
        if let Err(e) = self.detach_pending() {
            tracing::warn!("NVDEC: copying pending frames out of lent surfaces failed: {e}");
            // Never hand out frames whose surfaces may be unmapped.
            self.pending.retain(|f| lent_of(f).is_none());
        }
        let Some(decoder) = self.decoder.take() else {
            self.lent.clear();
            return;
        };
        let mut held = Vec::new();
        for s in self.lent.drain(..) {
            if Arc::strong_count(&s) > 1 {
                held.push(s);
                continue;
            }
            if let Err(e) = s.wait_idle() {
                tracing::debug!("NVDEC surface wait: {e}");
            }
            // SAFETY: mapped on this decoder, unmapped once, unreferenced and
            // its readers have completed.
            if let Err(e) = unsafe { decoder.unmap_raw(s.device_ptr()) } {
                tracing::debug!("NVDEC unmap: {e}");
            }
            self.free.push(s);
        }
        if held.is_empty() {
            drop(decoder);
        } else {
            tracing::debug!(n = held.len(), "NVDEC decoder retired while frames hold its surfaces");
            self.retiring.push(Retired { decoder, surfaces: held });
        }
    }

    /// Maps the surface of `info` and lends it as the frame's memory.
    fn lend_surface(&mut self, info: &CUVIDPARSERDISPINFO, out: Output) -> Result<Frame> {
        let mut slot = match self.free.pop() {
            Some(s) if Arc::strong_count(&s) == 1 => s,
            _ => Arc::new(LentSurface::new(&self.device)?),
        };
        let dec = self.decoder.as_ref().ok_or_else(|| Error::decode("no NVDEC decoder"))?;
        let (ptr, pitch) = dec.map_raw(info, &self.stream)?;
        let rows = out.surface_height as usize;
        let mut desc = FrameDesc::packed(out.width, out.height, out.format, out.color);
        let n_planes = out.format.plane_count();
        for (i, p) in desc.planes.iter_mut().enumerate().take(n_planes) {
            *p = camtensor_core::PlaneDesc { offset: pitch * rows * i, pitch };
        }
        let len = match out.format {
            PixelFormat::Nv12 => pitch * rows + pitch * rows.div_ceil(2),
            _ => pitch * rows * n_planes,
        };
        let lent = match Arc::get_mut(&mut slot) {
            Some(s) => s.lend(ptr, len, &self.stream),
            None => Err(Error::decode("NVDEC surface slot still referenced")),
        };
        if let Err(e) = lent {
            // SAFETY: just mapped on this decoder, never handed out.
            let _ = unsafe { dec.unmap_raw(ptr) };
            return Err(e);
        }
        self.lent.push_back(slot.clone());
        Ok(Frame {
            desc,
            data: FrameData::Device(slot),
            pts: info.timestamp,
            scaled_from: out.scaled_from,
        })
    }

    fn on_display(&mut self, info: &CUVIDPARSERDISPINFO) -> Result<()> {
        if let Some(i) = self.suppressed.iter().position(|&p| p == info.timestamp) {
            self.suppressed.remove(i);
            return Ok(());
        }
        if let (true, Some(out)) = (self.lends(), self.output)
            && self.decoder.is_some()
            && self.make_room()?
        {
            let frame = self.lend_surface(info, out)?;
            if let Some(dec) = &self.decoder
                && dec.had_error(info.picture_index) == Some(true)
            {
                tracing::debug!(pts = info.timestamp, "NVDEC reported a (concealed) decode error");
            }
            self.pending.push(frame);
            return Ok(());
        }
        let (Some(dec), Some(out), Some(pool)) = (&self.decoder, self.output, &self.pool) else {
            return Err(Error::decode("NVDEC display callback before sequence header"));
        };
        let desc = FrameDesc::packed(out.width, out.height, out.format, out.color);
        let buf = pool.get()?;
        {
            let mapped = dec.map(info, &self.stream)?;
            if self.codec == Codec::Mjpeg {
                // NVDEC JPEG post-processing runs on the legacy default
                // stream, which our non-blocking stream does not wait for.
                self.device.synchronize_default_stream()?;
            }
            let (src, pitch) = (mapped.device_ptr(), mapped.pitch());
            let plane_src = pitch as u64 * out.surface_height as u64;
            let (w, h) = (out.width as usize, out.height as usize);
            let copies: Vec<(u64, usize, usize, usize)> = match out.format {
                PixelFormat::Nv12 => {
                    vec![(src, 0, w, h), (src + plane_src, 1, w.div_ceil(2) * 2, h.div_ceil(2))]
                }
                _ => (0..3).map(|i| (src + plane_src * i as u64, i, w, h)).collect(),
            };
            for (plane_ptr, i, row, rows) in copies {
                let p = desc.planes[i];
                // SAFETY: the mapped surface holds `rows` rows of `pitch`
                // bytes per plane (planes `surface_height` rows apart), and
                // the pooled buffer was sized for `desc`; the copy completes
                // before `mapped` is unmapped (synchronize below).
                unsafe {
                    self.stream.memcpy_2d_async(&Copy2d {
                        src: plane_ptr,
                        src_host: false,
                        src_pitch: pitch,
                        dst: buf.device_ptr() + p.offset as u64,
                        dst_host: false,
                        dst_pitch: p.pitch,
                        width_bytes: row,
                        height: rows,
                    })?;
                }
            }
            self.stream.synchronize()?;
        }
        if dec.had_error(info.picture_index) == Some(true) {
            tracing::debug!(pts = info.timestamp, "NVDEC reported a (concealed) decode error");
        }
        self.pending.push(Frame {
            desc,
            data: FrameData::Device(buf),
            pts: info.timestamp,
            scaled_from: out.scaled_from,
        });
        Ok(())
    }

    fn fail(&mut self, e: Error) -> i32 {
        if self.error.is_none() {
            self.error = Some(e);
        }
        0
    }
}

impl Drop for State {
    fn drop(&mut self) {
        self.pending.clear();
        self.retire_decoder();
        self.reclaim_retired();
        // Surfaces still referenced outside the decoder (contract broken):
        // leak their decoders rather than unmap memory someone may read.
        for r in self.retiring.drain(..) {
            tracing::warn!(
                n = r.surfaces.len(),
                "NVDEC decoder dropped while frames hold its surfaces; leaking it"
            );
            std::mem::forget(r.surfaces);
            std::mem::forget(r.decoder);
        }
    }
}

impl ParserHandler for State {
    fn sequence(&mut self, format: &CUVIDEOFORMAT) -> i32 {
        match self.on_sequence(format) {
            Ok(n) => n,
            Err(e) => self.fail(e),
        }
    }

    fn decode(&mut self, pic: &mut PictureParams<'_>) -> i32 {
        let Some(dec) = &self.decoder else {
            return self.fail(Error::decode("NVDEC picture before sequence header"));
        };
        match dec.decode(pic) {
            Ok(()) => 1,
            Err(e) => self.fail(e),
        }
    }

    fn display(&mut self, info: Option<&CUVIDPARSERDISPINFO>) -> i32 {
        let Some(info) = info else { return 1 };
        match self.on_display(info) {
            Ok(()) => 1,
            Err(e) => self.fail(e),
        }
    }
}
