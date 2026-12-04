//! CUDA glue: device tensors, uploads and the fused preprocessing kernel.

use std::sync::Arc;

use parking_lot::Mutex;

use crate::output::Fence;
use camtensor_core::{Affine2, Device, Error, Frame, FrameData, Result, TensorSpec};
use camtensor_cuda::nvdec::LentSurface;
use camtensor_cuda::{
    BufferPool, CudaDevice, CudaEvent, CudaStream, DeviceBuffer, Preprocessor, SampleItem,
    SourceImage,
};

use crate::tensor::TensorStorage;

/// An opened CUDA device with its preprocessing kernel loaded.
pub(crate) struct Gpu {
    device: Arc<CudaDevice>,
    pre: Arc<Preprocessor>,
}

impl Gpu {
    pub(crate) fn open(ordinal: u32) -> Result<Self> {
        if !camtensor_cuda::is_available() {
            return Err(Error::unavailable("CUDA driver not found"));
        }
        let device = CudaDevice::get(ordinal)?;
        let pre = Preprocessor::get(&device)?;
        tracing::info!(gpu = device.name(), ordinal, "CUDA device ready");
        Ok(Self { device, pre })
    }

    pub(crate) fn ordinal(&self) -> u32 {
        self.device.ordinal()
    }

    pub(crate) fn alloc_tensor(&self, len: usize) -> Result<TensorStorage> {
        Ok(TensorStorage::Device(Box::new(DeviceBuffer::zeroed(&self.device, len.max(1))?)))
    }

    /// Page-locked host memory for CPU outputs of a CUDA engine: device to
    /// host copies then run as direct DMA instead of staged pageable copies.
    pub(crate) fn alloc_pinned(&self, len: usize) -> Result<TensorStorage> {
        let mut buf = camtensor_cuda::PinnedHostBuffer::new(&self.device, len.max(1))?;
        buf.as_mut_slice().fill(0);
        let ptr = buf.as_mut_ptr();
        // SAFETY: the pinned allocation is page aligned (>= HOST_ALIGN), was
        // just zeroed, stays alive inside the boxed owner and is only
        // accessed through the returned buffer.
        let host = unsafe { crate::tensor::AlignedBuf::from_owner(ptr, len, Box::new(buf)) };
        Ok(TensorStorage::Host(host))
    }

    pub(crate) fn memset_zero(&self, addr: u64, len: usize) -> Result<()> {
        let stream = CudaStream::new(&self.device)?;
        let zeros = vec![0u8; len];
        // SAFETY: `addr..addr+len` is a slot inside a live device batch
        // buffer; `zeros` outlives the copy because we synchronise.
        unsafe { stream.memcpy_htod_async(addr, zeros.as_ptr(), len)? };
        stream.synchronize()
    }

    pub(crate) fn worker(&self) -> Result<Worker> {
        Ok(Worker {
            device: self.device.clone(),
            pre: self.pre.clone(),
            stream: CudaStream::new(&self.device)?,
            upload_pool: None,
            scratch: None,
            events: Arc::new(Mutex::new(Vec::new())),
        })
    }
}

/// Recycled CUDA events of a worker (one per in-flight image).
type EventPool = Arc<Mutex<Vec<CudaEvent>>>;

/// Events retained per worker; more in flight are created and destroyed.
const MAX_POOLED_EVENTS: usize = 64;

/// The NVDEC surface lent as `frame`'s memory, if any.
fn lent_surface(frame: &Frame) -> Option<&LentSurface> {
    match &frame.data {
        FrameData::Device(m) => m.as_any().downcast_ref::<LentSurface>(),
        FrameData::Host(_) => None,
    }
}

/// Per-thread GPU context: one CUDA stream plus staging buffers.
pub(crate) struct Worker {
    device: Arc<CudaDevice>,
    pre: Arc<Preprocessor>,
    stream: CudaStream,
    upload_pool: Option<BufferPool>,
    scratch: Option<DeviceBuffer>,
    events: EventPool,
}

impl Worker {
    /// Uploads a host frame to a pooled device buffer.
    pub(crate) fn upload_frame(&mut self, frame: &Frame) -> Result<Frame> {
        let FrameData::Host(bytes) = &frame.data else { return Ok(frame.clone()) };
        let need = frame.desc.byte_len().min(bytes.len());
        if self.upload_pool.as_ref().is_none_or(|p| p.byte_len() < need) {
            self.upload_pool = Some(BufferPool::new(&self.device, need, 8));
        }
        let buf = self.upload_pool.as_ref().expect("pool").get()?;
        self.stream.upload(&buf, 0, &bytes[..need])?;
        Ok(Frame {
            desc: frame.desc,
            data: FrameData::Device(buf),
            pts: frame.pts,
            scaled_from: frame.scaled_from,
        })
    }

    /// Preprocesses `frame` (device memory) into each `(sampling, addr)`
    /// destination. Destinations are device pointers when `out_device` is
    /// CUDA and host pointers otherwise (rendered on the GPU, then copied).
    pub(crate) fn write_image(
        &mut self,
        frame: &Frame,
        items: &[(Affine2, u64)],
        spec: &TensorSpec,
        out_device: Device,
    ) -> Result<Option<Fence>> {
        let frame = match &frame.data {
            FrameData::Host(_) => self.upload_frame(frame)?,
            FrameData::Device(m) if m.device_ordinal() != self.device.ordinal() => {
                return Err(Error::cuda("frame lives on another CUDA device"));
            }
            FrameData::Device(_) => frame.clone(),
        };
        let src = SourceImage::from_frame(&frame)?;
        let img = spec.image_bytes();
        // A surface lent by NVDEC: wait (on the GPU) for its post-processing
        // and tell the decoder when our reads are done; the decoder unmaps
        // it, so the fence must not keep the frame.
        let lent = lent_surface(&frame);
        if let Some(s) = lent {
            s.wait_ready(&self.stream)?;
        }
        match out_device {
            Device::Cuda(_) => {
                let samples: Vec<SampleItem> = items
                    .iter()
                    .map(|(s, addr)| SampleItem { sampling: s.0, dst_ptr: *addr })
                    .collect();
                // SAFETY: each destination is a distinct, reserved slot of
                // `img` bytes inside a live device buffer on this device; the
                // source frame is kept alive by the returned fence until the
                // kernel has finished.
                let launched = unsafe { self.pre.preprocess(&self.stream, &src, &samples, spec) };
                // Record the use even after a failed (possibly partial) launch.
                if let Some(s) = lent {
                    s.record_use(&self.stream)?;
                }
                launched?;
                // No host wait here: record an event and let the consumer wait
                // once per batch. The fence owns the source frame (unless
                // lent) so its buffer cannot be recycled while the kernel
                // reads it. Events are recycled through the worker's pool.
                let event = match self.events.lock().pop() {
                    Some(e) => e,
                    None => CudaEvent::new(&self.device, false)?,
                };
                event.record(&self.stream)?;
                let keep = if lent.is_some() { None } else { Some(frame) };
                let pool = self.events.clone();
                Ok(Some(Box::new(move || {
                    if let Err(e) = event.synchronize() {
                        tracing::error!("cuda event wait failed: {e}");
                    }
                    drop(keep);
                    let mut p = pool.lock();
                    if p.len() < MAX_POOLED_EVENTS {
                        p.push(event);
                    }
                })))
            }
            _ => {
                let need = img * items.len();
                if self.scratch.as_ref().is_none_or(|b| b.byte_len() < need) {
                    self.scratch = Some(DeviceBuffer::alloc(&self.device, need.max(1))?);
                }
                let scratch = self.scratch.as_ref().expect("scratch");
                let samplings: Vec<Affine2> = items.iter().map(|(s, _)| *s).collect();
                if let Err(e) =
                    self.pre.preprocess_into(&self.stream, &src, &samplings, scratch, 0, spec)
                {
                    // A partial launch may still read a lent surface.
                    if lent.is_some() {
                        let _ = self.stream.synchronize();
                    }
                    return Err(e);
                }
                for (i, (_, addr)) in items.iter().enumerate() {
                    // SAFETY: `addr` is a reserved host slot of `img` bytes;
                    // the scratch range is inside the allocation; we
                    // synchronise before the slot is published.
                    unsafe {
                        self.stream.memcpy_dtoh_async(
                            *addr as *mut u8,
                            scratch.device_ptr() + (i * img) as u64,
                            img,
                        )?
                    };
                }
                if let Some(s) = lent {
                    s.record_use(&self.stream)?;
                }
                // Host destinations and the shared scratch buffer: wait here.
                self.stream.synchronize()?;
                Ok(None)
            }
        }
    }

    /// Image statistics (sharpness, brightness, contrast) of `n` images at
    /// device address `src`; 4 floats per image.
    pub(crate) fn image_stats(
        &mut self,
        src: u64,
        n: usize,
        input: &camtensor_cuda::StatsInput,
    ) -> Result<Vec<f32>> {
        let kernel = camtensor_cuda::ImageStatsKernel::get(&self.device)?;
        let mut out = vec![0f32; n * camtensor_cuda::STATS_PER_IMAGE];
        let buf = DeviceBuffer::alloc(&self.device, (out.len() * 4).max(4))?;
        // SAFETY: the caller guarantees `src` addresses `n` images of
        // `input.image_bytes()` bytes in a live device tensor; `buf` holds
        // the output and lives until the stream is synchronised below.
        unsafe { kernel.launch(&self.stream, src, n, input, buf.device_ptr())? };
        // SAFETY: `out` has exactly `buf`'s used size and outlives the copy
        // (synchronised before returning).
        unsafe {
            self.stream.memcpy_dtoh_async(
                out.as_mut_ptr() as *mut u8,
                buf.device_ptr(),
                out.len() * 4,
            )?
        };
        self.stream.synchronize()?;
        Ok(out)
    }

    /// Copies device memory at `src` into `dst`.
    pub(crate) fn download(&mut self, src: u64, dst: &mut [u8]) -> Result<()> {
        // SAFETY: `src` addresses a live device tensor of at least
        // `dst.len()` bytes (checked by the caller); we synchronise before
        // returning so `dst` outlives the copy.
        unsafe { self.stream.memcpy_dtoh_async(dst.as_mut_ptr(), src, dst.len())? };
        self.stream.synchronize()
    }
}
