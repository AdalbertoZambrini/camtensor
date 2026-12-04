//! Image statistics of a batch of small images (e.g. crops) in one launch:
//! variance of the Laplacian of the luma (sharpness), mean luma (brightness)
//! and luma standard deviation (contrast) over a window of each image. See `kernels/image_stats.cu` for the exact definition.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use camtensor_core::{DType, Error, Layout, Result};

use crate::device::CudaDevice;
use crate::module::{Function, LaunchConfig, Module};
use crate::stream::CudaStream;

/// PTX generated from `kernels/image_stats.cu` (see `cargo run -p xtask -- ptx`).
pub const IMAGE_STATS_PTX: &str = include_str!("../kernels/image_stats.ptx");

/// Floats written per image: `[laplacian_var, mean, std, pixel_count]`.
pub const STATS_PER_IMAGE: usize = 4;

const THREADS: u32 = 256;

/// Mirror of `CtStatsParams` in `image_stats.cu`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StatsParams {
    src: u64,
    dst: u64,
    n_images: i32,
    width: i32,
    height: i32,
    channels: i32,
    nhwc: i32,
    dtype: i32,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    inv_a: [f32; 3],
    inv_b: [f32; 3],
    luma_w: [f32; 3],
    reserved: i32,
}

/// Layout of the images and how to turn stored values back into pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StatsInput {
    /// Image width.
    pub width: u32,
    /// Image height.
    pub height: u32,
    /// Channels (1 or 3).
    pub channels: u32,
    /// Memory layout.
    pub layout: Layout,
    /// Element type.
    pub dtype: DType,
    /// `pixel = value * inv_a[c] + inv_b[c]` (inverse of the normalisation;
    /// `[1; 3]`, `[0; 3]` for raw values).
    pub inv_a: [f32; 3],
    /// See `inv_a`.
    pub inv_b: [f32; 3],
    /// Luma weights per stored channel (e.g. BT.601 `0.299, 0.587, 0.114`
    /// for RGB, reversed for BGR, `[1, 0, 0]` for gray).
    pub luma_w: [f32; 3],
    /// Window `[x0, y0, x1, y1)`; clamped to one pixel inside the border.
    pub window: [u32; 4],
}

impl StatsInput {
    /// Window clamped so that every Laplacian tap is inside the image.
    pub fn clamped_window(&self) -> [u32; 4] {
        let [x0, y0, x1, y1] = self.window;
        let (w, h) = (self.width, self.height);
        let x0 = x0.max(1);
        let y0 = y0.max(1);
        let x1 = x1.min(w.saturating_sub(1)).max(x0);
        let y1 = y1.min(h.saturating_sub(1)).max(y0);
        [x0, y0, x1, y1]
    }

    /// Bytes taken by one image.
    pub fn image_bytes(&self) -> usize {
        self.width as usize * self.height as usize * self.channels as usize * self.dtype.size()
    }
}

/// The loaded statistics kernel for one device.
pub struct ImageStatsKernel {
    module: Module,
    func: Function,
    device: Arc<CudaDevice>,
}

impl std::fmt::Debug for ImageStatsKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageStatsKernel").field("device", &self.device.ordinal()).finish()
    }
}

static KERNELS: OnceLock<Mutex<HashMap<u32, Arc<ImageStatsKernel>>>> = OnceLock::new();

impl ImageStatsKernel {
    /// Returns the kernel for `device`, JIT-compiling the PTX on first use.
    pub fn get(device: &Arc<CudaDevice>) -> Result<Arc<ImageStatsKernel>> {
        let cache = KERNELS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = map.get(&device.ordinal()) {
            return Ok(k.clone());
        }
        let module = Module::load_ptx(device, IMAGE_STATS_PTX)?;
        let func = module.function("ct_image_stats")?;
        let k = Arc::new(ImageStatsKernel { module, func, device: device.clone() });
        map.insert(device.ordinal(), k.clone());
        Ok(k)
    }

    /// Computes the statistics of `n` consecutive images starting at device
    /// address `src` into `n * STATS_PER_IMAGE` floats at `dst`,
    /// asynchronously on `stream`.
    ///
    /// # Safety
    /// `src` must address `n * input.image_bytes()` readable bytes and `dst`
    /// `n * STATS_PER_IMAGE * 4` writable bytes of device memory on this
    /// device, both valid until the work on `stream` has completed.
    pub unsafe fn launch(
        &self,
        stream: &CudaStream,
        src: u64,
        n: usize,
        input: &StatsInput,
        dst: u64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if stream.device().ordinal() != self.device.ordinal() {
            return Err(Error::cuda("stream and kernel must share a device"));
        }
        if !matches!(input.channels, 1 | 3) || input.width < 3 || input.height < 3 {
            return Err(Error::config("image stats: need 1 or 3 channels and at least 3x3"));
        }
        let n_images = i32::try_from(n).map_err(|_| Error::config("too many images"))?;
        let [x0, y0, x1, y1] = input.clamped_window();
        let mut params = StatsParams {
            src,
            dst,
            n_images,
            width: input.width as i32,
            height: input.height as i32,
            channels: input.channels as i32,
            nhwc: (input.layout == Layout::Nhwc) as i32,
            dtype: match input.dtype {
                DType::U8 => 0,
                DType::F16 => 1,
                DType::F32 => 2,
            },
            x0: x0 as i32,
            y0: y0 as i32,
            x1: x1 as i32,
            y1: y1 as i32,
            inv_a: input.inv_a,
            inv_b: input.inv_b,
            luma_w: input.luma_w,
            reserved: 0,
        };
        let cfg = LaunchConfig { grid: (n as u32, 1, 1), block: (THREADS, 1, 1), shared_mem: 0 };
        let mut args = [&mut params as *mut StatsParams as *mut c_void];
        // SAFETY: the kernel takes one `CtStatsParams` by value, mirrored by
        // `StatsParams` (layout asserted in tests); memory validity is the
        // caller's contract.
        unsafe { self.module.launch(self.func, cfg, stream, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[test]
    fn params_layout() {
        assert_eq!(offset_of!(StatsParams, n_images), 16);
        assert_eq!(offset_of!(StatsParams, nhwc), 32);
        assert_eq!(offset_of!(StatsParams, x0), 40);
        assert_eq!(offset_of!(StatsParams, inv_a), 56);
        assert_eq!(offset_of!(StatsParams, inv_b), 68);
        assert_eq!(offset_of!(StatsParams, luma_w), 80);
        assert_eq!(offset_of!(StatsParams, reserved), 92);
        assert_eq!(size_of::<StatsParams>(), 96);
    }

    #[test]
    fn ptx_is_embedded() {
        assert!(IMAGE_STATS_PTX.contains(".entry ct_image_stats"));
        assert!(IMAGE_STATS_PTX.contains(".target sm_52"));
    }

    #[test]
    fn window_is_clamped() {
        let s = StatsInput {
            width: 112,
            height: 112,
            channels: 3,
            layout: Layout::Nchw,
            dtype: DType::F32,
            inv_a: [1.0; 3],
            inv_b: [0.0; 3],
            luma_w: [0.299, 0.587, 0.114],
            window: [0, 0, 200, 200],
        };
        assert_eq!(s.clamped_window(), [1, 1, 111, 111]);
    }
}
