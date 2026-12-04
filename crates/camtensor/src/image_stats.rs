//! Image statistics of tensor batches (variance of the Laplacian, mean and
//! standard deviation of the luma) on the GPU or the CPU: see
//! [`crate::Engine::image_stats`].

use serde::Serialize;

use camtensor_core::{ColorOrder, DType, Error, Layout, Result, TensorSpec};

/// Statistics of an image window (see [`crate::Engine::image_stats`]).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct ImageStats {
    /// Variance of the 4-neighbour Laplacian of the luma (0..255 units).
    pub laplacian_var: f32,
    /// Mean luma.
    pub mean: f32,
    /// Standard deviation of the luma.
    pub std: f32,
}

/// How to read a batch of images for [`image_stats_host`] and the GPU
/// kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StatsLayout {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub layout: Layout,
    pub dtype: DType,
    pub inv_a: [f32; 3],
    pub inv_b: [f32; 3],
    pub luma_w: [f32; 3],
    pub window: [u32; 4],
}

impl StatsLayout {
    /// Layout of images made with `spec`, window as fractions.
    pub(crate) fn new(spec: &TensorSpec, window: [f32; 4]) -> Self {
        let (a, b) = spec.normalize.affine_coeffs();
        let raw = spec.dtype == DType::U8;
        let inv_a = std::array::from_fn(|c| if raw { 1.0 } else { 1.0 / a[c] });
        let inv_b = std::array::from_fn(|c| if raw { 0.0 } else { -b[c] / a[c] });
        let luma_w = match spec.color {
            ColorOrder::Rgb => [0.299, 0.587, 0.114],
            ColorOrder::Bgr => [0.114, 0.587, 0.299],
            ColorOrder::Gray => [1.0, 0.0, 0.0],
        };
        let (w, h) = (spec.width as f32, spec.height as f32);
        let window = [
            (window[0] * w).floor() as u32,
            (window[1] * h).floor() as u32,
            (window[2] * w).ceil() as u32,
            (window[3] * h).ceil() as u32,
        ];
        let mut s = Self {
            width: spec.width,
            height: spec.height,
            channels: spec.channels() as u32,
            layout: spec.layout,
            dtype: spec.dtype,
            inv_a,
            inv_b,
            luma_w,
            window,
        };
        s.window = s.clamped_window();
        s
    }

    /// Window clamped one pixel inside the border.
    pub(crate) fn clamped_window(&self) -> [u32; 4] {
        let [x0, y0, x1, y1] = self.window;
        let x0 = x0.max(1);
        let y0 = y0.max(1);
        let x1 = x1.min(self.width.saturating_sub(1)).max(x0);
        let y1 = y1.min(self.height.saturating_sub(1)).max(y0);
        [x0, y0, x1, y1]
    }

    pub(crate) fn image_bytes(&self) -> usize {
        self.width as usize * self.height as usize * self.channels as usize * self.dtype.size()
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn to_cuda(self) -> camtensor_cuda::StatsInput {
        camtensor_cuda::StatsInput {
            width: self.width,
            height: self.height,
            channels: self.channels,
            layout: self.layout,
            dtype: self.dtype,
            inv_a: self.inv_a,
            inv_b: self.inv_b,
            luma_w: self.luma_w,
            window: self.window,
        }
    }
}

/// CPU implementation of the statistics kernel (`kernels/image_stats.cu`):
/// same per-pixel f32 arithmetic, f64 accumulation.
pub(crate) fn image_stats_host(bytes: &[u8], n: usize, s: &StatsLayout) -> Result<Vec<ImageStats>> {
    let img = s.image_bytes();
    if bytes.len() < n * img {
        return Err(Error::config("image stats: buffer too small"));
    }
    if s.width < 3 || s.height < 3 || !matches!(s.channels, 1 | 3) {
        return Err(Error::config("image stats: need 1 or 3 channels and at least 3x3"));
    }
    let (w, h, ch) = (s.width as usize, s.height as usize, s.channels as usize);
    let [x0, y0, x1, y1] = s.clamped_window().map(|v| v as usize);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let data = &bytes[i * img..(i + 1) * img];
        let load = |idx: usize| -> f32 {
            match s.dtype {
                DType::U8 => data[idx] as f32,
                DType::F16 => {
                    let b = [data[2 * idx], data[2 * idx + 1]];
                    f16_to_f32(u16::from_le_bytes(b))
                }
                DType::F32 => {
                    let b =
                        [data[4 * idx], data[4 * idx + 1], data[4 * idx + 2], data[4 * idx + 3]];
                    f32::from_le_bytes(b)
                }
            }
        };
        let luma = |x: usize, y: usize| -> f32 {
            let mut l = 0.0f32;
            for c in 0..ch {
                let idx = match s.layout {
                    Layout::Nhwc => (y * w + x) * ch + c,
                    Layout::Nchw => c * w * h + y * w + x,
                };
                let px = load(idx) * s.inv_a[c] + s.inv_b[c];
                l += s.luma_w[c] * px;
            }
            l
        };
        let (mut s_lap, mut s_lap2, mut s_l, mut s_l2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for y in y0..y1 {
            for x in x0..x1 {
                let c = luma(x, y);
                let lap =
                    4.0 * c - luma(x - 1, y) - luma(x + 1, y) - luma(x, y - 1) - luma(x, y + 1);
                s_lap += lap as f64;
                s_lap2 += lap as f64 * lap as f64;
                s_l += c as f64;
                s_l2 += c as f64 * c as f64;
            }
        }
        let count = (x1 - x0) * (y1 - y0);
        if count == 0 {
            out.push(ImageStats::default());
            continue;
        }
        let nf = count as f64;
        let lm = s_lap / nf;
        let m = s_l / nf;
        out.push(ImageStats {
            laplacian_var: (s_lap2 / nf - lm * lm).max(0.0) as f32,
            mean: m as f32,
            std: (s_l2 / nf - m * m).max(0.0).sqrt() as f32,
        });
    }
    Ok(out)
}

/// IEEE half to single precision.
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalise.
            let mut e = 127 - 15 + 1;
            let mut m = m;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use camtensor_core::Normalize;

    #[test]
    fn host_stats_match_definition() {
        // u8 NHWC gray 5x5 checkerboard: interior Laplacian = +-4*255... use
        // a known pattern: vertical stripes 0/100.
        let spec = TensorSpec {
            width: 6,
            height: 5,
            dtype: DType::U8,
            layout: Layout::Nhwc,
            color: ColorOrder::Gray,
            ..Default::default()
        };
        let data: Vec<u8> = (0..30).map(|i| if (i % 6) % 2 == 0 { 0 } else { 100 }).collect();
        let s = StatsLayout::new(&spec, [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(s.window, [1, 1, 5, 4]);
        let st = image_stats_host(&data, 1, &s).unwrap();
        // Laplacian: on 0 columns 4*0 - 2*100 = -200, on 100 columns +200.
        assert!((st[0].laplacian_var - 40000.0).abs() < 1e-2, "{st:?}");
        assert!((st[0].mean - 50.0).abs() < 1e-4);
        assert!((st[0].std - 50.0).abs() < 1e-4);
        // f32 normalised RGB gives the same luma statistics.
        let spec = TensorSpec {
            width: 6,
            height: 5,
            dtype: DType::F32,
            layout: Layout::Nchw,
            color: ColorOrder::Rgb,
            normalize: Normalize::SYMMETRIC,
            ..Default::default()
        };
        let (a, b) = spec.normalize.affine_coeffs();
        let mut bytes = Vec::new();
        for c in 0..3 {
            for &v in &data {
                bytes.extend_from_slice(&(v as f32 * a[c] + b[c]).to_le_bytes());
            }
        }
        let st2 =
            image_stats_host(&bytes, 1, &StatsLayout::new(&spec, [0.0, 0.0, 1.0, 1.0])).unwrap();
        assert!((st2[0].laplacian_var - 40000.0).abs() < 1.0, "{st2:?}");
        assert!((st2[0].mean - 50.0).abs() < 1e-2);
    }

    #[test]
    fn half_conversion() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert!(f16_to_f32(0x7c00).is_infinite());
    }
}
