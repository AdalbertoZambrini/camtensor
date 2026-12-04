//! Image statistics (sharpness, brightness, contrast) on the GPU vs the CPU
//! implementation. Skipped without a CUDA device.

use std::sync::Arc;

use camtensor::core::{ColorSpec, FrameData, FrameDesc, PixelFormat};
use camtensor::{
    ColorOrder, DType, Device, Engine, EngineConfig, Frame, Layout, Normalize, ResizeMode, Roi,
    TensorSpec,
};

fn cuda_engine() -> Option<Engine> {
    if !camtensor::capabilities().cuda {
        eprintln!("skipping: no CUDA device");
        return None;
    }
    Some(Engine::new(EngineConfig::from_yaml("device: cuda:0").unwrap()).unwrap())
}

/// 640x480 RGB frame with structure at several scales.
fn frame() -> Frame {
    let (w, h) = (640u32, 480u32);
    let mut s = 12345u32;
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let base = ((x / 9 + y / 7) % 2) as u8 * 120 + (x / 5) as u8 / 4;
            px.extend_from_slice(&[
                base.wrapping_add((s >> 28) as u8),
                base / 2 + (y / 4) as u8,
                200u8.wrapping_sub(base / 3),
            ]);
        }
    }
    Frame {
        desc: FrameDesc::packed(w, h, PixelFormat::Rgb24, ColorSpec::default()),
        data: FrameData::Host(Arc::new(px)),
        pts: 0,
        scaled_from: None,
    }
}

fn rois() -> Vec<Roi> {
    (0..7)
        .map(|k| {
            let size = 40.0 + 30.0 * k as f32;
            let (x, y) = (20.0 + 60.0 * k as f32, 10.0 + 25.0 * k as f32);
            Roi::Box { x, y, w: size, h: size * 1.2 }
        })
        .collect()
}

#[test]
fn gpu_and_cpu_sharpness_agree() {
    let Some(eng) = cuda_engine() else { return };
    let f = frame();
    let specs = [
        TensorSpec {
            width: 112,
            height: 112,
            resize: ResizeMode::Stretch,
            normalize: Normalize::SYMMETRIC,
            ..Default::default()
        },
        TensorSpec {
            width: 112,
            height: 112,
            dtype: DType::F16,
            layout: Layout::Nhwc,
            color: ColorOrder::Bgr,
            normalize: Normalize::IMAGENET,
            ..Default::default()
        },
        TensorSpec {
            width: 96,
            height: 128,
            dtype: DType::U8,
            layout: Layout::Nhwc,
            ..Default::default()
        },
        TensorSpec {
            width: 112,
            height: 112,
            color: ColorOrder::Gray,
            normalize: Normalize::NONE,
            ..Default::default()
        },
    ];
    for spec in &specs {
        let gpu = eng.crop(&f, &rois(), spec, Some(Device::Cuda(0))).unwrap();
        let cpu = eng.crop(&f, &rois(), spec, Some(Device::Cpu)).unwrap();
        assert!(gpu.device().is_cuda());
        let window = [0.2, 0.3, 0.8, 0.95];
        let a = eng.image_stats(&gpu, spec, window).unwrap();
        let b = eng.image_stats(&cpu, spec, window).unwrap();
        assert_eq!(a.len(), 7);
        for (x, y) in a.iter().zip(&b) {
            let rel = |p: f32, q: f32| (p - q).abs() / q.abs().max(1.0);
            assert!(rel(x.laplacian_var, y.laplacian_var) < 2e-3, "{spec:?}: {x:?} vs {y:?}");
            assert!(rel(x.mean, y.mean) < 1e-3, "{spec:?}: {x:?} vs {y:?}");
            assert!(rel(x.std, y.std) < 2e-3, "{spec:?}: {x:?} vs {y:?}");
            assert!(x.laplacian_var > 1.0, "{x:?}");
        }
        // Wrong spec is rejected.
        let other = TensorSpec { width: 64, ..*spec };
        assert!(eng.image_stats(&gpu, &other, window).is_err());
    }
}
