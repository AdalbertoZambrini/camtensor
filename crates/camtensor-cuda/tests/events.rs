//! CUDA event tests. Skipped when no CUDA device is available.

use camtensor_cuda::{CudaDevice, CudaEvent, CudaStream};

fn device() -> Option<std::sync::Arc<CudaDevice>> {
    if !camtensor_cuda::is_available() {
        eprintln!("skipping: CUDA not available");
        return None;
    }
    CudaDevice::get(0).ok()
}

#[test]
fn query_reports_completion() {
    let Some(dev) = device() else { return };
    let stream = CudaStream::new(&dev).unwrap();
    let e = CudaEvent::new(&dev, false).unwrap();
    // Never recorded: complete.
    assert!(e.query().unwrap());
    e.record(&stream).unwrap();
    e.synchronize().unwrap();
    assert!(e.query().unwrap());
}

/// Cost of a fresh event per image (create, record, wait, destroy) vs a
/// recycled one (record, wait):
/// `cargo test --release -p camtensor-cuda --test events -- --ignored --nocapture`
#[test]
#[ignore = "benchmark"]
fn bench_event_per_image_vs_pooled() {
    let Some(dev) = device() else { return };
    let stream = CudaStream::new(&dev).unwrap();
    let n = 20_000;
    let pooled = CudaEvent::new(&dev, false).unwrap();
    for round in 0..3 {
        let t = std::time::Instant::now();
        for _ in 0..n {
            let e = CudaEvent::new(&dev, false).unwrap();
            e.record(&stream).unwrap();
            e.synchronize().unwrap();
        }
        let fresh = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t = std::time::Instant::now();
        for _ in 0..n {
            pooled.record(&stream).unwrap();
            pooled.synchronize().unwrap();
        }
        let reused = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        println!("round {round}: fresh event {fresh:.2} us, pooled {reused:.2} us per image");
    }
}
