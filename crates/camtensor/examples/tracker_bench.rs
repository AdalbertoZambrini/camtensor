//! CPU cost of the tracker: synthetic scenes with N moving objects per
//! frame (noisy boxes, random misses and low-score detections).
//!
//! ```text
//! cargo run --release -p camtensor --example tracker_bench
//! ```

use std::time::Instant;

use camtensor::track::{Matching, TrackDetection, Tracker, TrackerConfig};

fn main() {
    println!("{:>8} {:>10} {:>12} {:>16}", "objects", "matching", "frames", "us/100 dets");
    for &n in &[10usize, 50, 100, 300] {
        for matching in [Matching::Hungarian, Matching::Greedy] {
            let mut tracker =
                Tracker::new(TrackerConfig { matching, ..Default::default() }).expect("tracker");
            let mut seed = 7u64;
            let mut rnd = move || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed >> 11) as f32 / (1u64 << 53) as f32
            };
            // Objects on a grid, moving in random directions.
            let objs: Vec<[f32; 4]> = (0..n)
                .map(|i| {
                    let (gx, gy) = ((i % 20) as f32, (i / 20) as f32);
                    [40.0 + gx * 90.0, 40.0 + gy * 120.0, rnd() * 80.0 - 40.0, rnd() * 60.0 - 30.0]
                })
                .collect();
            let frames = 300;
            let mut dets_total = 0usize;
            let mut spent = 0.0f64;
            for f in 0..frames {
                let t = f as f64 / 30.0;
                let mut dets = Vec::with_capacity(n);
                for o in &objs {
                    if rnd() < 0.05 {
                        continue; // missed detection
                    }
                    let (x, y) = (o[0] + o[2] * t as f32, o[1] + o[3] * t as f32);
                    let noise = rnd() * 2.0 - 1.0;
                    let score = if rnd() < 0.1 { 0.3 } else { 0.7 + 0.3 * rnd() };
                    dets.push(TrackDetection::new(
                        [x + noise, y, x + 50.0 + noise, y + 100.0],
                        score,
                    ));
                }
                dets_total += dets.len();
                let t0 = Instant::now();
                let u = tracker.update("cam", t, &dets);
                spent += t0.elapsed().as_secs_f64();
                std::hint::black_box(u);
            }
            println!(
                "{:>8} {:>10} {:>12} {:>16.1}",
                n,
                format!("{matching:?}").to_lowercase(),
                frames,
                spent * 1e6 / dets_total as f64 * 100.0
            );
        }
    }
}
