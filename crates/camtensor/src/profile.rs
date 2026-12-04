//! Always-on per-stage latency profiling.
//!
//! Every image is timestamped at each pipeline step with a monotonic clock
//! and the time spent in each stage is added to lock-free histograms (one
//! relaxed atomic increment per bucket, count and sum), per stream and per
//! output:
//!
//! | Stage | From → to |
//! |---|---|
//! | `gate` | packet received → released by the gate to the decoder (packet queue, GOP replay) |
//! | `submit` | decoder call for the packet (parse, submit; CPU decoders: the whole decode) |
//! | `decode` | decoder call returned → frame out of the decoder (reordering, decoder delay) |
//! | `preprocess` | frame out → image written into the batch (CUDA: kernel enqueued) |
//! | `batch` | image written → batch ready (waiting for the batch to fill or its deadline) |
//! | `deliver` | batch ready → returned by `recv` (queue, CUDA fence wait) |
//! | `release` | returned by `recv` → every holder dropped the batch tensor |
//! | `total` | packet received → returned by `recv` |
//!
//! Histograms have fixed log-spaced buckets (10 per decade, 100 ns to
//! 800 s); quantiles are interpolated inside a bucket, so they are
//! accurate to about ±12%.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use serde::Serialize;
use serde::ser::SerializeStruct;

/// Bucket mantissas per decade (x100 ns at the first decade).
const MANTISSAS: [u64; 10] = [100, 125, 150, 200, 250, 300, 400, 500, 600, 800];
const DECADES: usize = 10;
/// Number of bucket boundaries.
const N_BOUNDS: usize = MANTISSAS.len() * DECADES;
/// Number of buckets (the last one is open-ended).
pub(crate) const N_BUCKETS: usize = N_BOUNDS + 1;

/// Upper (exclusive) bounds of the buckets, in nanoseconds: 100 ns .. 800 s.
const BOUNDS: [u64; N_BOUNDS] = {
    let mut b = [0u64; N_BOUNDS];
    let mut d = 0;
    let mut scale = 1u64;
    while d < DECADES {
        let mut m = 0;
        while m < MANTISSAS.len() {
            b[d * MANTISSAS.len() + m] = MANTISSAS[m] * scale;
            m += 1;
        }
        scale *= 10;
        d += 1;
    }
    b
};

/// `le` bounds of the Prometheus histograms, in nanoseconds (all of them
/// are bucket bounds, so the exported counts are exact).
const PROM_BOUNDS_NS: [u64; 14] = [
    100_000,
    250_000,
    500_000,
    1_000_000,
    2_500_000,
    5_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
    100_000_000,
    250_000_000,
    500_000_000,
    1_000_000_000,
    2_500_000_000,
];

/// Monotonic nanoseconds since an arbitrary process-wide origin.
pub(crate) fn mono_ns() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    // Offset so that "a few seconds before now" never underflows.
    const OFFSET: u64 = 1 << 40;
    OFFSET + ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Lock-free latency histogram.
pub(crate) struct Histogram {
    buckets: [AtomicU64; N_BUCKETS],
    count: AtomicU64,
    sum_ns: AtomicU64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; N_BUCKETS],
            count: AtomicU64::new(0),
            sum_ns: AtomicU64::new(0),
        }
    }
}

impl Histogram {
    /// Adds one sample.
    #[inline]
    pub(crate) fn record(&self, ns: u64) {
        let i = BOUNDS.partition_point(|&b| b <= ns);
        self.buckets[i].fetch_add(1, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(ns, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> Latency {
        let counts: Vec<u64> = self.buckets.iter().map(|b| b.load(Ordering::Relaxed)).collect();
        Latency {
            // The bucket counts are the reference (count/sum may be a few
            // samples ahead while writers run).
            count: counts.iter().sum(),
            sum_ns: self.sum_ns.load(Ordering::Relaxed),
            counts,
        }
    }
}

/// Snapshot of a latency histogram (one pipeline stage).
///
/// Serialised as a summary: `count`, `mean_ms`, `p50_ms`, `p90_ms`,
/// `p99_ms`. Snapshots are cumulative since the stream / output started;
/// [`Latency::since`] gives the distribution of a time window.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Latency {
    counts: Vec<u64>,
    count: u64,
    sum_ns: u64,
}

impl Latency {
    /// Number of samples.
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Sum of all samples, in seconds.
    pub fn sum_seconds(&self) -> f64 {
        self.sum_ns as f64 / 1e9
    }

    /// Mean in milliseconds (0 without samples).
    pub fn mean_ms(&self) -> f64 {
        if self.count == 0 { 0.0 } else { self.sum_ns as f64 / self.count as f64 / 1e6 }
    }

    /// Quantile `q` (0..=1) in milliseconds, interpolated inside its bucket
    /// (0 without samples).
    pub fn quantile_ms(&self, q: f64) -> f64 {
        if self.count == 0 {
            return 0.0;
        }
        let rank = q.clamp(0.0, 1.0) * self.count as f64;
        let mut seen = 0u64;
        for (i, &c) in self.counts.iter().enumerate() {
            if c == 0 {
                continue;
            }
            if (seen + c) as f64 >= rank {
                let lo = if i == 0 { 0 } else { BOUNDS[i - 1] } as f64;
                if i >= N_BOUNDS {
                    return lo / 1e6;
                }
                let hi = BOUNDS[i] as f64;
                let frac = ((rank - seen as f64) / c as f64).clamp(0.0, 1.0);
                return (lo + (hi - lo) * frac) / 1e6;
            }
            seen += c;
        }
        0.0
    }

    /// Samples recorded after `earlier` (a previous snapshot of the same
    /// histogram).
    pub fn since(&self, earlier: &Latency) -> Latency {
        let counts: Vec<u64> = (0..self.counts.len())
            .map(|i| self.counts[i].saturating_sub(earlier.counts.get(i).copied().unwrap_or(0)))
            .collect();
        Latency {
            count: counts.iter().sum(),
            sum_ns: self.sum_ns.saturating_sub(earlier.sum_ns),
            counts,
        }
    }

    /// Adds the samples of `other`.
    pub fn merge(&mut self, other: &Latency) {
        if self.counts.len() < other.counts.len() {
            self.counts.resize(other.counts.len(), 0);
        }
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
        self.count += other.count;
        self.sum_ns += other.sum_ns;
    }

    /// Cumulative counts for Prometheus `le` bounds (seconds), without
    /// `+Inf` (which is [`Latency::count`]).
    pub fn cumulative_buckets(&self) -> Vec<(f64, u64)> {
        PROM_BOUNDS_NS
            .iter()
            .map(|&le| {
                let upto = BOUNDS.partition_point(|&b| b <= le);
                let n: u64 = self.counts.iter().take(upto).sum();
                (le as f64 / 1e9, n)
            })
            .collect()
    }
}

impl Serialize for Latency {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let r = |v: f64| (v * 1000.0).round() / 1000.0;
        let mut st = s.serialize_struct("Latency", 5)?;
        st.serialize_field("count", &self.count)?;
        st.serialize_field("mean_ms", &r(self.mean_ms()))?;
        st.serialize_field("p50_ms", &r(self.quantile_ms(0.5)))?;
        st.serialize_field("p90_ms", &r(self.quantile_ms(0.9)))?;
        st.serialize_field("p99_ms", &r(self.quantile_ms(0.99)))?;
        st.end()
    }
}

/// Pipeline stages, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    Gate,
    Submit,
    Decode,
    Preprocess,
    Batch,
    Deliver,
    Release,
    Total,
}

/// Per-stage latency distributions of a stream or an output (see the
/// module documentation of `camtensor::profile` / `docs/profiling.md`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct StageLatencies {
    /// Packet received → released by the gate to the decoder.
    pub gate: Latency,
    /// Duration of the decoder call for the packet.
    pub submit: Latency,
    /// Decoder call returned → frame out of the decoder (reordering).
    pub decode: Latency,
    /// Frame out → image written into the batch (CUDA: kernel enqueued).
    pub preprocess: Latency,
    /// Image written → batch ready (fill / deadline wait).
    pub batch: Latency,
    /// Batch ready → returned to the consumer (queue, CUDA fence wait).
    pub deliver: Latency,
    /// Returned to the consumer → batch released by every holder.
    pub release: Latency,
    /// Packet received → returned to the consumer.
    pub total: Latency,
}

impl StageLatencies {
    /// `(name, latency)` for every stage, in pipeline order.
    pub fn iter(&self) -> [(&'static str, &Latency); 8] {
        [
            ("gate", &self.gate),
            ("submit", &self.submit),
            ("decode", &self.decode),
            ("preprocess", &self.preprocess),
            ("batch", &self.batch),
            ("deliver", &self.deliver),
            ("release", &self.release),
            ("total", &self.total),
        ]
    }

    /// Distributions of the samples recorded after `earlier`.
    pub fn since(&self, earlier: &StageLatencies) -> StageLatencies {
        StageLatencies {
            gate: self.gate.since(&earlier.gate),
            submit: self.submit.since(&earlier.submit),
            decode: self.decode.since(&earlier.decode),
            preprocess: self.preprocess.since(&earlier.preprocess),
            batch: self.batch.since(&earlier.batch),
            deliver: self.deliver.since(&earlier.deliver),
            release: self.release.since(&earlier.release),
            total: self.total.since(&earlier.total),
        }
    }

    /// Adds the samples of `other` (e.g. to aggregate streams).
    pub fn merge(&mut self, other: &StageLatencies) {
        self.gate.merge(&other.gate);
        self.submit.merge(&other.submit);
        self.decode.merge(&other.decode);
        self.preprocess.merge(&other.preprocess);
        self.batch.merge(&other.batch);
        self.deliver.merge(&other.deliver);
        self.release.merge(&other.release);
        self.total.merge(&other.total);
    }
}

/// Live histograms of every stage (one set per stream and per output).
#[derive(Default)]
pub(crate) struct Stages {
    h: [Histogram; 8],
}

impl Stages {
    #[inline]
    pub(crate) fn record(&self, stage: Stage, ns: u64) {
        self.h[stage as usize].record(ns);
    }

    pub(crate) fn snapshot(&self) -> StageLatencies {
        let s = |st: Stage| self.h[st as usize].snapshot();
        StageLatencies {
            gate: s(Stage::Gate),
            submit: s(Stage::Submit),
            decode: s(Stage::Decode),
            preprocess: s(Stage::Preprocess),
            batch: s(Stage::Batch),
            deliver: s(Stage::Deliver),
            release: s(Stage::Release),
            total: s(Stage::Total),
        }
    }
}

/// Timestamps (monotonic ns) of one frame from receipt to the end of its
/// decoder stage.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct FrameTimes {
    /// Packet received (monotonic equivalent of `recv_time_ns`).
    pub(crate) recv: u64,
    /// Released by the gate (fed to the decoder).
    pub(crate) gate: u64,
    /// Decoder call for the packet returned.
    pub(crate) submitted: u64,
    /// Frame came out of the decoder.
    pub(crate) decoded: u64,
}

impl FrameTimes {
    /// Records the decoder-side stages (`gate`, `submit`, `decode`).
    pub(crate) fn record_decode(&self, into: &Stages) {
        into.record(Stage::Gate, self.gate.saturating_sub(self.recv));
        into.record(Stage::Submit, self.submitted.saturating_sub(self.gate));
        into.record(Stage::Decode, self.decoded.saturating_sub(self.submitted));
    }
}

/// Profiling data of one image travelling through a batch.
#[derive(Clone)]
pub(crate) struct ItemProbe {
    pub(crate) stream: Arc<Stages>,
    /// Packet received (monotonic).
    pub(crate) recv: u64,
    /// Image written into the batch (monotonic).
    pub(crate) written: u64,
}

/// Attached to a batch tensor: records the `deliver`, `total` and
/// `release` stages of its images.
pub(crate) struct BatchProbe {
    output: Arc<Stages>,
    items: Vec<ItemProbe>,
    ready: u64,
    delivered: AtomicU64,
}

impl BatchProbe {
    /// Batch finalised at `ready`: records the `batch` stage.
    pub(crate) fn new(output: Arc<Stages>, items: Vec<ItemProbe>, ready: u64) -> Self {
        for it in &items {
            let ns = ready.saturating_sub(it.written);
            output.record(Stage::Batch, ns);
            it.stream.record(Stage::Batch, ns);
        }
        Self { output, items, ready, delivered: AtomicU64::new(0) }
    }

    /// The batch was handed to a consumer (first time only).
    pub(crate) fn delivered(&self) {
        let now = mono_ns();
        if self.delivered.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        let deliver = now.saturating_sub(self.ready);
        for it in &self.items {
            let total = now.saturating_sub(it.recv);
            for s in [&self.output, &it.stream] {
                s.record(Stage::Deliver, deliver);
                s.record(Stage::Total, total);
            }
        }
    }
}

impl Drop for BatchProbe {
    fn drop(&mut self) {
        let d = self.delivered.load(Ordering::Relaxed);
        if d == 0 {
            return;
        }
        let ns = mono_ns().saturating_sub(d);
        for it in &self.items {
            self.output.record(Stage::Release, ns);
            it.stream.record(Stage::Release, ns);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_are_sorted_and_include_prometheus_bounds() {
        assert!(BOUNDS.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(BOUNDS[0], 100);
        for le in PROM_BOUNDS_NS {
            assert!(BOUNDS.contains(&le), "{le}");
        }
    }

    #[test]
    fn quantiles_and_windows() {
        let h = Histogram::default();
        for _ in 0..900 {
            h.record(1_100_000); // 1.1 ms
        }
        for _ in 0..100 {
            h.record(9_000_000); // 9 ms
        }
        let s = h.snapshot();
        assert_eq!(s.count(), 1000);
        let p50 = s.quantile_ms(0.5);
        assert!((1.0..1.25).contains(&p50), "{p50}");
        let p99 = s.quantile_ms(0.99);
        assert!((8.0..10.0).contains(&p99), "{p99}");
        assert!((s.mean_ms() - 1.89).abs() < 1e-9);
        let b = s.cumulative_buckets();
        assert_eq!(b[3], (0.001, 0));
        assert_eq!(b[4], (0.0025, 900));
        assert_eq!(b[6], (0.01, 1000));

        h.record(50); // below the first bound
        h.record(u64::MAX / 4); // beyond the last bound
        let later = h.snapshot();
        let w = later.since(&s);
        assert_eq!(w.count(), 2);
        assert_eq!(w.quantile_ms(0.0), 0.0);
        assert_eq!(w.quantile_ms(1.0), 800_000.0);

        let mut m = s.clone();
        m.merge(&w);
        assert_eq!(m, later);
        assert_eq!(Latency::default().quantile_ms(0.5), 0.0);
    }

    /// Cost of the per-image bookkeeping: `cargo test --release -p camtensor
    /// --lib profile::tests::bench -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark"]
    fn bench_record_cost() {
        let s = Stages::default();
        let n = 10_000_000u64;
        let t = Instant::now();
        let mut x = 0u64;
        for i in 0..n {
            x = x.wrapping_add(mono_ns());
            s.record(Stage::Batch, (i * 7919) % 50_000_000);
        }
        std::hint::black_box(x);
        let per = t.elapsed().as_secs_f64() * 1e9 / n as f64;
        println!("clock read + histogram record: {per:.1} ns");
    }

    #[test]
    fn serialises_as_summary() {
        let h = Histogram::default();
        h.record(2_000_000);
        let v = serde_json::to_value(h.snapshot()).unwrap();
        assert_eq!(v["count"], 1);
        assert_eq!(v["mean_ms"], 2.0);
        assert!(v["p50_ms"].as_f64().unwrap() >= 2.0);
    }

    #[test]
    fn batch_probe_records_every_stage_once() {
        let out = Arc::new(Stages::default());
        let stream = Arc::new(Stages::default());
        let now = mono_ns();
        let items = vec![ItemProbe { stream: stream.clone(), recv: now - 5_000_000, written: now }];
        let p = BatchProbe::new(out.clone(), items, now + 1_000_000);
        p.delivered();
        p.delivered();
        drop(p);
        for s in [out.snapshot(), stream.snapshot()] {
            assert_eq!(s.batch.count(), 1);
            assert_eq!(s.deliver.count(), 1);
            assert_eq!(s.total.count(), 1);
            assert_eq!(s.release.count(), 1);
            assert!(s.total.quantile_ms(0.5) >= 5.0);
        }
        // Never delivered (e.g. dropped by backpressure): no release.
        let p = BatchProbe::new(out.clone(), Vec::new(), now);
        drop(p);
        assert_eq!(out.snapshot().release.count(), 1);
    }
}
