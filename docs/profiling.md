# Profiling

camtensor measures where every image spends its time, always, at a cost
small enough to leave on in production (a few monotonic clock reads and
relaxed atomic increments per image, no locks).

## Stages

Each image is timestamped at every step. The time between two steps is a
*stage*:

| Stage | From → to | Notes |
|---|---|---|
| `gate` | packet received → released by the gate to the decoder | packet queue, GOP replay after gating |
| `submit` | the decoder call for the packet | NVDEC: parse, submit, wait for the picture and map it; CPU decoders: the whole decode |
| `decode` | decoder call returned → frame out of the decoder | frame reordering (B-frames), decoder delay |
| `preprocess` | frame out → image written into the batch | CUDA: kernel enqueued (its execution shows up in `deliver`) |
| `batch` | image written → batch ready | waiting for the batch to fill or for `max_wait_ms` |
| `deliver` | batch ready → returned by `recv` | queue wait while the consumer is busy, CUDA fence wait |
| `release` | returned by `recv` → batch released | how long the consumer (and every tensor clone, DLPack export…) holds the batch |
| `total` | packet received → returned by `recv` | end-to-end latency per image |

`gate` + `submit` + `decode` + `preprocess` + `batch` + `deliver` = `total`.

Every stream and every output keeps one lock-free histogram per stage
(fixed log-spaced buckets, 10 per decade from 100 ns to 800 s; quantiles
are interpolated inside a bucket, about ±12%). Stream histograms cover
every decoded frame (decoder stages) and every image the stream delivered
to any output; output histograms cover the images delivered by that
output. Histograms are cumulative since the stream / output started.

## Where to read them

* **Rust:** `engine.stats()` → `StreamStats::stages` and
  `OutputStats::stages` (`StageLatencies`, one `Latency` per stage with
  `count()`, `mean_ms()`, `quantile_ms(q)`, `since(&earlier)` for a time
  window and `merge`).
* **Python / C / REST:** `eng.stats()`, `ct_engine_stats_json`,
  `GET /v1/stats`: `streams[i].stages.<stage>` and
  `outputs.<name>.stages.<stage>`, each
  `{count, mean_ms, p50_ms, p90_ms, p99_ms}`.
* **Prometheus** (`/metrics`, `eng.prometheus()`): histograms
  `camtensor_stream_stage_seconds{stream, stage}` and
  `camtensor_output_stage_seconds{output, stage}` with buckets from 100 µs
  to 2.5 s, e.g.
  `histogram_quantile(0.99, rate(camtensor_output_stage_seconds_bucket{stage="total"}[1m]))`.

## `camtensor bench --profile`

Adds the breakdown for the measured window (warm-up excluded) and the CPU
time of each thread type (Windows and Linux):

```
camtensor bench rtsp://127.0.0.1:8554/cam1 --streams 16 --profile
```

```
Per-stage latency of delivered images (6022 images):
  stage         mean ms    p50 ms    p90 ms    p99 ms   share
  gate            0.043     0.034     0.082     0.150      0%
  submit          1.075     1.003     1.498     2.750     11%
  decode          0.001     0.001     0.001     0.001      0%
  preprocess      0.037     0.028     0.056     0.238      0%
  batch           7.757     9.203    14.254    19.258     83%
  deliver         0.436     0.057     0.144     0.574      5%
  release         0.003     0.003     0.004     0.013
  total           9.351    10.364    16.321    19.978
  most time: batch (7.757 ms mean per image)
CPU by thread type (20% of one core, 1.2% per stream):
  stream workers (gate, decode, preprocess)      14.7%  (75%)
  file readers (demux)                            3.1%  (16%)
  consumer (bench thread)                         1.4%  (7%)
  batch deadline (flush)                          0.4%  (2%)
```

The JSON result (`--json`) has the same data under `profile`.

## Nsight Systems (NVTX)

The stream workers emit NVTX ranges `camtensor/decode` (decoder call) and
`camtensor/preprocess` (writing one image), and every batch is a
process-wide range `camtensor/batch` from its first image to the moment it
is ready. Nothing is linked at build time:

* `nsys profile --trace=cuda,nvtx,osrt …` sets `NVTX_INJECTION64_PATH`;
  camtensor then loads that tool and initialises it through the NVTX v3
  export-table protocol (`InitializeInjectionNvtx2`), as the NVTX headers
  do.
* `CAMTENSOR_NVTX=1` loads the NVTX v2 shim instead
  (`nvToolsExt64_1.dll` on Windows, also from `%NVTOOLSEXT_PATH%\bin\x64`;
  `libnvToolsExt.so.1` on Linux) for tools that hook it.
* `CAMTENSOR_NVTX=0` disables both.

Without a tool every range costs one relaxed atomic load.
