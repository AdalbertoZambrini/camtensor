# Benchmarks

All numbers were measured on one laptop. They show orders of magnitude, not guarantees.

| | |
|---|---|
| CPU | Intel Core i9-14900HX (24 cores / 32 threads), Windows 11, balanced power plan |
| GPU | NVIDIA GeForce RTX 5070 Laptop, 8 GB, driver 621.24 |
| Source | MediaMTX v1.21.4 on localhost, FFmpeg publishing in real time (`-re`) |
| Clip | 1920x1080 at 25 fps, H.264 High, VBR 6 Mbit/s, GOP 2 s, **with B-frames** |
| Output | 640x640 RGB, f16, NCHW, letterbox, batches of 8 (20 ms deadline) |

Each stream is a separate RTSP session, so every camera is decoded independently. CPU is the process total as a share of one core: 100% means one core fully busy.

## Many cameras, one output

OpenCV, camtensor v0.1.0 (the released binary) and v0.2.0 on the same stream, alternating, 20 s per run. Medians of 3 runs, 11 for camtensor with CPU decoding.

| Pipeline | Streams | Images/s | Per stream | CPU | RAM | GPU memory |
|---|---:|---:|---:|---:|---:|---:|
| OpenCV `VideoCapture` + NumPy (typical Python) | 4 | 100 | 25.0 fps | 219% | 653 MB | none |
| OpenCV `VideoCapture` + NumPy (typical Python) | 16 | 206 | **12.9 fps** (falls behind) | 1,284% | 2,817 MB | none |
| camtensor v0.1.0, CPU decode (libavcodec) | 16 | 400 | 25.0 fps | 378% | 526 MB | none |
| camtensor v0.2.0, CPU decode (libavcodec) | 16 | 400 | 25.0 fps | 356% | 524 MB | none |
| camtensor v0.1.0, NVDEC | 16 | 400 | 25.0 fps | 17% | 487 MB | 944 MiB |
| **camtensor v0.2.0, NVDEC** | 16 | 400 | 25.0 fps | **12%** | 489 MB | **796 MiB** |
| camtensor v0.1.0, NVDEC | 32 | 800 | 25.0 fps | 30% | 847 MB | 2,104 MiB |
| **camtensor v0.2.0, NVDEC** | 32 | 800 | 25.0 fps | **23%** | 846 MB | **1,441 MiB** |
| camtensor v0.1.0, NVDEC | 48 | 1,199 | 25.0 fps | 46% | 1,204 MB | 3,138 MiB |
| **camtensor v0.2.0, NVDEC** | 48 | 1,200 | 25.0 fps | **35%** | 1,204 MB | **2,122 MiB** |

* With 16 cameras, the OpenCV pipeline can no longer keep up in real time, and uses about 100x the CPU and 6x the memory of camtensor v0.2.0 on NVDEC.
* camtensor on NVDEC keeps 48 full-HD cameras in real time on less than one CPU core.
* On NVDEC, v0.2.0 uses about a quarter less CPU than v0.1.0, and 16% (16 cameras) to 32% (48 cameras) less GPU memory. With CPU decoding the difference is about 6%, within the run-to-run spread, because decoding dominates.

CPU is measured with the process cycle counter: the process times Windows reports are sampled every 15.6 ms and miscount threads that run in short bursts. GPU memory is the device total during the run minus the total before it. Driver 621.40, OpenCV 5.1.0, Python 3.13.

Reproduce with:

```
python bench/compare.py rtsp://127.0.0.1:8554/cam1 --build v0.1.0=path/to/camtensor-0.1.0 --build v0.2.0=target/release/camtensor
```

## Latency

Latency is measured from the moment the RTSP packet is received to the moment its image is ready in the batch tensor.

| Stream | Decoder | p50 |
|---|---|---:|
| H.264 1080p, **no B-frames** | NVDEC | **1.4 ms** |
| MJPEG 720p | NVDEC | 1.8 ms |
| H.264 1080p with B-frames | NVDEC / CPU | ~80 ms |

With B-frames, about 80 ms are spent in frame reordering, which any decoder has to do: a picture cannot be shown before the later frame it references has arrived. Most IP cameras do not use B-frames.

## Compressed-domain gating

The test camera shows a static scene, with movement at 10–16 s, 25–28 s and 40–50 s of every minute. The run uses 16 streams on the CPU decoder for 60 s.

| Gating | Images decoded and delivered | CPU |
|---|---:|---:|
| `always` | 400/s | 361% |
| `auto` | 160/s (−60%) | **166% (−54%)** |

While the scene is idle, only keyframes are decoded. When packet sizes show activity, the buffered GOP is replayed through the decoder and full-rate decoding resumes until `hold_ms` after the movement stops.

Gating relies on packet sizes, so it does not work on cameras configured for constant bitrate (CBR); use VBR.

## Engine optimisations (A/B, same machine)

32 streams of 1080p H.264 (no B-frames) on NVDEC, CPU-limited laptop, two
alternating rounds each:

| Change | Scenario | Before | After |
|---|---|---|---|
| Asynchronous CUDA fences per batch instead of a host wait after every image | GPU busy with inference in parallel (99% utilisation) | 131–139% CPU | **85–96% CPU** (−30%), same throughput and p50 latency |
| Same | GPU otherwise idle | 25–28% CPU | 24–32% CPU (no measurable difference) |
| Page-locked host memory for CPU outputs (16 streams, f32 to host) | GPU to CPU tensors | p50 6.6–6.7 ms, 27–31% CPU | **p50 4.2–4.8 ms**, 20–25% CPU |

## Decode-time scaling

`decode_size` for a 640x640 f16 letterbox output, with frames preprocessed
straight from NVDEC's mapped output surface (the default display path).

Per decoder (16 decoders decoding 30 frames each and dropping every frame
right away, two rounds, identical; `cargo test --release -p
camtensor-decode --test nvdec decode_size -- --ignored --nocapture`):

| Source | full | auto | explicit 960x540 |
|---|---:|---:|---:|
| 1080p H.264 | 25.6 MiB | **20.6 MiB** (960x540) | 20.6 MiB |
| 4K H.264 | 82.6 MiB | **66.6 MiB** (1920x1080) | 85.6 MiB (more than full) |

Probing target sizes (1080p source, MiB per decoder): 1920x1080 25.9,
1280x720 23.9, 960x540 20.9, 640x360 27.9, 320x180 26.4; 4K source:
1920x1080 66.9, 640x360 84.9. Smaller output surfaces save a little, but
scaling by more than 2:1 makes NVDEC allocate an intermediate buffer that
costs more than it saves, so `auto` never decodes below half size. Before
this floor `auto` decoded 1080p at 640x360 and, once the per-frame copy
into pooled buffers was gone (that copy, sized by the decoded picture, was
where the earlier savings came from), used about 2 MiB per stream more
than `full`. Single-decoder throughput is the same within noise.

In a running engine (`camtensor bench --decode-size <size>` on real-time
`file:` 1080p25 clips, 12 s measured, two alternating rounds; device
memory is `nvidia-smi` memory in use mid-run minus before the engine
started, so it includes the CUDA context and output buffers):

| Streams | Decode size | Device memory (engine) | GPU memory in use | Images/s | p50 / p99 latency |
|---|---|---:|---:|---:|---:|
| 16 × 1080p | full | 733 MiB | 2,029 MiB | 400 | 0.9–1.1 / 2.1–3.0 ms |
| 16 × 1080p | **auto (960x540)** | **633–653 MiB** (−5 to −6 MiB / stream) | 1,929–1,949 MiB | 400 | 0.9–1.0 / 2.2–2.6 ms |
| 16 × 1080p | 960x540 | 653 MiB | 1,949 MiB | 400 | 0.9 / 2.3–2.6 ms |
| 48 × 1080p | full | 1,910–1,930 MiB | 3,206–3,226 MiB | 1,184–1,193 | 0.8–1.0 / 3.7–4.8 ms |
| 48 × 1080p | **auto (960x540)** | **1,670 MiB** (−5 MiB / stream) | 2,966 MiB | 1,184–1,191 | 0.9–1.2 / 4.5–5.6 ms |
| 48 × 1080p | 960x540 | 1,670 MiB | 2,966 MiB | 1,172–1,188 | 0.9–1.2 / 4.3–4.9 ms |

With `auto` decoding at 640x360 (before the half-size floor), the same
48-stream engine used 3,303–3,306 MiB against 3,207–3,216 MiB for `full`.
The second 48-stream round shared the CPU with a build, hence its higher
CPU use and a few dropped frames.

Throughput, latency and CPU do not change: the decoder does the same work
and the preprocessing kernel reads at most a few more pixels.

## Where the time goes (`bench --profile`)

16 file sources (1080p25 H.264, no B-frames, real time), 640x640 f16
letterbox, batches of 8 with a 20 ms deadline. Milliseconds per image,
p50 / p99 (see [profiling](profiling.md) for the stages):

| Stage | NVDEC | CPU decode (libavcodec, AVX2 sampler) |
|---|---:|---:|
| gate (receive → decoder) | 0.03 / 0.12 | 0.03 / 0.15 |
| submit (decoder call) | 0.80 / 2.5 | 1.6 / 27 |
| decode (reordering) | 0 / 0 | 0 / 0 |
| preprocess | 0.02 / 0.11 (enqueue) | 0.77 / 2.8 |
| batch (fill / deadline) | 8.2 / 19.9 | 5.8 / 23 |
| deliver (queue + fence) | 0.05 / 2.0 | 0.03 / 13 |
| **total** | **9.9 / 26** | **9.7 / 53** |
| CPU, % of one core | 14% (stream workers 9%, file readers 3%, consumer 2%) | 151% (stream workers 145%) |

With this configuration over 80% of the latency is the batcher waiting
for 8 images or its 20 ms deadline: a packet becomes a tensor in about
1 ms on NVDEC (mostly the decoder call, which waits for NVDEC to finish
the picture) and 2.5 ms on the CPU. Smaller batches or a shorter
`max_wait_ms` trade batch size for latency. The profiling itself costs
about 60 ns per clock read and histogram update (≈1–1.5 µs per image);
alternating runs with and without it show no measurable CPU or latency
difference.

## NVDEC display path

NVDEC used to copy every mapped output surface (3 MB per 1080p frame)
into a pooled buffer and block on the decoder's stream before unmapping.
The kernel now reads the mapped surface directly (an event orders it
after NVDEC's post-processing; the surface is unmapped once a second
event shows the kernel finished). Same binary, alternating
(`CAMTENSOR_NVDEC_ZERO_COPY=0` = copy), other jobs on the GPU, indicative:

| Measurement | Copy | Zero-copy |
|---|---:|---:|
| One decoder as fast as possible, each frame preprocessed (6 pairs) | 1,333–1,553 fps | 1,433–1,612 fps (+2–8%, 5 of 6 pairs) |
| Decoder call per frame, same runs | 643–750 µs | 620–697 µs |
| Device memory, 16 × 1080p engine (nvidia-smi delta) | 885–901 MiB | 773 MiB (−7 MiB / stream) |
| Device memory, 48 × 1080p | 2,486–2,510 MiB | 1,910 MiB (−12 MiB / stream) |
| 16 / 48 streams: throughput, p50 latency, CPU | 401 / 1,197 img/s, 0.9–1.1 ms | same within noise |

At 96 × 1080p NVDEC itself is saturated (98%) either way. Streams whose
outputs keep frames (`keep_frame`) still copy. Recycling the per-image
CUDA fence events instead of creating and destroying one per image saves
about 1 µs of CPU per image (`cargo test --release -p camtensor-cuda
--test events -- --ignored`).

## Pre-event recording buffer

16 × 1080p25 H.264 `file:` sources paced in real time (1.17 Mbit/s, 2 s
GOP), NVDEC, keyframe-only gating, 10 s pre-event buffer on every stream
(`camtensor bench <16 urls> --streams 16 --gating keyframes --warmup 15
--seconds 30 [--record-pre 10]`), two alternating runs each:

| 16 × 1080p25, 10 s buffer | Without buffer | With buffer |
|---|---|---|
| Process CPU (sysinfo, 100% = one core), run 1 / run 2 | 5.1% / 3.8% | 4.9% / 5.0% |
| Peak RSS, run 1 / run 2 | 490 / 484 MB | 558 / 565 MB |
| Held by the buffers | - | 41.8 MiB, 4546 packets (11.4 s per stream on average) |
| Throughput (keyframes decoded) | 7.97 img/s | 7.92 / 7.97 img/s |

The CPU difference is within the run-to-run noise (±1% of a core). In
isolation `Recorder::push` costs about 100 ns per packet (release build,
`cargo test --release -p camtensor --lib record::tests::push_cost --
--ignored`), i.e. about 40 µs per second for 16 × 25 fps. Memory grows by
the payload held (≈ 2.6 MiB per stream here: 10 s plus up to one 2 s GOP
at this bitrate) plus allocator overhead (RSS +70–80 MB for 42 MiB of
payload): budget roughly `streams × bitrate × (pre + GOP) × 1.8`, and use
`max_bytes` to cap high-bitrate cameras.

Details: [recording.md](recording.md#cost).

## Kernels and decoders (micro-benchmarks)

| Operation | Time |
|---|---:|
| CUDA fused kernel, 1080p NV12 → 640x640 f16 letterbox | 12.6 µs / frame (at launch-overhead floor) |
| CUDA, 32 keypoint-aligned 112x112 crops in one launch | ~21 µs |
| CPU fused sampler, 1080p NV12 → 640x640 f16, one core (AVX2) | 0.44 ms |
| CPU fused sampler, same, portable path (`CAMTENSOR_NO_SIMD=1`) | 1.16 ms |
| CPU, 16 keypoint-aligned 112x112 crops, one core (AVX2) | 0.88 ms |
| CPU fused sampler, same, Rayon | ~0.19 ms |
| NVDEC decode + copy, 1080p H.264, one stream | ~1,685 fps |
| libavcodec, 1080p H.264, 1 thread | ~212 fps |
