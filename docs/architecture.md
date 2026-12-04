# Architecture

```
            ┌────────────── per stream ──────────────┐
RTSP ──► ingest (tokio + retina) ──► gate ──► decoder ──► preprocess ──┐
 (MediaMTX or camera)   Annex B AUs   │      NVDEC / CPU   fused kernel  │
                                      │                                 ▼
                         compressed-domain           batcher (one per output, shared by streams)
                         activity score              pooled buffers ─► consumer (Rust / Python / C / service)
```

## Stages

| Stage | Crate | What it does |
|---|---|---|
| Ingest | `camtensor-ingest` | RTSP session (retina), reconnect with back-off, Annex B conversion, parameter sets on keyframes, RTCP-based capture time, drop-until-keyframe when the decoder falls behind. RTSPS through a per-session loopback TLS proxy (rustls) that rewrites URIs and authenticates; `onvif://` URLs resolved to RTSP URIs (WS-Discovery, SOAP device/media services) before every session. See [cameras.md](cameras.md). |
| Bitstream & gate | `camtensor-bitstream` | NAL/SPS parsing (H.264, H.265), JPEG SOF, and the motion gate: keyframes only while the scene is static, full decode while packet sizes show activity; the GOP buffer lets the decoder catch up without artefacts. |
| Decode | `camtensor-decode` | NVDEC through a runtime-loaded `nvcuvid` (frames stay in device memory), libavcodec loaded at runtime, or zune-jpeg. Nothing is linked at build time. |
| Preprocess | `camtensor-preprocess`, `camtensor-cuda` | One fused pass per output image: affine sampling (resize, letterbox, crop, rotation), YUV→RGB/BGR/GRAY (BT.601/709, limited/full), normalisation, dtype conversion and layout, written directly into the batch slot. CPU and CUDA implement identical math. |
| Batching | `camtensor` | Multi-camera batches with deadline, padding to static shapes, drop-oldest / latest-only / block backpressure, buffer pool recycled once every holder drops its tensor. |
| Delivery | `camtensor`, `camtensor-py`, `camtensor-capi`, `camtensor-service` | Rust API, Python (DLPack, `__cuda_array_interface__`, NumPy), C ABI, and a standalone service with REST control plane and a data plane whose slots live in host shared memory or, on the same GPU, in CUDA memory shared with the client through VMM handles (see [service.md](service.md#gpu-memory)). |
| Recording | `camtensor`, `camtensor-bitstream` | Per-stream pre-event buffer of the compressed packets (refcounted, fed before the gate, so it holds what the gate skips), triggers (API, REST, motion, metadata classes) and a writer thread per clip that writes faststart MP4 files with the pure-Rust muxer (`mp4`) and a JSON sidecar. See [recording.md](recording.md). |
| Tracking | `camtensor` (`track`) | Optional, driven by the consumer: ByteTrack-style tracker on frame timestamps (CPU), one state per stream, boxes in source pixels; track ids go out with the published metadata. See [tracking.md](tracking.md). |
| Metadata | `camtensor`, `camtensor-service` | Results published by the application are converted to normalised source coordinates (`MetadataMessage::from_frame`), serialised once and fanned out through a bounded broadcast ring to in-process receivers, WebSocket clients (service or in-process server) and MQTT. Slow subscribers skip old messages; publishers never wait. |

## Why it is cheap

1. **One write per output pixel.** A typical pipeline (decode → BGR frame → resize → normalise → transpose → upload) touches every pixel 4–6 times and moves full-resolution frames across PCIe. camtensor samples the decoded YUV planes once per *output* pixel (640×640 instead of 1920×1080) and writes the final tensor.
2. **Frames stay on the GPU.** With NVDEC, the preprocessing kernel reads the decoder's mapped NV12 output surface directly: no copy, and no host wait in the decode thread (an event orders the kernel after NVDEC's post-processing, and the surface is unmapped once a second event shows the kernel finished). Outputs with `keep_frame` (crops, snapshots) need a frame that outlives the surface, so their streams copy it device-to-device into a pooled buffer instead. Nothing crosses PCIe.
3. **Not decoding is cheaper than decoding.** For surveillance cameras, most frames are static. The gate reads only packet sizes and NAL headers, which costs almost nothing, so static streams decode one frame per GOP.
4. **Batching across cameras** gives the inference engine large, regular batches.
5. **The CPU path uses SIMD.** On x86_64 with AVX2 (detected at runtime) the sampler gathers taps straight from the source rows with vector gathers and writes 256-bit stores; the output is bit-identical to the portable code.

## Profiling

Every image is timestamped at each stage (receive, gate, decoder call,
decoded, preprocessed, batch ready, delivered, released) and the stage
durations go into lock-free histograms per stream and per output, exported
in the stats, as Prometheus histograms and by `camtensor bench --profile`;
NVTX ranges show up in Nsight Systems. See [profiling.md](profiling.md).

## Multiple GPUs

An engine can own several devices (`devices: [cuda:0, cuda:1]`, or `[auto]`
for every GPU). Each stream is placed on one device when it is added:
the pinned one, or the device with the lowest pixel rate (width × height ×
fps, updated once the real stream parameters are known). Every output has
one shard per device, so a batch only holds images decoded and preprocessed
on its own GPU. Consumers either take batches from any device (`recv`) or
run one worker per GPU (`recv_on` / `device=`). Streams never move between
devices, and decoder state and frames never cross PCIe.

## Threads

* 2 tokio I/O threads for every RTSP session.
* 1 decode thread per stream (decode + preprocess + batch write).
* 1 flush thread per output with a batch deadline.
* Consumers call `recv` from their own threads.
* Metadata WebSocket servers and the MQTT publisher run as tasks on the engine's I/O runtime.

## Coordinates

All transforms are *continuous* (`pixel i` covers `[i, i+1)`), the convention under which scaling is exact. `FrameMeta::transform` maps source → tensor; `to_source` / `box_to_source` invert it. ROIs given as OpenCV `warpAffine` matrices are converted internally.

## Decode-time scaling

NVDEC can resize while decoding (its post-processing step writes the output
surface at any size). `decode_size` (engine default, per-stream override)
chooses that size:

| Value | Decoded picture |
|---|---|
| `full` (default) | The stream's resolution: today's behaviour. |
| `auto` | The smallest size at which no output up-samples the decoded picture, but not below half the stream's size. |
| `{ max_width, max_height }` / `"960x540"` | Fit inside the box, aspect kept, never up-scaled. |

`auto` computes, for each output of the stream, the uniform scale at which
the preprocessing samples the decoded picture 1:1 (letterbox: the smaller
axis ratio, stretch / crop-centre: the larger one, with the stream's region
of interest accounted for), takes the largest, raises it to **one half**,
and rounds the size **up** to even dimensions. It keeps full resolution when
an output has `keep_frame` (crops and snapshots take arbitrary regions at
call time, e.g. a 112×112 crop of a 40-pixel object, and need every camera
pixel), when an output uses `resize: none`, or when the saving would be
under 20% per axis (a second resampling is not worth a few percent). 1080p
into a 640×640 letterbox decodes at 960×540, 4K at 1920×1080; the
preprocessing kernel does the rest in its single sampling pass. The policy
is evaluated on every sequence header, so resolution changes and reconnects
pick a new size; streams on any GPU of a multi-GPU engine use their own
decoder.

What it saves: NVDEC decodes into reference (DPB) surfaces at the coded
size whatever the output size, and those dominate a stream's memory. Since
frames are preprocessed straight from the mapped output surface (no copy
into a pooled buffer, see [NVDEC display path](benchmarks.md#nvdec-display-path)),
scaling only shrinks NVDEC's output surfaces: about 5 MiB per 1080p stream
(25.6 → 20.6 MiB per decoder) and 16 MiB per 4K stream (82.6 → 66.6 MiB),
measured on an RTX 5070 Laptop (see
[benchmarks](benchmarks.md#decode-time-scaling)). Scaling by **more than
2:1** makes NVDEC allocate an intermediate buffer that outweighs the
smaller surfaces: 640×360 from 1080p takes 27.6 MiB, 960×540 from 4K
85.6 MiB, both more than full size. That is why `auto` stops at half size.
Explicit boxes are applied as given, so a box below half the stream's size
uses *more* memory than `full` (it can still be useful to bound the size of
kept frames). Throughput, latency and CPU are unchanged (NVDEC-bound).

`full` stays the default because the saving is small and `auto` changes
pixel values slightly: the NVDEC scaler and the preprocessing bilinear
filter are applied in sequence, and chroma is 4:2:0 at the decoded size.

Coordinates never change for users. Scaled frames carry their original size
(`Frame::scaled_from`); the engine composes the decode scale into
`FrameMeta::transform`, so `src_width`/`src_height`, `to_source`,
`box_to_source`, regions of interest, crop boxes and snapshot regions are all
in camera pixels. A snapshot without an explicit size has the region's size
in *decoded* pixels (no up-sampling back). CPU decoders (libavcodec,
zune-jpeg) ignore the option and always output full frames.
