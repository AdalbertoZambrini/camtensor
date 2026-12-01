# camtensor

**Camera streams to inference-ready tensors.** RTSP in; batched, normalised, letterboxed tensors out, already on the GPU.

camtensor replaces the glue every video-AI project rewrites (`VideoCapture` → decode → BGR → resize → normalise → transpose → upload). It is a single lightweight Rust engine with Python, C and REST/shared-memory interfaces.

[![CI](https://github.com/AdalbertoZambrini/camtensor/actions/workflows/ci.yml/badge.svg)](https://github.com/AdalbertoZambrini/camtensor/actions/workflows/ci.yml)
![license](https://img.shields.io/badge/license-Apache--2.0-blue)

![16 cameras decoded on NVDEC and batched into YOLOX-s; the motion gate decodes only the cameras that show movement](https://raw.githubusercontent.com/AdalbertoZambrini/camtensor/main/docs/assets/demo.gif)

<sub>16 simulated 1080p cameras on one laptop GPU. Each tile is the tensor camtensor hands to YOLOX-s; green cameras show motion and are fully decoded, idle ones decode keyframes only. Recorded with <a href="https://github.com/AdalbertoZambrini/camtensor/tree/main/scripts/demo">scripts/demo</a>.</sub>

```python
import camtensor as ct, torch

eng = ct.Engine(device="auto")                       # NVDEC + CUDA when available, CPU otherwise
eng.add_output("detector", 640, 640, dtype="f16", batch=8, max_wait_ms=15, keep_frame=True)
eng.add_stream("cam1", "rtsp://127.0.0.1:8554/cam1", ["detector"], gating="auto")

for batch in eng.batches("detector"):
    x = torch.from_dlpack(batch)                     # [N, 3, 640, 640] float16 on cuda:0, zero-copy
    for item in batch.items:
        box = item.box_to_source([10, 20, 110, 220]) # map detections back to camera pixels
```

## Why

Video inference is often limited by everything that happens *before* the model runs. A typical pipeline decodes on the CPU and touches every full-resolution pixel 4–6 times. It then copies frames across PCIe, and often decodes every frame of cameras that show an empty corridor.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/AdalbertoZambrini/camtensor/main/docs/assets/bench-dark.svg">
  <img alt="16 RTSP cameras, 1080p25 H.264: OpenCV + NumPy delivers 156 images/s at 762% CPU; camtensor with CPU decode 389 images/s at 454%; camtensor with NVDEC 400 images/s (real time) at 25% CPU" src="https://raw.githubusercontent.com/AdalbertoZambrini/camtensor/main/docs/assets/bench-light.svg" width="100%">
</picture>

| 16 × 1080p H.264 cameras | Images/s | CPU | RAM |
|---|---:|---:|---:|
| OpenCV `VideoCapture` + NumPy | 156 (cannot keep up) | 762% | 2.4 GB |
| **camtensor (NVDEC)** | **400 (real time)** | **25%** | **0.5 GB** |

<details>
<summary>Reproduce it with the CLI: <code>camtensor bench</code></summary>

![camtensor caps, probe and a 16-stream bench: 400 images/s at 23% CPU](https://raw.githubusercontent.com/AdalbertoZambrini/camtensor/main/docs/assets/demo-terminal.gif)

</details>

camtensor on NVDEC keeps **48 full-HD cameras in real time on less than one CPU core**. Methodology and more numbers are in [docs/benchmarks.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/benchmarks.md). Validation covers emulated camera faults, PyTorch zero-copy and a 60-minute soak with no memory growth; see [docs/validation.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/validation.md).

## Features

- **RTSP ingest:** H.264, H.265 and MJPEG over TCP or UDP. Reconnects with back-off, takes the capture time from RTCP, and drops frames until the next keyframe when the consumer falls behind.
- **MediaMTX integration:** discovers paths through its API (glob filters) and reacts when publishers appear or disappear. It also works with any RTSP camera directly.
- **Hardware decode:** NVDEC through a runtime-loaded `nvcuvid`, so frames never leave the GPU. CPU fallback uses a runtime-loaded libavcodec (FFmpeg 5–8) or a pure-Rust MJPEG decoder. No video library is linked at build time.
- **Fused preprocessing:** one pass per output pixel covers colour conversion (BT.601/709, limited/full range), resize, letterbox, crop and arbitrary affine warps. It also handles normalisation presets (`unit`, `imagenet`, `symmetric`, custom), `u8`/`f16`/`f32` output, NCHW/NHWC layout and RGB/BGR/GRAY channel order. CUDA kernel and SIMD-friendly CPU code implement the same math.
- **Multi-camera batching:** batches close when full or at a deadline. A static batch size can be padded, backpressure is configurable (`drop_oldest`, `latest_only`, `block`), and buffer pools are recycled.
- **Region crops for multi-stage pipelines:** keep the full-resolution frame, then cut **boxes, affine warps or crops aligned from 5 keypoints** for a second model, on the GPU, in one launch, with no frame leaving the device.
- **Video files as sources:** `file:` URLs (MP4, MKV, MOV, raw H.264/H.265, MJPEG) go through the same pipeline. Files can be read in real time like a camera, or as fast as the model accepts with no frame dropped, which suits offline evaluation. They can loop.
- **Webcams and capture cards:** `device:` URLs (DirectShow on Windows, V4L2 on Linux, AVFoundation on macOS). Raw YUYV/NV12 frames are fed straight to the preprocessing, and MJPEG devices go through NVDEC. `camtensor devices` lists what is connected.
- **Regions of interest:** each camera can be restricted to part of the frame (normalised coordinates, so a resolution change does not break it). Results still map back to full-frame pixels.
- **JPEG snapshots:** `snapshot(frame)` encodes a kept frame, or a region of it, without decoding again. The colour conversion runs on the GPU.
- **Compressed-domain motion gating:** packet sizes are read without decoding. Idle cameras decode keyframes only, and the buffered GOP is replayed the moment activity starts. This cut CPU by 54% on a mostly static scene.
- **Multi-GPU:** each camera is placed on one GPU (the least loaded by pixel rate, or pinned) and stays there, so decode, preprocessing and batches never cross PCIe. Outputs are sharded per GPU, with one consumer per GPU via `recv(..., device="cuda:1")`.
- **Free-threaded Python (3.14t / 3.15t):** the extension keeps the GIL disabled, so consumer threads (one per GPU, crops, snapshots) run truly in parallel.
- **Everywhere:** Rust crate, Python wheel (`abi3`, 1.6 MB, DLPack / `__cuda_array_interface__` / NumPy / `async for`), C ABI, a standalone service (REST control plane and shared-memory data plane), and a CLI (`probe`, `run`, `serve`, `bench`). Prometheus metrics are built in.
- **Linux and Windows,** on x86_64 and ARM64. The GPU path needs only the NVIDIA driver at runtime; the CPU path runs on any processor.

## Install

```bash
pip install camtensor          # Python (wheels for Linux and Windows)
cargo add camtensor            # Rust
cargo install camtensor-cli    # CLI: camtensor probe / run / serve / bench
docker run --gpus all -p 7070:7070 -p 7071:7071 ghcr.io/adalbertozambrini/camtensor   # service
```

Runtime requirements:

| Path | Needs |
|---|---|
| GPU (NVDEC + CUDA) | NVIDIA driver ≥ 525 (Maxwell or newer). No CUDA toolkit. |
| CPU H.264/H.265, video files | FFmpeg shared libraries (file sources need FFmpeg 6 or newer): `apt install libavcodec-dev` (Linux), or an LGPL "shared" build with `CAMTENSOR_FFMPEG_DIR` pointing at its `bin` folder (Windows). |
| CPU MJPEG | Nothing. A pure-Rust decoder is built in. |

## Configuration

Everything can be declared in one YAML file, which is shared by the CLI, the service, Python (`ct.Engine("camtensor.yaml")`), Rust and C.

```yaml
device: auto                    # auto | cpu | cuda:N
outputs:
  detector:
    tensor: { width: 640, height: 640, dtype: f16, layout: nchw, color: rgb,
              resize: letterbox, normalize: unit, pad: [114, 114, 114] }
    batch: { max_size: 8, max_wait_ms: 15, pad_to_max: false }
    keep_frame: true            # enables Engine.crop on delivered items
    max_fps: 10                 # per-stream cap for this output
    backpressure: drop_oldest
streams:
  - id: entrance
    url: rtsp://user:pass@10.0.0.20:554/stream1
    outputs: [detector]
    gating: { mode: auto, threshold: 1.6, hold_ms: 2000 }
    region: { x: 0.5, y: 0.0, w: 0.5, h: 1.0 }   # optional: right half only
  - id: recording
    url: file:videos/day1.mp4   # offline evaluation on a file
    outputs: [detector]
    playback: { realtime: false, loop: false }
  - id: desk
    url: "device:USB Camera"      # webcam (camtensor devices lists them)
    outputs: [detector]
    capture: { width: 1280, height: 720, fps: 30 }
mediamtx:                       # optional auto-discovery
  api_url: http://127.0.0.1:9997
  rtsp_url: rtsp://127.0.0.1:8554
  paths: ["cam*"]
  outputs: [detector]
```

## Two-stage pipelines

Your first model returns coordinates. camtensor cuts, aligns and normalises those regions from the full-resolution frame, which never leaves the GPU; only the coordinates travel back.

```python
eng.add_output("stage1", 640, 640, dtype="f16", keep_frame=True)
for batch in eng.batches("stage1"):
    results = first_model(torch.from_dlpack(batch))             # boxes and/or 5 keypoints per object
    for i, item in enumerate(batch.items):
        pts = [[item.to_source(x, y) for x, y in kp] for kp in results[i].keypoints]
        if pts:
            crops = eng.crop(item.frame, pts, 112, 112, normalize="symmetric")  # aligned, [K, 3, 112, 112]
            out = second_model(torch.from_dlpack(crops))
```

See [examples/python/keypoint_crops.py](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/keypoint_crops.py).

## Multi-GPU

```python
eng = ct.Engine(devices=["auto"])          # every GPU; or ["cuda:0", "cuda:1"]
eng.add_output("detector", 640, 640, dtype="f16", batch=8, max_wait_ms=15)
for url in camera_urls:
    eng.add_stream(url.split("/")[-1], url, ["detector"])   # placed on the least loaded GPU
eng.add_stream("lobby", lobby_url, ["detector"], device="cuda:1")  # or pinned

def worker(device):                        # one thread and one model per GPU
    model = load_model(device)
    for batch in eng.batches("detector", device=device):
        model(torch.from_dlpack(batch))    # already on that GPU

for d in eng.devices:
    threading.Thread(target=worker, args=(d,)).start()
```

Placement counts pixels per second (resolution × fps), so one 4K camera weighs as much as several 720p ones. A stream never moves once placed. With free-threaded Python (3.14t, 3.15t) the per-GPU threads run in parallel.

## Rust

```rust
use camtensor::{Engine, EngineConfig};

let engine = Engine::new(EngineConfig::from_path("camtensor.yaml")?)?;
for batch in engine.subscribe("detector")? {
    let t = batch.tensor();            // t.data_ptr() is a CUdeviceptr on cuda:N
    println!("{:?} {:?} from {} cameras", t.shape(), t.device(), batch.len());
}
```

## Service

```bash
camtensor serve -c camtensor.yaml --http 127.0.0.1:7070 --data 127.0.0.1:7071
curl -X POST localhost:7070/v1/streams -d '{"id":"cam9","url":"rtsp://...","outputs":["detector"]}'
curl localhost:7070/metrics
```

Consumers in other processes receive batches through shared memory (`camtensor-client`).

With Docker, the compose file starts MediaMTX, simulated cameras and the service:

```bash
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml up -d --build
curl localhost:7070/v1/stats
```

## Examples

| Example | Shows |
|---|---|
| [`examples/python/quickstart.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/quickstart.py) | Stream to PyTorch (GPU) or NumPy |
| [`examples/python/onnxruntime_iobinding.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/onnxruntime_iobinding.py) | ONNX Runtime CUDA with IOBinding: the model reads camtensor's buffer directly |
| [`examples/python/tensorrt_infer.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/tensorrt_infer.py) | TensorRT with a dynamic batch, zero-copy input via `set_tensor_address` |
| [`examples/python/keypoint_crops.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/keypoint_crops.py) | Two-stage pipeline with aligned crops |
| [`crates/camtensor/examples/basic.rs`](https://github.com/AdalbertoZambrini/camtensor/blob/main/crates/camtensor/examples/basic.rs) | Rust consumer |
| [`examples/c/consumer.c`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/c/consumer.c) | C consumer |

## Repository layout

| Crate | Role |
|---|---|
| `camtensor-core` | Output contract, configuration, geometry (letterbox, affine, keypoint alignment) |
| `camtensor-ingest` | RTSP client (retina), reconnects, Annex B conversion |
| `camtensor-bitstream` | H.264/H.265/JPEG parsing, motion gate |
| `camtensor-decode` | NVDEC, libavcodec and zune-jpeg decoders |
| `camtensor-cuda` | Runtime-loaded CUDA driver and nvcuvid bindings, fused PTX kernel |
| `camtensor-preprocess` | CPU fused sampler |
| `camtensor` | Engine: streams, batching, crops, stats |
| `camtensor-py`, `camtensor-capi`, `camtensor-service`, `camtensor-client`, `camtensor-cli` | Interfaces |

See [docs/python.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/python.md) for the Python API, [docs/architecture.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/architecture.md) for the design and [docs/testing.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/testing.md) for test media and camera simulation.

## Development

```bash
cargo test --workspace            # unit + integration (MediaMTX/FFmpeg tests auto-skip when missing)
scripts/fetch-test-media.sh       # real and synthetic clips (H.264/H.265/MJPEG, 360p–4K, gating clips)
scripts/sim-cameras.sh start --preset mixed --count 8
cargo run -p xtask -- ptx         # regenerate the CUDA PTX (needs NVRTC; the PTX is committed)
```

## Roadmap

- Intel/AMD GPU decode (VAAPI, D3D11VA, oneVPL) and Jetson
- Zero-copy GPU IPC for the service (CUDA VMM handles)
- GPU JPEG encoding (nvJPEG) for snapshots
- 10-bit HEVC and NV16 output for MJPEG 4:2:2
- AVX2/NEON CPU sampler paths

## License

Apache-2.0
