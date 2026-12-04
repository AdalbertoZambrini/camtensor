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
  <img alt="16 RTSP cameras, 1080p25 H.264: OpenCV + NumPy delivers 206 images/s at 1,284% CPU; camtensor with NVDEC delivers 400 images/s (real time) at 17% CPU in v0.1.0 and 12% in v0.2.0. With 48 cameras v0.2.0 uses 35% CPU and 2,122 MiB of GPU memory, v0.1.0 46% and 3,138 MiB" src="https://raw.githubusercontent.com/AdalbertoZambrini/camtensor/main/docs/assets/bench-light.svg" width="100%">
</picture>

| 16 × 1080p H.264 cameras | Images/s | CPU | RAM |
|---|---:|---:|---:|
| OpenCV `VideoCapture` + NumPy | 206 (cannot keep up) | 1,284% | 2.8 GB |
| camtensor v0.1.0 (NVDEC) | 400 (real time) | 17% | 0.5 GB |
| **camtensor v0.2.0 (NVDEC)** | **400 (real time)** | **12%** | **0.5 GB** |

<details>
<summary>Reproduce it with the CLI: <code>camtensor bench</code></summary>

![camtensor caps, probe and a 16-stream bench: 400 images/s at 8% CPU](https://raw.githubusercontent.com/AdalbertoZambrini/camtensor/main/docs/assets/demo-terminal.gif)

</details>

camtensor on NVDEC keeps **48 full-HD cameras in real time on less than one CPU core**. Methodology and more numbers are in [docs/benchmarks.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/benchmarks.md). Validation covers emulated camera faults, PyTorch zero-copy and a 60-minute soak with no memory growth; see [docs/validation.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/validation.md).

## Features

- **RTSP ingest:** H.264, H.265 and MJPEG over TCP or UDP. Reconnects with back-off, takes the capture time from RTCP, and drops frames until the next keyframe when the consumer falls behind.
- **RTSPS:** `rtsps://` (RTSP over TLS, rustls) with certificate pinning by SHA-256 fingerprint for the self-signed certificates cameras ship with, a private CA, or the public roots.
- **ONVIF:** `camtensor discover` / `ct.discover_onvif()` find cameras by WS-Discovery and list their profiles (codec, resolution, fps) and stream URIs. `onvif://user:pass@host/?profile=...` streams resolve the RTSP URI through Media2 or Media1 on every reconnect (WS-Security digest with clock-skew correction, HTTP Digest fallback).
- **MediaMTX integration:** discovers paths through its API (glob filters) and reacts when publishers appear or disappear. It also works with any RTSP camera directly.
- **Hardware decode:** NVDEC through a runtime-loaded `nvcuvid`, so frames never leave the GPU. CPU fallback uses a runtime-loaded libavcodec (FFmpeg 5–8) or a pure-Rust MJPEG decoder. No video library is linked at build time.
- **Fused preprocessing:** one pass per output pixel covers colour conversion (BT.601/709, limited/full range), resize, letterbox, crop and arbitrary affine warps. It also handles normalisation presets (`unit`, `imagenet`, `symmetric`, custom), `u8`/`f16`/`f32` output, NCHW/NHWC layout and RGB/BGR/GRAY channel order. CUDA kernel and SIMD-friendly CPU code implement the same math.
- **Multi-camera batching:** batches close when full or at a deadline. A static batch size can be padded, backpressure is configurable (`drop_oldest`, `latest_only`, `block`), and buffer pools are recycled.
- **Region crops for multi-stage pipelines:** keep the full-resolution frame, then cut **boxes, affine warps or crops aligned from 5 keypoints** for a second model, on the GPU, in one launch, with no frame leaving the device.
- **Tracking:** a ByteTrack-style tracker for the detections of any model and class, on the frames' real timestamps (Kalman filter), so motion gating and dropped frames do not break tracks; one state per stream, boxes in camera pixels. Published objects carry the track ids. See [docs/tracking.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/tracking.md).
- **Video files as sources:** `file:` URLs (MP4, MKV, MOV, raw H.264/H.265, MJPEG) go through the same pipeline. Files can be read in real time like a camera, or as fast as the model accepts with no frame dropped, which suits offline evaluation. They can loop.
- **Webcams and capture cards:** `device:` URLs (DirectShow on Windows, V4L2 on Linux, AVFoundation on macOS). Raw YUYV/NV12 frames are fed straight to the preprocessing, and MJPEG devices go through NVDEC. `camtensor devices` lists what is connected.
- **Regions of interest:** each camera can be restricted to part of the frame (normalised coordinates, so a resolution change does not break it). Results still map back to full-frame pixels.
- **JPEG snapshots:** `snapshot(frame)` encodes a kept frame, or a region of it, without decoding again. The colour conversion runs on the GPU.
- **Compressed-domain motion gating:** packet sizes are read without decoding. Idle cameras decode keyframes only, and the buffered GOP is replayed the moment activity starts. This cut CPU by 54% on a mostly static scene.
- **Multi-GPU:** each camera is placed on one GPU (the least loaded by pixel rate, or pinned) and stays there, so decode, preprocessing and batches never cross PCIe. Outputs are sharded per GPU, with one consumer per GPU via `recv(..., device="cuda:1")`.
- **Metadata channel for overlays:** publish your model's results per frame (`eng.publish(item, boxes)`); camtensor maps them to normalised camera coordinates, stamps the frame's RTP timestamp and capture time, and streams them over WebSocket (service or in-process) and MQTT. The bundled browser overlay plays the camera through MediaMTX WebRTC and draws each box on the exact frame.
- **Event clips without re-encoding:** every camera can keep a pre-event buffer of its compressed packets (also those the motion gate never decodes). A trigger (API, REST, motion, or a published detection of a given class) saves the seconds before and after it as a faststart MP4 (H.264, H.265, MJPEG; B-frames handled) with the capture time in the file and a JSON sidecar with the triggers and the published metadata. Overlapping triggers extend the clip; reconnects and resolution changes continue in a new file. Pure Rust, no FFmpeg needed.
- **Secure service:** bearer token on REST, WebSocket and data plane, optional HTTPS and mutual TLS, credentials redacted from every response and log line, and no public bind without a token.
- **Free-threaded Python (3.14t / 3.15t):** the extension keeps the GIL disabled, so consumer threads (one per GPU, crops, snapshots) run truly in parallel.
- **Everywhere:** Rust crate, Python wheel (`abi3`, 1.6 MB, DLPack / `__cuda_array_interface__` / NumPy / `async for`), C ABI, a standalone service (REST control plane and shared-memory data plane), and a CLI (`discover`, `probe`, `run`, `serve`, `bench`). Prometheus metrics and always-on per-stage latency profiling ([profiling](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/profiling.md)) are built in.
- **Linux and Windows,** on x86_64 and ARM64. The GPU path needs only the NVIDIA driver at runtime; the CPU path runs on any processor.

## Install

```bash
pip install camtensor          # Python (wheels for Linux and Windows)
cargo add camtensor            # Rust
cargo install camtensor-cli    # CLI: camtensor probe / run / serve / bench
docker run --gpus all -e CAMTENSOR_TOKEN=$(openssl rand -hex 24) -p 127.0.0.1:7070:7070 ghcr.io/adalbertozambrini/camtensor   # service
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
decode_size: full               # full | auto | {max_width, max_height}: NVDEC decode-time scaling (saves a few MiB per stream)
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
    decode_size: auto           # NVDEC output down to half size if the outputs allow (coordinates stay in camera pixels)
  - id: lobby
    url: rtsps://user:pass@10.0.0.21:322/stream1  # RTSP over TLS
    outputs: [detector]
    tls: { fingerprint: "C2:A1:...:E1:33" }       # pin the camera's self-signed certificate
  - id: door
    url: onvif://user:pass@10.0.0.22/?profile=0   # RTSP URI looked up via ONVIF
    outputs: [detector]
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
record:                         # optional event clips (docs/recording.md)
  dir: clips/
  pre: 5s                       # pre-event buffer on every stream (streams: record: {enabled: false} to opt out)
  post: 10s
  max_bytes: 64MiB              # buffer cap per stream
  triggers: { motion: false, classes: [person], min_score: 0.5 }
```

### Sources

| URL | Source |
|---|---|
| `rtsp://[user:pass@]host[:554]/path` | RTSP camera or server (TCP interleaved, or `transport: udp`) |
| `rtsps://[user:pass@]host[:322]/path` | RTSP over TLS; `tls: {fingerprint, ca, verify}` checks the certificate (`verify: false` is insecure) |
| `onvif://user:pass@host[:port]/?profile=<token\|index>` | ONVIF camera; the profile's stream URI is resolved on every (re)connect |
| `file:path` | Video file (MP4, MKV, MOV, raw H.264/H.265, MJPEG) |
| `device:name` | Webcam or capture card |

```bash
camtensor discover --user admin          # ONVIF cameras, profiles and stream URIs
camtensor probe "onvif://admin:secret@192.168.1.64/?profile=0"
```

```python
for cam in ct.discover_onvif(timeout=3, user="admin", password="secret"):
    print(cam["name"], [(p["token"], p["stream_uri"]) for p in cam.get("profiles", [])])
```

See [docs/cameras.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/cameras.md) for ONVIF (operations, authentication, clock skew) and RTSPS (certificate pinning, how TLS is added to the RTSP client).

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

To give the detections stable ids across frames:

```python
tracker = ct.Tracker(eng, name="objects")
results = tracker.update(batch, boxes, scores, classes=classes)   # per item, tensor pixels
for item, r in zip(batch.items, results):
    eng.publish(item, r)                                  # boxes with track ids
```

See [docs/tracking.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/tracking.md).

## Ultralytics and supervision

One line runs an Ultralytics model on every camera, with the batch handed over zero-copy on the GPU and the results in each camera's own pixels. Tracking keeps one tracker per camera.

```python
eng.add_output("det", **ct.ultralytics.output_spec(640, 384), batch=8, max_wait_ms=20)
for r in ct.ultralytics.track(YOLO("yolo11n.pt"), eng, "det"):
    det = ct.supervision.to_detections(r)            # sv.Detections: camera pixels, tracker ids, class names
    inside = zones[r.stream_id].trigger(det)
```

`pip install "camtensor[ultralytics,supervision]"`. Both are optional and imported only when used; Ultralytics is AGPL-3.0, so using it puts your application under its license terms. See [docs/python.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/python.md#ultralytics) and the [zone counting example](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/supervision_zones.py).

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

## Metadata and overlays

Publish what the model found; camtensor converts the boxes from tensor pixels to normalised camera coordinates (letterbox and regions of interest included), adds the frame's RTP timestamp and capture time, and fans the message out:

```python
addr = eng.serve_metadata("127.0.0.1:7072")          # ws://127.0.0.1:7072/v1/streams/<id>/metadata
for batch in eng.batches("detector"):
    for item, det in zip(batch.items, model(torch.from_dlpack(batch))):
        eng.publish(item, det)       # [N, 4..7] array, list of dicts or supervision.Detections
```

```
examples/web/overlay.html?whep=http://127.0.0.1:8889/cam1/whep&ws=ws://127.0.0.1:7072/v1/streams/cam1/metadata
```

The overlay plays the camera through MediaMTX WebRTC and picks, for every displayed frame, the message with the same RTP timestamp (MediaMTX keeps them; see [docs/metadata.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/metadata.md) for what was verified). MQTT (`metadata.mqtt`, cargo feature `mqtt`), the service WebSocket and the data plane carry the same messages.

## Service

```bash
openssl rand -hex 24 > token.txt
camtensor serve -c camtensor.yaml --token-file token.txt   # 127.0.0.1:7070 REST, 127.0.0.1:7071 data plane
T=$(cat token.txt)
curl -H "Authorization: Bearer $T" -X POST localhost:7070/v1/streams -d '{"id":"cam9","url":"rtsp://...","outputs":["detector"]}'
curl -H "Authorization: Bearer $T" localhost:7070/metrics
curl -H "Authorization: Bearer $T" -X POST localhost:7070/v1/discover -d '{"timeout":3,"user":"admin","password":"..."}'   # ONVIF cameras
websocat "ws://localhost:7070/v1/streams/cam9/metadata?access_token=$T"   # published metadata
curl -H "Authorization: Bearer $T" -X POST localhost:7070/v1/streams/cam9/clips -d '{"pre":5,"post":10,"reason":"door"}'
curl -H "Authorization: Bearer $T" localhost:7070/v1/clips      # then GET /v1/clips/<name>.mp4
```

* REST, WebSockets and the data plane require the token (`--token-file` or `CAMTENSOR_TOKEN`); `/health` stays open (`--protect-health`), `/metrics` is protected (`--public-metrics`).
* HTTPS with `--tls-cert` / `--tls-key`, mutual TLS with `--tls-client-ca`.
* Credentials in camera URLs (`user:pass@`, `password=`) are redacted from every response, error and log line.
* Binding a non-loopback address without a token is refused unless `--insecure` is passed.

Consumers in other processes receive batches through shared memory (`camtensor-client`, `camtensor client --token-file`, `camtensor.ServiceClient`, [`examples/python/dataplane_client.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/dataplane_client.py)) and can publish their results back. On the same GPU, `--gpu` / `ServiceClient(..., gpu=True)` keeps batches in GPU memory shared through CUDA VMM handles, so nothing crosses PCIe and the client gets a device pointer it can hand to PyTorch with no copy (16 × 640×640 f16 batches from 16 1080p cameras: about 0.6 ms from the engine to a usable tensor in the client instead of about 10 ms, and about 1 GB/s less PCIe traffic in each direction). It falls back to host memory with a message when that is not possible. Details: [docs/service.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/service.md).

```python
import camtensor as ct, torch

client = ct.ServiceClient("detector", "127.0.0.1:7071", gpu=True)   # token from $CAMTENSOR_TOKEN
for batch in client:
    with batch:                              # hands the slot back at the end
        x = torch.from_dlpack(batch)         # [N, 3, 640, 640] float16 on cuda:0, zero-copy
        ...
        torch.cuda.current_stream().synchronize()
```

With Docker, the compose file starts MediaMTX, simulated cameras and the service:

```bash
export CAMTENSOR_TOKEN=$(openssl rand -hex 24)
docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.gpu.yml up -d --build
curl -H "Authorization: Bearer $CAMTENSOR_TOKEN" localhost:7070/v1/stats
```

## Examples

| Example | Shows |
|---|---|
| [`examples/python/quickstart.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/quickstart.py) | Stream to PyTorch (GPU) or NumPy |
| [`examples/python/onnxruntime_iobinding.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/onnxruntime_iobinding.py) | ONNX Runtime CUDA with IOBinding: the model reads camtensor's buffer directly |
| [`examples/python/tensorrt_infer.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/tensorrt_infer.py) | TensorRT with a dynamic batch, zero-copy input via `set_tensor_address` |
| [`examples/python/keypoint_crops.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/keypoint_crops.py) | Two-stage pipeline with aligned crops |
| [`examples/python/publish_metadata.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/publish_metadata.py) | Publish detections (synthetic or motion) on the in-process metadata WebSocket |
| [`examples/web/overlay.html`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/web/overlay.html) | Browser overlay: MediaMTX WebRTC video + boxes matched per frame by RTP timestamp |
| [`examples/python/dataplane_client.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/dataplane_client.py) | Separate inference process: shared-memory batches from `camtensor serve`, results published back |
| [`examples/python/ultralytics_detect.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/ultralytics_detect.py) | Ultralytics YOLO on several cameras, per-camera tracking, boxes in camera pixels |
| [`examples/python/supervision_zones.py`](https://github.com/AdalbertoZambrini/camtensor/blob/main/examples/python/supervision_zones.py) | supervision: people counted in a polygon zone per camera |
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
| `camtensor` | Engine: streams, batching, crops, tracking, stats |
| `camtensor-py`, `camtensor-capi`, `camtensor-service`, `camtensor-client`, `camtensor-cli` | Interfaces |

See [docs/python.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/python.md) for the Python API, [docs/metadata.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/metadata.md) for published metadata and the browser overlay, [docs/tracking.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/tracking.md) for tracking, [docs/cameras.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/cameras.md) for ONVIF and RTSPS, [docs/architecture.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/architecture.md) for the design and [docs/testing.md](https://github.com/AdalbertoZambrini/camtensor/blob/main/docs/testing.md) for test media and camera simulation.

## Development

```bash
cargo test --workspace            # unit + integration (MediaMTX/FFmpeg tests auto-skip when missing)
scripts/fetch-test-media.sh       # real and synthetic clips (H.264/H.265/MJPEG, 360p–4K, gating clips)
scripts/sim-cameras.sh start --preset mixed --count 8
cargo run -p xtask -- ptx         # regenerate the CUDA PTX (needs NVRTC; the PTX is committed)
```

## Roadmap

- Intel/AMD GPU decode (VAAPI, D3D11VA, oneVPL) and Jetson
- GPU JPEG encoding (nvJPEG) for snapshots
- 10-bit HEVC and NV16 output for MJPEG 4:2:2
- AVX2/NEON CPU sampler paths

## License

Apache-2.0
