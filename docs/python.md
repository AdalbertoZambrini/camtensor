# Python API

```bash
pip install camtensor
```

```python
import camtensor as ct
```

Wheels are `abi3` (Python ≥ 3.9) for Linux and Windows. The GPU path needs
only the NVIDIA driver. CPU decoding of H.264/H.265 and file or device
sources need FFmpeg shared libraries; see the README.

## Module

| Name | Description |
|---|---|
| `ct.Engine(config=None, device=None, devices=None)` | Creates an engine. `config` is `None`, a dict, a YAML/JSON string or a path to a YAML/JSON file. `device` is `"auto"`, `"cpu"` or `"cuda:N"`. `devices` (e.g. `["auto"]` for every GPU, or `["cuda:0", "cuda:1"]`) enables multi-GPU. |
| `ct.capabilities()` | `{"cuda": bool, "ffmpeg": bool, "jpeg": bool, "tls": bool, "mqtt": bool}` (`tls`: `rtsps://` support) |
| `ct.list_devices(backend=None)` | Capture devices as `[(name, description)]`. On Windows, use `"device:" + description`. |
| `ct.discover_onvif(timeout=3.0, user=None, password=None, targets=None, bind=None)` | ONVIF cameras found by one WS-Discovery probe, as dicts (`endpoint`, `address`, `xaddrs`, `name`, `hardware`, `location`, `scopes`). With `user`/`password` also `info` (manufacturer, model, firmware, serial) and `profiles` (`token`, `name`, `codec`, `width`, `height`, `fps`, `stream_uri`, `media`), or `error`. `targets` (`"host"` / `"host:port"`) probes those addresses instead of multicast; `bind` picks the local interface. See [cameras.md](cameras.md). |
| `ct.KEYPOINT_TEMPLATE_112` | Default 5-keypoint layout for aligned 112×112 crops |
| `ct.__version__` | Version string |

## Engine

### Outputs

```python
eng.add_output(
    name, width=640, height=640, *,
    dtype="f32",            # "u8" | "f16" | "f32"
    layout="nchw",          # "nchw" | "nhwc"
    color="rgb",            # "rgb" | "bgr" | "gray"
    resize="letterbox",     # "letterbox" | "letterbox_top_left" | "stretch" | "crop_center" | "none"
    interp="bilinear",      # "bilinear" | "nearest"
    normalize=None,         # "unit" (default) | "imagenet" | "symmetric" | "none" | {"scale":..,"mean":[..],"std":[..]}
    pad=None,               # padding colour, a number or [r, g, b] (default 114)
    batch=1, max_wait_ms=0, pad_to_max=False,
    keep_frame=False,       # keep the full-resolution frame for crop()/snapshot()
    max_fps=None,           # per-stream rate cap for this output
    backpressure="drop_oldest",  # "drop_oldest" | "latest_only" | "block"
    queue_depth=4,
    device=None,            # "cpu" to receive host tensors from a CUDA engine
)
```

Every stream that lists an output feeds the same batches.

### Streams

```python
eng.add_stream(
    id, url, outputs, *,
    gating=None,            # "always" | "keyframes" | "auto" | dict
    transport="tcp",        # RTSP: "tcp" | "udp"
    decoder=None,           # "auto" | "nvdec" | "cpu"
    username=None, password=None,
    region=None,            # (x, y, w, h) normalised 0..1
    realtime=True, loop=True,   # file sources
    device=None,            # pin to one engine device (multi-GPU); default: least loaded
    decode_size=None,       # "full" | "auto" | "960x540" | {"max_height": 720}; default: engine's (full)
    tls=None,               # rtsps://: {"fingerprint": "AB:CD:..", "ca": "ca.pem", "verify": True}
    record=None,            # True / False / {"pre": 10, "post": "15s", "triggers": {"motion": True}}
)
eng.remove_stream(id)
eng.force_active(id, seconds)   # bypass gating, e.g. while something is tracked
```

| URL | Source |
|---|---|
| `rtsp://user:pass@host:554/path` | Camera or RTSP server |
| `rtsps://user:pass@host:322/path` | RTSP over TLS (`tls=` checks the certificate; `verify: False` is insecure) |
| `onvif://user:pass@host/?profile=<token or index>` | ONVIF camera, RTSP URI resolved on every (re)connect |
| `file:videos/a.mp4` | Video file (MP4, MKV, MOV, raw H.264/H.265, MJPEG) |
| `device:USB Camera` / `device:/dev/video0` | Webcam or capture card |

Capture options (`width`, `height`, `fps`, `format`, `backend`) can be set
through the config dict/YAML (`capture:` on the stream).

`decode_size` lets NVDEC decode straight to a smaller picture, which saves
a few MiB of device memory per stream with `"auto"` (boxes below half the
camera size cost more than they save; see
[Decode-time scaling](architecture.md#decode-time-scaling)). `item.src_width`,
`item.transform`, `to_source`, crop boxes and snapshot regions stay in camera
pixels; only `item.frame.width` / `height` show the decoded size. The engine
default is set in the config (`decode_size: auto`).

### Receiving

```python
batch = eng.recv("detector", timeout=None)      # blocking, GIL released
batch = eng.recv("detector", device="cuda:1")   # multi-GPU: only that GPU's batches
for batch in eng.batches("detector", device="cuda:1"): ...
batch = eng.try_recv("detector")                # None if nothing is ready
for batch in eng.batches("detector"): ...       # blocking iterator
async for batch in eng.abatches("detector"): ...   # asyncio
batch = await eng.arecv("detector", timeout=1.0)
```

The engine has fully written a batch by the time it is delivered: any CUDA
stream may read it.

### Crops and snapshots

```python
t = eng.crop(item.frame, rois, 112, 112, normalize="symmetric")  # Tensor [K, 3, 112, 112]
jpeg = eng.snapshot(item.frame, region=(x, y, w, h), width=640, quality=90)  # bytes
```

`rois` takes any mix of:
- `(x, y, w, h)` boxes in source pixels;
- 5×2 keypoint lists (similarity alignment onto `KEYPOINT_TEMPLATE_112`);
- 6-value affine matrices in OpenCV `warpAffine` convention;
- dicts `{"kind": "box" | "affine" | "keypoints", ...}`.

### Metadata (results for overlays)

```python
eng.publish(
    item,                   # an Item of a batch, or its metadata dict (item.meta)
    objects=None,           # list of dicts, array [N, 4..7] (x1 y1 x2 y2 score class_id track_id)
                            # (NumPy, torch, ...), a supervision.Detections, or an
                            # Ultralytics Results / Boxes (xyxy, conf, cls, id; names -> labels)
    *, boxes=None, scores=None, class_ids=None, labels=None, track_ids=None,
    keypoints=None,         # [N, K, 2|3]
    attributes=None,        # list of dicts, one per object
    coords="tensor",        # "tensor" (pixels of the batch tensor) | "source" | "normalized"
    box_format="xyxy",      # "xyxy" | "xywh" | "cxcywh"
    extra=None,             # dict copied to the message
)
addr = eng.serve_metadata("127.0.0.1:7072", token=None, insecure=False)  # WebSocket server
sub = eng.subscribe_metadata(["cam1"])      # in-process; sub.recv(timeout) -> dict, iterable
```

Pass Ultralytics results as `r` or `r.boxes`, not `r.boxes.data`: once
tracked, its rows are `x1 y1 x2 y2 id conf cls`, a different column order
from the array form above.

Dict objects accept `box`/`bbox`, `score`/`confidence`, `class`/`label`/`class_name`,
`class_id`, `track_id`/`tracker_id`, `keypoints` and `attributes`; other keys become
attributes. Boxes are converted to fractions of the camera frame with the item's
transform. `publish` never blocks. Schema, transports and frame matching in the
browser: [metadata.md](metadata.md).

### Event clips

Saves MP4 clips around an event without re-encoding (pre-event buffer,
triggers, file format: [recording.md](recording.md)). Configure `record:` in
the engine config (`{"record": {"dir": "clips", "pre": 5, "post": 10}}`) or
per stream (`add_stream(..., record={...})`).

```python
clip = eng.record_clip("door", pre=5, post=10, reason="doorbell")   # returns at once
clip.name, clip.path, clip.sidecar_path   # files exist once clip.done
again = eng.record_clip("door")           # while recording: extends the same clip
info = clip.wait(timeout=60)              # dict: files, frames, duration_s, reasons, ...
eng.list_clips()                          # [{"name": "door-...mp4", "bytes": ..., "modified_ns": ...}]
eng.clips_dir
```

`Clip.files` lists every segment (a reconnect or a resolution change starts
a new file). `record_clip` raises `KeyError` for an unknown stream.

### Tracking

```python
tracker = ct.Tracker(
    eng,                    # optional: reports stats under `name`
    name="objects",
    high_thresh=0.5, low_thresh=0.1, new_track_thresh=0.6, match_thresh=0.8,
    min_hits=2, max_lost=1.0, per_class=True, matching="hungarian",
    config=None,            # dict with any tracker parameter (docs/tracking.md)
)
r = tracker.update(
    item,                   # an Item (or its meta dict); a Batch takes lists, one entry per item
    boxes,                  # [N, 4] (or [N, 5] with the score), NumPy / torch / list
    scores=None,            # [N]
    *, keypoints=None,      # optional: [N, K, 2|3] or [N, 2K], passed through to publish
    classes=None,           # [N] class ids
    coords="tensor",        # "tensor" | "source" | "normalized"
    box_format="xyxy",
    timestamp=None,         # seconds; default: the frame's presentation time
)                           # -> TrackResult (list of them for a Batch)
r.track_ids                 # per detection: confirmed track id or None
r.confirmed, r.tracks       # Track objects: id, state, box (source px), score, class_id,
                            # det_index, hits, age, velocity, to_dict()
r.ended                     # ids of tracks that ended in this update
eng.publish(item, r, labels={0: "person", 2: "car"})   # confirmed tracks with ids (source pixels)
tracker.flush()             # end every track (end of a file); returns their ids
tracker.stats()             # tracks, updates, detections, CPU time
tracker.config()            # effective parameters
```

How the tracker works: [tracking.md](tracking.md).

### Introspection

`eng.device`, `eng.devices`, `eng.outputs`, `eng.streams`, `eng.stats()` (dict;
per-stage latencies under `stages`, see [profiling](profiling.md)),
`eng.prometheus()` (text), `eng.config()` (dict), `eng.close()`. The engine
is also a context manager.

## Batch, Item, Tensor, Frame

| Object | Members |
|---|---|
| `Batch` | `tensor`, `items`, `output`, `seq`, `valid_count`, `len()`, `[i]`, `numpy()`, `__dlpack__` (so `torch.from_dlpack(batch)` works) |
| `Item` | `stream_id`, `valid`, `seq`, `pts`, `keyframe`, `src_width`, `src_height`, `transform`, `capture_time_ns`, `rtp_timestamp`, `meta` (dict), `recv_time_ns`, `ready_time_ns`, `latency_ms`, `dropped_since_last`, `frame`, `to_source(x, y)`, `box_to_source(box)`, `boxes_to_source(boxes)` |
| `Tensor` | `shape`, `dtype`, `device`, `data_ptr`, `nbytes`, `__dlpack__`, `__dlpack_device__`, `__cuda_array_interface__` (CUDA), `__array_interface__` (CPU), `numpy()` |
| `Frame` | `width`, `height` (decoded size, smaller than the camera's with `decode_size`), `source_width`, `source_height` (camera size: the coordinates of `crop` regions), `format`, `device`, `pts` (pass to `crop` / `snapshot`) |

## Receiving from `camtensor serve`

`ServiceClient` reads the batches of a [service](service.md) running in
another process. With `gpu=True` they stay in GPU memory shared with the
service (CUDA VMM IPC, same GPU): `torch.from_dlpack(batch)` aliases the
service slot, with no copy.

```python
import camtensor as ct, torch

client = ct.ServiceClient("detector", "127.0.0.1:7071", gpu=True)  # token: $CAMTENSOR_TOKEN or token=
print(client.memory, client.fallback)        # "cuda", None  (or "host" and the reason)
for batch in client:                         # or client.recv(timeout=1.0)
    with batch:                              # releases the slot at the end of the block
        x = torch.from_dlpack(batch)         # [N, 3, H, W] on cuda:0
        boxes = model(x)
        batch.publish(0, [{"box": [10, 20, 110, 220], "score": 0.9, "class": "person"}])
        torch.cuda.current_stream().synchronize()   # finish reading before release
```

| Object | Members |
|---|---|
| `ServiceClient(output, address="127.0.0.1:7071", *, token, slots=4, device, gpu=False)` | `memory` (`"cuda"` / `"host"`), `fallback`, `output`, `tensor_spec`, `max_batch`, `recv(timeout)`, iteration, `publish(meta, objects)`, `close()`, context manager |
| `RemoteBatch` | `tensor` (a `Tensor`: the shared GPU slot, or a host copy), `seq`, `shape`, `device`, `items` (`{"valid", "meta"}` dicts), `publish(index, objects)`, `release()`, context manager, `__dlpack__`, `__cuda_array_interface__` |

A GPU tensor is only valid until the batch is released (the service then
reuses the slot): clone it to keep the data. Host-memory batches are copied
out of the shared memory; [`examples/python/dataplane_client.py`](../examples/python/dataplane_client.py)
shows a NumPy zero-copy view of the host path without the wheel.

## Ultralytics

```bash
pip install "camtensor[ultralytics]"    # Ultralytics is AGPL-3.0, see below
```

```python
import camtensor as ct
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                 # detect, segment, pose or OBB
eng = ct.Engine(device="cuda:0")
eng.add_output("det", **ct.ultralytics.output_spec(640, 384), batch=8, max_wait_ms=20)
eng.add_stream("cam1", "rtsp://127.0.0.1:8554/cam1", ["det"])
eng.add_stream("cam2", "rtsp://127.0.0.1:8554/cam2", ["det"])

for r in ct.ultralytics.track(model, eng, "det", conf=0.3):   # or ct.ultralytics.predict(...)
    print(r.stream_id, r.result.boxes.xyxy, r.result.boxes.id)  # camera pixels, track ids
```

Each batch goes to `model.predict` as a torch tensor through DLPack: no
copy, and no Ultralytics preprocessing (for tensor input Ultralytics skips
its loader and letterbox). Boxes come back in tensor pixels and are mapped
to each camera's own pixels with `Item.transform`, which also covers stream
`region`s and mixed resolutions in one batch.

| Function | Description |
|---|---|
| `output_spec(width=640, height=640, *, dtype="f16", resize="letterbox", **kw)` | `add_output` kwargs Ultralytics expects: NCHW, RGB, `normalize="unit"` (0..1), letterbox with grey 114 padding, sides multiples of 32. `640x384` holds a 16:9 camera with 40% fewer pixels than `640x640` and matches Ultralytics' own rectangular inference. `f16` runs the model in FP16, `f32` in FP32. |
| `check_output(eng, output)` / `check_batch(batch)` | Raise `ValueError` listing every mismatch (layout, colour, dtype, normalisation, size). `predict`/`track` call `check_output` first. |
| `predict(model, eng, output, *, frames=False, device=None, **kw)` | Iterator of `StreamResult`, one per image, until the engine closes. `kw` goes to `model.predict` (`conf`, `iou`, `classes`, `max_det`, ...); the model runs on the batch's device, in FP16 for `f16` tensors unless `half`/`quantize` is given. `device` picks one GPU's batches on a multi-GPU engine. |
| `track(model, eng, output, *, tracker="bytetrack.yaml", **kw)` | Same with **one tracker per stream**. |
| `predict_batch(model, batch, *, eng=None, frames=False, **kw)` / `track_batch(model, batch, trackers, ...)` | One batch, for your own loop. |
| `StreamTrackers(tracker="bytetrack.yaml", **overrides)` | Per-stream Ultralytics trackers (ByteTrack, BoT-SORT, OC-SORT, FastTrack; ReID only with an explicit ReID model). `update(result, item)`, `reset(stream_id=None)`, `tracker(stream_id)`, `streams`. |
| `to_source(result, item, frame=None)` | Maps an Ultralytics `Results` computed on a tensor image to source pixels. |
| `full_frame(eng, item, *, color="bgr")` | Full-resolution frame as `H x W x 3` uint8 (needs `keep_frame=True`). |

`StreamResult` has `item` (the camtensor `Item`), `result` and `frame`.
`result` is an Ultralytics `Results` in source pixels: boxes (clipped to the
frame), keypoints, masks (resampled to source resolution on the GPU, which
costs `N x H x W` bytes per image) and oriented boxes (uniform-scale
transforms only); `orig_shape` is the camera resolution and `path` the
stream id. `orig_img` is the full-resolution BGR frame with `frames=True`
(output with `keep_frame=True`), otherwise a black placeholder of the
camera's size: draw with `result.plot(img=ct.ultralytics.full_frame(eng, r.item))`.

**Tracking and multi-camera batches.** `model.track(tensor, persist=True)`
treats a tensor as a single image source, so it feeds every image of a batch
to the same tracker and mixes the cameras' tracks. `track` /
`StreamTrackers` keep one tracker per stream id instead (in tensor pixels,
reset when a stream's transform changes). Track ids are unique per stream:
key objects by `(stream_id, id)`. In track mode every returned box has an id
(detections that no confirmed track claims are dropped). A tracker advances
one step per delivered image, so `max_fps`, backpressure drops and motion
gating (`gating="auto"` sends one frame per GOP while a scene is static)
make objects move further between steps: track with `gating="always"` or
`eng.force_active(...)`, and raise `track_buffer` for low rates.

**Accuracy.** On 8 1080p25 clips (50 frames each), YOLO11n on a camtensor
`640x384` tensor and Ultralytics on OpenCV-decoded frames agree on 99.7% of
the detections; matched box corners differ by 0.4 px on average (median
0.24 px, p95 1.2 px) in 1920x1080 pixels, mean IoU 0.988
(`bench/ultralytics_accuracy.py`). The remaining differences come from
decoding and colour conversion (NVDEC + BT.709 kernel vs FFmpeg swscale),
which shift borderline detections. With ByteTrack, per-camera tracks on a
4-camera batch match Ultralytics' own `model.track(video, tracker="bytetrack.yaml")`
on each clip (same boxes per frame within 1, similar id counts), while
`model.track(tensor, persist=True)` on the same batches used a single
tracker and lost 30–60% of the boxes on some cameras.

**Throughput** (`bench/ultralytics_throughput.py`, YOLO11n FP16, 1080p25
H.264 over RTSP, RTX 5070 Laptop, GPU and CPU shared with other jobs):

| Streams | camtensor + `ct.ultralytics.predict` | Ultralytics `predict(source=".streams")` |
|---|---|---|
| 4 | 80 img/s (91 with `batch=8`), 0.8 CPU cores | 62–66 img/s, 1.8–2.2 cores |
| 16 | 150–270 img/s, 1.1–1.4 cores | 79 img/s, 8.2–8.3 cores |

Above the decoder, the time goes to Ultralytics itself (its per-image NMS
loop and per-call overhead), so few cameras gain from a batch larger than
the number of streams (`batch=8, max_wait_ms=60` for 4 cameras). Tracking
adds the trackers' Python cost (16 streams: 150 img/s).

Ultralytics' default tracker in recent releases (TrackTrack) needs
predictor internals and is not supported; `track` defaults to ByteTrack.

Other notes: Ultralytics still converts each batch to a host NumPy array
inside its `postprocess` (for `Results.orig_img`), about 0.7 MB per
`640x384` image, and reads `tensor.max()` once per batch; both are internal
to Ultralytics.

**License.** Ultralytics is AGPL-3.0 (or an Ultralytics Enterprise license).
camtensor does not include or depend on it: `camtensor.ultralytics` imports
it only when called, and the `ultralytics` extra merely installs it. An
application that uses it is subject to Ultralytics' license terms.

## supervision

```bash
pip install "camtensor[supervision]"     # supervision is MIT
```

```python
import supervision as sv

zones = {}                                                  # one zone per camera, in camera pixels
for r in ct.ultralytics.track(model, eng, "det", classes=[0]):
    det = ct.supervision.to_detections(r)                   # sv.Detections, camera pixels
    zone = zones.setdefault(r.stream_id, sv.PolygonZone(polygon=POLYGONS[r.stream_id]))
    print(r.stream_id, zone.trigger(det).sum(), "people in the zone")
```

| Function | Description |
|---|---|
| `to_detections(result)` | `sv.Detections` from a `StreamResult` (or a source-pixel `Results`): `xyxy`, `confidence`, `class_id`, `tracker_id`, `data["class_name"]`, masks; `metadata` holds `stream_id`, `pts`, `seq`. |
| `to_keypoints(result)` | `sv.KeyPoints` (pose models). |
| `frame(eng, item, *, color="bgr")` | Full-resolution frame as a NumPy `H x W x 3` uint8 array. The output needs `keep_frame=True`; the colour conversion runs on the engine's device. |
| `annotate(result, *, eng=None, scene=None, annotators=None, detections=None)` | Draws the result on its full-resolution frame (box + label annotators by default; labels `#id class conf`). |
| `labels(detections)` | The default label strings. |

`eng.snapshot(frame)` gives JPEG bytes when only a picture is needed.

## Free-threaded Python

On free-threaded CPython (3.14t, 3.15t) camtensor keeps the GIL disabled
(`sys._is_gil_enabled()` stays `False` after import). Batches, items,
frames and tensors are immutable and safe to share between threads, and the
engine can be used from any number of threads at once. These builds need the
version-specific wheels (`cp314t`, `cp315t`); the `abi3` wheel covers
regular builds from 3.9 on.

## Errors

| Exception | When |
|---|---|
| `ValueError` | Invalid configuration or argument |
| `KeyError` | Unknown output or stream |
| `TimeoutError` | `recv` timed out |
| `RuntimeError` | Runtime failures (device, decoder, closed engine) |
