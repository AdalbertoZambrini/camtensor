# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.2.0] - 2026-12-08

### Added
- Decode-time scaling on NVDEC: `decode_size` (engine default and per-stream override: `full`, `auto`, or a `{max_width, max_height}` / `"WxH"` bounding box; Python `add_stream(..., decode_size=...)`, `camtensor bench --decode-size`). `auto` decodes at the smallest even size at which no output up-samples, but never below half the stream's size, because NVDEC scales by more than 2:1 through an intermediate buffer that costs more device memory than the smaller surfaces save. It keeps full resolution for outputs with `keep_frame` or `resize: none`. With a 640×640 letterbox output it decodes 1080p at 960×540 and 4K at 1920×1080: about 5 and 16 MiB less device memory per stream, same throughput. The default stays `full`, CPU decoders ignore the option, and explicit boxes below half size use more memory than `full`. Coordinates stay in camera pixels: `Frame::source_size`, `frame_from_source` / `source_from_frame`, `StreamStats::decode_width` / `decode_height`. See [architecture](docs/architecture.md#decode-time-scaling).
- Multi-object tracking (`camtensor::track`, `ct.Tracker`; see `docs/tracking.md`): a ByteTrack-style tracker for the detections of any model (Kalman filter on frame timestamps, so motion gating and dropped frames do not break tracks; two-stage high/low score association, Hungarian or greedy matching, tentative/confirmed/lost/removed tracks, one state per stream, boxes in source pixels).
- `Engine::image_stats` (`camtensor::ImageStats`): variance of the Laplacian (sharpness), mean and standard deviation of the luma for a batch of crops, in one CUDA launch (`ct_image_stats`) or on the CPU.
- `Engine::publish_tracks`, and `eng.publish(item, track_result)` in Python: published objects carry track ids.
- Tracker statistics in `Engine::stats` / `/v1/stats` (`trackers`) and Prometheus (`camtensor_tracker_tracks_active`, `_tracks_total`, `_detections_total`, `_update_us_per_100_detections`) via `Engine::register_tracker`.
- `crates/camtensor/examples/tracker_bench.rs`.
- Event clips without re-encoding ([docs/recording.md](docs/recording.md)): a per-stream pre-event buffer of compressed packets (refcounted, starts at a keyframe, bounded by time and bytes, independent of gating; `record:` in the config, per-stream overrides), `Engine::record_clip` / `eng.record_clip` / `ct_engine_record_clip` / `POST /v1/streams/{id}/clips` returning a clip handle (overlapping triggers extend the clip), automatic triggers on motion-gate activation and on published metadata classes, `GET /v1/clips` and `GET /v1/clips/{name}` (token, range requests, path-traversal safe), `camtensor serve --record-*` and `camtensor bench --record-pre`.
- A pure-Rust MP4 writer (`camtensor_bitstream::mp4`): faststart files with `avc1`/`avcC`, `hvc1`/`hvcC` or Motion JPEG (`mp4v`), decode timestamps and composition offsets derived from presentation timestamps (B-frames), edit lists, 64-bit offsets for large files and QuickTime metadata keys; clips carry their capture time in the file and in a JSON sidecar (stream, triggers, segments, published metadata). Reconnects and parameter changes continue a clip in a new segment file.
- GPU-to-GPU data plane for the service (data-plane protocol 2): a client on the same machine and GPU can subscribe with `memory: cuda` (`camtensor client --gpu`, `ClientOptions::memory = Memory::Cuda`, Python `camtensor.ServiceClient(..., gpu=True)`). The service allocates the slots with the CUDA VMM API and shares them with the client process (`DuplicateHandle` on Windows, `SCM_RIGHTS` over the new Unix-socket endpoint or `pidfd_getfd` on Linux); batches are copied device-to-device into the slot and the client gets a device pointer, zero-copy into PyTorch through DLPack. Unsupported cases fall back to host memory with the reason. With 16 1080p streams into 16 × 640×640 f16 batches: about 0.6 ms instead of 10 ms from the engine to a usable tensor in the client, about 10 percentage points less client CPU and about 1 GB/s less PCIe traffic each way. See docs/service.md.
- `camtensor serve --data-unix PATH` / `ServeOptions::data_unix`: data plane on a Unix domain socket (mode 0600); clients use `unix:PATH`.
- `camtensor_cuda::ipc` (`SharedBuffer`, `ImportedBuffer`, `IpcSupport`, `check_support`), `CudaDevice::uuid` / `uuid_string`.
- `camtensor-client`: `Client::memory`, `fallback`, `protocol`, `set_timeout` (receives time out with `Error::Timeout` and can be retried), `recv_raw` / `release` / `host_slot` / `cuda_slot` for bindings, `RemoteBatch::cuda` / `to_vec` / `memory`, `dequeued_ns` (when the service took the batch from the engine).
- `camtensor client --upload` (copy host batches to the GPU, for comparison), `--quiet`, and a latency / throughput summary.
- Python: `camtensor.ServiceClient`, `camtensor.RemoteBatch`; `examples/python/dataplane_client.py --gpu`.
- `Engine::output_devices`, `Tensor::from_storage`.
- Always-on per-stage profiling: every image is timestamped (monotonic clock) from packet receipt through gate, decoder call, decoded frame, preprocessing, batch ready, delivery and release; lock-free histograms per stream and per output appear in `StreamStats::stages` / `OutputStats::stages` (`count`, `mean_ms`, `p50_ms`, `p90_ms`, `p99_ms` in `eng.stats()`, `/v1/stats`, `ct_engine_stats_json`) and as Prometheus histograms `camtensor_stream_stage_seconds` / `camtensor_output_stage_seconds`. See [docs/profiling.md](docs/profiling.md).
- `camtensor bench --profile`: per-stage p50/p90/p99 breakdown, where the time goes, and CPU time per thread type.
- NVTX ranges (`camtensor/decode`, `camtensor/preprocess`, `camtensor/batch`) for Nsight Systems, loaded at runtime only when a tool is present (`NVTX_INJECTION64_PATH`, or `CAMTENSOR_NVTX=1` with the nvToolsExt v2 shim); nothing is linked.
- `camtensor.ultralytics`: run Ultralytics models on camtensor outputs with zero-copy GPU input (`predict`, `track`, `predict_batch`, `track_batch`), results mapped to source-camera pixels (boxes, keypoints, masks, oriented boxes), one tracker per stream (`StreamTrackers`), the matching output spec (`output_spec`) and runtime validation (`check_output`, `check_batch`). Ultralytics (AGPL-3.0) stays an optional dependency, imported only when used.
- `camtensor.supervision`: `sv.Detections` / `sv.KeyPoints` in source pixels with tracker ids and class names, full-resolution frames (`frame`) and annotation (`annotate`).
- Optional extras `camtensor[ultralytics]` and `camtensor[supervision]`.
- Examples `ultralytics_detect.py` and `supervision_zones.py`; `bench/ultralytics_accuracy.py` and `bench/ultralytics_throughput.py`.
- Service authentication: bearer token for the REST API, the metadata WebSockets and the data plane (`camtensor serve --token-file`, `CAMTENSOR_TOKEN`), compared in constant time. `/health` is open by default (`--protect-health`), `/metrics` protected (`--public-metrics`). WebSocket upgrades also accept `?access_token=`.
- Optional HTTPS (`--tls-cert`, `--tls-key`) and mutual TLS (`--tls-client-ca`) for the REST API: rustls with the ring provider, `tls` feature (on by default in the CLI).
- The service refuses to listen on a non-loopback address without a token unless `--insecure` is passed, and explains why.
- Metadata channel: `Engine::publish` / `publish_with` / `publish_message`, Python `eng.publish(...)` (dicts, `[N, 4..7]` arrays, keyword arrays, `supervision.Detections`), C `ct_batch_publish` / `ct_batch_publish_json`. Boxes and keypoints are converted from tensor pixels (or source pixels) to normalised source coordinates. Versioned JSON schema with stream, sequence, pts, RTP timestamp, capture time and publish time.
- Metadata transports: service WebSockets `GET /v1/metadata` and `GET /v1/streams/{id}/metadata`; in-process WebSocket server (`Engine::serve_metadata`, `eng.serve_metadata`, `ct_engine_serve_metadata`, `metadata.listen`); MQTT publishing (`metadata.mqtt`, cargo feature `mqtt`, built-in MQTT 3.1.1 client, `mqtts://` via rustls/ring); data-plane `publish` and publish-only `connect` messages (`camtensor_client::Publisher`, `Client::publish`, `RemoteBatch::publish`, `camtensor client --publish-test-boxes`); in-process `subscribe_metadata`. Bounded queues: slow subscribers drop old messages, publishers never block. Metadata statistics and Prometheus metrics.
- `FrameMeta::rtp_timestamp` (`Item.rtp_timestamp`, `ct_item.rtp_timestamp`): the RTP timestamp of each frame as sent by the RTSP server.
- `examples/web/overlay.html` (MediaMTX WebRTC/WHEP playback with boxes matched per frame by RTP timestamp), `examples/python/publish_metadata.py` and `examples/python/dataplane_client.py`; docs/metadata.md (including what MediaMTX preserves) and docs/service.md.
- `camtensor client --token-file`, `ClientOptions` (`token`, `slots`, `device`, `from_env`).
- ONVIF: WS-Discovery (`camtensor discover`, `ct.discover_onvif()`, `camtensor::discover_onvif`, `ct_discover_onvif_json`, `GET`/`POST /v1/discover`) lists cameras with name and hardware, and with credentials their device information, profiles (codec, resolution, fps) and stream URIs. SOAP client with `GetSystemDateAndTime` (clock-skew correction), `GetServices`/`GetCapabilities`, `GetDeviceInformation`, Media2 and Media1 `GetProfiles`/`GetStreamUri`; WS-Security `PasswordDigest` with HTTP Digest/Basic fallback.
- `onvif://user:pass@host[:port]/?profile=<token|index>` stream URLs, resolved to the profile's RTSP URI on every connect and reconnect, with the ONVIF credentials added when the URI has none.
- RTSPS: `rtsps://` streams over TLS (rustls with ring) through a per-session loopback proxy that rewrites URIs and performs RTSP Digest/Basic authentication. Per-stream `tls: {verify, ca, fingerprint}` with SHA-256 certificate pinning; failed verifications report the certificate's fingerprint.
- `tls` feature (default) on `camtensor-ingest`, `camtensor` and the CLI/Python/C crates; `capabilities()` reports it.
- `tls=` argument of `Engine.add_stream` in Python; `--fingerprint/--ca/--insecure` in the ingest `probe` example.
- `Frame::scaled_from`, `Frame::source_size`, `Frame::frame_from_source` / `source_from_frame`; `FrameMeta` transforms, `to_source`, crops and snapshot regions stay in original camera pixels.
- `StreamStats::decode_width` / `decode_height`; `camtensor bench --decode-size` and a `vram_delta_mib` field; Python `add_stream(..., decode_size=...)`.

### Changed
- The normalisation preset alias named after a model was removed; use `symmetric` (`(pixel - 127.5) / 127.5`, unchanged).
- Performance: with NVDEC, frames are preprocessed straight from the decoder's mapped output surface instead of a device-to-device copy followed by a blocking stream synchronisation; the surface is unmapped once a CUDA event shows the kernel finished (checked without blocking at the next frame). Streams with a `keep_frame` output still copy (crops and snapshots need a frame that outlives the surface); `CAMTENSOR_NVDEC_ZERO_COPY=0` forces the copy. Device memory per 1080p stream −7 to −12 MiB, single-decoder throughput with preprocessing +2–8%; tensors are bit-identical. See [benchmarks](docs/benchmarks.md#nvdec-display-path).
- Performance: the CUDA events fencing each image are recycled per worker instead of created and destroyed per image (about 1 µs less CPU per image).
- `DecoderOptions` has a new field (`zero_copy`); code building it with a struct literal must set it or use `..Default::default()`. New in `camtensor-cuda`: `CudaEvent::query`, `VideoDecoder::map_raw` / `unmap_raw` and `nvdec::LentSurface`; `NvdecDecoder::with_zero_copy`.
- `StreamStats` and `OutputStats` have a new field (`stages`); code building them literally needs `..Default::default()`.
- Data-plane protocol: `ClientMsg::Subscribe` has new fields (`memory`, `pid`, `cuda_devices`), `ServerMsg::Subscribed` (`protocol`, `memory`, `cuda`, `fallback`) and `ServerMsg::Batch` (`device`, `dequeued_ns`) too, and `ClientMsg::Ready` is new; Rust code building these messages literally needs updating. The JSON stays compatible both ways: protocol-1 clients and services ignore the new fields and keep using host memory.
- `ServeOptions` has a new field (`data_unix`); `camtensor-client` depends on `camtensor-cuda` (runtime-loaded driver, no build-time requirement).
- `Frame` has a new public field (`scaled_from`); code building frames with a struct literal must set it (`None`).
- `Engine::snapshot` without an explicit size encodes at the frame's decoded resolution (unchanged for full-resolution frames).
- Performance: the CPU preprocessing path uses AVX2 + F16C on x86_64 when the CPU supports them (runtime detection; `CAMTENSOR_NO_SIMD=1` forces the portable path). Taps are gathered straight from the source rows, f16/u8/f32 stores are vectorised, and the output is bit-identical to the portable path. One core, 1080p NV12 to 640x640: f16 1.16 to 0.44 ms, f32 1.09 to 0.50 ms, u8 NHWC 1.75 to 0.52 ms; 16 keypoint-aligned 112x112 crops 3.0 to 0.88 ms; rotations about 3x faster. With 16 CPU-decoded 1080p RTSP streams, where decoding dominates, the process uses about 6% less CPU.
- Performance: gray output from Y'CbCr sources no longer samples the chroma planes on the CPU (about 2x faster, same output).
- Credentials are redacted from every REST response (including `/v1/config` and JSON parse errors), stream errors and CLI log lines: `rtsp://user:pass@host` becomes `rtsp://***@host` (it used to drop the user info), and sensitive query parameters (`password=`, `token=`, ...) and JSON fields become `***`.
- The Docker image and compose file require `CAMTENSOR_TOKEN`, since the service listens on all interfaces inside the container.
- `FrameMeta`, `EncodedPacket`, `ct_item` and `EngineStats` have new fields (`rtp_timestamp`, `metadata`, `trackers`); code that builds these structs literally needs updating, and C code must be recompiled against the new header.
- `EngineConfig` and `StreamConfig` have a new `record` field and `StreamStats` has recording fields (`record_buffer_bytes`, `record_buffer_packets`, `record_buffer_seconds`, `recording`, `clips`); code building them with struct literals needs `..Default::default()`.

### Security
- ONVIF discovery only accepts answers whose `RelatesTo` matches the probe, and only keeps service addresses on the IP the answer came from (with `--target`, only answers from the targets): a spoofed answer can no longer send the credentialed queries to another host.
- ONVIF: HTTP Basic over plain `http://` is refused unless `allow_basic_over_http` is set (`--allow-basic-over-http`, `discover_onvif(allow_basic_over_http=True)`, `onvif://...&allow_basic_over_http=1`). `DiscoverOptions` has a new field.
- Credential redaction no longer leaks user info containing quotes, spaces, `<`, `>`, `` ` ``, `?` or `#` (URLs are parsed; in free text the user info runs to the last `@` before the first `/`).
- Service and in-process metadata server without a token: requests with a foreign `Origin` (web pages of other sites) or a non-loopback `Host` name (DNS rebinding) get `403`. Use an IP address or set a token.
- Data-plane shared-memory files are created exclusively with unpredictable names and, on Unix, mode 0600 (clients must run as the service's user).
- `onvif://` sources: the credentials are only added to (or used for) a stream URI on the device's own host; a URI naming another host gets none and a warning is logged.

### Fixed
- `camtensor bench` queries `nvidia-smi` on its own thread: the query used to block the loop that receives batches, so runs with many streams reported dropped images.
- ONVIF HTTP client: a malicious chunk size or `Content-Length` could overflow and panic; sizes are now checked against the response limit.
- ONVIF clock parsing could overflow on absurd dates.
- RTSPS proxy: the TLS stream is flushed after every write, so requests no longer wait in the TLS buffer.
- Metadata publishing rejects stream ids that configured streams could not have (`+`, `#`, NUL, control characters, ...), which would have broken MQTT topics.
- Python: `full_frame` cropped only the top-left part of the picture for streams with `decode_size`; `Frame` has new `source_width` / `source_height` properties.
- Python `StreamTrackers`: track ids are unique across streams and across a stream's trackers (Ultralytics restarted them when a tracker was created).
- Python Ultralytics adapter: half-precision results are converted to float32 before mapping coordinates and reading track ids (ids above 2048 were corrupted).
- Python `publish` accepts Ultralytics `Results` / `Boxes` (boxes, scores, classes, track ids, class names); the docs no longer suggest `r.boxes.data`, whose tracked column order `publish` misread.
- Python `Item.box_to_source(box=...)` works with the keyword name from the stub.
- Data plane: clients must send their first message within 10 s; the in-process metadata WebSocket handshake times out after 10 s; both accept at most 256 connections.
- MQTT: the reconnect back-off restarts after a successful connection; a missing PINGRESP (1.5 keep-alive intervals) or a write blocked for 10 s drops the connection; `mqtts://` writes are flushed; the TLS handshake has a timeout; oversized broker packets are refused.
- Clip recording: the wall-clock limits now apply while packets keep flowing. A camera whose timestamps run slower than real time used to record until `max_clip_bytes` (held in memory); the clip now ends 30 s after its wall-clock deadline (`expired`) or once `max_clip` has passed in real time (`max_duration`). A timestamp discontinuity no longer restarts the `max_clip` budget.
- Data plane: the service ignores `release` messages for slots the client does not hold (never announced, out of range or already released). A double release used to hand the slot out twice, overwriting a batch the client was still reading, and release floods grew memory without bound.
- `camtensor-client` checks every size the service sends (slot counts, slot offsets, tensor shapes against `bytes`, `bytes` against the slot) without overflow, and rejects batches that do not fit instead of panicking or describing memory outside the slot.
- Infinite or huge timeouts and durations no longer panic: Python `timeout=float("inf")` (`Engine.recv`, `ServiceClient.recv`, `Clip.wait`, `MetadataSubscription.recv`) waits forever and NaN raises `ValueError`; `force_active` saturates huge values (Python, C ABI, REST); Rust timeouts too large for a deadline wait forever.

## [0.1.0] - 2026-11-30

### Added
- RTSP ingest (H.264, H.265, MJPEG; TCP/UDP) with reconnects, RTCP capture time and keyframe-aware backpressure.
- MediaMTX auto-discovery through its control API.
- NVDEC decoding through a runtime-loaded `nvcuvid`, a libavcodec decoder loaded at runtime (FFmpeg 5–8) and a pure-Rust MJPEG decoder.
- A fused preprocessing kernel (CUDA PTX) and an equivalent CPU sampler. Both handle colour conversion, resize, letterbox, crop, affine warps, normalisation, dtype and layout.
- Multi-camera batching with deadlines, padding, backpressure policies and pooled buffers.
- Region crops from boxes, affine matrices or five keypoints (similarity alignment), on the GPU in one launch.
- Compressed-domain motion gating: keyframes only while idle, with GOP replay on activity.
- Python bindings with DLPack, `__cuda_array_interface__` and NumPy support, plus a C ABI, a standalone service (REST and shared memory), a client crate and a CLI (`probe`, `run`, `serve`, `bench`).
- Video files as sources (`file:` URLs, FFmpeg 6+), with real-time or as-fast-as-possible playback and looping.
- Webcams and capture cards (`device:` URLs via libavdevice; raw YUYV/UYVY/NV12/I420/grey and MJPEG), `camtensor devices`, `ct.list_devices()`.
- Multi-GPU engines: least-loaded (pixel-rate) or pinned placement, per-device output shards, `recv_on` / `subscribe_on` / `device=` in Python, C (`ct_engine_recv_device`), the service data plane and the CLI (`--devices`).
- Free-threaded CPython (3.14t, 3.15t) support: the extension keeps the GIL disabled; `cp314t` / `cp315t` wheels.
- Fix: with `block` backpressure, removing a stream or shutting down could deadlock.
- Python asyncio support: `async for batch in eng.abatches(...)`, `await eng.arecv(...)`.
- `camtensor client` to read batches from the service's shared-memory data plane.
- Performance: asynchronous CUDA fences (one wait per batch instead of one per image) and page-locked host memory for CPU outputs.
- Per-stream regions of interest in normalised coordinates.
- JPEG snapshots of kept frames (Rust, Python, C).
- ONNX Runtime (IOBinding) and TensorRT zero-copy examples.
- Docker image and a compose file with MediaMTX, simulated cameras and the service (GPU override included).
- Prometheus metrics, test-media tooling, camera simulation scripts and CI for Linux, Windows and ARM64.

[Unreleased]: https://github.com/AdalbertoZambrini/camtensor/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/AdalbertoZambrini/camtensor/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/AdalbertoZambrini/camtensor/releases/tag/v0.1.0
