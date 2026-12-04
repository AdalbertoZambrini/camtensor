# Service

`camtensor serve` runs an engine behind two ports:

* **Control plane** (HTTP/JSON, default `127.0.0.1:7070`, optional HTTPS and
  mutual TLS): streams, outputs, statistics, Prometheus metrics, metadata
  WebSockets.
* **Data plane** (TCP, default `127.0.0.1:7071`, optionally also a Unix
  socket with `--data-unix`): clients on the same machine receive batches
  through shared host memory or, on the same GPU, shared GPU memory, and may
  publish results back.

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness probe (no token unless `--protect-health`) |
| GET | `/v1/info` | Version, devices, capabilities |
| GET | `/v1/stats` | Engine statistics (JSON) |
| GET | `/metrics` | Prometheus metrics, including per-stage latency histograms ([profiling](profiling.md)); token required unless `--public-metrics` |
| GET | `/v1/config` | Current configuration, credentials redacted |
| GET / POST | `/v1/streams` | List / add a stream (`StreamConfig` JSON) |
| GET / DELETE | `/v1/streams/{id}` | One stream / remove it |
| POST | `/v1/streams/{id}/force_active` | `{"seconds": 10}` bypasses gating |
| POST | `/v1/streams/{id}/clips` | Record an event clip: `{"pre": 5, "post": 10, "reason": "door"}` (optional fields) → `202` with the clip name and URLs |
| GET | `/v1/clips` | Finished clip files (`.mp4`, `.json` sidecars), newest first |
| GET | `/v1/clips/{name}` | Download a clip file (`Range` supported); only plain clip names inside the clips directory |
| GET / POST | `/v1/outputs`, `/v1/outputs/{name}` | Output configurations / add one |
| GET (WebSocket) | `/v1/metadata` | Published metadata of every stream (`?streams=a,b`) |
| GET (WebSocket) | `/v1/streams/{id}/metadata` | Published metadata of one stream |

See [metadata.md](metadata.md) for the message schema and
[recording.md](recording.md) for clips (`--record-dir`, `--record-pre`,
`--record-post`, `--record-on-motion`, `--record-classes`).

## Authentication

```bash
openssl rand -hex 24 > token.txt           # at least 16 printable characters
camtensor serve -c camtensor.yaml --token-file token.txt
# or: CAMTENSOR_TOKEN=... camtensor serve ...

curl -H "Authorization: Bearer $(cat token.txt)" localhost:7070/v1/stats
```

* Every REST request needs `Authorization: Bearer <token>` (compared in
  constant time). `/health` stays open for probes (`--protect-health` closes
  it); `/metrics` needs the token (`--public-metrics` opens it).
* WebSocket upgrades accept the header or `?access_token=<token>`, since
  browsers cannot set headers on WebSockets. The query form is accepted only
  on upgrades.
* Data-plane clients send the token in their first message:
  `{"op": "subscribe", "output": "detector", "token": "..."}` or
  `{"op": "connect", "token": "..."}` for a publish-only session.
  `camtensor client --token-file`, `camtensor_client::ClientOptions::token`
  (or `ClientOptions::from_env()`), `Publisher::connect(addr, Some(token))`.
* Without a token the service only listens on loopback addresses. Binding
  another address without a token fails with an explanation unless
  `--insecure` is passed. The Docker image listens on `0.0.0.0` inside the
  container, so it needs `CAMTENSOR_TOKEN`.
* Without a token, browsers are kept out: requests (REST and WebSocket,
  also on the in-process metadata server) with an `Origin` header that is
  neither a loopback origin nor the service itself get `403`, and so do
  requests whose `Host` is a name other than `localhost` / `*.localhost`
  (this defeats DNS rebinding). Reach a token-less service by IP address,
  or set a token. With a token, only the token counts.
* Data-plane clients must send their first message within 10 s; at most 256
  data-plane connections (and 256 metadata WebSocket clients of the
  in-process server, which must finish the handshake within 10 s) are
  served at once.

The data plane always runs on the same machine (shared memory). Its token
travels in clear text over TCP; keep it on loopback or a trusted network.
GPU-memory subscriptions are refused (host fallback) for non-loopback
peers.

## Data plane

Newline-delimited JSON over TCP (`camtensor-client`, `camtensor client`,
`camtensor.ServiceClient`, [`examples/python/dataplane_client.py`](../examples/python/dataplane_client.py)):

```text
-> {"op": "subscribe", "output": "detector", "slots": 4, "token": "..."}
<- {"op": "subscribed", "protocol": 2, "memory": "host", "shm_path": "...", "slot_bytes": ..., ...}
<- {"op": "batch", "slot": 0, "seq": 7, "shape": [...], "dtype": "f16", "items": [...], "dequeued_ns": ...}
-> {"op": "publish", "meta": <item meta>, "objects": [{"box": [x1, y1, x2, y2], ...}]}
-> {"op": "release", "slot": 0}
```

The service writes a slot only before announcing it and never again until
the client releases it. Batches are complete when announced (the service
waits for the GPU work that produced them).

### GPU memory

With `"memory": "cuda"` in `subscribe` (`camtensor client --gpu`,
`ClientOptions::memory = Memory::Cuda`, `ServiceClient(..., gpu=True)`) the
slots live in GPU memory shared with the client, so a batch never leaves
the GPU:

```bash
camtensor client detector --gpu --count 100 --quiet
# subscribed to 'detector': 640x640 F16, up to 16 per batch, GPU (CUDA IPC) memory
# announced -> on GPU: mean 0.001 ms ...
```

* **Allocation.** For every slot and every device the output produces on
  (multi-GPU: per-device slots), the service allocates exportable device
  memory with the CUDA VMM API (`cuMemCreate` with a POSIX-fd or Win32
  shareable handle type, `cuMemAddressReserve` / `cuMemMap` /
  `cuMemSetAccess`, size rounded to `cuMemGetAllocationGranularity`)
  and exports a handle per slot (`cuMemExportToShareableHandle`).
* **Handle transfer.** Windows: the client sends its process id; the
  service checks in the system TCP table that this process owns the
  loopback connection, opens it with `PROCESS_DUP_HANDLE` and duplicates
  the NT handles into it (`DuplicateHandle`). Linux: file descriptors travel
  as `SCM_RIGHTS` over the Unix-socket endpoint
  (`camtensor serve --data-unix /run/camtensor/data.sock`, client address
  `unix:/run/camtensor/data.sock`; the socket is created with mode 0600),
  or, over loopback TCP, the client fetches them with `pidfd_getfd`
  (Linux 5.6+, needs ptrace permission over the service: same user and
  `kernel.yama.ptrace_scope=0`, or `CAP_SYS_PTRACE`).
* **Import.** The client imports each slot once
  (`cuMemImportFromShareableHandle`, map, set access) and confirms with
  `{"op": "ready"}`; batches flow afterwards. Each batch message names the
  slot (and the device entry with multi-GPU); the client gets a device
  pointer it can wrap as a tensor (Rust: `RemoteBatch::cuda`, Python:
  DLPack / `__cuda_array_interface__`).
* **Synchronisation.** The service copies the complete batch
  device-to-device into the slot on its own stream and synchronises before
  announcing it, so the client needs no CUDA event. The client must finish
  its GPU work on the slot (synchronise its stream) before releasing it;
  `ServiceClient` and `RemoteBatch` release on `release()` / drop.
  Interprocess CUDA events (`cuIpcGetEventHandle`, which also works on
  Windows WDDM) would let the client wait on the GPU instead of the
  service on the host; with a copy of about 0.3 ms the simpler host wait
  was kept.
* **Cost.** Each GPU subscription holds `slots × max_batch × image bytes`
  of device memory per device (4 × 39 MB for 16 × 640×640 f16), rounded
  up to the allocation granularity (typically 2 MiB).
* **Same GPU only.** The client lists the UUIDs of its CUDA devices that can
  import memory; every device of the output must be among them. Both
  processes must run on the same machine (loopback or Unix socket).
* **Fallback.** When the output produces host tensors, the GPU or driver
  lacks VMM or the shareable handle type
  (`CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED`,
  `..._HANDLE_TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED`,
  `..._HANDLE_TYPE_WIN32_HANDLE_SUPPORTED`), the GPU differs, the transport
  cannot carry handles or the import fails, the subscription uses host
  memory and `fallback` says why (`Client::fallback`,
  `ServiceClient.fallback`, printed by `camtensor client --gpu`).
* **Security.** The token is checked before anything is allocated.
  Handles only reach the authenticated client process.
* **Compatibility.** Protocol 2 adds `memory`, `pid`, `cuda_devices`,
  `ready`, `protocol`, `cuda`, `fallback`, `device` and `dequeued_ns`;
  protocol-1 clients and services ignore them and keep using host memory.

Measured on an RTX 5070 Laptop GPU (Windows 11, WDDM, PCIe 5.0 x8), 16
1080p H.264 files at 25 fps decoded by NVDEC into one output of
16 × 3 × 640 × 640 f16 batches (39 MB, 25 batches/s, about 1 GB/s of tensor
data), 500 batches per run; other processes shared the GPU, so the figures
are indicative:

| | host memory + upload to the client's GPU | GPU memory |
|---|---|---|
| batch announced → tensor usable on the client GPU (mean / p95) | 4.6 / 5.7 ms | 0.001 / 0.002 ms |
| engine → tensor usable on the client GPU (mean / p95) | 10.3 / 12.8 ms | 0.58 / 0.76 ms |
| service CPU (one core; 24.8% with no client) | 32.4% | 22.3% |
| client CPU (one core) | 11.6% | 1.9% |
| PCIe traffic (`nvidia-smi dmon`, GPU→host / host→GPU) | 1.9 / 1.7 GB/s | 0.008 / 0.017 GB/s (idle level) |

Host memory without uploading (a CPU consumer) costs 0.4% client CPU and
the same device-to-host traffic. The GPU path replaces the device-to-host
and host-to-device copies by one device-to-device copy of about 0.3 ms per
batch.

Shared-memory files are created exclusively with a random (128-bit) name;
on Unix they are readable and writable by the service's user only (mode
0600), so clients must run as the same user (or root). On Windows they
inherit the permissions of `shm_dir` (by default the user's temp
directory, which other users cannot read).

## TLS

```bash
camtensor serve --token-file token.txt --http 0.0.0.0:7443 \
    --tls-cert server.pem --tls-key server.key                # HTTPS
camtensor serve ... --tls-client-ca clients-ca.pem             # + client certificates (mTLS)
```

rustls with the ring provider, TLS 1.2 and 1.3. PEM certificate chain and a
PKCS#8, PKCS#1 or SEC1 key. With `--tls-client-ca`, clients must present a
certificate signed by that CA; the bearer token is still required. TLS needs
the `tls` cargo feature of `camtensor-service` / `camtensor-cli` (on by
default). WebSockets then use `wss://`.

## Credential redaction

Camera URLs often embed credentials. camtensor redacts them from every REST
response (`/v1/config`, `/v1/streams`, `/v1/stats`, errors, including JSON
parse errors that quote the request), from stream errors and from the CLI's
log output:

* `rtsp://user:pass@host/...` becomes `rtsp://***@host/...`;
* values of sensitive query parameters (`password=`, `pass=`, `pwd=`,
  `token=`, `access_token=`, `secret=`, `api_key=`, ...) become `***`;
* JSON fields with sensitive names (`password`, `token`, ...) become `"***"`.

The helpers are public (`camtensor::core::redact`) for applications that log
URLs themselves.
