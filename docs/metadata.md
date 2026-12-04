# Metadata channel

A common deployment plays the cameras in the browser through MediaMTX
(WebRTC, video untouched) and sends what the model found as JSON next to it;
the page draws the overlay. camtensor is the hub for that metadata: the
application publishes its results for a frame, camtensor converts the boxes
to camera coordinates, stamps them with the frame's timing and fans them out
over WebSocket, MQTT and the service's data plane.

```
camera ──RTSP──► MediaMTX ──WebRTC (WHEP)──────────────────────────► browser <video>
                    │                                                     ▲   canvas
                    └──RTSP──► camtensor ──batches──► your model          │ overlay
                                   ▲                       │              │
                                   └──── publish(meta, boxes) ────► WebSocket / MQTT
```

## Publishing

Boxes are `[x1, y1, x2, y2]` in pixels of the tensor the model ran on
(default), of the source frame (`coords: source`) or already normalised
(`coords: normalized`). camtensor inverts the frame's transform (resize,
letterbox, crop, region of interest), so the result lines up with the camera
image whatever the preprocessing.

```python
for batch in eng.batches("detector"):
    results = model(torch.from_dlpack(batch))
    for item, r in zip(batch.items, results):
        eng.publish(item, r)                     # Ultralytics Results (or r.boxes): boxes,
                                                 # conf, cls, track ids and class names
        # or a list of dicts, a supervision.Detections, a ct.Tracker result
        # (confirmed tracks with ids, see tracking.md), rows [N, 4..7]
        # (x1 y1 x2 y2 score class_id track_id; not Ultralytics' boxes.data,
        # whose tracked rows are x1 y1 x2 y2 id conf cls), or keyword arrays:
        # eng.publish(item, boxes=xyxy, scores=conf, class_ids=cls, labels=names,
        #             track_ids=ids, keypoints=kpts, attributes=[{...}], extra={...})
```

```rust
let objects = vec![Detection::new([100.0, 80.0, 220.0, 400.0], 0.92, "person")];
engine.publish(&item.meta, &objects)?;
engine.publish_with(&item.meta, &objects, &PublishOptions { coords: Coords::Source, extra })?;
```

```c
ct_object o = { .box = {100, 80, 220, 400}, .score = 0.92f, .class_id = -1,
                .label = "person", .track_id = 7 };
ct_batch_publish(engine, batch, i, &o, 1, CT_COORDS_TENSOR, NULL);
ct_batch_publish_json(engine, batch, i, "[{\"box\":[100,80,220,400],\"class\":\"person\"}]",
                      CT_COORDS_TENSOR, NULL);
```

A separate inference process connected to `camtensor serve` publishes through
the data plane (`{"op": "publish", "meta": <item meta>, "objects": [...]}`;
`camtensor_client::Publisher`, `RemoteBatch::publish`,
[`examples/python/dataplane_client.py`](../examples/python/dataplane_client.py)).

Publishing never blocks: messages go into a bounded ring (`metadata.queue`,
256 by default) and every subscriber reads at its own pace. A subscriber
more than `queue` messages behind skips the oldest ones (counted in
`stats()["metadata"]["dropped"]` and `camtensor_metadata_dropped_total`).

## Message schema (version 1)

```json
{
  "v": 1, "type": "objects",
  "stream": "cam1", "seq": 812, "pts": 2923200,
  "rtp_timestamp": 1739920145,
  "capture_time": "2026-12-01T10:00:00.040Z", "capture_time_ns": 1796119200040000000,
  "recv_time_ns": 1796119200052000000,
  "publish_time": "2026-12-01T10:00:00.071Z", "publish_time_ns": 1796119200071000000,
  "width": 1920, "height": 1080,
  "objects": [
    { "class": "person", "class_id": 0, "box": [0.41, 0.22, 0.08, 0.31], "score": 0.91,
      "track_id": 7, "keypoints": [[0.44, 0.25, 0.9]], "attributes": { "helmet": true } }
  ],
  "extra": { "model": "yolo11n" }
}
```

| Field | Meaning |
|---|---|
| `v` | Schema version. Fields may be added without a bump. |
| `stream`, `seq`, `pts` | Stream id, packet sequence number, presentation time (90 kHz). |
| `rtp_timestamp` | RTP timestamp of the frame as sent by the RTSP server (RTSP sources). |
| `capture_time`, `capture_time_ns` | Capture time from RTCP sender reports (UTC), when known. |
| `recv_time_ns`, `publish_time`, `publish_time_ns` | When camtensor received the packet and when results were published. |
| `width`, `height` | Source frame size. |
| `objects[].box` | `[x, y, w, h]`, fractions of the source frame, clipped to it. |
| `objects[].keypoints` | `[x, y]` or `[x, y, score]`, fractions of the source frame (not clipped). |
| `objects[].class` | Label (the class id as text if only `class_id` was given). |
| `extra` | Free-form data from the publisher. |

Optional fields are omitted when unknown.

## Transports

| Transport | How |
|---|---|
| In-process | `engine.subscribe_metadata(streams)` (Rust), `eng.subscribe_metadata()` (Python). |
| WebSocket (service) | `GET /v1/metadata` (all streams, `?streams=a,b`) and `GET /v1/streams/{id}/metadata` on the REST port; same token as the REST API. |
| WebSocket (in-process) | `eng.serve_metadata("127.0.0.1:7072", token=...)`, `Engine::serve_metadata`, `ct_engine_serve_metadata`, or `metadata: {listen: ...}` in the config. Same paths as the service. |
| MQTT | `metadata: {mqtt: {broker: "mqtt://host:1883", topic: "camtensor/{stream}/objects", qos: 0}}`; cargo feature `mqtt` (built-in MQTT 3.1.1 publisher, `mqtts://` with rustls/ring). |
| Data plane | Clients of `camtensor serve` publish with `{"op": "publish", ...}`. |

```yaml
metadata:
  listen: 127.0.0.1:7072
  token_file: /run/secrets/camtensor-token    # or token: ...
  queue: 256
  mqtt:
    broker: mqtts://broker.example:8883
    topic: "site1/{stream}/objects"
    qos: 1
    username: camtensor
    password: ...
    ca_file: /etc/ssl/private-ca.pem           # in addition to the system roots
```

WebSocket authentication: `Authorization: Bearer <token>` or, from a browser
(which cannot set headers on WebSockets), `?access_token=<token>`. A
non-loopback address without a token is refused unless `insecure` is set.

MQTT: messages in flight when the connection drops are not resent (live
data); the publisher reconnects with back-off (500 ms doubling to 30 s,
reset once the broker accepted a connection) and skips what queued up while
disconnected. A connection is dropped when a PINGRESP does not arrive within
1.5 keep-alive intervals or a write blocks for 10 s. Stream ids are
validated, both in the configuration and when publishing: 1-128 characters
from `[A-Za-z0-9-_./]`, so they cannot inject MQTT wildcards (`+`, `#`), NUL
or control characters into topics (a `/` adds a topic level).

## Drawing on the right frame

[`examples/web/overlay.html`](../examples/web/overlay.html) plays a MediaMTX
WebRTC stream (WHEP, `http://host:8889/<path>/whep`) and draws the boxes from
the WebSocket on a canvas:

```
overlay.html?whep=http://127.0.0.1:8889/cam1/whep&ws=ws://127.0.0.1:7072/v1/streams/cam1/metadata
```

For every displayed frame, `video.requestVideoFrameCallback` gives the
frame's `rtpTimestamp` (Chromium browsers, WebRTC) and, when available,
`captureTime`. The page keeps the last five seconds of messages and draws:

1. the message whose `rtp_timestamp` equals the frame's (exact match);
2. else the one whose `capture_time` is within 25 ms of the frame's;
3. else the latest message (optionally delayed with `&delay=ms`).

Metadata usually arrives before the frame is shown (decode, jitter buffer),
so the exact match is normally available.

### Does MediaMTX keep the RTP timestamps?

Measured with MediaMTX v1.21.4 and Chromium (the Claude desktop browser),
FFmpeg publishing an H.264 1080p25 clip over RTSP:

| Check | Result | Status |
|---|---|---|
| RTP timestamps camtensor reads over RTSP vs `rtpTimestamp` in `requestVideoFrameCallback` over WebRTC (WHEP), same path | Identical 32-bit values: 122 of 122 sampled frames matched a message exactly (the overlay ran in exact mode throughout) | Verified |
| Same through a MediaMTX path that pulls the stream over RTSP (`source: rtsp://...`, like a camera) | RTSP: 281 of 281 frames had the same RTP timestamp on both paths; WebRTC on the relay path matched exactly too | Verified |
| MediaMTX re-packetises oversized packets ("RTP packets are too big, remuxing") | Timestamps were still identical | Verified |
| `captureTime` in `requestVideoFrameCallback` | Not provided: MediaMTX does not negotiate the `abs-capture-time` RTP header extension, so Chromium leaves it undefined; capture-time matching is not available over MediaMTX WebRTC | Verified (SDP has no `abs-capture-time`, `captureTime` undefined) |
| NTP time in the RTCP sender reports MediaMTX sends to WebRTC readers | `remote-outbound-rtp.remoteTimestamp` tracked the server's wall clock (3 ms apart on one machine). The MediaMTX docs say frames get the server's current time unless `useAbsoluteTimestamp: true` (then the source's NTP time is kept) | Measured on one host, so the source clock and the server clock could not be told apart: inferred from the docs |
| Publisher's (camera's) original RTP timestamps kept by MediaMTX on its RTSP output | Not observed directly (no capture of the publisher's packets); the relay test shows one MediaMTX hop keeps them, so a camera pulled by MediaMTX should behave the same | Inferred |

So with MediaMTX in between, the exact frame match works on the RTP
timestamp, as long as camtensor and the browser read the **same MediaMTX
path** (or paths relayed from it). Reading the camera directly while the
browser goes through MediaMTX should work too if MediaMTX keeps the camera's
timestamps (inferred above), but reading through MediaMTX is the tested
setup. Capture-time matching needs a WebRTC
server that sends `abs-capture-time`. Transcoding paths (`runOnReady` with
FFmpeg) create new timestamps; use "latest" there.
