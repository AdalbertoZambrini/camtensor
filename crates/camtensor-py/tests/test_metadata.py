"""Metadata channel: Engine.publish (dicts, arrays, supervision-like
objects), subscribe_metadata and the in-process WebSocket server."""

import base64
import json
import os
import socket
import struct

import numpy as np
import pytest

import camtensor as ct

TOKEN = "python-test-token-0123"


def frame_meta(stream="cam1", seq=5):
    # 1920x1080 letterboxed into 640x640: scale 1/3, 140 px bars on top/bottom.
    s = 1.0 / 3.0
    return {
        "stream_id": stream,
        "seq": seq,
        "pts": 90000,
        "keyframe": False,
        "src_width": 1920,
        "src_height": 1080,
        "transform": [s, 0.0, 0.0, 0.0, s, 140.0],
        "capture_time_ns": 1_700_000_000_000_000_000,
        "rtp_timestamp": 3_000_000_000,
        "recv_time_ns": 1,
        "ready_time_ns": 2,
        "dropped_since_last": 0,
    }


@pytest.fixture()
def eng():
    e = ct.Engine({"device": "cpu"})
    yield e
    e.close()


def approx(box, want):
    assert box == pytest.approx(want, abs=1e-4), box


def test_publish_dicts(eng):
    sub = eng.subscribe_metadata()
    eng.publish(
        frame_meta(),
        [
            {
                "box": [160, 140, 480, 500],
                "score": 0.9,
                "class": "person",
                "track_id": 7,
                "keypoints": [[320, 320, 0.8]],
                "attributes": {"helmet": True},
                "color": "red",
            }
        ],
        extra={"model": "test"},
    )
    m = sub.recv(timeout=2)
    assert m["v"] == 1 and m["type"] == "objects"
    assert (m["stream"], m["seq"], m["rtp_timestamp"]) == ("cam1", 5, 3_000_000_000)
    assert m["capture_time"] == "2023-11-14T22:13:20.000Z"
    o = m["objects"][0]
    approx(o["box"], [0.25, 0.0, 0.5, 1.0])
    approx(o["keypoints"][0], [0.5, 0.5, 0.8])
    assert o["class"] == "person" and o["track_id"] == 7
    assert o["attributes"] == {"helmet": True, "color": "red"}
    assert m["extra"] == {"model": "test"}
    assert sub.lost == 0


def test_publish_arrays_and_formats(eng):
    sub = eng.subscribe_metadata(["cam1"])
    # YOLO-style rows: x1, y1, x2, y2, score, class_id, track_id.
    rows = np.array([[160, 140, 480, 500, 0.5, 2, 11], [0, 140, 64, 176, 0.25, 0, -1]], np.float32)
    eng.publish(frame_meta(), rows)
    m = sub.recv(timeout=2)
    assert [o["class_id"] for o in m["objects"]] == [2, 0]
    assert m["objects"][0]["track_id"] == 11
    approx(m["objects"][1]["box"], [0.0, 0.0, 0.1, 0.1])
    # Keyword arrays, xywh in source pixels, labels.
    eng.publish(
        frame_meta(),
        boxes=np.array([[960, 540, 480, 270]]),
        scores=[0.75],
        labels=["car"],
        coords="source",
        box_format="xywh",
    )
    m = sub.recv(timeout=2)
    approx(m["objects"][0]["box"], [0.5, 0.5, 0.25, 0.25])
    assert m["objects"][0]["class"] == "car"
    # Other streams are filtered out.
    eng.publish(frame_meta("cam2"), [])
    eng.publish(frame_meta("cam1", 9), [], coords="normalized")
    assert sub.recv(timeout=2)["seq"] == 9
    # Infinite or huge timeouts wait forever instead of panicking; NaN is an error.
    eng.publish(frame_meta("cam1", 10), [])
    assert sub.recv(timeout=float("inf"))["seq"] == 10
    eng.publish(frame_meta("cam1", 11), [])
    assert sub.recv(timeout=1e300)["seq"] == 11
    with pytest.raises(ValueError):
        sub.recv(timeout=float("nan"))
    with pytest.raises(ValueError):
        eng.recv("any", timeout=float("nan"))
    for s in (float("inf"), 1e300, -1.0):
        with pytest.raises(KeyError):
            eng.force_active("missing", s)
    with pytest.raises(ValueError):
        eng.force_active("missing", float("nan"))
    with pytest.raises(ValueError):
        eng.publish(frame_meta(), boxes=[[0, 0, 1]])
    with pytest.raises(ValueError):
        eng.publish(frame_meta(), boxes=[[0, 0, 1, 1]], scores=[0.1, 0.2])
    with pytest.raises(ValueError):
        eng.publish(frame_meta(), [{"score": 1.0}])
    with pytest.raises(ValueError):
        eng.publish(frame_meta(), [], coords="pixels")


class FakeDetections:
    """Duck-typed supervision.Detections."""

    def __init__(self):
        self.xyxy = np.array([[160.0, 140.0, 480.0, 500.0]])
        self.confidence = np.array([0.8])
        self.class_id = np.array([0])
        self.tracker_id = None
        self.data = {"class_name": np.array(["person"])}


def test_publish_supervision_like(eng):
    sub = eng.subscribe_metadata()
    eng.publish(frame_meta(), FakeDetections())
    o = sub.recv(timeout=2)["objects"][0]
    approx(o["box"], [0.25, 0.0, 0.5, 1.0])
    assert o["class"] == "person" and o["class_id"] == 0 and "track_id" not in o
    assert o["score"] == pytest.approx(0.8)


class FakeBoxes:
    """Duck-typed Ultralytics Boxes after tracking: data rows are
    x1 y1 x2 y2 id conf cls (a different order from publish's array rows)."""

    is_track = True

    def __init__(self):
        self.data = np.array([[160.0, 140.0, 480.0, 500.0, 4242.0, 0.8, 2.0]], np.float32)
        self.xyxy = self.data[:, :4]
        self.id = self.data[:, 4]
        self.conf = self.data[:, 5]
        self.cls = self.data[:, 6]


class FakeResults:
    def __init__(self):
        self.boxes = FakeBoxes()
        self.names = {0: "person", 2: "car"}


def test_publish_ultralytics_boxes_and_results(eng):
    sub = eng.subscribe_metadata()
    eng.publish(frame_meta(), FakeBoxes())
    o = sub.recv(timeout=2)["objects"][0]
    approx(o["box"], [0.25, 0.0, 0.5, 1.0])
    assert (o["track_id"], o["class_id"]) == (4242, 2)
    assert o["score"] == pytest.approx(0.8)
    eng.publish(frame_meta(), FakeResults())
    o = sub.recv(timeout=2)["objects"][0]
    assert (o["track_id"], o["class_id"], o["class"]) == (4242, 2, "car")
    # Untracked boxes have no ids.
    b = FakeBoxes()
    b.id = None
    eng.publish(frame_meta(), b)
    assert "track_id" not in sub.recv(timeout=2)["objects"][0]


def test_publish_rejects_unsafe_stream_ids(eng):
    for bad in ("a+b", "a#", "a b", "a\x00b"):
        with pytest.raises(ValueError):
            eng.publish(frame_meta(bad), [])


def ws_connect(port, path, headers=()):
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    key = base64.b64encode(os.urandom(16)).decode()
    req = (
        f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
        f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
        + "".join(f"{h}\r\n" for h in headers)
        + "\r\n"
    )
    s.sendall(req.encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = s.recv(1)
        if not chunk:
            break
        head += chunk
    status = int(head.split()[1])
    return s, status


def ws_recv_text(s):
    def exact(n):
        b = b""
        while len(b) < n:
            c = s.recv(n - len(b))
            assert c, "connection closed"
            b += c
        return b

    while True:
        b0, b1 = exact(2)
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", exact(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", exact(8))[0]
        payload = exact(n)
        if b0 & 0x0F == 1:
            return json.loads(payload)


def test_websocket_server(eng):
    addr = eng.serve_metadata("127.0.0.1:0", token=TOKEN)
    port = int(addr.rsplit(":", 1)[1])
    _, status = ws_connect(port, "/v1/metadata")
    assert status == 401
    s, status = ws_connect(port, "/v1/streams/cam1/metadata", [f"Authorization: Bearer {TOKEN}"])
    assert status == 101
    s2, status = ws_connect(port, f"/v1/metadata?access_token={TOKEN}")
    assert status == 101
    import time

    time.sleep(0.1)
    eng.publish(frame_meta("cam2"), [])
    eng.publish(frame_meta("cam1"), [{"box": [0, 140, 640, 500], "class": "x"}])
    m = ws_recv_text(s)
    assert m["stream"] == "cam1"
    approx(m["objects"][0]["box"], [0.0, 0.0, 1.0, 1.0])
    assert ws_recv_text(s2)["stream"] == "cam2"
    s.close()
    s2.close()
    assert eng.stats()["metadata"]["published"] == 2


def test_websocket_exposure(eng):
    with pytest.raises(ValueError, match="without a token"):
        eng.serve_metadata("0.0.0.0:0")
    with pytest.raises(ValueError):
        eng.serve_metadata("127.0.0.1:0", token="short")
