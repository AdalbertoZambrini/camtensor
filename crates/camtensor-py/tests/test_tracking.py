"""Tracker and publishing of track ids."""

import os
import shutil
import subprocess
import time

import numpy as np
import pytest

import camtensor as ct


def tool(env, default, name):
    for cand in (os.environ.get(env), default, shutil.which(name)):
        if cand and os.path.exists(cand):
            return cand
    return None


FFMPEG = tool("CAMTENSOR_FFMPEG", r"C:\mediamtx-ffmpeg\ffmpeg\bin\ffmpeg.exe", "ffmpeg")


def meta(seq, stream="cam1"):
    # 1920x1080 letterboxed into 640x640: scale 1/3, 140 px bars.
    s = 1.0 / 3.0
    return {
        "stream_id": stream, "seq": seq, "pts": seq * 3000, "keyframe": False,
        "src_width": 1920, "src_height": 1080, "transform": [s, 0.0, 0.0, 0.0, s, 140.0],
        "capture_time_ns": None, "recv_time_ns": 1, "ready_time_ns": 2, "dropped_since_last": 0,
    }


@pytest.fixture()
def eng():
    e = ct.Engine({"device": "cpu"})
    yield e
    e.close()


def test_ids_are_stable_and_in_source_pixels(eng):
    tracker = ct.Tracker(eng, name="people")
    ids = []
    for f in range(20):
        x = 100 + 3 * f
        boxes = np.array([[x, 200, x + 40, 300], [400, 300, 440, 380]], dtype=np.float32)
        r = tracker.update(meta(f), boxes, np.array([0.9, 0.8]), classes=[0, 0])
        assert isinstance(r, ct.TrackResult)
        if f == 0:
            assert r.track_ids == [None, None] and len(r) == 0
            assert {t.state for t in r.tracks} == {"tentative"}
        else:
            ids.append(tuple(r.track_ids))
    assert len(set(ids)) == 1 and None not in ids[0] and ids[0][0] != ids[0][1]
    t = r.confirmed[0]
    # Tensor pixels -> source pixels (x3, minus the letterbox bar).
    assert t.box == pytest.approx([3 * (100 + 57), 3 * 60, 3 * (140 + 57), 3 * 160], abs=3.0)
    assert t.velocity[0] == pytest.approx(3 * 90, rel=0.1)  # 3 px per frame at 30 fps, x3
    assert t.class_id == 0 and t.hits == 20 and t.state == "confirmed"
    assert t.to_dict()["id"] == t.id
    stats = eng.stats()["trackers"]["people"]
    assert stats["tracks_total"] == 2 and stats["detections_total"] == 40
    assert "camtensor_tracker_tracks_active" in eng.prometheus()
    # The objects disappear: lost, then ended after max_lost (1 s).
    ended = []
    for f in range(20, 60):
        ended += tracker.update(meta(f), np.zeros((0, 4))).ended
    assert sorted(ended) == sorted(ids[0])
    assert tracker.active == 0


def test_publish_track_result(eng):
    sub = eng.subscribe_metadata()
    tracker = ct.Tracker(min_hits=1)
    r = tracker.update(meta(1), [[160, 140, 480, 500, 0.9]], keypoints=[[[200, 200], [300, 200], [250, 250], [210, 300], [290, 300]]], classes=[2])
    assert r.track_ids[0] is not None
    eng.publish(meta(1), r, labels={2: "car"})
    m = sub.recv(timeout=2)
    o = m["objects"][0]
    assert o["track_id"] == r.track_ids[0] and o["class"] == "car" and o["class_id"] == 2
    assert o["box"] == pytest.approx([0.25, 0.0, 0.5, 1.0], abs=1e-3)
    assert len(o["keypoints"]) == 5
    # Or with the ids as an array next to the detector's boxes.
    eng.publish(meta(1), boxes=[[160, 140, 480, 500]], track_ids=r.track_ids)
    assert sub.recv(timeout=2)["objects"][0]["track_id"] == r.track_ids[0]
    assert r.objects()[0]["track_id"] == r.track_ids[0]


def test_options_and_errors(eng):
    with pytest.raises(ValueError):
        ct.Tracker(low_thresh=0.9, high_thresh=0.5)
    with pytest.raises(TypeError):
        ct.Tracker(eng, unknown_option=True)
    t = ct.Tracker(eng, matching="greedy", config={"max_time_gap": 3.0})
    cfg = t.config()
    assert cfg["matching"] == "greedy" and cfg["max_time_gap"] == 3.0
    with pytest.raises(ValueError):
        t.update(meta(0), [[0, 0, 10, 10]], [0.9, 0.8])  # length mismatch
    with pytest.raises(ValueError):
        t.update(42, [])
    # Tracking never needs the frame: a meta dict is enough.
    r = t.update(meta(1), [[100, 100, 300, 300]], [0.9],
                 keypoints=[[150, 150, 250, 150, 200, 200, 160, 250, 240, 250]])
    assert len(r.tracks) == 1
    # Clock going backwards resets the stream.
    t2 = ct.Tracker(min_hits=1)
    t2.update(meta(10), [[0, 0, 50, 50]], [0.9])
    assert t2.update(meta(1), [[0, 0, 50, 50]], [0.9]).reset


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_tracking_a_stream(tmp_path, device):
    """Batches from a real stream: one object, one track, ids in the metadata."""
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=640x480:rate=25", "-frames:v", "30", "-c:v", "libx264", "-g", "10",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    with ct.Engine(device=device) as eng:
        eng.add_output("o", 320, 320, dtype="f32", backpressure="block", batch=4, max_wait_ms=50)
        eng.add_stream("f", f"file:{clip}", ["o"], realtime=False, loop=False)
        tracker = ct.Tracker(eng, name="det")
        n, ids, deadline = 0, set(), time.time() + 30
        while n < 30 and time.time() < deadline:
            try:
                b = eng.recv("o", timeout=0.5)
            except TimeoutError:
                continue
            n += b.valid_count
            boxes = [np.array([[120, 100, 200, 260]] if it.valid else np.zeros((0, 4))) for it in b.items]
            scores = [[0.9] if it.valid else [] for it in b.items]
            classes = [[2] if it.valid else [] for it in b.items]
            for r in tracker.update(b, boxes, scores, classes=classes):
                ids.update(i for i in r.track_ids if i is not None)
        assert n == 30
        assert len(ids) == 1 and tracker.flush() == list(ids)
        st = tracker.stats()
        assert st["detections_total"] == 30 and st["tracks_total"] == 1
        assert eng.stats()["trackers"]["det"]["tracks_total"] == 1
