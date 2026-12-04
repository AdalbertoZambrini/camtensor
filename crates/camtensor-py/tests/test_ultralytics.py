"""camtensor.ultralytics / camtensor.supervision (skipped without their deps).

Spec validation needs no extra dependency, coordinate mapping needs torch; the result, tracker
and supervision tests need ultralytics / supervision; the end-to-end test
also needs FFmpeg (a generated clip) and builds YOLO11n from its YAML (random
weights, no download), so it checks plumbing and geometry, not accuracy.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import shutil
import subprocess
import time
from types import SimpleNamespace

import camtensor as ct
import numpy as np
import pytest


def _has(*mods: str) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in mods)


try:
    import torch
except ImportError:  # the torch-free tests still run
    torch = None

needs_torch = pytest.mark.skipif(not _has("torch"), reason="torch not installed")
needs_ultralytics = pytest.mark.skipif(not _has("torch", "ultralytics"), reason="torch/ultralytics not installed")
needs_supervision = pytest.mark.skipif(
    not _has("torch", "ultralytics", "supervision"), reason="torch/ultralytics/supervision not installed"
)

FFMPEG = next(
    (c for c in (os.environ.get("CAMTENSOR_FFMPEG"), r"C:\mediamtx-ffmpeg\ffmpeg\bin\ffmpeg.exe", shutil.which("ffmpeg"))
     if c and os.path.exists(c)),
    None,
)


def letterbox_item(stream_id="cam", src=(1920, 1080), dst=(640, 384)):
    """A duck-typed camtensor Item with a letterbox transform."""
    s = min(dst[0] / src[0], dst[1] / src[1])
    tx, ty = (dst[0] - src[0] * s) / 2, (dst[1] - src[1] * s) / 2
    return SimpleNamespace(stream_id=stream_id, src_width=src[0], src_height=src[1], pts=0, seq=0,
                           transform=(s, 0.0, tx, 0.0, s, ty), valid=True)


# --------------------------------------------------------------------------- geometry


@needs_torch
def test_invert_and_map_boxes():
    from camtensor._interop import invert_affine, map_boxes

    item = letterbox_item()
    inv = invert_affine(item.transform)
    boxes = torch.tensor([[0.0, 12.0, 640.0, 372.0], [100.0, 50.0, 200.0, 150.0], [-5.0, 0.0, 10.0, 10.0]])
    out = map_boxes(boxes, inv, clip_wh=(1920, 1080))
    assert torch.allclose(out[0], torch.tensor([0.0, 0.0, 1920.0, 1080.0]), atol=1e-3)
    assert torch.allclose(out[1], torch.tensor([300.0, 114.0, 600.0, 414.0]), atol=1e-3)
    assert out[2, 0] == 0 and out[2, 1] == 0, "boxes in the padding are clipped to the frame"
    with pytest.raises(ValueError):
        invert_affine((0, 0, 0, 0, 0, 0))


@needs_torch
def test_warp_masks_letterbox():
    from camtensor._interop import warp_masks

    item = letterbox_item(src=(960, 540), dst=(320, 192))  # scale 1/3, 6 px padding top/bottom
    m = torch.zeros((2, 192, 320), dtype=torch.uint8)
    m[0, 6 + 30:6 + 60, 100:200] = 1  # source rows 90..180, cols 300..600
    out = warp_masks(m, item.transform, 960, 540)
    assert out.shape == (2, 540, 960) and out.dtype == torch.uint8
    ys, xs = torch.nonzero(out[0], as_tuple=True)
    assert abs(ys.min().item() - 90) <= 2 and abs(ys.max().item() - 179) <= 2
    assert abs(xs.min().item() - 300) <= 2 and abs(xs.max().item() - 599) <= 2
    assert out[1].sum() == 0


# --------------------------------------------------------------------------- spec


def test_output_spec_and_check_output():
    from camtensor import ultralytics as ctu

    eng = ct.Engine(device="cpu")
    eng.add_output("good", **ctu.output_spec(640, 384, dtype="f32", batch=2))
    eng.add_output("bad", 600, 600, dtype="u8", color="bgr", layout="nhwc", normalize="imagenet")
    ctu.check_output(eng, "good")
    with pytest.raises(ValueError) as e:
        ctu.check_output(eng, "bad")
    msg = str(e.value)
    for part in ("layout", "color", "dtype", "normalize", "width=600", "output_spec"):
        assert part in msg
    with pytest.raises(KeyError):
        ctu.check_output(eng, "nope")
    eng.close()


def test_lazy_submodules():
    assert ct.ultralytics.output_spec()["normalize"] == "unit"
    assert hasattr(ct.supervision, "to_detections")
    with pytest.raises(AttributeError):
        getattr(ct, "not_a_module")  # noqa: B009


# --------------------------------------------------------------------------- results / trackers


def tensor_results(boxes, kpts=None, shape=(384, 640), names=None):
    from ultralytics.engine.results import Results

    return Results(np.zeros((*shape, 3), np.uint8), path="x", names=names or {0: "person", 2: "car"},
                   boxes=torch.tensor(boxes, dtype=torch.float32),
                   keypoints=None if kpts is None else torch.tensor(kpts, dtype=torch.float32))


@needs_ultralytics
def test_to_source_boxes_and_keypoints():
    from camtensor import ultralytics as ctu

    item = letterbox_item()
    r = tensor_results([[100, 50, 200, 150, 0.9, 0]], kpts=[[[150, 100, 0.9], [160, 110, 0.2]]])
    sr = ctu.to_source(r, item)
    res = sr.result
    assert res.orig_shape == (1080, 1920) and res.path == "cam" and sr.stream_id == "cam"
    assert torch.allclose(res.boxes.xyxy[0], torch.tensor([300.0, 114.0, 600.0, 414.0]), atol=1e-3)
    assert res.boxes.conf[0].item() == pytest.approx(0.9) and int(res.boxes.cls[0]) == 0
    kp = res.keypoints.data[0]
    assert torch.allclose(kp[0, :2], torch.tensor([450.0, 264.0]), atol=1e-3)
    assert kp[1, :2].abs().sum() == 0, "invisible keypoints stay at (0, 0)"
    assert res.orig_img.shape == (1080, 1920, 3)


@needs_ultralytics
def test_stream_trackers_are_per_stream():
    from camtensor import ultralytics as ctu

    trackers = ctu.StreamTrackers("bytetrack.yaml")
    a, b = letterbox_item("a"), letterbox_item("b")
    ids = {"a": set(), "b": set()}
    for k in range(12):
        # Same batch slot pattern as a multi-camera batch: a, b, a, b, ...
        ra = trackers.update(tensor_results([[100 + 2 * k, 100, 160 + 2 * k, 200, 0.9, 0]]), a)
        rb = trackers.update(tensor_results([[400 - 2 * k, 50, 470 - 2 * k, 140, 0.9, 2]]), b)
        for sid, r in (("a", ra), ("b", rb)):
            assert len(r.boxes) == 1 and r.boxes.id is not None
            ids[sid].add(int(r.boxes.id[0]))
        assert int(rb.boxes.cls[0]) == 2
    assert len(ids["a"]) == 1 and len(ids["b"]) == 1, "one stable id per camera"
    assert sorted(trackers.streams) == ["a", "b"]
    first = trackers.tracker("a")
    trackers.update(tensor_results([[0, 0, 10, 10, 0.9, 0]]), letterbox_item("a", src=(1280, 720)))
    assert trackers.tracker("a") is not first, "a new transform starts a new tracker"
    trackers.reset("a")
    assert trackers.tracker("a") is None
    with pytest.raises(ValueError):
        ctu.StreamTrackers("botsort.yaml", with_reid=True)  # model: auto needs predictor features


@needs_ultralytics
def test_track_ids_are_unique_across_streams():
    from camtensor import ultralytics as ctu

    trackers = ctu.StreamTrackers("bytetrack.yaml")
    seen = {}

    def step(sid, k, box, src=(1920, 1080)):
        r = trackers.update(tensor_results([[box[0] + 2 * k, box[1], box[2] + 2 * k, box[3], 0.9, 0]]),
                            letterbox_item(sid, src=src))
        if r.boxes.id is None:  # no confirmed track yet
            return
        for t in r.boxes.id.int().tolist():
            assert seen.setdefault(t, sid) == sid, f"track id {t} used by {seen[t]} and {sid}"

    for k in range(4):
        step("a", k, (100, 100, 160, 200))
    # Creating the trackers of more streams must not restart the shared counter.
    for k in range(4):
        step("b", k, (400, 50, 470, 140))
        step("a", 4 + k, (300, 250, 350, 300))  # a new object on "a" after "b" started
        step("c", k, (10, 10, 60, 60))
    trackers.reset("a")
    for k in range(4):
        step("a", k, (500, 200, 560, 300))
    trackers.update(tensor_results([[0, 0, 10, 10, 0.9, 0]]), letterbox_item("b", src=(1280, 720)))
    for k in range(4):
        step("b", k, (200, 200, 260, 260), src=(1280, 720))
    assert len(set(seen.values())) == 3 and len(seen) >= 6, seen


@needs_ultralytics
def test_half_precision_results_keep_ids_and_coordinates(monkeypatch):
    from camtensor import ultralytics as ctu
    from ultralytics.engine.results import Results
    from ultralytics.trackers.basetrack import BaseTrack

    item = letterbox_item(src=(3840, 2160))
    r = Results(np.zeros((384, 640, 3), np.uint8), path="x", names={0: "person"},
                boxes=torch.tensor([[100.3, 50.1, 200.7, 150.9, 0.9, 0]], dtype=torch.float16))
    sr = ctu.to_source(r, item)
    assert sr.result.boxes.data.dtype == torch.float32
    # The next id, 3001, is odd and above 2048: float16 cannot represent it.
    monkeypatch.setattr(ctu, "_TRACK_IDS", itertools.count(3001))  # newer Ultralytics
    monkeypatch.setattr(BaseTrack, "_count", 3000, raising=False)  # older releases
    trackers = ctu.StreamTrackers()
    want = 3001
    for k in range(3):
        r = Results(np.zeros((384, 640, 3), np.uint8), path="x", names={0: "person"},
                    boxes=torch.tensor([[100 + k, 50, 200 + k, 150, 0.9, 0]], dtype=torch.float16))
        t = trackers.update(r, item)
        assert t.boxes.data.dtype == torch.float32
        assert int(t.boxes.id[0]) == want, t.boxes.id
    out = ctu.to_source(t, item)
    assert int(out.result.boxes.id[0]) == want


@needs_supervision
def test_supervision_conversion():
    import supervision as sv
    from camtensor import ultralytics as ctu

    trackers = ctu.StreamTrackers()
    item = letterbox_item()
    r = ctu.to_source(trackers.update(tensor_results([[100, 50, 200, 150, 0.8, 2]]), item), item)
    det = ct.supervision.to_detections(r)
    assert isinstance(det, sv.Detections) and len(det) == 1
    assert np.allclose(det.xyxy[0], [300, 114, 600, 414], atol=1e-3)
    assert det.tracker_id is not None and det.data["class_name"][0] == "car"
    assert det.metadata.get("stream_id") == "cam"
    assert ct.supervision.labels(det)[0].startswith("#")
    scene = np.zeros((1080, 1920, 3), np.uint8)
    img = ct.supervision.annotate(r, scene=scene)
    assert img.shape == scene.shape and img.any() and not scene.any()


# --------------------------------------------------------------------------- end to end


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_full_frame_with_decode_size(tmp_path):
    """full_frame covers the whole camera picture when the stream is scaled
    while decoding (crop regions are in source pixels)."""
    caps = ct.capabilities()
    if not caps["ffmpeg"] or not caps["cuda"]:
        pytest.skip("needs FFmpeg libraries and a CUDA GPU (decode_size scales in NVDEC)")
    from camtensor._interop import full_frame

    clip = tmp_path / "halves.mp4"
    # 1920x1080: left half black, right half white.
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "color=c=black:s=1920x1080:r=25,drawbox=x=960:y=0:w=960:h=1080:color=white:t=fill",
         "-frames:v", "4", "-c:v", "libx264", "-g", "2", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    with ct.Engine(device="cuda:0") as eng:
        eng.add_output("o", 64, 64, dtype="u8", batch=1, max_wait_ms=10, keep_frame=True,
                       backpressure="block")
        eng.add_stream("f", f"file:{clip}", ["o"], realtime=False, loop=False, decoder="nvdec",
                       decode_size="960x540")
        item = eng.recv("o", timeout=30)[0]
        f = item.frame
        assert (f.width, f.height) == (960, 540)
        assert (f.source_width, f.source_height) == (1920, 1080)
        img = full_frame(eng, item)
        assert img.shape == (540, 960, 3) and img.dtype == np.uint8
        left, right = img[:, :460].mean(), img[:, 500:].mean()
        assert left < 30 and right > 220, (left, right)


@needs_ultralytics
@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")
def test_predict_on_file_stream(tmp_path):
    if not ct.capabilities()["ffmpeg"]:
        pytest.skip("camtensor built/run without FFmpeg libraries")
    from camtensor import ultralytics as ctu
    from ultralytics import YOLO

    clip = tmp_path / "clip.mp4"
    subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
         "testsrc2=size=1280x720:rate=25", "-frames:v", "8", "-c:v", "libx264", "-g", "4",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    torch.manual_seed(0)
    model = YOLO("yolo11n.yaml")  # random weights: plumbing and geometry only
    with ct.Engine(device="auto") as eng:
        eng.add_output("det", **ctu.output_spec(320, 192, dtype="f32"), batch=4, max_wait_ms=50,
                       backpressure="block", keep_frame=True)
        eng.add_stream("f", f"file:{clip}", ["det"], realtime=False, loop=False)
        ctu.check_output(eng, "det")
        n, deadline = 0, time.time() + 60
        while n < 8 and time.time() < deadline:
            try:
                batch = eng.recv("det", timeout=0.5)
            except TimeoutError:
                continue
            x = torch.from_dlpack(batch)
            raw = model.predict(x, conf=0.001, verbose=False, device=str(x.device))
            got = ctu.predict_batch(model, batch, eng=eng, frames=n == 0, conf=0.001)
            assert len(got) == batch.valid_count
            for r, ref, item in zip(got, raw, batch.items):
                assert r.stream_id == "f" and r.result.orig_shape == (720, 1280)
                xyxy = r.result.boxes.xyxy.cpu()
                assert len(xyxy) == len(ref.boxes)
                if len(xyxy):
                    exp = torch.tensor(item.boxes_to_source(ref.boxes.xyxy.cpu().tolist()))
                    exp[:, 0::2] = exp[:, 0::2].clamp(0, 1280)
                    exp[:, 1::2] = exp[:, 1::2].clamp(0, 720)
                    assert torch.allclose(xyxy, exp, atol=0.05)
                    assert (xyxy[:, 2] <= 1280).all() and (xyxy[:, 3] <= 720).all()
                if r.frame is not None:
                    assert r.frame.shape == (720, 1280, 3) and r.frame.dtype == np.uint8
                    assert r.result.orig_img is r.frame
            n += batch.valid_count
        assert n == 8
