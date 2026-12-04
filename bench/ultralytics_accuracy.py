"""Compare camtensor + Ultralytics against Ultralytics on OpenCV-decoded frames.

For each clip, the first ``--frames`` frames go through

* camtensor (``file:`` source, NVDEC/CPU decode, GPU letterbox) and
  ``camtensor.ultralytics.predict_batch`` (boxes mapped to source pixels), and
* OpenCV ``VideoCapture`` + ``model.predict(frame_bgr)`` (Ultralytics' own
  letterbox; boxes in source pixels).

Detections of the same frame are matched greedily by IoU (same class), and
the script reports the matched fraction and the box-corner differences in
source pixels.

    python bench/ultralytics_accuracy.py clip1.mp4 clip2.mp4 --model yolo11n.pt

Needs camtensor, torch, ultralytics and opencv-python; ``file:`` sources need
FFmpeg shared libraries (``CAMTENSOR_FFMPEG_DIR``).
"""

from __future__ import annotations

import argparse
import os
import statistics
from typing import Dict, List, Tuple

import camtensor as ct
import cv2
import numpy as np
import torch
from ultralytics import YOLO

Det = np.ndarray  # [N, 6]: x1, y1, x2, y2, conf, cls


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of boxes a [N, 4] and b [M, 4]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.clip(rb - lt, 0, None).prod(-1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(ref: Det, got: Det, thr: float = 0.5) -> List[Tuple[int, int, float]]:
    """Greedy same-class IoU matching; returns (ref index, got index, IoU)."""
    if len(ref) == 0 or len(got) == 0:
        return []
    m = iou(ref[:, :4], got[:, :4])
    m[ref[:, 5][:, None] != got[:, 5][None, :]] = 0
    pairs = []
    while True:
        i, j = np.unravel_index(np.argmax(m), m.shape)
        if m[i, j] < thr:
            return pairs
        pairs.append((int(i), int(j), float(m[i, j])))
        m[i, :] = 0
        m[:, j] = 0


def camtensor_dets(model, clips: List[str], frames: int, width: int, height: int, dtype: str,
                   conf: float) -> Dict[Tuple[int, int], Det]:
    out: Dict[Tuple[int, int], Det] = {}
    with ct.Engine(device="auto") as eng:
        eng.add_output("det", **ct.ultralytics.output_spec(width, height, dtype=dtype),
                       batch=len(clips), max_wait_ms=50, backpressure="block", queue_depth=8)
        fps = {}
        for k, path in enumerate(clips):
            cap = cv2.VideoCapture(path)
            fps[str(k)] = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cap.release()
            eng.add_stream(str(k), "file:" + os.path.abspath(path), ["det"], realtime=False, loop=False)
        ct.ultralytics.check_output(eng, "det")
        need = {str(k): set(range(frames)) for k in range(len(clips))}
        while any(need.values()):
            batch = eng.recv("det", timeout=30)
            for r in ct.ultralytics.predict_batch(model, batch, conf=conf):
                idx = round(r.item.pts * fps[r.stream_id] / 90000)
                if idx in need[r.stream_id]:
                    need[r.stream_id].discard(idx)
                    out[(int(r.stream_id), idx)] = r.result.boxes.data.cpu().numpy()
    return out


def opencv_dets(model, clips: List[str], frames: int, conf: float, imgsz: int) -> Dict[Tuple[int, int], Det]:
    out: Dict[Tuple[int, int], Det] = {}
    for k, path in enumerate(clips):
        cap = cv2.VideoCapture(path)
        for idx in range(frames):
            ok, img = cap.read()
            if not ok:
                break
            r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
            out[(k, idx)] = r.boxes.data.cpu().numpy()
        cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--frames", type=int, default=50, help="frames per clip")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384, help="384 matches Ultralytics' rect letterbox of 16:9 frames")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f32")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    model = YOLO(args.model)
    ref = opencv_dets(model, args.clips, args.frames, args.conf, max(args.width, args.height))
    got = camtensor_dets(model, args.clips, args.frames, args.width, args.height, args.dtype, args.conf)

    n_ref = n_got = n_match = 0
    diffs: List[float] = []
    conf_d: List[float] = []
    ious: List[float] = []
    for key, r in ref.items():
        g = got.get(key)
        if g is None:
            continue
        pairs = match(r, g)
        n_ref += len(r)
        n_got += len(g)
        n_match += len(pairs)
        for i, j, v in pairs:
            diffs.extend(np.abs(r[i, :4] - g[j, :4]).tolist())
            conf_d.append(float(r[i, 4] - g[j, 4]))
            ious.append(v)
    diffs_sorted = sorted(diffs)

    def p(q: float) -> float:
        return diffs_sorted[min(len(diffs_sorted) - 1, int(q * len(diffs_sorted)))]

    print(f"model {args.model}, camtensor {args.width}x{args.height} {args.dtype}, {len(args.clips)} clips x "
          f"{args.frames} frames ({torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'})")
    print(f"detections: OpenCV+Ultralytics {n_ref}, camtensor {n_got}, matched {n_match} "
          f"({100 * n_match / max(n_ref, 1):.1f}% of reference, {100 * n_match / max(n_got, 1):.1f}% of camtensor)")
    if diffs:
        print(f"box corner |diff| in source pixels: mean {statistics.mean(diffs):.2f}, median {p(0.5):.2f}, "
              f"p95 {p(0.95):.2f}, p99 {p(0.99):.2f}, max {diffs_sorted[-1]:.2f}")
        print(f"matched IoU: mean {statistics.mean(ious):.4f}, min {min(ious):.4f}; "
              f"conf (reference - camtensor) mean {statistics.mean(conf_d):+.4f}, "
              f"mean |diff| {statistics.mean(abs(v) for v in conf_d):.4f}")


if __name__ == "__main__":
    main()
