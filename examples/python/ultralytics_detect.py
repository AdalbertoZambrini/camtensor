"""Ultralytics YOLO on several cameras: zero-copy GPU input, boxes in camera pixels.

    python examples/python/ultralytics_detect.py rtsp://127.0.0.1:8554/cam1 rtsp://127.0.0.1:8554/cam2
    python examples/python/ultralytics_detect.py file:videos/a.mp4 --track --model yolo11n.pt --save out/

camtensor decodes every camera (NVDEC), letterboxes and normalises on the GPU
and batches the cameras together; ``camtensor.ultralytics`` hands each batch to
the model as a torch tensor (no copy, no Ultralytics preprocessing) and maps
the boxes back to each camera's own pixels. With ``--track`` every camera gets
its own ByteTrack tracker. ``--save DIR`` writes an annotated full-resolution
JPEG per camera every few seconds.

Needs: pip install "camtensor[ultralytics]" (Ultralytics is AGPL-3.0; it is an
optional dependency of camtensor).
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import camtensor as ct

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit('Ultralytics is not installed: pip install "camtensor[ultralytics]"')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("urls", nargs="*", default=["rtsp://127.0.0.1:8554/cam1"])
    ap.add_argument("--model", default="yolo11n.pt", help="any Ultralytics detect/segment/pose model")
    ap.add_argument("--size", default="640x384", help="tensor WxH, multiples of 32 (640x384 suits 16:9 cameras)")
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="f16 runs the model in FP16")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--track", action="store_true", help="one ByteTrack tracker per camera")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--save", metavar="DIR", help="write annotated frames (cv2) to DIR")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    width, height = (int(v) for v in args.size.lower().split("x"))
    model = YOLO(args.model)
    eng = ct.Engine(device=args.device)
    eng.add_output(
        "det",
        **ct.ultralytics.output_spec(width, height, dtype=args.dtype),
        batch=len(args.urls),
        max_wait_ms=20,
        keep_frame=bool(args.save),  # full-resolution frames for annotation
    )
    for i, url in enumerate(args.urls, 1):
        eng.add_stream(f"cam{i}", url, ["det"])
    print(f"{len(args.urls)} camera(s) on {eng.device}, tensor {width}x{height} {args.dtype}, model {args.model}")

    run = ct.ultralytics.track if args.track else ct.ultralytics.predict
    counts: collections.Counter = collections.Counter()
    last_save: dict = {}
    start = None  # set on the first result: model warm-up and lazy imports are excluded
    try:
        for r in run(model, eng, "det", conf=args.conf):
            start = start or time.perf_counter()
            counts[r.stream_id] += 1
            boxes = r.result.boxes  # source-camera pixels
            names = [r.result.names[int(c)] for c in boxes.cls.tolist()]
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            if counts[r.stream_id] % 25 == 1:
                first = ", ".join(
                    f"{n}{'' if t is None else f' #{t}'} [{x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f}]"
                    for n, t, (x1, y1, x2, y2) in list(zip(names, ids, boxes.xyxy.tolist()))[:3]
                )
                print(f"{r.stream_id} {r.item.src_width}x{r.item.src_height} pts={r.item.pts}: "
                      f"{len(boxes)} objects, capture->tensor {r.item.latency_ms:.1f} ms; {first}")
            if args.save and time.perf_counter() - last_save.get(r.stream_id, 0.0) > 5.0:
                import cv2

                os.makedirs(args.save, exist_ok=True)
                frame = ct.ultralytics.full_frame(eng, r.item)  # full resolution, BGR
                path = os.path.join(args.save, f"{r.stream_id}.jpg")
                cv2.imwrite(path, r.result.plot(img=frame))  # Ultralytics' own plotting, camera pixels
                last_save[r.stream_id] = time.perf_counter()
            if time.perf_counter() - start > args.seconds:
                break
    finally:
        eng.close()
    wall = time.perf_counter() - (start or time.perf_counter()) or 1e-9
    total = sum(counts.values())
    print(f"{total} images in {wall:.1f} s ({total / wall:.1f} img/s): " +
          ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
