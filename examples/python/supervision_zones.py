"""Count people inside a polygon zone, per camera, with supervision.

    python examples/python/supervision_zones.py rtsp://127.0.0.1:8554/cam1 rtsp://127.0.0.1:8554/cam2
    python examples/python/supervision_zones.py file:a.mp4 file:b.mp4 --zone 0.1,0.5,0.9,0.5,0.9,1,0.1,1 --save out/

Every camera gets its own ``sv.PolygonZone`` in that camera's pixels (``--zone``
takes normalised x,y pairs, scaled to each camera's resolution) and its own
ByteTrack tracker. Detections come back from ``camtensor.ultralytics.track``
already in camera pixels, so the zone test needs no knowledge of the model
input size or letterbox. The script prints, per camera, how many people are in
the zone now and how many distinct tracks have entered it; ``--save DIR``
writes annotated full-resolution frames (zone, boxes, labels) every few seconds.

Needs: pip install "camtensor[ultralytics,supervision]"
(Ultralytics is AGPL-3.0, supervision MIT; both are optional for camtensor).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Set

import camtensor as ct
import numpy as np

try:
    import supervision as sv
    from ultralytics import YOLO
except ImportError:
    sys.exit('needs: pip install "camtensor[ultralytics,supervision]"')

PERSON = 0  # COCO class id


def parse_zone(text: str) -> np.ndarray:
    v = [float(x) for x in text.split(",")]
    if len(v) < 6 or len(v) % 2:
        raise argparse.ArgumentTypeError("--zone needs at least three x,y pairs")
    return np.array(v, dtype=np.float64).reshape(-1, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("urls", nargs="*", default=["rtsp://127.0.0.1:8554/cam1"])
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--zone", type=parse_zone, default=parse_zone("0.05,0.45,0.95,0.45,0.95,0.98,0.05,0.98"),
                    help="normalised polygon x1,y1,x2,y2,... (default: lower half of the image)")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--save", metavar="DIR", help="write annotated frames to DIR every 5 s")
    args = ap.parse_args()

    model = YOLO(args.model)
    eng = ct.Engine(device="auto")
    eng.add_output("det", **ct.ultralytics.output_spec(640, 384), batch=len(args.urls), max_wait_ms=20,
                   keep_frame=bool(args.save))
    for i, url in enumerate(args.urls, 1):
        eng.add_stream(f"cam{i}", url, ["det"])

    zones: Dict[str, sv.PolygonZone] = {}
    entered: Dict[str, Set[int]] = {}
    last_print: Dict[str, float] = {}
    box_ann = label_ann = None
    start = time.perf_counter()
    try:
        for r in ct.ultralytics.track(model, eng, "det", conf=args.conf, classes=[PERSON]):
            sid = r.stream_id
            if sid not in zones:  # the camera's resolution is known from its first frame
                wh = np.array([r.item.src_width, r.item.src_height])
                polygon = (args.zone * wh).round().astype(int)
                zones[sid] = sv.PolygonZone(polygon=polygon, triggering_anchors=(sv.Position.BOTTOM_CENTER,))
                entered[sid] = set()
                print(f"{sid}: {wh[0]}x{wh[1]}, zone {polygon.tolist()}")
            det = ct.supervision.to_detections(r)  # camera pixels, tracker ids, class names
            inside = zones[sid].trigger(det)
            if det.tracker_id is not None:
                entered[sid].update(int(t) for t in det.tracker_id[inside])
            now = time.perf_counter()
            if now - last_print.get(sid, 0.0) >= 2.0:
                print(f"{sid}: {int(inside.sum())} in zone now, {len(entered[sid])} entered, "
                      f"{len(det)} people in view")
                if args.save:
                    frame = ct.supervision.frame(eng, r)  # full-resolution BGR
                    frame = sv.PolygonZoneAnnotator(zone=zones[sid], color=sv.Color.RED, thickness=4).annotate(frame)
                    box_ann = box_ann or sv.BoxAnnotator(thickness=3)
                    label_ann = label_ann or sv.LabelAnnotator(text_scale=0.8)
                    img = ct.supervision.annotate(r, scene=frame, annotators=[box_ann, label_ann], detections=det)
                    os.makedirs(args.save, exist_ok=True)
                    import cv2

                    cv2.imwrite(os.path.join(args.save, f"{sid}.jpg"), img)
                last_print[sid] = now
            if now - start > args.seconds:
                break
    finally:
        eng.close()
    summary: List[str] = [f"{sid}: {len(ids)} people entered" for sid, ids in sorted(entered.items())]
    print("\n".join(summary))


if __name__ == "__main__":
    main()
