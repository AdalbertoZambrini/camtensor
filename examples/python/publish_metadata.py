"""Publish detection metadata for a browser overlay.

camtensor reads the camera, your model runs on the batches, and the results
go out on a WebSocket (in-process server, no `camtensor serve` needed) in
normalised camera coordinates with the frame's RTP timestamp and capture
time. examples/web/overlay.html plays the same camera through MediaMTX
(WebRTC) and draws the boxes on the matching frames.

    python examples/python/publish_metadata.py rtsp://127.0.0.1:8554/cam1 --detector motion
    # then open
    # examples/web/overlay.html?whep=http://127.0.0.1:8889/cam1/whep&ws=ws://127.0.0.1:7072/v1/streams/cam1/metadata

Detectors (all CPU, NumPy only):
  synthetic  a box bouncing around the frame (tests the plumbing)
  motion     frame differencing: boxes around moving regions
Plug your own model in `detect()`: return boxes in tensor pixels.
"""

import argparse
import math
import os
import time

import numpy as np

import camtensor as ct

SIZE = 320  # model input (tensor) size


def synthetic(t, track=1):
    """A box moving on a Lissajous curve, in tensor pixels (xyxy)."""
    cx = SIZE * (0.5 + 0.35 * math.sin(t * 0.9))
    cy = SIZE * (0.5 + 0.25 * math.sin(t * 1.3))
    w, h = SIZE * 0.18, SIZE * 0.3
    return [{"box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], "score": 0.99,
             "class": "demo", "track_id": track, "keypoints": [[cx, cy - h / 2 + 8, 1.0]]}]


class Motion:
    """Frame differencing on a coarse grid; connected active cells -> boxes."""

    def __init__(self, cell=16, threshold=18, min_cells=3):
        self.prev = {}
        self.cell, self.threshold, self.min_cells = cell, threshold, min_cells

    def __call__(self, stream, gray):
        prev = self.prev.get(stream)
        self.prev[stream] = gray
        if prev is None:
            return []
        diff = np.abs(gray.astype(np.int16) - prev.astype(np.int16))
        c = self.cell
        gh, gw = gray.shape[0] // c, gray.shape[1] // c
        active = diff[: gh * c, : gw * c].reshape(gh, c, gw, c).mean(axis=(1, 3)) > self.threshold
        seen = np.zeros_like(active)
        boxes = []
        for y in range(gh):
            for x in range(gw):
                if not active[y, x] or seen[y, x]:
                    continue
                stack, cells = [(y, x)], []
                seen[y, x] = True
                while stack:
                    cy, cx = stack.pop()
                    cells.append((cy, cx))
                    for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                        if 0 <= ny < gh and 0 <= nx < gw and active[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
                if len(cells) >= self.min_cells:
                    ys, xs = zip(*cells)
                    boxes.append({"box": [min(xs) * c, min(ys) * c, (max(xs) + 1) * c, (max(ys) + 1) * c],
                                  "score": min(1.0, len(cells) / 20), "class": "motion"})
        return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urls", nargs="+", help="rtsp://..., file:..., device:...")
    ap.add_argument("--detector", choices=["synthetic", "motion"], default="synthetic")
    ap.add_argument("--listen", default="127.0.0.1:7072", help="metadata WebSocket address")
    ap.add_argument("--token-file", help="require this bearer token on the WebSocket")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    token = open(args.token_file).read().strip() if args.token_file else os.environ.get("CAMTENSOR_TOKEN")
    eng = ct.Engine(device=args.device)
    # Grayscale u8 on the CPU is all the toy detectors need; a real model
    # would use e.g. 640x640 f16 RGB on the GPU and torch.from_dlpack(batch).
    eng.add_output("det", SIZE, SIZE, dtype="u8", color="gray", layout="nhwc",
                   normalize="none", device="cpu", max_fps=25)
    for i, url in enumerate(args.urls):
        sid = url.rstrip("/").split("/")[-1].split(":")[-1] or f"cam{i}"
        eng.add_stream(sid, url, ["det"])
        print(f"stream {sid}: {url}")
    addr = eng.serve_metadata(args.listen, token=token)
    print(f"metadata on ws://{addr}/v1/metadata (per stream: /v1/streams/<id>/metadata)")

    motion = Motion()
    t0 = time.monotonic()
    sent = 0
    for batch in eng.batches("det"):
        images = batch.numpy()  # [N, SIZE, SIZE, 1] uint8
        for i, item in enumerate(batch.items):
            if not item.valid:
                continue
            if args.detector == "synthetic":
                objects = synthetic(time.monotonic() - t0)
            else:
                objects = motion(item.stream_id, images[i, :, :, 0])
            # Boxes are in tensor pixels: camtensor maps them back to the
            # camera frame (letterbox included) and stamps RTP/capture time.
            eng.publish(item, objects, extra={"detector": args.detector})
            sent += 1
        if sent and sent % 250 == 0:
            st = eng.stats()["metadata"]
            print(f"published {st['published']} messages, {st['subscribers']} subscribers, {st['dropped']} dropped")


if __name__ == "__main__":
    main()
