"""Renders the README demo: 16 cameras through camtensor into YOLOX-s, as a video.

    python scripts/demo/camera_wall.py --clips DIR --model yolox_s.onnx --out wall.mp4

* camtensor decodes 16 × 1080p H.264 clips (scripts/demo/make_clips.py) on
  NVDEC, with the motion gate on, and delivers 640×640 BGR float batches
  letterboxed the way YOLOX expects (top-left, pad 114, no normalisation).
* Each image goes to YOLOX-s (ONNX Runtime CUDA) straight from camtensor's
  GPU buffer through IOBinding; the tile shown is that same tensor.
* The panel shows live engine statistics. The CPU comparison is the measured
  benchmark from docs/benchmarks.md, not this process (which also renders).

Needs: camtensor, torch (CUDA), onnxruntime-gpu, pillow, and ffmpeg on PATH or
--ffmpeg. YOLOX-s: https://github.com/Megvii-BaseDetection/YOLOX (Apache-2.0).
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

import camtensor as ct

W, H = 1280, 720
TILE_W, TILE_H, GAP = 224, 126, 6
GRID_X, GRID_Y = 16, 70
PANEL_X = GRID_X + 4 * TILE_W + 3 * GAP + 24
FPS = 15

BG = (13, 17, 23)
CARD = (22, 27, 34)
LINE = (48, 54, 61)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
GREEN = (63, 185, 80)
AMBER = (210, 153, 34)
BLUE = (88, 166, 255)
ORANGE = (240, 136, 62)
RED = (248, 81, 73)

PERSON, VEHICLES = 0, {1, 2, 3, 5, 7}  # COCO: person; bicycle, car, motorcycle, bus, truck


def fonts(font_dir: Path):
    def f(name, size):
        try:
            return ImageFont.truetype(str(font_dir / name), size)
        except OSError:
            return ImageFont.load_default(size)

    return {
        "title": f("segoeuib.ttf", 26),
        "sub": f("segoeui.ttf", 15),
        "h": f("segoeuib.ttf", 13),
        "body": f("segoeui.ttf", 14),
        "num": f("segoeuib.ttf", 22),
        "small": f("segoeui.ttf", 11),
        "badge": f("segoeuib.ttf", 10),
        "big": f("segoeuib.ttf", 40),
        "mono": f("consola.ttf", 18),
    }


class Detector:
    """YOLOX-s on ONNX Runtime CUDA, input bound to camtensor's buffer."""

    def __init__(self, model: Path):
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        self.sess = ort.InferenceSession(
            str(model), providers=[("CUDAExecutionProvider", {"device_id": 0})]
        )
        assert self.sess.get_providers()[0] == "CUDAExecutionProvider", "ONNX Runtime fell back to CPU"
        self.out = torch.empty((1, 8400, 85), device="cuda:0")
        grids, strides = [], []
        for s in (8, 16, 32):
            n = 640 // s
            yv, xv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            grids.append(torch.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(torch.full((n * n, 1), s))
        self.grid = torch.cat(grids).float().cuda()
        self.stride = torch.cat(strides).float().cuda()

    def __call__(self, image: torch.Tensor, conf=0.45):
        io = self.sess.io_binding()
        io.bind_input("images", "cuda", 0, np.float32, [1, 3, 640, 640], image.data_ptr())
        io.bind_output("output", "cuda", 0, np.float32, [1, 8400, 85], self.out.data_ptr())
        self.sess.run_with_iobinding(io)
        p = self.out[0]
        xy = (p[:, :2] + self.grid) * self.stride
        wh = torch.exp(p[:, 2:4]) * self.stride
        score, cls = (p[:, 4:5] * p[:, 5:]).max(1)
        keep = score > conf
        boxes = torch.cat((xy - wh / 2, xy + wh / 2), 1)[keep].cpu().numpy()
        return nms(boxes, score[keep].cpu().numpy(), cls[keep].cpu().numpy())


def nms(boxes, scores, classes, iou=0.45):
    order = scores.argsort()[::-1]
    out = []
    while order.size:
        i = order[0]
        out.append((boxes[i], int(classes[i])))
        if order.size == 1:
            break
        b = boxes[order[1:]]
        x1 = np.maximum(boxes[i, 0], b[:, 0])
        y1 = np.maximum(boxes[i, 1], b[:, 1])
        x2 = np.minimum(boxes[i, 2], b[:, 2])
        y2 = np.minimum(boxes[i, 3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])  # noqa: E731
        order = order[1:][inter / (area(boxes[i]) + area(b) - inter + 1e-6) < iou]
    return [(b, c) for b, c in out if c == PERSON or c in VEHICLES]


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.tiles: dict[str, tuple[Image.Image, list, float]] = {}
        self.latency = deque(maxlen=400)
        self.detected = deque()  # timestamps of images sent to the detector
        self.stop = False


def consume(eng, det: Detector, st: State):
    while not st.stop:
        try:
            batch = eng.recv("detector", timeout=0.2)
        except TimeoutError:
            continue
        x = torch.from_dlpack(batch)  # [N, 3, 640, 640] float32 BGR 0..255 on cuda:0
        for i, item in enumerate(batch.items):
            if not item.valid:
                continue
            found = det(x[i])
            scale = item.transform[0]
            cw, ch = round(item.src_width * scale), round(item.src_height * scale)
            tile = x[i : i + 1, [2, 1, 0], :ch, :cw]  # BGR -> RGB, drop the letterbox pad
            tile = F.interpolate(tile, (TILE_H, TILE_W), mode="bilinear", antialias=True)
            tile = tile[0].clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
            k = TILE_W / cw
            boxes = [((b * k).tolist(), c) for b, c in found]
            now = time.monotonic()
            with st.lock:
                st.tiles[item.stream_id] = (Image.fromarray(tile), boxes, now)
                st.latency.append(item.latency_ms)
                st.detected.append(now)


def bar(d, x, y, w, frac, color):
    d.rounded_rectangle((x, y, x + w, y + 10), 5, fill=LINE)
    d.rounded_rectangle((x, y, x + max(10, int(w * frac)), y + 10), 5, fill=color)


def snapshot(st: State):
    """Cheap copy of what a frame shows (tiles are immutable images)."""
    with st.lock:
        now = time.monotonic()
        while st.detected and now - st.detected[0] > 1.0:
            st.detected.popleft()
        return dict(st.tiles), list(st.latency), len(st.detected)


def render(fnt, snap, stats, history, t_rel, total, n_streams):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((GRID_X, 14), "camtensor", font=fnt["title"], fill=TEXT)
    d.text(
        (GRID_X + 142, 22),
        f"{n_streams} cameras · 1080p H.264 → NVDEC → fused preprocessing → batched GPU tensors → YOLOX-s",
        font=fnt["sub"],
        fill=MUTED,
    )

    streams = {s["id"]: s for s in stats["streams"]}
    tiles, lat, det_rate = snap

    for idx, sid in enumerate(sorted(streams)):
        r, c = divmod(idx, 4)
        x = GRID_X + c * (TILE_W + GAP)
        y = GRID_Y + r * (TILE_H + GAP)
        d.rectangle((x, y, x + TILE_W - 1, y + TILE_H - 1), fill=CARD)
        if sid in tiles:
            tile, boxes, _ = tiles[sid]
            img.paste(tile, (x, y))
            for (x1, y1, x2, y2), cls in boxes:
                col = ORANGE if cls == PERSON else BLUE
                d.rectangle((x + x1, y + y1, x + x2, y + y2), outline=col, width=2)
        gate = streams[sid]["gate"]
        col = {"active": GREEN, "warmup": AMBER}.get(gate, MUTED)
        label = f"{sid}  {gate.upper()}"
        tw = d.textlength(label, font=fnt["badge"]) + 22
        d.rounded_rectangle((x + 5, y + 5, x + 5 + tw, y + 21), 4, fill=(0, 0, 0))
        d.ellipse((x + 11, y + 10, x + 17, y + 16), fill=col)
        d.text((x + 22, y + 6), label, font=fnt["badge"], fill=TEXT)
        if gate == "active":
            d.rectangle((x, y, x + TILE_W - 1, y + TILE_H - 1), outline=GREEN, width=2)

    # Activity chart under the grid: received vs decoded frames per second.
    cy = GRID_Y + 4 * TILE_H + 3 * GAP + 12
    cw_, ch_ = 4 * TILE_W + 3 * GAP, H - (GRID_Y + 4 * TILE_H + 3 * GAP + 12) - 22 - 14
    d.text((GRID_X, cy), "Frames per second, all cameras", font=fnt["h"], fill=TEXT)
    d.text((GRID_X + 250, cy + 1), "■ received", font=fnt["small"], fill=MUTED)
    d.text((GRID_X + 330, cy + 1), "■ decoded (motion gate)", font=fnt["small"], fill=GREEN)
    top = cy + 22
    d.rectangle((GRID_X, top, GRID_X + cw_, top + ch_), fill=CARD)
    if len(history) > 1:
        ymax = max(max(h[0] for h in history), 1) * 1.15
        step = cw_ / max(total * FPS - 1, 1)
        pts_r = [(GRID_X + i * step, top + ch_ - h[0] / ymax * ch_) for i, h in enumerate(history)]
        pts_d = [(GRID_X + i * step, top + ch_ - h[1] / ymax * ch_) for i, h in enumerate(history)]
        d.polygon(pts_d + [(pts_d[-1][0], top + ch_), (GRID_X, top + ch_)], fill=(30, 70, 40))
        d.line(pts_d, fill=GREEN, width=2)
        d.line(pts_r, fill=MUTED, width=2)

    # Right panel: live numbers.
    px, pw = PANEL_X, W - PANEL_X - 16
    d.text((px, GRID_Y - 2), "LIVE", font=fnt["h"], fill=MUTED)
    rows = []
    connected = sum(s["connected"] for s in stats["streams"])
    recv = sum(s["input_fps"] for s in stats["streams"])
    dec = sum(s["decode_fps"] for s in stats["streams"])
    active = sum(s["gate"] == "active" for s in stats["streams"])
    pk = sum(s["packets"] for s in stats["streams"])
    sk = sum(s["skipped_packets"] for s in stats["streams"])
    rows.append(("Cameras streaming", f"{connected}/{n_streams}"))
    rows.append(("Frames received", f"{recv:.0f} /s"))
    rows.append(("Frames decoded", f"{dec:.0f} /s"))
    rows.append(("Cameras with motion", f"{active}/{n_streams}"))
    rows.append(("Never decoded (gate)", f"{100 * sk / max(pk, 1):.0f}%"))
    rows.append(("Images to YOLOX", f"{det_rate} /s"))
    p50 = statistics.median(lat) if lat else 0.0
    rows.append(("Packet → tensor (p50)", f"{p50:.1f} ms"))
    y = GRID_Y + 20
    for k, v in rows:
        d.rounded_rectangle((px, y, px + pw, y + 40), 6, fill=CARD)
        d.text((px + 12, y + 11), k, font=fnt["body"], fill=MUTED)
        vw = d.textlength(v, font=fnt["num"])
        d.text((px + pw - 12 - vw, y + 6), v, font=fnt["num"], fill=TEXT)
        y += 46

    y += 10
    d.text((px, y), "BENCHMARK · 16 × 1080p25 H.264", font=fnt["h"], fill=MUTED)
    y += 22
    d.rounded_rectangle((px, y, px + pw, y + 150), 6, fill=CARD)
    yy = y + 12
    for name, val, img_s, col in (
        ("OpenCV + NumPy", 1284, "206 img/s", RED),
        ("camtensor (NVDEC)", 12, "400 img/s", GREEN),
    ):
        d.text((px + 12, yy), name, font=fnt["body"], fill=TEXT)
        t = f"{val}% CPU"
        d.text((px + pw - 12 - d.textlength(t, font=fnt["h"]), yy + 2), t, font=fnt["h"], fill=col)
        bar(d, px + 12, yy + 24, pw - 24, val / 1350, col)
        d.text((px + 12, yy + 38), img_s, font=fnt["small"], fill=MUTED)
        yy += 64
    d.text((px, y + 158), "measured: docs/benchmarks.md", font=fnt["small"], fill=MUTED)

    # Closing card.
    fade = min(1.0, max(0.0, (t_rel - (total - 3.5)) / 0.6))
    if fade > 0:
        overlay = Image.new("RGB", (W, H), BG)
        img = Image.blend(img, overlay, 0.82 * fade)
        d = ImageDraw.Draw(img)
        col = tuple(int(c * fade) for c in TEXT)
        lines = [
            ("camtensor", fnt["big"], col),
            ("camera streams → inference-ready tensors", fnt["sub"], tuple(int(c * fade) for c in MUTED)),
            ("", fnt["sub"], col),
            ("16 × 1080p cameras · 400 images/s · 12% of one CPU core", fnt["num"], col),
            ("", fnt["sub"], col),
            ("pip install camtensor", fnt["mono"], tuple(int(c * fade) for c in GREEN)),
        ]
        y = 230
        for text, f, c in lines:
            if text:
                tw = d.textlength(text, font=f)
                d.text(((W - tw) / 2, y), text, font=f, fill=c)
            y += f.size + 18
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("wall.mp4"))
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    a = ap.parse_args()

    clips = sorted(a.clips.glob("cam*.mp4"))
    cfg = {
        "device": "cuda:0",
        "outputs": {
            "detector": {
                # YOLOX: BGR, 0..255, letterbox at the top-left, pad 114.
                "tensor": {
                    "width": 640, "height": 640, "dtype": "f32", "color": "bgr",
                    "resize": "letterbox_top_left", "normalize": "none", "pad": [114, 114, 114],
                },
                "batch": {"max_size": 8, "max_wait_ms": 20},
                "max_fps": 10,
            }
        },
        "streams": [
            {
                "id": c.stem,
                "url": f"file:{c.as_posix()}",
                "outputs": ["detector"],
                "gating": {"mode": "auto", "warmup_frames": 25, "hold_ms": 1000},
                "playback": {"realtime": True, "loop": True},
            }
            for c in clips
        ],
    }
    fnt = fonts(a.fonts)
    det = Detector(a.model)
    det(torch.zeros((3, 640, 640), device="cuda:0"))  # warm up CUDA/cuDNN
    eng = ct.Engine(cfg)
    st = State()
    worker = threading.Thread(target=consume, args=(eng, det, st), daemon=True)
    worker.start()

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        with st.lock:
            ready = len(st.tiles)
        received = sum(s["input_fps"] for s in eng.stats()["streams"])
        # Start once every camera shows an image and the rate estimate settled.
        if ready == len(clips) and received >= 0.95 * 25 * len(clips):
            break
        time.sleep(0.05)

    # Capture in real time (cheap), render afterwards: rendering is slower
    # than real time and must not stretch the timeline.
    captured = []
    frames = int(a.seconds * FPS)
    t0 = time.monotonic()
    for n in range(frames):
        delay = t0 + n / FPS - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        captured.append((snapshot(st), eng.stats()))
    st.stop = True
    worker.join()
    eng.close()

    enc = subprocess.Popen(
        [a.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "h264_nvenc", "-preset", "p7", "-cq", "18",
         "-pix_fmt", "yuv420p", str(a.out)],
        stdin=subprocess.PIPE,
    )
    history: list[tuple[float, float]] = []
    print("second, received fps, decoded fps, cameras with motion")
    for n, (snap, stats) in enumerate(captured):
        ss = stats["streams"]
        history.append((sum(s["input_fps"] for s in ss), sum(s["decode_fps"] for s in ss)))
        enc.stdin.write(render(fnt, snap, stats, history, n / FPS, a.seconds, len(clips)).tobytes())
        if n % FPS == 0:
            active = sum(s["gate"] == "active" for s in ss)
            print(n // FPS, round(history[-1][0]), round(history[-1][1]), active)
    enc.stdin.close()
    enc.wait()


if __name__ == "__main__":
    main()
