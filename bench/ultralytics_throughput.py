"""Throughput and CPU of an Ultralytics model on N live streams: camtensor
(NVDEC + GPU letterbox, zero-copy tensors) vs Ultralytics' own stream loader
(OpenCV/FFmpeg CPU decode + CPU letterbox).

    python bench/ultralytics_throughput.py camtensor   --streams 16 --url rtsp://127.0.0.1:8554/cam{i}
    python bench/ultralytics_throughput.py ultralytics --streams 16 --url rtsp://127.0.0.1:8554/cam{i}

``{i}`` in ``--url`` is replaced by 1..N. Run each mode in its own process.
Reports images/s, process CPU (in cores and % of the machine) and, with
nvidia-ml-py, mean GPU utilisation, measured after a warm-up. Live streams
cap the rate at N x the camera frame rate.

Needs camtensor, torch, ultralytics, psutil (and opencv-python for the
Ultralytics loader).
"""

from __future__ import annotations

import argparse
import os
import statistics
import tempfile
import threading
import time
from typing import Iterator, List, Optional

import psutil


class GpuSampler(threading.Thread):
    """Samples GPU utilisation with NVML (if available) every 100 ms."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.samples: List[int] = []
        self.active = False
        self._halt = threading.Event()
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self._nvml = None

    def run(self) -> None:
        while self._nvml is not None and not self._halt.wait(0.1):
            if self.active:
                self.samples.append(self._nvml.nvmlDeviceGetUtilizationRates(self._h).gpu)

    def stop(self) -> Optional[float]:
        self._halt.set()
        return statistics.mean(self.samples) if self.samples else None


def camtensor_results(args, model) -> Iterator[object]:
    import camtensor as ct

    eng = ct.Engine(device="cuda:0")
    eng.add_output("det", **ct.ultralytics.output_spec(args.width, args.height, dtype="f32" if args.fp32 else "f16"),
                   batch=args.batch or args.streams, max_wait_ms=args.max_wait_ms)
    for i in range(1, args.streams + 1):
        eng.add_stream(f"cam{i}", args.url.format(i=i), ["det"])
    run = ct.ultralytics.track if args.track else ct.ultralytics.predict
    try:
        yield from run(model, eng, "det", conf=args.conf)
    finally:
        eng.close()


def ultralytics_results(args, model) -> Iterator[object]:
    os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    with tempfile.NamedTemporaryFile("w", suffix=".streams", delete=False) as f:
        f.write("\n".join(args.url.format(i=i) for i in range(1, args.streams + 1)))
    import ultralytics.cfg

    if hasattr(ultralytics.cfg, "QUANTIZE_ALIASES"):  # >= 8.4: `half` is deprecated
        kw = {"quantize": 32 if args.fp32 else 16}
    else:
        kw = {"half": not args.fp32}
    run = model.track if args.track else model.predict
    extra = {"persist": True} if args.track else {}
    yield from run(source=f.name, stream=True, imgsz=args.width, conf=args.conf, verbose=False, **kw, **extra)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["camtensor", "ultralytics"])
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--url", default="rtsp://127.0.0.1:8554/cam{i}")
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--warmup", type=float, default=10.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384, help="camtensor tensor height (Ultralytics: rect letterbox)")
    ap.add_argument("--batch", type=int, help="camtensor batch size (default: one image per stream)")
    ap.add_argument("--max-wait-ms", type=int, default=20)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fp32", action="store_true", help="FP32 inference (default FP16 for both)")
    ap.add_argument("--track", action="store_true", help="track (ByteTrack) instead of predict")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    proc = psutil.Process()
    gpu = GpuSampler()
    gpu.start()
    gen = camtensor_results(args, model) if args.mode == "camtensor" else ultralytics_results(args, model)
    t_start = time.perf_counter()
    t0 = cpu0 = None
    n = 0
    lat: List[float] = []
    for r in gen:
        now = time.perf_counter()
        if t0 is None:
            if now - t_start < args.warmup:
                continue
            t0, cpu0, n = now, proc.cpu_times(), 0
            psutil.cpu_percent()  # start the system-wide interval
            gpu.active = True
            continue
        n += 1
        item = getattr(r, "item", None)
        if item is not None:
            lat.append(item.latency_ms)
        if now - t0 >= args.seconds:
            break
    wall = time.perf_counter() - t0
    cpu1 = proc.cpu_times()
    sys_pct = psutil.cpu_percent()
    gpu_util = gpu.stop()
    gen.close()
    cores = (cpu1.user - cpu0.user + cpu1.system - cpu0.system) / wall
    ncpu = psutil.cpu_count()
    line = (f"{args.mode:11s} {args.streams:2d} streams{' track' if args.track else ''}: {n / wall:6.1f} img/s "
            f"({n / wall / args.streams:4.1f} per stream), process CPU {cores:5.2f} cores "
            f"({100 * cores / ncpu:4.1f}% of {ncpu}), system CPU {sys_pct:4.1f}%")
    if gpu_util is not None:
        line += f", GPU util {gpu_util:.0f}%"
    if lat:
        line += f", camtensor capture->tensor latency median {statistics.median(lat):.1f} ms"
    print(line, flush=True)


if __name__ == "__main__":
    main()
