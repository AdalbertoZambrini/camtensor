"""Compares the OpenCV baseline with one or more camtensor builds on the same
RTSP stream and prints the medians as a Markdown table.

    python bench/compare.py rtsp://127.0.0.1:8554/cam1 \\
        --build v0.1.0=old/camtensor.exe --build v0.2.0=target/release/camtensor.exe \\
        --rounds 3 --json results.json

CPU and GPU memory are measured from outside, the same way for every pipeline:
CPU as busy core time over the steady part of the run (100% = one core), GPU
memory as the device total during the run minus the total before it. On
Windows the CPU time comes from the process cycle counter, because the usual
process times are sampled every 15.6 ms and miscount threads that run in short
bursts. Needs psutil, opencv-python and NumPy.
"""

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
WARMUP = 5
WINDOWS = os.name == "nt"

if WINDOWS:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.QueryProcessCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]


def busy(pid):
    """CPU use of a process so far: cycles on Windows, seconds elsewhere."""
    if not WINDOWS:
        return sum(psutil.Process(pid).cpu_times()[:2])
    h = k32.OpenProcess(0x1000, 0, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    v = ctypes.c_uint64()
    ok = h and k32.QueryProcessCycleTime(h, ctypes.byref(v))
    if h:
        k32.CloseHandle(h)
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return v.value


def one_core():
    """`busy` units per second of one fully busy core."""
    if not WINDOWS:
        return 1.0
    rates = []
    for _ in range(3):
        c, t = busy(os.getpid()), time.perf_counter()
        while time.perf_counter() - t < 1:
            pass
        rates.append((busy(os.getpid()) - c) / (time.perf_counter() - t))
    return max(rates)


def gpu_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.splitlines()[0])
    except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
        return None


def run(cmd, seconds, core):
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    idle = gpu_mib()
    p = subprocess.Popen(cmd + ["--warmup", str(WARMUP), "--seconds", str(seconds), "--json", path],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    time.sleep(WARMUP + 2)
    # A venv's python.exe starts the real interpreter as a child.
    pids = [p.pid] + [c.pid for c in psutil.Process(p.pid).children(recursive=True)]
    b0, t0 = sum(map(busy, pids)), time.perf_counter()
    time.sleep(seconds - 4)
    cpu = (sum(map(busy, pids)) - b0) / core / (time.perf_counter() - t0) * 100
    used = gpu_mib()
    _, err = p.communicate(timeout=120)
    if p.returncode:
        sys.exit(f"{cmd} failed:\n{err}")
    with open(path) as f:
        r = json.load(f)
    os.remove(path)
    return {
        "images_per_sec": r["images_per_sec"],
        "per_stream_fps": r["per_stream_fps"],
        "cpu_percent": cpu,
        "rss_mb": r["rss_mb"],
        "gpu_mib": None if None in (idle, used) else used - idle,
        "latency_p50_ms": r.get("latency_p50_ms"),
        "latency_p99_ms": r.get("latency_p99_ms"),
        "dropped": r.get("dropped"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--build", action="append", default=[], metavar="NAME=EXE", help="camtensor CLI to measure")
    ap.add_argument("--opencv", type=int, nargs="*", default=[4, 16], help="stream counts")
    ap.add_argument("--cpu", type=int, nargs="*", default=[16], help="stream counts, CPU decoding")
    ap.add_argument("--nvdec", type=int, nargs="*", default=[16, 32, 48], help="stream counts, NVDEC")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()

    builds = [b.split("=", 1) for b in a.build]
    cv = [sys.executable, os.path.join(HERE, "baseline_opencv.py"), a.url]
    cases = [(("OpenCV", "cpu", n), cv + ["--streams", str(n)]) for n in a.opencv]
    for decode, counts in (("cpu", a.cpu), ("nvdec", a.nvdec)):
        for n in counts:
            for name, exe in builds:
                cmd = [os.path.abspath(exe), "--log", "error", "bench", a.url, "--streams", str(n)]
                cases.append(((name, decode, n), cmd + (["--device", "cpu"] if decode == "cpu" else [])))

    core = one_core()
    results = {k: [] for k, _ in cases}
    for i in range(a.rounds):
        # Every other round runs backwards, so no build always goes first.
        for key, cmd in cases if i % 2 == 0 else reversed(cases):
            r = run(cmd, a.seconds, core)
            results[key].append(r)
            print(f"round {i + 1}", *key, {k: v if v is None else round(v, 1) for k, v in r.items()},
                  file=sys.stderr, flush=True)
            time.sleep(4)

    rows = []
    for (name, decode, n), rs in results.items():
        med = {k: None if rs[0][k] is None else statistics.median(r[k] for r in rs) for k in rs[0]}
        rows.append({"pipeline": name, "decode": decode, "streams": n, **med, "rounds": rs})
    print("| Pipeline | Decode | Streams | Images/s | Per stream | CPU | RAM | GPU memory |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        gpu = f"{r['gpu_mib']:,.0f} MiB" if r["decode"] == "nvdec" and r["gpu_mib"] is not None else "none"
        print(f"| {r['pipeline']} | {r['decode']} | {r['streams']} | {r['images_per_sec']:,.0f} | "
              f"{r['per_stream_fps']:.1f} fps | {r['cpu_percent']:.0f}% | {r['rss_mb']:,.0f} MB | {gpu} |")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
