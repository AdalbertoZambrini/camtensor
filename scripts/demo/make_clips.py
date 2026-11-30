"""Builds the 16 simulated camera clips used by the README demo.

    python scripts/demo/make_clips.py --src DIR --out DIR [--ffmpeg ffmpeg]

Sources (public domain / CC0, Wikimedia Commons), downloaded once into --src:

    parking.webm     BLK-HDPTZ12 Security Camera Parking Lot Surveillance Video (public domain)
    driveway.webm    IProx CCTV Super HD IP Security Camera For Residential Installation (public domain)
    roundabout.webm  Roundabout 14 61 (CC0)
    crossing.webm    DiagonalCrosswalkYongeDundas (CC0)

Each camera is a 24 s, 1080p25 H.264 clip (GOP 2 s, no B-frames, like a typical
IP camera). Most of them hold a still frame, show motion for a few seconds and
hold again, so the demo shows the motion gate switching between idle and active.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

URLS = {
    "parking.webm": "https://upload.wikimedia.org/wikipedia/commons/1/14/BLK-HDPTZ12_Security_Camera_Parking_Lot_Surveillance_Video.webm",
    "driveway.webm": "https://upload.wikimedia.org/wikipedia/commons/8/86/IProx_CCTV_Super_HD_IP_Security_Camera_For_Residential_Installation.webm",
    "roundabout.webm": "https://upload.wikimedia.org/wikipedia/commons/c/cc/Roundabout_14_61.webm",
    "crossing.webm": "https://upload.wikimedia.org/wikipedia/commons/d/d2/DiagonalCrosswalkYongeDundas.webm",
}

LENGTH = 24.0  # seconds per clip

# (name, source, start offset, crop "w:h:x:y" or None, activity window or None
# for a still camera, or "natural" to keep the footage as it is)
CAMERAS = [
    ("cam01", "parking.webm", 20, None, (7.0, 15.0)),
    ("cam02", "parking.webm", 80, "1280:720:0:250", (8.0, 16.0)),
    ("cam03", "parking.webm", 150, "1280:720:640:250", (9.0, 15.5)),
    ("cam04", "parking.webm", 220, None, None),
    ("cam05", "driveway.webm", 10, None, "natural"),
    ("cam06", "driveway.webm", 60, "1536:864:768:0", None),
    ("cam07", "roundabout.webm", 2, None, (7.5, 16.0)),
    ("cam08", "roundabout.webm", 16, "1280:720:320:0", (8.5, 15.0)),
    ("cam09", "crossing.webm", 24, "1280:720:320:120", (7.0, 13.0)),
    ("cam10", "crossing.webm", 8, "1280:720:640:100", (8.0, 14.5)),
    ("cam11", "crossing.webm", 25, "1280:720:560:140", (9.0, 14.0)),
    ("cam12", "roundabout.webm", 0, "960:540:480:270", None),
    ("cam13", "parking.webm", 260, "1280:720:320:200", "natural"),
    ("cam14", "driveway.webm", 90, "1536:864:0:200", (8.0, 14.5)),
    ("cam15", "crossing.webm", 43, "1280:720:0:80", None),
    ("cam16", "parking.webm", 290, None, (10.0, 16.0)),
]


def build(ffmpeg: str, src: Path, out: Path, cam: tuple) -> None:
    name, source, offset, crop, activity = cam
    vf = []
    if crop:
        vf.append(f"crop={crop}")
    vf += ["scale=1920:1080:flags=lanczos", "fps=25", "format=yuv420p"]
    if activity == "natural":
        duration = LENGTH
    elif activity is None:
        duration = 0.04
        vf.append(f"tpad=stop_duration={LENGTH}:stop_mode=clone")
    else:
        start, end = activity
        duration = end - start
        vf.append(
            f"tpad=start_duration={start}:start_mode=clone:"
            f"stop_duration={LENGTH - end}:stop_mode=clone"
        )
    cmd = [
        ffmpeg, "-v", "error", "-y", "-ss", str(offset), "-t", f"{duration:.2f}",
        "-i", str(src / source), "-an", "-vf", ",".join(vf), "-t", str(LENGTH),
        "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", "26",
        "-g", "50", "-bf", "0", "-profile:v", "high",
        str(out / f"{name}.mp4"),
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    a = ap.parse_args()
    missing = [n for n in URLS if not (a.src / n).exists()]
    if missing:
        sys.exit("missing sources in --src:\n" + "\n".join(f"  {n}  <- {URLS[n]}" for n in missing))
    a.out.mkdir(parents=True, exist_ok=True)
    for cam in CAMERAS:
        build(a.ffmpeg, a.src, a.out, cam)
        print("built", cam[0])


if __name__ == "__main__":
    main()
