"""Records real camtensor CLI runs and renders them as a terminal GIF.

    python scripts/demo/terminal_cast.py --camtensor target/release/camtensor --out terminal.gif \\
        --url rtsp://127.0.0.1:8554/cam01

Each command runs for real; its output is captured line by line with
timestamps (also saved as an asciinema v2 cast next to the GIF). Like
`asciinema rec --idle-time-limit`, pauses longer than --idle are shortened
in the animation; the numbers shown are the ones the run printed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 92, 30
BG = (13, 17, 23)
BAR = (22, 27, 34)
TEXT = (230, 237, 243)
MUTED = (139, 148, 158)
GREEN = (63, 185, 80)
BLUE = (121, 192, 255)
ORANGE = (255, 166, 87)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run(cmd: list[str], display: str):
    """Runs `cmd`, returns [(seconds since start, line)]."""
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in p.stdout:
        lines.append((time.monotonic() - t0, ANSI.sub("", line.rstrip("\n"))))
    p.wait()
    return display, lines, time.monotonic() - t0


def load_cast(path: Path):
    """Reads a cast written by this script back as [(command, [(t, line)], duration)]."""
    recorded = []
    for raw in path.read_text(encoding="utf-8").splitlines()[1:]:
        t, _, text = json.loads(raw)
        text = text.rstrip("\r\n")
        if text.startswith("$ "):
            recorded.append((text[2:], [], t))
        else:
            recorded[-1][1].append((t - recorded[-1][2], text))
    return [(d, lines, lines[-1][0] if lines else 0.0) for d, lines, _ in recorded]


def spans(line: str, is_cmd: bool):
    """Colour spans for one terminal line."""
    if is_cmd:
        return [("$ ", GREEN), (line, TEXT)]
    m = re.match(r'^(\s*)("[^"]+")(:\s*)(.*)$', line)  # JSON "key": value
    if m:
        ind, key, sep, val = m.groups()
        col = ORANGE if re.match(r"^-?[0-9.]", val) else TEXT
        return [(ind, TEXT), (key, BLUE), (sep, TEXT), (val, col)]
    m = re.match(r"^(\S+(?: \S+)?)(\s{2,})(.*)$", line)  # probe "label   value"
    if m:
        return [(m.group(1), MUTED), (m.group(2), TEXT), (m.group(3), TEXT)]
    return [(line, MUTED)]


class Screen:
    def __init__(self, font_dir: Path):
        self.font = ImageFont.truetype(str(font_dir / "consola.ttf"), 15)
        self.bold = ImageFont.truetype(str(font_dir / "consolab.ttf"), 15)
        self.cw = self.font.getlength("M")
        self.lh = 20
        self.pad = 18
        self.top = 36
        self.w = int(self.pad * 2 + self.cw * COLS)
        self.h = int(self.top + self.pad + self.lh * ROWS + 8)
        self.lines: list[tuple[str, bool]] = []

    def frame(self, cursor: bool) -> Image.Image:
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img)
        d.rectangle((0, 0, self.w, 28), fill=BAR)
        for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse((14 + i * 20, 9, 26 + i * 20, 21), fill=c)
        title = "camtensor"
        d.text(((self.w - d.textlength(title, font=self.font)) / 2, 6), title, font=self.font, fill=MUTED)
        visible = self.lines[-ROWS:]
        for r, (line, is_cmd) in enumerate(visible):
            x = self.pad
            y = self.top + r * self.lh
            for text, col in spans(line, is_cmd):
                f = self.bold if is_cmd else self.font
                d.text((x, y), text, font=f, fill=col)
                x += self.cw * len(text)
            if cursor and r == len(visible) - 1:
                d.rectangle((x + 1, y + 2, x + self.cw, y + self.lh - 2), fill=TEXT)
        return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camtensor", default="camtensor")
    ap.add_argument("--url", help="RTSP URL to probe and bench")
    ap.add_argument("--cast", type=Path, help="render an existing cast instead of running the commands")
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("terminal.gif"))
    ap.add_argument("--idle", type=float, default=1.2)
    ap.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    a = ap.parse_args()

    ct = a.camtensor
    steps = [
        ([ct, "--log", "warn", "probe", a.url, "--seconds", "3"], f"camtensor probe {a.url} --seconds 3"),
        (
            [ct, "--log", "warn", "bench", a.url, "--streams", str(a.streams), "--dtype", "f16",
             "--batch", "16", "--warmup", "3", "--seconds", "10"],
            f"camtensor bench {a.url} --streams {a.streams} --dtype f16 --batch 16",
        ),
    ]
    if a.cast:
        shown = {disp for _, disp in steps} if a.url else None
        recorded = [r for r in load_cast(a.cast) if shown is None or r[0] in shown]
    elif a.url:
        recorded = [run(cmd, disp) for cmd, disp in steps]
    else:
        ap.error("--url or --cast is required")

    # asciinema v2 cast with the real timings.
    cast = [json.dumps({"version": 2, "width": COLS, "height": ROWS, "title": "camtensor"})]
    t = 0.0
    for display, lines, dur in recorded:
        cast.append(json.dumps([round(t, 3), "o", f"$ {display}\r\n"]))
        for ts, line in lines:
            cast.append(json.dumps([round(t + ts, 3), "o", line + "\r\n"]))
        t += dur + 1.0
    if not a.cast:
        a.out.with_suffix(".cast").write_text("\n".join(cast) + "\n", encoding="utf-8")

    scr = Screen(a.fonts)
    frames: list[tuple[Image.Image, int]] = []

    def emit(ms: float, cursor=True):
        frames.append((scr.frame(cursor), max(20, int(ms))))

    scr.lines.append(("", True))
    emit(700)
    for display, lines, _ in recorded:
        typed = ""
        for ch in display:
            typed += ch
            scr.lines[-1] = (typed, True)
            emit(28)
        emit(350)
        prev = 0.0
        for ts, line in lines:
            frames[-1] = (frames[-1][0], frames[-1][1] + int(min(ts - prev, a.idle) * 1000))
            scr.lines.append((line, False))
            emit(30, cursor=False)
            prev = ts
        scr.lines.append(("", True))
        emit(1600)
    frames[-1] = (frames[-1][0], 5000)

    palette = frames[-1][0].quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    imgs = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f, _ in frames]
    imgs[0].save(
        a.out, save_all=True, append_images=imgs[1:], duration=[d for _, d in frames],
        loop=0, optimize=True, disposal=1,
    )
    for display, lines, dur in recorded:
        print(f"$ {display}   ({dur:.1f} s)")
        for _, line in lines:
            print("  ", line)


if __name__ == "__main__":
    main()
