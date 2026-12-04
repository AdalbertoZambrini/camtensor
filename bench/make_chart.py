"""Renders the README benchmark chart (light and dark SVG) from measured numbers.

    python bench/make_chart.py

Numbers come from docs/benchmarks.md (medians of bench/compare.py).
"""

import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "docs", "assets")

SERIES = ["OpenCV + NumPy", "camtensor v0.1.0", "camtensor v0.2.0"]

# 16 cameras: (row, [(series, images/s, CPU %)])
PIPELINES = [
    ("CPU decode", [(0, 206, 1284), (1, 400, 378), (2, 400, 356)]),
    ("NVDEC", [(1, 400, 17), (2, 400, 12)]),
]
# NVDEC, by number of cameras: (row, [(series, CPU %, GPU memory MiB)])
SCALING = [
    ("16 cameras", [(1, 17, 944), (2, 12, 796)]),
    ("32 cameras", [(1, 30, 2104), (2, 23, 1441)]),
    ("48 cameras", [(1, 46, 3138), (2, 35, 2122)]),
]

THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", axis="#c9c8c2",
                  series=["#257de0", "#f47230", "#00b894"]),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", axis="#4a4a45",
                 series=["#338ced", "#e76624", "#00a888"]),
}

W = 880
MARGIN = 24
PANELS = (128, 520)  # x of the two panels
PANEL_W = 270  # longest bar; its value is written after it
BAR_H = 16
BAR_GAP = 2
GROUP_GAP = 14
FONT = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def text(x, y, s, color, size=13, weight=400):
    return f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>'


def bar(x, y, w, color):
    """Bar anchored at x with a rounded data end (right side only)."""
    r = min(4, w / 2)
    return (f'<path d="M{x:g},{y:g} H{x + w - r:.1f} Q{x + w:.1f},{y:g} {x + w:.1f},{y + r:g} '
            f'V{y + BAR_H - r:g} Q{x + w:.1f},{y + BAR_H:g} {x + w - r:.1f},{y + BAR_H:g} H{x:g} Z" fill="{color}"/>')


def section(top, title, rows, panels, t):
    """Grouped bars in two panels; `panels` is [(title, hint, unit)]. Returns (svg, bottom)."""
    s = [text(MARGIN, top, title, t["text"], 15, 600)]
    for x, (name, hint, _) in zip(PANELS, panels):
        s.append(f'<text x="{x}" y="{top + 28}" font-size="13" font-weight="600" fill="{t["text"]}">{name}'
                 f'<tspan font-weight="400" fill="{t["text2"]}"> · {hint}</tspan></text>')
    first = y = top + 42
    for label, bars in rows:
        height = len(bars) * (BAR_H + BAR_GAP) - BAR_GAP
        s.append(text(MARGIN, y + height / 2 + 4.5, label, t["text"]))
        for series, *values in bars:
            for i, (x, v) in enumerate(zip(PANELS, values)):
                vmax = max(b[i + 1] for _, bs in rows for b in bs)
                w = max(PANEL_W * v / vmax, 3)
                s.append(bar(x, y, w, t["series"][series]))
                s.append(text(round(x + w + 6, 1), y + BAR_H / 2 + 4.5, f"{v:,}{panels[i][2]}", t["text"], 12, 600))
            y += BAR_H + BAR_GAP
        y += GROUP_GAP - BAR_GAP
    bottom = y - GROUP_GAP
    for x in PANELS:
        s.append(f'<line x1="{x - 0.5}" y1="{first - 4}" x2="{x - 0.5}" y2="{bottom + 4}" stroke="{t["axis"]}"/>')
    return s, bottom


def describe(rows, units):
    return "; ".join(
        f"{label}, {SERIES[s]}: " + ", ".join(f"{v:,}{u}" for v, u in zip(values, units))
        for label, bars in rows for s, *values in bars)


def render(name, t):
    s = []
    x = MARGIN
    for color, label in zip(t["series"], SERIES):
        s.append(f'<rect x="{x}" y="20" width="10" height="10" rx="2" fill="{color}"/>')
        s.append(text(x + 16, 29.5, label, t["text"]))
        x += 150
    part, bottom = section(66, "16 cameras, real time is 400 images/s", PIPELINES,
                           [("Images per second", "higher is better", ""),
                            ("CPU, 100% = one core", "lower is better", "%")], t)
    s += part
    part, bottom = section(bottom + 44, "NVDEC, every camera in real time", SCALING,
                           [("CPU, 100% = one core", "lower is better", "%"),
                            ("GPU memory", "lower is better", " MiB")], t)
    s += part
    h = round(bottom + 46)
    s.append(text(MARGIN, h - 16, "RTSP 1080p25 H.264 to 640×640 batches · i9-14900HX, RTX 5070 Laptop · "
                  "medians of 3 or more runs · details in docs/benchmarks.md", t["text2"], 11))
    desc = (describe(PIPELINES, [" images/s", "% CPU"]) + ". NVDEC: "
            + describe(SCALING, ["% CPU", " MiB of GPU memory"]))
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
            f'font-family="{FONT}" role="img" aria-labelledby="ttl desc">',
            '<title id="ttl">OpenCV, camtensor v0.1.0 and camtensor v0.2.0 on 1080p25 H.264 cameras</title>',
            f'<desc id="desc">{desc}</desc>',
            f'<rect width="{W}" height="{h}" rx="8" fill="{t["surface"]}"/>']
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"bench-{name}.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head + s + ["</svg>"]) + "\n")


for name, theme in THEMES.items():
    render(name, theme)
print("wrote", OUT)
