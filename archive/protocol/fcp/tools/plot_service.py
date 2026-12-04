"""Render the service-over-time chart from sim/results.json with Pillow.

The simulation itself stays dependency-light (numpy only); this optional tool
produces a clean PNG for the white paper and slide decks.
"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
W, H = 1180, 640
LEFT, RIGHT, TOP, BOTTOM = 92, 250, 88, 84

COLORS = {
    "fcp": (21, 101, 192),
    "centralized": (198, 40, 40),
    "independent": (46, 125, 50),
}
LABELS = {"fcp": "FCP（本方案）", "centralized": "中心调度", "independent": "独立贪心"}
PHASES = [
    (0, 300, "#f7f9fc", "正常"),
    (300, 400, "#fff4e5", "节点损失\n30%"),
    (400, 450, "#eceff1", "全黑障\n二次损失"),
    (450, 600, "#eef7ee", "恢复"),
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def dashed(draw: ImageDraw.ImageDraw, xy, fill, width=1, dash=6, gap=4):
    (x1, y1), (x2, y2) = xy
    if x1 == x2:
        y = y1
        while y < y2:
            draw.line([(x1, y), (x1, min(y + dash, y2))], fill=fill, width=width)
            y += dash + gap
    else:
        x = x1
        while x < x2:
            draw.line([(x, y1), (min(x + dash, x2), y1)], fill=fill, width=width)
            x += dash + gap


def main() -> None:
    data = json.loads((ROOT / "sim" / "results.json").read_text(encoding="utf-8"))
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    plot_w = W - LEFT - RIGHT
    plot_h = H - TOP - BOTTOM

    def sx(step: float) -> float:
        return LEFT + plot_w * step / 600.0

    def sy(value: float) -> float:
        return TOP + plot_h * (1.0 - value)

    # phase bands
    for lo, hi, color, _ in PHASES:
        d.rectangle([sx(lo), TOP, sx(hi), TOP + plot_h], fill=color)
        d.line([(sx(lo), TOP), (sx(lo), TOP + plot_h)], fill="#d7e0ea", width=1)

    for lo, hi, _, name in PHASES:
        cx = (sx(lo) + sx(hi)) / 2
        if "\n" in name:
            a, b = name.split("\n")
            d.text((cx, 44), a, font=font(15, True), fill="#37474f", anchor="mm")
            d.text((cx, 64), b, font=font(13), fill="#546e7a", anchor="mm")
        else:
            d.text((cx, 54), name, font=font(15, True), fill="#37474f", anchor="mm")

    # grid + y labels
    for k in range(6):
        v = k / 5
        y = sy(v)
        d.line([(LEFT, y), (LEFT + plot_w, y)], fill="#e3e8ee", width=1)
        d.text((LEFT - 14, y), f"{v:.1f}", font=font(13), fill="#546e7a", anchor="rm")

    # x ticks
    for step in range(0, 601, 100):
        x = sx(step)
        d.line([(x, TOP + plot_h), (x, TOP + plot_h + 6)], fill="#78909c", width=1)
        d.text((x, TOP + plot_h + 22), str(step), font=font(13), fill="#37474f", anchor="ma")

    # axes
    d.line([(LEFT, TOP), (LEFT, TOP + plot_h)], fill="#263238", width=2)
    d.line([(LEFT, TOP + plot_h), (LEFT + plot_w, TOP + plot_h)], fill="#263238", width=2)
    d.text((LEFT + plot_w / 2, H - 26), "仿真步数", font=font(15), fill="#263238", anchor="mm")
    d.text((42, TOP + plot_h / 2), "需求服务率", font=font(15), fill="#263238", anchor="lm")

    # events
    for step, color in ((300, "#e65100"), (400, "#607d8b"), (420, "#ad1457"), (450, "#2e7d32")):
        dashed(d, [(sx(step), TOP), (sx(step), TOP + plot_h)], color, width=2, dash=7, gap=5)

    # series
    series = data["controllers"]
    for key in ("fcp", "centralized", "independent"):
        records = series[key]["time_series"]
        pts = [(sx(r["step"]), sy(r["service_ratio"])) for r in records]
        d.line(pts, fill=COLORS[key], width=3, joint="curve")
        for p in pts[::6]:
            d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=COLORS[key])

    # legend
    lx, ly = LEFT + plot_w + 34, TOP + 8
    d.text((lx, ly), "控制器", font=font(16, True), fill="#263238")
    for i, key in enumerate(("fcp", "centralized", "independent")):
        y = ly + 40 + i * 34
        d.line([(lx, y), (lx + 30, y)], fill=COLORS[key], width=4)
        d.text((lx + 42, y), LABELS[key], font=font(14), fill="#263238", anchor="lm")
    y = ly + 40 + 3 * 34 + 18
    d.text((lx, y), "全局平均服务率", font=font(14, True), fill="#263238")
    for i, key in enumerate(("fcp", "centralized", "independent")):
        val = series[key]["summary"]["demand_served_ratio"]
        d.text((lx, y + 28 + i * 24), f"{LABELS[key]}  {val:.3f}", font=font(13), fill=COLORS[key])

    d.text((LEFT, H - 26), "", font=font(11), fill="#90a4ae")
    img.save(ROOT / "assets" / "service-over-time.png", "PNG")
    print("wrote assets/service-over-time.png")


if __name__ == "__main__":
    main()
