"""Minimal SVG -> PNG rasteriser for the project's hand-authored diagrams.

This is not a general SVG implementation. It supports the subset used in
``diagrams/*.svg``: rect (with rx), circle, line, path (M/L/H/V/C/Q/Z),
text, groups with inherited fill/font attributes, simple linear gradients,
opacity and arrow markers. Filters and dash patterns are approximated.

Usage:
    python tools/svg2png.py diagrams/chip-architecture.svg assets/chip-architecture.png
"""
from __future__ import annotations

import argparse
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NS = "{http://www.w3.org/2000/svg}"

FONT_REGULAR = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_FALLBACK = r"C:\Windows\Fonts\arial.ttf"


def strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def parse_color(value: str | None) -> tuple[int, int, int, int] | None:
    if not value or value == "none":
        return None
    value = value.strip()
    if value.startswith("url("):
        return None  # handled by caller
    if value.startswith("#"):
        h = value[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
        if len(h) == 8:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
    named = {
        "white": (255, 255, 255, 255),
        "black": (0, 0, 0, 255),
        "red": (255, 0, 0, 255),
        "none": None,
    }
    return named.get(value.lower())


def parse_length(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    m = re.match(r"^\s*(-?[\d.]+)", value)
    return float(m.group(1)) if m else default


@dataclass
class Gradient:
    stops: list[tuple[float, tuple[int, int, int, int]]] = field(default_factory=list)
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 1.0


class Renderer:
    def __init__(self, width: int, height: int, scale: float = 1.0):
        self.scale = scale
        self.w = max(1, int(width * scale))
        self.h = max(1, int(height * scale))
        self.img = Image.new("RGBA", (self.w, self.h), (255, 255, 255, 255))
        self.draw = ImageDraw.Draw(self.img, "RGBA")
        self.fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        self.gradients: dict[str, Gradient] = {}
        self.defs_markers: set[str] = set()

    # ---------- fonts ----------
    def font(self, size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
        px = max(1, int(round(size * self.scale)))
        key = ("b" if bold else "r", px)
        if key in self.fonts:
            return self.fonts[key]
        path = FONT_BOLD if bold else FONT_REGULAR
        try:
            f = ImageFont.truetype(path, px)
        except OSError:
            f = ImageFont.truetype(FONT_FALLBACK, px)
        self.fonts[key] = f
        return f

    # ---------- gradients ----------
    def collect_gradients(self, root: ET.Element) -> None:
        for el in root.iter():
            if strip_ns(el.tag) != "linearGradient":
                continue
            gid = el.get("id")
            if not gid:
                continue
            grad = Gradient(
                x1=parse_length(el.get("x1"), 0.0),
                y1=parse_length(el.get("y1"), 0.0),
                x2=parse_length(el.get("x2"), 1.0),
                y2=parse_length(el.get("y2"), 1.0),
            )
            for stop in el:
                if strip_ns(stop.tag) != "stop":
                    continue
                offset = stop.get("offset", "0")
                off = float(offset.rstrip("%")) / (100.0 if offset.endswith("%") else 1.0)
                color = parse_color(stop.get("stop-color", "#000000")) or (0, 0, 0, 255)
                alpha = stop.get("stop-opacity")
                if alpha is not None:
                    color = color[:3] + (int(float(alpha) * 255),)
                grad.stops.append((max(0.0, min(1.0, off)), color))
            grad.stops.sort(key=lambda s: s[0])
            self.gradients[gid] = grad

    def gradient_fill(self, bbox: tuple[float, float, float, float], gid: str) -> None:
        grad = self.gradients.get(gid)
        if not grad or not grad.stops:
            return
        x0, y0, x1, y1 = bbox
        if y1 <= y0 or x1 <= x0:
            return
        n = max(1, int((y1 - y0) * self.scale))
        cols = np.zeros((n, 4), dtype=np.uint8)
        for i in range(n):
            t = i / max(1, n - 1)
            lo, hi = grad.stops[0], grad.stops[-1]
            for a, b in zip(grad.stops, grad.stops[1:]):
                if a[0] <= t <= b[0]:
                    lo, hi = a, b
                    break
            span = hi[0] - lo[0]
            f = 0.0 if span <= 1e-9 else (t - lo[0]) / span
            cols[i] = [int(lo[1][k] * (1 - f) + hi[1][k] * f) for k in range(4)]
        strip = Image.fromarray(cols.reshape(n, 1, 4), "RGBA").resize(
            (max(1, int((x1 - x0) * self.scale)), n), Image.NEAREST
        )
        self.img.alpha_composite(strip, (int(x0 * self.scale), int(y0 * self.scale)))

    # ---------- helpers ----------
    def fill_shape(self, shape: str, bbox, fill, stroke, width):
        if fill and fill.startswith("url("):
            gid = fill[5:-1]
            self.gradient_fill(bbox, gid)
            fill = None
        if shape == "rect":
            self.draw.rounded_rectangle(bbox, radius=0, fill=fill, outline=stroke, width=width)
        elif shape == "circle":
            self.draw.ellipse(bbox, fill=fill, outline=stroke, width=width)
        elif shape == "polygon":
            self.draw.polygon(bbox, fill=fill)

    # ---------- element rendering ----------
    def render(self, el: ET.Element, inherited: dict) -> None:
        tag = strip_ns(el.tag)
        if tag in {"defs", "linearGradient", "filter", "marker", "style"}:
            return

        style = dict(inherited)
        for key in ("fill", "stroke", "stroke-width", "font-size", "font-weight",
                    "font-family", "opacity", "text-anchor", "letter-spacing"):
            if el.get(key) is not None:
                style[key] = el.get(key)

        opacity = float(style.get("opacity", 1.0))
        if tag == "g":
            for child in el:
                self.render(child, style)
            return
        if tag == "text":
            self.render_text(el, style, opacity)
            return
        if tag == "rect":
            x, y = parse_length(el.get("x")), parse_length(el.get("y"))
            w, h = parse_length(el.get("width")), parse_length(el.get("height"))
            if w <= 0 or h <= 0:
                return
            rx = parse_length(el.get("rx"), 0.0)
            fill = style.get("fill")
            stroke = parse_color(style.get("stroke"))
            sw = max(1, int(parse_length(style.get("stroke-width"), 1) * self.scale))
            bbox = (x * self.scale, y * self.scale, (x + w) * self.scale, (y + h) * self.scale)
            if fill and fill.startswith("url("):
                self.gradient_fill((x, y, x + w, y + h), fill[5:-1])
                fill = None
            else:
                fill = parse_color(fill)
            self.draw.rounded_rectangle(
                bbox, radius=rx * self.scale, fill=self._alpha(fill, opacity),
                outline=self._alpha(stroke, opacity), width=sw,
            )
            return
        if tag == "circle":
            cx, cy, r = (parse_length(el.get("cx")), parse_length(el.get("cy")),
                         parse_length(el.get("r")))
            fill = parse_color(style.get("fill"))
            stroke = parse_color(style.get("stroke"))
            sw = max(1, int(parse_length(style.get("stroke-width"), 1) * self.scale))
            bbox = ((cx - r) * self.scale, (cy - r) * self.scale,
                    (cx + r) * self.scale, (cy + r) * self.scale)
            self.draw.ellipse(bbox, fill=self._alpha(fill, opacity),
                              outline=self._alpha(stroke, opacity), width=sw)
            return
        if tag == "line":
            x1, y1 = parse_length(el.get("x1")), parse_length(el.get("y1"))
            x2, y2 = parse_length(el.get("x2")), parse_length(el.get("y2"))
            stroke = parse_color(style.get("stroke"))
            sw = max(1, int(parse_length(style.get("stroke-width"), 1) * self.scale))
            self.draw.line([(x1 * self.scale, y1 * self.scale), (x2 * self.scale, y2 * self.scale)],
                           fill=self._alpha(stroke, opacity), width=sw)
            return
        if tag == "path":
            self.render_path(el, style, opacity)
            return
        # unknown: recurse into children (e.g. svg root)
        for child in el:
            self.render(child, style)

    @staticmethod
    def _alpha(color, opacity: float):
        if color is None:
            return None
        if len(color) == 4:
            return color[:3] + (int(color[3] * opacity),)
        return color

    def render_text(self, el: ET.Element, style: dict, opacity: float) -> None:
        text = "".join(el.itertext())
        if not text.strip():
            return
        x = parse_length(el.get("x"))
        y = parse_length(el.get("y"))
        size = parse_length(style.get("font-size"), 16)
        weight = str(style.get("font-weight", "400"))
        bold = weight in {"bold", "700", "800", "900"} or (weight.isdigit() and int(weight) >= 600)
        fill = parse_color(style.get("fill", "#000000")) or (0, 0, 0, 255)
        anchor = style.get("text-anchor", "start")
        pil_anchor = {"start": "ls", "middle": "ms", "end": "rs"}.get(anchor, "ls")
        font = self.font(size, bold)
        self.draw.text((x * self.scale, y * self.scale), text, font=font,
                       fill=self._alpha(fill, opacity), anchor=pil_anchor)

    def render_path(self, el: ET.Element, style: dict, opacity: float) -> None:
        d = el.get("d", "")
        pts = sample_path(d)
        if len(pts) < 2:
            return
        stroke = parse_color(style.get("stroke"))
        sw = max(1, int(parse_length(style.get("stroke-width"), 1) * self.scale))
        scaled = [(x * self.scale, y * self.scale) for x, y in pts]
        fill = parse_color(style.get("fill"))
        if fill and len(scaled) > 2:
            self.draw.polygon(scaled, fill=self._alpha(fill, opacity))
        self.draw.line(scaled, fill=self._alpha(stroke, opacity), width=sw, joint="curve")
        # arrow marker approximation
        if el.get("marker-end"):
            (x1, y1), (x2, y2) = scaled[-2], scaled[-1]
            ang = math.atan2(y2 - y1, x2 - x1)
            L = 12 * self.scale
            W = 5 * self.scale
            p1 = (x2, y2)
            p2 = (x2 - L * math.cos(ang) + W * math.sin(ang),
                  y2 - L * math.sin(ang) - W * math.cos(ang))
            p3 = (x2 - L * math.cos(ang) - W * math.sin(ang),
                  y2 - L * math.sin(ang) + W * math.cos(ang))
            self.draw.polygon([p1, p2, p3], fill=self._alpha(stroke, opacity))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.convert("RGB").save(path, "PNG")


def sample_path(d: str, steps: int = 24) -> list[tuple[float, float]]:
    """Sample an absolute M/L/H/V/C/Q/Z path into a polyline."""
    tokens = re.findall(r"[MLHVCQZmlhvcqz]|-?\d*\.?\d+(?:e-?\d+)?", d)
    pts: list[tuple[float, float]] = []
    i = 0
    cmd = None
    cur = (0.0, 0.0)
    start = (0.0, 0.0)

    def num() -> float:
        nonlocal i
        v = float(tokens[i]); i += 1
        return v

    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"[A-Za-z]", tok):
            cmd = tok
            i += 1
            if cmd in "Zz":
                if start != cur:
                    pts.append(start)
                cur = start
                continue
        if cmd is None:
            i += 1
            continue
        c = cmd.upper()
        if c in "ML":
            x, y = num(), num()
            cur = (x, y)
            if c == "M":
                start = cur
            pts.append(cur)
            cmd = "L" if c == "M" else cmd
        elif c == "H":
            cur = (num(), cur[1])
            pts.append(cur)
        elif c == "V":
            cur = (cur[0], num())
            pts.append(cur)
        elif c == "C":
            x1, y1, x2, y2, x3, y3 = (num() for _ in range(6))
            p0 = cur
            for s in range(1, steps + 1):
                t = s / steps
                mt = 1 - t
                x = mt**3 * p0[0] + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x3
                y = mt**3 * p0[1] + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y3
                pts.append((x, y))
            cur = (x3, y3)
        elif c == "Q":
            x1, y1, x2, y2 = (num() for _ in range(4))
            p0 = cur
            for s in range(1, steps + 1):
                t = s / steps
                mt = 1 - t
                x = mt**2 * p0[0] + 2 * mt * t * x1 + t**2 * x2
                y = mt**2 * p0[1] + 2 * mt * t * y1 + t**2 * y2
                pts.append((x, y))
            cur = (x2, y2)
        elif c == "L":
            pass
        else:
            i += 1
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    tree = ET.parse(args.src)
    root = tree.getroot()
    width = parse_length(root.get("width"), 1600)
    height = parse_length(root.get("height"), 900)
    r = Renderer(int(width), int(height), args.scale)
    r.collect_gradients(root)
    bg = root.find(f"./{NS}rect")
    if bg is not None:
        fill = bg.get("fill", "#ffffff")
        if fill.startswith("url("):
            r.gradient_fill((0, 0, width, height), fill[5:-1])
        else:
            r.draw.rectangle([0, 0, r.w, r.h], fill=parse_color(fill))
    for child in root:
        r.render(child, {})
    r.save(args.dst)
    print(f"wrote {args.dst} ({r.w}x{r.h})")


if __name__ == "__main__":
    main()
