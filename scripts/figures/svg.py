# ruff: noqa: E501  (long figure captions and SVG text)
"""Minimal deterministic SVG drawing for the README and blog figures (standard library only).

Design system shared by every figure:
- hardware colors: TPU teal, A100 orange, CPU gray, the same in every chart;
- precision by lightness of the hardware color (default light, "high" medium, "highest" full),
  or, where precision is the subject (numerics), by a separate three-color scale;
- one font stack, text sizes 11–15 px, transparent background, and CSS that switches text and grid
  colors with ``prefers-color-scheme`` so figures read on GitHub's light and dark themes.
"""

from __future__ import annotations

import math
from html import escape

TPU = "#0f8b8d"
A100 = "#e07b00"
CPU = "#8c959f"
TPU_SHADES = {"default": "#7fc5c6", "high": "#3fa7a9", "highest": "#0f8b8d"}
A100_SHADES = {"default": "#f3bd80", "high": "#ea9c40", "highest": "#e07b00"}
PRECISION = {"default": "#d1495b", "high": "#edae49", "highest": "#00798c"}  # numerics only
MUTED = "#8c959f"

STYLE = """
<style>
  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
         fill: #1f2328; }
  .muted { fill: #59636e; }
  .grid { stroke: #d1d9e0; stroke-width: 1; }
  .axis { stroke: #59636e; stroke-width: 1; }
  .box { fill: #f6f8fa; stroke: #d1d9e0; }
  .ink { stroke: #1f2328; }
  .inkfill { fill: #1f2328; }
  @media (prefers-color-scheme: dark) {
    text { fill: #e6edf3; }
    .muted { fill: #9198a1; }
    .grid { stroke: #3d444d; }
    .axis { stroke: #9198a1; }
    .box { fill: #151b23; stroke: #3d444d; }
    .ink { stroke: #e6edf3; }
    .inkfill { fill: #e6edf3; }
  }
</style>
"""


def fmt(v: float, nd: int = 2) -> str:
    s = f"{v:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


class SVG:
    def __init__(self, w: int, h: int, title: str, desc: str):
        self.w, self.h = w, h
        self.parts: list[str] = []
        self.title, self.desc = title, desc

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(
        self, x, y, s, size=12, anchor="start", cls="", weight="normal", rotate=None, fill=None
    ):
        tr = f' transform="rotate({rotate} {fmt(x)} {fmt(y)})"' if rotate is not None else ""
        c = f' class="{cls}"' if cls else ""
        f = f' style="fill:{fill}"' if fill else ""
        w = f' font-weight="{weight}"' if weight != "normal" else ""
        self.add(
            f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}" text-anchor="{anchor}"'
            f"{c}{w}{f}{tr}>{escape(str(s))}</text>"
        )

    def line(self, x1, y1, x2, y2, cls="", stroke=None, width=1.0, dash=None):
        c = f' class="{cls}"' if cls else ""
        st = f' stroke="{stroke}"' if stroke else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{fmt(x1)}" y1="{fmt(y1)}" x2="{fmt(x2)}" y2="{fmt(y2)}"{c}{st}'
            f' stroke-width="{fmt(width)}"{d}/>'
        )

    def rect(self, x, y, w, h, fill=None, cls="", rx=0, stroke=None, opacity=None):
        c = f' class="{cls}"' if cls else ""
        f = f' fill="{fill}"' if fill else ""
        s = f' stroke="{stroke}"' if stroke else ""
        o = f' fill-opacity="{opacity}"' if opacity is not None else ""
        self.add(
            f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" rx="{rx}"'
            f"{c}{f}{s}{o}/>"
        )

    def circle(self, x, y, r, fill, stroke=None):
        s = f' stroke="{stroke}" stroke-width="1.5"' if stroke else ""
        self.add(f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}" fill="{fill}"{s}/>')

    def marker(self, kind, x, y, r, fill, hollow=False):
        f = "none" if hollow else fill
        sw = ' stroke-width="1.6"'
        if kind == "circle":
            self.add(
                f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}" fill="{f}" stroke="{fill}"{sw}/>'
            )
        elif kind == "triangle":
            pts = f"{fmt(x)},{fmt(y - r)} {fmt(x - r)},{fmt(y + r * 0.8)} {fmt(x + r)},{fmt(y + r * 0.8)}"
            self.add(f'<polygon points="{pts}" fill="{f}" stroke="{fill}"{sw}/>')
        elif kind == "square":
            self.add(
                f'<rect x="{fmt(x - r)}" y="{fmt(y - r)}" width="{fmt(2 * r)}" height="{fmt(2 * r)}"'
                f' fill="{f}" stroke="{fill}"{sw}/>'
            )
        elif kind == "cross":
            self.line(x - r, y - r, x + r, y + r, stroke=fill, width=2)
            self.line(x - r, y + r, x + r, y - r, stroke=fill, width=2)

    def path(self, pts, stroke, width=2.0, dash=None):
        d = " ".join(
            ("M" if i == 0 else "L") + f"{fmt(x)},{fmt(y)}" for i, (x, y) in enumerate(pts)
        )
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{fmt(width)}"'
            f' stroke-linejoin="round"{da}/>'
        )

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" role="img" aria-labelledby="t d">\n'
            f'<title id="t">{escape(self.title)}</title>\n<desc id="d">{escape(self.desc)}</desc>\n'
            f"{STYLE}" + "\n".join(self.parts) + "\n</svg>\n"
        )


class LogAxis:
    """Maps a positive value range onto a pixel range on a log10 scale."""

    def __init__(self, lo, hi, p0, p1):
        self.lo, self.hi, self.p0, self.p1 = math.log10(lo), math.log10(hi), p0, p1

    def __call__(self, v):
        return self.p0 + (math.log10(v) - self.lo) / (self.hi - self.lo) * (self.p1 - self.p0)

    def decades(self):
        return [10.0**e for e in range(math.ceil(self.lo - 1e-9), math.floor(self.hi + 1e-9) + 1)]


class LinAxis:
    def __init__(self, lo, hi, p0, p1):
        self.lo, self.hi, self.p0, self.p1 = lo, hi, p0, p1

    def __call__(self, v):
        return self.p0 + (v - self.lo) / (self.hi - self.lo) * (self.p1 - self.p0)


def sci(v: float) -> str:
    """1e-3 style tick label."""
    e = round(math.log10(v))
    return {0: "1", 1: "10", 2: "100", 3: "1,000", 4: "10,000"}.get(e, f"1e{e}")


def legend(svg: SVG, x, y, items, size=12, gap=16):
    """items: (kind, color, label[, hollow]) where kind is a marker name, 'line', 'dash' or 'bar'."""
    for i, it in enumerate(items):
        kind, color, label = it[:3]
        hollow = it[3] if len(it) > 3 else False
        yy = y + i * gap
        if kind in ("line", "dash"):
            svg.line(
                x,
                yy - 4,
                x + 22,
                yy - 4,
                stroke=color,
                width=2.2,
                dash="5 3" if kind == "dash" else None,
            )
        elif kind == "bar":
            svg.rect(x + 3, yy - 10, 16, 10, fill=color)
        else:
            svg.marker(kind, x + 11, yy - 4, 4.5, color, hollow)
        svg.text(x + 28, yy, label, size=size)
