"""Artwork for the Streamlit UI.

Everything here is drawn as SVG so the app needs no image files. To use real
photos instead, drop them in ai-service/assets/:
  assets/hero.jpg                      -> home page banner
  assets/diseases/<slug>.jpg           -> disease thumbnails, e.g. brown-blight.jpg
(.png and .webp also work.)
"""
import base64
import math
import random
from functools import lru_cache
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_IMG_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def slugify(name: str) -> str:
    return "-".join(name.lower().replace("/", " ").split())


def _data_uri(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def _svg_uri(svg: str) -> str:
    return _data_uri(svg.encode("utf-8"), "image/svg+xml")


def _photo_override(stem: Path) -> str | None:
    for ext, mime in _IMG_TYPES.items():
        p = stem.with_suffix(ext)
        if p.exists():
            return _data_uri(p.read_bytes(), mime)
    return None


# ---------------------------------------------------------------------------
# Logo
# ---------------------------------------------------------------------------
LOGO_LEAF_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 40" width="40" height="34">
<path d="M22 37 C 8 34 2 22 6 6 C 18 8 27 18 22 37 Z" fill="#2E7D32"/>
<path d="M24 37 C 26 22 34 10 46 8 C 48 24 38 35 24 37 Z" fill="#66BB6A"/>
<path d="M22 36 C 18 26 13 17 8 10" stroke="#C8E6C9" stroke-width="1.4" fill="none" stroke-linecap="round"/>
<path d="M25 36 C 30 26 36 17 43 11" stroke="#E8F5E9" stroke-width="1.4" fill="none" stroke-linecap="round"/>
</svg>"""


def logo_img(light: bool = False, height: int = 34) -> str:
    """<img> tag for the leaf logo (st.html strips inline <svg>)."""
    svg = LOGO_LEAF_SVG.replace("#2E7D32", "#A5D6A7") if light else LOGO_LEAF_SVG
    return f'<img src="{_svg_uri(svg)}" alt="" style="height:{height}px;width:auto;display:block">'


# ---------------------------------------------------------------------------
# Hero landscape: tea terraces at sunrise
# ---------------------------------------------------------------------------
def _hill(points, base=560):
    d = f"M{points[0][0]},{points[0][1]} "
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        cx = (x0 + x1) / 2
        d += f"Q{x0 + (x1 - x0) * 0.25},{y0} {cx},{(y0 + y1) / 2} T{x1},{y1} "
    return d + f"L{points[-1][0]},{base} L{points[0][0]},{base} Z"


def _terrace_rows(rng, y_top, y_bottom, rows, amp, phase, color, light):
    out = []
    for i in range(rows):
        t = i / max(rows - 1, 1)
        y = y_top + (y_bottom - y_top) * (t ** 1.25)
        w = 9 + 10 * t
        a = amp * (0.6 + 0.6 * t)
        d = f"M-40,{y:.1f} "
        for x in range(-40, 1681, 80):
            yy = y + a * math.sin(x / 260 + phase + i * 0.22)
            d += f"L{x},{yy:.1f} "
        out.append(f'<path d="{d}" stroke="{color}" stroke-width="{w:.1f}" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
        out.append(f'<path d="{d}" stroke="{light}" stroke-width="{w * 0.35:.1f}" fill="none" stroke-linecap="round" '
                   f'stroke-linejoin="round" transform="translate(0,{-w * 0.3:.1f})" opacity="0.7"/>')
    return "".join(out)


def _leaf_shape(cx, cy, length, angle, fill, vein):
    return (
        f'<g transform="translate({cx},{cy}) rotate({angle})">'
        f'<path d="M0,0 C {length * 0.25},{-length * 0.28} {length * 0.75},{-length * 0.26} {length},0 '
        f'C {length * 0.75},{length * 0.26} {length * 0.25},{length * 0.28} 0,0 Z" fill="{fill}"/>'
        f'<path d="M0,0 L{length * 0.97},0" stroke="{vein}" stroke-width="{length * 0.018:.1f}" opacity="0.8"/>'
        + "".join(
            f'<path d="M{length * f:.0f},0 Q{length * (f + 0.08):.0f},{s * length * 0.1:.0f} {length * (f + 0.14):.0f},{s * length * 0.17:.0f}" '
            f'stroke="{vein}" stroke-width="{length * 0.009:.1f}" fill="none" opacity="0.6"/>'
            for f in (0.18, 0.34, 0.5, 0.66) for s in (-1, 1)
        )
        + "</g>"
    )


@lru_cache(maxsize=1)
def hero_background() -> str:
    """CSS url() value for the home banner."""
    photo = _photo_override(ASSETS_DIR / "hero")
    if photo:
        return f'url("{photo}")'

    rng = random.Random(7)
    trees = "".join(
        f'<g transform="translate({x},{y})"><rect x="-2" y="0" width="4" height="{h * 0.9:.0f}" fill="#4a6b3a"/>'
        f'<ellipse cx="0" cy="0" rx="{h * 0.9:.0f}" ry="{h * 0.45:.0f}" fill="#5f8a47"/>'
        f'<ellipse cx="{h * 0.3:.0f}" cy="{-h * 0.15:.0f}" rx="{h * 0.55:.0f}" ry="{h * 0.3:.0f}" fill="#6f9a52"/></g>'
        for x, y, h in [(560, 268, 22), (690, 250, 30), (845, 262, 20), (960, 244, 26), (1240, 262, 22)]
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1600 560" preserveAspectRatio="xMidYMid slice">
<defs>
 <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#b9d3a8"/><stop offset="0.55" stop-color="#e9e6c2"/><stop offset="1" stop-color="#d9e4b8"/>
 </linearGradient>
 <radialGradient id="sun" cx="0.72" cy="0.3" r="0.35">
  <stop offset="0" stop-color="#fff8dc" stop-opacity="1"/><stop offset="0.35" stop-color="#fff1c1" stop-opacity="0.6"/>
  <stop offset="1" stop-color="#fff1c1" stop-opacity="0"/>
 </radialGradient>
 <linearGradient id="mist" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#ffffff" stop-opacity="0"/><stop offset="0.6" stop-color="#ffffff" stop-opacity="0.3"/><stop offset="1" stop-color="#ffffff" stop-opacity="0"/>
 </linearGradient>
</defs>
<rect width="1600" height="560" fill="url(#sky)"/>
<rect width="1600" height="560" fill="url(#sun)"/>
<path d="{_hill([(-50, 210), (250, 150), (520, 200), (760, 140), (1000, 190), (1300, 130), (1650, 190)])}" fill="#9bb98a" opacity="0.75"/>
<path d="{_hill([(-50, 250), (300, 205), (600, 255), (900, 215), (1200, 250), (1650, 215)])}" fill="#7fa86a"/>
<rect y="200" width="1600" height="90" fill="url(#mist)"/>
{trees}
<path d="{_hill([(-50, 300), (400, 270), (800, 300), (1200, 275), (1650, 300)])}" fill="#5c9442"/>
{_terrace_rows(rng, 300, 380, 7, 10, 0.4, "#3f7d2f", "#7cb35a")}
<path d="{_hill([(-50, 390), (500, 365), (1000, 395), (1650, 370)])}" fill="#3f7f2e"/>
{_terrace_rows(rng, 392, 560, 8, 16, 1.6, "#2b6a22", "#6aa84a")}
{_leaf_shape(20, 520, 210, -28, "#4f9a2f", "#2f6b1e")}
{_leaf_shape(70, 560, 170, -58, "#6cb33a", "#3a7a22")}
{_leaf_shape(1590, 520, 220, -152, "#5aa634", "#2f6b1e")}
{_leaf_shape(1560, 560, 160, -118, "#7cc142", "#3a7a22")}
{_leaf_shape(1180, 560, 150, -70, "#6ab23c", "#346f1f")}
</svg>"""
    return f'url("{_svg_uri(svg)}")'


# ---------------------------------------------------------------------------
# Disease leaf illustrations
# ---------------------------------------------------------------------------
_LEAF_PATH = "M20,95 C 45,30 120,10 190,30 C 175,95 110,150 20,95 Z"


def _blob(rng, cx, cy, r, fill, stroke=None, sw=0, wobble=0.35, n=9):
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        rr = r * (1 + rng.uniform(-wobble, wobble))
        pts.append((cx + rr * math.cos(a), cy + rr * 0.8 * math.sin(a)))
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f} "
    for i in range(n):
        p1 = pts[(i + 1) % n]
        p0 = pts[i]
        d += f"Q{p0[0]:.1f},{p0[1]:.1f} {(p0[0] + p1[0]) / 2:.1f},{(p0[1] + p1[1]) / 2:.1f} "
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<path d="{d}Z" fill="{fill}"{st}/>'


def _on_leaf(rng):
    """Random point inside the leaf shape (roughly)."""
    while True:
        x, y = rng.uniform(35, 180), rng.uniform(32, 110)
        t = (x - 20) / 170
        top = 95 - 75 * math.sin(math.pi * t ** 0.85) * 0.95
        bottom = 95 - 10 * t + 30 * math.sin(math.pi * t) * (1 - t)
        if top + 6 < y < bottom - 4:
            return x, y


def _spots(kind: str, rng) -> str:
    out = []
    if kind == "tea-algal-leaf-spot":
        for _ in range(26):
            x, y = _on_leaf(rng)
            out.append(_blob(rng, x, y, rng.uniform(2.5, 6), "#d9682b", "#a33f14", 1, 0.25, 7))
    elif kind == "brown-blight":
        for _ in range(4):
            x, y = _on_leaf(rng)
            out.append(_blob(rng, x, y, rng.uniform(13, 22), "#7a4a24", "#3d2410", 3, 0.4, 10))
            out.append(_blob(rng, x, y, rng.uniform(5, 9), "#a0703c", None, 0, 0.4, 8))
    elif kind == "gray-blight":
        for _ in range(3):
            x, y = _on_leaf(rng)
            out.append(_blob(rng, x, y, rng.uniform(16, 24), "#cfc6b8", "#4b3a2a", 3.5, 0.45, 11))
            for _ in range(6):
                out.append(f'<circle cx="{x + rng.uniform(-10, 10):.1f}" cy="{y + rng.uniform(-7, 7):.1f}" r="1.3" fill="#3a3a3a"/>')
    elif kind == "helopeltis":
        for _ in range(5):
            cx, cy = _on_leaf(rng)
            for _ in range(7):
                out.append(_blob(rng, cx + rng.uniform(-12, 12), cy + rng.uniform(-8, 8),
                                 rng.uniform(1.8, 3.6), "#3b2414", "#a86f3d", 1.2, 0.3, 6))
    elif kind == "red-spider":
        out.append('<path d="' + _LEAF_PATH + '" fill="#b5652f" opacity="0.28"/>')
        for _ in range(170):
            x, y = _on_leaf(rng)
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rng.uniform(0.6, 1.4):.1f}" fill="#f3e27a"/>')
    elif kind == "green-mirid-bug":
        out.append('<path d="M150,28 C 175,30 190,30 190,30 C 182,62 168,80 150,90 C 160,70 150,45 150,28 Z" fill="#8a5a2b" opacity="0.85"/>')
        for _ in range(3):
            x, y = _on_leaf(rng)
            out.append(_blob(rng, x, y, rng.uniform(8, 12), "#9b6a35", "#5e3a17", 2, 0.5, 9))
        for _ in range(4):
            x, y = _on_leaf(rng)
            out.append(_blob(rng, x, y, rng.uniform(2, 3.5), "#20381a", None, 0, 0.3, 6))
    return "".join(out)


@lru_cache(maxsize=None)
def disease_image(name: str) -> str:
    """data: URI for a disease thumbnail (photo if provided, else an SVG illustration)."""
    slug = slugify(name)
    photo = _photo_override(ASSETS_DIR / "diseases" / slug)
    if photo:
        return photo

    rng = random.Random(slug)
    bokeh = "".join(
        f'<circle cx="{rng.uniform(0, 220):.0f}" cy="{rng.uniform(0, 170):.0f}" r="{rng.uniform(8, 26):.0f}" '
        f'fill="#9ccc65" opacity="{rng.uniform(0.08, 0.22):.2f}"/>'
        for _ in range(9)
    )
    veins = "".join(
        f'<path d="M{x},{95 - (x - 20) * 0.38:.0f} Q{x + 18},{95 - (x - 20) * 0.38 + s * 14:.0f} {x + 26},{95 - (x - 20) * 0.38 + s * 30:.0f}" '
        f'stroke="#c5e1a5" stroke-width="1.2" fill="none" opacity="0.55"/>'
        for x in (45, 72, 100, 128, 152) for s in (-1, 1)
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 170">
<defs>
 <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#1f3d1a"/><stop offset="1" stop-color="#4b7a35"/></linearGradient>
 <linearGradient id="lf" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#8bc34a"/><stop offset="1" stop-color="#4c8c2b"/></linearGradient>
 <clipPath id="clip"><path d="{_LEAF_PATH}"/></clipPath>
</defs>
<rect width="220" height="170" fill="url(#bg)"/>{bokeh}
<g transform="translate(6,12)">
 <path d="{_LEAF_PATH}" fill="url(#lf)" stroke="#33691e" stroke-width="2"/>
 <g clip-path="url(#clip)">{veins}{_spots(slug, rng)}
  <path d="M40,60 C 80,30 130,22 170,30" stroke="#ffffff" stroke-width="6" fill="none" opacity="0.12" stroke-linecap="round"/>
 </g>
 <path d="M20,95 C 80,70 140,45 190,30" stroke="#dcedc8" stroke-width="2" fill="none" opacity="0.8"/>
 <path d="M20,95 L4,104" stroke="#5d7f2f" stroke-width="3" stroke-linecap="round"/>
</g>
</svg>"""
    return _svg_uri(svg)


@lru_cache(maxsize=None)
def corner_leaves(faint: bool = False) -> str:
    """CSS url() with a sprig of tea leaves, for decorating card corners."""
    if faint:
        leaves = (_leaf_shape(10, 150, 120, -40, "#c8e6c9", "#a5d6a7")
                  + _leaf_shape(50, 160, 90, -75, "#dcedc8", "#c5e1a5"))
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 160">{leaves}</svg>'
    else:
        leaves = (
            '<path d="M260,40 C 200,120 120,170 0,200 L260,200 Z" fill="#7cb342"/>'
            '<path d="M260,80 C 210,140 150,180 60,200 L260,200 Z" fill="#558b2f"/>'
            + _leaf_shape(150, 200, 95, -62, "#8bc34a", "#33691e")
            + _leaf_shape(190, 200, 120, -88, "#689f38", "#33691e")
            + _leaf_shape(205, 175, 70, -30, "#9ccc65", "#33691e")
        )
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 260 200">{leaves}</svg>'
    return f'url("{_svg_uri(svg)}")'
