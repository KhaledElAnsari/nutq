"""Rebuild every نطق logo SVG from the fonts in ./fonts.

Usage:
    pip install fonttools uharfbuzz
    python build.py            # writes SVGs into ../logo/svg/

PNG exports (needs librsvg's `rsvg-convert`):
    python build.py --png      # also writes ../logo/png/ and ../web/ icons

All text is converted to outlines, so the output SVGs need no fonts.
"""
import io, os, subprocess, sys
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.boundsPen import BoundsPen

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "fonts")
ROOT = os.path.dirname(HERE)
SVG_OUT = os.path.join(ROOT, "logo", "svg")

# ---- brand tokens (keep in sync with ../tokens/) ----
NAVY = "#0B1224"
WHITE = "#FFFFFF"
TAG_ON_DARK = "#94A3B8"
TAG_ON_LIGHT = "#475569"
BUBBLE_STOPS = ("#38BDF8", "#3B82F6", "#8B5CF6")  # diagonal, top-left -> bottom-right
TAGLINE = "Arabic Text to Speech"
WORDMARK = "نطق"

# Speech bubble, 200x200 units.
BUB = ('M 46 18 H 154 A 30 30 0 0 1 184 48 V 128 A 30 30 0 0 1 154 158 H 74 '
       'L 38 186 L 44 156 A 30 30 0 0 1 16 128 V 48 A 30 30 0 0 1 46 18 Z')


def load(path):
    """Load a font for both fontTools (outlines) and HarfBuzz (Arabic shaping)."""
    f = TTFont(path)
    f.flavor = None
    buf = io.BytesIO()
    f.save(buf)
    data = buf.getvalue()
    return TTFont(io.BytesIO(data)), hb.Font(hb.Face(data))


rak, rak_hb = load(os.path.join(FONTS, "rakkas-arabic-400-normal.woff"))
rp4, _ = load(os.path.join(FONTS, "readex-pro-latin-400-normal.woff"))


# ---- Latin text (tagline): simple per-glyph layout ----
def latin_path(font, txt, size, x, baseline, tracking=0.0):
    s = size / font["head"].unitsPerEm
    gs, cmap, out = font.getGlyphSet(), font.getBestCmap(), []
    for ch in txt:
        g = cmap[ord(ch)]
        sp = SVGPathPen(gs)
        gs[g].draw(TransformPen(sp, (s, 0, 0, -s, x, baseline)))
        out.append(sp.getCommands())
        x += font["hmtx"][g][0] * s + tracking
    return " ".join(out), x


def latin_width(font, txt, size, tracking=0.0):
    _, end = latin_path(font, txt, size, 0, 0, tracking)
    return end - tracking


def tagline(cx, baseline, size, color):
    tr = size * 0.16
    w = latin_width(rp4, TAGLINE, size, tr)
    d, _ = latin_path(rp4, TAGLINE, size, cx - w / 2, baseline, tr)
    return f'<path d="{d}" fill="{color}"></path>'


# ---- Arabic text: shaped with HarfBuzz so letters join ----
# The Rakkas build from @fontsource ships ق without its dots, so we add the
# font's own two-dot glyph (uniFBB4) above it. Rakkas draws it as a short dash.
QAF_WITHOUT_DOTS = {"uniFED6", "uni0642"}


def shape(txt):
    buf = hb.Buffer()
    buf.add_str(txt)
    buf.guess_segment_properties()
    hb.shape(rak_hb, buf)
    order = rak.getGlyphOrder()
    return [(order[i.codepoint], p.x_advance, p.x_offset, p.y_offset)
            for i, p in zip(buf.glyph_infos, buf.glyph_positions)]


def glyph_bounds(g):
    gs = rak.getGlyphSet()
    bp = BoundsPen(gs)
    gs[g].draw(bp)
    return bp.bounds


def arabic_draw(pen_factory, txt, size, x, baseline):
    s = size / rak["head"].unitsPerEm
    gs = rak.getGlyphSet()
    dots = glyph_bounds("uniFBB4")
    pen_x = 0
    for g, adv, xo, yo in shape(txt):  # visual left-to-right order
        ox, oy = x + (pen_x + xo) * s, baseline - yo * s
        gs[g].draw(TransformPen(pen_factory(), (s, 0, 0, -s, ox, oy)))
        if g in QAF_WITHOUT_DOTS:
            b = glyph_bounds(g)
            tx = b[0] + (b[2] - b[0]) * 0.42 - (dots[0] + dots[2]) / 2
            ty = b[3] + 70 - dots[1]
            gs["uniFBB4"].draw(TransformPen(pen_factory(), (s, 0, 0, -s, ox + tx * s, oy - ty * s)))
        pen_x += adv


def arabic_path(txt, size, x, baseline):
    gs = rak.getGlyphSet()
    pens = []

    def make():
        pens.append(SVGPathPen(gs))
        return pens[-1]

    arabic_draw(make, txt, size, x, baseline)
    return " ".join(p.getCommands() for p in pens)


def arabic_bounds(txt, size):
    bp = BoundsPen(rak.getGlyphSet())
    arabic_draw(lambda: bp, txt, size, 0, 0)
    return bp.bounds


def arabic_fit(txt, size, cx=None, x_left=None, cy=0):
    """Place text by its visual box: centred on cx, or starting at x_left."""
    x0, y0, x1, y1 = arabic_bounds(txt, size)
    x = (cx - (x0 + x1) / 2) if cx is not None else (x_left - x0)
    return arabic_path(txt, size, x, cy - (y0 + y1) / 2), x1 - x0


# ---- the mark: white ن inside the gradient bubble ----
def noon_path():
    gs = rak.getGlyphSet()
    g = rak.getBestCmap()[ord("ن")]
    bp = BoundsPen(gs)
    gs[g].draw(bp)
    x0, y0, x1, y1 = bp.bounds
    s = 92 / (y1 - y0)  # ن is 92 units tall inside the 200-unit bubble
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    sp = SVGPathPen(gs)
    gs[g].draw(TransformPen(sp, (s, 0, 0, -s, 100 - cx * s, 88 + cy * s)))
    return sp.getCommands()


NOON = noon_path()


def grad(id_):
    a, b, c = BUBBLE_STOPS
    return (f'<linearGradient id="{id_}" x1="0" y1="0" x2="1" y2="1">'
            f'<stop offset="0" stop-color="{a}"></stop><stop offset="0.5" stop-color="{b}"></stop>'
            f'<stop offset="1" stop-color="{c}"></stop></linearGradient>')


def mark_g(id_):
    return f'<path d="{BUB}" fill="url(#{id_})"></path><path d="{NOON}" fill="{WHITE}"></path>'


def svg_mark(px=512, bg=None, pad=0):
    b = f'<rect width="200" height="200" fill="{bg}"></rect>' if bg else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{px}" height="{px}" viewBox="0 0 200 200" '
            f'role="img" aria-label="نطق logo mark"><defs>{grad("m")}</defs>{b}'
            f'<g transform="translate({pad} {pad}) scale({(200 - 2 * pad) / 200})">{mark_g("m")}</g></svg>')


def svg_square(bg=NAVY, dark=True):
    d, _ = arabic_fit(WORDMARK, 120, cx=300, cy=405)
    word = WHITE if dark else NAVY
    t = tagline(300, 500, 18, TAG_ON_DARK if dark else TAG_ON_LIGHT)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600" '
            f'role="img" aria-label="نطق, {TAGLINE}"><defs>{grad("f")}</defs>'
            f'<rect width="600" height="600" fill="{bg}"></rect>'
            f'<g transform="translate(180 72) scale(1.2)">{mark_g("f")}</g>'
            f'<path d="{d}" fill="{word}"></path>{t}</svg>')


def svg_horizontal(bg=NAVY, dark=True):
    W, H, markw, gap = 1080, 420, 240, 48
    _, ww = arabic_fit(WORDMARK, 150, cx=0)
    tw = latin_width(rp4, TAGLINE, 20, 20 * 0.16)
    x0 = (W - (markw + gap + max(ww, tw))) / 2
    bx = x0 + markw + gap + max(ww, tw) / 2  # centre line of the text block
    d, _ = arabic_fit(WORDMARK, 150, cx=bx, cy=180)
    dt, _ = latin_path(rp4, TAGLINE, 20, bx - tw / 2, 282, 20 * 0.16)
    word = WHITE if dark else NAVY
    tag = TAG_ON_DARK if dark else TAG_ON_LIGHT
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'role="img" aria-label="نطق, {TAGLINE}"><defs>{grad("h")}</defs>'
            f'<rect width="{W}" height="{H}" fill="{bg}"></rect>'
            f'<g transform="translate({x0:.1f} 90) scale(1.2)">{mark_g("h")}</g>'
            f'<path d="{d}" fill="{word}"></path><path d="{dt}" fill="{tag}"></path></svg>')


def main():
    os.makedirs(SVG_OUT, exist_ok=True)
    files = {
        "nutqtts-mark.svg": svg_mark(),
        "nutqtts-avatar.svg": svg_mark(bg=NAVY, pad=22),
        "nutqtts-logo.svg": svg_square(),
        "nutqtts-logo-light.svg": svg_square(bg=WHITE, dark=False),
        "nutqtts-horizontal.svg": svg_horizontal(),
        "nutqtts-horizontal-light.svg": svg_horizontal(bg=WHITE, dark=False),
    }
    for name, svg in files.items():
        with open(os.path.join(SVG_OUT, name), "w", encoding="utf-8") as fh:
            fh.write(svg)
        print("wrote", os.path.join("logo", "svg", name))

    if "--png" in sys.argv:
        png, web = os.path.join(ROOT, "logo", "png"), os.path.join(ROOT, "web")
        os.makedirs(png, exist_ok=True)
        os.makedirs(web, exist_ok=True)
        jobs = [
            ("nutqtts-mark.svg", 1024, 1024, png, "nutqtts-mark-1024.png"),
            ("nutqtts-avatar.svg", 512, 512, png, "nutqtts-avatar-512.png"),
            ("nutqtts-logo.svg", 1200, 1200, png, "nutqtts-logo-1200.png"),
            ("nutqtts-logo-light.svg", 1200, 1200, png, "nutqtts-logo-light-1200.png"),
            ("nutqtts-horizontal.svg", 2160, 840, png, "nutqtts-horizontal-2160.png"),
            ("nutqtts-horizontal-light.svg", 2160, 840, png, "nutqtts-horizontal-light-2160.png"),
            ("nutqtts-avatar.svg", 180, 180, web, "apple-touch-icon.png"),
            ("nutqtts-avatar.svg", 192, 192, web, "icon-192.png"),
            ("nutqtts-avatar.svg", 512, 512, web, "icon-512.png"),
            ("nutqtts-mark.svg", 32, 32, web, "favicon-32.png"),
            ("nutqtts-mark.svg", 16, 16, web, "favicon-16.png"),
        ]
        for src, w, h, outdir, name in jobs:
            subprocess.run(["rsvg-convert", "-w", str(w), "-h", str(h),
                            os.path.join(SVG_OUT, src), "-o", os.path.join(outdir, name)], check=True)
            print("wrote", os.path.relpath(os.path.join(outdir, name), ROOT))


if __name__ == "__main__":
    main()
