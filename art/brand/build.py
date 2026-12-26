"""Draws the logo and crests as SVG, checks the colours, and saves PNGs with Chrome.

Run: python3 build.py [CHROME]
Needs numpy and fonttools. Without the path to Chrome it only writes the SVGs.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = pathlib.Path(__file__).parent
COLORS = json.loads((HERE / "colors.json").read_text())
BONE, STONE, ANTLER = COLORS["bone"], COLORS["stone"], COLORS["antler"]
BARROW, FIRE = COLORS["barrow"], COLORS["barrow fire"]
PALE_ANTLER = "#dcb67c"


# Shapes. All coordinates count down from the top left, and a mark is 200 wide and high.
def path(points, fill, round_by=0):
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points) + "Z"
    edge = f' stroke="{fill}" stroke-width="{round_by}" stroke-linejoin="round"' if round_by else ""
    return f'<path d="{d}" fill="{fill}"{edge}/>'


def tine(points, start, end, fill, side=0.0, share=1.0):
    """A branch along a cubic curve that thins from `start` to `end`. With `share`, only
    a strip of that part of its width, moved towards one `side`."""
    p = np.array(points, float)
    t = np.linspace(0, 1, 22)[:, None]
    at = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
    along = np.gradient(at, axis=0)
    across = np.stack([-along[:, 1], along[:, 0]], 1) / np.linalg.norm(along, axis=1)[:, None]
    half = (start + (end - start) * t**1.3) / 2
    middle = at + across * half * side
    return path(np.vstack([middle + across * half * share, (middle - across * half * share)[::-1]]), fill)


ANTLERS = [
    (((108, 112), (150, 112), (182, 72), (158, 6)), 17, 3),
    (((153, 88), (170, 84), (186, 66), (190, 42)), 11, 2.5),
    (((165, 54), (176, 46), (184, 30), (182, 10)), 9.5, 2.5),
    (((138, 102), (149, 90), (149, 74), (142, 54)), 10, 2.5),
]


def antlers(color, light=None, dark=None):
    out = ""
    for left in (False, True):
        turn = lambda ps: [(200 - x, y) if left else (x, y) for x, y in ps]
        out += "".join(tine(turn(ps), a, b, color) for ps, a, b in ANTLERS)
        if light:
            # Light comes from the upper left.
            for ps, a, b in ANTLERS:
                out += tine(turn(ps), a, b, dark, 0.62, 0.38)
                out += tine(turn(ps), a, b, light, -0.66, 0.22)
    return out


# From the bottom up: the whole stone, its shaded end, its lit top.
STONES = [
    ("18,182 14,160 34,145 122,142 176,147 186,168 176,182", "142,144 176,147 186,168 176,182 132,182 152,164",
     "34,145 122,142 142,144 120,152 44,155"),
    ("46,133 38,116 56,106 146,107 168,116 162,133", "134,107 146,107 168,116 162,133 122,133 140,120",
     "56,106 134,107 122,114 62,114"),
    ("56,96 48,81 66,71 126,72 142,82 134,96", "112,72 126,72 142,82 134,96 102,96 118,84",
     "66,71 112,72 100,79 70,79"),
]
KEEP = "72,60 74,22 86,22 86,34 94,34 94,20 107,20 107,34 115,34 115,22 127,22 130,60"
KEEP_SHADE = "110,60 109,38 115,34 115,22 127,22 130,60"
DOOR = "85,186 85,168 92,156 109,156 116,168 116,186"


def part(text, fill, round_by=3.7):
    points = np.array([[float(n) for n in p.split(",")] for p in text.split()])
    return path(points * 0.74 + (26, 60), fill, round_by)


def cairn(color, light=None, shade=None, gap=False):
    out = part("64,64 66,14 134,14 138,64 150,82 140,100 52,100 40,82 60,66", color, 7) if gap else ""
    for stone, end, top in STONES:
        out += part(stone, color)
        if light:
            out += part(end, shade) + part(top, light)
    return out + part(KEEP, color) + (part(KEEP_SHADE, shade) if light else "")


def mark(antler, stone):
    """Each has a main colour, then none or its light and dark. The gap around the keep and
    the door are real holes, so it works on any ground."""
    box = 'maskUnits="userSpaceOnUse" x="0" y="0" width="200" height="200"'
    white = '<rect width="200" height="200" fill="#fff"/>'
    return (
        f'<mask id="gap" {box}>{white}{cairn("#000000", gap=True)}</mask><mask id="door" {box}>{white}{part(DOOR, "#000000", 0)}</mask>'
        f'<g mask="url(#gap)">{antlers(*antler)}</g><g mask="url(#door)">{cairn(*stone)}</g>'
    )


def small_mark(stone, antler, ground):
    """For 32 pixels and fewer: 32 units wide, on whole units."""
    bend = "M18 20 C25.5 19 27.5 12 25 2.5 M26 12.5 Q29.5 10 29.5 5.5"
    out = "".join(
        f'<path d="{bend}" fill="none" stroke="{antler}" stroke-width="3" stroke-linecap="round"{turn}/>'
        for turn in ("", ' transform="matrix(-1 0 0 1 32 0)"')
    )
    out += path([(10, 23), (10, 9), (22, 9), (22, 23)], ground)
    keep = [(11, 22), (11, 10), (14, 10), (14, 13), (15, 13), (15, 10), (17, 10), (17, 13), (18, 13), (18, 10), (21, 10), (21, 22)]
    out += path(keep, stone) + path([(5, 30), (4, 26), (7, 23), (25, 23), (28, 26), (27, 30)], stone)
    return out + path([(14, 30), (14, 26), (15, 25), (17, 25), (18, 26), (18, 30)], ground)


# Lettering, as outlines so that nobody needs the font to see the logo.
FONT = TTFont(HERE / "fonts/AlmendraSC-Regular.ttf")


def word(text, height, color, spacing=0.02):
    """With capitals this high. Returns the shape and its width; its feet are at 0."""
    glyphs, names, unit = FONT.getGlyphSet(), FONT.getBestCmap(), FONT["head"].unitsPerEm
    bounds = FONT["glyf"][names[ord("C")]]
    scale = height / bounds.yMax
    x, pen = 0.0, SVGPathPen(glyphs, lambda n: f"{n:.1f}")
    for letter in text:
        glyph = glyphs[names[ord(letter)]]
        glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, 0)))
        x += (glyph.width + spacing * unit) * scale
    return f'<path d="{pen.getCommands()}" fill="{color}"/>', x - spacing * unit * scale


def at(x, y, body, scale=1):
    return f'<g transform="translate({x:.1f} {y:.1f}) scale({scale:.4f})">{body}</g>'


def svg(width, height, body, title, ground=None):
    back = f'<rect width="{width:.0f}" height="{height:.0f}" fill="{ground}"/>' if ground else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" role="img">'
        f"<title>{title}</title>{back}{body}</svg>\n"
    )


def logos():
    out = {}
    for name, color, antler, stone in [
        ("on-dark", BONE, (ANTLER, PALE_ANTLER, "#8f683a"), (BONE, "#fffaf0", STONE)),
        ("on-light", BARROW, ("#8f683a", "#b98d52", "#6d4d28"), ("#3c423a", "#6d7565", "#22271f")),
        ("black", "#000000", ("#000000",), ("#000000",)),
        ("white", "#ffffff", ("#ffffff",), ("#ffffff",)),
    ]:
        drawn = mark(antler, stone)
        out[f"mark-{name}"] = svg(200, 200, drawn, "Cairnhold")
        letters, width = word("Cairnhold", 74, color)
        out[f"wide-{name}"] = svg(236 + width + 14, 200, drawn + at(236, 144, letters), "Cairnhold")
        letters, width = word("Cairnhold", 58, color)
        total = max(width, 200) + 24
        out[f"stacked-{name}"] = svg(total, 306, at(total / 2 - 100, 4, drawn) + at((total - width) / 2, 284, letters), "Cairnhold")
        letters, width = word("Cairnhold", 74, color)
        out[f"word-{name}"] = svg(width + 16, 112, at(8, 92, letters), "Cairnhold")
    return out


def valemark():
    """A bridge and a lance over the river, as on their shields."""
    teal, gold, ivory = COLORS["valemark teal"], COLORS["valemark gold"], "#f3ecd8"
    shield = "M100 6 C132 22 164 28 188 28 C192 110 168 186 100 234 C32 186 8 110 12 28 C36 28 68 22 100 6Z"
    wave = lambda y: f'<path d="M-4 {y} q17 -17 34 0 t34 0 t34 0 t34 0 t34 0 t34 0" fill="none" stroke="{ivory}" stroke-width="7"/>'
    bridge = (
        f'<path d="M-4 122 C40 100 160 100 204 122 V152 H176 V146 C176 126 148 126 148 146 V152 H124 V144 C124 118 76 118 76 144 V152 H52 V146 '
        f'C52 126 24 126 24 146 V152 H-4Z" fill="{gold}"/><path d="M-4 122 C40 100 160 100 204 122" fill="none" stroke="#e8c98a" stroke-width="5"/>'
    )
    lance = (
        f'<path d="M96 60 H104 V112 H96Z" fill="{teal}"/><path d="M100 22 L113 50 L100 68 L87 50Z" fill="{teal}"/>'
        f'<path d="M100 22 L113 50 L100 68Z" fill="#12524d"/><path d="M106 72 L150 78 L136 88 L150 99 L106 98Z" fill="{teal}"/>'
    )
    body = (
        f'<clipPath id="s"><path d="{shield}"/></clipPath><g clip-path="url(#s)"><rect width="200" height="240" fill="{ivory}"/>'
        f'<rect y="152" width="200" height="90" fill="{teal}"/>{lance}{bridge}{wave(174)}{wave(196)}{wave(218)}</g>'
        f'<path d="{shield}" fill="none" stroke="{gold}" stroke-width="9" stroke-linejoin="round"/>'
    )
    return svg(200, 240, body, "The Valemark")


def hollow_court():
    """A stag's skull with fire in its eyes, on a barrow stone."""
    stone = "M20 230 L10 92 C12 44 50 8 98 6 C150 6 186 42 190 90 L182 228 L146 236 L58 235Z"
    half = [(100, 98), (118, 100), (127, 112), (126, 126), (117, 140), (114, 160), (116, 184), (110, 202), (100, 206)]
    skull = half + [(200 - x, y) for x, y in half[::-1]]
    dark = [(100, 98), (118, 100), (127, 112), (126, 126), (117, 140), (114, 160), (116, 184), (110, 202), (100, 206), (104, 170), (106, 130)]
    branches = [
        (((108, 104), (134, 102), (160, 78), (148, 26)), 12, 2.5),
        (((143, 84), (158, 80), (170, 68), (172, 50)), 8.5, 2),
        (((151, 60), (160, 54), (164, 44), (162, 32)), 7, 2),
        (((128, 98), (134, 86), (132, 74), (126, 60)), 7.5, 2),
    ]
    horns = eyes = ""
    for left in (False, True):
        turn = lambda ps: [(200 - x, y) if left else (x, y) for x, y in ps]
        for ps, a, b in branches:
            horns += tine(turn(ps), a, b, ANTLER) + tine(turn(ps), a, b, PALE_ANTLER, -0.62, 0.25)
        eyes += path(turn([(104, 122), (114, 114), (121, 120), (117, 130), (108, 131)]), BARROW, 2)
        eyes += path(turn([(109, 123), (114, 119), (117, 122), (114, 127)]), FIRE, 2)
        eyes += path(turn([(102, 174), (108, 184), (107, 196), (102, 192)]), BARROW)
    body = (
        f'<path d="{stone}" fill="{COLORS["deep moss"]}"/><path d="M190 90 L182 228 L146 236 L150 120 C152 70 140 30 112 7 C156 12 187 46 190 90Z" fill="#2f3b1d"/>'
        f'<path d="{stone}" fill="none" stroke="{COLORS["moss"]}" stroke-width="8" stroke-linejoin="round"/>'
        f"{horns}{path(skull, BONE, 3)}{path(dark, STONE, 3)}{eyes}"
    )
    return svg(200, 240, at(3, 1, body, 0.97), "The Hollow Court")


# Colour checks.
def linear(color):
    c = np.array([int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def contrast(a, b):
    a, b = sorted(float(linear(c) @ (0.2126, 0.7152, 0.0722)) for c in (a, b))
    return (b + 0.05) / (a + 0.05)


# How people without one kind of cone see (Machado and others, 2009, full strength).
SIGHT = {
    "full": np.eye(3),
    "no red": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "no green": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "no blue": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def lab(rgb):
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    x = m @ np.clip(rgb, 0, 1) / (0.9505, 1, 1.089)
    f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


# Text on its ground, and the least contrast it needs.
TEXT = [("bone", "barrow", 7), ("barrow", "bone", 7), ("barrow", "barrow fire", 4.5), ("bone", "deep moss", 4.5),
        ("bone", "moss", 4.5), ("barrow", "antler", 4.5), ("barrow fire", "barrow", 4.5)]
# What must be told apart at a glance: the two sides, and states on a dark panel.
APART = [("valemark teal", "barrow fire"), ("valemark teal", "antler"), ("bone", "barrow fire"), ("moss", "barrow fire")]


def check():
    for text, ground, least in TEXT:
        ratio = contrast(COLORS[text], COLORS[ground])
        print(f"{text} on {ground}: {ratio:.1f}, needs {least}")
        assert ratio >= least
    for a, b in APART:
        gaps = {who: np.linalg.norm(lab(m @ linear(COLORS[a])) - lab(m @ linear(COLORS[b]))) for who, m in SIGHT.items()}
        print(f"{a} and {b}:", ", ".join(f"{who} {gap:.0f}" for who, gap in gaps.items()))
        assert min(gaps.values()) > 20


def save_png(chrome, source, target, width, height):
    page = f'<style>body{{margin:0}}svg{{display:block;width:{width}px;height:{height}px}}</style>{source}'
    with tempfile.TemporaryDirectory() as folder:
        file = pathlib.Path(folder) / "page.html"
        file.write_text(page)
        # Chrome won't make a window this small, so the picture is cut from a larger one.
        subprocess.run([chrome, "--headless=new", f"--user-data-dir={folder}/profile", "--hide-scrollbars",
                        "--default-background-color=00000000", f"--window-size={width},{height}",
                        f"--screenshot={target}", file.as_uri()], check=True, capture_output=True, timeout=60)


def main():
    check()
    files = {f"logo/{name}": text for name, text in logos().items()}
    files["logo/small"] = svg(32, 32, small_mark(BONE, PALE_ANTLER, COLORS["deep moss"]), "Cairnhold", COLORS["deep moss"])
    files["crests/valemark"] = valemark()
    files["crests/hollow-court"] = hollow_court()
    for name, text in files.items():
        file = HERE / f"{name}.svg"
        file.parent.mkdir(exist_ok=True)
        file.write_text(text)
    if len(sys.argv) > 1:
        for name, text in files.items():
            box = [float(n) for n in text.split('viewBox="')[1].split('"')[0].split()][2:]
            scale = 1024 / max(box)
            save_png(sys.argv[1], text, HERE / f"{name}.png", round(box[0] * scale), round(box[1] * scale))


if __name__ == "__main__":
    main()
