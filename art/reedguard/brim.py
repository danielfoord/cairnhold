"""The helmet: a steel skull like the bud of a water lily, on a wide brim like its leaf, which
sheds rain and spray. The leaf is painted ivory, has veins for stiffness, and a notch behind.

In the head's own space, as `faces.py`: the eyes are at height 0, and the face looks along +Y.
"""

import numpy as np

import cloak
from cloth import finer, smooth
from kit import TAU, carve, egg, noise, rod, settle, slope, smax, smin, spline, unit
from shapes import dome, outward, quads, ramp, ribbon, sew, sheet, table

MIDDLE = np.array([0, -.0100, 0])
HALF = np.array([.0925, .1120])
FOOT, TALL = .0460, .1420  # Where the brim meets the skull, and how much higher its top is.
PROFILE = [(-.45, 1.0), (-.10, 1.0), (.10, 1.004), (.26, .985), (.42, .915), (.58, .780), (.72, .600), (.84, .400), (.93, .215), (1.0, .075), (1.08, .004)]
PETALS = 8


def turn_of(p):
    """Radians from the front, towards their right."""
    return np.arctan2(p[..., 0], p[..., 1] - MIDDLE[1])


def folded(a, count, shift=0.):
    """The angle to the middle of the nearest of `count` petals."""
    w = TAU / count
    return (a + shift + w / 2) % w - w / 2


def petal(h):
    """How wide a petal is at a height, as a share of its place."""
    return np.where(h < .22, 1.04, 1.04 * (1 - np.clip((h - .22) / .56, 0, 1) ** 1.9))


def bowl(p, more=0., plain=False):
    """How far a point is from the outside of the steel."""
    p = np.asarray(p, float)
    h = (p[..., 2] - FOOT) / TALL
    r, = table(np.clip(h, -.45, 1.08), PROFILE)
    r2, = table(np.clip(h + .02, -.45, 1.08), PROFILE)
    steep = 1 / np.sqrt(1 + ((r2 - r) / .02 * .100 / TALL) ** 2)
    a = turn_of(p)
    out = np.hypot(p[..., 0], p[..., 1] - MIDDLE[1])
    size = 1 / np.sqrt((np.sin(a) / HALF[0]) ** 2 + (np.cos(a) / HALF[1]) ** 2)
    d = np.maximum(out - size * r - more, (h - 1.08) * TALL) * steep
    if plain:
        return d
    near = folded(a, PETALS)
    room = size * r
    over = (petal(h) * TAU / PETALS / 2 - np.abs(near)) * room  # How far inside a petal.
    lift = .0034 * ramp(over, -.0004, .0010) * (h > -.2)
    rib = .0019 * np.exp(-(near * room / .0032) ** 2) * ramp(over, 0, .006)
    puff = .0028 * np.clip(over / (.5 * TAU / PETALS * room + 1e-4), 0, 1) ** .6
    inner = .0022 * np.exp(-(folded(a, PETALS, TAU / PETALS / 2) * room / .0034) ** 2) * ramp(h, .30, .45) * (1 - ramp(h, .92, 1.02))
    return d - lift - puff - np.maximum(rib, inner * (over < 0))


def reach(a):
    """How far out the brim goes, how far down, and where it starts."""
    ahead, behind = np.clip(np.cos(a), 0, 1), np.clip(-np.cos(a), 0, 1)
    side = 1 - ahead ** 1.5 - behind ** 1.5
    far = .1860 * ahead ** 1.5 + .2240 * behind ** 1.5 + .1830 * side
    far = far + .0022 * np.sin(a * 5 + 1.) + .0016 * np.sin(a * 9 + 2.)
    off = np.abs((a % TAU) - np.pi)
    far = far - .040 * np.clip(1 - off / .115, 0, 1) ** .8
    fall = .0170 * ahead ** 1.5 + .0660 * behind ** 1.5 + .0480 * side
    root = 1 / np.sqrt((np.sin(a) / HALF[0]) ** 2 + (np.cos(a) / HALF[1]) ** 2)
    return root + .0010, far, fall


def leaf(a, u):
    """A point of the brim. `u` goes from the skull at 0 to the edge at 1."""
    root, far, fall = reach(a)
    r = root + (far - root) * u
    z = FOOT + .004 * (1 - u) ** 3 - fall * u ** 1.25 + .0075 * ramp(u, .84, 1.) + .0026 * np.sin(a * 5 + .4) * u ** 2
    return np.stack([np.sin(a) * r, MIDDLE[1] + np.cos(a) * r, z], -1)


def veins(a, u):
    """How much the veins of the leaf stand out."""
    near = folded(a, PETALS, TAU / PETALS / 2)
    fork = .175 * np.clip(u - .38, 0, 1) ** .9
    far = np.minimum(np.abs(near - fork), np.abs(near + fork)) * (.10 + .08 * u)
    return np.exp(-(far / .0021) ** 2) * (1 - .35 * u) * ramp(u, .02, .10) * (1 - ramp(u, .93, .97))


def build(steel, enamel, under, brass, cap, leather):
    dent = lambda p: (noise(p, 23) - .5) * .0024 + .0070 * np.clip(noise(p + 3, 17) - .66, 0, 1) * 1.3
    carve((-.112, -.140, .024), (.112, .120, .205), .0016, lambda p: smax(smax(bowl(p) + dent(p), -bowl(p, -.0048, True), .0008), FOOT - .010 - p[..., 2], .001), steel)
    a = np.linspace(0, TAU, 721)[:-1]
    u = np.linspace(0, 1, 46) ** .9
    p = leaf(a[None].repeat(46, 0), u[:, None])
    up = outward(p, True, np.array([0, -.01, -.6]))
    top = p + up * (.0026 * veins(a[None], u[:, None]) + (noise(p, 21) - .5) * .0046 - .0050 * np.clip(noise(p + 7, 15) - .62, 0, 1) * 4)[..., None]
    sheet(enamel, top + up * .0006, up, .0012, True, back=False)
    sheet(under, top - up * .0010, -up, .0012, True, back=False)
    edge = top[-1] - up[-1] * .0002
    brass.tube(np.vstack([edge, edge[:1]]), [.0031, .0031], sides=12, step=.0022, ridge=.03)
    # Wire round each petal.
    for i in range(PETALS):
        middle = i * TAU / PETALS
        h = np.linspace(.02, .775, 40)
        line = []
        for s in (-1, 1):
            b = middle + s * petal(h) * TAU / PETALS / 2 * .985
            line.append((b, h) if s < 0 else (b[::-1], h[::-1]))
        b, h = np.concatenate([x for x, _ in line]), np.concatenate([x for _, x in line])
        q = MIDDLE + np.stack([np.sin(b) * .10, np.cos(b) * .10, FOOT + h * TALL], -1)
        for _ in range(12):
            q = q - unit((q - MIDDLE) * [1, 1, 0]) * (bowl(q, plain=True) - .0036)[:, None] * [1, 1, 0]
        brass.tube(q, [.0014, .0014], sides=8, step=.002, ridge=0)
        r = MIDDLE + np.array([np.sin(middle) * .1, np.cos(middle) * .1, FOOT + .028])
        r = settle(bowl, r[None], .0002, 10)[0]
        dome(brass, r, slope(bowl, r[None])[0], .0034)
    # The bud's tip.
    top = MIDDLE + [0, 0, FOOT + TALL * .985]
    from shapes import lathe
    lathe(brass, top, (0, 0, 1), [(-.004, .0095), (0, .0125), (.003, .0118), (.005, .0078), (.009, .0066), (.013, .0092), (.021, .0104), (.030, .0082), (.040, .0036), (.047, .0004)], 28)
    # The lining, that shows on the brow.
    ring = lambda p: np.maximum(bowl(p, -.0050, True), -bowl(p, -.0125, True))
    carve((-.11, -.13, .02), (.11, .11, .075), .0022, lambda p: smax(ring(p) - .0008 * np.abs(np.sin(turn_of(p) * 38)), np.abs(p[..., 2] - .0510) - .0170, .004), cap)
    # The strap goes from behind the temples to under the chin, with a slide on it.
    side = [(.0850, .0080, .0420), (.0845, .0120, .0150), (.0800, .0180, -.0250), (.0720, .0270, -.0620), (.0620, .0370, -.0920), (.0400, .0540, -.1180), (0, .0650, -.1290)]
    line = spline(side + [(-x, y, z) for x, y, z in side[-2::-1]], 140)
    ribbon(leather, line, unit(line - np.array([0, .025, -.060])), .0125, .0027)
    for s in (-1, 1):
        q = np.array([s * .0800, .0180, -.0250])
        dome(brass, q * [1.02, 1, 1], (s, .2, 0), .0062, .5, 14)


def round_skull(z, off, n=300, wave=0.):
    a = np.linspace(0, TAU, n, False)
    q = MIDDLE + np.stack([np.sin(a) * .10, np.cos(a) * .10, z + wave * np.sin(a * 2 + 1)], -1)
    for _ in range(14):
        q = q - unit((q - MIDDLE) * [1, 1, 0]) * (bowl(q, plain=True) - off)[:, None] * [1, 1, 0]
    return a, q


def band(brass):
    """A band of brass with reeds standing in front."""
    a, q = round_skull(FOOT + .0125, .0052)
    n = unit((q - MIDDLE) * [1, 1, 0])
    ribbon(brass, q, n, .0190, .0028, closed=True)
    line = q + n * .0018 + np.array([0, 0, 1.]) * (.0042 * np.sin(a * 22))[:, None]
    brass.tube(np.vstack([line, line[:1]]), [.0013, .0013], sides=8, step=.0018, ridge=0)


def reeds(brass, dark):
    """The badge: two bulrushes between three leaves."""
    surface = lambda p: bowl(p, plain=True) - .0074
    lay = lambda x, z: settle(surface, np.stack([np.asarray(x), np.full(len(x), .100), FOOT + np.asarray(z)], -1), 0, 9)
    for x, lean, high, wide in ((0, 0, .070, .0050), (-.013, -.020, .054, .0046), (.013, .021, .050, .0046)):
        t = np.linspace(0, 1, 30)
        q = lay(x + lean * t ** 1.6, .004 + high * t)
        w = wide * np.sin(np.pi * np.clip(t * .82 + .18, 0, 1)) ** .8 * 2 + .0006
        ribbon(brass, q, slope(surface, q), w, .0030)
    for x, lean, high in ((-.0065, -.0095, .062), (.0065, .0085, .058)):
        t = np.linspace(0, 1, 24)
        q = lay(x + lean * t, .004 + high * t) + np.array([0, .0016, 0])
        brass.tube(q, [.0013, .0012, .0008], sides=8, step=.002, ridge=0)
        dark.tube(q[12:19], [.0016, .0038, .0041, .0038, .0016], sides=12, step=.0012, ridge=0)


def wound(cloth):
    """A strip of teal cloth wound round the skull, with its ends behind."""
    for i, (z, wave, off) in enumerate(((.0115, .0030, .0085), (.0215, -.0035, .0090), (.0155, .0060, .0125))):
        a, q = round_skull(FOOT + z, off, 260, wave)
        n = unit((q - MIDDLE) * [1, 1, 0])
        up = np.array([0, 0, 1.])
        th = np.linspace(0, TAU, 30, False)
        near = np.stack(np.broadcast_arrays(np.cos(a)[:, None] * 2, np.sin(a)[:, None] * 2, th[None] * .3 + i), -1)
        fold = 1 + .22 * np.sin(th * 4 + a[:, None] * 2 + i) * (.4 + noise(near, 1.))
        v = q[:, None] + (n[:, None] * np.cos(th)[None, :, None] * .55 + up * np.sin(th)[None, :, None] * 1.1) * (.0085 * fold)[..., None]
        f = np.concatenate([quads(260, 30, True), np.stack([259 * 30 + np.arange(30), 259 * 30 + (np.arange(30) + 1) % 30, (np.arange(30) + 1) % 30, np.arange(30)], -1)])
        cloth.add(v.reshape(-1, 3), f, np.stack(np.broadcast_arrays(th[None] * .01, a[:, None] * .1, 0.), -1).reshape(-1, 3), 0.)
    for s, long in ((-1, .215), (1, .165)):  # The ends hang over the brim.
        t = np.linspace(0, 1, 40)
        c = spline([(s * .012, -.128, FOOT + .020), (s * .020, -.150, FOOT + .022), (s * .028, -.185, FOOT - .012), (s * .034, -.222, FOOT - .050), (s * (.040 + long * .06), -.226, FOOT - .060 - long * .45), (s * (.034 + long * .1), -.214, FOOT - .060 - long)], 40)
        w = np.linspace(-1, 1, 11)
        across = unit(np.stack([np.cos(t * 1.2 * s), np.sin(t * 1.2 * s) * .6, 0 * t], -1))
        v = c[:, None] + across[:, None] * (w[None] * np.interp(t, [0, .2, 1], [.009, .017, .021])[:, None])[..., None]
        v[..., 1] += .0045 * np.sin(w[None] * 4 + t[:, None] * 5) * t[:, None]
        sheet(cloth, v, outward(v, False, np.array([0, 0, 0.])), .0022)
    dome(cloth, (0, -.128, FOOT + .018), (0, -1., .1), .0150, .8, 20)


def sprig(stem, brown, leaf_):
    """Real bulrushes, tucked under the band on their left."""
    for x, y, lean, back, high, r in ((-.0890, -.030, -.050, -.060, .205, .0068), (-.0900, -.016, -.075, -.020, .170, .0062), (-.0870, -.044, -.020, -.095, .150, .0060)):
        a = np.array([x, y, FOOT + .006])
        end = a + [lean, back, high]
        line = spline([a, a * .65 + end * .35 + [lean * .05, 0, .02], end], 40)
        stem.tube(line, [.0022, .0018, .0013], sides=8, step=.003, ridge=.05)
        brown.tube(line[24:35], [r * .55, r, r * 1.04, r, r * .5], sides=14, step=.002, ridge=.03)
    for x, y, lean, back, high in ((-.0900, -.022, -.115, -.045, .150), (-.0880, -.038, -.060, -.120, .120), (-.0905, -.008, -.090, .030, .105)):
        a = np.array([x, y, FOOT + .004])
        t = np.linspace(0, 1, 34)
        line = spline([a, a + [lean * .30, back * .30, high * .62], a + [lean * .75, back * .75, high * .95], a + [lean * 1.15, back * 1.15, high * .80]], 34)
        ribbon(leaf_, line, unit(np.array([back, -lean, .2]) + 1e-3), .0105 * np.sin(np.pi * np.clip(t * .86 + .14, 0, 1)) ** .7 + .0008, .0011)


def corded(cord, iron):
    """Tarred cord round the skull, and a patch riveted over a split in the brim."""
    for i, (z, off) in enumerate(((.0070, .0072), (.0150, .0070), (.0230, .0062))):
        a, q = round_skull(FOOT + z, off, 200, .001)
        cord.tube(np.vstack([q, q[:1]]), [.0044, .0044], sides=10, step=.003, ridge=.30)
    a, u = np.linspace(-.17, .17, 26) + np.radians(48), np.linspace(.42, .93, 22)
    p = leaf(a[None].repeat(22, 0), u[:, None])
    up = outward(p, False, np.array([0, -.01, -.6]))
    sheet(iron, p + up * .0040, up, .0022)
    for i, j in ((2, 2), (2, 13), (2, 23), (11, 2), (11, 23), (19, 2), (19, 13), (19, 23)):
        dome(iron, p[i, j] + up[i, j] * .0050, up[i, j], .0036)
