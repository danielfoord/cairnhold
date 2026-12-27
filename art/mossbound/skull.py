"""The skulls: a person's, with drooping sockets, and what has grown through each of them since.

A skull is built in the frame of the joint "Head", which sits on top of the spine, and its jaw in that of
"Jaw", which is where the jaw turns.
"""

import numpy as np

from kit import carve, egg, noise, rod, settle, smax, smin, spline, unit
from shapes import at, groove, pick
from skeleton import stained

BIG = 1.27  # A head somewhat large for its body reads better from far away.
HINGE = at(0, .010, .012) * BIG
SOCKET = {1: at(.0320, .080, .0400) * BIG, -1: at(-.0320, .080, .0400) * BIG}


def mirrored(p):
    return np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)


def vault(m):
    """The brain case."""
    d = egg(m, (0, -.006, .074), (.0730, .0905, .0720))
    d = smin(d, egg(m, (0, .036, .073), (.0560, .0550, .0550)), .024)
    d = smin(d, egg(m, (0, -.058, .046), (.0500, .0420, .0420)), .024)
    d = smin(d, egg(m, (.036, -.030, .099), (.0345, .0400, .0340)), .024)
    return smax(d, -egg(m, (.0850, .0540, .0440), (.0260, .0340, .0360)), .016)  # Temples.


def cranium(p):
    """Without wear, in metres of a head of true size."""
    m = mirrored(p)
    d = vault(m)
    face = smin(egg(m, (0, .062, .014), (.0350, .0330, .0320)), egg(m, (0, .046, -.0105), (.0325, .0490, .0145)), .010)
    face = smax(face, -egg(m, (0, .044, -.0220), (.0190, .0350, .0140)), .004)
    d = smin(d, face, .012)
    d = smin(d, rod(m, (.004, .088, .062), (.030, .0905, .0655), .0090, .0098), .016)  # Brow.
    d = smin(d, rod(m, (.030, .0905, .0655), (.0535, .076, .0540), .0098, .0072), .014)
    d = smin(d, rod(m, (.0535, .076, .0540), (.0525, .072, .0260), .0070, .0084), .009)
    d = smin(d, egg(m, (.0460, .0740, .0180), (.0190, .0155, .0135)), .014)  # Cheekbones, and the arch behind them.
    d = smin(d, rod(m, (.0560, .062, .0180), (.0700, .030, .0150), .0070, .0050, (1, 1, 1.3)), .006)
    d = smin(d, rod(m, (.0700, .030, .0150), (.0640, -.004, .0210), .0050, .0066, (1, 1, 1.3)), .006)
    d = smin(d, egg(m, (.0520, -.012, .0060), (.0110, .0140, .0180)), .008)
    d = smin(d, rod(m, (0, .0860, .0560), (0, .0995, .0350), .0090, .0064), .010)  # Nose.
    d = smin(d, egg(m, (.0200, -.0010, .0020), (.0090, .0130, .0080)), .006)
    # Sockets, lower at their outsides, which makes it look sad.
    x, y, z = m[..., 0] - .0320, m[..., 1], m[..., 2]
    droop = np.stack([x, y - .097, z - .0400 + .30 * x + 7 * x * x], -1)
    hole = smax(egg(droop, (0, 0, 0), (.0215, .0420, .0195)), np.abs(droop[..., 0]) - .0195, .006)
    d = smax(d, -hole, .0045)
    d = smax(d, -egg(m, (.0240, .062, .0370), (.0120, .0300, .0110)), .004)
    pear = smin(egg(m, (.0066, .104, .0110), (.0078, .0300, .0095)), egg(m, (0, .104, .0210), (.0062, .0300, .0140)), .004)
    d = smax(d, -pear, .003)
    d = smin(d, rod(m, (0, .078, .0060), (0, .0945, .0030), .0026, .0020), .003)
    return smax(d, -egg(m, (0, -.030, -.004), (.0150, .0180, .0200)), .003)  # Where the spine went in.


def seams(p):
    """Where the plates of a skull meet: fine zigzags."""
    zig = lambda t: np.abs((t * 95) % 1 - .5) * .0085 + np.abs((t * 260 + .3) % 1 - .5) * .0030
    front = p[..., 1] - .034 + .22 * np.abs(p[..., 0]) - .20 * (p[..., 2] - .12) - zig(p[..., 0])
    middle = np.where(p[..., 1] < .030, p[..., 0] - zig(p[..., 1]) + .003, 9)
    rear = p[..., 1] + .072 - .55 * np.abs(p[..., 0]) - zig(p[..., 0] + .5)
    d = np.minimum(np.minimum(np.abs(front), np.abs(middle)), np.where(p[..., 2] < .125, np.abs(rear), 9))
    return np.where(p[..., 2] > .045, np.clip(1.3 - d / .0012, 0, 1), 0)


WIDE = (.0042, .0033, .0038, .0036, .0036, .0050, .0047)  # Half of each tooth's width, from the front.


def tooth_places(upper):
    """Middles and ways out of the teeth, along the curve of the jaw."""
    a, b = (.0285, .0450) if upper else (.0270, .0435)
    t = np.linspace(0, np.pi / 2, 200)
    curve = np.stack([np.sin(t) * a, .0455 + np.cos(t) * b], 1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    out, along = [], 0.
    for far, wide in enumerate(WIDE):
        along += wide
        i = min(np.searchsorted(s, along * (1 if upper else .95)), 199)
        for x in (1, -1):
            way = unit(at(x * np.sin(t[i]) / a, np.cos(t[i]) / b, 0))
            out.append((at(x * curve[i, 0], curve[i, 1], 0), way, wide, far))
        along += wide
    return out


def teeth(part, upper, gone, seeds, frame_):
    """Pegs worn flat, each a little its own way."""
    top, end = (-.0100, -.0275) if upper else (-.0500, -.0290)
    pegs = []
    for (c, out, wide, far), seed in zip(tooth_places(upper), seeds):
        if gone(c):
            continue
        lean = out * (.0024 if upper else .0006) + at(seed[0] - .5, seed[1] - .5, 0) * .0036
        short = (seed[2] - .4) * .0022 * np.sign(end - top) - (.0014 if far == 2 and upper else 0)
        pegs.append((at(c[0], c[1], top), at(c[0], c[1], end + short) + lean, out, wide, far))

    def shape(q):
        p = frame_(q)
        d = np.full(p.shape[:-1], 9.)
        for a, b, out, wide, far in pegs:
            side = at(out[1], -out[0], 0)
            q = p - a
            q = np.stack([q @ side, q @ out, q[..., 2]], -1)
            r = at((b - a) @ side, (b - a) @ out, (b - a)[2])
            tip = rod(q, (0, 0, 0), r, wide * .70, wide * (.96 if far != 2 else .62), (1, 1 / (1.15 if far < 3 else .80), 1))
            d = np.minimum(d, smax(tip, np.abs(p[..., 2] - (a[2] + b[2]) / 2) - abs(b[2] - a[2]) / 2, .0022))
        return (d - .0006 * (noise(p, 220) - .5)) * BIG

    z = (-.036, -.004) if upper else (-.054, -.022)
    low, high = at(-.040, .030, z[0]) * BIG, at(.040, .100, z[1]) * BIG
    shift = frame_(at(0, 0, 0)) * BIG
    carve(low - shift, high - shift, .0008, shape, part, k=lambda p: np.clip(.25 + .9 * noise(p, 90), 0, 1))


def skull(part, look):
    """`look` may have: `hole`, an egg taken out of its crown, `gone`, which teeth, and `roots`, where antlers leave."""
    seeds = np.random.default_rng(look["seed"]).random((14, 3))
    gone, hole, exits = look.get("gone", lambda c: False), look.get("hole"), look.get("exits", ())

    def shape(q):
        p = q / BIG
        d = cranium(p)
        for x, y, z in exits:  # Bone lifts where a root has broken out.
            d = smin(d, egg(p, (x, y, z), (.0195, .0195, .0130)), .012)
        d = d + .0019 * seams(p) + .0014 * groove(p + 2, 24, 16) * (noise(p, 11) > .52) + .0022 * np.clip(noise(p, 100) - .66, 0, 1) * 3 - .0014 * (noise(p, 34) - .5)
        for x, y, z in exits:
            far = np.linalg.norm(p - at(x, y, z), axis=-1)
            a = np.arctan2(p[..., 1] - y, p[..., 0] - x)
            split = np.abs(np.sin(a * 2.5 + noise(p, 60) * 2.2)) * far  # Cracks run out from it.
            d = d + .0034 * np.clip(1 - split / .0021, 0, 1) * np.clip((.046 - far) * 60, 0, 1)
        if hole is not None:
            inner = egg(p, (0, -.006, .070), (.0655, .0825, .0595))
            edge = egg(p + .006 * (noise(p, 60)[..., None] - .5) + .012 * (noise(p, 22)[..., None] - .5), *hole)
            d = smax(d, -inner, .001)
            d = smax(d, -edge, .0012)
        return d * BIG

    teeth(part, True, gone, seeds, lambda q: q / BIG)
    carve(at(-.095, -.115, -.045) * BIG, at(.095, .125, .165) * BIG, .0014 if look.get("fine") else .0020, shape, part, k=lambda p: np.clip(stained(p) + .18, 0, 1))
    return lambda q: cranium(q / BIG) * BIG


def mandible(m):
    d = rod(m, (0, .0880, -.0575), (.0170, .0820, -.0565), .0085, .0082, (1, .85, 1.65))
    d = smin(d, egg(m, (.0080, .0920, -.0680), (.0120, .0075, .0075)), .009)
    d = smin(d, rod(m, (.0170, .0820, -.0565), (.0330, .0560, -.0520), .0082, .0082, (.85, .85, 1.75)), .008)
    d = smin(d, rod(m, (.0330, .0560, -.0540), (.0510, .0100, -.0400), .0082, .0082, (.75, 1, 1.45)), .008)
    d = smin(d, rod(m, (.0510, .0140, -.0380), (.0550, .0080, .0020), .0082, .0052, (.55, 1.6, 1)), .010)
    d = smin(d, egg(m, (.0550, .0070, .0090), (.0100, .0055, .0060)), .005)
    return smin(d, rod(m, (.0510, .0260, -.0280), (.0530, .0320, .0030), .0078, .0030, (.55, 1, 1)), .008)


def jaw(part, look):
    seeds = np.random.default_rng(look["seed"] + 1).random((14, 3))
    gone = look.get("gone_low", lambda c: False)

    def shape(q):
        p = (q + HINGE) / BIG
        d = mandible(mirrored(p)) + .0012 * groove(p + 5, 30, 12) + .0020 * np.clip(noise(p, 100) - .66, 0, 1) * 3 - .0014 * (noise(p, 40) - .5)
        return d * BIG

    teeth(part, False, gone, seeds, lambda q: (q + HINGE) / BIG)
    carve(at(-.080, -.030, -.100) * BIG, at(.080, .110, .020) * BIG, .0014 if look.get("fine") else .0018, shape, part, k=lambda p: np.clip(stained(p) + .10, 0, 1))
    return lambda q: mandible(mirrored((q + HINGE) / BIG)) * BIG


# --- Antlers ---------------------------------------------------------------

def antler(part, beam, tines, r, ridge=.30):
    """A root that has learnt to be an antler. Tines are: how far along, where to, and how much of its thickness."""
    c = spline(np.array(beam, float), 40)
    broken = r[-1] > .4 * r[0]
    part.tube(beam, r, sides=20, step=.0035, ridge=ridge, wobble=.022, k=.10, tip_k=.55 if broken else 1.)
    out = [c]
    for along, to, share in tines:
        i = int(along * 39)
        a, to = c[i], np.array(to, float)
        thick = np.interp(along, np.linspace(0, 1, len(r)), r) * share
        way = unit(c[min(i + 2, 39)] - c[max(i - 2, 0)])
        bend = a + to * .45 + way * np.linalg.norm(to) * .16
        part.tube([a - way * thick * .8, a + to * .12 + way * thick, bend, a + to], [thick * 1.15, thick, thick * .72, .0016], sides=14, step=.0035, ridge=ridge * .8,
                  wobble=.010, k=.15 + .3 * along, tip_k=1.)
        out.append(spline([a, bend, a + to], 12))
    for _ in range(7):  # Hair roots, and buds.
        line = out[int(pick(0, len(out)))]
        p = line[int(pick(.1, .8) * len(line))]
        d = unit(at(pick(-1, 1), pick(-1, 1), pick(-.6, .5)))
        part.tube([p, p + d * .020, p + d * .035 + at(0, 0, -.012)], [.0030, .0020, .0006], sides=7, step=.004, wobble=.01, k=.2, tip_k=.5)
    return np.vstack(out)


def grip_roots(part, shape, start, ends, r, k=(.2, .8), n=16):
    """Roots over the skull from where an antler leaves it."""
    for to in ends:
        a, b = np.array(start, float), np.array(to, float) * BIG
        t = np.linspace(0, 1, n)[:, None]
        thick = r * pick(.7, 1.15)
        line = settle(shape, a * (1 - t) + b * t + at(pick(-1, 1), pick(-1, 1), pick(-1, 1)) * .016 * np.sin(np.pi * t), thick * .35, 12)
        part.tube(line, np.array([1.5, 1.1, .95, .8, .55, .15]) * thick, sides=12, step=.004, ridge=.24, wobble=.007, k=pick(*k))
