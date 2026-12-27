"""What was in the ground when the hedge grew: old bones, and what is left of the horses and riders that it stopped."""

import numpy as np

from hedge import lay
from kit import TAU, carve, egg, noise, rng, rod, settle, smax, smin, spline, unit
from shapes import around, at, ball, groove, pick
from trunk import body, ring


def ribs(part, wood, s, rows, front=.35, off=.075):
    """Ribs of an ox around one side of the trunk, and stems that have grown over them. Each: height, how far, thickness."""
    lines = []
    for z, end, r in rows:
        a = np.linspace(2.75, end, 14)
        path = np.array([ring(s * b, z + .085 * np.sin((b - end) / (2.75 - end) * np.pi) - .10 * (1 - (b - end) / (2.75 - end)) ** 2) for b in a])
        line = settle(body, path, off, 12)
        out = unit(line - at(0, -.05, .3))
        part.tube(line, r * np.array([.9, 1.05, 1., .95, .95, 1., 1.10, 1.2, .80]), sides=20, step=.005, ridge=.05, wobble=.01, wide=((0, 0, 1.), 1.55), k=.75)
        lines.append(line)
    for a in (2.35, 1.75, 1.15, .75):
        path = [ring(s * (a + t * .35 - .17), rows[0][0] - .06 + (rows[-1][0] - rows[0][0] + .14) * t) for t in np.linspace(0, 1, 6)]
        lay(wood, body, path, pick(.012, .018), beats=len(rows) * 1.0, phase=pick(0, 3), lift=6.2, over=1.9, k=(.3, .7), sides=13)


def long_bone(part, a, b, r):
    """A shin or a thigh, with its knuckles."""
    a, b = np.array(a, float), np.array(b, float)
    way = unit(b - a)
    side = unit(np.cross(way, [.2, .3, 1.]))
    part.tube([a, a * .75 + b * .25 + side * r * .3, a * .3 + b * .7 + side * r * .2, b], r * np.array([1.5, 1.15, .90, .82, .85, 1.05, 1.5]), sides=22, step=.004, ridge=.06, k=.8)
    for end, d in ((a, -1), (b, 1)):
        for x in (-1, 1):
            ball(part, end + side * x * r * .85 + way * d * r * .3, r * 1.12, 14, .25, .8, (1, 1, 1))


# --- Built where they are easiest to describe, then put in their place -------

def put_down(part, first, p, way, up, size=1.):
    """Moves what was added to a part since `first`: its +Y then looks along `way`, and its +Z along `up`."""
    y = unit(at(*way))
    z = unit(at(*up) - y * (at(*up) @ y))
    m = np.stack([np.cross(y, z), y, z])
    for i in range(first, len(part.v)):
        part.v[i] = part.v[i] * size @ m + at(*p)
        part.n[i] = part.n[i] @ m


def shoulder_blade(part, p, way, up, size=1.):
    """Of an ox: a fan of thin bone with a ridge along its outside. +Y runs from the joint to the wide end."""
    first = len(part.v)

    def shape(q):
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        t = np.clip(y / .36, 0, 1)
        half = .030 + .118 * t ** .85
        middle = -.030 * t
        edge = np.abs(x - middle) - half + .010 * (noise(np.stack([y, 0 * y, np.sign(x - middle)], -1), 30) - .4) * t
        far = np.maximum(edge, y - .36 - .035 * np.cos((x - middle) / .15 * 1.4) + .035 + .020 * (noise(np.stack([x, 0 * x, 0 * x], -1), 38) - .5))
        bend = z + .55 * (y - .1) ** 2 + .9 * (x - middle) ** 2
        d = smax(np.abs(bend) - (.0060 + .006 * np.exp(-((edge + .012) / .010) ** 2)), smax(far, -y, .01), .005)
        q2 = np.stack([x, y, bend], -1)
        d = smin(d, rod(q2, (.012, .035, .012), (-.004, .335, .004), .012, .006, (.55, 1, 1.9)), .012)  # The ridge.
        return smin(d, egg(q, (0, -.010, 0), (.034, .036, .030)), .025)

    carve((-.20, -.07, -.16), (.20, .42, .08), .0032, shape, part, k=.85)
    put_down(part, first, p, way, up, size)


def horse_skull(part, p, way, up, size=1.):
    """Long, and without its lower jaw. +Y runs to the nose."""
    first = len(part.v)

    def shape(q):
        m = np.stack([np.abs(q[..., 0]), q[..., 1], q[..., 2]], -1)
        d = egg(m, (0, -.035, .004), (.074, .100, .070))
        d = smin(d, egg(m, (0, .070, .014), (.092, .110, .058)), .03)  # The forehead, broad and flat.
        d = smin(d, rod(m, (0, .110, .004), (0, .400, -.030), .064, .034, (1.05, 1, .95)), .03)
        d = smin(d, rod(m, (0, .380, -.036), (0, .485, -.062), .038, .026, (1.25, 1, .8)), .02)
        d = smin(d, rod(m, (.046, .150, -.045), (.030, .345, -.066), .034, .022, (.8, 1, 1.1)), .02)  # Over the teeth.
        d = smin(d, egg(m, (.092, .100, .012), (.034, .056, .046)), .014)
        d = smax(d, -egg(m, (.116, .104, .012), (.044, .036, .031)), .008)  # Eyes.
        d = smin(d, rod(m, (.102, .075, -.022), (.084, -.055, -.014), .0125, .0140), .010)  # Cheekbones.
        d = smax(d, -egg(m, (0, .430, -.010), (.020, .085, .021)), .008)  # The nose.
        d = smin(d, egg(m, (0, -.125, .018), (.036, .020, .040)), .02)
        for i in range(6):
            y = .150 + i * .031
            d = smin(d, egg(m, (.046 - .0025 * i, y, -.082 - .003 * i), (.0135, .0140, .0240)), .0025)
        for i in range(3):
            d = smin(d, egg(m, (.007 + .013 * i, .497 - .011 * i, -.082), (.0068, .0085, .0200)), .002)
        return d

    carve((-.17, -.17, -.14), (.17, .54, .10), .0032, shape, part, k=.80)
    put_down(part, first, p, way, up, size)


def cast_antler(part, p, way, up, size=1., s=1):
    """One that a stag dropped here once."""
    first = len(part.v)
    line = np.array([(0, 0, 0), (s * .05, .10, .02), (s * .13, .24, .03), (s * .15, .40, .06), (s * .09, .55, .10), (s * .02, .64, .12)])
    c = part.tube(line, [.026, .021, .019, .017, .013, .003], sides=20, step=.004, ridge=.16, wobble=.012, k=.1, tip_k=1)
    ball(part, (0, -.006, 0), .034, 18, .5, .1, (1, .7, 1))
    for t, d, long in ((.10, (s * .2, .55, .75), .17), (.38, (s * .75, .55, .35), .20), (.62, (s * .85, .30, .35), .17), (.80, (s * .3, .3, .9), .12)):
        j = int(t * len(c))
        d = unit(at(*d))
        part.tube([c[j] - d * .012, c[j] + d * long * .3, c[j] + d * long * .7 + at(0, .015, .012), c[j] + d * long + at(0, .03, .03)], [.017, .013, .009, .001], sides=16, step=.004, ridge=.14, k=.3, tip_k=1)
    put_down(part, first, p, way, up, size)


def horseshoe(part, p, out, up, r=.062):
    """Worn thin and rusted, and hung on a thorn. It lies in the plane that `out` looks away from."""
    first = len(part.v)
    a = np.linspace(-2.35, 2.35, 40)
    ring_ = np.stack([np.sin(a) * r, 0 * a, np.cos(a) * r * 1.12], 1)
    part.tube(ring_, [.0095, .0125, .0140, .0145, .0140, .0125, .0095], sides=16, step=.003, ridge=.04, wide=(at(0, 0, 1), 1.), k=.5)
    v = part.v[-1]
    v[:, 1] = np.clip(v[:, 1], -.0036, .0036)
    for b in (-1.7, -1.2, -.75, .75, 1.2, 1.7):
        q = at(np.sin(b) * r, .0034, np.cos(b) * r * 1.12)
        ball(part, q, .0042, 7, .3, .5, (1, .5, 1.5))
    put_down(part, first, p, out, up)


def nest(twigs, eggs, p, way, r=.088):
    """Of a thrush: a cup of thin twigs and grass, and blue eggs."""
    first = [len(twigs.v), len(eggs.v)]
    for _ in range(150):
        a, long = pick(0, TAU), pick(.9, 2.6)
        t = np.linspace(0, 1, 9)
        ring_ = pick(0, 1)
        far, z = r * (.66 + .46 * np.sin(ring_ * np.pi) ** .7 * pick(.7, 1.15)), r * (-.55 + 1.15 * ring_)
        b = a + long * t
        wild = .10 * r * (t - .5) ** 2 * 4 * pick(0, 2.4)
        line = np.stack([np.cos(b) * (far + wild), np.sin(b) * (far + wild), z + r * .16 * np.sin(b * 2 + a) + wild * pick(-1, 1)], 1)
        twigs.tube(line, np.array([.5, 1, 1, .4]) * pick(.0014, .0034), sides=6, step=.012, ridge=0, k=pick(.0, 1.))
    ball(twigs, (0, 0, -r * .30), r * .74, 20, .25, .1, (1, 1, .62))
    for a in (.4, 2.4, 4.6):
        ball(eggs, (np.cos(a) * r * .27, np.sin(a) * r * .27, r * .26), r * .23, 22, .0, .5, (1., 1.25, .95))
    up, y = unit(at(*way)), at(0, 1, 0)
    for part, i in zip((twigs, eggs), first):
        put_down(part, i, p, y - up * (y @ up), up)


def bound(wood, p, normal, r, n=5):
    """Briars across something that is caught: they hold it where it is."""
    normal = unit(at(*normal))
    a = unit(np.cross(normal, [.3, .2, 1.]))
    b = np.cross(normal, a)
    lines = []
    for i in range(n):
        th = i * np.pi / n + pick(-.2, .2)
        d, e = a * np.cos(th) + b * np.sin(th), b * np.cos(th) - a * np.sin(th)
        off = e * pick(-.5, .5) * r
        line = np.array([at(*p) + off + d * r * t + normal * h for t, h in ((-1.35, -.09), (-.8, .035), (-.2, pick(.05, .07)), (.4, pick(.05, .07)), (.9, .03), (1.35, -.09))])
        thick = pick(.008, .014)
        wood.tube(line, thick * np.array([.8, 1, 1.05, .95, 1, .7]), sides=13, step=.005, ridge=.15, wobble=.03, k=pick(.4, .9))
        lines.append((spline(line, 14), np.tile(normal, (14, 1)), thick))
    return lines
