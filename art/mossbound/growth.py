"""What holds the bones together and moves them: roots, grave earth and moss."""

import numpy as np

from court import grow, tuft
from kit import TAU, carve, egg, noise, rng, settle, slope, smin, unit
from shapes import Limb, around, at, ball, groove, pick, roots


def into(part, m):
    """Takes what was built in the world into the frame of a joint."""
    for i, v in enumerate(part.v):
        part.v[i] = (v - m[:3, 3]) @ m[:3, :3]
        part.n[i] = part.n[i] @ m[:3, :3]


def sinews(part, core, n, r, bulge, side=None, turn=.9, ends=(.02, .96), k=(.0, .7)):
    """Roots along a limb, from joint to joint, where muscles were. `side` is where most of them are, as an angle around
    the limb from +X towards +Y, and how far they spread from it."""
    c, line_r = core.c, core.r
    ways = unit(np.gradient(c, axis=0))
    a = unit(at(1, 0, 0) - ways * ways[:, :1])
    b = np.cross(ways, a)
    b *= np.sign(b[:, 1:2])
    for _ in range(n):
        t = np.linspace(ends[0] + pick(0, .10), ends[1] - pick(0, .10), 16)
        i = t * (len(c) - 1)
        at_ = lambda x: np.stack([np.interp(i, np.arange(len(c)), x[:, j]) for j in range(3)], 1)
        first = pick(0, TAU) if side is None else side[0] + rng.normal() * side[1]
        th = first + (t - .5) * turn * pick(-1, 1) + .35 * (noise(np.c_[t * 2.5, 0 * t, 0 * t] + rng.random(3) * 40, 1) - .5)
        thick = r * pick(.55, 1.25)
        out = np.interp(i, np.arange(len(c)), line_r) + thick * .45 + bulge * pick(.3, 1.) * np.sin(np.pi * np.clip((t - ends[0]) / (ends[1] - ends[0]), 0, 1)) ** 1.5
        p = at_(c) + (at_(a) * np.cos(th)[:, None] + at_(b) * np.sin(th)[:, None]) * out[:, None]
        part.tube(p, np.array([.12, .70, 1.10, 1.2, 1., .70, .10]) * thick, sides=12, step=.004, ridge=.24, wobble=.006, k=pick(*k))


def tie(part, center, axis, radii, n, r, k=(.1, .8)):
    """Roots that go around a joint."""
    axis = unit(np.array(axis, float))
    for _ in range(n):
        lean = unit(axis + rng.normal(size=3) * .32)
        turns = pick(.7, 1.6)
        size = np.array(radii) * pick(.95, 1.12)
        line = around(np.array(center) + axis * pick(-.012, .012), lean, size, turns, 26, pick(-.02, .02), pick(0, TAU))
        thick = r * pick(.6, 1.2)
        part.tube(line, np.array([.2, .8, 1, 1.1, .9, .7, .15]) * thick, sides=10, step=.004, ridge=.24, wobble=.008, k=pick(*k))


def hairs(part, v, n, count, low, high, r=.0020):
    """Fine roots that stand off a surface and hang."""
    for i in rng.integers(len(v), size=count):
        p, d = v[i], n[i]
        size = pick(low, high)
        b = unit(np.cross(d, rng.normal(size=3)))
        part.tube([p, p + d * size * .3, p + (d * .5 + b * .4) * size, p + (d * .4 + b * .9 - at(0, 0, .5)) * size], np.array([1.2, 1, .65, .15]) * r, sides=5, step=.010, ridge=0,
                  k=pick(.2, .9))


def belly(part, low, high):
    """A twist of roots from the pelvis to the ribs, where there is nothing else but the spine."""
    core = Limb([low, low * .62 + high * .38 + at(0, .030, 0), low * .30 + high * .70 + at(0, .046, 0), high], [.076, .056, .054, .080], 10)
    way = unit(high - low)

    def shape(p):
        q = p - low
        turn = q @ way * 5.5
        x, y = q[..., 0], q[..., 1]
        q = np.stack([x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn), p[..., 2] * .12], -1)
        return core(p) + .013 * groove(q, 26, 2.5) + .005 * groove(q + 4, 70, 2.5)

    def flow(p):
        q = p - low
        return np.c_[q[:, 0], q[:, 1], q[:, 2]]

    points = np.vstack([low, high])
    carve(points.min(0) - .13, points.max(0) + .13, .0036, shape, part, k=lambda p: .1 + .5 * noise(p, 12), flow=flow)
    sinews(part, core, 26, .0085, .012, turn=2.2, ends=(-.0, 1.0))
    return core


def heart(clod, part):
    """Grave earth inside the ribs, held in a net of roots."""
    def shape(p):
        d = egg(p, (0, .034, .150), (.098, .064, .130))
        d = smin(d, egg(p, (.02, .030, .060), (.080, .060, .070)), .04)
        return d - .030 * (noise(p, 22) - .5) - .012 * (noise(p, 60) - .5)

    carve((-.15, -.09, -.03), (.15, .16, .35), .0046, shape, clod)
    a, z = rng.uniform(0, TAU, 44), rng.uniform(.10, .29, 44)
    roots(part, shape, np.c_[np.sin(a) * .10, .034 + np.cos(a) * .066, z], lambda p: unit(np.c_[p[:, 1] * 0, 0 * p[:, 0], 0 * p[:, 0] - 1.]), 22, .013, .5, .0032, .0100, sink=.2)
    return shape


def crumbs(clod, points, normals, count, low, high):
    for i in rng.integers(len(points), size=count):
        r = low * (high / low) ** (rng.random() ** 2)
        ball(clod, points[i] + normals[i] * r * .3, r, 7, 1.1, pick(0, 1), (1, 1, .75))


# --- Moss ------------------------------------------------------------------

def stars(moss, p, n, size, k, leaves=6):
    """Star moss: small rosettes, seen from above. Every argument has a row for each."""
    count = len(p)
    way = unit(n + rng.normal(size=p.shape) * .32 + [0, 0, .25])
    a = unit(np.cross(way, rng.normal(size=p.shape)))
    b = np.cross(way, a)
    rows = []
    for j in range(leaves):
        th = j * TAU / leaves + rng.uniform(-.25, .25, count)
        out = a * np.cos(th)[:, None] + b * np.sin(th)[:, None]
        across = np.cross(way, out)
        long = (size * rng.uniform(.75, 1.2, count))[:, None]
        foot = p + way * long * .15
        middle = p + way * long * .52 + out * long * .50
        tip = p + way * long * rng.uniform(.45, .80, count)[:, None] + out * long * 1.05
        rows += [foot, middle - across * long * .17, tip, middle + across * long * .17]
    v = np.stack(rows, 1).reshape(-1, 3)
    f = (np.arange(count)[:, None, None] * leaves * 4 + (np.arange(leaves)[:, None] * 4 + np.arange(4))[None]).reshape(-1, 4)
    shade = np.tile([-.22, 0., .16, 0.], leaves)
    moss.add(v, f, v, np.clip(k[:, None] + shade, 0, 1).ravel())


def fruiting(fruit, p, n, count, low, high):
    """Moss sends up red stalks with a small cap on each."""
    for i in rng.integers(len(p), size=count):
        long = pick(low, high)
        d = unit(n[i] * .6 + at(pick(-.4, .4), pick(-.4, .4), 1))
        side = unit(np.cross(d, rng.normal(size=3)))
        top = p[i] + d * long + side * long * .22
        fruit.tube([p[i], p[i] + d * long * .55, top], [.0009, .0007, .0007], sides=5, step=.006, ridge=0, k=0, tip_k=.35)
        nod = unit(side + d * .4)
        fruit.tube([top - nod * .001, top + nod * .0035, top + nod * .0075], [.0009, .0021, .0008], sides=7, step=.0014, ridge=0, k=.6, tip_k=1.)


def flowers(part, p, n, count, size):
    """Wood sorrel, pale and small: five petals on a stalk."""
    for i in rng.integers(len(p), size=count):
        long, r = pick(.018, .034), size * pick(.8, 1.2)
        d = unit(n[i] * .7 + at(pick(-.3, .3), pick(-.3, .3), .9))
        top = p[i] + d * long
        part.tube([p[i], p[i] + d * long * .5 + at(pick(-.003, .003), 0, 0), top], [.0009, .0008, .0008], sides=5, step=.005, ridge=0, k=.25)
        a = unit(np.cross(d, rng.normal(size=3)))
        b = np.cross(d, a)
        t, u = np.linspace(0, 1, 6), np.linspace(-1, 1, 5)
        for j in range(5):
            th = j * TAU / 5 + pick(-.1, .1)
            out, side = a * np.cos(th) + b * np.sin(th), b * np.cos(th) - a * np.sin(th)
            wide = .40 * np.sin(np.pi * (.12 + .74 * t)) ** .8
            v = (top + out * (t * r)[:, None, None] + side * (wide[:, None] * u * r)[..., None]
                 + d * (r * (.42 * t[:, None] ** .7 - .30 * t[:, None] ** 3 + .10 * u ** 2))[..., None])
            f = np.arange(5)[:, None] * 5 + np.arange(4)[None]
            part.add(v.reshape(-1, 3), np.stack([f, f + 1, f + 6, f + 5], -1).reshape(-1, 4), v.reshape(-1, 3), np.repeat(.10 + .9 * t, 5))


def cushions(core, starts, low, high, sink=.45):
    """Middles and sizes of mounds that sit on a surface."""
    r = low * (high / low) ** rng.random(len(starts))
    p = settle(core, starts, 0, 10)
    return np.c_[p - slope(core, p) * (r * sink)[:, None], r]


def heap(p, mounds, k=.009):
    """The mounds as one shape, with creases between them."""
    d = np.full(p.shape[:-1], 9.)
    for x, y, z, r in mounds:
        q = p - at(x, y, z)
        d = smin(d, np.sqrt((q * q).sum(-1)) - r, k)
    return d


def moss_on(moss, points, normals, thick, blades, rosettes, up=-.3, length=(.007, .017), size=1.):
    """Covers a surface with blades and stars where `thick` says."""
    if blades:
        first = len(moss.k)
        grow(moss, points, normals, thick, blades, up, *length, .0021, .85)
        # Lighter on what looks up.
        moss.k[first] = np.clip(moss.k[first] * .62 + .30 * np.clip(np.repeat(moss.v[first].reshape(-1, 8, 3)[:, -1, 2] - moss.v[first].reshape(-1, 8, 3)[:, 0, 2], 8) * 60, -.3, 1.) + .12, 0, 1)
    if rosettes:
        w = thick(points) * np.clip((normals[:, 2] - up) * 2, 0, 1)
        i = rng.choice(len(points), rosettes, p=w / w.sum())
        k = np.clip(.30 + .30 * normals[i, 2] + .55 * (noise(points[i], 11) - .5) + rng.normal(size=rosettes) * .10, 0, 1)
        stars(moss, points[i] + normals[i] * .003, normals[i], rng.uniform(.0060, .0125, rosettes) * size, k)


def drapes(tress, points, count, low, high, strands=8, spread=.010, thick=.0017):
    for i in rng.integers(len(points), size=count):
        tuft(tress, points[i], strands, low, high, spread, thick)
