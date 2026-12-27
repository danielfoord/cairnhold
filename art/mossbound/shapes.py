"""Shapes the Mossbound is made of. Limb, crawl, roots, rope, lathe and ball follow the Rootwright's."""

import numpy as np

from kit import TAU, noise, rng, settle, slope, spline, unit

SIDES = {"Right": 1, "Left": -1}


def at(*p):
    return np.array(p, float)


def pick(low, high):
    return rng.uniform(low, high)


def begin(number):
    """Starts the random numbers over, so that a part doesn't change when another one does."""
    rng.bit_generator.state = np.random.default_rng(number).bit_generator.state


def groove(p, scale, width=5.0):
    """1 at the bottom of cracks that wander, and 0 between them."""
    return np.clip(1 - np.abs(2 * noise(p, scale) - 1) * width, 0, 1)


def turned(x=0., y=0., z=0.):
    """A turn about x, then y, then z, in radians."""
    (a, b, c), (d, e, f) = np.cos([x, y, z]), np.sin([x, y, z])
    return (np.array([[c, -f, 0], [f, c, 0], [0, 0, 1]]) @ np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
            @ np.array([[1, 0, 0], [0, a, -d], [0, d, a]]))


class Limb:
    """A line with a thickness, that knows which way its grain runs."""

    def __init__(self, points, radii, n=14):
        c = spline(np.c_[np.array(points, float), np.array(radii, float)], n)
        self.c, self.r = c[:, :3], np.maximum(c[:, 3], .0005)
        self.way = unit(np.diff(self.c, axis=0))
        self.long = np.linalg.norm(np.diff(self.c, axis=0), axis=1)
        self.s = np.r_[0, np.cumsum(self.long)]

    def __call__(self, p):
        d = np.full(p.shape[:-1], 9.)
        for i, way in enumerate(self.way):
            q = p - self.c[i]
            h = np.clip(q @ way, 0, self.long[i])
            d = np.minimum(d, np.linalg.norm(q - h[..., None] * way, axis=-1) - (self.r[i] + (self.r[i + 1] - self.r[i]) * h / self.long[i]))
        return d


def crawl(shape, starts, way, steps, step, stray, off):
    """Lines that creep over a surface, each a little its own way. Roots, steps, xyz."""
    n = len(starts)
    off = np.broadcast_to(off, n)
    p = settle(shape, starts, off, 10)
    bias = rng.normal(size=n) * stray
    seeds, d, out = rng.random((n, 3)) * 60, None, [p]
    for i in range(steps):
        normal = slope(shape, p)
        want = way(p) * np.ones_like(p)
        want = unit(want - normal * (want * normal).sum(1, keepdims=True))
        a = bias + (noise(seeds + [i * step * 5, 0, 0], 1) - .5) * 4 * stray
        want = want * np.cos(a)[:, None] + np.cross(normal, want) * np.sin(a)[:, None]
        d = want if d is None else unit(d * .55 + want * .45)
        p = settle(shape, p + d * step, off, 3)
        out.append(p)
    return np.stack(out, 1)


def roots(part, shape, starts, way, steps, step, stray, low, high, sink=.35, shed=None, k=(0., 1.)):
    """Roots of all thicknesses over a surface. `shed` says where they may not go."""
    starts = np.asarray(starts, float)
    r = low * (high / low) ** (rng.random(len(starts)) ** 1.5)
    lines = crawl(shape, starts, way, steps, step, stray, r * sink)
    for line, thick in zip(lines, r):
        line = line[: int(pick(.55, 1) * len(line)) + 2]
        if shed is not None:
            gone = np.flatnonzero(shed(line))
            line = line[: gone[0]] if len(gone) else line
        if len(line) > 3:
            part.tube(line, np.array([.35, .9, 1, pick(.8, 1.15), .85, .6, .12]) * thick, sides=8 + int(thick * 500),
                      step=.004 + thick * .35, wobble=.005, k=pick(*k))
    return lines


def ball(part, center, radius, rings, rough, k, squash=(1, 1, 1)):
    th, ph = np.meshgrid(np.linspace(0, np.pi, rings), np.linspace(0, TAU, rings * 2, False), indexing="ij")
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    seed = rng.random(3) * 30
    r = radius * (1 + rough * (noise(d + seed, 2.2) - .5) + rough * .6 * (noise(d + seed, 6) - .5))
    v = (np.array(center) + d * r[..., None] * squash).reshape(-1, 3)
    w = rings * 2
    i, j = np.arange(rings - 1)[:, None] * w, np.arange(w)[None]
    part.add(v, np.stack([i + j, i + w + j, i + w + (j + 1) % w, i + (j + 1) % w], -1).reshape(-1, 4), v, k)


def frame(axis):
    c = unit(np.array(axis, float))
    a = unit(np.cross(c, [.13, 1., .21]))
    return a, np.cross(c, a), c


def lathe(part, center, axis, profile, sides=32, k=None):
    """Turns a profile of (along, radius) around an axis."""
    a, b, c = frame(axis)
    s, r = np.array(profile, float).T
    th = np.linspace(0, TAU, sides, endpoint=False)
    v = np.array(center) + c * s[:, None, None] + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * r[:, None, None]
    i, j = np.arange(len(s) - 1)[:, None] * sides, np.arange(sides)[None]
    j2 = (j + 1) % sides
    flow = np.stack(np.broadcast_arrays(np.cos(th) * r[:, None], np.sin(th) * r[:, None], s[:, None]), -1)
    part.add(v.reshape(-1, 3), np.stack([i + j, i + j2, i + sides + j2, i + sides + j], -1).reshape(-1, 4),
             flow.reshape(-1, 3), np.repeat(r / r.max() if k is None else np.broadcast_to(k, len(s)), sides))


def rope(part, points, r, step=.004, twist=None, strands=3, frays=40):
    """Strands of bark twisted into a cord."""
    points = np.asarray(points, float)
    long = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    c = spline(points, max(8, int(long / step)))
    t = unit(np.gradient(c, axis=0))
    a = np.zeros_like(t)
    a[0] = unit(np.cross(t[0], np.eye(3)[np.argmin(np.abs(t[0]))]))
    for i in range(1, len(c)):
        a[i] = unit(a[i - 1] - t[i] * (a[i - 1] @ t[i]))
    b = np.cross(t, a)
    turn = np.linspace(0, long, len(c)) * (twist or .62 / r)
    for n in range(strands):
        th = turn + n * TAU / strands
        line = c + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * r * .52
        part.tube(line, [r * .58, r * .58], sides=8, step=step, ridge=.18, k=pick(0, 1))
    for _ in range(int(long * frays)):  # Loose fibres.
        i = rng.integers(len(c))
        d = unit(a[i] * pick(-1, 1) + b[i] * pick(-1, 1))
        part.tube([c[i] + d * r * .8, c[i] + d * r * 1.7 + t[i] * r, c[i] + d * r * 2.4 + t[i] * r * 3],
                  [.0008, .0006, .0002], sides=4, step=.01, ridge=0, k=.9)


def around(center, axis, radii, turns=1., n=30, lean=0., start=0.):
    """Points on a ring, or on a coil if `turns` is more than one and `lean` says how far it climbs."""
    a, b, c = frame(axis)
    th = start + np.linspace(0, turns * TAU, n)
    rx, ry = np.broadcast_to(radii, 2)
    return np.array(center) + a * np.cos(th)[:, None] * rx + b * np.sin(th)[:, None] * ry + c * (np.linspace(-.5, .5, n) * lean)[:, None]


def skin(part, first=0):
    """The points of a part and which way is out. `first` leaves out what was added before."""
    v, f = np.vstack(part.v), np.vstack(part.f)
    n = np.zeros_like(v)
    side = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for c in range(4):
        np.add.at(n, f[:, c], side)
    return v[first:], unit(n)[first:]
