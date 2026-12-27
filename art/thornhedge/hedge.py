"""How a hedge grows: stems side by side, briars around them, thorns, blossom and berries."""

import numpy as np

from kit import TAU, noise, rng, settle, spline, unit
from shapes import at, pick, rope


# --- Many of one thing -----------------------------------------------------

def stamp(part, one, p, way, size, k=0.):
    """One small thing at many places. It stands on `p` along `way`. `size` is a row for each: across and along."""
    v, f, tone = one
    n = len(p)
    c = unit(np.asarray(way, float))
    a = unit(np.cross(c, rng.normal(size=(n, 3))))
    b = np.cross(c, a)
    size = np.broadcast_to(np.asarray(size, float).reshape(n, -1), (n, 2))
    q = v[None] * size[:, None, [0, 0, 1]]
    w = np.asarray(p)[:, None] + q[..., :1] * a[:, None] + q[..., 1:2] * b[:, None] + q[..., 2:] * c[:, None]
    part.add(w.reshape(-1, 3), (np.arange(n)[:, None, None] * len(v) + f[None]).reshape(-1, 4), w.reshape(-1, 3),
             np.clip((np.broadcast_to(k, n)[:, None] + tone[None]).ravel(), 0, 1))


def cone(sides, bend, rows=slice(None)):
    """A thorn: thick where it grows out of the wood, and a little bent."""
    t = np.array([-.10, 0, .05, .14, .32, .55, .78, .93, 1.])
    r = np.array([1.9, 1.7, 1.25, .95, .74, .54, .32, .13, .01])
    t, r = t[rows], r[rows]
    th = np.linspace(0, TAU, sides, endpoint=False)
    v = np.stack(np.broadcast_arrays(np.cos(th)[None] * r[:, None] + bend * (t * t)[:, None], np.sin(th)[None] * r[:, None], t[:, None]), -1).reshape(-1, 3)
    i, j = np.arange(len(t) - 1)[:, None] * sides, np.arange(sides)[None]
    f = np.stack([i + j, i + (j + 1) % sides, i + sides + (j + 1) % sides, i + sides + j], -1).reshape(-1, 4)
    return v, f, np.repeat(np.clip(t, 0, 1), sides)


THORNS = [cone(7, b, [1, 3, 4, 5, 6, 8]) for b in (-1.2, .5, 1.6, 2.6)]
TINY = [cone(5, b, [1, 4, 6, 8]) for b in (-1.2, .5, 1.6, 2.6)]


def thorns(part, p, way, long, r, kinds=THORNS):
    """Small thorns, at many places."""
    kind = rng.integers(len(kinds), size=len(p))
    long, r = np.broadcast_to(long, len(p)), np.broadcast_to(r, len(p))
    for i, one in enumerate(kinds):
        on = kind == i
        if on.any():
            stamp(part, one, p[on], way[on], np.c_[r[on], long[on]])


def spine(part, p, way, long, r, bend=.10, spurs=0, up=(0, 0, 1), sides=14, kink=0., tip=1.):
    """A great thorn, with smaller ones on it."""
    way = unit(np.array(way, float))
    side = np.array(up, float)
    side = unit(side - way * (side @ way) + rng.normal(size=3) * .25)
    p = np.array(p, float)
    line = np.array([p - way * r * 2.2, p, p + way * long * .16 + side * bend * long * .02, p + way * long * .36 + side * bend * long * .20, p + way * long * .62 + side * bend * long * .55, p + way * long + side * bend * long])
    line[2:5] += rng.normal(size=(3, 3)) * long * kink * [[.5], [1.], [1.]]  # It grows in elbows.
    c = part.tube(line, np.array([1.75, 1.55, 1.22, 1.06, .97, .88, .77, .64, .49, .31, .02]) * r, sides=sides, step=max(.005, long / 50), ridge=.20, wobble=.02 * long, k=0, tip_k=tip)
    for i in range(spurs):
        t = pick(.22, .62)
        j = int(t * (len(c) - 1))
        out = unit(np.cross(way, rng.normal(size=3)) + way * pick(.2, .8))
        part.tube([c[j] - out * r * .3, c[j] + out * long * pick(.06, .10), c[j] + (out + way * .3) * long * pick(.13, .24)], np.array([.62, .40, .02]) * r * (1.2 - t), sides=10, step=.006, ridge=.08, k=t * .5, tip_k=1)
    return c


# --- Stems -----------------------------------------------------------------

class Core:
    """The middle of a limb: a line with a thickness, and which way is out at an angle around it."""

    def __init__(self, points, radii, n=40):
        c = spline(np.c_[np.array(points, float), np.array(radii, float)], n)
        self.c, self.r = c[:, :3], c[:, 3]
        way = unit(np.gradient(self.c, axis=0))
        self.a = unit(at(1, 0, 0) - way * way[:, :1])
        b = np.cross(way, self.a)
        self.b = b * np.sign(b[:, 1:2])
        self.way = way

    def at(self, t, x):
        i = np.clip(t, 0, 1) * (len(self.c) - 1)
        return np.stack([np.interp(i, np.arange(len(self.c)), x[:, j]) for j in range(x.shape[1])], 1)

    def on(self, t, th, off=0.):
        """Points on it, and which way is out there. Angle 0 is +X and a quarter turn is +Y."""
        out = unit(self.at(t, self.a) * np.cos(th)[:, None] + self.at(t, self.b) * np.sin(th)[:, None])
        return self.at(t, self.c) + out * (self.at(t, self.r[:, None])[:, 0] + off)[:, None], out


def taut(cord, parts, middle, axis, r, turns=2.1, climb=.024, near=.012, **how):
    """A cord pulled tight around parts: it touches only what stands out most, as a real one does. `middle` is where, and
    `axis` is what it goes around."""
    middle, c = np.array(middle, float), unit(np.array(axis, float))
    a = unit(np.cross(c, np.eye(3)[np.argmin(np.abs(c))]))
    b = np.cross(c, a)
    p = np.vstack([v for part in parts for v in part.v]) - middle
    p = p[np.abs(p @ c) < near + climb / 2]
    p = np.stack([p @ a, p @ b], 1)
    ways = np.linspace(0, TAU, 180, endpoint=False)
    d = np.stack([np.cos(ways), np.sin(ways)], 1)
    ring = p[np.unique((p @ d.T).argmax(0))]  # The corners of the outline.
    ring = ring[np.argsort(np.arctan2(*(ring - ring.mean(0)).T[::-1]))]
    ring = np.vstack([ring, ring[:1]])
    long = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    s = np.linspace(0, turns, int(turns * 64))
    q = np.stack([np.interp(s % 1 * long[-1], long, ring[:, j]) for j in (0, 1)], 1)
    for _ in range(3):  # It doesn't turn sharp corners.
        q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4
    t = unit(np.gradient(q, axis=0))
    q += np.stack([t[:, 1], -t[:, 0]], 1) * r * .85
    rope(cord, middle + q[:, :1] * a + q[:, 1:] * b + c * ((s / turns - .5) * climb)[:, None], r, **how)


def bundle(part, core, n, r, turn, lift=.15, ends=(0, 1), stray=.10, k=(0., .35), first=0., bulge=0., uneven=(.58, 1.30)):
    """Stems side by side along a limb, twisted a little, like a bound faggot. Gives back their lines."""
    lines = []
    for i in range(n):
        t = np.linspace(ends[0] + pick(0, .05), ends[1] - pick(0, .05), 14)
        thick = r * pick(*uneven)
        sway = noise(np.c_[t * 2.2, 0 * t, 0 * t] + rng.random(3) * 40, 1) - .5
        th = first + i * TAU / n + rng.normal() * stray + turn * (t - .5) + sway * .9 * stray * 4
        p, out = core.on(t, th, thick * (lift + .7 * sway) + bulge * np.sin(np.pi * t))
        size = thick * np.array([.72, .95, 1.05, .94, 1.10, 1., 1.08, .94, .74]) * rng.uniform(.92, 1.08, 9)
        part.tube(p, size, sides=16, step=.008, ridge=.17, wobble=.022, k=pick(*k))
        lines.append((p, out, thick))
    return lines


def briars(part, core, n, r, turn, ends=(.03, .97), k=(.55, 1.), lift=1.6, base=.02):
    """Thinner and younger stems that climb around a limb."""
    lines = []
    for _ in range(n):
        a = pick(0, .35)
        t = np.linspace(ends[0] + (ends[1] - ends[0]) * a, ends[1] - (ends[1] - ends[0]) * pick(0, .25), 26)
        thick = r * pick(.7, 1.3)
        th = pick(0, TAU) + turn * pick(.75, 1.25) * (t - t[0]) + .5 * (noise(np.c_[t * 4, 0 * t, 0 * t] + rng.random(3) * 40, 1) - .5)
        p, out = core.on(t, th, base + thick * (lift + 1.6 * (noise(np.c_[t * 9, 0 * t, 0 * t] + rng.random(3) * 40, 1) - .5)))
        part.tube(p, thick * np.array([.5, 1., 1.05, .95, 1., .8, .25]), sides=11, step=.0045, ridge=.13, wobble=.012, k=pick(*k))
        lines.append((p, out, thick))
    return lines


def prickles(part, lines, count, low, high, lean=(-.35, .55), keep=None, fat=.105):
    """Thorns on stems: `lean` is how far they point along the stem."""
    p, w, long = [], [], []
    size = np.array([len(line[0]) * line[2] ** .3 for line in lines])
    for i in rng.choice(len(lines), count, p=size / size.sum()):
        line, out, thick = lines[i]
        j = rng.integers(1, len(line) - 1)
        way = unit(line[j + 1] - line[j - 1])
        d = unit(out[j] + np.cross(way, out[j]) * rng.normal() * .55 + way * pick(*lean))
        p.append(line[j] + (line[j + 1] - line[j]) * rng.random() + d * thick * .75)
        w.append(d)
        long.append(low * (high / low) ** (rng.random() ** 1.7))
    p, w, long = np.array(p), np.array(w), np.array(long)
    if keep is not None:
        on = keep(p, w)
        p, w, long = p[on], w[on], long[on]
    thorns(part, p, w, long, .0022 + long * fat * .75)


def lay(part, shape, points, r, beats=0., phase=0., lift=.35, over=.9, k=(0., .35), sides=18, taper=(.70, .95, 1.05, .95, 1.08, 1., .72), n=46, sunk=False):
    """A stem laid over a surface. `beats` says how often it goes over and under the others."""
    line = spline(points, n)
    t = np.linspace(0, 1, n)
    held = np.clip(np.minimum(t, 1 - t) * 9, 0, 1) if sunk else 1.  # Its ends go in under the others.
    line = settle(shape, line, r * ((lift + over * np.sin(phase + beats * np.pi * t) * (beats > 0)) * held - 1.1 * (1 - held)), 12)
    part.tube(line, r * np.array(taper) * rng.uniform(.92, 1.08, len(taper)), sides=sides, step=.007 + r * .08, ridge=.17, wobble=.020, k=pick(*k))
    c = np.gradient(line, axis=0)
    e = .004
    out = unit(np.stack([shape(line + d) - shape(line - d) for d in np.eye(3) * e], -1))
    return line, unit(out - unit(c) * (out * unit(c)).sum(1, keepdims=True)), r


# --- Blossom and berries -----------------------------------------------------

def petals(cup, turn=0.):
    """One flower of the blackthorn: five white petals and a brush of long stamens. Its radius is 1."""
    t = np.array([0, .34, .74, 1.])
    wide = np.array([.09, .40, .54, .22])
    u = np.array([-1, 0., 1.])
    v, f, k = [], [], []
    count = 0
    for j in range(5):
        th = j * TAU / 5 + turn + .07 * np.sin(j * 9.1 + cup * 20)
        out, side = at(np.cos(th), np.sin(th), 0), at(-np.sin(th), np.cos(th), 0)
        z = cup * t ** 1.4 + .05 * np.sin(j * 5 + cup * 9)
        q = (out * (.06 + .94 * t * np.sqrt(np.clip(1 - .55 * cup ** 2, .1, 1)))[:, None, None] + side * (wide[:, None] * u)[..., None] + at(0, 0, 1) * (z[:, None] + .16 * u ** 2 * t[:, None])[..., None])
        v.append(q.reshape(-1, 3))
        a = np.arange(3)[:, None] * 3 + np.arange(2)[None]
        f.append(np.stack([a, a + 1, a + 4, a + 3], -1).reshape(-1, 4) + count)
        k.append(np.repeat([.50, .84, 1., 1.], 3))
        count += 12
    for j in range(6):
        th = j * 2.39996
        lean = .20 + .34 * ((j * 7) % 9) / 9
        d = unit(at(np.cos(th) * lean, np.sin(th) * lean, .60))
        side = unit(np.cross(d, [.2, .1, 1.])) * .012
        top = d * (.50 + .16 * ((j * 5) % 9) / 9)
        w = np.cross(d, unit(side))
        v += [np.array([-side, side, top + side, top - side]), top + np.array([-side * 5.5, w * .066, side * 5.5, -w * .066]) + d * .02]
        f += [np.array([[0, 1, 2, 3]]) + count, np.array([[0, 1, 2, 3]]) + count + 4]
        k += [np.full(4, .90), np.full(4, .0)]
        count += 8
    return np.vstack(v), np.vstack(f), np.concatenate(k)


def bead(rings=7, sides=9, long=1.):
    th, ph = np.meshgrid(np.linspace(0, np.pi, rings), np.linspace(0, TAU, sides, False), indexing="ij")
    v = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), 1 - np.cos(th) * long], -1).reshape(-1, 3)
    i, j = np.arange(rings - 1)[:, None] * sides, np.arange(sides)[None]
    return v, np.stack([i + j, i + (j + 1) % sides, i + sides + (j + 1) % sides, i + sides + j], -1).reshape(-1, 4), 0 * v[:, 0]


OPEN = [petals(c, c * 3) for c in (.16, .30, .46, .75)]
BUD = bead(5, 6, 1.15)
BUD = (*BUD[:2], np.full(len(BUD[0]), .97))
BERRY = bead(8, 11)


def flowers(part, p, way, size=.016):
    kind = rng.choice(5, len(p), p=(.34, .28, .18, .10, .10))
    r = size * rng.uniform(.78, 1.18, len(p))
    for i, one in enumerate([*OPEN, BUD]):
        on = kind == i
        if on.any():
            stamp(part, one, p[on], way[on], np.repeat(r[on] * (.30 if i == 4 else 1.), 2).reshape(-1, 2), k=0.)


def sprays(twigs, prickle, bloom, p, n, count, low, high, full=1., size=.016, up=.55, r=.0042):
    """Twigs that stand out of a surface, with blossom all along them: it opens before the leaves do."""
    at_, ways, tp, tw = [], [], [], []
    for i in rng.integers(len(p), size=count):
        long = low * (high / low) ** rng.random()
        d = unit(n[i] + rng.normal(size=3) * .42 + at(0, 0, up))
        side = unit(np.cross(d, rng.normal(size=3)))
        line = np.array([p[i] - d * .02, p[i] + d * long * .30 + side * long * .05, p[i] + d * long * .66 - side * long * .02, p[i] + d * long + side * long * .12 + at(0, 0, -.06) * long])
        thick = r * (.7 + long * 2.2)
        c = twigs.tube(line, np.array([1.3, 1., .8, .35]) * thick, sides=6, step=.013, ridge=.10, wobble=.02, k=pick(0, .5))
        way = unit(np.gradient(c, axis=0))
        m = int(long / .0058 * full * pick(.7, 1.1))
        j = np.clip((rng.random(m) ** .85 * (len(c) - 1)), 1, len(c) - 1.001)
        b = j.astype(int)
        q = c[b] + (c[np.minimum(b + 1, len(c) - 1)] - c[b]) * (j - b)[:, None]
        out = unit(np.cross(way[b], rng.normal(size=(m, 3))) + way[b] * .35 + at(0, 0, .25))
        at_.append(q + out * rng.uniform(.5, 1.25, m)[:, None] * size)
        ways.append(out + rng.normal(size=(m, 3)) * .35)
        m = int(long / .055)
        b = rng.integers(1, len(c), m)
        tp.append(c[b]), tw.append(unit(np.cross(way[b], rng.normal(size=(m, 3))) + way[b] * .3))
        tp.append(c[-1:]), tw.append(way[-1:])
    flowers(bloom, np.vstack(at_), np.vstack(ways), size)
    tp, tw = np.vstack(tp), np.vstack(tw)
    long = rng.uniform(.022, .052, len(tp))
    thorns(prickle, tp, tw, long, .0013 + long * .05, TINY)


def berries(part, stalks, p, n, bunches, each, r, hang=.03, spread=.02):
    """Sloes close to the wood, or haws in bunches on their stalks."""
    q, ways = [], []
    for i in rng.integers(len(p), size=bunches):
        foot = p[i]
        d = unit(n[i] + rng.normal(size=3) * .3)
        for _ in range(rng.integers(max(each - 2, 1), each + 2)):
            end = foot + d * hang * pick(.6, 1.2) + rng.normal(size=3) * spread + at(0, 0, -hang * .35)
            stalks.tube([foot, (foot + end) / 2 + d * hang * .2, end], [.0016, .0013, .0015], sides=5, step=.008, ridge=0, k=.8)
            q.append(end)
            ways.append(unit(end - foot))
    q = np.array(q)
    size = r * rng.uniform(.82, 1.15, len(q))
    stamp(part, BERRY, q, np.array(ways), np.c_[size, size], k=rng.random(len(q)))
