"""The stake, 3.6 metres of twisted briar, and its two points. In the frame of the joint "Stake": +Z is where it points,
and the right hand is at the origin."""

import numpy as np

from hedge import prickles, spine
from kit import TAU, Part, carve, egg, noise, rng, smax, unit
from shapes import around, at, ball, groove, pick, rope
from stance import STAKE

BUTT, NECK_, TIP = -.72, 2.36, 2.88  # Its end, where the point is tied on, and the end of the point.


def shaft(wood, prickle, cord):
    lines = []
    z = np.linspace(BUTT, NECK_ + .10, 90)
    for i in range(3):
        a = z * 4.6 + i * TAU / 3 + .35 * np.sin(z * 2.1 + i)
        far = .0215 * np.interp(z, [BUTT, -.3, 2.0, NECK_ + .1], [1.15, 1.0, .92, .80])
        line = np.stack([np.cos(a) * far + .012 * np.sin(z * 1.7), np.sin(a) * far + .010 * np.sin(z * 2.3 + 1), z], 1)
        r = .0235 * np.interp(z, [BUTT, -.3, 2.0, NECK_ + .1], [1.10, 1.0, .92, .78])
        wood.tube(line, r[::6] * rng.uniform(.93, 1.07, len(r[::6])), sides=18, step=.0055, ridge=.16, wobble=.006, k=(.10, .45, .75)[i])
        out = unit(np.stack([np.cos(a), np.sin(a), 0 * a], 1))
        lines.append((line, out, .0235))
    for low, high, n, size in ((.92, 2.26, 30, (.045, .125)), (-.62, -.26, 7, (.03, .06))):  # None where hands are, or may slide.
        prickles(prickle, [(line[(z > low) & (z < high)], out[(z > low) & (z < high)], r) for line, out, r in lines], n, *size, lean=(.1, .7), fat=.12)
    ball(wood, (0, .012, BUTT + .01), .050, 24, .6, .1, (1, 1, .9))  # The knot it grew from.
    for a in (.6, 2.5, 4.4):
        d = at(np.cos(a), np.sin(a), -.5)
        spine(prickle, at(0, .012, BUTT + .01) + d * .03, d, pick(.08, .12), .0165, bend=.2)
    for low, high in ((-.115, -.100), (.105, .120), (.86, .885)):
        rope(cord, around((0, 0, (low + high) / 2), (0, 0, 1), .049, 2.4, 60, high - low + .016), .0050, step=.006, frays=20)


def hardened(point, cord):
    """Whittled to a long point and turned in the fire. `k` is how black it is."""
    cuts = [(a + pick(-.2, .2), pick(-.10, .10)) for a in np.linspace(0, TAU, 7, False)] + [(pick(0, TAU), pick(.02, .16)) for _ in range(9)]
    low, high = NECK_ - .06, TIP

    def shape(p):
        t = np.clip((p[..., 2] - low) / (high - low), 0, 1)
        r = .0445 * (1 - np.clip(t, 0, 1) ** 1.35) + .002
        d = np.full(p.shape[:-1], -9.)
        for i, (a, off) in enumerate(cuts):
            flat = p[..., 0] * np.cos(a) + p[..., 1] * np.sin(a) - r * (1. if i < 7 else 1.04) - off * .10 * np.abs(t - (.2 + .08 * i)) * (i >= 7)
            d = np.maximum(d, flat)
        return np.maximum(np.maximum(d, p[..., 2] - high), low - p[..., 2])

    carve((-.07, -.07, low - .01), (.07, .07, high + .01), .0025, shape, point, k=lambda p: np.clip((p[:, 2] - low) / (high - low) * 1.0 + .22 * (noise(p, 22) - .5), 0, 1))
    rope(cord, around((0, 0, NECK_ + .015), (0, 0, 1), (.050, .050), 6.2, 170, .080), .0056, step=.006, frays=30)


def knapped(blade, foot, way, edge, long, wide, thick, seed=0):
    """A flint blade, struck to shape: each blow took a shallow scoop out of it, and ridges stand between them. After the
    Mossbound's. `k` is 0 at the edge and 1 inside."""
    way = unit(np.array(way, float))
    edge = unit(np.array(edge, float) - way * (np.array(edge, float) @ way))
    m, foot = np.stack([np.cross(way, edge), edge, way]), np.array(foot, float)
    outline = lambda t: wide * np.interp(t, [0, .06, .16, .28, .45, .65, .82, .93, 1], [.50, .74, .96, 1., .90, .67, .40, .19, .02])
    scoops = []
    n = int(9 + long * 26)
    for face in (-1, 1):
        for i in range(n):  # Wide flakes from both edges that meet at a ridge along the middle.
            t, s = (i + rng.random()) / n * .93, (1 if i % 2 else -1) * pick(.30, .78)
            half, big = outline(t), pick(.050, .085) * (long / .5) ** .5
            here = thick * (1 - abs(s) ** 1.6) * (1 - .55 * t)
            scoops.append((face * (here + big - pick(.22, .42) * thick * (1 - .7 * t)), s * half, t * long, big))
        for i in range(n * 2):  # Small ones along the edges, that made it sharp.
            t, s = (i + rng.random()) / n / 2 * .95, (1 if i % 2 else -1) * pick(.80, .98)
            half, big = outline(t), pick(.014, .028)
            here = thick * (1 - abs(s) ** 1.6) * (1 - .55 * t)
            scoops.append((face * (here + big - pick(.0012, .0028)), s * half, t * long, big))

    def shape(p):
        q = (p - foot) @ m.T
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        t = np.clip(z / long, 0, 1)
        half = outline(t) * (1 + .10 * (noise(np.stack([z, 0 * z, np.sign(y)], -1) + seed * 7, 60) - .5) + .10 * (noise(np.stack([z, 0 * z, np.sign(y)], -1) + seed * 5, 21) - .5))
        across = np.abs(y) / half
        d = np.abs(x) - thick * (1 - np.clip(across, 0, 1.3) ** 1.6) * (1 - .55 * t)
        d = np.maximum(d * .75, (np.abs(y) - half) * .8)
        for sx, sy, sz, big in scoops:
            d = np.maximum(d, big - np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + ((z - sz) * .8) ** 2))
        core = np.maximum(np.abs(x) - .0022 * np.clip(1.25 - across, 0, 1) * (1.2 - t), (np.abs(y) - half * .97) * .8)
        return np.maximum(np.maximum(np.minimum(d, core), -z), z - long)

    points = foot + np.array([[a, b, c] for a in (-thick, thick) for b in (-wide * 1.2, wide * 1.2) for c in (0, long)]) @ m

    def tone(p):
        q = (p - foot) @ m.T
        return np.clip((1 - np.abs(q[:, 1]) / outline(np.clip(q[:, 2] / long, 0, 1))) * 1.6, 0, 1)

    carve(points.min(0) - .004, points.max(0) + .004, .0022, shape, blade, k=tone)


def flint(blade, wood, pitch, cord):
    """A great leaf of flint in the split end, and two more below it, set like barbs."""
    knapped(blade, (0, 0, NECK_ - .02), (0, 0, 1), (1, 0, 0), .66, .122, .0230, 1)
    for s, z, long in ((1, NECK_ - .085, .270), (-1, NECK_ - .135, .245)):
        knapped(blade, (s * .012, 0, z), (s * .66, 0, .58), (.58, 0, -s * .66), long * 1.1, .060, .0140, 2 + s)
    for _ in range(46):  # Set in pitch.
        a = pick(0, TAU)
        ball(pitch, at(np.cos(a) * pick(.015, .042), np.sin(a) * .026, NECK_ + pick(-.10, .055)), pick(.010, .019), 9, .6, .2, (1, 1, .8))
    for s in (-1, 1):  # The two halves of the split end.
        for x in (-.012, .012):
            wood.tube([at(x, s * .030, NECK_ - .20), at(x, s * .040, NECK_ - .06), at(x * 1.2, s * .034, NECK_ + .06), at(x * 1.6, s * .021, NECK_ + .155)], [.014, .018, .016, .011, .003], sides=14, step=.004, ridge=.16, k=.2)
    for low, high, turns in ((-.215, -.165, 4.2), (-.055, .035, 7.2)):
        rope(cord, around((0, 0, NECK_ + (low + high) / 2), (0, 0, 1), (.056, .058), turns, int(turns * 28), high - low), .0062, step=.006, frays=30)
