"""The shapes of the game's Thornhedge, built from few and clean parts along the lines of the high-detail one.

Every stem is a smooth tube, and only the side of it that shows is there. Limbs are a handful of thick stems, twisted
around a rounded core that closes the gaps between them. What stands out by itself, such as fingers, toes, great thorns,
bones and the bough over its brow, follows its own line in the high-detail model.

Each part is seen from its joint. A sheet is a grid of points with smooth normals and a place in the texture, its island.
The far version takes fewer points of the same sheets, so it has the same places in the texture, and leaves out what is
small. `Shapes.grown` says what stems the detailed twin of a part is made of, to bake its textures from.
"""

import numpy as np

import trunk
from head import EYE, SIZE, gap, lump
from hedge import Core
from kit import TAU, egg, rod, settle, slope, smax, smin, spline, unit
from shapes import SIDES, at
from stake import BUTT, NECK_, TIP
from stance import ANKLE, FORE, GRIP, SHIN, STAKE, THIGH, UPPER

QUARTER = np.pi / 2


def along(line):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def sampled(line, r, n):
    """A line and its thickness at even steps."""
    line, r = np.asarray(line, float), np.asarray(r, float)
    s = along(line)
    t = np.linspace(0, s[-1], n)
    r = np.interp(np.linspace(0, 1, len(line)), np.linspace(0, 1, len(r)), r) if len(r) != len(line) else r
    return np.stack([np.interp(t, s, x) for x in line.T], 1), np.interp(t, s, r)


def rounded(line, r, caps, blunt=.75):
    """The same with round ends: more points, that get thinner."""
    way = unit(np.gradient(line, axis=0))
    turns = np.radians([90, 60, 30])
    if caps[0]:
        line, r = np.vstack([line[0] - way[0] * r[0] * blunt * np.sin(turns)[:, None], line]), np.r_[r[0] * np.cos(turns), r]
    if caps[1]:
        line, r = np.vstack([line, line[-1] + way[-1] * r[-1] * blunt * np.sin(turns[::-1])[:, None]]), np.r_[r, r[-1] * np.cos(turns[::-1])]
    return line, np.maximum(r, 1e-4)


def some(n, count):
    """So many of n places, with the first and the last."""
    return np.unique(np.round(np.linspace(0, n - 1, min(count, n))).astype(int))


class Shapes:
    """All parts of one look, with every piece of gear. `strands` and `flowers` read the high-detail model."""

    def __init__(self, strands, flowers, name, look):
        self.strands, self.flowers, self.name, self.look = strands, flowers, name, look
        self.sheets, self.solids, self.grown, self.islands, self.plates = {}, {}, {}, {}, []

    def begin(self, number):
        """Starts the random numbers over, so that what the looks share is the same in all of them."""
        self.rng = np.random.default_rng(number)

    def pick(self, low, high):
        return self.rng.uniform(low, high)

    # --- Sheets ------------------------------------------------------------

    def island(self, part):
        return f"{self.name}.{part}.{len(self.sheets.get(part, []))}" if part in OWN else f"{part}.{len(self.sheets.get(part, []))}"

    def sheet(self, part, p, n, u, v, island, size=None, fine=1., owner=-1, near=True, far=None, grow=0.):
        """`u` and `v` go from 0 to 1 over the island. `size` is how large that is, in metres. `far` says how many rows and
        columns the far version has, if any, and `grow` how much thicker it is, which can differ by row. Without `near`
        it is only there far away."""
        if size is not None:
            self.islands.setdefault(island, (size[0] * fine, size[1] * fine))
        u, v = np.broadcast_to(u, p.shape[:2]), np.broadcast_to(v, p.shape[:2])
        self.sheets.setdefault(part, []).append((p, n, np.dstack([u, v]), island, owner, near, far, grow))

    def tube(self, part, line, r, sides, rows, out=None, arc=np.pi, caps=(0, 0), island=None, fine=1., k=.15, twin=True, solid=True, blunt=.75, far=True, grow=0.):
        """A stem. `caps` says how it ends on either side: 0 is open, 1 a blunt point, and 2 round. `out` is where
        the middle of it points, for each point of the line, and it goes `arc` to both sides of that. `far` says how many
        rows and columns it has far away, or not to have it there."""
        line, r = np.asarray(line, float), np.asarray(r, float)
        line, r = sampled(line, r, max(48, len(line)))
        way = unit(np.gradient(line, axis=0))
        if out is None:  # Carried along, so that it doesn't twist.
            a = np.empty_like(line)
            first = np.eye(3)[np.argmin(np.abs(way[0]))]
            a[0] = unit(first - way[0] * (first @ way[0]))
            for i in range(1, len(a)):
                a[i] = unit(a[i - 1] - way[i] * (a[i - 1] @ way[i]))
        else:
            a = np.broadcast_to(np.asarray(out, float), line.shape) if np.ndim(out) == 1 else sampled(out, r, len(line))[0] if len(out) != len(line) else out
            a = unit(a - way * (a * way).sum(1, keepdims=True))
        s = along(line)
        i = np.round(np.linspace(0, len(line) - 1, rows)).astype(int)
        lean = -np.arctan(np.gradient(r, s))
        c, q, e, w, f = line[i], r[i], lean[i], way[i], a[i]
        for end in (0, 1):
            if caps[end]:
                j, sign = -end, 2 * end - 1
                turns = np.radians([45, 90] if caps[end] == 2 else [90])
                add = [np.array([c[j] + w[j] * sign * q[j] * blunt * np.sin(t) for t in turns]), q[j] * np.cos(turns).round(6), sign * turns * (1 if caps[end] == 2 else .7), np.repeat(w[j][None], len(turns), 0), np.repeat(f[j][None], len(turns), 0)]
                c, q, e, w, f = (np.concatenate([x, y] if end else [y[::-1], x]) for x, y in zip((c, q, e, w, f), add))
        b = np.cross(w, f)
        th = np.linspace(-arc, arc, sides + 1)
        ring = f[:, None] * np.cos(th)[None, :, None] + b[:, None] * np.sin(th)[None, :, None]
        p = c[:, None] + ring * q[:, None, None]
        n = ring * np.cos(e)[:, None, None] + w[:, None] * np.sin(e)[:, None, None]
        if far is True:
            far = (max(2, (len(c) + 1) // 2), 4 if arc > 3 else 3)
        if far:  # With few sides it would look thin.
            grow = grow + r.mean() * (1 - np.cos(arc / (far[1] - 1))) * .5
        s = np.r_[0, np.cumsum(np.hypot(np.linalg.norm(np.diff(c, axis=0), axis=1), np.diff(q)))]
        count = len(self.sheets.get(part, []))
        self.sheet(part, p, n, (th + arc) / (2 * arc), (s / s[-1])[:, None], island or self.island(part), (2 * arc * r.mean(), s[-1]), fine, count, far=far, grow=grow)
        if solid:
            self.solids.setdefault(part, []).append((count, c, q))
        if twin:
            self.grown.setdefault(part, []).append((*rounded(line, r, caps, blunt), k))
        return line, a, r

    def skin(self, part, shape, middle, rows, sides, axis=(0, 0, 1), island=None, fine=.6, span=(0, np.pi), reach=1.2, lift=0., far=None, grow=0.):
        """The surface of a rounded shape, seen from a point inside it."""
        axis = unit(np.array(axis, float))
        x = unit(np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))]))
        y = np.cross(axis, x)
        down, turn = np.linspace(*span, rows), np.linspace(0, TAU, sides + 1)
        d = axis * np.cos(down)[:, None, None] + (x * np.cos(turn)[None, :, None] + y * np.sin(turn)[None, :, None]) * np.sin(down)[:, None, None]
        low, high = np.zeros(d.shape[:2]), np.full(d.shape[:2], reach)
        middle = np.asarray(middle, float)
        for _ in range(30):
            m = (low + high) / 2
            inside = shape(middle + d * m[..., None]) < 0
            low, high = np.where(inside, m, low), np.where(inside, high, m)
        p = middle + d * low[..., None]
        size = low.mean()
        count = len(self.sheets.get(part, []))
        self.sheet(part, p + d * lift, slope(shape, p), turn / TAU, (down / np.pi)[:, None], island or self.island(part), (TAU * size * .8, np.pi * size), fine, count, far=far or ((rows + 2) // 2, (sides + 3) // 2), grow=grow)

    # --- Things that grow --------------------------------------------------

    def thorn(self, part, line, r, sides=5, rows=(0, .34, .70, 1.), wide=1.25, long=1., far=(2, 4)):
        """A clean cone, slightly curved. All share one place in the texture."""
        line, r = sampled(line, r, 40)
        line = line[0] + (line - line[0]) * long
        i = np.round(np.array(rows) * 39).astype(int)
        c, base = line[i], max(r[:12].max(), r[4]) * wide
        t = np.array(rows)
        q = base * np.where(t < 1, (1 - t) ** .85 * .92 + .06, 0)
        way = unit(np.gradient(line, axis=0))[i]
        a = np.eye(3)[np.argmin(np.abs(way[0]))]
        a = unit(a - way * (way @ a)[:, None])
        b = np.cross(way, a)
        th = np.linspace(0, TAU, sides + 1)
        ring = a[:, None] * np.cos(th)[None, :, None] + b[:, None] * np.sin(th)[None, :, None]
        lean = np.arctan(base / along(line)[-1])
        self.sheet(part, c[:, None] + ring * q[:, None, None], ring * np.cos(lean) + way[:, None] * np.sin(lean), th / TAU, t[:, None], "Thorn", (.10, .42), 1.3, far=far, grow=base * .42 * (1 - t) if far else 0.)

    def spike(self, part, p, way, long, r, bend=.10, **how):
        way = unit(np.array(way, float))
        side = unit(np.cross(way, self.rng.normal(size=3)))
        t = np.linspace(-.06, 1, 12)[:, None]
        self.thorn(part, p + way * long * t + side * long * bend * t ** 2, np.linspace(r, .001, 12), wide=1., **how)

    def spikes(self, part, stems, count, long, keep=None, thick=.13):
        """Thorns on the crests of stems."""
        done = []
        for _ in range(count * 30):
            line, out, r = stems[self.rng.integers(len(stems))]
            i = self.rng.integers(6, len(line) - 6)
            way = unit(line[i + 1] - line[i - 1])
            d = unit(out[i] + np.cross(way, out[i]) * self.rng.normal() * .35 + way * self.pick(-.1, .5))
            p = line[i] + d * r[i] * .82
            if (keep is None or keep(p, d)) and all(np.linalg.norm(p - q) > .10 for q in done):
                done.append(p)
                size = self.pick(*long)
                self.spike(part, p, d, size, size * thick, sides=4, rows=(0, .5, 1), far=None)
                if len(done) == count:
                    break

    def bundle(self, part, core, n, turn, thick, rows=6, sides=4, uneven=.20, stray=.12, first=0., fine=1., fat=1.10, arc=95, sink=.10, caps=(1, 2), over=1, far=3):
        """Thick stems side by side around a core, twisted like a rope. `thick` is how far they stand out of it. `over` more
        lie across them."""
        wide = 1 + self.rng.uniform(-uneven, uneven, n)
        wide /= wide.sum()
        middle = np.cumsum(wide) - wide / 2
        stems = []
        for i in range(n):
            t = np.linspace(self.pick(0, .05), 1 - self.pick(0, .05), 48)
            sway = np.sin(t * self.pick(4, 7) + self.pick(0, 6)) * stray * .5
            th = first + TAU * middle[i] + turn * (t - .5) + sway
            _, out = core.on(t, th)
            whole = np.interp(t, np.linspace(0, 1, len(core.r)), core.r) + thick
            whole = whole * (1 - sink * np.clip(np.abs(2 * t - 1) * 4 - 3, 0, 1) ** 2)
            s = np.sin(np.pi * wide[i]) * fat
            r = whole * s / (1 + s) * (1 + .07 * np.sin(t * self.pick(7, 12) + self.pick(0, 6)))
            p, _ = core.on(t, th, 0.)
            c = core.at(t, core.c)
            p = c + out * (whole * self.pick(.96, 1.04) - r)[:, None]
            stems.append(self.tube(part, p, r, sides, rows, out, np.radians(arc), caps, fine=fine, k=self.pick(0, .35), far=(4, 3) if (i + 1) % far else None))
        for i in range(over):
            t = np.linspace(self.pick(.05, .15), self.pick(.80, .92), 48)
            _, out = core.on(t, first + np.pi * .9 + 2.3 * i - turn * 1.9 * (t - .5) + .2 * np.sin(t * 7))
            whole = np.interp(t, np.linspace(0, 1, len(core.r)), core.r) + thick * .72
            r = .026 * (1 + .12 * np.sin(t * 9 + i)) * np.interp(t, [t[0], t[0] + .12, t[-1] - .12, t[-1]], [.75, 1, 1, .7])
            p = core.at(t, core.c) + out * (whole - .020 * np.clip(np.abs(2 * (t - t[0]) / (t[-1] - t[0]) - 1) * 6 - 5, 0, 1))[:, None]
            stems.append(self.tube(part, p, r, sides, rows, out, np.radians(110), (1, 1), fine=fine, k=self.pick(.62, .82), far=(4, 3)))
        return stems

    def core(self, part, core, sides=6, rows=3, thick=0., fine=.45):
        """The rounded middle of a limb."""
        self.tube(part, core.c, core.r * .97 + thick, sides, rows, caps=(1, 1), fine=fine, k=.05, blunt=.8)

    def laid(self, part, shape, points, r, sides, rows, beats=0., phase=0., lift=.35, over=.5, sunk=False, caps=(0, 0), n=48, arc=100, fine=1., taper=(.78, .95, 1.05, .98, 1.06, 1., .80), k=None, far=True):
        """A stem that lies on a surface, and goes over and under others."""
        t = np.linspace(0, 1, n)
        held = np.clip(np.minimum(t, 1 - t) * 7, 0, 1) if sunk else 1.
        line = settle(shape, spline(np.asarray(points, float), n), r * ((lift + over * np.sin(phase + beats * np.pi * t) * (beats > 0)) * held - .9 * (1 - held)), 14)
        for _ in range(3):
            line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        size = r * np.interp(t, np.linspace(0, 1, len(taper)), np.array(taper) * self.rng.uniform(.95, 1.05, len(taper)))
        return self.tube(part, line, size, sides, rows, slope(shape, line), np.radians(arc), (0, 0) if sunk else caps, fine=fine, k=self.pick(0, .35) if k is None else k, far=far)

    # --- All of a part's triangles -----------------------------------------

    def built(self, part, away=False, armour=False):
        """Points, normals, texture places, triangles, and the island of each triangle: near, or far `away`. Leaves out what
        is buried in stems, or under Ironbark."""
        ps, ns, uvs, ts, names, count = [], [], [], [], [], 0
        solids = self.solids.get(part, [])
        plates = [slab for joint, slab in self.plates if joint == joint_of(part)] if armour and not part.startswith("Bark") else []
        for p, n, uv, island, owner, near, far, grow in self.sheets.get(part, []):
            if away:
                if not far:
                    continue
                i = np.ix_(some(p.shape[0], far[0]), some(p.shape[1], far[1]))
                thicker = np.broadcast_to(grow, len(p))[some(p.shape[0], far[0])][:, None, None]
                p, n, uv = p[i] + n[i] * thicker, n[i], uv[i]
            elif not near:
                continue
            rows, columns = p.shape[:2]
            i = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
            quads = np.stack([i, i + 1, i + columns + 1, i + columns], 1)
            v, m = p.reshape(-1, 3), unit(n.reshape(-1, 3))
            short = np.linalg.norm(v[quads[:, 0]] - v[quads[:, 2]], axis=1) <= np.linalg.norm(v[quads[:, 1]] - v[quads[:, 3]], axis=1) + 1e-7
            t = np.vstack([np.where(short[:, None], quads[:, [0, 1, 2]], quads[:, [0, 1, 3]]), np.where(short[:, None], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]])])
            a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
            cross = np.cross(b - a, c - a)
            keep = np.linalg.norm(cross, axis=1) > 2e-7
            keep &= (np.linalg.norm(a - b, axis=1) > 1e-6) & (np.linalg.norm(b - c, axis=1) > 1e-6) & (np.linalg.norm(c - a, axis=1) > 1e-6)
            t, cross = t[keep], cross[keep]
            wrong = np.einsum("ij,ij->i", cross, m[t].sum(1)) < 0
            t[wrong] = t[wrong][:, ::-1]
            if len(t):
                q = v[t]
                spots = np.concatenate([q, (q + np.roll(q, 1, 1)) / 2, q.mean(1, keepdims=True)], 1)
                hidden = np.zeros(spots.shape[:2], bool)
                for other, c, r in solids:
                    if other == owner:
                        continue
                    ab, x = c[1:] - c[:-1], spots[:, :, None] - c[:-1]
                    h = np.clip((x * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0, 1)
                    hidden |= (np.linalg.norm(x - h[..., None] * ab, axis=-1) - (r[:-1] + (r[1:] - r[:-1]) * h) * .93).min(-1) < -.002
                for slab in plates:
                    hidden |= slab.under(spots)
                t = t[~hidden.all(1)]
            used, t = np.unique(t, return_inverse=True)
            ps.append(v[used]), ns.append(m[used]), uvs.append(uv.reshape(-1, 2)[used]), ts.append(t.reshape(-1, 3) + count)
            names += [island] * len(ts[-1])
            count += len(used)
        return (np.vstack(ps), np.vstack(ns), np.vstack(uvs), np.vstack(ts), np.array(names)) if count else None


# --- Trunk and limbs --------------------------------------------------------

def torso(s):
    """A massive rounded trunk, and the laid hedge on it: stakes that stand all around it, stems that lean across and go
    over and under them, and a few over each shoulder."""
    s.begin(100)
    body, ring = trunk.body, trunk.ring
    s.skin("Trunk", body, (0, -.06, .32), 8, 12, fine=.45)
    stems = []
    n = 8
    for i in range(n):
        a = (i + .5) * TAU / n + s.rng.normal() * .04
        x, y, lean = np.sin(a), np.cos(a), s.pick(-.45, .45)
        path = [ring(a, -.17), ring(a + lean * .8, .05), ring(a + lean * .2, .32), ring(a + lean, .56), at(x * .29, -.14 + y * .18, .85), at(x * .07, -.16 + y * .08, .91)]
        stems.append(s.laid("Trunk", body, path, s.pick(.046, .058), 4, 7, 3, i * np.pi, .05, .30, far=(4, 3) if i % 2 else None))
    for side in SIDES.values():  # They bend up and down, get thinner, and cross those from the other side behind it.
        for i in range(7):
            u = i / 6
            a0, a1 = side * (.02 + .12 * (i % 3) - .12), side * s.pick(3.3, 4.1)
            z0, z1, bend, wave = -.10 + .50 * u, .10 + .64 * u, s.pick(0, 6), s.pick(7, 11)
            path = [ring(a0 + (a1 - a0) * t, z0 + (z1 - z0) * t ** .85 + .05 * np.sin(np.pi * t) + .080 * np.sin(wave * t + bend) * min(t * 3, 1)) for t in np.linspace(0, 1, 13)]
            stems.append(s.laid("Trunk", body, path, s.pick(.050, .064) * (1 - .10 * u), 4, 11, 5, i * np.pi + (side > 0) * 1.3, .50, .65, sunk=True, taper=(.80, 1.0, 1.06, 1.0, .94, .80, .62, .40), far=(5, 3) if i % 3 else None))
        for i in range(3):
            x = side * (.13 + .145 * i)
            path = np.array([at(x * .55, .25, .30 - i * .03), at(x * .9, .22, .50), at(x * 1.02, .08, .74), at(x, -.14, .82), at(x * .92, -.36, .66), at(x * .8, -.42, .40)]) * trunk.BIG
            stems.append(s.laid("Trunk", body, path, s.pick(.050, .060), 4, 7, 2, i * 2.1, .75, .25, sunk=True, far=(4, 3)))
    for low, turn in ((.36, 0.), (.28, 2.6)):  # Young briars, still red, across its breast.
        a = np.linspace(-1.9, 1.7, 30)
        s.laid("Trunk", body, np.array([ring(b, low - .06 * np.cos(b) + .045 * np.sin(b * 4 + turn)) for b in a]), .021, 3, 12, 7, turn, 3.6, .8, sunk=True, fine=1.2, k=.78, far=None)
    s.spikes("Trunk", stems, 7, (.09, .14), lambda p, d: p[2] < .62 or d[1] > .3)
    return stems


def pelvis(s):
    def shape(p):
        d = egg(p, (0, -.010, -.010), (.270, .205, .165))
        for x in SIDES.values():
            d = smin(d, rod(p, (x * .10, 0, .0), (x * .165, 0, -.070), .150, .135), .05)
        return smin(d, egg(p, (0, .0, .160), (.240, .190, .160)), .08)

    s.begin(200)
    s.skin("Hips", shape, (0, 0, .04), 6, 9, fine=.45)
    for i in range(8):
        a = (i + .5) * TAU / 8
        path = [at(np.sin(a + .75 * t) * w * 1.18, np.cos(a + .75 * t) * w * .95, z) for t, z, w in ((0, -.12, .19), (.3, .0, .225), (.6, .14, .212), (1, .29, .225))]
        s.laid("Hips", shape, path, s.pick(.048, .056), 4, 5, lift=.20, far=(3, 3) if i % 2 else None)
    for i, z in enumerate((-.005, .080)):
        a = np.linspace(0, TAU * 1.04, 26) + i * 2.6
        path = np.stack([np.sin(a) * .31, np.cos(a) * .25, z + .03 * np.sin(a + i * 2)], 1)
        s.laid("Hips", shape, path, .038, 3, 11, 9, i * 2, 1.5, .25, sunk=True, far=(6, 3) if i else None)
    for i, (line, r) in enumerate(chosen(s.strands("Fringe"), 7, .15)):  # Boughs that hang over its thighs.
        s.tube("Fringe", line, r * 1.5, 4, 5, island="Frond", twin=False, solid=False, fine=1.2, far=(3, 4) if i < 4 else None, grow=.008)


def chosen(strands, count, apart):
    """The largest, but not too close to each other."""
    kept = []
    for line, r in strands:
        if all(np.linalg.norm(line[len(line) // 2] - other[len(other) // 2]) > apart for other, _ in kept):
            kept.append((line, r))
        if len(kept) == count:
            break
    return kept


CORES = {
    "UpperArm": lambda x: ([(-x * .045, -.005, .085), (x * .012, -.004, .015), (x * .022, -.004, -.090), (x * .008, .0, -.250), (0, 0, -UPPER - .025)], [.110, .158, .158, .122, .100]),
    "Forearm": lambda x: ([(0, .004, .050), (0, -.004, -.030), (x * .010, .004, -.130), (x * .006, .008, -.250), (0, .0, -FORE + .055), (0, 0, -FORE - .005)], [.092, .140, .168, .150, .102, .078]),
    "Thigh": lambda x: ([(-x * .010, 0, .070), (x * .012, 0, -.030), (x * .014, .006, -.150), (x * .006, .006, -.280), (0, 0, -THIGH - .030)], [.110, .146, .150, .124, .096]),
    "Shin": lambda x: ([(0, -.004, .050), (0, -.006, -.030), (0, -.014, -.120), (0, -.010, -.250), (0, 0, -SHIN - .010)], [.090, .114, .122, .098, .086]),
}


def limbs(s):
    for side, x in SIDES.items():
        for name, n, turn, thick, count, long in (("UpperArm", 6, 1.3, .042, 2, (.07, .10)), ("Forearm", 7, 1.5, .044, 4, (.07, .11)), ("Thigh", 6, 1.1, .038, 2, (.06, .09)), ("Shin", 6, 1.25, .036, 2, (.06, .08))):
            s.begin(300 + x + 10 * len(name))
            part = name + side
            core = Core(*CORES[name](x))
            s.core(part, core)
            stems = s.bundle(part, core, n, turn, thick, rows=5, sides=3 if name in ("Thigh", "Shin") else 4, first=s.pick(0, 6), caps=(1, 2) if name in ("UpperArm", "Thigh") else (2, 1), over=name != "Shin", far=9 if name in ("UpperArm", "Forearm") else 3)
            for line, r in s.strands(f"{name}Thorns{side}"):
                if along(line)[-1] > .09:
                    s.thorn(part, line, r, *((5, (0, .34, .70, 1.)) if along(line)[-1] > .2 else (4, (0, .45, 1))), far=(2, 4) if along(line)[-1] > .13 else None)
            s.spikes(part, stems, count, long, (lambda p, d: d[0] * -x < .45) if name in ("UpperArm", "Thigh", "Shin") else None)


def feet(s):
    sole = -ANKLE

    def shape(p):
        d = egg(p, (0, -.010, -.060), (.092, .120, .062))
        d = smin(d, rod(p, (0, -.004, .03), (0, .0, -.05), .078, .086), .03)
        d = smin(d, rod(p, (0, .05, -.055), (0, .150, -.080), .075, .055, (1.5, 1, 1)), .03)
        return smax(d, sole + .003 - p[..., 2], .006)

    for side in SIDES:
        part = "Foot" + side
        s.skin(part, shape, (0, .02, -.050), 5, 8, fine=.7)
        for line, r in s.strands(part):
            if r.max() < .025:
                continue
            ahead = line[-1, 1] > 0
            line = line.copy()
            line[:, 2] = np.maximum(line[:, 2], sole + r * .85)
            s.tube(part, line, r * 1.12, 4, 6 if ahead else 4, at(0, .15, 1.), np.radians(120), (0, 1), blunt=.9, far=(3, 3) if ahead else (2, 3))


def hands(s):
    """Three fingers and a thumb, thick as branches, closed around the stake."""
    for side, x in SIDES.items():
        part = "Hand" + side

        def shape(p):
            d = egg(p, (0, -.008, -.070), (.112, .058, .092))
            d = smin(d, rod(p, (0, 0, .045), (0, -.004, -.050), .076, .078), .04)
            d = smin(d, egg(p, (-x * .075, -.040, -.040), (.052, .055, .060)), .03)
            q = p - GRIP
            return smax(d, STAKE + .002 - np.hypot(q[..., 1], q[..., 2]), .006)

        s.skin(part, shape, (0, .004, -.045), 6, 7, fine=.8)
        for line, r in s.strands(part)[:12]:
            if r.max() < .030 or along(line)[-1] < .3:
                continue
            away = line - GRIP * [0, 1, 1]
            away[:, 0] = 0
            s.tube(part, line, r * 1.09, 4, 9, unit(away), np.radians(120), (0, 1), blunt=.8, far=(4, 3))
        for line, r in s.strands(f"HandThorns{side}"):
            far = np.linalg.norm((line - GRIP)[:, 1:], axis=1)
            if far[-1] > far[len(far) // 3] + .03:  # Those that stand on the knuckles.
                s.thorn(part, line, r, 4, (.12, .5, 1), .9, far=None)


# --- Stake -------------------------------------------------------------------

def stake(s):
    """Three stems twisted into one: a tube with three lobes that wind around it."""
    s.begin(400)
    z = np.linspace(BUTT, NECK_ - .02, 14)
    line = np.stack([.012 * np.sin(z * 1.7), .010 * np.sin(z * 2.3 + 1), z], 1)
    r = .049 * np.interp(z, [BUTT, -.3, 2.0, NECK_], [1.10, 1.0, .94, .86]) * 1.06
    a = np.linspace(0, TAU, 10)
    turn = z * 4.6 + .35 * np.sin(z * 2.1)
    lobes = 1 + .13 * np.cos(3 * (a[None] - turn[:, None]))
    rim = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    slant = .13 * 3 * np.sin(3 * (a[None] - turn[:, None]))
    round_ = np.stack([-np.sin(a), np.cos(a), 0 * a], -1)
    p = line[:, None] + rim[None] * (r[:, None] * lobes)[..., None]
    n = unit(rim[None] + round_[None] * slant[..., None])
    s.sheet("Stake", p, n, a / TAU, ((z - BUTT) / (NECK_ - BUTT))[:, None], "Stake.Shaft", (.32, NECK_ - BUTT), .85, 0, far=(5, 6), grow=.010)
    s.tube("Stake", [(0, .012, BUTT - .035), (0, .012, BUTT + .01), (0, .010, BUTT + .06)], [.040, .066, .046], 6, 3, caps=(1, 0), island="Stake.Knot", twin=False, solid=False, far=(3, 5))
    for line, r in s.strands("StakeThorns")[:3]:
        s.thorn("Stake", line, r, 4, (0, .5, 1), far=None)
    for i in range(7):
        z = np.interp(i, [0, 6], [.98, 2.22]) + s.pick(-.05, .05)
        a = i * 2.4 + s.pick(-.3, .3)
        s.spike("Stake", at(np.cos(a) * .040, np.sin(a) * .040, z), at(np.cos(a), np.sin(a), .45), s.pick(.08, .13), .0125, sides=4, rows=(0, .5, 1), far=(2, 4) if i % 2 else None)


def point(s):
    """Whittled to a long point and hardened in the fire. The flats of it stay sharp."""
    low, high = NECK_ - .06, TIP
    t = np.array([0, .25, .55, .8, 1.])
    r = .0475 * (1 - t ** 1.35) + .002
    a = np.linspace(0, TAU, 8)
    for i in range(7):  # A flat at a time.
        c = np.stack([np.cos(a[i:i + 2]), np.sin(a[i:i + 2]), 0 * a[:2]], -1)
        p = c[None] * r[:, None, None] + (low + (high - low) * t)[:, None, None] * at(0, 0, 1)
        n = np.broadcast_to(unit(unit(c.sum(0)) + at(0, 0, .09)), p.shape)
        s.sheet("Point", p, n, (i + np.array([0, 1])) / 7, t[:, None], "Point", (.26, .58), 1.2, far=(3, 2), grow=.012)
    s.tube("Point", [(0, 0, NECK_ - .030), (0, 0, NECK_ + .015), (0, 0, NECK_ + .060)], [.053, .058, .053], 9, 3, caps=(0, 0), island="Point.Cord", twin=False, solid=False, fine=1.3, far=(2, 6), grow=.012)
    for z, up in ((NECK_ - .030, -1), (NECK_ + .060, 1)):  # Its rims.
        a = np.linspace(0, TAU, 10)
        rim = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
        s.sheet("Point", np.stack([rim * .053, rim * .036]) + at(0, 0, z), np.broadcast_to(at(0, 0, up), (2, 10, 3)), a / TAU, np.array([[.0], [.1]]) if up < 0 else np.array([[1.], [.9]]), "Point.Cord")


# --- Head and back -----------------------------------------------------------

def skull(s):
    """A rounded woven lump with a hollow in front. Stems run from the brow over the crown, and from the chin around the cheeks."""
    s.begin(500)
    big = lambda shape: lambda p: shape(p / SIZE) * SIZE
    whole, hole = big(lump), big(gap)
    a = np.linspace(0, TAU, 13)
    # Its outside, from the rim of the hollow to the neck.
    middle = at(0, .10, .0) * SIZE

    def outward(d, shape, start):
        low, high = np.zeros(d.shape[:-1]), np.full(d.shape[:-1], .8)
        for _ in range(30):
            m = (low + high) / 2
            inside = shape(start + d * m[..., None]) < 0
            low, high = np.where(inside, m, low), np.where(inside, high, m)
        return start + d * low[..., None]

    rim = np.stack([np.cos(a) * .128, 0 * a, np.sin(a) * .083 - .008], -1) * SIZE
    rim = rim + at(0, 1, 0) * np.array([outward(at(0, 1, 0)[None], whole, r * [1, 0, 1] + at(0, .10, 0))[0, 1] for r in rim])[:, None] * .97
    first = unit(rim - middle)
    back = unit(np.stack([np.cos(a) * .10, 0 * a - 1, np.sin(a) * .10], -1))
    rows = [rim]
    for t in (.18, .42, .66, .86):
        rows.append(outward(unit(first * (1 - t) + back * t + unit(np.stack([np.cos(a), 0 * a, np.sin(a)], -1)) * np.sin(np.pi * t) * .8), whole, middle))
    p = np.array(rows)
    s.sheet("Head", p, slope(whole, p), a / TAU, np.linspace(0, 1, 5)[:, None], "Head.Core", (1.1, .5), .5, 0, far=(4, 8))
    # The hollow.
    deep = [rim] + [np.stack([np.cos(a) * .118 * k, 0 * a + y, np.sin(a) * .075 * k - .010], -1) * SIZE for y, k in ((.225, 1.), (.165, .72), (.145, 0.))]
    p = np.array(deep)
    n = unit(np.stack([np.stack([-np.cos(a) * k, 0 * a + y, -np.sin(a) * k], -1) for k, y in ((.6, .8), (1, .15), (.6, .8), (0, 1.))]))
    s.sheet("Head", p, n, a / TAU, np.array([0, .45, .8, 1.])[:, None], "Head.Hollow", (.62, .30), 1.3, 0, far=(3, 8))
    # Its stems.
    stems = []
    for i in range(9):
        u = (i / 8 - .5) * 2
        path = np.array([at(u * .150, .285 - .05 * u * u, .062 + .012 * (i % 2)), at(u * .175, .215, .165 - .07 * u * u), at(u * .190, .080, .185 - .09 * u * u), at(u * .175, -.080, .125 - .06 * u * u), at(u * .165, -.200, .04 - .05 * u * u)])
        path[1:, 0] += .030 * np.sin(np.arange(4) * 1.7 + i * 2.1)
        stems.append(s.laid("Head", whole, path * SIZE, s.pick(.023, .030) * SIZE, 4, 6, 2.5, i * 2.4, .40, .45, sunk=True, fine=1.35, far=(4, 3) if i % 3 != 1 else None))
    for x in SIDES.values():
        for i in range(5):
            u = i / 4
            path = np.array([at(-x * .040 * (1 - u), .325 - .04 * u, -.160 + .030 * u), at(x * (.070 + .070 * u), .292 - .035 * u, -.146 + .066 * u), at(x * (.150 + .025 * u), .195, -.115 + .165 * u),
                             at(x * .205, .060, -.075 + .170 * u), at(x * .180, -.100, -.065 + .130 * u), at(x * .120, -.220, -.060 + .08 * u)])
            stems.append(s.laid("Head", whole, path * SIZE, s.pick(.021, .027) * SIZE, 4, 7, 2.5, i * np.pi + x, .45, .35, sunk=True, fine=1.35, far=(4, 3) if i % 2 == 0 else None))
    for i in range(3):
        x = (i - 1) * .07
        s.laid("Head", whole, np.array([at(x * .5, .325, -.125), at(x, .240, -.165), at(x * 1.2, .080, -.150), at(x * 1.3, -.14, -.12)]) * SIZE, .026 * SIZE, 4, 5, lift=.35, sunk=True, fine=1.35, far=None)
    s.spikes("Head", stems, 5, (.05, .08), lambda p, d: p[1] < .25)


def ember(x):
    """Further forward than they are, to be seen between the bars from above."""
    return EYE * [x, 1, 1] * SIZE + at(0, .034, 0)


def face(s):
    """What its look has over the gap: a bough, something that bars it, and embers behind."""
    look = s.look
    boughs = [(line, r) for line, r in s.strands("Bough") if r.max() > .0105][:7]
    for i, (line, r) in enumerate(boughs):
        main = i == 0
        s.tube("Bough", line, r * (1.10 if main else 1.2), 6 if main else 4, 17 if main else 4, caps=(1, 1) if look.get("broken") else (0, 0), solid=False, twin=False, far=(8, 4) if main else (2, 4), grow=.008)
    if "bars" in look:  # Thorns, let down like the gate of a keep, and briars woven through them.
        front = lambda x: .345 - 1.5 * x * x
        for line, r in s.strands("Bars"):
            s.thorn("Bars", line, r * .85, 4, (0, .40, .78, 1), 1.0)
        for n, (z0, z1) in enumerate(look["across"]):
            x = np.linspace(-.165, .165, 34)
            line = np.stack([x, front(x) + np.sin((x / .165 * len(look["bars"]) / 2 + n) * np.pi) * .012 - .02 * (np.abs(x) > .15), z0 + (z1 - z0) * (x / .33 + .5)], 1) * SIZE
            s.tube("Bars", line, np.full(34, .0125), 3, 9, at(0, 1, 0), np.radians(125), solid=False, twin=False, fine=1.2, far=(4, 3) if n else None, grow=.006)
    for i, (line, r) in enumerate(s.strands("BoneBars")):  # The ribs of an ox on their breastbone, like a visor.
        s.tube("BoneBars", line, r * 1.25, 5, 7, caps=(1, 1), solid=False, twin=False, fine=1.2, far=(4, 4), grow=.004)
    if look.get("shut"):  # Stems have closed the gap, but for a crack that its ember looks through.
        s.begin(510)
        for i in range(7):
            z, x = -.085 + .150 * i / 6, (-1) ** i
            path = spline(np.array([at(-x * .150, .235, z - .02), at(-x * .080, .312, z + .006), at(0, .342, z + x * .010), at(x * .080, .312, z - .006), at(x * .150, .235, z + .02)]), 40)
            off = path[:, 2] - EYE[2]
            path[:, 2] += np.sign(z - EYE[2]) * np.clip(.050 - np.abs(off), 0, 1) * np.exp(-((path[:, 0] - look["eyes"][0] * EYE[0]) / .050) ** 2)
            s.tube("Shut", path * SIZE, s.pick(.018, .023) * SIZE * np.interp(np.linspace(0, 6, 40), range(7), [.7, 1., 1.1, .95, 1.05, .9, .6]), 5, 7, at(0, 1, 0), np.radians(125), fine=1.3, k=s.pick(.1, .4), far=(4, 3))
    if look.get("crossed"):  # Boughs have fallen across the gap.
        for path, r in ((((-.170, .235, -.125), (-.105, .322, -.080), (-.010, .356, -.020), (.070, .345, .045), (.130, .305, .095)), .0225), (((.165, .235, -.105), (.120, .312, -.070), (.052, .352, -.005), (.030, .352, .070), (.035, .330, .110)), .0150),
                        (((-.030, .300, -.150), (-.024, .345, -.100), (-.012, .372, -.020), (-.018, .360, .060), (-.040, .330, .110)), .0130), (((-.178, .215, .010), (-.120, .305, .012), (-.040, .362, -.050), (.060, .345, -.090), (.130, .270, -.120)), .0125)):
            s.tube("Crossed", np.array(path) * SIZE, r * SIZE * np.array([.8, 1., 1.1, .95, 1.05, .9]), 5, 8, caps=(1, 1), fine=1.3, k=.3, solid=False, far=(3, 4), grow=.005)
    s.embers = [ember(x) + at(0, .085 if look.get("shut") else 0, 0) for x in look["eyes"]]  # Nearer, if there is but a crack.
    for p in s.embers:
        s.skin("Embers", lambda q, p=p: egg(q, p, (.050, .032, .035)), p, 4, 7, (0, 1, 0), f"{s.name}.Embers", 2., (0, 2.2), .1, far=(2, 7), grow=.012)


def back(s):
    """Its great thorns, and some smaller ones on them."""
    s.begin(600)
    small = 0
    for line, r in s.strands("BackThorns"):
        long = along(line)[-1]
        if long > .24:
            s.thorn("BackThorns", line, r, 5, (.03, .30, .66, 1.) if long > .42 else (.03, .45, 1.), 1.15, far=(2, 4))
        elif long > .09 and small < 8:
            small += 1
            s.thorn("BackThorns", line, r, 3, (0, .5, 1), 1.2, far=None)


# --- What was in the ground when it grew -------------------------------------

def put(p, way, up, size=1.):
    """Moves points that were made around the origin: their +Y then looks along `way`, and their +Z along `up`."""
    y = unit(at(*way))
    z = unit(at(*up) - y * (at(*up) @ y))
    m = np.stack([np.cross(y, z), y, z])
    return lambda q: q * size @ m + at(*p), lambda n: n @ m


def normals(p):
    """Of a grid of points. Which side they point to has to be made right after."""
    return unit(np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)))


def shoulder_blade(s, p, way, up, size):
    """Of an ox: a fan of bone, a little thicker than it is."""
    place, turn = put(p, way, up, size)
    y, a = np.array([-.02, .05, .14, .26, .37])[:, None], np.linspace(-1, 1, 5)[None]
    t = np.clip(y / .36, 0, 1)
    half, middle = .030 + .118 * t ** .85, -.030 * t
    x = middle + a * half
    z = -(.55 * (y - .1) ** 2 + .9 * (x - middle) ** 2)
    for side in (1, -1):
        q = np.stack(np.broadcast_arrays(x, y + .02 * np.cos(a * 1.4) * t, z + side * (.016 * (1 - np.abs(a) ** 3) + .002)), -1)
        n = normals(q)
        s.sheet("Relics", place(q), turn(n * np.sign(n[..., 2:] * side)), a / 2 + .5, t, s.island("Relics"), (.30, .42), 1., far=(3, 3) if side > 0 else None, grow=.004)


def horse_skull(s, p, way, up, size):
    """Long, and without its lower jaw."""
    place, turn = put(p, way, up, size)

    def shape(q):
        m = np.stack([np.abs(q[..., 0]), q[..., 1], q[..., 2]], -1)
        d = egg(m, (0, -.035, .004), (.074, .100, .070))
        d = smin(d, egg(m, (0, .070, .014), (.092, .110, .058)), .03)
        d = smin(d, rod(m, (0, .110, .004), (0, .400, -.030), .064, .034, (1.05, 1, .95)), .03)
        d = smin(d, rod(m, (0, .380, -.036), (0, .485, -.062), .038, .026, (1.25, 1, .8)), .02)
        d = smin(d, rod(m, (.046, .150, -.045), (.030, .345, -.066), .034, .022, (.8, 1, 1.1)), .02)
        return smin(d, egg(m, (.092, .100, .012), (.034, .056, .046)), .014)

    y = np.array([-.128, -.09, -.01, .075, .13, .22, .33, .43, .495, .512])
    a = np.linspace(0, TAU, 9) + .39
    middle = np.stack([0 * y, y, np.interp(y, (-.1, .1, .4, .5), (.004, .004, -.035, -.064))], 1)
    way_ = np.stack([np.cos(a), 0 * a, np.sin(a)], -1)
    low, high = np.zeros((len(y), 9)), np.full((len(y), 9), .3)
    for _ in range(26):
        m = (low + high) / 2
        inside = shape(middle[:, None] + way_ * m[..., None]) < 0
        low, high = np.where(inside, m, low), np.where(inside, high, m)
    q = middle[:, None] + way_ * np.maximum(low, .001)[..., None]
    s.sheet("Relics", place(q), turn(slope(shape, q)), (a - a[0]) / TAU, ((y - y[0]) / (y[-1] - y[0]))[:, None], s.island("Relics"), (.42, .66), 1., far=(5, 6), grow=.006)


def nest(s, p, way, r):
    """Of a thrush: a cup of twigs, and three blue eggs."""
    up, y = unit(at(*way)), at(0, 1, 0)
    place, turn = put(p, y - up * (y @ up), up)
    a = np.linspace(0, TAU, 9)
    profile = np.array([(.30, -.62, .1, -1), (.92, -.28, .8, -.6), (1.12, .10, 1, .0), (1.02, .52, .3, 1.), (.72, .30, -.9, .5), (.40, -.02, -.6, .8), (.02, -.08, 0, 1.)])
    ring = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    q = (ring[None] * profile[:, 0, None, None] + profile[:, 1, None, None] * at(0, 0, 1)) * r
    n = unit(ring[None] * profile[:, 2, None, None] + profile[:, 3, None, None] * at(0, 0, 1))
    s.sheet("Nest", place(q) * SIZE, turn(n), a / TAU, np.linspace(0, 1, 7)[:, None], s.island("Nest"), (.55, .30), 1.2, far=(4, 6), grow=.006)
    for a in (.4, 2.4, 4.6):
        middle = place(at(np.cos(a) * r * .27, np.sin(a) * r * .27, r * .26)) * SIZE
        s.skin("Eggs", lambda q, m=middle: egg(q, m, (r * .25 * SIZE, r * .29 * SIZE, r * .25 * SIZE)), middle, 4, 6, up, f"{s.name}.Eggs", 1.6, (0, 2.0), .1, far=None)


def relics(s):
    look = s.look
    bones = [b for b in s.strands("Bones") if along(b[0])[-1] > .15]
    for line, r in bones[:6]:  # Ribs, and long bones.
        s.tube("Relics", line, r * 1.2, 4, 7, caps=(0, 1), solid=False, twin=False, far=(3, 4), grow=.006)
    if "blade" in look:
        shoulder_blade(s, *look["blade"])
    if "skull" in look:
        horse_skull(s, *look["skull"])
    for i, (line, r) in enumerate(s.strands("Antler")[:5]):
        s.tube("Antler", line, r * 1.25, 5, 9 if i == 0 else 4, caps=(1, 0), solid=False, twin=False, far=(5, 4) if i == 0 else (2, 4), grow=.005)
    if "nest" in look:
        nest(s, *look["nest"])


# --- Gear --------------------------------------------------------------------

def flint(s):
    """A great leaf of dark stone in the split end of the stake, and two more like barbs. Their edges are sharp."""
    leaves = [((0, 0, NECK_ - .02), (0, 0, 1), (1, 0, 0), .66, .122, .0230)]
    leaves += [((x * .012, 0, z), (x * .66, 0, .58), (.58, 0, -x * .66), long * 1.1, .060, .0140) for x, z, long in ((1, NECK_ - .085, .270), (-1, NECK_ - .135, .245))]
    for i, (foot, way, edge, long, wide, thick) in enumerate(leaves):
        way = unit(at(*way))
        edge = unit(at(*edge) - way * (at(*edge) @ way))
        t = np.array([0, .10, .26, .48, .70, .90, 1.] if i == 0 else [0, .16, .45, .78, 1.])[:, None]
        a = np.linspace(-1, 1, 5 if i == 0 else 3)[None]
        half = wide * np.interp(t, [0, .06, .16, .28, .45, .65, .82, .93, 1], [.50, .74, .96, 1., .90, .67, .40, .19, .02])
        for side in (1, -1):
            x = side * thick * .92 * (1 - np.abs(a) ** 1.35) * (1 - .55 * t)
            p = at(*foot) + np.cross(way, edge) * x[..., None] + edge * (a * half)[..., None] + way * np.broadcast_to(t * long, x.shape)[..., None]
            n = normals(p)
            n *= np.sign((n @ np.cross(way, edge)) * side)[..., None]
            s.sheet("Flint", p, n, a / 2 + .5, t, s.island("Flint"), (wide * 2, long), 1.4, far=(4, 3) if i == 0 else (3, 3) if side > 0 else (3, 2))
    s.tube("FlintBinding", [(0, 0, NECK_ - .230), (0, 0, NECK_ - .19), (0, 0, NECK_ - .11), (0, 0, NECK_ - .01), (0, 0, NECK_ + .060)], [.052, .060, .055, .061, .050], 8, 5, caps=(1, 1), solid=False, twin=False, fine=1.2, far=(2, 6), grow=.010)


class Slab:
    """A piece of thick bark. It runs from `foot` along `way`, its outside looks `out`, and it bends around with a radius of
    `bend`. `wide` is half its width, and `hollow` curls its end outwards. The numbers are those of `bark.py`."""

    def __init__(self, foot, way, out, long, wide, bend, thick=.034, taper=.85, jag=.07, hollow=0.):
        way = unit(at(*way))
        out = unit(at(*out) - way * (at(*out) @ way))
        self.m, self.foot, self.long, self.wide, self.bend, self.thick, self.taper, self.jag, self.hollow = np.stack([np.cross(way, out), out, way]), at(*foot), long, wide, bend, thick, taper, jag, hollow

    def place(self, u, h, z):
        """From how far around it, how high above its inside, and how far along it."""
        a = u / self.bend
        y = np.cos(a) * (self.bend + h) - self.bend + self.hollow * np.clip(z / self.long, 0, 1.2) ** 2 * self.long
        return np.stack([np.sin(a) * (self.bend + h), y, z], -1) @ self.m + self.foot

    def under(self, p):
        q = (p - self.foot) @ self.m.T
        z = q[..., 2]
        y = q[..., 1] - self.hollow * np.clip(z / self.long, 0, 1.2) ** 2 * self.long + self.bend
        u, h = np.arctan2(q[..., 0], y) * self.bend, np.hypot(q[..., 0], y) - self.bend
        return (np.abs(u) < self.wide * (1 + (self.taper - 1) * np.clip(z / self.long, 0, 1)) * .86) & (z > .03) & (z < self.long * .92 - self.jag * .4) & (h < self.thick * .5) & (h > -.24)


SLABS = [("BarkWall", (x, -.450 + .5 * x * x, .400), (lean, -.12, 1), (x * 1.3, -1, -.10), long, wide, .42, dict(thick=.044, taper=.80, jag=.12)) for x, long, wide, lean in ((-.330, .76, .150, -.28), (.010, .95, .168, .03), (.350, .82, .155, .30))]
SLABS += [("BarkBreast", (x, .378 - 1.0 * x * x + (.02 if x == 0 else 0), z), (-x * .25, -.10, -1), (x * 2.0, 1, .05), long, wide, .26, dict(taper=.72, jag=.09)) for x, z, long, wide in ((-.215, .440, .460, .105), (.210, .460, .480, .102), (.0, .400, .540, .120))]
for _side, _s in SIDES.items():
    SLABS += [("BarkShoulder" + _side, (_s * .600, .020, .560), (_s * .62, .05, -.78), (_s * .84, .10, .55), .440, .215, .26, dict(taper=.80, hollow=.18, thick=.040, jag=.10)),
              ("BarkShoulder" + _side, (_s * .250, -.030, .790), (_s * .97, .04, -.16), (_s * .18, .02, .98), .560, .225, .34, dict(taper=.92, hollow=.14, thick=.042, jag=.10)),
              ("BarkShoulder" + _side, (_s * .360, .200, .640), (_s * .56, .50, -.62), (_s * .30, .80, .50), .350, .115, .24, dict(taper=.80, hollow=.12)),
              ("BarkHip" + _side, (_s * .300, .100, .055), (_s * .22, .10, -1), (_s * 1, .42, .15), .370, .125, .20, dict(taper=.80, hollow=.06)),
              ("BarkHip" + _side, (_s * .250, -.170, .050), (_s * .16, -.16, -1), (_s * .7, -1, .15), .340, .115, .20, dict(taper=.80, hollow=.06)),
              ("BarkForearm" + _side, (0, -.205, -.425), (0, -.08, 1), (0, -1, 0), .560, .140, .165, dict(taper=1.10, jag=.09, hollow=.04)),
              ("BarkShin" + _side, (0, .150, -.300), (0, .06, 1), (0, 1, 0), .395, .118, .135, dict(taper=1.12, jag=.08, hollow=.06))]


def ironbark(s):
    """Slabs of split bark: a rounded outside, and a rim with sharp edges."""
    s.begin(800)
    for part, foot, way, out, long, wide, bend, more in SLABS:
        slab = Slab(foot, way, out, long, wide, bend, **more)
        s.plates.append((joint_of(part), slab))
        a, t = np.linspace(-1, 1, 5), np.array([0, .36, .70, 1.])
        rag = np.zeros((4, 5))
        rag[0], rag[-1] = s.rng.uniform(-.1, .6, 5) * slab.jag, -s.rng.uniform(-.1, .9, 5) * slab.jag
        half = wide * (1 + (slab.taper - 1) * t)[:, None] * (1 + s.rng.uniform(-.09, .09, (4, 5)) * (np.abs(a) == 1))
        u, z = a[None] * half, t[:, None] * long + rag
        high = slab.thick * (.88 + s.rng.uniform(-.10, .10, (4, 5)))
        p = slab.place(u, high, z)
        n = normals(p)
        n *= np.sign((n * (p - slab.place(u, 0 * high - .01, z))).sum(-1, keepdims=True))
        name = s.island(part)
        s.sheet(part, p, n, a / 2 + .5, t[:, None], name, (wide * 2, long), 1., far=(3, 3), grow=.006)
        # Its rim: around the outside, and down to the inside.
        i = [(0, k) for k in range(5)] + [(k, 4) for k in range(1, 4)] + [(3, k) for k in (3, 2, 1, 0)] + [(k, 0) for k in (2, 1, 0)]
        i, k = np.array(i).T
        top, low = p[i, k], slab.place(u[i, k] * .97, 0 * u[i, k] - .002, z[i, k])
        middle = p.mean((0, 1))
        way_ = np.gradient(top, axis=0)
        m = unit(np.cross(way_, top - low))
        m *= np.sign(((top - middle) * m).sum(1, keepdims=True))
        uv = np.stack([a[k] / 2 + .5, t[i]], 1)
        inner = .5 + (uv - .5) * .94
        s.sheet(part, np.stack([top, low]), np.stack([m, m]), np.stack([uv[:, 0], inner[:, 0]]), np.stack([uv[:, 1], inner[:, 1]]), name, far=None)


# --- Blossom -----------------------------------------------------------------

def card(s, part, middle, up, across, size, shape, sprig, **how):
    """A square with a picture of flowers, a little bent. It is lit like the body behind it, so that all of them look like one
    mass."""
    a, b = np.linspace(-1, 1, 3)[:, None], np.linspace(-1, 1, 2)[None]
    bend = s.pick(.05, .13) * (1 - a * a) + 0 * b
    p = middle + ((a + 0 * b)[..., None] * up + (b + 0 * a)[..., None] * across) * size / 2 + bend[..., None] * np.cross(across, up) * size
    turn = s.rng.choice([-1, 1])
    s.sheet(part, p, unit(slope(shape, p) + at(0, 0, .45)), .5 + .47 * b * turn, .5 + .47 * a, CARDS[2 * sprig + s.rng.integers(2)], (.30, .30), 1.5, **how)


def blossom(s, name, part, shape, count, size):
    """Drifts of it where the flowers of the high-detail model are: crossed pairs of cards that lean to either side, and
    sprigs that stand out between them. Far away it has fewer and larger ones."""
    q = s.flowers(name)
    if not len(q):
        return
    s.begin(900 + 7 * s.look["seed"] + len(part))
    rng = s.rng
    if part == "HeadBlossom":  # Not over its embers.
        q = q[np.all([np.hypot(*(q - p)[:, [0, 2]].T) > .115 for p in s.embers], 0) | (q[:, 1] < .2)]
    q = q[rng.choice(len(q), min(len(q), 2500), False)]
    twigs = [line for line, _ in s.strands("BlossomTwigs" if name == "Blossom" else name.replace("Blossom", "Twigs")) if along(line)[-1] > .08]
    for near, many, wide in ((True, count, size), (False, max(count // 3, 2), size * 1.5)):
        how = dict(near=near, far=None if near else (3, 2))
        left, made = np.ones(len(q), bool), 0
        while made < many:
            if not left.any():
                left[:] = True  # A second layer.
            some = q[left]
            crowd = np.linalg.norm(some[rng.choice(len(some), min(len(some), 60), False)][:, None] - some, axis=-1) < wide * .5
            middle = some[crowd[(crowd.sum(1) * rng.uniform(.6, 1., len(crowd))).argmax()]].mean(0)
            out = unit(slope(shape, middle[None])[0] + at(0, 0, .60))
            left &= np.linalg.norm(q - middle, axis=1) > wide * .42
            big = wide * rng.uniform(.80, 1.20)
            close = [line for line in twigs if np.linalg.norm(line.mean(0) - middle) < wide * .5]
            if made % 7 == 6 and close:  # Along a twig.
                line = max(close, key=lambda line: (line[-1] - line[0]) @ out)
                up = unit(line[-1] - line[0])
                across = unit(np.cross(up, out + at(*rng.normal(size=3)) * .2))
                card(s, part, line[0] + up * big * .42, up, across, big, shape, True, **how)
                made += 1
                continue
            up = unit(np.cross(out, rng.normal(size=3)))
            side = np.cross(up, out)
            for lean in (rng.uniform(.25, .60), -rng.uniform(.25, .60)):
                card(s, part, middle + side * np.sign(lean) * big * .08, up, side * np.cos(lean) + out * np.sin(lean), big, shape, False, **how)
                made += 1


# Places in the texture that many things share. Thorns and hanging boughs are painted from one of a kind, by itself, and
# cards of blossom with a picture of a spray: two from above, and two from the side.
CARDS = [f"Card{i}" for i in range(4)]
SHARED = {"Thorn", "Frond", *CARDS}
PROTO = "Proto"


def protos(s):
    z = np.linspace(0, .42, 40)
    line = np.stack([0 * z, .05 * (z / .42) ** 2 * .42, z], 1)
    s.thorn(PROTO + "Thorn", line, np.linspace(.033, .001, 40), 14, np.linspace(0, 1, 15), 1.)
    t = np.linspace(0, 1, 40)
    s.grown[PROTO + "Thorn"] = [(line, .033 * ((1 - t) ** .85 * .92 + .06) * np.minimum(1, (1 - t) * 12 + .05), 0.)]
    line, r = chosen(s.strands("Fringe"), 1, 1)[0]
    s.tube(PROTO + "Frond", line, r * 1.5, 14, 14, island="Frond")


def whole(s):
    """Everything that one look may wear."""
    protos(s)
    for make in (torso, pelvis, limbs, feet, hands, stake, point, flint, ironbark, skull, face, back, relics):
        make(s)
    blossom(s, "Blossom", "Blossom", trunk.body, 64 + s.look["blossom"] // 8, .225)
    blossom(s, "HeadBlossom", "HeadBlossom", lambda p: lump(p / SIZE) * SIZE, 16 if s.look.get("beard") else 8, .175)
    for side, x in SIDES.items():
        arm = Core(*CORES["UpperArm"](x))
        blossom(s, "ArmBlossom" + side, "ArmBlossom" + side, lambda p, c=arm: rod(p, c.c[8], c.c[24], c.r[8] + .02, c.r[24] + .02), 8, .19)
    return s


# What each look has of its own, with its own place in the texture.
OWN = {"Bough", "Bars", "BoneBars", "Shut", "Crossed", "Relics", "Antler", "Nest", "Eggs"}
# Which joint moves a part that isn't named after one.
JOINT = {"Trunk": "Chest", "Point": "Stake", "Flint": "Stake", "FlintBinding": "Stake", "Fringe": "Hips", "BackThorns": "Chest", "Blossom": "Chest", "Relics": "Chest", "Antler": "Chest", "Bough": "Head", "Bars": "Head", "BoneBars": "Head",
         "Shut": "Head", "Crossed": "Head", "Nest": "Head", "Eggs": "Head", "Embers": "Head", "HeadBlossom": "Head", "BarkWall": "Chest", "BarkBreast": "Chest"}
for _side in SIDES:
    JOINT |= {f"BarkShoulder{_side}": "Chest", f"BarkHip{_side}": "Hips", f"BarkForearm{_side}": f"Forearm{_side}", f"BarkShin{_side}": f"Shin{_side}", f"ArmBlossom{_side}": f"UpperArm{_side}"}
BARK = {part for part in JOINT if part.startswith("Bark")}
GEAR = {"": {"Point"}, "Weapon": {"Flint", "FlintBinding"}, "Armour": {"Point"} | BARK, "Both": {"Flint", "FlintBinding"} | BARK}
WORN = set().union(*GEAR.values())


def joint_of(part):
    """Which joint moves a part."""
    return "Chest" if part.startswith(PROTO) else JOINT.get(part, part)
