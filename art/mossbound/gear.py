"""What was buried with it, and what it has picked up since: shroud, pin, beads, weapons and armour of bark."""

import numpy as np

from cloth import drape, finer, sheet
from kit import TAU, carve, egg, noise, rng, rod, smax, smin, spline, unit
from shapes import Limb, around, at, ball, groove, lathe, pick, rope
from skeleton import bone

HANDLE = .0170  # Its radius where the hand is.


# --- Weapons ---------------------------------------------------------------
# In the frame of the joint "Weapon": +Z is where it points, and -Y is its edge. The hand is at the origin.

def handle(part, cord):
    """A root with a knot at its end. Both weapons fit on it."""
    r = [.0230, .0215, .0160, HANDLE, HANDLE, .0165, .0185, .0215, .0150]
    part.tube([(.004, .012, -.155), (.002, .006, -.125), (0, .001, -.085), (0, 0, -.045), (0, 0, .045), (.001, 0, .090), (0, .002, .150), (0, .006, .205), (0, .010, .245)],
              r, sides=26, step=.0030, ridge=.17, wobble=.004, k=.35, tip_k=.6)
    ball(part, (.005, .014, -.160), .029, 22, .55, .3, (1, 1, .85))
    for a, out, z in ((.4, .030, -.155), (2.4, .026, -.150), (4.3, .034, -.165), (5.4, .022, -.140)):
        d = at(np.cos(a), np.sin(a), 0)
        p = at(.004, .013, z)
        part.tube([p, p + d * .024, p + d * out * 1.3 + at(0, 0, -.018), p + d * out * 1.6 + at(0, 0, -.045)], [.0105, .0090, .0055, .0012], sides=12, step=.003, k=.4)
    for z in (-.052, .056):
        rope(cord, around((0, 0, z), (0, 0, 1), .0205, 3.2, 60, .020), .0036, step=.003, frays=50)


def lash(cord, grips, z0, z1, radii, turns, r=.0042):
    """What ties a head to the handle."""
    rope(cord, around((0, .004, (z0 + z1) / 2), (0, 0, 1), radii, turns, int(turns * 26), z1 - z0), r, step=.003, frays=30)
    for s in (-1, 1):  # Roots that have grown over it.
        a = at(s * .014, .010, z0 - .050)
        grips.tube([a, a + at(s * .006, -.004, .045), at(s * .017, -.012, z1), at(s * .012, -.030, z1 + .045), at(s * .008, -.052, z1 + .080)],
                   [.0040, .0068, .0062, .0045, .0010], sides=12, step=.003, wobble=.005, k=.55)
        grips.tube([at(s * .012, .016, z0 - .030), at(s * .019, .012, z0 + .02), at(s * .015, .018, z1), at(s * .009, .012, z1 + .060)],
                   [.0035, .0056, .0052, .0008], sides=12, step=.003, wobble=.005, k=.7)


def cleaver(blade):
    """The shoulder blade of an ox, ground to an edge along one side."""
    low, back_, front = at(0, .006, .150), at(0, .060, .545), at(0, -.180, .500)

    def shape(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        bend = x + .30 * (z - .15) ** 2 - .9 * np.clip(-y, 0, 1) ** 2
        # Its outline: a fan with a hollow back and a chipped edge.
        q = np.stack([y, z], -1)
        edges = []
        for a, b, bow in ((low, back_, .002), (back_, front, -.026), (front, low, .034)):
            a, b = a[1:], b[1:]
            way = (b - a) / np.linalg.norm(b - a)
            out = at(way[1], -way[0])
            out = out * -np.sign(out @ (at(-.04, .40) - a))
            along = np.clip((q - a) @ way / np.linalg.norm(b - a), 0, 1)
            edges.append((q - a) @ out + bow * 4 * along * (1 - along))
        chips = .012 * np.clip(noise(np.stack([y * 0, y, z], -1) + 3, 34) - .52, 0, 1) * 2.4 + .005 * np.clip(noise(np.stack([y * 0, y, z], -1), 90) - .5, 0, 1)
        flat = smax(smax(edges[0], edges[1] + chips, .012), edges[2] + chips * 1.3, .012)
        inside = np.clip(-flat, 0, .1)
        sharp = np.clip(-edges[2], 0, .1)
        thick = .0022 + .0050 * np.clip(sharp / .055, 0, 1) + .0035 * np.clip(1 - (z - .15) / .16, 0, 1) - .0016 * np.clip(inside / .05, 0, 1)
        d = smax(np.abs(bend) - thick, flat, .004)
        # The ridge down one side, its thick back, and the neck of the joint.
        d = smin(d, rod(p + np.stack([bend - x, 0 * y, 0 * z], -1), (.006, .000, .190), (.004, -.024, .490), .0110, .0016, (2.0, .8, 1)), .012)
        d = smin(d, rod(p + np.stack([bend - x, 0 * y, 0 * z], -1), (0, .004, .170), (0, .050, .530), .0115, .0080), .014)
        return smin(d, egg(p, (0, .004, .150), (.0210, .0270, .0300)), .022)

    bone(blade, shape, (-.10, -.23, .09), (.12, .12, .60), .0019, (1, 1, .2), .9)


def knapped(blade, foot, way, edge, long, wide, thick, rind=0.):
    """A flint blade, struck to shape: each blow took a shallow scoop out of it, and ridges stand between them. It points
    along `way`, and its cutting edge is towards `edge`."""
    way = unit(np.array(way, float))
    edge = unit(np.array(edge, float) - way * (np.array(edge, float) @ way))
    m, foot = np.stack([np.cross(way, edge), edge, way]), np.array(foot, float)
    outline = lambda t: wide * np.interp(t, [0, .10, .28, .50, .72, .88, 1], [.62, .84, 1., .90, .62, .33, .03])
    scoops = []
    for face in (-1, 1):
        for _ in range(17):
            t, s = pick(.02, .98), pick(-1, 1)
            s = np.sign(s) * abs(s) ** .35  # Most of them near the edges.
            half, big = outline(t), pick(.022, .055)
            here = thick * (1 - abs(s) ** 1.7)
            scoops.append((face * (here + big - pick(.0010, .0026)), s * half, t * long, big))
    bend, notch = pick(-.04, .04), pick(0, 1)

    def shape(p):
        q = (p - foot) @ m.T
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        t = np.clip(z / long, 0, 1)
        y = y - bend * long * np.sin(np.pi * t)
        half = outline(t)
        across = np.abs(y) / half
        d = np.abs(x) - thick * (1 - np.clip(across, 0, 1.3) ** 1.7) * (1 - .45 * t)
        d = np.maximum(d * .75, (np.abs(y) - half) * .8)
        for sx, sy, sz, big in scoops:
            d = np.maximum(d, big - np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + ((z - sz) * .8) ** 2))
        core = np.maximum(np.abs(x) - .0014 * np.clip(1.25 - across, 0, 1) * (1.2 - t), (np.abs(y) - half * (.96 + .05 * np.sin(z * 900 + 9 * notch))) * .8)
        return np.maximum(np.maximum(np.minimum(d, core), -z), z - long)

    points = foot + np.array([[a, b, c] for a in (-thick, thick) for b in (-wide * 1.2, wide * 1.2) for c in (0, long)]) @ m

    def tone(p):
        q = (p - foot) @ m.T
        t = q[:, 2] / long
        return np.clip((1 - np.abs(q[:, 1]) / outline(np.clip(t, 0, 1))) * 1.6, 0, 1) + (rind > 0) * np.clip((rind - t) * 14, 0, 1)

    carve(points.min(0) - .004, points.max(0) + .004, .0013, shape, blade, k=tone)


def toothed(blade, jaw_, gum, cord):
    """The lower jaw of an ox, bent like a sickle. Its teeth are flint."""
    line = np.array([(0, .008, .140), (0, .022, .230), (0, .020, .340), (0, -.004, .450), (0, -.046, .545), (0, -.104, .615)])
    core = Limb(line, [.0200, .0225, .0215, .0200, .0175, .0130], 16)
    c = spline(line, 60)
    ways = unit(np.gradient(c, axis=0))

    def shape(p):
        q = p * at(1.55, 1, 1)
        d = core(q) / 1.25
        d = smin(d, egg(p, (0, .006, .140), (.0200, .0260, .0300)), .015)
        d = smin(d, rod(p, (0, .030, .200), (0, .070, .170), .0140, .0060, (.6, 1, 1)), .018)  # Where it hung from the skull.
        i = np.clip(((p[..., 2] - .14) / .475 * 59), 0, 59).astype(int)
        slot = np.abs(p[..., 0]) < .0050
        gumline = ((p - c[i]) * np.stack([0 * ways[i][..., 0], -ways[i][..., 2], ways[i][..., 1]], -1)).sum(-1)
        return smax(d, np.where(slot, gumline - .0165, -9.), .002)

    bone(jaw_, shape, line.min(0) - [.04, .06, .06], line.max(0) + [.04, .07, .05], .0018, (1, .6, .2), .9)
    for n, u in enumerate((.20, .385, .56, .725, .875)):
        i = int(u * 59)
        edge = np.array([0, -ways[i][2], ways[i][1]])
        long = (.104, .132, .146, .142, .122)[n]
        foot = c[i] - edge * .004
        knapped(blade, foot, unit(edge + ways[i] * pick(.16, .38) + at(pick(-.05, .05), 0, 0)), ways[i], long, (.0350, .0390, .0400, .0385, .0350)[n], .0100, rind=(.34, 0, .28, 0, .30)[n])
        for _ in range(16):  # Set in pitch.
            ball(gum, foot + edge * pick(.015, .024) + ways[i] * pick(-.026, .030) + at(pick(-.009, .009), 0, 0), pick(.0035, .0075), 9, .6, .2, (1, 1, .8))
    tip = c[59]
    knapped(blade, tip - ways[59] * .030, unit(ways[59] + at(0, -.15, .10)), at(0, -1, -.4), .160, .0310, .0095)
    for _ in range(14):
        ball(gum, tip + rng.normal(size=3) * [.007, .008, .008], pick(.0045, .0080), 9, .6, .2)
    rope(cord, around(c[56], ways[56], (.0165, .0215), 4.2, 90, .026), .0036, step=.003, frays=40)


# --- Armour of bark --------------------------------------------------------

def slab(part, foot, way, out, long, wide, bend, thick=.021, taper=.8, jag=.05, hollow=0.):
    """A piece of thick bark: it runs from `foot` along `way`, its outside looks `out`, and it bends around with a
    radius of `bend`. `hollow` curls its end outwards."""
    way = unit(np.array(way, float))
    out = unit(np.array(out, float) - way * (np.array(out, float) @ way))
    side = np.cross(way, out)
    m, foot = np.stack([side, out, way]), np.array(foot, float)
    seed = rng.random(3) * 60

    def local(p):
        q = (p - foot) @ m.T
        y, z = q[..., 1] - hollow * np.clip(q[..., 2] / long, 0, 1.2) ** 2 * long, q[..., 2]
        a = np.arctan2(q[..., 0], y + bend)
        return a * bend, np.hypot(q[..., 0], y + bend) - bend, z

    def ridges(u, z):
        """Long plates with deep cracks between them, as on an old oak."""
        sway = .030 * (noise(np.stack([z, 0 * z, 0 * z], -1) + seed, 9) - .5)
        q = np.stack([u + sway, z * .34, 0 * u], -1) + seed
        deep = np.maximum(groove(q, 25, 3.2), .8 * groove(q + 11, 31, 4.5))
        cross = groove(np.stack([u * .5, z, 0 * u], -1) + seed + 9, 30, 6) * np.clip((noise(q + 5, 34) - .45) * 9, 0, 1)
        return np.clip(1 - np.maximum(deep, cross * .7), 0, 1)

    def shape(p):
        u, h, z = local(p)
        half = wide * (1 + (taper - 1) * np.clip(z / long, 0, 1)) * (1 + .13 * (noise(np.stack([z, 0 * z, np.sign(u)], -1) + seed, 14) - .5))
        # Broken off across the grain, in splinters.
        ragged = jag * (noise(np.stack([u, 0 * u, 0 * u], -1) + seed, 42) - .5) + jag * .45 * (noise(np.stack([u, 0 * u, 0 * u], -1) + seed + 7, 90) - .5)
        ends = np.maximum(z - long - ragged * 1.3, -z + ragged * .6)
        r = ridges(u, z)
        top = h - thick * (.50 + .50 * r) - .0025 * (noise(np.stack([u, z * .3, 0 * u], -1) + seed, 110) - .5)
        d = smax(np.maximum(top * .7, -h - .002), np.abs(u) - half, .006)
        return smax(d, ends * .8, .004)

    far = np.hypot(wide, long) + abs(hollow) * long + .04
    middle = foot + way * long * .5
    carve(middle - far * .80, middle + far * .80, .0034, shape, part, k=lambda p: ridges(local(p)[0], local(p)[2]),
          flow=lambda p: np.stack(local(p), -1))
    return shape


# --- From the grave --------------------------------------------------------

def pin(part, p, out, up, r=.030):
    """A bronze ring with a gap, and a long pin through it, which holds a shroud together."""
    out, up = unit(np.array(out, float)), np.array(up, float)
    up = unit(up - out * (up @ out))
    side = np.cross(up, out)
    th = np.linspace(np.radians(-62), np.radians(242), 60)[:, None]
    ring = p + (side * np.cos(th) + up * np.sin(th)) * r + out * .004
    part.tube(ring, [.0044, .0040, .0042, .0040, .0044], sides=16, step=.0014, ridge=0, k=.5)
    for i in range(6, 56, 3):  # Beaded.
        t = unit(ring[i + 1] - ring[i - 1])
        part.tube([ring[i] - t * .0010, ring[i] + t * .0010], [.0052, .0052], sides=16, step=.0010, ridge=0)
    for end, t in ((ring[0], unit(ring[0] - ring[1])), (ring[-1], unit(ring[-1] - ring[-2]))):
        lathe(part, end, t, [(-.004, .0005), (-.004, .0060), (.000, .0085), (.005, .0075), (.008, .0040), (.009, .0002)], 24)
    a, b = p + up * r * 1.25 - side * r * .30 + out * .010, p - up * r * 1.75 + side * r * .55 + out * .002
    part.tube([a, (a + b) / 2 + out * .003, b], [.0032, .0028, .0006], sides=12, step=.002, ridge=0)
    part.tube(around(ring[30], np.cross(out, up), .0062, 1, 16), [.0024, .0024], sides=10, step=.0015, ridge=0)


def bead(part, p, way, r, long, k):
    lathe(part, p - unit(way) * long / 2, way, [(0, r * .30), (0, r * .72), (long * .12, r * .92), (long * .5, r), (long * .88, r * .92), (long, r * .72), (long, r * .30)], 22, k=k)


def necklace(beads, cord, line, n):
    """Beads on a string, some lost and the rest slid down."""
    c = spline(line, 200)
    rope(cord, line, .0014, step=.004, frays=0, strands=2)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    way = unit(np.gradient(c, axis=0))
    x = s[-1] * .5 - n * .0050
    for i in range(n):
        r, long = pick(.0048, .0078), pick(.0060, .0115)
        j = min(np.searchsorted(s, x + long / 2), 199)
        bead(beads, c[j], way[j], r, long, (.15, .5, .15, .85, .15, .5)[int(pick(0, 6))])
        x += long + (.0006 if pick(0, 1) < .8 else .010)


def skirt(part, solid, ring, front, long, seed, times=1, k0=.42):
    """What is left of a shroud around its hips: tongues at the front and the back. `ring` is where the belt holds it."""
    rows, columns = 34, 72
    rest_s = np.linspace(0, long, rows)
    full = 1 + .16 * np.linspace(0, 1, rows) ** .7
    middle = ring.mean(0)
    start = middle + (ring - middle)[None] * full[:, None, None] + at(0, 0, -1) * rest_s[:, None, None] * .92
    start = middle + (start - middle) * (1 + .10 * np.sin(np.arange(columns) * TAU / 7.2 + seed)[None] * np.linspace(0, 1, rows)[:, None] ** .5)[..., None] * [1, 1, 0] + (start - middle) * [0, 0, 1]
    girth = np.linalg.norm(np.diff(np.vstack([ring, ring[:1]]), axis=0), axis=1).mean()
    rest = np.stack(np.broadcast_arrays(np.arange(columns)[None] * girth * 1.32, rest_s[:, None], 0.), -1)
    # A true cone would need its ends joined: they meet at one side, where it is torn open anyway.
    held = np.zeros((rows, columns))
    held[0] = 1
    p = drape(start, rest, held, solid, off=.006)
    p = finer(p, times=times)
    rows, columns = p.shape[:2]
    th = np.linspace(0, TAU, columns)
    down = np.linspace(0, long, rows)
    left = front(th) * long
    turn, fall = np.broadcast_arrays(th[None], down[:, None])
    worn = left[None] * (1 + .16 * (noise(np.stack([turn * 9, 0 * turn, 0 * turn], -1) + seed, 1.7) - .5)) - fall
    for _ in range(9):  # Torn from below.
        a, deep = pick(0, TAU), pick(.25, .75)
        worn = np.minimum(worn, np.abs(turn - a + .10 * np.sin(fall * 22 + a)) * .30 - .010 * np.clip((fall / np.maximum(left[None], .01) - 1 + deep) * 6, -9, 1) + 9 * (fall < left[None] * (1 - deep)))
    grid = np.stack([turn * 3, fall * 22, 0 * turn], -1) + seed
    holes = (.90 - noise(grid, 1.1) - .25 * noise(grid, 4)) * .10
    keep = np.minimum(worn, holes)
    k = k0 + .55 * (down[:, None] / np.maximum(left[None], .02)) ** 2 + .3 * (noise(np.stack(np.broadcast_arrays(th[None] * 2, down[:, None] * 12, 0.), -1), 1) - .5)
    sheet(part, p, .0014, k, keep, threads=420, hangs=True)
