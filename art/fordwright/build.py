"""Builds the high-detail Fordwright and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend

Metres. They look along +Y, which glTF export turns into Bevy's forward, -Z. The cloth is
simulated here, and everything else is generated: no outside assets.
"""

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import figure as F  # noqa: E402
import head  # noqa: E402
import looks  # noqa: E402
from cloth import Drum, Solid, drape, finer, outside, rumple, smooth, soft_folds  # noqa: E402
from figure import at  # noqa: E402
from kit import TAU, Part, carve, egg, noise, rng, rod, say, settle, slope, smax, smin, spline, unit  # noqa: E402

SIDES = {1: "Right", -1: "Left"}
face, eyes, hair, lashes = Part("Head"), Part("Eyes"), Part("Hair"), Part("Lashes")
hat, hat_under, hat_band, feather = Part("Hat"), Part("HatUnder"), Part("HatBand"), Part("Feather")
arm = {s: Part("Arm" + SIDES[s]) for s in SIDES}
sleeve = {s: Part("Sleeve" + SIDES[s]) for s in SIDES}
trouser = {s: Part("Trouser" + SIDES[s]) for s in SIDES}
boot, sole = ({s: Part(name + SIDES[s]) for s in SIDES} for name in ("Boot", "Sole"))
boot_brass = {s: Part("BootBrass" + SIDES[s]) for s in SIDES}
collar, tunic, skirt, stitches = Part("Collar"), Part("Tunic"), Part("Skirt"), Part("Embroidery")
apron, apron_thread, belt, buckle = Part("Apron"), Part("ApronThread"), Part("Belt"), Part("Buckle")
tool_iron, tool_wood, tool_brass, tool_leather, tool_cord = (Part("Tool" + n) for n in ("Iron", "Wood", "Brass", "Leather", "Cord"))
pack_wood, planks, rope, straps, strap_brass = (Part(n) for n in ("PackFrame", "Planks", "Rope", "Straps", "StrapBrass"))
mallet, mallet_iron, mallet_shaft, mallet_cord = (Part(n) for n in ("Mallet", "MalletIron", "MalletShaft", "MalletCord"))
shavings = Part("Shavings")


def pick(low, high):
    return rng.uniform(low, high)


# --- Ways to make things ---------------------------------------------------

def quads(rows, columns, around=False):
    i = np.arange(rows - 1)[:, None] * columns
    j = np.arange(columns if around else columns - 1)[None]
    j2 = (j + 1) % columns
    return np.stack([i + j, i + j2, i + columns + j2, i + columns + j], -1).reshape(-1, 4)


def sheet(part, p, thick, closed, k=0., missing=None, flip=False):
    """Cloth with two sides from a grid of points. `flow` has metres across and down."""
    rows, columns = p.shape[:2]
    across = np.roll(p, -1, 1) - np.roll(p, 1, 1) if closed else np.gradient(p, axis=1)
    n = unit(np.cross(across, np.gradient(p, axis=0))) * (-1 if flip else 1)
    v = np.concatenate([(p + n * thick / 2).reshape(-1, 3), (p - n * thick / 2).reshape(-1, 3)])
    f, half = quads(rows, columns, closed), rows * columns
    if missing is not None:
        f = f[~missing(f)]
    # Edges that only one face has.
    e = np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)])
    key = np.sort(e, 1) @ [half, 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    e = e[first[count == 1]]
    rim = np.stack([e[:, 0], e[:, 1], e[:, 1] + half, e[:, 0] + half], 1)
    f = np.concatenate([f, f[:, ::-1] + half, rim[:, ::-1]])
    long = lambda q, axis: np.linalg.norm(np.diff(q, axis=axis, prepend=np.take(q, [0], axis)), axis=2).cumsum(axis)
    flow = np.stack([long(p, 1).mean(0)[None].repeat(rows, 0), long(p, 0), np.zeros((rows, columns))], -1)
    part.add(v, f if not flip else f[:, ::-1], np.tile(flow.reshape(-1, 3), (2, 1)), np.tile(np.broadcast_to(k, (rows, columns)).reshape(-1), 2))
    return n


def frame(axis):
    axis = unit(np.asarray(axis, float))
    a = unit(np.cross(axis, [0, 0, 1.] if abs(axis[2]) < .9 else [0, 1., 0]))
    return a, np.cross(axis, a), axis


def lathe(part, center, axis, profile, sides=48, k=0., rough=0., squash=(1, 1)):
    """Turns a profile of (along, radius) around an axis."""
    a, b, c = frame(axis)
    s, r = np.array(profile, float).T
    th = np.linspace(0, TAU, sides, endpoint=False)
    ring = a * np.cos(th)[:, None] * squash[0] + b * np.sin(th)[:, None] * squash[1]
    v = np.array(center) + c * s[:, None, None] + ring * r[:, None, None]
    if rough:
        v = v + ring * ((noise(v, 45) - .5) * rough)[..., None]
    flow = np.stack(np.broadcast_arrays(np.cos(th)[None] * r[:, None], np.sin(th)[None] * r[:, None], s[:, None]), -1)
    f = quads(len(s), sides, True)
    part.add(v.reshape(-1, 3), f, flow.reshape(-1, 3), k)


def ribbon(part, line, out, width, thick, k=0., closed=False, round_=.35):
    """A strap along a line. `out` is which way its face looks at each point."""
    line, n = np.asarray(line, float), len(line)
    t = unit(np.roll(line, -1, 0) - np.roll(line, 1, 0)) if closed else unit(np.gradient(line, axis=0))
    out = unit(np.broadcast_to(out, line.shape) - t * (out * t).sum(-1, keepdims=True))
    side = np.cross(t, out)
    w, h = np.broadcast_to(width, n)[:, None] / 2, np.broadcast_to(thick, n)[:, None] / 2
    edge = h * round_ * 2
    corner = [(w - edge, h), (0 * w, h), (-w + edge, h), (-w, h - edge), (-w, -h + edge), (-w + edge, -h), (0 * w, -h), (w - edge, -h),
              (w, -h + edge), (w, h - edge)]
    v = np.stack([line + side * x + out * y for x, y in corner], 1)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    flow = np.stack(np.broadcast_arrays(np.concatenate([x for x, _ in corner], 1), far[:, None], 0.), -1)
    m = len(corner)
    f = quads(n, m, True)
    if closed:
        j = np.arange(m)
        f = np.concatenate([f, np.stack([(n - 1) * m + j, (n - 1) * m + (j + 1) % m, (j + 1) % m, j], -1)])
    else:
        ends = [np.array([[0, 1, 2, 3], [0, 3, 4, 9], [4, 5, 8, 9], [5, 6, 7, 8]])]
        ends.append((n - 1) * m + ends[0][:, ::-1])
        f = np.concatenate([f, *ends])
    part.add(v.reshape(-1, 3), f, flow.reshape(-1, 3), np.repeat(np.broadcast_to(k, n), m))


def twisted(part, line, r, pitch=None, sides=8, step=.005, closed=False):
    """Rope of three strands along a line."""
    pitch = pitch or r * 7
    far = np.linalg.norm(np.diff(np.asarray(line, float), axis=0), axis=1).sum()
    n = int(far / step)
    c = spline(line, n)
    t = unit(np.gradient(c, axis=0))
    a = np.zeros_like(c)
    a[0] = frame(t[0])[0]
    for i in range(1, n):
        a[i] = unit(a[i - 1] - t[i] * (a[i - 1] @ t[i]))
    b = np.cross(t, a)
    turn = np.linspace(0, far, n) / pitch * TAU
    th = np.linspace(0, TAU, sides, False)
    for phase in (0, TAU / 3, 2 * TAU / 3):
        out = a * np.cos(turn + phase)[:, None] + b * np.sin(turn + phase)[:, None]
        up = np.cross(t, out)
        v = c[:, None] + out[:, None] * r * .52 + (out[:, None] * np.cos(th)[:, None] + up[:, None] * np.sin(th)[:, None]) * r * .56
        flow = np.stack(np.broadcast_arrays(th[None] * r, np.linspace(0, far, n)[:, None], phase), -1)
        part.add(v.reshape(-1, 3), quads(n, sides, True), flow.reshape(-1, 3), 0.)


def move(part, turn, shift, first=0):
    """Turns and shifts what was added to a part since its `first` piece."""
    for i in range(first, len(part.v)):
        part.v[i] = part.v[i] @ turn.T + shift
        part.n[i] = part.n[i] @ turn.T


def around(shape, center, z, turn, off):
    """Where a level ray from the center leaves a shape, for each angle."""
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    p = np.stack([center[0] + 0 * turn, center[1] + 0 * turn, np.broadcast_to(z, turn.shape)], -1) + way * .03
    for _ in range(40):
        p = p + way * ((off - shape(p)) * .8)[..., None]
    return p


# --- Boots -----------------------------------------------------------------

BOOT_TOP = .335


class Foot:
    """Its own space: x to the outside, y to the toes, z up from the ground."""

    def __init__(self, side):
        a = F.TOES[side]
        self.origin = F.ANKLE[side] * [1, 1, 0]
        self.frame = np.stack([at(np.cos(a), -np.sin(a), 0) * side, at(np.sin(a), np.cos(a), 0), at(0, 0, 1)])
        self.shin = self.local(F.KNEE[side]) - self.local(F.ANKLE[side])

    def local(self, p):
        return (p - self.origin) @ self.frame.T

    def world(self, q):
        return np.asarray(q, float) @ self.frame + self.origin

    def middle(self, z):
        return at(0, -.010, .100) + self.shin * ((z - .100) / self.shin[2])


FEET = {s: Foot(s) for s in SIDES}


def outline(q):
    """The sole from below."""
    f = np.stack([q[..., 0], q[..., 1], 0 * q[..., 2]], -1)
    d = rod(f, (0, -.034, 0), (.003, .045, 0), .0365, .0325)
    d = smin(d, rod(f, (.003, .045, 0), (.000, .118, 0), .0325, .0500), .02)
    return smin(d, rod(f, (.000, .118, 0), (-.012, .164, 0), .0500, .0435), .02)


def floor(y):
    """How high the underside of the sole is."""
    arch = .017 * np.clip((.075 - y) / .060, 0, 1) ** 1.3
    return arch + 1.6 * np.clip(y - .150, 0, 1) ** 2


def upper(q, foot, more=0., creased=True):
    """The leather of a boot."""
    y, z = q[..., 1], q[..., 2]
    d = rod(q, (0, -.030, .045), (0, -.018, .110), .0345, .0400)
    d = smin(d, rod(q, (.002, .000, .098), (-.004, .108, .046), .0430, .0330, (1.05, 1, 1)), .030)
    d = smin(d, rod(q, (0, -.025, .043), (.002, .095, .036), .0335, .0340), .018)
    d = smin(d, egg(q, (-.001, .118, .034), (.0480, .0620, .0310)), .022)
    d = smin(d, egg(q, (-.0115, .158, .032), (.0430, .0500, .0290)), .018)
    d = smax(d, outline(q) + .0015, .010)
    low, high = foot.middle(.100), foot.middle(.300)
    d = smin(d, rod(q, low, high, .0420, .0590), .030)
    d = smin(d, rod(q, high, foot.middle(.40), .0590, .0610), .010)
    d = smin(d, egg(q, foot.middle(.27) + (0, -.014, 0), (.0520, .0520, .0800)), .020)
    if not creased:
        return d - more
    # Creases, where the ankle and the toes bend.
    turn = np.arctan2(z - .060, y + .045)
    n = noise(q + foot.origin, 26)
    wave = np.sin(turn * 21 + n * 7)
    near = np.exp(-(((y - .030) / .045) ** 2 + ((z - .122) / .045) ** 2))
    behind = np.exp(-(((y + .050) / .025) ** 2 + ((z - .130) / .045) ** 2)) * .7
    d = d + .0030 * (near * wave + behind * np.sin(z * 260 + n * 8))
    bend = np.exp(-((y - .098 - .02 * q[..., 0] / .05) / .020) ** 2) * np.clip((z - .030) * 60, 0, 1)
    d = d + .0016 * bend * np.sin(y * 620 + n * 6)
    slump = np.exp(-((z - .215) / .055) ** 2)  # The leg sags a little.
    d = d + .0034 * slump * np.sin(z * 125 + np.arctan2(q[..., 0], y - .03) * 1.0 + n * 7) * (.4 + n)
    return d - more + (noise(q, 90) - .5) * .0009


for s, foot in FEET.items():
    corners = np.array([foot.world((x, y, z)) for x in (-.085, .085) for y in (-.105, .235) for z in (-.01, .37)])
    corners = np.vstack([corners, F.ANKLE[s] + (F.KNEE[s] - F.ANKLE[s]) * .66 + [[.09, .09, 0], [-.09, -.09, 0]]])
    low, high = corners.min(0), corners.max(0)

    def leather(p, foot=foot):
        q = foot.local(p)
        d = smax(upper(q, foot), floor(q[..., 1]) + .010 - q[..., 2], .002)
        inside = upper(q, foot) + .0055
        d = smax(d, q[..., 2] - BOOT_TOP - .10 * q[..., 1] - (noise(p, 30) - .5) * .006, .003)
        return smax(d, -np.maximum(inside, .285 - q[..., 2]), .002)

    carve(low, high, .0021, leather, boot[s])

    def cuff(p, foot=foot):  # The top is turned down.
        q = foot.local(p)
        z = q[..., 2] - .10 * q[..., 1]
        hem = .287 + .010 * np.sin(np.arctan2(q[..., 0], q[..., 1]) * 2 + 1) + (noise(p, 34) - .5) * .008
        d = np.abs(upper(q, foot) - .0062 - .0035 * np.clip((.315 - z) / .03, 0, 1)) - .0024
        return smax(smax(d, z - BOOT_TOP - .003, .003), hem - z, .002)

    carve(low, high, .0021, cuff, boot[s])

    def under(p, foot=foot):
        q = foot.local(p)
        y, z = q[..., 1], q[..., 2]
        out, base = outline(q) - .0035, floor(y)
        welt = smax(smax(out + .0010 * np.sin(y * 900 + q[..., 0] * 900), z - base - .0125, .002), base - z, .002)
        heel = smax(smax(smax(out + .002, y - .018 - .4 * q[..., 0] ** 2 / .03, .003), z - .030, .002), -z, .002)
        heel = heel + .0006 * np.sin(z * 900)
        return smin(welt, heel, .002) + (noise(p, 80) - .5) * .0014

    carve(low, high, .0021, under, sole[s])

    def on_boot(points, off=.0012, foot=foot):
        return settle(lambda q: upper(q, foot), points, off, 9)

    def seam(points, foot=foot, double=True):
        c = spline(np.array(points, float), 90)
        for shift in ((0, .0040) if double else (0,)):
            line = on_boot(c + [0, shift, 0], .0004)
            n_ = max(2, int(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() / .0058))
            for a, b in zip(np.linspace(0, 88, n_)[:-1], np.linspace(0, 88, n_)[1:]):
                i, j = int(a), max(int(a) + 1, int(a + (b - a) * .62))
                m = (line[i] + line[j]) / 2
                m = m + slope(lambda q: upper(q, foot), m[None])[0] * .0011
                boot[s].tube(foot.world([line[i], m, line[j]]), [.0007, .0008, .0007], sides=5, step=.0015, ridge=0, k=2.)

    seam([(.052, .128, .018), (.040, .122, .050), (0, .118, .066), (-.040, .124, .050), (-.052, .132, .018)])  # Toe cap.
    seam([(.042, .010, .024), (.044, -.012, .070), (.036, -.044, .100), (0, -.062, .108), (-.036, -.044, .100), (-.044, -.012, .070),
          (-.042, .010, .024)])
    seam([(.048, .000, .100), (.052, .004, .18), (.060, .012, .27)], double=True)
    # A strap over the instep, with a buckle.
    turn = np.linspace(0, TAU, 120, False)
    ring = np.stack([np.sin(turn) * .07, .020 + np.cos(turn) * .075, .092 + .030 * np.cos(turn)], -1)
    smooth_boot = lambda q: upper(q, foot, creased=False)
    ring = smooth(settle(smooth_boot, ring, .0050, 9)[None], True, 6)[0]
    out = smooth(slope(smooth_boot, ring)[None], True, 10)[0]
    ribbon(boot[s], foot.world(ring), out @ foot.frame, .0210, .0042, k=1., closed=True)
    i = 14
    c, n = ring[i], out[i]
    t = unit(ring[i + 1] - ring[i - 1])
    u = np.cross(n, t)
    c = c + n * .004
    loop = [c + t * x + u * y for x, y in ((-.012, -.016), (.012, -.016), (.012, .016), (-.012, .016))]
    turn = np.linspace(0, TAU, 33)
    square = lambda w: np.sign(w) * np.abs(w) ** .45
    boot_brass[s].tube(foot.world(c + t * square(np.cos(turn))[:, None] * .0125 + u * square(np.sin(turn))[:, None] * .0165), [.0021, .0021],
                       sides=10, step=.002, ridge=.05)
    boot_brass[s].tube(foot.world([c - t * .013, c + n * .0025, c + t * .015]), [.0015, .0015, .0012], sides=8, step=.002, ridge=0)
say("boots")

# --- Cloth: what it falls on -----------------------------------------------


def dressed(p):
    d = F.body(p)
    for s, foot in FEET.items():
        near = (p[..., 2] < .42) & (np.linalg.norm(p[..., :2] - foot.origin[:2], axis=-1) < .30)
        if near.any():
            q = foot.local(p[near])
            d[near] = np.minimum(d[near], np.maximum(upper(q, foot, .009), q[..., 2] - BOOT_TOP - .10 * q[..., 1]))
    return d


solid = Solid(dressed, (-.52, -.34, .20), (.52, .40, 1.62), .008)
WAIST = at(.024, -.002)


def waist(turn, off, drop=0.):
    """The line of the belt. It tilts with the hips."""
    x = np.cos(turn)
    return around(F.trunk, WAIST, 1.050 + .027 * x - drop, turn, off)


# --- Trousers and sleeves: tubes that are too long, so they crumple --------

def tube_of(path, radii, columns, step, extra, looser=1.0, squash=1.0):
    """A tube along a path, and what it would be if it hung free."""
    path = np.array(path, float)
    far = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    rows = int(far * extra / step)
    c = spline(path, rows)
    t = unit(np.gradient(c, axis=0))
    front = np.broadcast_to(at(0, 1, 0), t.shape)
    a = unit(front - t * (front * t).sum(1, keepdims=True))
    b = np.cross(a, t)
    th = np.linspace(0, TAU, columns, False)
    r = np.interp(np.linspace(0, 1, rows), np.linspace(0, 1, len(radii)), radii)
    start = c[:, None] + (b[:, None] * np.cos(th)[:, None] + a[:, None] * np.sin(th)[:, None]) * r[:, None, None]
    ring = np.stack([np.cos(th), np.sin(th)], -1)
    rest = np.concatenate([ring[None] * (r * looser)[:, None, None], np.broadcast_to(np.linspace(0, far * extra, rows)[:, None, None], (rows, columns, 1))], -1)
    return start, rest


def crumple(start, rest, off, held, **how):
    wild = np.random.default_rng(3)
    start = start + (noise(start, 24)[..., None] - .5) * .006 + wild.normal(size=start.shape) * .0004
    p = drape(start, rest, held, solid, off, **how)
    return p


LEGS = []
for s in SIDES:
    foot = FEET[s]
    end = foot.world(foot.middle(.318))
    knee = F.KNEE[s] + at(0, .002, 0)
    start, rest = tube_of([F.HIP[s] + at(-s * .006, -.008, .020), F.HIP[s] * .5 + knee * .5 + at(s * .006, 0, 0), knee, knee * .45 + end * .55 + at(0, -.012, 0), end],
                          [.090, .094, .086, .078, .074, .067, .053], 104, .0085, 1.075, 1.05)
    rows = len(start)
    held = np.zeros(start.shape[:2])
    held[:3], held[-3:] = 1, 1
    off = np.full(rows, .006)
    off[-4:] = -.02
    p = finer(crumple(start, rest, off[:, None], held, steps=150, rounds=18, stiff=.14, weight=5., grip=.9))
    t = np.linspace(0, 1, len(p))[:, None]
    p = rumple(smooth(p, True, 3), True, .30, .045, .0045, .5 + .5 * t, lean=2. * s, seed=s)
    knee_ = np.exp(-((t - .47) / .09) ** 2) * np.clip(.6 - np.sin(np.arange(p.shape[1]) / p.shape[1] * TAU), .1, 1)[None]
    p = soft_folds(p, .0080, knee_, pitch=.048, bow=(.8, .6), seed=3 + s)
    p = soft_folds(p, .0095, head.ramp(t, .56, .78) * (1 - head.ramp(t, .82, .87)), count=11, lean=2.5 * s, wander=1., seed=6 + s)
    middle = p.mean(1, keepdims=True)  # Below that it's tucked in, so it mustn't touch the outside.
    p = p + (middle - p) * (.10 * head.ramp(t, .87, .92))[..., None]
    p = smooth(p, True, 2)
    sheet(trouser[s], p, .0024, True, k=0.)
    LEGS.append(p.reshape(-1, 3))
say("trousers")

ROLL = {}
SPINE = (F.SHOULDER[1][0] + F.SHOULDER[-1][0]) / 2  # The shoulders are to the left of the hips.
for s in SIDES:
    way = F.WRIST[s] - F.ELBOW[s]
    a, b = F.ELBOW[s] + way * .10, F.ELBOW[s] + way * .30
    ROLL[s] = (a, b)
    top = F.SHOULDER[s] + at(-s * .040, 0, .004)
    start, rest = tube_of([top, F.SHOULDER[s] + at(s * .012, 0, -.012), F.SHOULDER[s] * .5 + F.ELBOW[s] * .5, F.ELBOW[s] + unit(F.ELBOW[s] - (top + b) / 2) * .004, a * .4 + b * .6],
                          [.064, .070, .070, .067, .068, .064, .048], 96, .0070, 1.07, 1.06)
    held = np.zeros(start.shape[:2])
    held[:4], held[-3:] = 1, 1
    p = finer(smooth(crumple(start, rest, .006, held, steps=150, rounds=18, stiff=.30, weight=4.5, grip=.9), True, 9))
    t = np.linspace(0, 1, len(p))[:, None]
    step = lambda low, high: head.ramp(t, low, high)
    # Long folds from the shoulder, that are gathered at both ends.
    p = soft_folds(p, .0135, step(.02, .16) * (1 - .8 * step(.86, 1)), count=7, lean=2.2 * s, seed=s + 2)
    p = soft_folds(p, .0050, 1 - step(.04, .34), count=17, lean=1. * s, wander=.8, seed=s + 5)
    p = soft_folds(p, .0060, step(.62, .95), count=15, lean=-1.5 * s, wander=.9, seed=s + 8)
    bent = F.SHOULDER[s] * .5 + F.WRIST[s] * .5 - F.ELBOW[s]  # Towards the inside of the elbow.
    inner = np.clip((unit(p - p.mean(1, keepdims=True)) @ unit(bent)) * .7 + .5, .1, 1)
    p = soft_folds(p, .0090, inner ** 1.5 * np.exp(-((t - .70) / .13) ** 2), pitch=.044, bow=(1.2, -.8), wander=.7, seed=5 + s)
    q = smooth(p, True, 14)
    p = smooth(p, True, 2)
    p = p + (q - p) * (.75 * step(.76, .90))[..., None]  # Even, where it goes into the cuff.
    arm_ = lambda p: np.minimum(F.upper_arm(p, s), F.forearm(p, s))
    for _ in range(3):  # Cloth that hangs too far below the elbow is taken in.
        far = np.maximum(arm_(p) - .024, 0) * step(.35, .55)
        p = smooth(p - slope(arm_, p) * (far - .012 * np.tanh(far / .012))[..., None])
    p = p + (smooth(p, True, 8) - p) * (.8 * step(.62, .76))[..., None]
    # Its end is inside the cuff.
    axis, long = unit(way), np.linalg.norm(way)
    down = (p - F.ELBOW[s]) @ axis
    out = p - F.ELBOW[s] - axis * down[..., None]
    most = .0492 + 1.5 * np.maximum(long * .21 - .024 - down, 0)
    p = p - out * ((1 - np.minimum(most / np.linalg.norm(out, axis=-1), 1)) * step(.82, .89))[..., None]
    d = F.trunk(p)  # Under the tunic at the shoulder.
    hide = np.clip(((.200 if s == 1 else .234) - np.abs(p[..., 0])) / .018, 0, 1) * np.clip((.060 - d) / .015, 0, 1)
    p = p - slope(F.trunk, p) * (hide * np.maximum(d - .002, 0))[..., None]
    sheet(sleeve[s], p, .0016, True, k=0.)
    # The cuff, rolled up in three turns.
    x, y, c = frame(axis)
    th = np.linspace(0, TAU, 220, False)
    profile = np.array([(.0500, .0440), (.0522, .0465), (.0512, .0495), (.0460, .0512), (.0370, .0520), (.0335, .0512), (.0318, .0522), (.0260, .0540),
                        (.0150, .0548), (.0060, .0542), (-.0010, .0522), (-.0030, .0492), (.0000, .0460)])
    profile = spline(profile, 60)
    wob = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    v = np.empty((60, 220, 3))
    for i, (along, r) in enumerate(profile):
        far = at(0, 0, i * .021)
        wave = (noise(wob * [2.2, 2.2, 1] + far + s, 1.0) - .5) * .0060 + (noise(wob * 5 + far * 2 + s * 3, 1.0) - .5) * .0035
        shift = (noise(wob * 1.6 + s * 5, 1.0) - .5) * .016
        centre = F.ELBOW[s] + axis * (long * .21 + along - .025)
        v[i] = centre + axis * shift[:, None] + (x * np.cos(th)[:, None] * 1.02 + y * np.sin(th)[:, None]) * (r + wave)[:, None]
    sheet(sleeve[s], v, .0014, True)
say("sleeves")

# --- Tunic -----------------------------------------------------------------

STRAP = {}
TIP = np.radians(8)  # The pack leans back, so that there's room for the hat.
rear = lambda z: -.172 - (z - .850) * np.tan(TIP)  # Where its frame is.
for s in SIDES:
    path = [(.100, rear(1.425) + .012, 1.425), (.101, -.160, 1.500), (.103, -.045, 1.545), (.106, .030, 1.520), (.108, .105, 1.430), (.114, .125, 1.320), (.142, .105, 1.215),
            (.166, .020, 1.140), (.150, -.100, 1.060), (.130, rear(.985) + .012, .985)]
    c = spline(np.array(path) * [s, 1, 1], 150)
    c[26:-16] = settle(F.trunk, c[26:-16], .0165, 9)
    STRAP[s] = smooth(c[:, None], False, 14)[:, 0]

C, LOW, HIGH = 168, 46, 40  # Columns, and rows below and above the armpits.
turn = (np.arange(C) + .5) / C * TAU
ARMPIT = 1.318
base = waist(turn, .010)
side = np.sign(np.sin(turn))
p = np.empty((LOW + HIGH, C, 3))
for i in range(LOW):
    t = i / LOW
    p[i] = around(F.trunk, WAIST * (1 - t) + at(0, -.008) * t, base[:, 2] * (1 - t) + ARMPIT * t, turn, .010 + .010 * np.sin(np.pi * t))
x = np.cos(turn)
for i in range(HIGH):
    t = (i + 1) / HIGH
    edge = np.interp(t, [0, .35, .75, 1], [.166, .150, .158, .186])
    neck = np.clip(1 - (x * .186 / .070) ** 2, 0, 1) ** .5
    top = np.interp(np.abs(x * .186), [0, .07, .19], [1.535, 1.530, 1.492]) - np.where(side > 0, .105 * neck ** 1.6, .020 * neck)
    z = ARMPIT * (1 - t) + top * t
    gap = .052 * np.sin(np.pi * min(t * 1.02, 1)) ** .8
    deep = np.abs(np.sin(turn)) ** .7 * np.interp(t, [0, .5, 1], [.125, .100, .030]) + gap * (1 - np.abs(np.sin(turn)))
    guess = np.stack([x * edge, -.012 + side * deep, z], -1)
    p[LOW + i] = settle(F.trunk, guess, .010, 8)
rows = LOW + HIGH
for _ in range(10):  # Evens it out, along the body.
    q = smooth(p, True, 1)
    cut_rows = np.arange(rows) >= LOW
    q[cut_rows, :1], q[cut_rows, -1:], q[cut_rows, C // 2 - 1:C // 2 + 1] = p[cut_rows, :1], p[cut_rows, -1:], p[cut_rows, C // 2 - 1:C // 2 + 1]
    q[0], q[-1] = p[0], p[-1]
    p = q
    p[1:-1] = settle(F.trunk, p[1:-1].reshape(-1, 3), .010, 3).reshape(rows - 2, C, 3)
cut = np.repeat(np.arange(rows) >= LOW, C)
held = np.zeros((rows, C))
held[:2], held[-3:] = 1, 1
flat = p.reshape(-1, 3)
for s in SIDES:
    near = np.min(np.linalg.norm(flat[:, None] - STRAP[s][None, ::4], axis=2), 1) < .022
    held = np.maximum(held, near.reshape(rows, C) * 1.)
rest = p * [1.075, 1.075, 1.13]
q = drape(p + (noise(p, 16)[..., None] - .5) * .006, rest, held, solid, .009, steps=170, rounds=12, stiff=.10, cut=cut, inside=.040)


def finer_cut(q):
    """As `finer`, but doesn't join front to back above the armpits."""
    out = finer(q)
    k = LOW * 2
    half = C
    for part in (slice(0, half), slice(half, 2 * half)):
        old = slice(part.start // 2, part.stop // 2)
        out[k:, part] = np.concatenate([finer(q[:, old], False), finer(q[:, old], False)[:, -1:]], 1)[k:, :half]
    return out


q = finer_cut(q)
t = np.linspace(0, 1, len(q))[:, None]
free = np.min(np.linalg.norm(q[:, :, None, :] - np.concatenate(list(STRAP.values()))[None, None, ::8], axis=3), 2)
free = np.clip((free - .018) / .03, 0, 1) * np.clip(t / .03, 0, 1)
low = np.clip(t * 2, 0, 1)
creased = rumple(q[:2 * LOW], True, .20, .040, .0075, (free * (.45 + .55 * (1 - t)))[:2 * LOW], lean=1.5, seed=2)
creased = rumple(creased, True, .020, .075, .0080, (free * np.exp(-((t - .06) / .10) ** 2))[:2 * LOW], seed=6)
fade = np.clip((2 * LOW - np.arange(2 * LOW)) / 24, 0, 1)[:, None, None]
q[:2 * LOW] = q[:2 * LOW] * (1 - fade) + creased * fade
# The shoulders are sewn: front and back meet there.
for i in range(18):
    row = q[-1 - i]
    seam_ = (np.abs(row[:, 0] - SPINE) > .074)[:, None] * (1 - i / 18) ** 2
    q[-1 - i] = row * (1 - seam_ / 2) + row[::-1] * seam_ / 2
d = F.trunk(q[-18:])
q[-18:] += slope(F.trunk, q[-18:]) * np.maximum(.010 - d, 0)[..., None]
# It's held in by the belt.
d, a = F.trunk(q), q[..., :2] - WAIST[:2]
near = np.abs(q[..., 2] - 1.050 - .027 * a[..., 0] / np.linalg.norm(a, axis=-1))
q = q - slope(F.trunk, q) * (np.maximum(d - .0140, 0) * (1 - head.ramp(near, .024, .055)))[..., None]
missing = lambda f: ((f // (2 * C)).min(1) >= 2 * LOW - 1) & (((f % (2 * C)) < C).sum(1) % 4 != 0)
sheet(tunic, q, .0030, True, missing=missing, flip=True)
# Bound edges: the neck and the armholes.
neck_front = [q[-1, j] for j in range(2 * C) if abs(q[-1, j, 0]) < .0735 and j < C]
neck_back = [q[-1, j] for j in range(2 * C) if abs(q[-1, j, 0]) < .0735 and j >= C]
loop = smooth(np.array(neck_front + neck_back)[None], True, 4)[0]
out = unit(loop - loop.mean(0) - [0, 0, .2])
ribbon(stitches, spline(np.vstack([loop, loop[:1]]), 160)[:-1], np.vstack([out, out[:1]])[np.linspace(0, len(out), 160).astype(int)[:-1]] + [0, .3, .3], .0120, .0046, k=0., closed=True)
for s in SIDES:
    j = (0, 2 * C - 1) if s == 1 else (C - 1, C)
    line = np.vstack([q[2 * LOW:, j[0]], q[2 * LOW:, j[1]][::-1]])
    line = spline(np.vstack([line, line[:1]]), 130)[:-1]
    line = smooth(line[None], True, 5)[0]
    ribbon(tunic, line, np.broadcast_to(at(s, 0, .15), line.shape), .0105, .0070, k=0., closed=True)
say("tunic")

# The shirt's collar, open at the throat.
turn = np.linspace(np.pi / 2 + .20, np.pi / 2 + TAU - .20, 150)
N0 = at(-.004, -.024)
rows_ = []
for i, (z, off) in enumerate([(1.440, .006), (1.480, .008), (1.518, .008), (1.542, .0085), (1.550, .0100), (1.548, .0125), (1.540, .0135)]):
    lean = .042 * np.clip(np.sin(turn), 0, 1) + .006 * np.clip(-np.sin(turn), 0, 1)
    point = np.exp(-((np.abs(turn - np.pi * 1.5) - np.pi + .22) / .22) ** 2)
    zz = z - lean - (i > 4) * (i - 4) * .0040 * point
    rows_.append(around(lambda p: rod(p, (-.004, -.030, 1.40), (-.004, -.014, 1.60), .0700, .0560), N0, zz, turn, off + .002 * point * (i > 4) + .006 * (i > 1) * np.clip(-np.sin(turn), 0, 1)))
c = finer(np.array(rows_), False, 2)
c = c + (noise(c * [1, 1, .4], 50)[..., None] - .5) * .004
# Below the neck of the tunic it's tucked in.
angle = lambda p: np.arctan2(p[..., 1] - N0[1], p[..., 0] - N0[0])
order = np.argsort(angle(loop))
tucked = 1 - head.ramp(c[..., 2] - np.interp(angle(c), angle(loop)[order], loop[order, 2], period=TAU), .004, .018)
c = c - slope(F.trunk, c) * (tucked * np.maximum(F.trunk(c) - .0055, 0))[..., None]
sheet(collar, c, .0016, False)


def shirt(p):
    d = np.abs(F.trunk(p) + .0010) - .0014
    d = smax(d, .10 - np.linalg.norm((p - at(0, .02, 1.50)) * [1, .6, 1], axis=-1) * -1 - .20, .004)
    slit = np.maximum(np.abs(p[..., 0] - .002) - .0260 * head.ramp(p[..., 2], 1.422, 1.452) - .0005, -p[..., 1])
    return smax(d, -slit, .0015) + (noise(p * [1, 1, .35], 60) - .5) * .003 * np.clip((slit - .004) / .020, 0, 1)


carve((-.16, -.14, 1.30), (.16, .16, 1.53), .0022, lambda p: smax(shirt(p), p[..., 2] - 1.500 + .25 * np.clip(p[..., 1], 0, 1), .003), collar)

# --- Skirt of the tunic, and the apron -------------------------------------

C2, R2, LONG = 256, 66, .395
turn = (np.arange(C2) + .5) / C2 * TAU
top = waist(turn, .013)
girth = np.linalg.norm(np.roll(top, -1, 0) - top, axis=1).sum()
start, rest = np.empty((R2, C2, 3)), np.empty((R2, C2, 3))
front = np.exp(-((turn - np.pi / 2) / .85) ** 4)  # Flatter below the apron.
for i in range(R2):
    t = i / (R2 - 1)
    wave = np.cos(turn * 12 + 2.2 * np.sin(turn * 2 + 1)) * (1 - .75 * front) * .034 * t
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    start[i] = top + way * (.046 * t ** .7 + wave)[:, None] - at(0, 0, LONG * .985 * t)
    r = girth / TAU * (1 + .62 * t)
    rest[i] = np.stack([np.cos(turn) * r, np.sin(turn) * r, 0 * turn - LONG * t], -1)
held = np.zeros((R2, C2))
held[:2] = 1
legs = np.concatenate([*LEGS, top - [0, 0, .01]])
drum = Drum(legs, WAIST, .55, 1.08)
start[2:] = outside(start[2:], drum, .008)
q = finer(drape(start, rest, held, drum, .006, steps=200, rounds=18, stiff=.30, weight=6.))
t = np.linspace(0, 1, len(q))[:, None]
q = smooth(rumple(q, True, .30, .034, .0055, np.clip(t * 6, 0, 1) * (1 - .4 * t), seed=4))
q[6:] = outside(q[6:], drum, .0035)
sheet(skirt, q, .0030, True)


def on_cloth(q, u, v, lift):
    """Points on a closed sheet: `u` in columns, `v` in rows."""
    rows, columns = q.shape[:2]
    n = unit(np.cross(np.roll(q, -1, 1) - np.roll(q, 1, 1), np.gradient(q, axis=0)))
    j, i = np.floor(u).astype(int), np.clip(np.floor(v).astype(int), 0, rows - 2)
    f, g = (u - j)[:, None], (v - i)[:, None]
    read = lambda m: ((m[i, j % columns] * (1 - f) + m[i, (j + 1) % columns] * f) * (1 - g) + (m[i + 1, j % columns] * (1 - f) + m[i + 1, (j + 1) % columns] * f) * g)
    return read(q) + unit(read(n)) * lift, unit(read(n))


# River waves along the hem, in gold thread between ivory bands.
rows, columns = q.shape[:2]
down = LONG / (rows - 1)
sign = 1 if (on_cloth(q, np.array([columns / 4.]), np.array([20.]), 1.)[1][0] @ at(0, 1, 0)) > 0 else -1
u = np.linspace(0, columns, 1500)[:-1]
for edge, wide in ((.0075, .0150), (.0620, .0065)):
    line, n = on_cloth(q, u, np.full(len(u), rows - 1 - edge / down), sign * .0020)
    ribbon(stitches, line, n * sign, wide, .0022, k=0., closed=True)
for mid, phase in ((.0270, 0.), (.0420, 1.6)):
    count = 34
    w = rows - 1 - (mid + .0060 * np.sin(u / columns * TAU * count + phase)) / down
    line, n = on_cloth(q, u, w, sign * .0022)
    ribbon(stitches, line, n * sign, .0034, .0026, k=1., closed=True)
say("skirt")

# The apron falls over the skirt.
drum = Drum(np.concatenate([*LEGS, q.reshape(-1, 3)]), WAIST, .42, 1.08)
C3, R3, FALL = 100, 96, .500
turn = np.linspace(np.pi / 2 - 1.22, np.pi / 2 + 1.22, C3)
top = waist(turn, .0165)
wide = np.linalg.norm(np.diff(top, axis=0), axis=1).sum()
start, rest = np.empty((R3, C3, 3)), np.empty((R3, C3, 3))
u = np.linspace(-1, 1, C3)
for i in range(R3):
    t = i / (R3 - 1)
    corner = .030 * np.abs(u) ** 6
    start[i] = top + np.stack([np.cos(turn) * .05 * t, .060 * t ** .6 + .012 * np.sin(turn) * t, -(FALL - corner) * t], -1)
    rest[i] = np.stack([-u * (wide / 2) * (1 + .22 * t), 0 * u, -(FALL - corner) * t], -1)
held = np.zeros((R3, C3))
held[:3] = 1
start[3:] = outside(start[3:], drum, .010)
q = drape(start, rest, held, drum, .0060, closed=False, steps=190, rounds=20, stiff=.50, weight=5., grip=.8)
q = finer(smooth(q, False, 1), False)
t = np.linspace(0, 1, len(q))[:, None]
q = rumple(q, False, .30, .090, .0055, np.clip(t * 5, 0, 1), lean=.15, seed=1)
q = smooth(rumple(q, False, .030, .130, .0040, np.exp(-((t - .30) / .16) ** 2), seed=8), False, 2)
q[8:] = outside(q[8:], drum, .0045)
rows, columns = q.shape[:2]
APRON = q
n = sheet(apron, q, .0048, False)
sign = 1 if n[20, columns // 2] @ at(0, 1, 0) > 0 else -1
APRON_OUT = n * sign


def on_apron(u, v, lift=.0030):
    """From -1 to 1 across, and metres down."""
    j, i = np.clip((np.asarray(u) + 1) / 2 * (columns - 1), 0, columns - 1.001), np.clip(np.asarray(v) / FALL * (rows - 1), 0, rows - 1.001)
    a, b = np.floor(j).astype(int), np.floor(i).astype(int)
    f, g = (j - a)[:, None], (i - b)[:, None]
    read = lambda m: (m[b, a] * (1 - f) + m[b, a + 1] * f) * (1 - g) + (m[b + 1, a] * (1 - f) + m[b + 1, a + 1] * f) * g
    out = unit(read(APRON_OUT))
    return read(APRON) + out * lift, out


def sew(u, v, part=apron_thread, lift=.0026, gap=.0085, r=.0011):
    """Stitches along a line on the apron."""
    line, out = on_apron(u, v, lift)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    for a in np.arange(0, far[-1] - gap, gap):
        read = lambda x: np.array([np.interp(x, far, line[:, k]) for k in range(3)])
        lift_ = out[np.searchsorted(far, a + gap * .3)] * .0010
        part.tube([read(a), read(a + gap * .3) + lift_, read(a + gap * .62)], [r, r * 1.1, r], sides=5, step=.002, ridge=0)


t = np.linspace(0, 1, 200)
sew(-1 + .060 + 0 * t, .03 + t * (FALL - .055))
sew(1 - .060 + 0 * t, .03 + t * (FALL - .055))
sew(np.linspace(-.94, .94, 200), FALL - .018 + 0 * t)


def patch(u0, u1, v0, v1, lift=.0045, thick=.0042, k=.35):
    """Another piece of leather, sewn on."""
    a, b = np.meshgrid(np.linspace(u0, u1, 50), np.linspace(v0, v1, 50))
    round_ = np.clip(np.hypot(np.clip(np.abs((a - (u0 + u1) / 2) / (u1 - u0) * 2) - .8, 0, 1), np.clip(np.abs((b - (v0 + v1) / 2) / (v1 - v0) * 2) - .8, 0, 1)) / .2, 1, 2)
    a, b = (u0 + u1) / 2 + (a - (u0 + u1) / 2) / (1 + (round_ - 1) * .06), (v0 + v1) / 2 + (b - (v0 + v1) / 2) / (1 + (round_ - 1) * .06)
    line, _ = on_apron(a.ravel(), b.ravel(), lift)
    sheet(apron, line.reshape(50, 50, 3), thick, False, k=k)
    e = .05 * (u1 - u0), .012
    sew(np.interp(t, [0, .25, .5, .75, 1], [u0 + e[0], u0 + e[0], u1 - e[0], u1 - e[0], u1 - e[0]]),
        np.interp(t, [0, .25, .5, .75, 1], [v0 + .004, v1 - .010, v1 - .010, v0 + .004, v0 + .004]), lift=lift + .0028)


patch(.18, .74, .120, .255)  # A pocket, with a rule and a pencil of lead in it.
patch(-.52, -.18, .330, .430, k=.7)  # A mend over the thigh.
for u0, long_, w in ((.36, .115, .0150), (.52, .060, .0065)):
    line, out = on_apron(np.full(14, u0) + np.linspace(0, .03, 14), np.linspace(.20, .105, 14), .0095)
    line[-6:] += (line[-1] - line[-2]) * np.arange(1, 7)[:, None] * (long_ / .1)
    (ribbon(tool_wood, line, out, w, .0045, k=1.) if w > .01 else tool_iron.tube(line, [.0034, .0034, .0030], sides=9, ridge=.05))
# A river mark burnt into the leather: a bridge over water.
for shape in ([(-.75, .0), (-.5, .75), (0, 1.), (.5, .75), (.75, 0)], [(-1.15, 1.05), (0, 1.45), (1.15, 1.05)], [(-1.1, -.35), (-.7, -.1), (-.3, -.35), (.1, -.1), (.5, -.35), (.9, -.1), (1.2, -.3)],
              [(-1.1, -.8), (-.7, -.55), (-.3, -.8), (.1, -.55), (.5, -.8), (.9, -.55), (1.2, -.75)]):
    c = spline(np.array(shape, float), 60)
    line, out = on_apron(-.40 + c[:, 0] * .185, .225 - c[:, 1] * .036, .0024)
    ribbon(apron, line, out, .0042, .0012, k=1.)
say("apron")

# --- Belt and tools --------------------------------------------------------

turn = np.linspace(0, TAU, 300, False)


def belt_at(a, off=.0215, drop=0.):
    """A place on the belt, and which way is out."""
    a = np.atleast_1d(np.asarray(a, float))
    p, q = waist(a, off, drop), waist(a + .02, off, drop)
    r = waist(a - .02, off, drop)
    t = unit(q - r)
    return p, unit(np.cross(t, [0, 0, 1.]))


line, out = belt_at(turn, .0225)
ribbon(belt, line, out, .0460, .0050, k=.2, closed=True)
for z in (-.0185, .0185):
    for a in np.arange(0, TAU, .042):
        p, o = belt_at([a, a + .012, a + .024], .0255)
        apron_thread.tube(p + [0, 0, z], [.0009, .0011, .0009], sides=5, step=.002, ridge=0)
# The tongue hangs down past the buckle.
FRONT = np.pi / 2 - .03
p, o = belt_at(np.linspace(FRONT, FRONT - .34, 24), .0282)
p[:, 2] -= np.linspace(0, .010, 24)
hang = spline(np.vstack([p[-1:], p[-1] + at(.018, -.002, -.020), p[-1] + at(.026, .004, -.075), p[-1] + at(.022, .008, -.150)]), 26)
ribbon(belt, np.vstack([p, hang[1:]]), np.vstack([o, np.broadcast_to(o[-1], (25, 3))]), np.r_[np.full(43, .0400), np.linspace(.040, .012, 6)], .0046, k=.25)
p, o = belt_at([FRONT], .0290)
p, o = p[0] + [0, 0, -.001], o[0]
across, up = unit(np.cross([0, 0, 1.], o)), at(0, 0, 1)


def on_buckle(q):
    return np.stack([(q - p) @ across, (q - p) @ up, (q - p) @ o], -1) / 1.15


def plate_(q):
    m = on_buckle(q)
    x, y, z = m[..., 0], m[..., 1], m[..., 2]
    r = np.hypot(x, y)
    d = smax(r - .0310, np.abs(z - .004 + r * r * 1.6) - .0026, .0015)
    d = smin(d, np.hypot(r - .0305, z - .0030) - .0030, .001)
    flat = np.stack([x, y, 0 * x], -1)
    arch = np.abs(np.hypot(x, (y + .004) * 1.15) - .0135)
    arch = np.maximum(arch, -.004 - y)
    deck = head.far_from(flat, [(-.0235, .0085, 0), (0, .0165, 0), (.0235, .0085, 0)])
    bird = np.minimum(head.far_from(flat, [(0, .0165, 0), (.0005, .0235, 0), (.0050, .0215, 0)]), 9)
    water = np.minimum(*[np.abs(y + lvl - .0017 * np.sin(x * 620 + ph)) for lvl, ph in ((.0105, 0), (.0170, 1.5))])
    water = np.maximum(water, r - .0265)
    relief = np.minimum(np.minimum(arch, deck), np.minimum(water, bird)) - .0011
    return (smin(d, np.maximum(relief, np.abs(z - .006 + r * r * 1.6) - .0026), .0010)) * 1.15


carve(p - .046, p + .046, .0009, plate_, buckle)


def pouch(a, w, h, deep, part=tool_leather, k=.2):
    """Hangs from the belt."""
    c, o_ = belt_at([a], .034, .030 + h / 2)
    c, o_ = c[0], o_[0]
    s_ = unit(np.cross([0, 0, 1.], o_))
    shape = lambda q: smin(egg(np.stack([(q - c) @ s_, (q - c) @ o_ - deep * .35, (q - c)[..., 2] + h * .08], -1), (0, 0, 0), (w * .56, deep, h * .56)),
                           9 + 0 * q[..., 0], .001) + (noise(q, 40) - .5) * .005
    flap = lambda q: smax(np.abs(shape(q) - .0035) - .0022, c[2] + h * .06 + 1.2 * ((q - c) @ s_) ** 2 / w - q[..., 2], .003)
    box = np.array([.12, .12, h * .75])
    top_ = lambda q: smax(shape(q), q[..., 2] - c[2] - h * .40, .006)
    carve(c - box, c + box, .0024, top_, part, k)
    carve(c - box, c + box, .0024, lambda q: smax(flap(q), q[..., 2] - c[2] - h * .43, .003), part, k + .2)
    for x in (-.32, .32):  # Loops over the belt.
        b = c + s_ * w * x
        ribbon(part, spline([b + [0, 0, h * .30] + o_ * deep * .3, b + [0, 0, h * .40 + .014] + o_ * .004, b + [0, 0, h * .40 + .045] + o_ * .003, b + [0, 0, h * .40 + .062] - o_ * .010], 24),
               o_, .018, .0040, k=k + .3)
    return c, s_, o_, deep


c, s_, o_, deep = pouch(np.pi + .52, .115, .125, .036)
buckle.tube([c + o_ * (deep * 1.36), c + o_ * (deep * 1.36 + .008)], [.006, .008], sides=14, step=.001, ridge=0)

# A leather sheath with three chisels.
c, o_ = belt_at([np.pi - .60], .032, .045)
c, o_ = c[0], o_[0]
s_ = unit(np.cross([0, 0, 1.], o_))
for i in range(3):
    b = c + s_ * (i - 1) * .029 + o_ * .006
    lean = unit(at(0, 0, 1) + s_ * (i - 1) * .07 + o_ * .05)
    lathe(tool_leather, b, -lean, [(-.030, .0125), (-.030, .0150), (.020, .0145), (.080 + .012 * i, .0110), (.086 + .012 * i, .004), (.087 + .012 * i, .0005)], 26, .15, squash=(1, .8))
    lathe(tool_iron, b, lean, [(0, .0060), (.040, .0056), (.056, .0060), (.060, .0095), (.063, .0095)], 18)
    lathe(tool_wood, b, lean, [(.063, .0085), (.070, .0110), (.095, .0128 - .001 * i), (.120, .0118), (.138, .0125), (.143, .0105), (.144, .001)], 22, 0.)
    lathe(tool_iron, b, lean, [(.134, .0128), (.134, .0138), (.142, .0138), (.142, .0115)], 22)
ribbon(tool_leather, spline([c - s_ * .055 + o_ * .012, c - s_ * .03 + o_ * .024, c + o_ * .026, c + s_ * .03 + o_ * .024, c + s_ * .055 + o_ * .012], 40), o_, .020, .0036, k=.5)
for x in (-.045, .045):
    b = c + s_ * x + o_ * .010
    ribbon(tool_leather, spline([b, b + [0, 0, .030] + o_ * .004, b + [0, 0, .066] + o_ * .003, b + [0, 0, .078] - o_ * .010], 20), o_, .017, .0038, k=.4)

# Dividers on the left hip.
c, o_ = belt_at([np.pi - .02], .034, .030)
c, o_ = c[0] + o_[0] * .004, o_[0]
s_ = unit(np.cross([0, 0, 1.], o_))
for x in (-1, 1):
    tool_iron.tube([c, c + s_ * x * .016 - [0, 0, .045], c + s_ * x * .022 - [0, 0, .110], c + s_ * x * .012 - [0, 0, .205]], [.0062, .0054, .0044, .0008], sides=10, step=.004, ridge=0, wide=(s_, 1.6))
tool_iron.tube(spline([c + s_ * -.018 - [0, 0, .075], c - [0, 0, .066], c + s_ * .024 - [0, 0, .072]], 16), [.0028, .0028], sides=8, step=.003, ridge=0)
lathe(tool_brass, c, o_, [(-.008, .002), (-.008, .0095), (.008, .0095), (.010, .006), (.010, .001)], 24)
ribbon(tool_leather, spline([c + o_ * .004 - [0, 0, .010], c + o_ * .011, c + [0, 0, .030] + o_ * .002, c + [0, 0, .054] - o_ * .006], 24), o_, .016, .0036, k=.4)

# A plumb line at the right.
c, o_ = belt_at([.62], .031, .030)
c, o_ = c[0], o_[0]
lathe(tool_wood, c - [0, 0, .012] + o_ * .010, o_, [(-.010, .001), (-.010, .019), (-.006, .019), (-.005, .012), (.005, .012), (.006, .019), (.010, .019), (.010, .001)], 26, 0.)
turn_ = np.linspace(0, 7 * TAU, 260)
x_, y_, _ = frame(o_)
tool_cord.tube(c - [0, 0, .012] + o_ * .010 + (x_ * np.cos(turn_)[:, None] + y_ * np.sin(turn_)[:, None]) * .0128 + o_ * np.linspace(-.005, .005, 260)[:, None], [.0014, .0014], sides=6, step=.004, ridge=0)
bob = c + o_ * .026 - [0, 0, .165]
tool_cord.tube([c - [0, 0, .020] + o_ * .022, c - [0, 0, .080] + o_ * .026, bob], [.0013, .0013], sides=6, step=.006, ridge=0)
lathe(tool_brass, bob, (0, 0, -1), [(-.006, .001), (-.006, .004), (.002, .004), (.004, .008), (.006, .0135), (.016, .0165), (.028, .0145), (.050, .006), (.062, .0005)], 30)
ribbon(tool_leather, spline([c - [0, 0, .012] + o_ * .022, c + [0, 0, .012] + o_ * .012, c + [0, 0, .050] - o_ * .002], 20), o_, .013, .0034, k=.4)

# An adze in a loop behind the right hip.
c, o_ = belt_at([-.42], .046, .004)
c, o_ = c[0], o_[0]
s_ = unit(np.cross([0, 0, 1.], o_))
down = unit(at(0, 0, -1) + s_ * -.10 + o_ * .10)
tool_wood.tube([c - down * .055, c + down * .06, c + down * .20 + s_ * .010, c + down * .33 + s_ * .004, c + down * .40 - s_ * .006], [.0150, .0135, .0130, .0135, .0185], sides=18, step=.006, ridge=.05,
               wide=(s_, 1.35))
hub = c - down * .040
lathe(tool_iron, hub, -down, [(-.020, .017), (-.020, .0215), (.020, .0205), (.020, .017)], 28)
blade = spline([hub, hub + s_ * .040 - down * .006, hub + s_ * .085 + down * .006, hub + s_ * .120 + down * .034], 26)
ribbon(tool_iron, blade, -down + s_ * .2, np.linspace(.026, .062, 26), np.linspace(.018, .0022, 26))
ribbon(tool_iron, spline([hub, hub - s_ * .030, hub - s_ * .046], 10), -down, .024, np.linspace(.022, .018, 10))
turn_ = np.linspace(0, TAU, 40, False)
ribbon(tool_leather, c + down * .030 + s_ * np.cos(turn_)[:, None] * .024 + o_ * np.sin(turn_)[:, None] * .022, s_ * np.cos(turn_)[:, None] + o_ * np.sin(turn_)[:, None], .018, .0038, k=.4, closed=True)
ribbon(tool_leather, spline([c + down * .030 - o_ * .020, c - o_ * .017, c - down * .040 - o_ * .016], 16), o_, .020, .0038, k=.4)
say("belt")

# --- Back load -------------------------------------------------------------

for s in SIDES:
    pack_wood.tube([(s * x, rear(z), z) for x, z in ((.118, .850), (.126, 1.05), (.122, 1.28), (.112, 1.545))], [.0155, .0165, .0155, .0125], sides=18, step=.007, ridge=.12, wobble=.012)
    if s == 1:  # A peg to rest loads on. On the left the planks are in the way.
        pack_wood.tube([(s * .124, rear(.9) + .02, .905), (s * .126, rear(.9) - .08, .892), (s * .122, rear(.9) - .150, .905)], [.0125, .0125, .0100], sides=14, step=.007, ridge=.12, wobble=.01)
for z, r in ((.905, .0125), (1.110, .0115), (1.310, .0115), (1.485, .0105)):
    pack_wood.tube([(-.150, rear(z) - .004, z + pick(-.006, .006)), (0, rear(z) - .010, z), (.150, rear(z) - .004, z + pick(-.006, .006))], [r, r * 1.05, r], sides=14, step=.007, ridge=.12, wobble=.012)
    for s in SIDES:  # Bound at each crossing.
        c = at(s * .122, rear(z) - .004, z)
        for w in (at(1, 0, 1), at(-1, 0, 1)):
            w = unit(w)
            for i in range(4):
                shift = np.cross(w, [0, 1., 0]) * (i - 1.5) * .0052
                th = np.linspace(0, TAU, 18)
                rope.tube(c + shift + w * np.cos(th)[:, None] * .0215 + at(0, 1, 0) * np.sin(th)[:, None] * .0215, [.0027, .0027], sides=6, step=.004, ridge=.1)

# The planks are over the right shoulder, so that the left of the back is free.
ALONG = unit(at(np.tan(np.radians(12)), -np.tan(TIP), 1))
OUTWARD = unit(at(0, -1, 0) - ALONG * (ALONG @ at(0, -1, 0)))
ACROSS = np.cross(ALONG, OUTWARD)
MIDDLE = at(.072, rear(1.270) - .041, 1.270)


def plank(x, layer, long, wide, thick, shift, tilt, tone):
    """Rough sawn, with a grain, checks at the ends, and a knot or two."""
    seed = rng.random(3) * 40
    knots = [(pick(-.35, .35) * wide, pick(-.4, .4) * long, pick(.008, .013)) for _ in range(2)]

    def shape(q):
        u, w, t = q[..., 0], q[..., 1], q[..., 2]
        warp = .006 * np.sin(w * 2.4 + seed[0]) + .010 * (u / wide) * np.sin(w * 1.7 + seed[1])
        box = np.stack([np.abs(u + .004 * np.sin(w * 3 + seed[2])) - wide / 2, np.abs(w + .010 * u / wide) - long / 2, np.abs(t - warp) - thick / 2], -1) + .0035
        d = np.linalg.norm(np.maximum(box, 0), axis=-1) + np.minimum(box.max(-1), 0) - .0035
        bend = sum(k[2] * 1.8 * np.exp(-((w - k[1]) / .05) ** 2) * np.sign(u - k[0] + 1e-9) * np.exp(-np.abs(u - k[0]) / .02) for k in knots)
        grain = noise(np.stack([(u - bend) * 1.0, w * .035, t * .6], -1) + seed, 210)
        d = d + (grain - .5) * .0026 + (noise(q + seed, 22) - .5) * .0020
        ends = np.clip((np.abs(w) - long / 2 + .10) / .10, 0, 1)
        split = np.abs(noise(np.stack([u, w * .10, 0 * t], -1) + seed, 34) - .5)
        d = d + .010 * ends * np.exp(-(split / .022) ** 2)
        saw = np.sin(w * 520 + u * 90 + noise(q + seed, 9) * 5)
        return d + .00035 * saw

    first = len(planks.v)
    half = at(wide / 2 + .012, long / 2 + .012, thick / 2 + .022)
    carve(-half, half, .0030, shape, planks, k=lambda q: tone + 2. * np.max([np.hypot(q[:, 0] - k[0], (q[:, 1] - k[1]) * .7) < k[2] for k in knots], 0),
          flow=lambda q: q + seed)
    a = np.radians(tilt)
    ux, uy = ACROSS * np.cos(a) + ALONG * np.sin(a), ALONG * np.cos(a) - ACROSS * np.sin(a)
    move(planks, np.stack([ux, uy, OUTWARD], 1), MIDDLE + ACROSS * x + ALONG * shift + OUTWARD * layer, first)


plank(-.052, .000, 1.20, .098, .025, .010, .3, .15)
plank(.053, .001, 1.10, .100, .024, .040, -.4, .55)
plank(-.044, .0275, 1.02, .108, .026, -.020, -.7, .80)
plank(.058, .0270, 1.26, .086, .024, .050, .5, .35)
plank(.004, .0550, 1.13, .112, .027, .020, 1.0, .05)


def lashing(where, turns, wide):
    """Rope round the planks and the frame, where it's `wide`."""
    for i in range(turns):
        c = MIDDLE + ALONG * (where + (i - turns / 2) * .0135 + pick(-.002, .002))
        w, d0, d1 = .114, -.064, .074
        th = np.linspace(0, TAU, 60)
        sq = lambda x, e: np.sign(x) * np.abs(x) ** e
        x = sq(np.cos(th), .30) * w
        y = (d0 + d1) / 2 + sq(np.sin(th), .42) * (d1 - d0) / 2
        x = x * np.interp(y, [-.030, -.005, .045, .060], [wide / w, 1, 1, .84])
        line = c + ACROSS * x[:, None] + OUTWARD * y[:, None] + ALONG * (np.sin(th) * .004)[:, None]
        twisted(rope, line, .0052, sides=7, step=.004)
    c = MIDDLE + ALONG * where + OUTWARD * .083 + ACROSS * .03  # The knot.
    for a in (0, 1.1, 2.2):
        th = np.linspace(0, TAU, 30)
        x, y = ACROSS * np.cos(a) + ALONG * np.sin(a), OUTWARD
        twisted(rope, c + x * np.cos(th)[:, None] * .016 + y * np.sin(th)[:, None] * .011, .0050, sides=7, step=.004)
    for x in (-1, 1):
        end = [c, c + ACROSS * x * .03 + OUTWARD * .012, c + ACROSS * x * .045 + OUTWARD * .006 - [0, 0, .04], c + ACROSS * x * .043 - [0, 0, pick(.09, .13)] + OUTWARD * .003]
        twisted(rope, end, .0048, sides=7, step=.004)


lashing(.225, 4, .114)
lashing(-.300, 5, .150)
# A coil of rope, hung on the planks.
COIL = MIDDLE - ALONG * .060 + OUTWARD * .090
th = np.linspace(0, 9 * TAU, 9 * 40)
wander = lambda f, k: (noise(np.c_[th * f, 0 * th, 0 * th + k], 1) - .5)
rx, rz = .084 + .018 * wander(.31, 3), .112 + .018 * wander(.27, 9)
line = COIL + np.stack([np.cos(th) * rx, -.018 + .075 * wander(.8, 1) + .006 * np.sin(th * .5), np.sin(th) * rz], -1)
twisted(rope, line, .0066, sides=8, step=.0045)
for i in range(5):  # Wound round the middle, and hung up by its end.
    a = np.linspace(0, TAU, 40)
    c = COIL + at(-.004 + (i - 2) * .0135, -.018, .112)
    twisted(rope, c + np.stack([0 * a, np.cos(a) * .030, np.sin(a) * .031], -1), .0062, sides=7, step=.0045)
twisted(rope, [COIL + at(0, -.020, .138), COIL + at(.012, -.020, .19), COIL + at(.028, -.026, .235), COIL + at(.040, -.036, .285)], .0062, sides=7, step=.0045)

for s in SIDES:
    c = STRAP[s]
    out = slope(F.trunk, c)
    out[:26], out[-16:] = out[26], out[-17]
    out = smooth(out[:, None], False, 20)[:, 0]
    wide = np.interp(np.linspace(0, 1, 150), [0, .12, .2, .62, .72, 1], [.024, .034, .046, .046, .030, .028])
    ribbon(straps, c + out * .0030, out, wide, np.interp(wide, [.028, .046], [.0045, .0080]), k=.3)
    for e in (-.40, .40):  # Stitches.
        t_ = unit(np.gradient(c, axis=0))
        line = c + out * .0072 + np.cross(t_, out) * (wide * e)[:, None]
        for i in range(28, 96, 2):
            apron_thread.tube([line[i], (line[i] + line[i + 1]) / 2 + out[i] * .001, line[i + 1]], [.0010, .0011, .0010], sides=5, step=.002, ridge=0)
    i = 94  # A brass buckle on each.
    t_, o_ = unit(c[i + 1] - c[i - 1]), out[i]
    u_ = np.cross(o_, t_)
    a = np.linspace(0, TAU, 33)
    square = lambda w: np.sign(w) * np.abs(w) ** .45
    b = c[i] + o_ * .0085
    strap_brass.tube(b + t_ * square(np.cos(a))[:, None] * .0170 + u_ * square(np.sin(a))[:, None] * .0230, [.0026, .0026], sides=10, step=.003, ridge=.05)
    strap_brass.tube([b - t_ * .017, b + o_ * .003, b + t_ * .020], [.0020, .0021, .0014], sides=8, step=.003, ridge=0)
    for end in (c[2], c[-4]):  # Tied to the frame.
        for j in range(5):
            a = np.linspace(0, TAU, 20)
            rope.tube(end + at(s * .012, .0, (j - 2) * .006) + np.stack([np.cos(a) * .024, np.sin(a) * .016, 0 * a], -1), [.0028, .0028], sides=6, step=.004, ridge=.1)
say("load")

# --- Mallet ----------------------------------------------------------------

BIG = F.GRIP[1] + F.SHAFT * .945
FACE = unit(np.cross(F.SHAFT, np.cross(at(.10, 1, -.10), F.SHAFT)))
THIRD = np.cross(FACE, F.SHAFT)
turn_mallet = np.stack([THIRD, FACE, F.SHAFT], 1)
HALF = .176


def beetle(q):
    """The head: along y, with the shaft along z."""
    y, r, a = q[..., 1], np.hypot(q[..., 0], q[..., 2]), np.arctan2(q[..., 2], q[..., 0])
    ring = np.stack([np.cos(a) * 1.3, np.sin(a) * 1.3, 0 * a], -1)
    end = np.clip((np.abs(y) - HALF + .040) / .040, 0, 1)
    size = .0850 + .0040 * (1 - (y / HALF) ** 2) + .0014 * np.cos(a * 8)
    size = size + end ** 2 * (.0065 * (noise(ring * 3.1 + np.sign(y)[..., None] * 7, 1) - .25)) - .0035 * np.clip(1 - np.abs(np.abs(y) - .108) / .017, 0, 1) ** .3
    dome = HALF - .20 * r * r - .0060 * (noise(q * [1, .1, 1] + np.sign(y)[..., None] * 3, 30) - .5) - .0070 * np.exp(-(((q[..., 0] - .022) ** 2 + (q[..., 2] + .015) ** 2) / .026 ** 2))
    d = smax(r - size, np.abs(y) - dome, .010)
    # Cracks that run out from the heart of the wood.
    rays = np.abs(noise(ring * 2.4 + 5, 1) - .5)
    d = d + .0060 * np.exp(-(rays / .020) ** 2) * np.clip((r - .018) / .02, 0, 1) * np.clip(.35 + end, 0, 1)
    grain = noise(np.stack([np.cos(a) * r * 1., y * .05, np.sin(a) * r], -1) + 3, 230)
    d = d + (grain - .5) * .0022
    return smax(d, -(np.hypot(q[..., 0], q[..., 1]) - .0200), .002)


first = len(mallet.v)
carve((-.105, -.200, -.105), (.105, .200, .105), .0019, beetle, mallet, k=lambda q: np.clip((np.abs(q[:, 1]) - HALF + .022) / .012, 0, 1), flow=lambda q: q)
move(mallet, turn_mallet, BIG, first)
for s in SIDES:  # Iron hoops, beaten on.
    lathe(mallet_iron, BIG + FACE * s * .108, FACE, [(-.0150, .0835), (-.0155, .0885), (-.0130, .0900), (0, .0905), (.0130, .0900), (.0155, .0885), (.0150, .0835)], 160, rough=.0035)
    for i in range(6):
        a = i / 6 * TAU + .3
        o_ = THIRD * np.cos(a) + F.SHAFT * np.sin(a)
        c = BIG + FACE * s * .108 + o_ * .0895
        lathe(mallet_iron, c, o_, [(-.002, .0050), (.0015, .0048), (.0030, .0030), (.0034, .0002)], 14)
along = lambda x: F.GRIP[1] + F.SHAFT * x
mallet_shaft.tube([along(x) for x in (-.190, -.165, -.130, 0, .20, .43, .70, .945, 1.062)], [.0150, .0245, .0190, F.WOOD, F.WOOD, F.WOOD, .0192, .0200, .0205], sides=30, step=.006, ridge=.018)
ribbon(mallet_iron, [along(1.052), along(1.070)], THIRD, .030, [.004, .007])
for a0, a1 in ((.145, .290), (.560, .600), (.835, .852)):  # Wound with cord.
    n_ = int((a1 - a0) / .0044)
    th = np.linspace(0, n_ * TAU, n_ * 22)
    x_, y_, _ = frame(F.SHAFT)
    r = F.WOOD + .0024
    mallet_cord.tube(along(0) + F.SHAFT * np.linspace(a0, a1, len(th))[:, None] + (x_ * np.cos(th)[:, None] + y_ * np.sin(th)[:, None]) * r, [.0023, .0023], sides=7, step=.0035, ridge=.08)
loop_ = [along(-.150) + THIRD * .02, along(-.175) + THIRD * .040 - [0, 0, .02], along(-.170) + THIRD * .030 - [0, 0, .10], along(-.170) - THIRD * .005 - [0, 0, .125], along(-.175) - THIRD * .030 - [0, 0, .09],
         along(-.170) - THIRD * .030 - [0, 0, .015], along(-.150) - THIRD * .018]
mallet_cord.tube(loop_, [.0032, .0032], sides=9, step=.004, ridge=.08)
say("mallet")

# --- Arms and head ---------------------------------------------------------

for s in SIDES:
    pts = np.array([ROLL[s][0], F.WRIST[s], F.GRIP[s]])
    low, high = pts.min(0) - .10, pts.max(0) + .10
    way = unit(F.WRIST[s] - F.ELBOW[s])
    carve(low, high, .00125, lambda p: smax(F.arm_skin(p, s), .032 - (p - F.ELBOW[s]) @ way, .004), arm[s], flow=lambda p: F.arm_tint(p, s))
head.build(face, eyes, hair, lashes)
pitch, roll, yaw = F.HEAD_TURN
turn_x = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
turn_y = np.array([[np.cos(roll), 0, np.sin(roll)], [0, 1, 0], [-np.sin(roll), 0, np.cos(roll)]])
turn_z = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
HEAD_FRAME = turn_z @ turn_y @ turn_x
th = np.linspace(0, 5 * TAU, 150)
# The cord that ties the hair is in the colour of the hat's band.
hat_band.tube(head.TIE + [0, -.014, 0] + np.stack([np.cos(th) * .0098, np.linspace(-.006, .006, 150), np.sin(th) * .0098], -1), [.0016, .0016], sides=6, step=.002, ridge=0)
say("head")

# --- Hat: a plait of straw, sewn round and round ---------------------------

PROFILE = spline(np.array([(.0010, .0960), (.0350, .0950), (.0640, .0890), (.0820, .0740), (.0890, .0500), (.0925, .0220), (.0960, .0060), (.1070, -.0010), (.1300, -.0070), (.1700, -.0150),
                           (.2150, -.0260), (.2480, -.0320)]), 400)
REACH = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PROFILE, axis=0), axis=1))]


def straw_hat(turn, s, lift=0.):
    """A point on the hat: round it, and metres from the top along it."""
    turn, s = np.broadcast_arrays(np.asarray(turn, float), np.asarray(s, float))

    def surface(turn, s):
        r, z = np.interp(s, REACH, PROFILE[:, 0]), np.interp(s, REACH, PROFILE[:, 1])
        r = np.where(s > REACH[-1], PROFILE[-1, 0] + (s - REACH[-1]) * .98, r)
        brim = np.clip((r - .100) / .150, 0, 1.2)
        z = z + brim ** 1.4 * (-.013 * np.cos(2 * turn + .4) + .008 * np.cos(3 * turn - 1.1) + .010 * np.sin(turn - .3)) - .020 * brim ** 2 * np.exp(-((np.angle(np.exp(1j * (turn - 3.9)))) / .45) ** 2)
        z = z + .014 * brim ** 1.5 * np.exp(-(np.angle(np.exp(1j * (turn + 1.25))) / .60) ** 2)  # Loads have pushed it up.
        r = r * (1 - .06 * brim * np.exp(-(np.angle(np.exp(1j * (turn + 1.35))) / .65) ** 2))
        crown = np.clip(s / .05, 0, 1) * np.clip((REACH[-1] * .45 - s) / .05, 0, 1)
        r = r * (1 - .07 * crown * np.exp(-((np.angle(np.exp(1j * (turn - 1.1)))) / .5) ** 2) + .012 * np.cos(turn * 3 + 1) * crown)
        z = z - .010 * np.exp(-(s / .045) ** 2) * np.exp(-((np.cos(turn) * r) / .035) ** 2)
        return np.stack([np.cos(turn) * r * (.945 + .055 * brim), np.sin(turn) * r * (1.075 - .075 * brim), z], -1)

    p = surface(turn, s)
    e = .002
    n = unit(np.cross(surface(turn, s + e) - surface(turn, np.maximum(s - e, .0005)), surface(turn + .01, s) - surface(turn - .01, s)))
    n = n * np.where(n[..., 2:] < -.2, -1, 1)
    return p + n * np.asarray(lift)[..., None], n


ROW = .0104
rows = int(REACH[-1] / ROW)
for i in range(1, rows + 1):
    s0 = i * ROW
    r = np.interp(s0, REACH, PROFILE[:, 0])
    n_ = max(40, int(TAU * r / .0031))
    turn = np.linspace(0, TAU, n_, False)
    pitches = max(3, round(TAU * r / .0195))
    gone = None
    if i >= rows - 1:  # Torn away at the edge.
        gone = (.30, .30 + (.34 if i == rows else .20))
    for strand in range(3):
        a = turn * pitches + strand * TAU / 3 + i * 1.7
        wander = (noise(np.c_[np.cos(turn) * 3, np.sin(turn) * 3, 0 * turn + i * 5 + strand], 2) - .5) * .0012
        p, n = straw_hat(turn, s0 + .0036 * np.cos(a) + wander, .0012 * np.sin(2 * a))
        tone = np.clip(.5 + (noise(np.c_[turn * r * 30, 0 * turn, 0 * turn + i * 3.1 + strand * 9], 1) - .5) * 1.5 + pick(-.2, .2), 0, 1)
        if gone:
            keep = np.angle(np.exp(1j * (turn - gone[0]))) % TAU > (gone[1] - gone[0])
            j = np.flatnonzero(keep)
            j = np.roll(j, -np.argmax(np.diff(np.r_[j, j[0] + n_])) - 1)
            ribbon(hat, p[j], n[j], .0050, .0011, k=tone[j], round_=.3)
        else:
            ribbon(hat, p, n, .0050, .0011, k=tone, closed=True, round_=.3)
turn, s0 = np.meshgrid(np.linspace(0, TAU, 220, False), np.linspace(.002, (rows - .6) * ROW, 120))
sheet(hat_under, straw_hat(turn, s0, 0 * s0)[0], .0005, True, k=.2)
# Loose ends.
n_ = 620
turn = np.where(rng.random(n_) < .30, rng.uniform(.26, .70, n_), rng.uniform(0, TAU, n_))
s0 = np.where((turn > .28) & (turn < .66), (rows - 1.6) * ROW, (rows + .1) * ROW) + rng.normal(size=n_) * .002
root, n = straw_hat(turn, s0)
tip = straw_hat(turn, s0 + .01)[0]
way = unit(unit(tip - root) + np.stack([-np.sin(turn), np.cos(turn), 0 * turn], -1) * rng.normal(size=n_)[:, None] * .9 + n * rng.normal(size=n_)[:, None] * .22)
long = rng.uniform(.006, .034, n_) * np.where((turn > .28) & (turn < .66), 1.25, 1)
u = np.linspace(0, 1, 6)[None, :, None]
line = root[:, None] - way[:, None] * .006 + way[:, None] * u * long[:, None, None] - np.array([0, 0, 1.]) * u * u * (long * .25)[:, None, None]
head.strands(hat, line, np.linspace(.00095, .00060, 6)[None], rng.random(n_))
n_ = 260  # And some that stand out of the weave.
turn, s0 = rng.uniform(0, TAU, n_), rng.uniform(.02, REACH[-1], n_)
root, n = straw_hat(turn, s0, .001)
way = unit(np.stack([-np.sin(turn), np.cos(turn), 0 * turn], -1) * rng.choice([-1, 1], n_)[:, None] + n * rng.uniform(.15, .8, n_)[:, None] + rng.normal(size=(n_, 3)) * .3)
line = root[:, None] + way[:, None] * u * rng.uniform(.004, .015, n_)[:, None, None]
head.strands(hat, line, np.linspace(.00080, .00050, 6)[None], rng.random(n_))
# The band, and a heron's feather.
turn = np.linspace(0, TAU, 260, False)
S_BAND = REACH[np.argmin(np.abs(PROFILE[:, 1] - .0230) + (PROFILE[:, 0] < .08))]
band = [straw_hat(turn, S_BAND + d + .0012 * np.sin(turn * 5), .0044 + .0008 * np.sin(turn * 9 + d * 300))[0] for d in np.linspace(-.0130, .0130, 9)]
sheet(hat_band, np.array(band), .0020, True)
root, n = straw_hat(np.array([-.35]), np.array([S_BAND + .008]), .0075)
root, n = root[0], n[0]
quill = spline([root, root + at(.012, -.020, .050), root + at(.036, -.060, .110), root + at(.070, -.118, .160), root + at(.094, -.165, .172)], 60)
feather.tube(quill, [.0021, .0018, .0012, .0004], sides=8, step=.004, ridge=0, k=.95)
t_ = unit(np.gradient(quill, axis=0))
flat_ = unit(np.cross(t_, unit(np.cross(t_, at(.2, .2, 1.)))))
for s in SIDES:
    m = 460
    x = np.sort(rng.uniform(.16, .995, m))
    x = x + .012 * np.round((noise(np.c_[x * 40, 0 * x, 0 * x + s], 1) - .5) * 3)  # They cling together, with gaps.
    x = np.clip(x, .16, 1)
    i = (x * 59).astype(int)
    wide = .0195 * np.interp(x, [.16, .28, .6, .85, 1], [.35, .95, 1., .75, .25])
    way = unit(flat_[i] * s + t_[i] * 1.05)
    u = np.linspace(0, 1, 6)[None, :, None]
    line = quill[i][:, None] + way[:, None] * u * (wide * 1.35)[:, None, None] + t_[i][:, None] * u * u * .006 - np.cross(t_[i], flat_[i])[:, None] * u * u * .003
    head.strands(feather, line, np.linspace(.00055, .00022, 6)[None], np.clip(x * .8 + rng.normal(size=m) * .03, 0, .9))
tilt = np.radians(12)
hat_turn = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]])
HAT = at(0, -.016, .0440)
for part in (hat, hat_under, feather):
    move(part, hat_turn, HAT)
move(hat_band, hat_turn, HAT, 1)
for part in (hat, hat_under, feather, hat_band, face, eyes, hair, lashes):
    move(part, HEAD_FRAME, F.HEAD)
say("hat")

# --- Shavings --------------------------------------------------------------


def curl(p, axis, r, turns, wide, up=None):
    """A shaving at a point. With `up` it lies on the surface there."""
    a, b, c = frame(axis)
    th = np.linspace(0, turns * TAU, int(turns * 22))
    rr = r * (1 - .10 * th / TAU)
    out = a * np.cos(th)[:, None] + b * np.sin(th)[:, None]
    line = np.asarray(p) + out * rr[:, None] + c * (th / TAU * wide * 1.15)[:, None]
    if up is not None:
        line = line + up * (.0015 + wide / 2 * abs(c @ up) - ((line - p) @ up).min())
    ribbon(shavings, line, out, wide * np.interp(th, [0, 1, th[-1] - 1, th[-1]], [.3, 1, 1, .3]), .0007, k=pick(0, 1))


for s, places in ((1, [(.020, .100, .070), (-.022, .135, .066), (.030, .060, .082)]), (-1, [(-.015, .118, .070), (.030, .085, .072)])):
    for c in places:
        c = settle(lambda q: upper(q, FEET[s]), np.array([c]), .007, 9)[0]
        curl(FEET[s].world(c), rng.normal(size=3) * [1, 1, .3], pick(.007, .010), pick(1.3, 2.2), pick(.006, .009))
for u0, v0 in ((-.70, .44), (.42, .112)):
    c, o_ = on_apron(np.array([u0]), np.array([v0]), .0085)
    curl(c[0], rng.normal(size=3), pick(.007, .010), pick(1.4, 2.2), pick(.006, .009))
for a, r in ((.9, .20), (2.6, .17), (4.4, .19), (5.4, .21)):
    s0 = np.interp(r, PROFILE[:, 0], REACH)
    c, o_ = straw_hat(np.array([a]), np.array([s0]))
    curl((c[0] @ hat_turn.T + HAT) @ HEAD_FRAME.T + F.HEAD, rng.normal(size=3), pick(.006, .009), pick(1.3, 2.2), pick(.005, .008), o_[0] @ hat_turn.T @ HEAD_FRAME.T)
say("shavings")

# --- Materials -------------------------------------------------------------

for name in list(bpy.data.objects.keys()):
    bpy.data.objects.remove(bpy.data.objects[name])
skin, oak, pine = looks.skin(), looks.timber("Oak", (.135, .070, .032), (.300, .175, .085)), looks.timber("Pine", (.330, .205, .100), (.580, .400, .215))
teal = looks.linen("Teal", (.004, .062, .066), (.010, .108, .112), (.060, .160, .150))
ivory = looks.linen("Ivory", (.350, .300, .210), (.500, .440, .325), (.600, .545, .430))
hide, belt_hide, boot_hide = looks.leather("Apron", (.130, .062, .028), (.260, .135, .062)), looks.leather("Belt", (.045, .020, .010), (.105, .050, .023)), looks.boots()
straw, iron, brass, cord = looks.straw(), looks.metal("Iron", (.33, .32, .31), (.090, .040, .018), .50), looks.metal("Brass", (.72, .46, .16), (.110, .070, .025), .36), looks.fibre("Rope", (.200, .135, .070), (.430, .330, .200))
sets = [([face, *arm.values()], skin), ([eyes], looks.eye()), ([hair, lashes], looks.hair()), ([hat, hat_under], straw), ([hat_band, tunic, skirt], teal), ([feather], looks.plume()),
        ([collar, *sleeve.values()], ivory), ([*trouser.values()], looks.linen("Wool", (.060, .043, .030), (.115, .085, .060), (.170, .130, .095))), ([*boot.values()], boot_hide), ([*sole.values()], looks.soles()),
        ([stitches], looks.embroidery()), ([apron], hide), ([belt, tool_leather, straps], belt_hide), ([apron_thread], looks.fibre("Thread", (.420, .330, .200), (.620, .520, .360))),
        ([tool_iron, mallet_iron], iron), ([buckle, tool_brass, strap_brass, *boot_brass.values()], brass), ([tool_wood, pack_wood, mallet_shaft], looks.timber("Ash", (.190, .110, .055), (.390, .250, .135), (1, 1, .045))),
        ([mallet], oak), ([planks], pine), ([rope, tool_cord, mallet_cord], cord), ([shavings], looks.shaving())]
total = 0
for parts, material in sets:
    for part in parts:
        ob = part.build(material)
        total += len(ob.data.polygons)
say(f"{total:,} faces in all")

if "--" in sys.argv:
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1], compress=True)
    say("saved")
