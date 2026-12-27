"""Builds the high-detail Rootwright and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend

Metres. The Rootwright looks along +Y, which glTF export turns into Bevy's forward, -Z.
Everything here is generated: no outside assets.
"""

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import court  # noqa: E402
from court import grow, pick, tuft  # noqa: E402
from kit import (TAU, Part, Shader, carve, egg, noise, rng, rod, say, settle, slope,  # noqa: E402
                 smax, smin, spline, unit)

SIDES = {"Right": 1, "Left": -1}

# One object for each thing that moves by itself, or can be left out.
body, straps, pouch, coil = Part("Body"), Part("Straps"), Part("Pouch"), Part("Coil")
head, lids, feelers, seedling = Part("Head"), Part("Lids"), Part("Feelers"), Part("HeadSeedling")
arm = {side: Part("Arm" + side) for side in SIDES}
hand = {side: Part("Hand" + side) for side in SIDES}
claws = {side: Part("Claws" + side) for side in SIDES}
soil = {side: Part("Soil" + side) for side in SIDES}
leg = {side: Part("Leg" + side) for side in SIDES}
foot = {side: Part("Foot" + side) for side in SIDES}
haft, stone, stone_roots, haft_cord = Part("Haft"), Part("Stone"), Part("StoneRoots"), Part("HaftCord")
saplings, branches, root_balls, load_rope = Part("Saplings"), Part("Branches"), Part("RootBalls"), Part("LoadRope")
load_leaves, cuts = Part("LoadLeaves"), Part("Cuts")
ferns, body_fungus, head_fungus = Part("Ferns"), Part("BodyFungus"), Part("HeadFungus")
needles, nuts, caps = Part("Needles"), Part("Nuts"), Part("NutCaps")
snails, beetles, dark = Part("Snails"), Part("Beetles"), Part("Dark")
eyes = Part("Eyes")
moss = {on: Part("Moss" + on) for on in ("Body", "Load", "ArmRight", "ArmLeft", "Legs", "Head")}
lichen = {on: Part("Lichen" + on) for on in ("Body", "Load", "ArmRight", "ArmLeft")}


def at(*p):
    return np.array(p, float)


def groove(p, scale, width=5.0):
    """1 at the bottom of cracks that wander, and 0 between them."""
    return np.clip(1 - np.abs(2 * noise(p, scale) - 1) * width, 0, 1)


# --- Shapes ----------------------------------------------------------------

class Limb:
    """A line with a thickness, that knows which way its grain runs."""

    def __init__(self, points, radii, n=14):
        c = spline(np.c_[np.array(points, float), np.array(radii, float)], n)
        self.c, self.r = c[:, :3], np.maximum(c[:, 3], .001)
        self.way = unit(np.diff(self.c, axis=0))
        self.long = np.linalg.norm(np.diff(self.c, axis=0), axis=1)
        self.s = np.r_[0, np.cumsum(self.long)]
        a = np.zeros_like(self.way)
        first = np.eye(3)[np.argmin(np.abs(self.way[0]))]
        a[0] = unit(first - self.way[0] * (first @ self.way[0]))
        for i in range(1, len(a)):
            a[i] = unit(a[i - 1] - self.way[i] * (a[i - 1] @ self.way[i]))
        self.a, self.b = a, np.cross(self.way, a)

    def __call__(self, p):
        d = np.full(p.shape[:-1], 9.)
        for i, way in enumerate(self.way):
            q = p - self.c[i]
            h = np.clip(q @ way, 0, self.long[i])
            d = np.minimum(d, np.linalg.norm(q - h[..., None] * way, axis=-1)
                           - (self.r[i] + (self.r[i + 1] - self.r[i]) * h / self.long[i]))
        return d

    def flow(self, p):
        best, out = np.full(p.shape[:-1], 9.), np.zeros(p.shape)
        for i, way in enumerate(self.way):
            q = p - self.c[i]
            h = np.clip(q @ way, 0, self.long[i])
            d = np.linalg.norm(q - h[..., None] * way, axis=-1) - self.r[i]
            near = d < best
            best = np.where(near, d, best)
            mine = np.stack([q @ self.a[i], q @ self.b[i], self.s[i] + h], -1)
            out = np.where(near[..., None], mine, out)
        return out

    def bark(self, p, deep, scale=13):
        """How far the bark goes in: flutes along the limb that twist around it."""
        q = self.flow(p)
        turn = q[..., 2] * 2.2
        x = q[..., 0] * np.cos(turn) - q[..., 1] * np.sin(turn)
        y = q[..., 0] * np.sin(turn) + q[..., 1] * np.cos(turn)
        q = np.stack([x, y, q[..., 2] * .16], -1)
        return deep * (groove(q, scale, 3) + .45 * groove(q + 7, scale * 2.6, 3))


def crawl(shape, starts, way, steps, step, stray, off, bias=None):
    """Lines that creep over a surface, each a little its own way. Roots, steps, xyz."""
    n = len(starts)
    off = np.broadcast_to(off, n)
    p = settle(shape, starts, off, 10)
    bias = rng.normal(size=n) * stray if bias is None else bias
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


def roots(part, shape, starts, way, steps, step, stray, low, high, sink=.35, shed=None):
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
            part.tube(line, np.array([.35, .9, 1, pick(.8, 1.15), .85, .6, .12]) * thick, sides=10 + int(thick * 260),
                      step=.008 + thick * .25, wobble=.012, k=pick(.25, 1) ** 1.3)
    return lines


# Where the random numbers stood after some parts, when this was first made. Going back to it after a part
# that has changed since leaves everything that comes later as it was.
STOOD = {
    "body": (97504493457535255305472979982485457614, 0, 2061425770),
    "claws": (281110117594355345208407894676364993808, 1, 832944698),
    "hands": (59724852706487644121861474057728058542, 0, 3769941491),
    "load": (164531314793723601668132683379853294793, 0, 914999377),
}


def as_after(part):
    number, half, rest = STOOD[part]
    now = rng.bit_generator.state
    rng.bit_generator.state = now | {"state": now["state"] | {"state": number}, "has_uint32": half, "uinteger": rest}


# --- Small things ----------------------------------------------------------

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


def rope(part, points, r, step=.006, twist=None, strands=3):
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
    for _ in range(int(long * 40)):  # Loose fibres.
        i = rng.integers(len(c))
        d = unit(a[i] * pick(-1, 1) + b[i] * pick(-1, 1))
        part.tube([c[i] + d * r * .8, c[i] + d * r * 1.7 + t[i] * r, c[i] + d * r * 2.4 + t[i] * r * 3],
                  [.0011, .0009, .0003], sides=4, step=.01, ridge=0, k=.9)


def leaves(part, base, way, up, long, wide, k, fold=.18, curl=.25, teeth=0.0):
    """Leaves with a midrib, all at once. Every argument has a row for each leaf."""
    n = len(base)
    way = unit(way)
    side = unit(np.cross(way, up))
    up = np.cross(side, way)
    t = np.linspace(0, 1, 9)
    shape = np.sin(np.pi * t ** .80) ** .85 * (1 + teeth * np.sin(t * 23))
    rows = []
    twist = rng.normal(size=n) * .5
    for u, w in zip(t, shape):
        mid = base + way * (long * u)[:, None] - up * (long * curl * u * u)[:, None]
        lean = side * np.cos(twist * u)[:, None] + up * np.sin(twist * u)[:, None]
        for s in (-1, -.5, 0, .5, 1):
            rows.append(mid + lean * (long * wide * w * s * .5)[:, None] + up * (long * wide * w * abs(s) * fold)[:, None])
    v = np.stack(rows, 1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(8) * 5, np.arange(4), indexing="ij")
    f = np.stack([i + j, i + j + 1, i + j + 6, i + j + 5], -1).reshape(-1, 4)
    flow = np.stack(np.broadcast_arrays(np.tile([-1, -.5, 0, .5, 1], 9)[None], np.repeat(t, 5)[None], np.arange(n)[:, None] * .37), -1)
    part.add(v, (np.arange(n)[:, None, None] * 45 + f).reshape(-1, 4), flow.reshape(-1, 3), np.repeat(k, 45))


def shelf(part, p, out, r, thick=.30):
    """A fungus that grows out like a shelf."""
    out = unit(np.array([out[0], out[1], out[2] * .25], float))
    side = np.cross(out, [0, 0, 1.])
    th = np.linspace(-1.75, 1.75, 46)
    rim = 1 + .06 * np.sin(th * 4 + pick(0, 6)) + .10 * (noise(np.c_[th, 0 * th, 0 * th] + rng.random(3) * 40, 2.2) - .5)
    top, low = np.linspace(.02, 1, 18), np.linspace(1, .02, 9)
    rows = [(s, thick * (1 - s ** 2.4) + .012 * np.sin(s * 34), s) for s in top] + [(1.012, -.022, 1.)] + [
        (s, -.045 - .20 * (1 - s), 1.2) for s in low]
    v, k = [], []
    for s, h, tone in rows:
        v.append(p + ((out * np.cos(th)[:, None] + side * np.sin(th)[:, None]) * (s * rim)[:, None]
                      + at(0, 0, 1) * (h + .06 * s * np.cos(th * 3))[:, None]) * r)
        k.append(np.full(len(th), tone))
    w = len(th)
    i, j = np.meshgrid(np.arange(len(rows) - 1) * w, np.arange(w - 1), indexing="ij")
    v = np.vstack(v)
    part.add(v, np.stack([i + j, i + w + j, i + w + j + 1, i + j + 1], -1).reshape(-1, 4), v, np.concatenate(k) / 1.2)


def snail(p, up, r):
    a, b, c = frame(up)
    th = np.linspace(0, 3.1 * TAU, 90)
    big = r * np.exp(.115 * (th - th[-1]))
    line = p + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * big[:, None] + c * ((big - r) * -1.05 + r * .35)[:, None]
    snails.tube(line, big[::6] * .46, sides=16, step=r * .06, ridge=.03, k=pick(.2, .8))


def beetle(p, way, up, r):
    way = unit(np.array(way, float))
    up = unit(np.array(up, float) - way * (np.array(up, float) @ way))
    side = np.cross(way, up)
    th, ph = np.meshgrid(np.linspace(0, np.pi, 14), np.linspace(0, TAU, 28, False), indexing="ij")
    for along, size in ((-.25, (1.25, .80, .62)), (.98, (.42, .55, .42)), (1.45, (.26, .32, .26))):
        d = np.stack([np.cos(th), np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)], -1) * size * r
        d[..., 2] *= np.where((np.abs(d[..., 1]) < .05 * r) & (d[..., 2] > 0) & (along < 0), .90, 1)
        v = (p + up * r * .35 + way * along * r + d[..., :1] * way + d[..., 1:2] * side + d[..., 2:] * up).reshape(-1, 3)
        i, j = np.arange(13)[:, None] * 28, np.arange(28)[None]
        beetles.add(v, np.stack([i + j, i + 28 + j, i + 28 + (j + 1) % 28, i + (j + 1) % 28], -1).reshape(-1, 4), v, .5)
    for s in (-1, 1):
        for along in (-.7, .2, .8):
            root_ = p + up * r * .3 + way * along * r + side * s * r * .6
            beetles.tube([root_, root_ + side * s * r * .7 + up * r * .35, root_ + side * s * r * 1.2 + way * along * r * .5 - up * r * .3],
                         [r * .09, r * .07, r * .03], sides=6, step=r * .2, ridge=0)
        nose = p + up * r * .5 + way * r * 1.6
        beetles.tube([nose, nose + way * r * .6 + side * s * r * .4 + up * r * .3, nose + way * r + side * s * r], [r * .04, r * .02],
                     sides=5, step=r * .2, ridge=0)


def acorn(p, way, r):
    way = unit(np.array(way, float))
    lathe(nuts, p, way, [(-.2 * r, .01 * r), (0, .80 * r), (.5 * r, .96 * r), (1.1 * r, .90 * r), (1.7 * r, .55 * r), (1.95 * r, .16 * r),
                         (2.2 * r, .02 * r)], 20, k=pick(0, 1))
    lathe(caps, p - way * r * .25, way, [(-.62 * r, .10 * r), (-.62 * r, .16 * r), (-.42 * r, .62 * r), (-.05 * r, 1.06 * r), (.42 * r, 1.14 * r),
                                         (.46 * r, 1.0 * r), (.3 * r, .9 * r)], 24, k=.5)
    caps.tube([p - way * r * .8, p - way * r * 1.5], [.12 * r, .15 * r], sides=6, step=r * .3)


# --- Body ------------------------------------------------------------------

SHOULDER = {side: at(s * .50, .06, 1.20) for side, s in SIDES.items()}
ELBOW = {"Right": at(.95, -.12, .90), "Left": at(-.90, -.05, .88)}
HAFT_LOW, HAFT_TOP = at(.84, .52, .03), at(1.035, .425, 1.40)
GRIP = HAFT_LOW * .41 + HAFT_TOP * .59
HAFT = unit(HAFT_TOP - HAFT_LOW)
WRIST = {"Right": GRIP + at(.105, -.165, -.02), "Left": at(-.87, .40, .748)}
BIG = 1.30  # How much larger the open hand is than its arm calls for.


def trunk(p):
    d = egg(p, (0, -.17, 1.20), (.50, .45, .47))
    d = smin(d, egg(p, (0, .10, .98), (.42, .33, .32)), .12)
    d = smin(d, egg(p, (0, -.05, .71), (.34, .27, .23)), .12)
    d = smin(d, rod(p, (0, .08, 1.14), (0, .43, 1.06), .22, .165), .10)
    for s in (-1, 1):
        d = smin(d, rod(p, (s * .15, -.02, 1.30), (s * .44, .05, 1.22), .20, .165), .08)
    return d


def around_body(p):
    """The grain of the body runs down from its back."""
    x, y = p[..., 0], p[..., 1] + .06
    r = np.sqrt(x * x + y * y) + 1e-6
    turn = p[..., 2] * 1.3
    c, s = x / r * np.cos(turn) - y / r * np.sin(turn), x / r * np.sin(turn) + y / r * np.cos(turn)
    return np.stack([c * .40, s * .40, p[..., 2]], -1)


def body_shape(p):
    q = around_body(p)
    q = np.stack([q[..., 0], q[..., 1], q[..., 2] * .17], -1)
    return trunk(p) + .026 * groove(q, 11, 3) + .010 * groove(q + 5, 29, 3) - .034 * (noise(p, 5) - .5)


carve((-.80, -.80, .40), (.80, .75, 1.85), .0060, body_shape, body, flow=around_body)


def fibres(p):
    """Which way the roots of the body run: over the shoulders, and down."""
    return unit(np.stack([p[:, 0] * .9, (p[:, 1] + .10) * .5, np.full(len(p), -.55)], -1))


a, z = rng.uniform(0, TAU, 150), rng.uniform(.95, 1.62, 150)
roots(body, trunk, np.c_[np.sin(a) * .5, np.cos(a) * .45 - .15, z], fibres, 26, .035, .42, .008, .034)
a, z = rng.uniform(0, TAU, 60), rng.uniform(.70, 1.05, 60)
roots(body, trunk, np.c_[np.sin(a) * .4, np.cos(a) * .33, z], lambda p: unit(np.c_[-p[:, 1], p[:, 0], 0 * p[:, 0] - .35]), 20, .03, .55,
      .006, .017)
as_after("body")
for s in (-1, 1):  # Two horns of root that its back grew to carry a load in.
    for y0, y1 in ((-.40, -.52), (-.02, -.02)):
        foot_ = at(s * .33, y0, 1.38 if y0 < -.2 else 1.40)
        top = at(s * .40, y1, 1.90 - s * .06)
        body.tube([foot_ - at(s * .05, 0, .12), foot_ + at(s * .06, (y1 - y0) * .8, .10), (foot_ + top) / 2 + at(s * .05, (y1 - y0) * .8, .06),
                   top, top + at(-s * .05, .10 if y0 < -.2 else -.09, .05)], [.060, .046, .034, .024, .005], sides=18, step=.008, ridge=.3, wobble=.02)
        body.tube([foot_ + at(s * .03, .03, -.10), foot_ + at(s * .10, (y1 - y0) * .8 + .03, .08), (foot_ + top) / 2 + at(s * .01, (y1 - y0) * .8, .06),
                   top - at(s * .03, 0, .03)], [.020, .022, .016, .004], sides=12, step=.008, wobble=.02)
say("body")

# --- Arms ------------------------------------------------------------------

ARM = {}
for side, s in SIDES.items():
    S, E, W = SHOULDER[side], ELBOW[side], WRIST[side]
    ARM[side] = Limb([S, S * .55 + E * .45 + at(s * .02, .01, .02), E, E * .62 + W * .38 + at(s * .02, .0, -.015), W],
                     [.150, .132, .108, .138, .082])

    def arm_base(p, limb=ARM[side], S=S, E=E, s=s):
        d = smin(limb(p), egg(p, S + at(s * .035, 0, .015), (.185, .175, .180)), .06)
        return smin(d, egg(p, E + at(s * .015, -.040, -.01), (.085, .085, .095)), .05)

    low, high = np.minimum(S, np.minimum(E, W)) - .24, np.maximum(S, np.maximum(E, W)) + .24
    carve(low, high, .0046, lambda p: arm_base(p) + ARM[side].bark(p, .019) - .016 * (noise(p, 9) - .5), arm[side], flow=ARM[side].flow)

    def down_arm(p, limb=ARM[side]):
        i = np.argmin(np.linalg.norm(p[:, None] - (limb.c[1:] + limb.c[:-1]) / 2, axis=2), 1)
        return limb.way[i]

    begin = rng.integers(0, 9, 62)
    starts = ARM[side].c[begin] + rng.normal(size=(62, 3)) * .15
    wrist_end = lambda line, W=W: np.linalg.norm(line - W, axis=1) < .045
    roots(arm[side], arm_base, starts, down_arm, 24, .030, .36, .006, .025, shed=wrist_end)
    for _ in range(7):  # Broken stubs and thorns at the elbow.
        d = unit(at(s * pick(0, 1), -1, pick(-.6, .6)))
        p = E + d * .09
        arm[side].tube([p, p + d * .05, p + d * pick(.07, .13) + at(0, 0, .02)], [.018, .012, .002], sides=10, step=.006)
say("arms")

# --- Hands -----------------------------------------------------------------


def claw(side, points, r, flat, top, thick=1.6):
    """A digging claw of horn: wide like a spade, ridged along its length and hollow below, with a
    worn tip that has lost some chips. A cuff of root holds it, and soil is packed around that."""
    n, sides = 84, 72
    points = np.array(points, float)
    c = spline(points, n)
    t = unit(np.gradient(c, axis=0))
    flat = unit(flat - t * (t @ flat)[:, None])
    b = np.cross(t, flat)
    b *= np.sign(b @ top)[:, None]
    flat = np.cross(b, t)  # So that its faces look outwards on either hand.
    u, th = np.linspace(0, 1, n), np.linspace(0, TAU, sides, endpoint=False)
    ct, st, seed = np.cos(th), np.sin(th), rng.random(3) * 40
    around = np.stack(np.broadcast_arrays(ct[None], st[None], u[:, None] * .22), -1) + seed
    shape = np.interp(u, [0, .10, .28, .50, .70, .86, .96, 1], [.92, 1.08, 1.12, 1.0, .78, .52, .30, .08])[:, None] * r
    ridges = 1 - .085 * groove(around, 3.4, 2.2) - .050 * groove(around + 9, 8.5, 2.2)
    chips = np.ones((n, sides))
    for _ in range(5):  # Chips out of the edge near the tip.
        at_, turn = pick(.80, .99), pick(0, TAU)
        far = np.hypot((u[:, None] - at_) / pick(.035, .085), (np.angle(np.exp(1j * (th - turn))))[None] / pick(.45, .95))
        chips *= 1 - pick(.25, .55) * np.clip(1.25 - far, 0, 1) ** .6
    shape = shape * ridges * chips
    low = np.where(st < 0, .62, 1) * (1 - .35 * np.exp(-(((th - 1.5 * np.pi) / .55) ** 2)))  # Hollow below.
    worn = .055 * (noise(np.c_[ct, st, 0 * ct] + seed, 2.6) - .5) * np.clip((u[:, None] - .6) * 2.5, 0, 1)
    long = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    v = (c[:, None] + flat[:, None] * (shape * ct)[..., None] + b[:, None] * (shape * st * low / thick)[..., None]
         + t[:, None] * (worn * long)[..., None])
    i, j = np.arange(n - 1)[:, None] * sides, np.arange(sides)[None]
    f = np.stack([i + j, i + (j + 1) % sides, i + sides + (j + 1) % sides, i + sides + j], -1).reshape(-1, 4)
    last, jj = (n - 1) * sides, np.arange(sides)
    end = np.stack([np.full(sides, n * sides), last + jj, last + (jj + 1) % sides, last + (jj + 1) % sides], 1)
    flow = np.stack(np.broadcast_arrays(shape * ct, shape * st, (u * long)[:, None]), -1).reshape(-1, 3) + seed
    claws[side].add(np.vstack([v.reshape(-1, 3), v[-1].mean(0)]), np.vstack([f, end]), np.vstack([flow, flow[-1]]), np.r_[np.repeat(u, sides), 1.])
    way, across, up = t[2], flat[2], b[2]
    th = np.linspace(0, TAU, 30)[:, None]
    for m, grow_ in enumerate((1.26, 1.12)):  # The bark rolls back from it.
        ring = c[0] + way * (.004 + .34 * r * m) + (across * np.cos(th) + up * np.sin(th) / 1.35) * r * grow_
        hand[side].tube(ring + rng.normal(size=ring.shape) * .0014, np.array([.28, .37, .31, .40, .28]) * r, sides=10, step=.005, ridge=.32,
                        k=pick(.1, .6))
    for _ in range(52):
        i, a = int(rng.random() ** 3 * n * .55) + 4, rng.integers(sides)
        ball(soil[side], v[i, a], pick(.08, .30) * r, 7, 1.0, pick(0, 1), (1, 1, .7))


def hand_of(side, palm_shape, fingers, box, flow, soft=False):
    """Carves a palm and its fingers in one piece, with knuckles. `soft` runs their barks into each other."""
    def whole(p):
        d = palm_shape(p)
        for limb, knuckles in fingers:
            f = limb(p)
            for at_, r in knuckles:
                f = smin(f, egg(p, at_, (r, r, r)), .014)
            d = smin(d, f, .005 if soft else .009)
        return d

    def rough(p):
        crease = np.full(p.shape[:-1], 0.)
        if soft:
            crease = .0050 * groove(flow(p) * [1, 1, .16], 26, 3)
            for limb, _ in fingers:
                on = np.clip((.022 - limb(p)) / .016, 0, 1)
                crease = crease * (1 - on) + on * limb.bark(p, .0052, 30)
            return whole(p) + crease - .006 * (noise(p, 18) - .5)
        for limb, _ in fingers:
            crease = np.maximum(crease, np.where(limb(p) < .02, limb.bark(p, .0055, 34), 0))
        return whole(p) + np.where(crease > 0, crease, .0055 * groove(flow(p) * [1, 1, .16], 30, 3)) - .008 * (noise(p, 22) - .5)

    def grain(p):
        out, best = flow(p), np.full(len(p), .012)
        for limb, _ in fingers:
            d = limb(p)
            out = np.where((d < best)[:, None], limb.flow(p), out)
            best = np.minimum(d, best)
        return out

    low, high = box
    carve(low, high, .0028 if soft else .0026, rough, hand[side], flow=grain)
    return whole


# The left hand hangs, with its back to the front.
V = unit(at(.12, .46, -.88))
B = unit(at(-.22, .88, .42) - V * (at(-.22, .88, .42) @ V))
U = np.cross(B, V)
U = U * np.sign(U[0])  # Towards the thumb.
palm = WRIST["Left"] + V * .115 * BIG


def left_palm(p):
    q = (p - palm) / BIG
    q = np.stack([q @ U, q @ V, q @ B], -1)
    d = egg(q, (0, 0, 0), (.128, .120, .058))
    d = smax(d, -egg(q, (.005, .03, -.075), (.080, .080, .040)), .03)  # Hollow, to scoop with.
    d = smin(d, egg(q, (.085, -.045, -.012), (.055, .075, .045)), .03)  # The ball of the thumb.
    return smin(d * BIG, rod(p, WRIST["Left"] - V * .03, palm - V * .04, .082, .090), .06)


fingers, tips = [], []
for n, (u, spread, long, r) in enumerate(((.093, .16, .93, .036), (.032, .05, 1.06, .039), (-.034, -.07, 1.0, .038), (-.095, -.24, .84, .034))):
    u, long, r = u * BIG, long * BIG, r * BIG
    way = unit(V + U * spread)
    base = palm + U * u + V * (.078 * BIG - 2.0 * u * u) + B * .015
    one = base + way * .082 * long + B * .020
    two = one + unit(way - B * .38) * .076 * long
    fingers.append((Limb([base - way * .05, base, one, two], [r * .9, r, r * .96, r * .90], 9), ((base + B * .008, r * 1.18), (one + B * .004, r * 1.16))))
    turn = unit(way - B * .55)
    tips.append((two, turn, long, r))
base = palm + (U * .105 - V * .035 - B * .01) * BIG
way = unit(U * .80 + V * .62 - B * .10)
one = base + way * .075 * BIG
two = one + unit(way + V * .5 - B * .2) * .058 * BIG
fingers.append((Limb([base - way * .04, base, one, two], np.array([.040, .041, .038, .035]) * BIG, 9), ((one, .044 * BIG),)))
tips.append((two, unit(way + V * .7 - B * .4), .80 * BIG, .036 * BIG))
whole_left = hand_of("Left", left_palm, fingers, (palm - .40, palm + .40), lambda p: np.stack([p @ U, p @ B, p @ V], -1))
for n, (p, turn, long, r) in enumerate(tips):
    down = -B
    aside = U * (.004 + .016 * (n - 1.6)) * long  # They bend a little towards the middle one.
    claw("Left", [p + turn * .008, p + turn * .058 * long + down * .001, p + turn * .110 * long + down * .012 + aside * .2,
                  p + turn * .155 * long + down * .036 + aside * .7, p + turn * .190 * long + down * .070 + aside * 1.5,
                  p + turn * .212 * long + down * .108 + aside * 2.5], r * .98, U, B)
as_after("claws")
for n in range(4):  # Roots like tendons, that run to the knuckles.
    p = fingers[n][1][0][0]
    line = [ARM["Left"].c[-3] + B * .09 + U * (1.5 - n) * .022, WRIST["Left"] + B * .08 + U * (1.5 - n) * .030, palm + B * .08 + U * (1.5 - n) * .070,
            p + B * .036, p + V * .035 + B * .02]
    r = pick(.008, .015)
    hand["Left"].tube(settle(whole_left, spline(line, 10)[1:], r * .4), [r * .7, r, r * 1.1, r * .8, r * .3], sides=12, step=.005, wobble=.008)

# The right hand holds the maul: its back is outside, its fingers go around the front and up a little, and
# its thumb comes around behind and closes over them. Points are out, forward and along from the grip.
X = unit(at(1, 0, 0) - HAFT * HAFT[0])
Y = np.cross(HAFT, X)
TO_GRIP = np.stack([X, Y, HAFT])


def gripped(p):
    return GRIP + np.asarray(p, float) @ TO_GRIP


def right_palm(p):
    q = (p - GRIP) @ TO_GRIP.T
    d = egg(q, (.100, -.080, -.022), (.050, .096, .148))
    d = smin(d, egg(q, (.066, -.092, .072), (.052, .058, .070)), .04)  # The ball of the thumb.
    d = smin(d, rod(p, WRIST["Right"], gripped((.098, -.090, -.020)), .080, .066), .05)
    return smax(d, .037 - np.linalg.norm(q[..., :2], axis=-1), .008)


fingers, grips = [], []
for along, rise, long, forward, r in ((.096, .044, .95, .004, .0345), (.010, .050, 1.09, .016, .0378), (-.076, .056, 1.0, .004, .0358),
                                      (-.152, .058, .80, -.018, .0305)):
    one = at(.114 + pick(-.003, .003), forward, along)
    two = one + at(-.052, .094, rise * .55) * long
    three = two + at(-.082, -.014, rise * .45) * long
    fingers.append((Limb(gripped([one + at(-.012, -.050, -.012), one, (one + two) / 2 + at(.008, .006, 0), two, (two + three) / 2 + at(0, .006, 0), three]),
                         [r * .95, r * 1.02, r * .88, r, r * .86, r * .88], 13),
                    ((gripped(one + at(.006, 0, 0)), r * 1.17), (gripped(two + at(.004, .005, 0)), r * 1.16))))
    grips.append((gripped([three + at(x, y, rise * z) * (.55 + .45 * long) for x, y, z in (
        (.010, .002, -.05), (-.032, -.008, .20), (-.072, -.032, .42), (-.103, -.070, .60), (-.118, -.115, .72), (-.112, -.155, .78))]), r, Y))
turn, far = np.radians([-62, -106, -150, -196, -230]), (.096, .088, .086, .088, .092)
thumb = np.c_[np.cos(turn) * far, np.sin(turn) * far, (.090, .140, .182, .212, .216)]
fingers.append((Limb(gripped(thumb), [.050, .044, .039, .040, .035], 13), ((gripped(thumb[1]), .050), (gripped(thumb[3] * [1.05, 1.05, 1]), .046))))
turn, far = np.radians([-224, -250, -270, -287, -300, -309]), (.090, .110, .131, .152, .168, .179)
grips.append((gripped(np.c_[np.cos(turn) * far, np.sin(turn) * far, (.217, .210, .196, .177, .155, .134)]), .0375, Y))
whole_right = hand_of("Right", right_palm, fingers, (GRIP - .34, GRIP + .34), lambda p: (p - GRIP) @ TO_GRIP[[0, 2, 1]].T, soft=True)
for end, r, top in grips:
    claw("Right", end, r * .98, HAFT, top)
for n in range(4):  # Tendons, from the forearm to the knuckles.
    one, two = fingers[n][1][0][0], fingers[n][1][1][0]
    line = [ARM["Right"].c[-3] + X * .09 + HAFT * (1.5 - n) * .022, WRIST["Right"] + X * .08 + HAFT * (1.5 - n) * .034,
            gripped((.150, -.075, .075 - .064 * n)), one + X * .040 - Y * .020, one + X * .036 + Y * .020, (one + two) / 2 + X * .026 + Y * .026]
    r = pick(.009, .015)
    line = spline(line, 14)[1:]
    hand["Right"].tube(np.vstack([line[:2], settle(whole_right, line[2:], np.linspace(.45, -.70, len(line) - 2) * r)]), [r * .7, r, r * 1.1, r * .80, r * .30], sides=12, step=.005,
                       wobble=.008, k=pick(.1, .4))
as_after("hands")
say("hands")

# --- Legs and feet ---------------------------------------------------------

LEG = {}
for side, s in SIDES.items():
    LEG[side] = Limb([(s * .20, -.05, .74), (s * .345, .04, .56), (s * .420, .125, .400), (s * .425, .045, .250), (s * .385, -.045, .120)],
                     [.175, .172, .122, .118, .092])
    ankle = at(s * .385, -.045, .115)

    def leg_base(p, limb=LEG[side], s=s):
        return smin(limb(p), egg(p, (s * .432, .165, .405), (.085, .070, .090)), .05)  # A knee like a burl.

    carve((min(0, s * .75), -.35, .02), (max(0, s * .75), .42, .95), .0046,
          lambda p: leg_base(p) + LEG[side].bark(p, .020) - .016 * (noise(p, 9) - .5), leg[side], flow=LEG[side].flow)

    def down_leg(p, limb=LEG[side]):
        i = np.argmin(np.linalg.norm(p[:, None] - (limb.c[1:] + limb.c[:-1]) / 2, axis=2), 1)
        return limb.way[i]

    starts = LEG[side].c[rng.integers(0, 8, 46)] + rng.normal(size=(46, 3)) * .15
    roots(leg[side], leg_base, starts, down_leg, 20, .028, .42, .006, .024, shed=lambda line: line[:, 2] < .10)

    # Toes like the foot of a tree: they grip the ground, and one goes back.
    toes = []
    for way, long, r in ((-66, .28, .040), (-29, .39, .050), (3, .43, .055), (36, .38, .048), (76, .29, .040), (170, .25, .046), (126, .21, .030)):
        way = np.radians(s * way + s * 13 + pick(-5, 5))
        d = at(np.sin(way), np.cos(way), 0)
        bend = at(d[1], -d[0], 0) * pick(-.03, .03)
        toes.append(Limb([ankle + at(0, 0, .02), ankle + d * long * .30 + at(0, 0, -.015), ankle + d * long * .58 + bend + at(0, 0, -.052),
                          ankle + d * long * .84 + bend + at(0, 0, -.092), ankle + d * long * 1.12 + bend * .4 + at(0, 0, -.125)],
                         [.075, r * 1.12, r * 1.02, r * .66, .008], 12))

    def foot_base(p, toes=toes):
        d = egg(p, ankle + at(0, .025, -.045), (.105, .135, .072))
        for toe in toes:
            d = smin(d, toe(p), .022)
        return smax(d, .004 - p[..., 2], .006)

    def foot_shape(p, toes=toes):
        crease = 0.
        for toe in toes:
            crease = np.maximum(crease, np.where(toe(p) < .02, toe.bark(p, .010, 21), 0))
        return foot_base(p) + crease - .012 * (noise(p, 15) - .5)

    def foot_flow(p, toes=toes):
        out, best = p * 1., np.full(len(p), 9.)
        for toe in toes:
            d = toe(p)
            out, best = np.where((d < best)[:, None], toe.flow(p), out), np.minimum(d, best)
        return out

    carve((s * .385 - .48, -.42, -.02), (s * .385 + .48, .46, .24), .0034, foot_shape, foot[side], flow=foot_flow)
    a = rng.uniform(0, TAU, 40)
    outward = lambda p: unit(np.c_[p[:, :2] - ankle[:2], np.full(len(p), -.05)])
    roots(foot[side], foot_base, ankle + np.c_[np.sin(a) * .09, np.cos(a) * .10, rng.uniform(-.03, .07, 40)], outward, 14, .022, .35, .004, .015,
          shed=lambda line: line[:, 2] < .012)
    for toe in toes:  # Hair roots from the tips.
        for _ in range(5):
            p = toe.c[int(pick(6, 11))]
            d = unit(at(*(p[:2] - ankle[:2]), 0) + rng.normal(size=3) * [.10, .10, 0])
            q = p + d * pick(.05, .13)
            foot[side].tube([p, (p + q) / 2 + at(0, 0, .008), at(q[0], q[1], .003)], [.006, .004, .001], sides=7, step=.008, wobble=.02)
say("legs")

# --- Head: a burl with a face ----------------------------------------------

HEAD = at(0, .60, 1.055)
NOD = np.radians(-7)  # It looks up a little.
HR = np.array([[1, 0, 0], [0, np.cos(NOD), -np.sin(NOD)], [0, np.sin(NOD), np.cos(NOD)]])
HM = 1.12


def head_local(p):
    return (p - HEAD) @ HR / HM


def head_world(q):
    return HEAD + (np.asarray(q, float) * HM) @ HR.T


def lip(x):
    """How high the mouth is: long, and a little up at its ends."""
    return -.080 + 1.0 * x * x - 9.0 * x ** 4 + .003 * np.sin(x * 40)


def burl(p):
    q = head_local(p)
    m = np.stack([np.abs(q[..., 0]), q[..., 1], q[..., 2]], -1)
    d = egg(m, (0, -.030, .030), (.205, .185, .160))
    d = smin(d, egg(q, (-.105, -.02, .115), (.095, .095, .070)), .05)  # Lopsided knots.
    d = smin(d, egg(q, (.120, -.05, .095), (.080, .090, .065)), .05)
    jaw = egg(m, (0, .028, -.105), (.172, .160, .078))
    jaw = smin(jaw, egg(m, (0, .150, -.112), (.062, .040, .038)), .03)
    d = smin(d, jaw, .018)
    d = smin(d, egg(m, (.128, .085, -.022), (.062, .070, .050)), .030)  # Cheeks.
    d = smax(d, -egg(m, (.079, .190, .030), (.046, .070, .036)), .018)  # Sockets.
    d = smin(d, rod(m, (.014, .150, .098), (.072, .160, .090), .026, .031), .022)  # The brow comes down at its ends.
    d = smin(d, rod(m, (.072, .160, .090), (.156, .092, .036), .031, .022), .018)
    d = smin(d, rod(q, (.002, .130, .052), (0, .196, .004), .029, .039), .024)  # Nose: a round knot.
    d = smin(d, egg(m, (.029, .182, -.002), (.019, .024, .017)), .012)
    above = q[..., 2] - lip(m[..., 0])
    lips = .0165 * np.exp(-(((above - .021) / .0125) ** 2)) + .0200 * np.exp(-(((above + .023) / .0145) ** 2))
    d = d - lips * np.clip(1.25 - (m[..., 0] / .150) ** 2 * 1.2, 0, 1) * np.clip((q[..., 1] - .05) * 20, 0, 1)
    slit = np.abs(above) - .0085 * np.clip(1.15 - (m[..., 0] / .150) ** 2, 0, 1)
    d = smax(d, -np.maximum(np.maximum(slit, m[..., 0] - .152), .055 - q[..., 1]), .006)
    return d * HM


def head_shape(p):
    q = head_local(p)
    near = np.minimum(np.linalg.norm(np.stack([np.abs(q[..., 0]) - .079, q[..., 1] - .16, q[..., 2] - .03], -1), axis=-1),
                      np.linalg.norm(q - [0, .20, -.01], axis=-1))
    near = np.minimum(near, np.where((q[..., 1] > .05) & (np.abs(q[..., 0]) < .15), np.abs(q[..., 2] - lip(q[..., 0])) + .030, 9.))
    calm = np.clip((near - .035) / .07, .15, 1)
    th = np.arctan2(q[..., 0], q[..., 2] + .02)
    flow = np.stack([np.sin(th) * .2, np.cos(th) * .2, q[..., 1] * .28], -1)  # Grain from the back to the face.
    knots = 0.
    for c, r in (((-.125, .075, .115), .050), ((.150, .040, .070), .042), ((.095, .110, -.120), .034), ((-.170, .050, -.055), .036)):
        far = np.linalg.norm(q - c, axis=-1)  # Rings around old knots.
        knots = knots + np.where(far < r, .0045 * np.sin(far * 420), 0) * np.clip((r - far) * 60, 0, 1)
    knot = np.linalg.norm(q - [0, .20, .004], axis=-1)  # The nose is where a branch was.
    knots = knots + .0022 * np.sin(knot * 560) * np.clip((.050 - knot) * 60, 0, 1)
    return burl(p) + calm * (.015 * groove(flow, 17, 3) + .006 * groove(flow + 4, 44, 3) - .018 * (noise(p, 13) - .5)) + knots


def head_flow(p):
    q = head_local(p)
    th = np.arctan2(q[:, 0], q[:, 2] + .02)
    return np.c_[np.sin(th) * .2, np.cos(th) * .2, q[:, 1]]


carve(HEAD - .36, HEAD + .36, .0030, head_shape, head, k=.50, flow=head_flow)
carve(HEAD - .30, HEAD + .30, .006, lambda p: burl(p) + .035, dark)  # What is behind the mouth.
EYE = {s: head_world((s * .079, .148, .030)) for s in (-1, 1)}
for s, p in EYE.items():
    ball(eyes, p, .0315 * HM, 40, .0, 0)
    look = unit(eyes.v[-1] - p) @ unit(at(s * .05, 1, .02))
    eyes.k[-1] = np.arccos(np.clip(look, -1, 1)) / 1.6

    def lid(q, p=p, s=s):
        m = (q - p) @ HR / HM
        x, z = m[..., 0] * s, m[..., 2]
        shell = np.abs(np.linalg.norm(m, axis=-1) - .0365) - .0042
        top, low = .0080 - 5 * x * x - .22 * x, -.0120 + 7 * x * x - .10 * x  # Heavy, and lower at the outside.
        gap = np.maximum(np.maximum(z - top, low - z), -m[..., 1])
        folds = .0016 * np.sin((np.linalg.norm(np.stack([x, z * 1.4], -1), axis=-1)) * 700)
        return smax(shell + folds, -gap, .004) * HM

    carve(p - .055, p + .055, .0019, lid, lids, k=.7, flow=lambda q: np.c_[q[:, 2], q[:, 1], q[:, 0]])

def keep_face(line):
    q = head_local(line)
    x = np.abs(q[:, 0])
    return (q[:, 1] > .075) & (x < .148) & (q[:, 2] < .082) & (q[:, 2] > -.150) | (q[:, 1] > .10) & (x < .13) & (q[:, 2] < .10)


a = rng.uniform(0, TAU, 95)
starts = head_world(np.c_[np.sin(a) * .15, np.full(95, -.16) + rng.random(95) * .10, np.cos(a) * .15 + .02])
forward = lambda p: np.broadcast_to(at(0, 1, .05), p.shape)
roots(head, burl, starts, forward, 17, .024, .62, .005, .024, shed=keep_face)
for _ in range(34):  # What holds the head to the neck.
    a, turn = pick(0, TAU), pick(-.7, .7)
    r = pick(.008, .022)
    line = [at(np.sin(a) * .16, .28, 1.10 + np.cos(a) * .15), at(np.sin(a + turn * .4) * .175, .37, 1.09 + np.cos(a + turn * .4) * .155),
            head_world((np.sin(a + turn) * .165, -.10, .02 + np.cos(a + turn) * .14)), head_world((np.sin(a + turn * 1.3) * .15, .0, .03 + np.cos(a + turn * 1.3) * .13))]
    line[3] = settle(burl, line[3], r * .3, 12)
    body.tube(line, [r, r * 1.1, r, r * .3], sides=13, step=.008, wobble=.03)
for s in (-1, 1):  # Feelers, with which it finds its way in the dark.
    for x, z, out, long, r in ((.088, -.030, .95, .24, .0052), (.112, -.036, 1.25, .32, .0068), (.138, -.048, 1.4, .21, .0050), (.064, -.026, .70, .13, .0036),
                               (.052, -.150, .30, .085, .0045), (.020, -.156, .10, .110, .0052), (.090, -.140, .60, .070, .0038)):
        p = settle(burl, head_world((s * x, .16, z)), 0, 12)
        n = slope(burl, p[None])[0]
        long *= pick(.8, 1.2)
        d = unit(n * .8 + at(s * out, .35, -.10))
        line = [p - n * .012, p + d * long * .25, p + d * long * .52 - at(0, 0, long * .16), p + d * long * .68 - at(0, 0, long * .46),
                p + d * long * .74 - at(-s * .02, 0, long * .78)]
        feelers.tube(line, np.array([1.3, 1, .8, .55, .15]) * r, sides=10, step=.005, wobble=.02)
        for _ in range(3):
            q = spline(line, 12)[int(pick(3, 10))]
            feelers.tube([q, q + rng.normal(size=3) * .02 - at(0, 0, .02), q + rng.normal(size=3) * .03 - at(0, 0, .05)], [r * .4, r * .25, .0006], sides=6, step=.006)
say("head")

# --- Maul ------------------------------------------------------------------

BOULDER = HAFT_TOP + HAFT * .125
LONG = unit(at(.86, .50, .05) - HAFT * (at(.86, .50, .05) @ HAFT))
SHORT = np.cross(HAFT, LONG)


def boulder(p):
    q = p - BOULDER
    q = np.stack([q @ LONG, q @ SHORT, q @ HAFT], -1)
    d = egg(q, (0, 0, 0), (.290, .200, .195))
    for way, far in (((.2, .9, .4), .158), ((-.3, -.85, .45), .150), ((.15, .3, .95), .150), ((-.5, .5, -.7), .165), ((.5, -.4, .75), .172),
                     ((-.55, .25, .8), .168)):  # Broken faces, that a river has rounded.
        d = smax(d, q @ unit(np.array(way)) - far, .030)
    return smax(d, np.abs(q[..., 0] + .15 * q[..., 2]) - .226, .026)  # Worn flat at both ends.


def boulder_shape(p):
    q = p - BOULDER
    ends = np.clip((np.abs(q @ LONG) - .17) * 14, 0, 1)
    chips = .024 * np.clip(noise(p + 3, 19) - .50, 0, 1) * 4 * ends
    return boulder(p) - .022 * (noise(p, 9) - .5) + chips + .003 * noise(p, 60) + .010 * groove(p + 1.7 + noise(p, 9)[..., None] * .05, 5, 22)


carve(BOULDER - .30, BOULDER + .30, .0030, boulder_shape, stone, k=lambda p: np.clip((np.abs((p - BOULDER) @ LONG) - .186) * 22, 0, 1))
t = np.linspace(0, 1, 9)
line = HAFT_LOW + (HAFT_TOP - HAFT_LOW) * t[:, None] + rng.normal(size=(9, 3)) * .010 * np.where((t > .4) & (t < .75), .15, 1)[:, None]
haft.tube(line, [.020, .040, .038, .035, .034, .034, .036, .042, .055], sides=26, step=.006, ridge=.22, wobble=.012)
for n in range(5):  # Roots wound around it, but not where the hand is.
    lo, hi = ((0, .40), (0, .36), (.76, 1.), (.72, 1.), (.02, .30))[n]
    u = np.linspace(lo, hi, 16)
    turn = pick(0, TAU) + u * pick(9, 17) * rng.choice([-1, 1])
    line = HAFT_LOW + (HAFT_TOP - HAFT_LOW) * u[:, None] + (X * np.cos(turn)[:, None] + Y * np.sin(turn)[:, None]) * .040
    haft.tube(line, np.array([.4, 1, .9, 1.1, .8, .5]) * pick(.009, .016), sides=12, step=.007, wobble=.01)
for a in np.linspace(0, TAU, 6, False):
    d = X * np.cos(a) + Y * np.sin(a)
    haft.tube([HAFT_LOW + HAFT * .08 + d * .02, HAFT_LOW + HAFT * .03 + d * .035, HAFT_LOW - HAFT * .015 + d * pick(.03, .06)], [.012, .010, .002], sides=9, step=.006)
a = np.linspace(0, TAU, 15, False) + rng.normal(size=15) * .14
under = BOULDER - HAFT * .19 + (X * np.cos(a)[:, None] + Y * np.sin(a)[:, None]) * .045
thick = np.where(np.arange(15) % 3 == 0, 1.6, 1) * rng.uniform(.012, .020, 15)
spin = rng.normal(size=15) * .95


def over(p):
    """Out from the haft, up the sides, and in again over the top."""
    q = p - BOULDER
    h = (q @ HAFT)[:, None]
    flat = unit(q - h * HAFT)
    return unit(flat * np.where(h < -.03, 1., -1.) * np.clip(np.abs(h + .03) * 9, 0, 1) + HAFT * .8)


for line, r, foot_ in zip(crawl(boulder, under, over, 30, .021, .40, thick * .50, spin), thick, under):
    line = np.vstack([foot_ - HAFT * .05 - (foot_ - BOULDER - HAFT * ((foot_ - BOULDER) @ HAFT)) * .3, line[1 : int(pick(17, 31))]])
    stone_roots.tube(line, np.array([1.2, 1.3, 1.1, 1, .85, .6, .15]) * r, sides=17, step=.006, wobble=.010, k=pick(.3, .9))
turn = np.linspace(0, 6.3 * TAU, 120)
rope(haft_cord, HAFT_TOP - HAFT * np.linspace(.13, .035, 120)[:, None] + (X * np.cos(turn)[:, None] + Y * np.sin(turn)[:, None]) * .054, .0085)
say("maul")

# --- Load ------------------------------------------------------------------

LOW, HIGH = at(.59, -.32, 1.690), at(-1.00, -.40, 2.000)
ALONG = unit(HIGH - LOW)
OVER = unit(at(0, 0, 1) - ALONG * ALONG[2])
BEHIND = np.cross(ALONG, OVER)
crowns = []


def twig(part, p, way, long, r, depth, leafy=1., bend=.18):
    """A branch with branches of its own. Keeps where leaves can be, and how many still hang there."""
    way = unit(way)
    push = rng.normal(size=(3, 3)) * bend * long
    line = [p, p + way * long * .35 + push[0] * .5, p + way * long * .70 + push[1], p + way * long + push[2] + at(0, 0, .10 * long)]
    c = part.tube(line, [r, r * .82, r * .6, r * .28], sides=max(6, int(5 + r * 420)), step=.010 + r * .3, ridge=.12, wobble=.010, k=depth / 3)
    n = max(3, int(long / .055))
    for i in np.linspace(len(c) * (.25 if depth else .45), len(c) - 1, n).astype(int):
        t = unit(c[min(i + 1, len(c) - 1)] - c[max(i - 1, 0)])
        crowns.append((c[i], t, leafy))
        if depth < 2 and rng.random() < (.62, .40)[depth]:
            side = unit(np.cross(t, rng.normal(size=3)))
            twig(part, c[i], t * .75 + side * pick(.5, .9), long * pick(.30, .58), r * .50, depth + 1, leafy * pick(.5, 1.3), bend)


spots = [(0, 0)] + [(np.cos(a) * .070, np.sin(a) * .070) for a in np.linspace(.3, TAU + .3, 6, False)] + [
    (np.cos(a) * .125, np.sin(a) * .115) for a in np.linspace(0, TAU, 9, False) if np.sin(a) > -.75]
for n, (u, w) in enumerate(spots):
    off = OVER * (w + pick(-.012, .012)) + BEHIND * (u + pick(-.012, .012))
    skew = OVER * pick(-.07, .07) + BEHIND * pick(-.07, .07)
    tree = n % 2 == 0
    r = pick(.024, .038) if tree else pick(.016, .034)
    start, end = LOW + ALONG * pick(-.10, .08) + off - skew * .5, LOW + ALONG * (pick(.86, 1.55) if tree else pick(.74, 1.40)) + off + skew
    line = np.linspace(0, 1, 6)[:, None] * (end - start) + start + rng.normal(size=(6, 3)) * .012 - OVER * (.05 * (2 * np.linspace(0, 1, 6) - 1) ** 2)[:, None]
    part = saplings if tree else branches
    part.tube(line, np.array([1.12, 1, .92, .84, .74, .62]) * r, sides=16, step=.012, ridge=.10, wobble=.02, k=pick(0, .3))
    for m in range(3 if tree else 2):  # The crown: some of it reaches far out, and some is bare by now.
        far = pick(.20, .44) if m else pick(.42, .74)
        turn = pick(-.45, np.pi + .45)
        way = unit(ALONG * pick(.9, 1.6) + (OVER * np.sin(turn) * .55 + BEHIND * np.cos(turn)) * pick(.25, .95))
        twig(part, end - ALONG * pick(.0, .34), way, far, r * .50, 0, rng.choice([.05, .45, .8, 1.1], p=[.20, .25, .30, .25]), .15)
    if n % 3 == 1:  # A shoot from the middle.
        twig(part, line[rng.integers(2, 4)], OVER + ALONG * pick(.2, .9) + BEHIND * pick(-.5, .5), pick(.16, .30), r * .30, 1, .7)
    for _ in range(2):  # Knots, where twigs were.
        p = line[rng.integers(1, 5)]
        d = unit(OVER * pick(-.3, 1) + BEHIND * pick(-1, 1))
        part.tube([p, p + d * r * 1.7], [r * .5, r * .36], sides=10, step=.006)
    if tree:  # Roots in a ball of soil.
        c, big = start - ALONG * .055, r * 2.5 + pick(.0, .016)
        ball(root_balls, c, big, 34, .75, .3, (1.15, 1, 1))
        for _ in range(26):
            d = unit(rng.normal(size=3) - ALONG * .7)
            q = c + d * big * .92
            side = unit(np.cross(d, rng.normal(size=3)))
            saplings.tube([c + d * big * .5, q + side * .012, q + side * big * .8 - ALONG * .02, q + side * big * 1.1 + d * .03 - at(0, 0, pick(.01, .08))],
                          np.array([1, .9, .6, .12]) * pick(.003, .0085), sides=7, step=.008, wobble=.03)
    else:  # Cut, with its rings in sight.
        lathe(cuts, start - ALONG * .004, -ALONG + rng.normal(size=3) * .15, [(-.02, r * 1.0), (.0, r * 1.02), (.003, r * .97), (.004, r * .7), (.004, r * .4), (.004, .001)], 28,
              k=[1, 1, .97, .7, .4, 0])

p, way = np.array([c for c, _, _ in crowns]), np.array([t for _, t, _ in crowns])
leafy = np.array([many for _, _, many in crowns])
many = 3
p, way, leafy = np.repeat(p, many, 0), np.repeat(way, many, 0), np.repeat(leafy, many)
left = rng.random(len(p)) < leafy * np.clip(.25 + 1.5 * noise(p, 7), 0, 1)
p, way = p[left], way[left]
side = unit(np.cross(way, rng.normal(size=p.shape)))
out = unit(way * .45 + side + at(0, 0, .12))
long = rng.uniform(.050, .104, len(p))
turned = np.clip(.42 + (noise(p, 4) - .5) * 1.45 + (rng.random(len(p)) - .5) * .40, 0, 1)  # From green to russet.
leaves(load_leaves, p + side * .004, out, unit(at(0, 0, 1) + rng.normal(size=p.shape) * .45), long, .62 + 0 * long, turned, curl=.38, teeth=.05)

for s, turns in ((.36, 3.2), (1.16, 3.6)):  # Bark rope around it all.
    th = np.linspace(0, turns * TAU, int(turns * 18))
    line = LOW + ALONG * (s + (np.linspace(-.5, .5, len(th)) * .036 * turns + .006 * np.sin(th * 2.3)))[:, None] + (
        BEHIND * np.cos(th)[:, None] * .158 + OVER * np.sin(th)[:, None] * .152)
    rope(load_rope, line, .0145)
    knot = LOW + ALONG * s + BEHIND * -.150 + OVER * .06
    ball(load_rope, knot, .032, 20, .5, .5)
    for _ in range(2):
        rope(load_rope, [knot, knot + at(pick(-.04, .04), .06, -.05), knot + at(pick(-.06, .06), .07, -.18), knot + at(pick(-.08, .08), .06, -.27)], .009)
as_after("load")
say("load")

# --- Straps, belt and what hangs from them ---------------------------------

for s in (-1, 1):
    line = np.array([(s * .30, -.40, 1.66), (s * .27, -.10, 1.70), (s * .29, .16, 1.46), (s * .30, .38, 1.14), (s * .33, .30, .86), (s * .36, .02, .80),
                     (s * .32, -.36, .94), (s * .27, -.58, 1.22), (s * .28, -.54, 1.50)])
    line = settle(trunk, spline(line, 44), .030, 8)
    ends = [LOW + ALONG * (.66 - s * .36 + e) + OVER * -.12 for e in (.02, -.02)]
    rope(straps, np.vstack([ends[0] + at(0, .10, 0), line[2:-2], ends[1] - at(0, .10, 0)]), .0165)
th = np.linspace(0, TAU + .25, 60)
belt = settle(trunk, np.c_[np.sin(th) * .36, np.cos(th) * .30 - .04, .715 + .025 * np.sin(th * 2 + 1) + .012 * th / TAU], .030, 8)
rope(straps, belt, .0150)
rope(straps, belt[::-1] + at(0, 0, .028), .0110)
POUCH = at(-.205, .335, .590)


def basket(p):
    q = p - POUCH
    d = egg(q, (0, 0, -.01), (.105, .082, .115))
    return smax(d, q[..., 2] - .060, .010)


def weave(p):
    q = p - POUCH
    th = np.arctan2(q[..., 0], q[..., 1])
    u, w = th * 11 / np.pi * 2, q[..., 2] / .0135
    odd = np.where(np.floor(u) % 2 == np.floor(w) % 2, 1., -1.)
    bump = np.abs(np.sin(np.pi * u)) ** .6 * (.55 + .45 * odd) + .5 * np.abs(np.sin(np.pi * w)) ** .7 * (.5 - .5 * odd)
    inside = egg(q, (0, 0, .0), (.092, .070, .105))
    return smax(basket(p) - .0055 * bump, -np.maximum(inside, -.02 - q[..., 2]), .004)


carve(POUCH - .15, POUCH + .15, .0017, weave, pouch, k=lambda p: noise(p * [1, 1, 4], 26), flow=lambda p: np.c_[p[:, 2], p[:, 1], p[:, 0]])
th = np.linspace(0, TAU, 40)
rope(pouch, POUCH + np.c_[np.sin(th) * .098, np.cos(th) * .076, np.full(40, .062)], .0085)
for x in (-.07, .07):
    rope(pouch, [POUCH + at(x, .02, .06), POUCH + at(x * .8, -.03, .12), POUCH + at(x * .7, -.075, .165)], .0070)
for _ in range(24):
    a, r = pick(0, TAU), np.sqrt(rng.random())
    acorn(POUCH + at(np.sin(a) * r * .066, np.cos(a) * r * .048, .080 - .030 * r + pick(-.012, .010)), rng.normal(size=3) + at(0, 0, .6), pick(.0135, .0175))
for _ in range(130):
    a, r = pick(0, TAU), np.sqrt(rng.random())
    ball(nuts, POUCH + at(np.sin(a) * r * .078, np.cos(a) * r * .058, .074 - .022 * r + pick(-.010, .006)), pick(.004, .007), 6, .3, pick(0, 1), (1.4, 1, 1))
COIL = at(.235, .325, .575)  # Cord for binding.
for n in range(9):
    th = np.linspace(0, TAU, 26) + pick(0, 6)
    tall, wide = pick(.105, .135), pick(.055, .078)
    rope(coil, COIL + np.c_[np.sin(th) * wide + pick(-.008, .008), pick(-.022, .026) + .006 * np.sin(th * 3), np.cos(th) * tall - .03], .0058)
th = np.linspace(0, 4 * TAU, 60)
rope(coil, COIL + np.c_[np.sin(th) * .030, np.cos(th) * .038, .070 + np.linspace(-.016, .016, 60)], .0062)
for n in range(4):  # Bone needles, stuck through the strap.
    p = settle(trunk, at(.285 + .010 * n, .33, 1.20 - .040 * n), .040, 8)
    d = unit(at(-.93, .30, pick(-.10, .30)))
    tail = p - d * .085
    needles.tube([tail - d * .030, tail - d * .012, p, p + d * .10, p + d * .135], [.0035, .0085, .0062, .0040, .0006], sides=12, step=.004, ridge=.06,
                 wide=((0, .3, 1), 1.3))
    ball(dark, tail - d * .010 + at(0, .0045, 0), .0040, 8, 0, 0, (1.8, 1, 1))
    if n in (0, 2):
        coil.tube([tail - d * .012, tail + at(.03, .03, -.04), tail + at(.01, .03, -.12), tail + at(.03, .02, -.19)], [.0018, .0018], sides=6, step=.006, ridge=0)
say("gear")

# --- What lives on it ------------------------------------------------------

for p, r in (((-.44, -.36, 1.36), .100), ((-.47, -.27, 1.25), .078), ((-.43, -.42, 1.20), .062), ((.42, -.44, 1.22), .085), ((.46, -.36, 1.10), .066),
             ((.10, -.62, 1.02), .090), ((.20, -.58, .92), .064), ((.02, -.62, .90), .050), ((-.40, .02, .98), .050)):
    p = settle(trunk, at(*p), -.010, 10)
    shelf(body_fungus, p, slope(trunk, p[None])[0], r * 1.35)
for side, p, r in (("Left", (-.66, -.10, 1.24), .070), ("Left", (-.72, -.12, 1.14), .052)):
    shelf(body_fungus, at(*p), at(-.6, -1, 0), r)
for q, r in (((-.205, -.02, .055), .062), ((-.195, .03, .005), .046), ((.212, -.03, .035), .054), ((.150, -.02, .150), .040)):
    p = settle(burl, head_world(q), -.008, 12)
    shelf(head_fungus, p, slope(burl, p[None])[0], r)


def plant(part, stem, p, way, long, pairs, size, k):
    """A seedling: a stem with leaves in pairs."""
    way = unit(np.array(way, float))
    line = [p - way * .02, p + way * long * .5 + rng.normal(size=3) * .01, p + way * long]
    c = stem.tube(line, [.0045, .0036, .0020], sides=8, step=.006, ridge=.1)
    for i in np.linspace(len(c) * .55, len(c) - 1, pairs).astype(int):
        side = unit(np.cross(way, rng.normal(size=3)))
        d = np.stack([side, -side]) + way * .5
        leaves(part, np.stack([c[i]] * 2), d, np.broadcast_to(way, (2, 3)) + 0., np.full(2, size), np.full(2, .58), np.full(2, k), teeth=.14)


top = settle(burl, head_world((.035, -.01, .19)), 0, 12)
plant(seedling, head, top, (.18, .10, 1), .15, 2, .085, .72)
plant(seedling, head, settle(burl, head_world((-.06, -.03, .19)), 0, 12), (-.35, 0, 1), .07, 1, .050, .85)


def fern(p, way, long):
    way = unit(np.array(way, float))
    t = np.linspace(0, 1, 26)[:, None]
    line = p + way * long * t + at(0, 0, 1) * long * (.55 * t - .95 * t * t)
    ferns.tube(line[::4], [.0036, .0030, .0010], sides=6, step=.01, ridge=0, k=.2)
    side = unit(np.cross(way, [0, 0, 1.]))
    ahead = unit(np.gradient(line, axis=0))
    size = long * .36 * np.sin(np.pi * np.clip(t[:, 0] * .93 + .10, 0, 1)) ** .8
    for s in (-1, 1):
        leaves(ferns, line[2:], side * s + ahead[2:] * .55, np.broadcast_to(at(0, 0, 1.), (24, 3)), size[2:], np.full(24, .19), np.full(24, pick(.2, .6)), teeth=.30)


for p in ((-.30, -.52, 1.42), (.31, -.50, 1.40), (.02, -.63, 1.30), (-.36, .16, 1.40), (.12, .12, 1.52)):
    p = settle(trunk, at(*p), 0, 10)
    n = slope(trunk, p[None])[0]
    for a in np.linspace(0, TAU, 8, False) + rng.normal(size=8) * .25:
        fern(p, n * .6 + at(np.sin(a), np.cos(a), .45), pick(.17, .30))
for on, p, r in ((trunk, (.36, .26, 1.30), .030), (trunk, (-.24, -.58, 1.12), .034), (trunk, (.33, -.52, .98), .024)):
    n = slope(on, at(*p)[None])[0]
    snail(settle(on, at(*p), .012, 10), n + rng.normal(size=3) * .4, r)
p = settle(boulder, BOULDER + HAFT * .2 + LONG * .08, .006, 10)
snail(p, slope(boulder, p[None])[0], .021)
for on, p, way, r in ((trunk, (-.30, .30, 1.22), (.4, -.2, 1), .0165), (trunk, (.10, -.60, 1.16), (1, 0, .6), .020), (trunk, (.17, -.62, 1.13), (.3, 0, 1), .014),
                      (burl, tuple(head_world((.135, .03, .15))), (-.6, .7, .4), .0125)):
    p = settle(on, at(*p), .020 if on is trunk else .010, 10)
    beetle(p, way, slope(on, p[None])[0], r)
say("life")

# --- Moss and lichen -------------------------------------------------------


def skin(part):
    """The points of a part, and which way is out at each."""
    v, f = np.vstack(part.v), np.vstack(part.f)
    n = np.zeros_like(v)
    side = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for c in range(4):
        np.add.at(n, f[:, c], side)
    return v, unit(n)


def cushion(p):
    """How deep the moss on its back is."""
    up = np.clip((p[..., 2] - 1.18) * 2.4, 0, 1) * np.clip(1.25 - np.abs(p[..., 0]) * 1.1, 0, 1) * np.clip((.42 - p[..., 1]) * 4, 0, 1)
    return up * np.clip((noise(p, 5.5) - .30) * 3.4, 0, 1)


def moss_shape(p):
    c = cushion(p)
    return trunk(p) - (.066 * c - .024) - .030 * c * (noise(p, 15) - .5) - .012 * c * (noise(p, 42) - .5)


carve((-.80, -.80, 1.05), (.80, .55, 1.86), .0062, moss_shape, moss["Body"], k=lambda p: .10 + .25 * noise(p, 14))
v, n = skin(moss["Body"])
grow(moss["Body"], v, n, lambda p: np.clip(cushion(p) * 3, 0, 1), 58_000, -.35, .009, .022, .0029, .9)
grow(moss["Body"], v, n, lambda p: np.clip(cushion(p) * 3, 0, 1), 4_500, .2, .028, .060, .0021, .45)
FACE = head_world((0, .16, -.02))


def patchy(p):
    clear = (np.linalg.norm(p - FACE, axis=1) < .20) | (np.linalg.norm(p - GRIP, axis=1) < .32) | (np.linalg.norm(p - palm, axis=1) < .42)
    clear |= (p[:, 2] < .13) & (p[:, 1] > .02)
    return np.clip((noise(p, 5) - .53) * 9, 0, 1) * ~clear


for part, name, count in ((body, "Body", 26_000), (arm["Right"], "ArmRight", 17_000), (arm["Left"], "ArmLeft", 17_000), (leg["Right"], "Legs", 5_000),
                          (leg["Left"], "Legs", 5_000), (foot["Right"], "Legs", 1_500), (foot["Left"], "Legs", 1_500), (head, "Head", 6_000),
                          (saplings, "Load", 7_500), (branches, "Load", 5_500), (root_balls, "Load", 8_000), (stone_roots, "Load", 0)):
    if count:
        v, n = skin(part)
        grow(moss[name], v, n, patchy, count, .12, .007, .017, .0023, .9)
for part, count in ((body, 170), (arm["Right"], 70), (arm["Left"], 70), (leg["Right"], 40), (leg["Left"], 40), (head, 46)):  # Rootlets.
    v, n = skin(part)
    for i in rng.integers(len(v), size=count):
        p, d = v[i], n[i]
        if np.linalg.norm(p - FACE) < .19 or min(np.linalg.norm(p - GRIP), np.linalg.norm(p - palm)) < .25 or p[2] < .06:
            continue
        size = pick(.025, .10)
        b = unit(np.cross(d, rng.normal(size=3)))
        part.tube([p, p + d * size * .3, p + (d * .5 + b * .4) * size, p + (d * .4 + b * .9 - at(0, 0, .5)) * size], [.0045, .0038, .0024, .0006], sides=6, step=.012)
for part, name, count, low, high in ((body, "Body", 60, .05, .17), (arm["Right"], "ArmRight", 34, .06, .20), (arm["Left"], "ArmLeft", 34, .06, .20),
                                     (saplings, "Load", 46, .06, .22), (branches, "Load", 40, .06, .22)):
    v, n = skin(part)
    under = v[(n[:, 2] < -.3) & (np.linalg.norm(v - FACE, axis=1) > .25) & (np.linalg.norm(v - GRIP, axis=1) > .28) & (np.linalg.norm(v - palm, axis=1) > .36) & (v[:, 2] > .7)]
    for i in rng.integers(len(under), size=count):
        tuft(lichen[name], under[i], 9, low, high, .010, .0018)
say("moss")

# --- Materials -------------------------------------------------------------


def bark():
    """The Court's bark, where `k` makes some roots paler and greyer than others."""
    s = Shader.__new__(Shader)
    s.m = court.bark([])
    s.t = s.m.node_tree
    s.p = s.t.nodes["Principled BSDF"]
    wood = s.p.inputs["Base Color"].links[0].from_socket
    tone = s.ramp(s.attr("k"), (0., (.80, .74, .68)), (.45, (1.50, 1.40, 1.28)), (1., (2.7, 2.5, 2.25)))
    s.set(Base_Color=s.mix(1., wood, tone, "MULTIPLY"))
    return s.m


def young_bark():
    """Smooth and pale, with marks across it, as on a hazel."""
    s = Shader("YoungBark")
    flow = s.attr("flow")
    marks = s.noise(flow, 60, 4, (1, 1, 5.), .5)
    broad = s.noise(flow, 9, 4, (1, 1, .5))
    c = s.ramp(broad, (.32, (.130, .092, .056)), (.52, (.215, .165, .108)), (.70, (.300, .262, .195)))
    c = s.mix(s.ramp(marks, (.60, 0.), (.68, .8)), c, (.400, .360, .280))
    c = s.mix(s.ramp(s.cavity(.03), (.2, .9), (.8, 0.)), c, (.020, .014, .008))
    s.set(Base_Color=c, Roughness=.62)
    s.bump(marks, .004)
    return s.m


def leaf(name, *stops):
    """Lets light through, with veins."""
    s = Shader(name)
    flow = s.attr("flow")
    x, y, _ = s.node("SeparateXYZ", {0: flow}).outputs
    side = s.math("ABSOLUTE", x)
    vein = s.math("ABSOLUTE", s.math("SINE", s.math("MULTIPLY", s.math("SUBTRACT", y, s.math("MULTIPLY", side, .16)), 30)))
    rib = s.math("MAXIMUM", s.ramp(vein, (.0, .55), (.22, 0.)), s.ramp(side, (.03, .9), (.10, 0.)))
    c = s.ramp(s.attr("k"), *stops)
    c = s.mix(rib, c, s.mix(.45, c, (.62, .66, .30)))
    s.set(Base_Color=c, Roughness=.46)
    s.bump(rib, .0008)
    through = s.t.nodes.new("ShaderNodeBsdfTranslucent")
    s.put(through.inputs[0], c)
    both = s.t.nodes.new("ShaderNodeMixShader")
    both.inputs[0].default_value = .38
    s.t.links.new(s.p.outputs[0], both.inputs[1])
    s.t.links.new(through.outputs[0], both.inputs[2])
    s.t.links.new(both.outputs[0], s.t.nodes["Material Output"].inputs[0])
    return s.m


def granite():
    s = Shader("Granite")
    pos = s.geometry("Position")
    fine, broad = s.noise(pos, 210, 3), s.noise(pos, 11, 7)
    c = s.ramp(fine, (.36, (.050, .053, .055)), (.50, (.135, .138, .135)), (.64, (.290, .288, .272)))
    c = s.mix(s.ramp(broad, (.40, .55), (.60, 0.)), c, (.062, .064, .058))
    spots = s.math("MULTIPLY", s.ramp(s.noise(pos, 24, 5), (.60, 0.), (.64, .9)), s.math("SUBTRACT", 1, s.attr("k")))
    c = s.mix(spots, c, (.330, .350, .210))  # Lichen, but not where it strikes.
    worn = s.math("MULTIPLY", s.attr("k"), s.ramp(s.noise(pos, 46, 5), (.40, .25), (.56, .85)))
    c = s.mix(worn, c, (.430, .418, .385))
    c = s.mix(s.ramp(s.cavity(.03), (.2, .8), (.75, 0.)), c, (.030, .030, .022))
    s.set(Base_Color=c, Roughness=.80)
    s.bump(s.math("ADD", fine, broad), .004)
    return s.m


def amber():
    """Eyes: a dark middle, and a fire that dies down outwards."""
    s = Shader("Eyes")
    k = s.math("ADD", s.attr("k"), s.math("MULTIPLY", s.math("SUBTRACT", s.noise(s.geometry("Position"), 170, 4), .5), .10))
    s.set(Base_Color=(.020, .008, .003, 1), Roughness=.12, Coat_Weight=1.,
          Emission_Color=s.ramp(k, (.09, (.020, .002, .0)), (.14, (1., .36, .030)), (.27, (1., .17, .008)), (.37, (.22, .012, .0)), (.52, (.010, .001, .0))),
          Emission_Strength=1.15)
    return s.m


def claw_horn():
    """Dark at the root and pale where digging has worn it, with a dull shine."""
    s = Shader("ClawHorn")
    flow, k = s.attr("flow"), s.attr("k")
    streak, fine = s.noise(flow, 70, 5, (1, 1, .05), .55), s.noise(flow, 260, 4, (1, 1, .10))
    dark_, pale = s.ramp(streak, (.32, (.022, .015, .011)), (.68, (.085, .056, .036))), s.ramp(streak, (.32, (.300, .225, .140)), (.68, (.520, .430, .300)))
    wear = s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", streak, .5), .55))
    c = s.mix(s.ramp(wear, (.30, 0.), (.62, .55), (.92, 1.)), dark_, pale)
    c = s.mix(s.ramp(s.cavity(.012), (.3, .8), (.85, 0.)), c, (.020, .012, .008))
    s.set(Base_Color=c, Roughness=s.ramp(fine, (.35, .30), (.65, .50)), Subsurface_Weight=.08, Subsurface_Radius=(.012, .007, .004), Subsurface_Scale=.4)
    s.bump(s.math("ADD", streak, s.math("MULTIPLY", fine, .4)), .0022)
    return s.m


def bast():
    s = Shader("Bast")
    fibre = s.noise(s.attr("flow"), 330, 5, (1, 1, .07), .6)
    c = s.ramp(fibre, (.30, (.120, .066, .030)), (.52, (.330, .215, .110)), (.72, (.540, .400, .235)))
    c = s.mix(s.ramp(s.cavity(.02), (.15, 1.), (.75, 0.)), c, (.022, .012, .006))
    s.set(Base_Color=c, Roughness=.85)
    s.bump(fibre, .003)
    return s.m


def bracket():
    s = Shader("Fungus")
    k = s.attr("k")
    wave = s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", s.noise(s.geometry("Position"), 40, 4), .5), .10))
    c = s.ramp(wave, (.05, (.090, .040, .018)), (.22, (.300, .125, .040)), (.34, (.130, .055, .022)), (.48, (.430, .200, .065)), (.58, (.200, .085, .030)),
               (.70, (.600, .340, .130)), (.80, (.800, .660, .440)), (.92, (.720, .620, .450)))
    s.set(Base_Color=c, Roughness=.55, Subsurface_Weight=.15, Subsurface_Radius=(.012, .007, .003), Subsurface_Scale=.5)
    s.bump(s.noise(s.geometry("Position"), 160, 4), .0015)
    return s.m


def rings():
    s = Shader("Cut")
    k = s.math("ADD", s.attr("k"), s.math("MULTIPLY", s.noise(s.geometry("Position"), 60, 3), .10))
    ring = s.math("ABSOLUTE", s.math("SINE", s.math("MULTIPLY", k, 30)))
    c = s.mix(s.ramp(ring, (.10, 1.), (.55, 0.)), (.640, .480, .270), (.330, .195, .085))
    c = s.mix(s.ramp(k, (1.0, 0.), (1.02, 1.)), c, (.060, .040, .025))
    s.set(Base_Color=c, Roughness=.7)
    return s.m


def shiny(name, *stops, rough=.3, metallic=0.):
    s = Shader(name)
    s.set(Base_Color=s.ramp(s.math("ADD", s.math("MULTIPLY", s.attr("k"), .5), s.math("MULTIPLY", s.noise(s.geometry("Position"), 70, 4), .5)), *stops),
          Roughness=rough, Metallic=metallic)
    return s.m


def earth():
    s = Shader("Soil")
    n = s.noise(s.geometry("Position"), 120, 7)
    s.set(Base_Color=s.ramp(n, (.35, (.014, .008, .005)), (.65, (.085, .052, .030))), Roughness=.95)
    s.bump(n, .006)
    return s.m


for name in list(bpy.data.objects.keys()):
    bpy.data.objects.remove(bpy.data.objects[name])
moss_ = court.leafy("Moss", (.014, .030, .005), (.050, .080, .011), (.140, .165, .026), .15)
lichen_ = court.leafy("Lichen", (.055, .070, .034), (.120, .140, .070), (.230, .240, .140), .1)
autumn = leaf("Autumn", (.12, (.120, .150, .022)), (.25, (.390, .270, .040)), (.46, (.440, .225, .032)), (.68, (.330, .115, .025)), (.90, (.160, .045, .020)))
green = leaf("Leaves", (.10, (.055, .120, .012)), (.42, (.130, .235, .022)), (.70, (.270, .360, .040)), (.95, (.420, .300, .060)))
for parts, material in [
    ([body, head, lids, feelers, haft, stone_roots, *arm.values(), *hand.values(), *leg.values(), *foot.values()], bark()),
    ([*claws.values()], claw_horn()), ([*soil.values(), root_balls], earth()), ([stone], granite()), ([saplings, branches], young_bark()),
    ([load_leaves], autumn), ([seedling], green), ([ferns], leaf("Fern", (.10, (.030, .080, .010)), (.60, (.085, .170, .020)))),
    ([straps, load_rope, haft_cord, coil, pouch], bast()), ([body_fungus, head_fungus], bracket()), ([cuts], rings()), ([needles], court.old_bone()),
    ([nuts], shiny("Nuts", (.2, (.120, .050, .016)), (.5, (.300, .150, .045)), (.8, (.420, .290, .090)))),
    ([caps], court.plain("NutCaps", (.150, .095, .050), .85)),
    ([snails], shiny("Snails", (.3, (.200, .100, .045)), (.5, (.560, .390, .210)), (.7, (.720, .610, .420)), rough=.28)),
    ([beetles], shiny("Beetles", (.3, (.020, .120, .085)), (.6, (.060, .230, .110)), (.8, (.240, .200, .040)), rough=.18, metallic=.8)),
    ([dark], court.plain("Dark", (.004, .0025, .002), .95)),
    ([*moss.values()], moss_), ([*lichen.values()], lichen_), ([eyes], amber()),
]:
    for part in parts:
        if part.count:
            part.build(material)
say(f"{sum(len(ob.data.polygons) for ob in bpy.data.objects):,} faces in all")

if "--" in sys.argv:
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1], compress=True)
    say("saved")
