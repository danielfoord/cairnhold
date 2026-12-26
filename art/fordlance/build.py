"""Builds the high-detail Fordlance and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend

Metres. Horse and rider look along +Y, which glTF export turns into Bevy's forward, -Z.
Everything here is generated: no outside assets.
"""

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import horse as H  # noqa: E402
from kit import (TAU, Part, Shader, carve, egg, noise, rng, rod, say, settle, slope,  # noqa: E402
                 smax, smin, spline, unit)

# One object for each thing that moves, or can be left out: derive.py goes by the names.
coat, hoof, eyes = Part("Coat"), Part("Hooves"), Part("Eyes")
mane, tail, fetlocks = Part("Mane"), Part("Tail"), Part("Fetlocks")
cloth, cloak, pennon = Part("Cloth"), Part("Cloak"), Part("Pennon")
face_plate, face_brass, bridle, reins = (Part("FacePlate"), Part("FaceBrass"), Part("Bridle"),
                                         Part("Reins"))
barding, trim = Part("Barding"), Part("BardingTrim")
saddle, saddle_brass = Part("Saddle"), Part("SaddleBrass")
plate, brass, mail, dark, straps = Part("Plate"), Part("Brass"), Part("Mail"), Part("Dark"), Part("Straps")
plumes, crest = Part("Plumes"), Part("Crest")
wood, grip, guard, lance_brass = Part("Lance"), Part("Grip"), Part("Guard"), Part("LanceBrass")
blade, river_blade = Part("Blade"), Part("RiverBlade")
field, shield_brass = Part("Shield"), Part("ShieldBrass")


def pick(low, high):
    return rng.uniform(low, high)


# --- Ways to make things ---------------------------------------------------

def chain(points, radii, k, **how):
    """Mail around a limb. `k` is how many rings go round."""
    mail.tubes = 0  # The material needs the angle, so don't shift the pattern.
    mail.tube(points, radii, ridge=0, step=.006, k=k, **how)


def quads(rows, columns, around=False):
    i = np.arange(rows - 1)[:, None] * columns
    j = np.arange(columns if around else columns - 1)[None]
    j2 = (j + 1) % columns
    return np.stack([i + j, i + j2, i + columns + j2, i + columns + j], -1).reshape(-1, 4)


def sheet(part, p, flow, thick=.004, k=0.0):
    """Cloth with two sides from a grid of points."""
    rows, columns = p.shape[:2]
    n = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    v = np.concatenate([(p + n * thick / 2).reshape(-1, 3), (p - n * thick / 2).reshape(-1, 3)])
    f, half = quads(rows, columns), rows * columns
    grid = np.arange(half).reshape(rows, columns)
    edge = np.concatenate([grid[0], grid[1:, -1], grid[-1, -2::-1], grid[-2:0:-1, 0]])
    e2 = np.roll(edge, -1)
    k = np.broadcast_to(k, p.shape[:2]).reshape(-1)
    part.add(v, np.concatenate([f[:, ::-1], f + half, np.stack([edge, e2, e2 + half, edge + half], 1)]),
             np.tile(flow.reshape(-1, 3), (2, 1)), np.tile(k, 2))


def frame(axis):
    axis = unit(np.asarray(axis, float))
    a = unit(np.cross(axis, [0, 0, 1.0] if abs(axis[2]) < .9 else [0, 1.0, 0]))
    return a, np.cross(axis, a), axis


def lathe(part, at, axis, profile, sides=64, k=0.0, wave=None):
    """Turns a profile of (along, radius) around an axis."""
    a, b, c = frame(axis)
    s, r = np.array(profile, float).T
    th = np.linspace(0, TAU, sides, endpoint=False)
    rr = r[:, None] * (1 + (wave(th)[None] if wave else 0 * th[None]))
    v = (np.array(at) + c * s[:, None, None] + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None])
         * rr[..., None])
    flow = np.stack(np.broadcast_arrays(np.cos(th)[None] * r[:, None], np.sin(th)[None] * r[:, None],
                                        s[:, None]), -1)
    part.add(v.reshape(-1, 3), quads(len(s), sides, True), flow.reshape(-1, 3), k)


def ball(part, at, r, k=0.0, sides=12):
    s = np.cos(np.linspace(np.pi, 0, sides // 2 + 2)) * r
    lathe(part, at, [0, 0, 1.0], np.c_[s, np.sqrt(np.maximum(r * r - s * s, 1e-9))], sides, k)


def lames(s, pitch, lift):
    """Overlapping plates: how far out the surface is at `s` metres along them."""
    u = s / pitch
    u = u - np.floor(u)
    return lift * u - .5 * lift * np.exp(-((1 - u) / .05) ** 2)


def rivets(part, surface, region, low, high, inset=.020, gap=.055, off=.004, r=.0062):
    """Along the edge of a plate."""
    p = rng.uniform(low, high, (30_000, 3))
    p = p[(np.abs(surface(p)) < .06) & (np.abs(region(p) + inset) < .03)]
    for _ in range(5):
        p = settle(surface, p, off, 2)
        p -= slope(region, p) * np.clip(region(p) + inset, -.02, .02)[:, None] * .8
    p = p[(np.abs(surface(p) - off) < .004) & (np.abs(region(p) + inset) < .004)]
    chosen = np.zeros((0, 3))
    for q in p:
        if not len(chosen) or np.linalg.norm(chosen - q, axis=1).min() > gap:
            chosen = np.vstack([chosen, q])
            ball(part, q, r, sides=10)


def armour(low, high, voxel, surface, region, part, edge, thick=.0045, rim=.0075, k=0.0):
    """A plate that follows `surface` where `region` is below 0, with a rolled rim."""
    carve(low, high, voxel, lambda p: smax(np.abs(surface(p)) - thick, region(p), .002), part, k)
    if edge is not None:
        carve(low, high, voxel, lambda p: np.hypot(surface(p) - .002, region(p)) - rim, edge)


# --- Horse -----------------------------------------------------------------

def coat_k(p):
    """1 for the dark points: lower legs, muzzle, ears. Above 1.5 it is white."""
    q = H.head_local(H.mirrored(p))
    low = np.clip((.80 - p[:, 2]) / .22, 0, 1)
    nose = np.clip((q[:, 1] - .36) / .14, 0, 1) * (p[:, 1] > .9)
    blaze = (np.abs(q[:, 0]) < (.020 + .012 * noise(p, 20)) * np.clip((.50 - q[:, 1]) / .08, 0, 1)) & (q[:, 2] > 0) & (q[:, 1] < .43 + .05 * noise(p, 30)) & (
        q[:, 1] > .02) & (p[:, 1] > 1.0)
    sock = np.clip((.285 + .05 * noise(p * [1, 1, .15], 60) - p[:, 2]) / .03, 0, 1)
    return np.where(blaze, 2.0, np.maximum(low, nose) + sock * (p[:, 2] < .5))


VEINS = [[(.262, .40, 1.44), (.300, .52, 1.28), (.290, .60, 1.12), (.25, .60, .98)],
         [(.300, .52, 1.28), (.290, .42, 1.14), (.265, .40, 1.02)],
         [(.30, -.30, 1.06), (.32, -.10, 1.08), (.30, .15, 1.05), (.27, .34, 1.06)],
         [(.235, -.46, .98), (.225, -.60, .82), (.225, -.76, .70)],
         [(.235, .50, .92), (.230, .53, .78), (.228, .53, .66)],
         [(.14, .72, 1.44), (.14, .86, 1.66), (.12, 1.02, 1.84)]]
VEINS = np.concatenate([settle(H.horse, spline(v, 40), 0, 6) for v in VEINS])
FACE_VEINS = H.head_world([(.075, .24, -.03), (.066, .30, -.055), (.058, .36, -.055), (.052, .42, -.05)])
VEINS = np.concatenate([VEINS, settle(H.horse, spline(FACE_VEINS, 40), 0, 6)])


def living(p):
    """The horse, with veins under the skin."""
    d = H.horse(p)
    near = np.abs(d) < .02
    if near.any():
        m = H.mirrored(p)[near]
        gap = np.full(len(m), 1.0)
        for some in np.array_split(VEINS, 8):
            gap = np.minimum(gap, ((m[:, None] - some[None]) ** 2).sum(-1).min(1))
        ripple = .0016 * np.sin(m[:, 1] * 55 + 9 * noise(m, 5)) * np.exp(
            -((m[:, 1] - .02) / .28) ** 2 - ((m[:, 2] - 1.18) / .16) ** 2)  # Ribs
        d[near] -= .0042 * np.exp(-gap / .0055 ** 2) + ripple
    return d


carve((-.42, -1.12, .05), (.42, 1.72, 2.40), .0036, living, coat, coat_k)
for side in (-1, 1):
    at = H.head_world([side * .072, .150, .010])
    ball(eyes, at, .0225, sides=28)
FEET = [(.188, .560), (-.188, .560), (.195, -.725), (-.195, -.725)]
for x, y in FEET:
    def shape(p, x=x, y=y):
        q = p - np.array([x, y, 0])
        z = q[..., 2]
        r = .069 - .22 * np.clip(z, 0, .12)
        d = np.hypot(q[..., 0], (q[..., 1] - .022 + z * .50) * np.where(q[..., 1] > .02, .86, .98)) - r
        d = d + .0004 * np.sin(z * 330 + 6 * noise(p, 14)) - .003 * np.exp(-((z - .080) / .008) ** 2)
        d = smax(d, np.maximum(-z, z - .088 - q[..., 1] * .30), .012)
        return smax(d, -(np.hypot(q[..., 0], (q[..., 1] + .055) * .8) - .024 - .02 * (z < .03)), .01)
    carve((x - .13, y - .15, -.02), (x + .13, y + .17, .15), .0028, shape, hoof)
say("horse")


# --- Hair ------------------------------------------------------------------

def strand(part, points, r, tone, sides=4, step=.022):
    part.tube(points, [r, r, r * .8, r * .12], sides=sides, step=step, ridge=0, k=tone)


for x, y in FEET:  # Long hair over the hooves, in locks.
    fore = y > 0
    back = .462 if fore else -.830

    def leg(z):  # Middle of the leg at a height.
        return np.array([x, back + .028 + np.clip(.20 - z, 0, .12) * .62, z])

    for n in range(120):
        a = rng.normal() * .75 if n < 70 else pick(-np.pi, np.pi)  # 0 is behind.
        behind = np.cos(a) > .35
        z0 = pick(.13, .37) if behind else pick(.105, .165)
        out = np.array([np.sin(a), -np.cos(a), 0])
        end = pick(.012, .07) if behind else pick(.030, .075)
        z0 = min(z0, end + pick(.16, .26))
        swell = pick(.030, .055) if behind else pick(.016, .030)
        twist = rng.normal(size=3) * [.012, .012, 0]
        for _ in range(17):
            z = z0 + rng.normal() * .012
            b = a + rng.normal() * .16
            o = np.array([np.sin(b), -np.cos(b), 0])
            root = leg(z) + o * (.034 + .010 * (z < .2))
            stray = rng.normal(size=3) * .005
            low_ = leg(end)
            strand(fetlocks, [root, leg(z * .7 + end * .3) + o * (.050 + swell * .45) + stray,
                    leg(z * .3 + end * .7) + out * (.054 + swell) + twist * .5 + stray,
                    low_ + out * (.052 + swell * 1.05) + twist + stray * .4], pick(.0008, .0016),
                   2 + pick(0, 1), step=.028)

DOCK = np.array([0, -.965, 1.40])
tail.tube([DOCK + [0, .10, .03], DOCK, DOCK + [0, -.07, -.09], DOCK + [0, -.09, -.24]],
          [.045, .044, .036, .010], sides=16, k=0)
for _ in range(520):
    u, a = pick(0, 1), pick(0, TAU)
    p = DOCK + np.array([0, -.075 * u ** .6, -.23 * u]) + np.array(
        [np.cos(a), np.sin(a) * .7, 0]) * .036 * (1 - u * .6)
    long = pick(.62, .92) - .15 * u
    way = np.array([np.cos(a) * pick(.03, .11), -pick(.03, .13), 0])
    curl = pick(-.03, .03)
    strand(tail, [p, p + way * .8 + [0, -.03, -long * .22], p + way * 1.15 + [curl, 0, -long * .62],
            p + way * .75 + [-curl, .02, -long]], pick(.0022, .0042), pick(0, 1), step=.035)

CREST = spline([(0, .42, 1.735), (0, .60, 1.965), (0, .82, 2.200), (0, 1.02, 2.252),
                (0, 1.11, 2.245)], 100)


for _ in range(210):  # Mane, falling to the right in locks.
    u = pick(0, 1)
    side = 1 if rng.random() < .93 else -1
    long = pick(.26, .46) * (.75 + .4 * np.sin(np.pi * u))
    wide = pick(.110, .150) + .03 * (1 - u)
    sway, curl, tone = rng.normal() * .022, pick(-.030, .030), pick(0, 1)
    for _ in range(16):
        p = CREST[int(np.clip(u + rng.normal() * .022, 0, 1) * 99)] + rng.normal(size=3) * [.009, .004, .003]
        near = rng.normal(size=3) * [.006, .012, .010]
        strand(mane, [p - [0, 0, .02], p + [side * wide * .5, sway * .3 - .01, .026 + pick(0, .020)],
                p + [side * wide * 1.05, sway - .03 + curl, -long * .34] + near,
                p + [side * wide * 1.16, sway * 1.5 - .06 - curl, -long * .72] + near * .5,
                p + [side * wide * 1.08, sway * 1.8 - .08 + curl * .8, -long * pick(.93, 1.05)] + near * .1],
               pick(.0012, .0023), np.clip(tone + rng.normal() * .15, 0, 1), step=.030)
say("hair")


# --- Cloth on the horse ----------------------------------------------------

def reach(shape, origin, way, off, far=.85, n=110):
    """How far out along `way` the surface is."""
    t = np.linspace(0, far, n)
    d = shape(origin[..., None, :] + way[..., None, :] * t[:, None]) - off
    inside = d < 0
    last = np.where(inside.any(-1), n - 1 - np.argmax(inside[..., ::-1], -1), 0)
    a = np.take_along_axis(d, last[..., None], -1)[..., 0]
    b = np.take_along_axis(d, np.minimum(last + 1, n - 1)[..., None], -1)[..., 0]
    return (last + np.clip(a / np.minimum(a - b, -1e-6), 0, 1)) * (far / (n - 1))


def blur(a, axis, times):
    for _ in range(times):
        pad = [(1, 1) if i == axis else (0, 0) for i in range(a.ndim)]
        b = np.pad(a, pad, mode="edge")
        a = (np.take(b, np.arange(0, a.shape[axis]), axis) + 2 * a
             + np.take(b, np.arange(2, a.shape[axis] + 2), axis)) / 4
    return a


def on_horse(p):
    m = H.mirrored(p)
    legs_top = egg(m, (.215, -.56, 1.08), (.125, .24, .26))
    fore = rod(m, (.205, .52, 1.14), (.200, .47, .95), .130, .110)
    return smin(H.body(m), np.minimum(legs_top, fore), .06)


def drape(plan, start, hem, off=.020, middle=1.30, flare=.11, fold=.034, tongue=.165):
    """Cloth that lies on the horse and hangs from its widest line. `plan` has a point on
    the middle line, the way out, and an angle to start from for each column."""
    center, way = plan[:, :2], unit(plan[:, 2:4])
    n = len(plan)
    o = np.c_[center, np.full(n, middle)]
    out = np.c_[way, np.zeros(n)]
    turn = np.radians(start)[:, None] + (np.pi / 2 - np.radians(start)[:, None]) * np.linspace(0, 1, 46)
    rays = np.cos(turn)[..., None] * np.array([0, 0, 1.0]) + np.sin(turn)[..., None] * out[:, None]
    r = blur(reach(on_horse, np.broadcast_to(o[:, None], rays.shape), rays, off), 1, 3)
    top = o[:, None] + rays * r[..., None]
    # Metres around the hem, to space the folds and tongues.
    side = o + out * (r[:, -1:] + .06)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))]
    count = max(1, round(s[-1] / tongue))
    s *= count * tongue / s[-1]
    x = (s / tongue) % 1 * 2 - 1
    low = hem + .055 * (1 - np.sqrt(np.maximum(1 - x * x, 0)))
    v = np.linspace(0, 1, 84)[1:]
    z = middle + (low[:, None] - middle) * v
    origin = np.broadcast_to(o[:, None], (n, len(v), 3)).copy()
    origin[..., 2] = z
    hold = reach(on_horse, origin, np.broadcast_to(out[:, None], origin.shape), off)
    hold = np.maximum.accumulate(np.c_[r[:, -1], hold], 1)[:, 1:]
    hold = blur(blur(hold, 1, 6), 0, 6)
    loose = v ** 1.25
    phase = TAU * s / tongue + 1.6 * (noise(np.c_[s * 1.0, 0 * s, 0 * s], 3.0) - .5) * 2
    wave = np.cos(phase)[:, None] + .35 * np.cos(2.3 * phase + 1)[:, None] * v
    hold = hold + loose * flare + loose * fold * wave
    bottom = origin + out[:, None] * hold[..., None]
    along = np.cross(out, [0, 0, 1.0])
    bottom += along[:, None] * (loose * fold * .55 * np.sin(phase)[:, None])[..., None]
    p = np.concatenate([top, bottom], 1)
    run = np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), 1)
    down = np.c_[np.zeros(n), run]
    flow = np.stack([np.broadcast_to(s[:, None], down.shape), down, np.minimum(
        np.minimum(down[:, -1:] - down, down), np.minimum(s, s[-1] - s)[:, None])], -1)
    sheet(cloth, p.transpose(1, 0, 2), flow.transpose(1, 0, 2), .0045)
    return p


def plan(y0, y1, sign, n_side, n_fan):
    """Along the right side, round the end, and back along the left."""
    ys = np.linspace(y0, y1, n_side, endpoint=False)
    a = np.linspace(-np.pi / 2, np.pi / 2, n_fan)
    right = np.c_[0 * ys, ys, np.ones(n_side), 0 * ys]
    fan = np.c_[0 * a, np.full(n_fan, y1), -np.sin(a), sign * np.cos(a)]
    left = right[::-1] * [1, 1, -1, 1]
    return np.vstack([right, fan, left])


rear = plan(-.30, -.52, -1, 90, 420)
drape(rear, np.zeros(len(rear)) + 1, .70)
fore = plan(.17, .34, 1, 70, 420)
turn = np.abs(np.arctan2(fore[:, 3], np.abs(fore[:, 2])))
drape(fore, 14 + 58 * np.sin(np.clip(turn, 0, np.pi / 2)) ** 1.3, .74, flare=.12)

# Saddle cloth.
ys = np.linspace(-.36, .24, 150)
th = np.radians(np.linspace(-112, 112, 260))
rays = np.stack([np.sin(th), 0 * th, np.cos(th)], -1)
o = np.stack([0 * ys, ys, 0 * ys + 1.30], -1)
r = reach(on_horse, np.broadcast_to(o[:, None], (150, 260, 3)), np.broadcast_to(rays, (150, 260, 3)),
          .031)
p = o[:, None] + rays * r[..., None]
s = (th[None] * .36) * np.ones((150, 1))
edge = np.minimum(np.minimum(ys - ys[0], ys[-1] - ys)[:, None], (np.abs(th[[0]]) - np.abs(th))[None] * .36)
sheet(cloth, p, np.stack([ys[:, None] * np.ones((1, 260)), s, edge], -1), .006)
say("cloth")


# --- Plates on the horse ---------------------------------------------------

def body(p):
    return H.body(H.mirrored(p))


def breast(p):
    fan = np.arctan2(p[..., 0], 1.62 - p[..., 2])
    flare = .50 * np.maximum(1.29 - p[..., 2], 0)  # Over the cloth.
    return on_horse(p) - .040 - flare - lames(1.46 - p[..., 2], .092, .010) - .0022 * np.cos(fan * 26)


def breast_edge(p):
    x = np.abs(p[..., 0])
    base = p[..., 2] - 1.445
    lower = 1.135 - p[..., 2] - .020 * np.abs(np.sin(np.arctan2(p[..., 0], p[..., 1] - .35) * 4))
    return smax(smax(base, lower, .02), .47 - p[..., 1] + (1.30 - p[..., 2]) * .10, .03)


low, high = (-.52, .36, .98), (.52, 1.08, 1.62)
armour(low, high, .0036, breast, breast_edge, barding, trim)
rivets(trim, breast, breast_edge, low, high)


def rump(p):
    fan = np.arctan2(p[..., 0], p[..., 1] + .10)
    ridge = .010 * np.exp(-(p[..., 0] / .012) ** 2)
    back = np.hypot(p[..., 0], p[..., 1] + .10)
    return on_horse(p) - .040 - lames(back, .150, .010) - .0020 * np.cos(fan * 30) - ridge


def rump_edge(p):
    y, z = p[..., 1], p[..., 2]
    arch = np.abs(np.sin((np.arctan2(p[..., 0], -(y + .52)) + .0) * 2.0))
    return smax(y + .39, 1.235 + .040 * (1 - arch) - z, .03)


low, high = (-.46, -1.12, 1.14), (.46, -.33, 1.82)
armour(low, high, .0036, rump, rump_edge, barding, trim)
rivets(trim, rump, rump_edge, low, high)

A, B = np.array([0, .50, 1.56]), np.array([0, .99, 2.12])
NECK_LONG = np.linalg.norm(B - A)
NECK_WAY = (B - A) / NECK_LONG
NECK_UP = np.array([0, -NECK_WAY[2], NECK_WAY[1]])


def crinet(p):
    q = p - A
    s = q @ NECK_WAY
    ridge = .010 * np.exp(-(p[..., 0] / .010) ** 2)
    return body(p) - .018 - lames(NECK_LONG - s, .083, .010) - ridge


def crinet_edge(p):
    q = p - A
    s = q @ NECK_WAY
    scallop = .020 * np.abs(np.sin((NECK_LONG - s) / .083 * np.pi))
    return smax(smax(-.03 - s, s - NECK_LONG + .02, .01), -.015 - (q @ NECK_UP) - scallop, .01)


low, high = (-.30, .28, 1.45), (.30, 1.10, 2.40)
armour(low, high, .0034, crinet, crinet_edge, barding, trim, rim=.0060)
for u in np.linspace(.03, NECK_LONG - .05, 7):
    for side in (-1, 1):
        p = settle(crinet, np.array([A + NECK_WAY * u + NECK_UP * .02 + [side * .2, 0, 0]]), .003)[0]
        ball(trim, p, .009, sides=12)


def face(p):
    q = H.head_local(p)
    fan = np.abs(q[..., 0]) / (.02 + .09 * np.clip(.5 - q[..., 1], 0, .5))
    return H.head(H.mirrored(p)) - .010 - .0018 * np.cos(np.clip(fan, 0, 3) * 5) * (q[..., 2] > .0)


def face_edge(p):
    q = H.head_local(p)
    x, y, z = np.abs(q[..., 0]), q[..., 1], q[..., 2]
    d = smax(smax(.030 - y, y - .455 + x * 1.2, .02), -.045 + np.clip(y - .15, 0, .3) * .16 - z, .02)
    hole = np.hypot((y - .150) / 1.25, z - .008) - .034
    return smax(smax(d, -hole, .004), -(np.hypot(x - .062, y - .005) - .040), .006)


low, high = (-.17, 1.02, 1.55), (.17, 1.62, 2.36)
armour(low, high, .0024, face, face_edge, face_plate, face_brass, .0035, .0058)
rivets(face_brass, face, face_edge, low, high, inset=.014, gap=.042, r=.0045)


def fin(p):  # Like the crest of a heron, swept back.
    q = H.head_local(p)
    y, z = q[..., 1], q[..., 2]
    u = np.clip((y + .02) / .44, 0, 1)
    tall = .062 + .100 * (1 - u) ** 1.6
    saw = .012 * np.abs(np.sin(y * 62))
    edge = np.maximum(z - tall - saw * (1 - u), .030 - z)
    lean = np.maximum(-.075 - y + (z - .06) * -.9, y - .42)
    return np.maximum(np.maximum(np.abs(q[..., 0]) - .0045 - .010 * np.clip(.10 - z, 0, .1), edge), lean) * .8


carve((-.03, .90, 1.70), (.03, 1.50, 2.44), .0020, fin, face_brass)
lathe(face_brass, H.head_world([0, .175, .083]), H.head_world([0, .175, 1]) - H.head_world([0, .175, 0]),
      [(-.012, .046), (.002, .046), (.006, .043), (.006, .034), (.002, .030), (.010, .020), (.022, .010),
       (.034, .002)], 48)
say("barding")


# --- Saddle and tack -------------------------------------------------------

def seat(p):
    m = H.mirrored(p)
    d = np.abs(on_horse(p) - .062) - .022
    side = 1.20 - p[..., 2] + 3.2 * np.maximum(np.abs(p[..., 1] + .06) - .13, 0) ** 1.3
    d = smax(d, smax(side, np.abs(p[..., 1] + .09) - .27, .04), .02)
    return smin(d, egg(m, (0, -.11, 1.60), (.13, .24, .050)), .05)


def bow(p, y, wide, tall, lean, bend):
    """A raised end of the saddle."""
    x, z = np.abs(p[..., 0]), p[..., 2]
    d = np.abs(p[..., 1] - y - lean * (z - 1.55) - bend * x * x) - .013
    outline = np.hypot(x / wide, np.maximum(z - 1.55, 0) / tall) - 1
    return smax(d, np.maximum(outline * min(wide, tall), 1.42 - z + x * .2), .010), outline * min(wide, tall)


carve((-.46, -.42, 1.00), (.46, .28, 1.75), .0050, seat, saddle)
for y, wide, tall, lean, bend in [(.175, .190, .235, .10, -1.4), (-.345, .235, .300, -.18, 2.2)]:
    one = lambda p, a=(y, wide, tall, lean, bend): bow(p, *a)[0]
    lo, hi = (-.27, y - .16, 1.40), (.27, y + .17, 1.90)
    carve(lo, hi, .0040, lambda p: smax(one(p), body(p) * -1 + .03, .01), saddle)
    ring = lambda p, a=(y, wide, tall, lean, bend): np.maximum(
        np.hypot(p[..., 1] - a[0] - a[3] * (p[..., 2] - 1.55) - a[4] * p[..., 0] ** 2,
                 bow(p, *a)[1]) - .013, 1.50 - p[..., 2])
    carve(lo, hi, .0032, ring, saddle_brass)


def strap(points, wide, axis, thick=.0035, part=straps, step=.012):
    part.tube(points, [wide, wide], sides=10, step=step, ridge=0, wide=(axis, wide / thick))


BIT = {side: H.head_world([side * .066, .468, -.085]) for side in (-1, 1)}
for side in (-1, 1):
    # Bridle: cheek, nose and brow straps, over the plate.
    for path in [[(.099, .08, -.01), (.094, .23, -.075), (.070, .40, -.090), (.066, .468, -.085)],
                 [(.066, .40, -.09), (.082, .385, -.045), (.066, .375, .015), (.0, .372, .042)],
                 [(.066, .40, -.09), (.050, .40, -.125), (0, .40, -.140)],
                 [(.099, .08, -.01), (.112, .075, -.08), (.075, .080, -.155), (0, .09, -.170)]]:
        path = H.head_world(np.array(path) * [side, 1, 1])
        path = settle(lambda p: H.head(H.mirrored(p)), spline(path, 9), .0175, 4)
        strap(path, .011, unit(np.cross(path[-1] - path[0], path[4] - H.head_world([0, .25, -.04]))), part=bridle)
    a = np.linspace(0, TAU, 30)
    ring = BIT[side] + np.stack([0 * a + side * .014, np.cos(a) * .030, np.sin(a) * .030], 1)
    face_brass.tube(ring, [.0052, .0052], sides=10, step=.004, ridge=0)
    at = H.head_world([side * .100, .080, -.012])
    lathe(face_brass, at, [side, 0, 0], [(0, .024), (.014, .024), (.018, .016), (.026, .004)], 28)


# --- Rider: where the joints are -------------------------------------------

J = {name: np.array(at, float) for name, at in {
    "pelvis": (0, -.12, 1.70), "chest": (0, -.10, 2.07), "neck": (0, -.095, 2.27),
    "head": (0, -.055, 2.376),
    "R_shoulder": (.222, -.110, 2.160), "R_elbow": (.372, -.205, 1.880), "R_hand": (.515, .050, 1.800),
    "L_shoulder": (-.222, -.110, 2.160), "L_elbow": (-.335, -.140, 1.870),
    "L_hand": (-.300, .115, 1.800),
    "R_hip": (.125, -.110, 1.69), "R_knee": (.405, .150, 1.400), "R_ankle": (.425, -.020, .965),
    "R_toe": (.455, .180, .955)}.items()}
for name in ("hip", "knee", "ankle", "toe"):
    J["L_" + name] = J["R_" + name] * [-1, 1, 1]


# --- Rider: plate ----------------------------------------------------------

def torso(p):
    m = H.mirrored(p)
    d = smin(egg(p, (0, -.092, 2.060), (.188, .138, .205)), egg(p, (0, -.112, 1.84), (.158, .118, .170)), .09)
    d = smin(d, egg(m, (.105, -.120, 2.135), (.110, .092, .080)), .06)
    d = smin(d, egg(m, (.075, -.010, 2.075), (.085, .050, .085)), .07)
    keel = rod(p, (0, .030, 2.14), (0, .030, 1.88), .006, .012)
    d = smin(d, keel, .055)
    fan = np.arctan2(p[..., 0], p[..., 2] - 1.70)
    flute = .0022 * np.cos(fan * 34) * np.clip((p[..., 2] - 1.83) / .1, 0, 1) * np.clip(
        (2.18 - p[..., 2]) / .06, 0, 1) * (np.abs(p[..., 0]) > .012)
    return d - flute


carve((-.25, -.30, 1.70), (.25, .12, 2.29), .0028,
      lambda p: smax(torso(p), smax(1.755 - p[..., 2], p[..., 2] - 2.225, .01), .008), plate)
for z, off in [(1.762, .004), (2.210, .002)]:
    carve((-.25, -.30, z - .03), (.25, .12, z + .03), .0026,
          lambda p: np.hypot(torso(p) - off, p[..., 2] - z) - .0085, brass)
# A band of waves across the breast.
for n in range(2):
    x = np.linspace(-.150, .150, 90)
    z = 2.140 - n * .020 + .0065 * np.sin(x * 105 + n * 1.5)
    o = np.c_[x, 0 * x - .09, z]
    line = o + reach(torso, o, np.tile([0, 1.0, 0], (90, 1)), .001, .3)[:, None] * [0, 1.0, 0]
    brass.tube(line[::2], [.0028, .0028], sides=8, step=.005, ridge=0)


def skirt(p):  # Lames below the waist.
    z = p[..., 2]
    grow = np.clip(1.775 - z, 0, .3)
    d = np.hypot(p[..., 0] / 1.22, p[..., 1] + .118) - (.128 + .42 * grow) - lames(1.775 - z, .040, .0075)
    return d * .85


gap = lambda p: smax(smax(p[..., 2] - 1.772, 1.618 + .05 * np.clip(np.abs(p[..., 0]) / .2, 0, 1) - p[..., 2],
                          .004), .035 - np.hypot(p[..., 0], (p[..., 2] - 1.605) * .55) * (p[..., 1] > -.1)
                     - 9 * (p[..., 1] <= -.1), .004)
armour((-.32, -.40, 1.58), (.32, .16, 1.80), .0030, skirt, gap, plate, brass, .0035, .0060)
collar = lambda p: rod(p, (0, -.108, 2.17), (0, -.088, 2.33), .096, .076) - lames(2.35 - p[..., 2], .036, .008)
armour((-.14, -.24, 2.15), (.14, .06, 2.37), .0028, collar,
       lambda p: np.maximum(2.18 - p[..., 2], p[..., 2] - 2.315), plate, brass, .0035, .0055)


def limb(a, b, front, profile, ends=(0, 0), part=plate, voxel=.0028, ridge=0.0, flute=0.0):
    """Plate around a limb. `profile` has rows of (along, front, back, side) radii, so that
    muscle can bulge on one side only."""
    axis = unit(b - a)
    fore = unit(np.array(front, float) - axis * (np.array(front, float) @ axis))
    across = np.cross(axis, fore)
    long = np.linalg.norm(b - a)
    table = np.array(profile, float)
    fine = np.linspace(table[0, 0], table[-1, 0], 80)
    table = np.c_[fine, blur(np.stack([np.interp(fine, table[:, 0], c) for c in table[:, 1:].T], 1), 0, 40)]

    def surface(p):
        q = p - a
        along_ = q @ axis / long
        u, v = q @ across, q @ fore
        f_, b_, w = (np.interp(along_, table[:, 0], c) for c in table[:, 1:].T)
        deep = b_ + (f_ - b_) / (1 + np.exp(-np.clip(v / .012, -30, 30)))
        d = (np.hypot(u / w, v / deep) - 1) * np.minimum(w, deep)
        d = d - ridge * np.exp(-np.abs(u) / .012) * (v > 0)
        return d - flute * np.cos(np.arctan2(u, v) * 12) * np.clip(v / .03, 0, 1)

    pad = table[:, 1:].max() + .03
    low_, high_ = np.minimum(a, b) - pad, np.maximum(a, b) + pad
    region = lambda p: np.maximum(ends[0] - (p - a) @ axis / long, (p - a) @ axis / long - ends[1]) * long
    carve(low_, high_, voxel, lambda p: smax(surface(p), region(p), .004), part)
    for e in ends:
        carve(low_, high_, .0026, lambda p: np.hypot(surface(p) - .001, (p - a) @ axis - e * long) - .0052, brass)


def wing(at, out, up, r):
    """A fluted fan at the side of an elbow or knee."""
    out, up = unit(np.array(out, float)), unit(np.array(up, float))
    side = np.cross(out, up)
    n, m = 60, 14
    a = np.linspace(-2.5, 2.5, n)
    rr = np.linspace(.12, 1, m)
    ripple = 1 + .07 * np.cos(a * 7)
    x = np.sin(a)[None] * rr[:, None] * r * ripple
    y = np.cos(a)[None] * rr[:, None] * r * ripple
    lift = -.30 * r * rr[:, None] ** 2 + .05 * r * np.cos(a * 7)[None] * rr[:, None]
    p = at + side * x[..., None] + up * y[..., None] + out * lift[..., None]
    sheet(plate, p, p, .005)
    brass.tube(p[-1][::2], [.0050, .0050], sides=8, step=.006, ridge=0)
    ball(brass, at + out * .004, .013, sides=16)


for s, side in (("R", 1), ("L", -1)):
    shoulder, elbow, hand = (J[f"{s}_{n}"] for n in ("shoulder", "elbow", "hand"))
    hip, knee, ankle, toe = (J[f"{s}_{n}"] for n in ("hip", "knee", "ankle", "toe"))
    down = unit(elbow - shoulder)
    out = unit(np.array([side, -.05, .55]))
    # Shoulder: one broad plate, and lames that follow the arm down.
    outer = unit(out - down * (out @ down))
    for n, (at_, size) in enumerate([(.140, .072), (.112, .080), (.082, .089), (.050, .098)]):
        top = shoulder + down * at_
        shell = lambda p: egg(p - top, (0, 0, 0), (size, size * 1.05, .085))
        armour(top - .13, top + .13, .0026, shell,
               lambda p: smax((p - top) @ down - .026, -.030 - (p - top) @ outer, .01), plate,
               brass if n == 0 else None, .0030, .0050)
    top = shoulder + np.array([side * .004, 0, .004])
    shell = lambda p: egg(p - top, (0, 0, 0), (.112, .132, .092)) - .006 * np.exp(
        -np.abs((p - top)[..., 1]) / .010)
    armour(top - .19, top + .19, .0028, shell,
           lambda p: smax(smax((p - top) @ down - .050, -.050 - (p - top) @ outer, .02),
                          .060 - side * p[..., 0] + 0 * p[..., 1], .02), plate, brass, .0035, .0060)
    front = hand - elbow
    limb(shoulder, elbow, front, [(0, .056, .052, .052), (.4, .060, .054, .052), (.7, .052, .052, .049),
                                  (1, .044, .046, .046)], (.42, .88))
    limb(elbow, hand, -down, [(0, .046, .046, .046), (.22, .053, .050, .056), (.5, .046, .044, .048),
                              (.8, .034, .034, .038), (1, .030, .030, .034)], (.15, .80), ridge=.003)
    bend = unit(-unit(hand - elbow) + down)
    tip = elbow + bend * .010
    point = lambda p: smin(egg(p, tip, (.056, .056, .056)), rod(p, tip, tip + bend * .058, .030, .008), .035)
    armour(tip - .11, tip + .11, .0024, point, lambda p: -.012 - (p - tip) @ bend, plate, brass, .0032, .0050)
    wing(elbow + np.array([side * .050, 0, .0]) - bend * .012, (side, -.10, .15), -bend, .046)
    chain([shoulder + down * .02, elbow, elbow + (hand - elbow) * .9], [.047, .041, .029], k=28, sides=32)
    # Gauntlet: a flared cuff.
    way = unit(hand - elbow)
    lathe(plate, hand - way * .115, way, [(-.055, .056), (-.053, .058), (0, .044), (.040, .036), (.065, .036)], 44)
    lathe(brass, hand - way * .115, way, [(-.059, .055), (-.059, .061), (-.050, .060), (-.050, .055)], 44)
    # Thigh, and a shin with a calf behind it.
    limb(hip, knee, (0, .4, 1), [(0, .100, .092, .096), (.3, .100, .094, .094), (.65, .083, .078, .078),
                                 (.88, .066, .064, .064), (1, .060, .060, .060)], (.14, .86), flute=.0014)
    limb(knee, ankle, (side * .12, 1, 0), [(0, .056, .054, .054), (.12, .054, .064, .058), (.32, .053, .080, .064),
                                           (.55, .049, .066, .055), (.8, .042, .042, .041),
                                           (1, .044, .042, .040)], (.13, .97), ridge=.005)
    for a, b, ra, rb in ((hip, knee, .084, .054), (knee, ankle, .048, .034)):
        chain([a, (a + b) / 2, b], [ra, (ra + rb) / 2, rb], k=40, sides=32)
    # Knee: a cup that comes to a ridge, with a lame above and one below.
    thigh, shin = unit(knee - hip), unit(ankle - knee)
    bend = unit(thigh - shin)
    line = unit(thigh + shin)
    cross = np.cross(bend, line)
    for way, size, off in ((-thigh, .070, .052), (shin, .064, .050)):
        at_ = knee + way * off
        armour(at_ - .12, at_ + .12, .0026, lambda p: np.linalg.norm(
            (p - at_) - ((p - at_) @ way)[..., None] * way, axis=-1) - size - .10 * -((p - at_) @ way),
            lambda p: np.maximum(np.abs((p - at_) @ way) - .020, .004 - (p - at_) @ bend), plate, None, .0028)

    def cup(p):
        q = p - knee
        u, v, w = q @ cross, q @ line, q @ bend
        d = egg(np.stack([u, v, w], -1), (0, 0, 0), (.066, .074, .074))
        return d - .010 * np.exp(-np.abs(u) / .014) * np.clip(w / .04, 0, 1)

    armour(knee - .12, knee + .12, .0024, cup, lambda p: smax(.002 - (p - knee) @ bend,
           np.abs((p - knee) @ line) - .056, .01), plate, brass, .0034, .0050)
    wing(knee + np.array([side * .062, 0, 0]) - bend * .008, (side, .05, .1), -bend, .052)

    # Foot: a long, low shape on a leather sole. Along it, across it, and up from the sole.
    ahead = unit((toe - ankle) * [1, 1, 0])
    beside = np.cross(ahead, [0, 0, 1.0])
    ground = ankle[2] - .092

    def local(p):
        q = p - ankle
        return q @ ahead, q @ beside, p[..., 2] - ground

    LONG = [-.068, -.050, -.020, .030, .080, .130, .175, .210, .238]
    WIDE_ = [.012, .029, .036, .037, .043, .048, .044, .031, .006]
    HIGH = [.030, .066, .100, .108, .084, .062, .048, .036, .018]

    def foot(p):
        s, w, h = local(p)
        wide, high = np.interp(s, LONG, WIDE_), np.interp(s, LONG, HIGH)
        up = np.maximum(h, 0)
        d = ((np.abs(w) / wide) ** 2.3 + (up / high) ** 2.3) ** (1 / 2.3) - 1
        d = d * np.minimum(wide, high) * .8
        d = smin(d, rod(p, ankle + [0, 0, .06], ankle + [0, 0, -.012], .043, .041), .025)
        d = d - np.where(s > .025, lames(s, .030, .0038), 0) - .003 * np.exp(-np.abs(w) / .008) * (s > .03)
        return smax(smax(d, -h, .004), np.maximum(-.070 - s, s - .240), .004)

    def sole(p):
        s, w, h = local(p)
        wide = np.interp(s, LONG, WIDE_) + .003
        heel = -.026 + .014 * np.clip((s - .000) / .012, 0, 1)
        return smax(np.maximum(np.abs(w) - wide, np.maximum(-.068 - s, s - .236)) * .8,
                    np.maximum(h - .003, heel - h), .003)

    lo, hi = ankle + ahead * .09 - [.17, .20, .13], ankle + ahead * .09 + [.17, .20, .10]
    carve(lo, hi, .0022, foot, plate)
    carve(lo, hi, .0026, sole, straps)
    # Spur, with a star that turns.
    heel = ankle + [0, 0, -.045]
    brass.tube([heel + ahead * .012 + beside * .044, heel - ahead * .045 + beside * .034, heel - ahead * .070,
                heel - ahead * .045 - beside * .034, heel + ahead * .012 - beside * .044], [.0055, .0055], sides=10,
               step=.005, ridge=0, wide=((0, 0, 1), 1.6))
    star = heel - ahead * .118 + [0, 0, .006]
    brass.tube([heel - ahead * .070, star], [.0055, .0040], sides=10, ridge=0)
    for a in np.linspace(0, TAU, 8, endpoint=False):
        brass.tube([star, star + (ahead * np.cos(a) + np.array([0, 0, 1]) * np.sin(a)) * .022], [.0048, .0008],
                   sides=6, step=.006, ridge=0)
    # Stirrup and its strap.
    under = ankle + ahead * .105
    under[2] = ground - .018
    loop = under + np.array([(-.060, 0, 0), (.060, 0, 0), (.066, 0, .06), (.040, -.012, .135), (0, -.018, .160),
                             (-.040, -.012, .135), (-.066, 0, .06), (-.060, 0, 0)])
    brass.tube(loop, [.0065, .0065], sides=12, step=.006, ridge=0, wide=((0, 1, 0), 1.8))
    brass.tube([loop[0], loop[1]], [.022, .022], sides=12, ridge=0, wide=((0, 1, 0), 4.0))
    strap([loop[4], [side * .400, .06, 1.20], [side * .345, -.02, 1.44], [side * .25, -.05, 1.60]], .017, (0, 1, 0))
say("limbs")

# --- Rider: helm -----------------------------------------------------------

C = J["head"]
HELM = .89


def bowl(p):
    q = (p - C) / HELM
    d = egg(q, (0, -.005, .028), (.112, .134, .132))
    comb = smax(np.abs(q[..., 0]) - .004, np.hypot(q[..., 1] + .005, q[..., 2] - .010) - .172, .003)
    fan = np.arctan2(q[..., 0], q[..., 1])
    d = d - .0030 * np.cos(fan * 20) * np.clip(q[..., 2] / .05, 0, 1)
    return smax(smin(d, comb, .020), .004 - q[..., 2], .004)


def brim(p):
    q = (p - C) / HELM
    rho = np.hypot(q[..., 0] / .94, q[..., 1] - .008)
    droop = .016 - .30 * np.clip(rho - .105, 0, 1) - 1.1 * np.clip(rho - .105, 0, 1) ** 2
    droop = droop + .030 * np.clip(np.abs(q[..., 1]) / .25, 0, 1) ** 2
    return (q[..., 2] - droop) * .85, rho


def face_guard(p):  # Comes to a point, like a beak.
    q = (p - C) / HELM
    d = egg(q, (0, .008, -.060), (.102, .124, .128))
    d = smin(d, rod(q, (0, .120, -.030), (0, .108, -.130), .004, .012), .055)
    return d


pad = np.array([.27, .28, .22])
carve(C - pad, C + pad, .0026, bowl, plate)
carve(C - pad, C + pad, .0026,
      lambda p: smax(np.abs(brim(p)[0]) - .0035, np.maximum(brim(p)[1] - .232, .085 - brim(p)[1]), .002), plate)
carve(C - pad, C + pad, .0026, lambda p: np.hypot(brim(p)[0], brim(p)[1] - .232) - .0075, brass)
carve(C - pad, C + pad, .0024, lambda p: np.hypot(bowl(p), p[..., 2] - C[2] - .022 * HELM) - .0070, brass)


def visor_edge(p):
    q = (p - C) / HELM
    x = np.abs(q[..., 0])
    d = smax(q[..., 2] + .030 + .10 * x, -.140 - q[..., 2], .004)
    for z in (-.062, -.080, -.098):  # Slots to breathe through.
        d = smax(d, -(np.hypot(np.maximum(np.abs(x - .040) - .022, 0), q[..., 2] - z - (x - .04) * .35)
                      - .0034 - 9 * (q[..., 1] < 0)), .002)
    return d


visor_rim = lambda p: smax((p - C)[..., 2] / HELM + .030 + .10 * np.abs(p[..., 0]) / HELM, -.140 - (p - C)[..., 2] / HELM, .004)
carve(C - pad, C + pad, .0022, lambda p: smax(np.abs(face_guard(p)) - .0035, visor_edge(p), .002), plate)
carve(C - pad, C + pad, .0024, lambda p: np.hypot(face_guard(p), visor_rim(p)) - .0060, brass)
carve(C - pad, C + pad, .0050, lambda p: egg((p - C) / HELM, (0, .0, -.03), (.090, .108, .110)), dark)
chain([C - [0, .02, .02], C - [0, .025, .10], C - [0, .03, .19]], [.082, .082, .090], k=46, sides=60)


def plume(root, path, wide, barbs, tone, part=plumes):
    """A long feather: a quill, and barbs on both sides."""
    line = spline(np.array(path, float) + root, 120)
    part.tube(line[::6], [.0032, .0026, .0014, .0005], sides=8, ridge=0, k=tone)
    t = unit(np.gradient(line, axis=0))
    out = unit(np.cross(t, [1.0, 0, 0]))
    for n in np.linspace(5, 118, barbs):
        n = int(n)
        u = n / 119
        w = wide * np.sin(np.pi * min(1, u * .80 + .20)) ** .55 * pick(.88, 1.05)
        for side in (-1, 1):
            a = line[n]
            way = out[n] * side * .75 + t[n] * .75 + np.array([pick(-.10, .10), 0, 0])
            sag = np.array([0, 0, -.12]) * w
            part.tube([a, a + way * w * .5, a + way * w + sag], [.0017, .0014, .0004], sides=4, step=.02,
                      ridge=0, k=tone + pick(-.12, .12))


TOP = C + np.array([0, -.085, .125]) * HELM
lathe(brass, TOP, [0, -.5, 1], [(-.03, .017), (.012, .015), (.022, .020), (.034, .015), (.04, .004)], 28)
plume(TOP, [(0, 0, .02), (.010, -.07, .17), (.018, -.24, .29), (.030, -.46, .30), (.035, -.66, .20)], .062, 170, .85)
plume(TOP, [(0, 0, .02), (-.02, -.09, .12), (-.05, -.24, .20), (-.08, -.42, .19), (-.10, -.56, .09)], .055, 150, .80)
plume(TOP, [(0, 0, .02), (.03, -.08, .10), (.07, -.20, .15), (.10, -.34, .13), (.12, -.45, .04)], .048, 130, .15)
POLL = H.head_world([0, -.02, .125])
plume(POLL, [(0, 0, 0), (0, -.03, .13), (0, -.13, .24), (0, -.27, .27), (0, -.40, .21)], .046, 120, .15, part=crest)
plume(POLL, [(0, 0, 0), (.02, -.05, .09), (.04, -.14, .15), (.06, -.25, .15), (.07, -.33, .09)], .040, 100, .85, part=crest)
say("helm")


# --- Lance -----------------------------------------------------------------

LANCE = unit(np.array([.004, .105, 1.0]))
GRIP = J["R_hand"] + [.012, .030, 0]


def along(s):
    return GRIP + LANCE * s


lathe(wood, GRIP, LANCE, [(-.86, .004), (-.855, .020), (-.60, .025), (-.34, .031), (-.12, .029), (-.085, .019),
                          (.085, .019), (.12, .034), (.30, .035), (.80, .031), (1.6, .024), (2.20, .018)], 40)
lathe(lance_brass, GRIP, LANCE, [(-.90, .002), (-.885, .012), (-.86, .025), (-.82, .025), (-.815, .020)], 32)
lathe(grip, GRIP, LANCE, [(s, .0205 + .0018 * np.sin(s * 520)) for s in np.linspace(-.085, .085, 60)], 28)
GUARD = [(.085, .020), (.090, .100), (.093, .106), (.098, .106), (.110, .092), (.150, .066), (.200, .046), (.240, .037),
         (.255, .040), (.262, .034)]
lathe(guard, GRIP, LANCE, GUARD, 96, wave=lambda th: .022 * np.cos(th * 16))
lathe(lance_brass, GRIP, LANCE, [(.084, .098), (.084, .111), (.094, .113), (.100, .108)], 96, wave=lambda th: .022 * np.cos(th * 16))
for s, r in [(1.62, .029), (2.19, .024)]:
    lathe(lance_brass, GRIP, LANCE, [(s - .02, r - .006), (s - .015, r), (s, r + .004), (s + .015, r), (s + .02, r - .006)], 32)
ax, ay, _ = frame(LANCE)
s = np.linspace(0, 1, 90)
th = np.linspace(0, TAU, 24, endpoint=False)
c, d = np.cos(th), np.sin(th)
for part, long, at, w in [
    # A leaf with a ridge,
    (blade, .42, [0, .10, .16, .24, .42, .70, 1], [.017, .016, .014, .040, .052, .034, .0008]),
    # and one of river steel: longer, with barbs like a pike's fin.
    (river_blade, .60, [0, .08, .12, .16, .205, .24, .30, .48, .75, 1],
     [.018, .017, .016, .050, .088, .040, .046, .066, .040, .0008]),
]:
    w = blur(np.interp(s, at, w), 0, 3)
    h = np.interp(s, [0, .16, .24, .8, 1], [.018, .015, .014, .009, .0006])
    round_ = np.clip((s - .12) / .08, 0, 1)[:, None]
    pr = round_ / (np.abs(c) + np.abs(d)) + (1 - round_)
    v = np.array([along(2.19 + long * t) for t in s])[:, None] + (
        ax * (c[None] * pr * w[:, None])[..., None] + ay * (d[None] * pr * h[:, None])[..., None])
    part.add(v.reshape(-1, 3), quads(len(s), len(th), True), np.stack(np.broadcast_arrays(
        c[None] * pr, d[None] * pr, s[:, None]), -1).reshape(-1, 3), 0)

# Fingers around the grip.
for n in range(4):
    a = np.radians(np.linspace(-40, 235, 14))
    base = unit(np.cross(LANCE, unit(J["R_elbow"] - J["R_hand"])))
    away = np.cross(base, LANCE)
    ring = along(.036 - n * .025) + (away * np.cos(a)[:, None] * -1 + base * np.sin(a)[:, None]) * .034
    plate.tube(ring, [.0125, .0138, .0130, .0105], sides=14, step=.004, ridge=.05)
for s_, at in (("R", J["R_hand"]), ("L", J["L_hand"])):
    way = unit(at - J[s_ + "_elbow"])
    q = at - way * .012 + (np.array([.0, -.012, 0]) if s_ == "R" else 0)
    carve(q - .09, q + .09, .0024, lambda p: egg(p, q, (.036, .046, .043)) - lames((p - q) @ way + .2, .020, .005), plate)
for n in range(4):  # The left hand holds the reins.
    o = J["L_hand"] + [.0, .030, .034 - n * .022]
    plate.tube([o + [-.030, -.02, 0], o + [-.022, .030, 0], o + [.016, .036, 0], o + [.026, .0, 0]], [.0125, .0135, .0125, .010],
               sides=14, step=.004, ridge=.05)
for side in (-1, 1):
    end = J["L_hand"] + [.01, .03, 0]
    mid = [np.array([side * .16, 1.02, 1.66]), np.array([side * .235, .72, 1.66]), np.array([side * .20 - .04, .40, 1.72])]
    strap([BIT[side] + [side * .015, -.03, 0], *mid, end], .0115, (0, .3, 1), part=reins)

# Pennon, flying back from below the head.
long, n, m = 1.18, 150, 26
for side in (-1, 1):  # Two halves, which part into two tails.
    U, V = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
    cut = np.clip((U - .52) / .48, 0, 1) * .80
    half = .200 * (1 - .45 * U)
    off = side * (cut + (1 - cut) * V) * half
    gust = np.sin(U * 9.5 - .6 + V * side * .3) * .085 * U ** .75 + np.sin(U * 21 + V * side) * .018 * U
    p = along(1.86) + LANCE * off[..., None] + np.array([0, -1.0, -.10]) * (U * long + .028)[..., None]
    p = p + np.array([1.0, 0, 0]) * gust[..., None] - np.array([0, 0, 1.0]) * (.14 * U ** 2)[..., None]
    edge = np.minimum((1 - V) * (1 - cut) * half, (1 - U) * .5)
    edge = np.where(U > .52, np.minimum(edge, V * (1 - cut) * half + .10 * np.clip(.62 - U, 0, 1)), edge)
    sheet(pennon, p[:, ::side], np.stack([U * long, off, edge + .002], -1)[:, ::side], .003, 2.0)
for t in np.linspace(1.68, 2.04, 7):
    a = np.linspace(0, TAU, 20)
    lance_brass.tube(along(t) + (ax * np.cos(a)[:, None] + ay * np.sin(a)[:, None]) * .027, [.0032, .0032], sides=6, step=.006, ridge=0)
say("lance")


# --- Shield ----------------------------------------------------------------

SHIELD = J["L_elbow"] * .45 + J["L_hand"] * .55 + np.array([-.105, .000, .015])
OUT = unit(np.array([-1.0, .30, .06]))
SIDE = unit(np.cross([0, 0, 1.0], OUT))
UP = np.cross(OUT, SIDE)
WIDE, TALL = .225, .430
ARC = (TALL ** 2 - WIDE ** 2) / (2 * WIDE)


def shield_flat(p):
    q = p - SHIELD
    return q @ SIDE, q @ UP, q @ OUT


def bulge(u, v):
    return .075 * (1 - (u / WIDE) ** 2) * (1 - .35 * (v / TALL) ** 2) + .010 * np.exp(-np.abs(u) / .010) - .03


def outline(u, v):
    return np.hypot(np.abs(u) + ARC, v) - (ARC + WIDE)


def shield(p):
    u, v, w = shield_flat(p)
    return smax(np.abs(w - bulge(u, v)) * .85 - .008, outline(u, v), .003)


def shield_rim(p):
    u, v, w = shield_flat(p)
    return np.hypot((w - bulge(u, v)) * .85, outline(u, v) + .004) - .0135


carve(SHIELD - .47, SHIELD + .47, .0036, shield, field,
      flow=lambda p: np.stack([*shield_flat(p)[:2], outline(*shield_flat(p)[:2])], -1))
carve(SHIELD - .47, SHIELD + .47, .0036, shield_rim, shield_brass)


def on_shield(points, lift=.009):
    u, v = np.array(points, float).T
    return SHIELD + SIDE * u[:, None] + UP * v[:, None] + OUT * (bulge(u, v) + lift)[:, None]


def draw(points, r):
    shield_brass.tube(on_shield(points), [r, r], sides=12, step=.004, ridge=0, wide=(OUT, .75))


a = np.linspace(0, np.pi, 24)
for c, r in [(-.080, .037), (0, .042), (.080, .037)]:  # A bridge of three arches,
    draw(np.c_[c + r * np.cos(a), -.010 + r * 1.35 * np.sin(a)], .0055)
draw([(x, .066 + .012 * np.cos(x * 14)) for x in np.linspace(-.150, .150, 24)], .0075)
draw([(x, .083 + .012 * np.cos(x * 14)) for x in np.linspace(-.146, .146, 24)], .0035)
for x in (-.122, -.040, .040, .122):
    draw([(x, -.012), (x, .025), (x, .060)], .0075)
for n, w in enumerate((.150, .135, .110, .075)):  # over water,
    x = np.linspace(-w, w, 60)
    draw(np.c_[x, -.055 - n * .038 + .009 * np.sin(x * 78 + n * 1.6)], .0050)
draw([(0, .115), (0, .19), (0, .285)], .006)  # under a spear.
for side in (-1, 1):
    draw([(0, .345), (side * .026, .285), (side * .018, .262), (0, .252)], .0055)
for v in np.linspace(-.33, .33, 11):
    half = np.sqrt((ARC + WIDE) ** 2 - v * v) - ARC - .026
    for side in (-1, 1):
        ball(shield_brass, on_shield([(side * half, v)], .008)[0], .0068, sides=12)
say("shield")


# --- Cloak -----------------------------------------------------------------

path = spline([(-.215, 2.215), (-.270, 2.09), (-.345, 1.93), (-.455, 1.825), (-.62, 1.775), (-.82, 1.735), (-1.00, 1.62),
               (-1.11, 1.42), (-1.17, 1.20)], 170)
wide = np.interp(np.linspace(0, 1, 170), [0, .15, .35, .6, .8, 1], [.205, .25, .33, .41, .45, .47])
u = np.linspace(-1, 1, 190)
t = np.linspace(0, 1, 170)
x = u[None] * wide[:, None]
p = np.stack([x, np.broadcast_to(path[:, :1], x.shape), np.broadcast_to(path[:, 1:], x.shape)], -1)
p[..., 2] -= (.26 * t[:, None] + .10) * np.abs(u) ** 2.2 * .75
p[..., 1] += .085 * np.abs(u) ** 2.5 * (1 - t[:, None]) * 1.3
ripple = np.cos(u * 15 + .8 * np.sin(t * 5)[:, None] + 1.1 * (noise(np.c_[t * 3, 0 * t, 0 * t], 1) - .5)[:, None])
normal = np.stack([.25 * u[None] * np.ones((170, 1)), -.55 * np.ones(x.shape) - .3 * t[:, None], .8 * np.ones(x.shape)], -1)
p += unit(normal) * ((.010 + .030 * t[:, None]) * ripple + .018 * np.cos(u * 34 + 2)[None] * t[:, None])[..., None]
over = lambda q: np.minimum(on_horse(q) - .072, np.minimum(torso(q) - .03, bow(q, -.345, .235, .300, -.18, 2.2)[0] - .022))
for _ in range(14):  # Lies on whatever is below it.
    d = over(p)
    p += slope(over, p) * np.clip(.0 - d, 0, .05)[..., None]
    p = np.where((d < .03)[..., None], blur(blur(p, 0, 1), 1, 1), p)
down = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
edge = np.minimum((down[-1] - down)[:, None], (1 - np.abs(u))[None] * wide[:, None])
sheet(cloak, p, np.stack([x, np.broadcast_to(down[:, None], x.shape), edge], -1), .005, 1.0)
for side in (-1, 1):  # Clasps.
    lathe(brass, J["neck"] + np.array([side * .118, .062, -.045]), [side * .5, 1, .3],
          [(-.01, .030), (.004, .030), (.010, .024), (.008, .016), (.018, .010), (.022, .002)], 32)
brass.tube([J["neck"] + np.array([x, .080 - x * x * 2, -.050 - .035 * np.cos(x * 13)]) for x in np.linspace(-.11, .11, 12)],
           [.005, .005], sides=8, step=.004, ridge=.4)
say("cloak")


# --- Materials -------------------------------------------------------------

def steel(name="Steel", color=(.52, .54, .56), rough=(.20, .40)):
    s = Shader(name)
    pos = s.geometry("Position")
    broad, fine = s.noise(pos, 9, 5), s.noise(pos, 170, 5)
    scratch = s.noise(pos, 60, 3, (1, .12, .05), .7)
    dirt = s.ramp(s.cavity(.022), (.25, 1.), (.85, 0.))
    c = s.mix(s.ramp(broad, (.35, 0.), (.70, .45)), color, tuple(x * .62 for x in color))
    c = s.mix(dirt, c, (.030, .024, .018))
    r = s.math("ADD", s.ramp(broad, (.3, rough[0]), (.7, rough[1])), s.math("MULTIPLY", dirt, .35))
    s.set(Base_Color=c, Metallic=1., Roughness=r)
    s.bump(s.math("ADD", s.math("MULTIPLY", fine, .35), scratch), .0009)
    return s.m


def horse_coat():
    s = Shader("Coat")
    pos, k = s.geometry("Position"), s.attr("k")
    hairs = s.noise(pos, 260, 4, (1, .25, .25))
    broad = s.noise(pos, 5, 4)
    c = s.mix(broad, (.105, .034, .013), (.046, .014, .006))
    dapple = s.ramp(s.noise(pos, 17, 2), (.42, 0.), (.62, .55))
    c = s.mix(dapple, c, (.150, .058, .024))
    c = s.mix(s.ramp(hairs, (.35, .45), (.6, 0.)), c, (.020, .007, .004))
    c = s.mix(s.math("MINIMUM", k, 1.), c, (.008, .006, .005))
    c = s.mix(s.ramp(s.math("SUBTRACT", k, 1.), (.15, 0.), (.85, 1.)), c, (.50, .45, .37))
    c = s.mix(s.ramp(s.cavity(.05), (.2, .8), (.85, 0.)), c, (.010, .005, .003))
    s.set(Base_Color=c, Roughness=s.ramp(hairs, (.3, .40), (.7, .58)), Sheen_Weight=.12, Sheen_Roughness=.4,
          Specular_IOR_Level=.4)
    s.bump(hairs, .0022)
    return s.m


def hairy():
    s = Shader("Hair")
    k = s.attr("k")
    dark_ = s.ramp(k, (0., (.010, .006, .005)), (1., (.034, .018, .011)))
    pale = s.ramp(s.math("SUBTRACT", k, 2.), (0., (.34, .29, .22)), (1., (.62, .56, .47)))
    s.set(Base_Color=s.mix(s.math("GREATER_THAN", k, 1.5), dark_, pale), Roughness=.42, Sheen_Weight=.15)
    return s.m


def heraldry():
    """Teal cloth with an ivory hem, brass cord and waves. `flow` has metres along and
    down the cloth, and to the nearest edge. The kind of cloth is in `k`."""
    s = Shader("Cloth")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    along_, down_, edge_ = split.outputs[0], split.outputs[1], split.outputs[2]
    pos = s.geometry("Position")
    kind = s.attr("k")
    worn = s.noise(pos, 7, 6)

    def band(low, high):
        return s.math("MULTIPLY", s.math("GREATER_THAN", edge_, low), s.math("LESS_THAN", edge_, high))

    teal = s.mix(worn, (.003, .050, .058), (.005, .088, .097))
    ivory = s.mix(worn, (.62, .54, .40), (.76, .69, .55))
    pennon = s.math("GREATER_THAN", kind, 1.5)
    hem = s.mix(pennon, (.062,) * 3, (.020,) * 3)
    c = s.mix(s.math("LESS_THAN", edge_, hem), teal, ivory)
    waves = 0.
    for mid, shift in ((.112, 0.), (.136, 1.7)):
        line = s.math("ADD", mid, s.math("MULTIPLY", s.math("SINE", s.math("ADD", s.math(
            "MULTIPLY", along_, TAU / .1375), shift)), .0125))
        on = s.math("LESS_THAN", s.math("ABSOLUTE", s.math("SUBTRACT", edge_, line)), .0046)
        waves = on if waves == 0. else s.math("MAXIMUM", waves, on)
    waves = s.math("MULTIPLY", waves, s.math("SUBTRACT", 1., pennon))
    cord = s.math("MULTIPLY", s.math("GREATER_THAN", edge_, hem), s.math("LESS_THAN", edge_, s.math("ADD", hem, .010)))
    gold = s.math("MAXIMUM", s.math("MAXIMUM", cord, band(-1, .008)), waves)
    # Pennon: an ivory stripe down the middle.
    stripe = s.math("MULTIPLY", pennon, s.math("LESS_THAN", s.math("ABSOLUTE", down_), .045))
    c = s.mix(stripe, c, ivory)
    c = s.mix(gold, c, (.66, .40, .11))
    dust = s.ramp(s.node("SeparateXYZ", {0: pos}).outputs[2], (.62, .55), (1.0, 0.))
    c = s.mix(s.math("MULTIPLY", dust, worn), c, (.115, .085, .052))
    c = s.mix(s.ramp(s.cavity(.06), (.1, .75), (.8, 0.)), c, (.002, .020, .022))
    s.set(Base_Color=c, Roughness=s.mix(gold, (.80,) * 3, (.38,) * 3), Metallic=s.math("MULTIPLY", gold, .7), Sheen_Weight=.35,
          Sheen_Roughness=.45)
    weave = s.math("ADD", s.math("SINE", s.math("MULTIPLY", along_, 2600)), s.math("SINE", s.math("MULTIPLY", down_, 2600)))
    s.bump(s.math("ADD", s.math("MULTIPLY", weave, .10), s.math("ADD", s.math("MULTIPLY", gold, 1.2), s.noise(pos, 60, 5))), .0016)
    return s.m


def rings():
    s = Shader("Mail")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    turn_ = s.math("ARCTAN2", split.outputs[1], split.outputs[0])
    # Rings in rows, each row half a ring along from the last. `k` has the rings in a row.
    b = s.math("DIVIDE", split.outputs[2], .0088)
    shift = s.math("MULTIPLY", s.math("FLOORED_MODULO", s.math("FLOOR", b), 2.), .5)
    a = s.math("ADD", s.math("MULTIPLY", turn_, s.math("DIVIDE", s.attr("k"), TAU)), shift)
    a = s.math("SUBTRACT", s.math("FRACT", a), .5)
    b = s.math("SUBTRACT", s.math("FRACT", b), .5)
    far = s.math("SQRT", s.math("ADD", s.math("MULTIPLY", a, a), s.math("MULTIPLY", b, b)))
    h = s.ramp(s.math("ABSOLUTE", s.math("SUBTRACT", far, .37)), (.04, 1.), (.17, 0.))
    s.set(Base_Color=s.mix(h, (.012, .012, .013), (.42, .43, .45)), Metallic=1., Roughness=.36)
    s.bump(h, .0025)
    return s.m


def hide():
    s = Shader("Leather")
    pos = s.geometry("Position")
    grain, broad = s.noise(pos, 150, 6), s.noise(pos, 12, 5)
    c = s.ramp(broad, (.3, (.050, .022, .010)), (.7, (.135, .064, .028)))
    c = s.mix(s.ramp(s.cavity(.03), (.2, .9), (.8, 0.)), c, (.010, .005, .003))
    s.set(Base_Color=c, Roughness=s.ramp(grain, (.3, .42), (.7, .66)))
    s.bump(grain, .0018)
    return s.m


def shaft():
    s = Shader("Lance")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    turn_ = s.math("ARCTAN2", split.outputs[1], split.outputs[0])
    spiral = s.math("SINE", s.math("ADD", turn_, s.math("MULTIPLY", split.outputs[2], 13)))
    grain = s.noise(s.attr("flow"), 160, 6, (1, 1, .05))
    teal, ivory = (.005, .075, .084), (.66, .58, .44)
    c = s.mix(s.math("GREATER_THAN", spiral, 0.), teal, ivory)
    c = s.mix(s.math("LESS_THAN", s.math("ABSOLUTE", spiral), .10), c, (.60, .36, .10))
    chip = s.ramp(s.noise(s.geometry("Position"), 38, 8), (.60, 0.), (.64, 1.))
    c = s.mix(chip, c, s.ramp(grain, (.3, (.10, .050, .020)), (.7, (.28, .165, .080))))
    s.set(Base_Color=c, Roughness=.45)
    s.bump(grain, .0010)
    return s.m


def painted():
    s = Shader("Shield")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    pos = s.geometry("Position")
    worn = s.noise(pos, 9, 6)
    # Ivory sky, teal water, and a teal border.
    ivory = s.mix(worn, (.60, .52, .38), (.80, .73, .59))
    teal = s.mix(worn, (.003, .052, .060), (.006, .095, .104))
    water = s.math("LESS_THAN", split.outputs[1], -.030)
    border = s.math("GREATER_THAN", split.outputs[2], -.042)
    c = s.mix(s.math("MAXIMUM", water, border), ivory, teal)
    chip = s.ramp(s.noise(pos, 30, 9, (1, .4, 1)), (.635, 0.), (.655, 1.))
    c = s.mix(chip, c, (.26, .25, .24))
    c = s.mix(s.ramp(s.cavity(.025), (.2, .85), (.8, 0.)), c, (.020, .014, .008))
    s.set(Base_Color=c, Metallic=s.math("MULTIPLY", chip, .9), Roughness=s.mix(chip, (.42,) * 3, (.32,) * 3), Coat_Weight=.15)
    s.bump(s.math("SUBTRACT", s.math("MULTIPLY", worn, .5), chip), .0014)
    return s.m


def feathery():
    s = Shader("Feathers")
    s.set(Base_Color=s.ramp(s.attr("k"), (.2, (.004, .075, .086)), (.6, (.70, .63, .50)), (.95, (.86, .81, .71))), Roughness=.6,
          Sheen_Weight=.3)
    return s.m


def plain(name, color, rough, metallic=0.):
    s = Shader(name)
    s.set(Base_Color=(*color, 1), Roughness=rough, Metallic=metallic)
    return s.m


for name in list(bpy.data.objects.keys()):
    bpy.data.objects.remove(bpy.data.objects[name])
iron, gold, hide_, hairs_ = steel(), steel("Brass", (.70, .43, .145), (.22, .42)), hide(), hairy()
banner, feathers = heraldry(), feathery()
for parts, material in [
    ([coat], horse_coat()), ([hoof], plain("Hoof", (.040, .031, .025), .62)),
    ([mane, tail, fetlocks], hairs_), ([eyes], plain("Eye", (.012, .006, .004), .06)),
    ([cloth, cloak, pennon], banner), ([plate, barding, face_plate, guard], iron),
    ([brass, trim, face_brass, saddle_brass, lance_brass, shield_brass], gold),
    ([saddle, straps, bridle, reins, grip], hide_), ([mail], rings()),
    ([dark], plain("Dark", (.004, .004, .005), .9)), ([plumes, crest], feathers), ([wood], shaft()),
    ([blade], steel("Blade", (.74, .76, .78), (.24, .36))),
    ([river_blade], steel("RiverSteel", (.42, .72, .92), (.12, .26))), ([field], painted()),
]:
    for part in parts:
        ob = part.build(material)
        if material.name in ("Steel", "Brass", "Blade", "RiverSteel"):
            ob.data.set_sharp_from_angle(angle=np.radians(38))
        if part is river_blade:  # An upgrade: shown instead of the other.
            ob.hide_render = True
            ob.hide_set(True)

if "--" in sys.argv:
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1], compress=True)
    say("saved")
