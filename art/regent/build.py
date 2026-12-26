"""Builds the high-detail Antler Regent and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend

Metres. The Regent looks along +Y, which glTF export turns into Bevy's forward, -Z.
Everything here is generated: no outside assets.
"""

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import court  # noqa: E402
from court import grow, pick, tuft  # noqa: E402
from kit import TAU, Part, carve, egg, noise, rng, rod, say, settle, slope, smax, smin, spline, unit  # noqa: E402

# One object for each thing that moves by itself, or can be swapped.
trunk, skirt = Part("Trunk"), Part("Skirt")
arm_r, arm_l = Part("ArmRight"), Part("ArmLeft")
neck_, mantle = Part("Neck"), Part("Mantle")
mask, mask_trim, head_roots, antlers = Part("Mask"), Part("MaskTrim"), Part("HeadRoots"), Part("Antlers")
staff = Part("Staff")
moss, lichen, beard = Part("Moss"), Part("Lichen"), Part("Beard")
bone, bronze, iron, dark, wood = Part("Bones"), Part("Bronze"), Part("Iron"), Part("Dark"), Part("Wood")
heart, head_fire, staff_fire = Part("Heart"), Part("HeadFire"), Part("StaffFire")
staff_things = Part("StaffThings")


def at(*p):
    return np.array(p, float)


HEART = at(0, .05, 1.96)
HEAD = at(0, .20, 2.86)
STAFF = at(.545, .40, 0)
LAMP = at(.56, .40, 2.62)


# --- Ways to make things ---------------------------------------------------

def ball(part, center, radius, rings, rough, k, squash=(1, 1, 1)):
    th, ph = np.meshgrid(np.linspace(0, np.pi, rings), np.linspace(0, TAU, rings * 2, False), indexing="ij")
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    r = radius * (1 + rough * (noise(d + 5, 3) - .5) + rough * .6 * (noise(d + 8, 8) - .5))
    v = (np.array(center) + d * r[..., None] * squash).reshape(-1, 3)
    w = rings * 2
    i, j = np.arange(rings - 1)[:, None] * w, np.arange(w)[None]
    part.add(v, np.stack([i + j, i + w + j, i + w + (j + 1) % w, i + (j + 1) % w], -1).reshape(-1, 4), v, k)


def lathe(part, center, axis, profile, sides=48):
    """Turns a profile of (along, radius) around an axis."""
    c = unit(np.array(axis, float))
    a = unit(np.cross(c, [0, 1., .01]))
    b = np.cross(c, a)
    s, r = np.array(profile, float).T
    th = np.linspace(0, TAU, sides, endpoint=False)
    v = np.array(center) + c * s[:, None, None] + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * r[:, None, None]
    i, j = np.arange(len(s) - 1)[:, None] * sides, np.arange(sides)[None]
    j2 = (j + 1) % sides
    v = v.reshape(-1, 3)
    part.add(v, np.stack([i + j, i + j2, i + sides + j2, i + sides + j], -1).reshape(-1, 4), v, 0.)


def weave(part, points, radii, count, r, twist=1.6, wander=.5, window=None, low=.80, high=1.04):
    """Roots wound around a line: a limb or a trunk. `radii` are half the width and depth.
    `window` leaves a hole in front of the heart, that wide and that high."""
    pts, rad = np.array(points, float), np.array(radii, float)
    rad = rad if rad.ndim == 2 else np.c_[rad, rad]
    c = spline(np.c_[pts, rad], 60)
    t = unit(np.gradient(c[:, :3], axis=0))
    a = unit(at(1, 0, 0) - t * t[:, :1])
    b = np.cross(t, a)
    for _ in range(count):
        lo = max(0, pick(-.1, .45))
        i = np.linspace(lo, min(1., lo + pick(.4, .8)), 14) * 59
        th = (pick(0, TAU) + pick(.4, 1) * twist * rng.choice([-1, 1], p=[.3, .7]) * np.linspace(0, 1, 14)
              + wander * (noise(np.c_[i * .1, 0 * i, 0 * i] + rng.random(3) * 40, 1) - .5) * 2)
        here = lambda m: np.stack([np.interp(i, np.arange(60), m[:, k]) for k in range(m.shape[1])], 1)
        s, cc = pick(low, high), here(c)
        p = (cc[:, :3] + here(a) * (np.cos(th) * cc[:, 3] * s)[:, None] + here(b) * (np.sin(th) * cc[:, 4] * s)[:, None])
        if window is not None:
            q = p - HEART
            hole = np.hypot(q[:, 0] / window[0], q[:, 2] / window[1])
            inside = (q[:, 1] > -.05) & (hole < 1)
            if inside.any() and np.ptp(np.sign(q[inside, 0])) > 0:
                continue  # It would cross the hole.
            p[inside, 0] += np.sign(q[inside, 0] + 1e-3) * (np.sqrt(np.clip(1 - (q[inside, 2] / window[1]) ** 2, 0, 1))
                                                           * window[0] - np.abs(q[inside, 0]))
        part.tube(p, np.array([.25, .8, 1, 1, .9, .75, .25]) * pick(.6, 1.4) * r, wobble=.015)


def finger(part, root_, bends, way, down, lengths, r):
    """A root with knuckles that ends in a thorn. It bends towards `down` by each angle."""
    way, down = unit(np.array(way, float)), np.array(down, float)
    down = unit(down - way * (down @ way))
    line, radii, turn = [root_ - way * .04, np.array(root_, float)], [r * .9, r * 1.12], 0.
    for bend, length in zip(bends, lengths):
        turn += bend
        d = way * np.cos(turn) + down * np.sin(turn)
        line += [line[-1] + d * length * .5, line[-1] + d * length]
        radii += [r * .80, r * 1.10]
        r *= .84
    radii[-1] = .0015
    c = part.tube(line, radii, sides=14, step=.005, ridge=.30)
    for turns in (0, 2.4):  # Fine roots wound around it.
        m = c[::5]
        a = turns + np.linspace(0, 8, len(m))
        side = np.cross(way, down)
        off = (down * np.cos(a)[:, None] + side * np.sin(a)[:, None]) * np.interp(
            np.linspace(0, 1, len(m)), np.linspace(0, 1, len(radii)), radii)[:, None]
        part.tube((m + off)[:-1], [.0045, .0045, .0012], sides=7, step=.007)
    return c


# --- Trunk -----------------------------------------------------------------

weave(trunk, [(0, -.02, 1.02), (0, -.02, 1.40), (0, -.02, 1.66), (0, -.02, 1.96), (0, -.01, 2.22), (0, .04, 2.42)],
      [(.20, .18), (.145, .13), (.14, .12), (.215, .165), (.25, .15), (.12, .11)], 210, .016, window=(.125, .20))
for s in (-1, 1):  # Shoulders.
    weave(trunk, [(s * .05, -.02, 2.24), (s * .18, -.02, 2.28), (s * .29, -.02, 2.27)], [.10, .10, .085], 34, .015)
# Ribs, that curve from the spine to a breastbone. The middle of it is gone.
for n, z in enumerate((.165, .095, .020, -.055, -.130)):
    wide = (.165, .190, .198, .186, .158)[n]
    for s in (-1, 1):
        stop = (.30, .42, .62, .48, .36)[n] + pick(-.04, .04)
        th = np.linspace(2.95, stop, 12)
        bone.tube([HEART + at(s * np.sin(x) * wide, np.cos(x) * .182 - .022, z + .035 - .050 * np.cos(x)) for x in th],
                  [.010, .013, .0135, .013, .011, .006 if n in (1, 2, 3) else .010], sides=14, step=.006, ridge=.12,
                  wide=((0, 0, 1), 1.7))
bone.tube([HEART + at(0, .150, .200), HEART + at(.004, .166, .150), HEART + at(-.004, .168, .100)],
          [.020, .024, .010], sides=14, step=.006, ridge=.15, wide=((1, 0, 0), 2.2))
bone.tube([HEART + at(.003, .158, -.110), HEART + at(0, .148, -.155), HEART + at(0, .130, -.195)],
          [.010, .020, .006], sides=14, step=.006, ridge=.15, wide=((1, 0, 0), 2.2))
ball(heart, HEART, .072, 90, .9, 0.)
for _ in range(26):  # Tendrils that hold the heart.
    d = unit(rng.normal(size=3) * [1, .8, 1.3])
    trunk.tube([HEART + d * .050, HEART + d * .09 + rng.normal(size=3) * .012, HEART + d * [.15, .12, .19]],
               [.003, .007, .010], sides=9, wobble=.015)
say("trunk")

# --- Skirt: the roots that it moves on -------------------------------------


def hem(a, f, w, r, part=skirt, top=1.45):
    s, c = np.sin, np.cos
    part.tube([(s(a) * .11, c(a) * .10 - .02, top), (s(a + .2 * w) * .185, c(a + .2 * w) * .17 - .02, 1.02),
               (s(a + .5 * w) * .28, c(a + .5 * w) * .27 - .03, .52), (s(a + .8 * w) * .43, c(a + .8 * w) * .43 - .05, .13),
               (s(a + 1.2 * w) * .64 * f, c(a + 1.2 * w) * .64 * f - .07, .035 + r * .3),
               (s(a + 1.7 * w) * .92 * f, c(a + 1.7 * w) * .92 * f - .09, .012)],
              np.array([.5, .85, 1.1, 1.25, .85, .08]) * r, sides=15, step=.012, wobble=.05)


for a in np.linspace(0, TAU, 84, False):  # A few thick ones that stand out, and thinner ones between.
    hem(a + pick(-.05, .05), pick(.75, 1.2), pick(-.7, .7), pick(.013, .024))
for a in np.linspace(0, TAU, 15, False):
    hem(a + pick(-.12, .12), pick(1.05, 1.55), pick(-1., 1.), pick(.030, .046), top=pick(1.15, 1.5))
for _ in range(70):  # Crossing over them.
    a, z, w = pick(0, TAU), pick(.35, 1.25), pick(.6, 1.6) * rng.choice([-1, 1])
    n = np.linspace(0, 1, 9)
    zz = z - n * pick(.15, .5)
    rr = np.interp(zz, [0, .13, .52, 1.02, 1.45], [.62, .46, .30, .205, .135]) + .012
    skirt.tube(np.c_[np.sin(a + w * n) * rr, np.cos(a + w * n) * rr * .97 - .03, zz],
               np.array([.2, .9, 1, .9, .2]) * pick(.007, .015), sides=10, wobble=.03)
say("skirt")

# --- Arms ------------------------------------------------------------------

for s, part in ((1, arm_r), (-1, arm_l)):
    shoulder = at(s * .27, -.02, 2.26)
    elbow = at(s * .47, -.09, 1.86) if s == 1 else at(s * .50, .00, 1.92)
    wrist = at(.520, .275, 1.735) if s == 1 else at(-.66, .42, 1.99)
    weave(part, [shoulder, (shoulder + elbow) / 2 + at(s * .015, -.01, 0), elbow], [.080, .062, .046], 40, .012)
    weave(part, [elbow, (elbow + wrist) / 2, wrist], [.049, .050, .028], 40, .0105)
    for _ in range(9):  # Thorns at the elbow.
        d = unit(at(s * pick(0, 1), -1, pick(-.5, .7)))
        part.tube([elbow, elbow + d * .06, elbow + d * pick(.09, .16) + at(0, 0, .02)], [.014, .010, .001], sides=9)
    if s == 1:  # The fingers close around the staff.
        palm = at(STAFF[0] + .010, .345, 1.745)
        carve(palm - .09, palm + .09, .0030, lambda p: smin(egg(p - palm, (.008, -.008, 0), (.030, .036, .052)),
              rod(p, wrist, palm, .024, .030), .03) + (noise(p, 60) - .5) * .010, part, flow=lambda p: p[:, [0, 1, 2]] * 3)
        for n, z in enumerate((.046, .016, -.014, -.043)):
            th = np.linspace(-2.2, 2.2 - .15 * n, 11)
            r = .042 + .004 * np.sin(np.linspace(0, 3 * np.pi, 11)) ** 2
            c = [at(STAFF[0] + np.cos(x) * k * 1.0, STAFF[1] + np.sin(x) * k, 1.745 + z + .006 * i * .4)
                 for i, (x, k) in enumerate(zip(th, r))]
            part.tube(c, [.014, .0175, .0140, .0170, .0130, .0150, .0015], sides=14, step=.004, ridge=.3)
        th = np.linspace(-2.4, -5.0, 8)
        part.tube([at(STAFF[0] + np.cos(x) * .041, STAFF[1] + np.sin(x) * .041, 1.800 + .010 * i) for i, x in enumerate(th)],
                  [.015, .0165, .013, .0145, .0015], sides=14, step=.004, ridge=.3)
    else:  # An open hand, palm up, as if it lifts something.
        way, down = unit(at(-.45, .85, .28)), unit(at(.05, -.30, 1.))
        side = np.cross(way, down)
        palm = wrist + way * .070
        carve(palm - .12, palm + .12, .0030, lambda p: smin(smax(
            egg(np.stack([(p - palm) @ way, (p - palm) @ side, (p - palm) @ down], -1), (0, 0, -.004), (.066, .052, .024)),
            -egg(np.stack([(p - palm) @ way, (p - palm) @ side, (p - palm) @ down], -1), (.005, 0, .030), (.042, .034, .022)), .012),
            rod(p, wrist - way * .03, palm - way * .02, .025, .022), .03) + (noise(p, 60) - .5) * .009, part,
            flow=lambda p: np.stack([p @ side, p @ down, p @ way], -1))
        for n, o in enumerate((-.040, -.014, .013, .037)):
            finger(part, palm + way * (.052 - .010 * abs(n - 1.3)) + side * o, (pick(-.12, .05), pick(.30, .48), pick(.35, .55)),
                   way + side * o * 7, down, np.array([.092, .074, .080]) * (1, 1.10, 1.04, .86)[n], .0125)
        finger(part, palm - way * .022 - side * .046, (.25, .35, .35), way * .55 - side * .85 + down * .25, down,
               (.066, .058, .066), .0140)
say("arms")

# --- Staff -----------------------------------------------------------------

staff.tube([(STAFF[0] - .03, STAFF[1] - .05, .015), (STAFF[0] + .02, STAFF[1], .7), (STAFF[0], STAFF[1], 1.62), (STAFF[0], STAFF[1], 1.87),
            (LAMP[0] + .015, LAMP[1], 2.15), (LAMP[0], LAMP[1], 2.40)], [.038, .027, .024, .024, .027, .036],
           sides=22, step=.008, ridge=.35, wobble=.02)
for phase in (0, 2.1, 4.2):
    n = np.linspace(0, 1, 46)
    z = .05 + n * 2.33
    r = .034 + .006 * np.sin(n * 40 + phase)
    keep = (z < 1.66) | (z > 1.84)
    x = np.interp(z, [0, .7, 1.62, 1.87, 2.15, 2.4], [STAFF[0] - .03, STAFF[0] + .02, STAFF[0], STAFF[0], LAMP[0] + .015, LAMP[0]])
    r = np.where(keep, r, .018)  # Out of the way of the hand.
    staff.tube(np.c_[x + np.cos(n * 15 + phase) * r, STAFF[1] + np.sin(n * 15 + phase) * r, z], [.010, .012, .010, .009, .012],
               sides=10, step=.010)
for n, a in enumerate(np.linspace(0, TAU, 11, False)):  # The cage around its fire.
    c, s = np.cos(a), np.sin(a)
    staff.tube([LAMP + at(c * .020, s * .020, -.27), LAMP + at(c * .085, s * .085, -.18), LAMP + at(c * .135, s * .135, -.04),
                LAMP + at(np.cos(a + .25) * .125, np.sin(a + .25) * .125, .10), LAMP + at(np.cos(a + .7) * .060, np.sin(a + .7) * .060, .21),
                LAMP + at(np.cos(a + 1.3) * .035, np.sin(a + 1.3) * .035, .27 + .05 * (n % 3))],
               [.017, .015, .014, .012, .009, .002], sides=12, step=.007, wobble=.012)
ball(staff_fire, LAMP + at(0, 0, -.02), .078, 80, .8, .05)
for n in range(9):  # Tokens of the dead.
    a = n * TAU / 9 + pick(-.2, .2)
    top = LAMP + at(np.cos(a) * .095, np.sin(a) * .095, -.17)
    drop = pick(.10, .28)
    staff_things.tube([top, top - at(0, 0, drop)], [.0025, .0025], sides=6, ridge=0)
    end = top - at(0, 0, drop + .028)
    if n % 3 == 0:
        b = np.linspace(0, TAU, 40)
        staff_things.tube(end + np.c_[np.cos(b), 0 * b, np.sin(b)] * .024, [.0065, .0065], sides=9, step=.004, ridge=.1)
    elif n % 3 == 1:
        bone.tube([end + at(0, 0, .03), end, end - at(0, 0, .035), end - at(0, 0, .055)], [.010, .006, .006, .012], sides=10, step=.004)
    else:
        lathe(staff_things, end, (0, 0, 1), [(-.026, .024), (-.024, .026), (.0, .018), (.018, .012), (.026, .003)], 24)
say("staff")

# --- Mask ------------------------------------------------------------------

M = 1.74


def local(p):
    q = (p - HEAD) / M
    return np.stack([np.abs(q[..., 0]), q[..., 1], q[..., 2]], -1), q


def face(p):
    m, _ = local(p)
    d = egg(m, (0, -.014, .022), (.089, .104, .126))
    d = smin(d, egg(m, (0, .020, -.080), (.056, .072, .058)), .045)
    d = smin(d, egg(m, (0, .078, -.121), (.021, .019, .016)), .026)  # Chin.
    d = smin(d, egg(m, (.049, .058, -.013), (.030, .027, .019)), .034)  # Cheekbones.
    d = smax(d, -egg(m, (.064, .088, -.064), (.020, .026, .030)), .034)  # Hollow cheeks.
    d = smax(d, -egg(m, (.036, .121, .010), (.024, .026, .0155)), .012)  # Eye sockets.
    d = smin(d, egg(m, (.035, .073, .009), (.0205, .0225, .0145)), .004)  # Lids.
    d = smin(d, rod(m, (.010, .102, .034), (.040, .097, .043), .0085, .0085), .010)  # Brow, a little stern.
    d = smin(d, rod(m, (.040, .097, .043), (.066, .072, .036), .0085, .0040), .016)
    d = smin(d, rod(m, (0, .101, .034), (0, .1285, -.024), .0070, .0098), .012)  # Nose.
    d = smin(d, egg(m, (.0110, .1130, -.0290), (.0078, .0110, .0072)), .006)
    d = smax(d, -egg(m, (.0068, .1200, -.0365), (.0036, .0070, .0036)), .002)
    d = smin(d, rod(m, (.004, .1080, -.0560), (.027, .0900, -.0625), .0058, .0030), .005)  # Lips, turned down.
    d = smin(d, rod(m, (0, .1040, -.0715), (.021, .0900, -.0700), .0066, .0034), .005)
    d = smax(d, -rod(m, (0, .1125, -.0635), (.028, .0940, -.0655), .0014, .0010), .002)
    d = smax(d, -rod(m, (.019, .1080, -.030), (.034, .0920, -.058), .0022, .0010), .010)  # Folds beside the mouth.
    return d * M


CRACK = np.array([(.034, .160), (.052, .122), (.040, .092), (.056, .060), (.047, .030), (.060, -.006), (.050, -.034), (.058, -.062)])


def holes(p):
    """What is missing: slits in the eyes and mouth, a crack, and a shard at the temple. Below 0 is gone."""
    m, q = local(p)
    lid = np.abs(m[..., 2] - .0075 + .10 * np.abs(m[..., 0] - .035)) - .0034 * np.clip(1 - ((m[..., 0] - .035) / .0185) ** 2, 0, 1)
    eyes = np.maximum(np.maximum(lid, np.abs(m[..., 0] - .035) - .0175), .05 - q[..., 1])
    mouth = np.maximum(np.maximum(np.abs(q[..., 2] + .0635 + .06 * m[..., 0]) - .0012, m[..., 0] - .020), .05 - q[..., 1])
    x, z = q[..., 0], q[..., 2]
    line = np.full(x.shape, 9.)
    for n, (a, b) in enumerate(zip(CRACK[:-1], CRACK[1:])):
        h = np.clip(((x - a[0]) * (b[0] - a[0]) + (z - a[1]) * (b[1] - a[1])) / ((b - a) @ (b - a)), 0, 1)
        width = .0036 * (1 - (n + h) / (len(CRACK) - 1)) + .0004
        line = np.minimum(line, np.hypot(x - a[0] - h * (b[0] - a[0]), z - a[1] - h * (b[1] - a[1])) - width)
    shard = np.maximum.reduce([.050 - x, .058 - z - .5 * (x - .05), x + .55 * z - .152, z - .118 + .25 * x])
    return np.minimum(np.minimum(eyes, mouth), np.minimum(line, shard + (noise(p, 60) - .5) * .004)) * M


edge = lambda p: (.020 - .25 * np.clip((p - HEAD)[..., 2] - .10, 0, 1)) - (p - HEAD)[..., 1]
box = at(.25, .27, .30)
carve(HEAD - box, HEAD + box, .0016, lambda p: smax(smax(np.abs(face(p)) - .0048, edge(p), .002), -holes(p), .0015), mask)
carve(HEAD - box, HEAD + box, .0022, lambda p: np.hypot(face(p), edge(p)) - .0085, mask)  # A rolled rim.


def engrave(points, r=.0026, off=.0045):
    """A raised cord on the mask. Points are across and up, where the mask is seen from the front."""
    c = spline(np.array(points, float), max(12, int(len(points) * 5)))
    p = settle(face, HEAD + np.c_[c[:, 0], .115 - .5 * np.abs(c[:, 0]), c[:, 1]] * M, off, 14)
    keep = holes(p) > .004
    for run in np.split(np.arange(len(p)), np.flatnonzero(np.diff(keep.astype(int))) + 1):
        if keep[run[0]] and len(run) > 4:
            mask_trim.tube(p[run], [r, r], sides=9, step=.003, ridge=0)


for s in (-1, 1):
    turn = np.linspace(0, 2.4 * TAU, 44)
    grow_ = np.linspace(.002, .0165, 44)
    engrave(np.c_[s * (.052 + np.cos(turn) * grow_), -.030 + np.sin(turn) * grow_], .0019)  # Spirals on the cheeks.
    engrave([(s * .012, .053), (s * .032, .066), (s * .056, .062), (s * .074, .046)])  # Lines above the brow.
    engrave([(s * .008, .062), (s * .030, .076), (s * .056, .072), (s * .076, .056)], .0018)
    engrave([(s * .003, .078), (s * .016, .096), (s * .036, .098), (s * .050, .088)], .0022)
    turn = np.linspace(0, 1.8 * TAU, 36)
    grow_ = np.linspace(.001, .0105, 36)
    engrave(np.c_[s * (.024 + np.cos(turn) * grow_), .112 + np.sin(turn) * grow_], .0018)
    engrave([(s * .030, -.092), (s * .040, -.076), (s * .046, -.055)], .0020)
turn = np.linspace(0, TAU, 30)
engrave(np.c_[np.cos(turn) * .0085, .078 + np.sin(turn) * .011], .0022)

ball(head_fire, HEAD + at(0, .035, .01), .100, 60, .35, .22, (1, 1, 1.35))
weave(neck_, [(0, .02, 2.34), (0, .06, 2.52), (0, .11, 2.68), (0, .10, 2.90)], [(.125, .115), (.085, .085), (.095, .10), (.12, .12)], 70, .013)
for _ in range(120):  # The back of the head, and roots that grip the rim.
    a = pick(1.35, TAU - 1.35)
    b = np.linspace(-1.25, 1.45, 9)
    bend = pick(-.35, .35)
    head_roots.tube([HEAD + at(np.sin(a + bend * x) * np.cos(x) * .178, np.cos(a + bend * x) * np.cos(x) * .182 - .03, np.sin(x) * .245)
                     for x in b], np.array([.6, 1, 1, .9, .4]) * pick(.010, .019), sides=12, wobble=.025)
for s in (-1, 1):
    for z in (-.165, -.120, -.098, -.035, .030, .052, .115, .170):
        z += pick(-.010, .010)
        tip = settle(face, HEAD + at(s * pick(.075, .135), .13, z + pick(-.055, .055)), .007, 12)
        rim = settle(face, HEAD + at(s * .19, .030, z), .013, 12)
        head_roots.tube([HEAD + at(s * .13, -.13, z * .8 + pick(-.09, .09)), HEAD + at(s * .188, -.045, z + pick(-.05, .05)), rim, tip],
                        np.array([.8, 1, .75, .1]) * pick(.009, .017), sides=11, step=.006, wobble=.02)
say("mask")

# --- Antlers: two beams that nearly close in a ring ------------------------

tips = []
RING = [(.085, -.05, .19), (.26, -.11, .24), (.47, -.15, .42), (.565, -.14, .74), (.49, -.11, 1.07), (.29, -.07, 1.31), (.060, -.03, 1.385)]
for s in (-1, 1):
    turn = at(s, 1, 1)
    points = HEAD + (np.array(RING) + np.vstack([[0] * 3, rng.normal(size=(5, 3)) * .010, [0] * 3])) * turn
    beam = antlers.tube(points, [.046, .042, .038, .034, .028, .020, .004], sides=30, step=.006, ridge=.24, wobble=.015, tip_k=.95)
    tips.append(beam)
    for _ in range(20):  # The burr at the base.
        a = pick(0, TAU)
        d = at(pick(-.25, .35) * s, np.cos(a), np.sin(a)) * .040
        antlers.tube([points[0] + d * .6, points[0] + d * 1.2, points[0] + d * 1.4], [.014, .012, .004], sides=8, step=.004)
    for n, (u, way, length) in enumerate([(.10, (.35, .85, .55), .24), (.27, (1, .45, .05), .34), (.40, (1, -.35, .42), .42),
                                          (.53, (1, .40, .72), .42), (.66, (.80, -.35, 1.), .40), (.79, (.42, .35, 1.1), .35), (.90, (.15, 0, 1.2), .22)]):
        i = int(u * (len(beam) - 1))
        p, w = beam[i], unit(at(*way) + rng.normal(size=3) * .07) * turn
        r = np.interp(u, np.linspace(0, 1, 7), [.046, .042, .038, .034, .028, .020, .004]) * .78
        broken = (s, n) == (1, 4)
        length *= .45 if broken else 1
        line = [p, p + w * length * .4 - at(0, 0, length * .04), p + w * length * .75 + at(0, 0, length * .08),
                p + w * length + at(0, 0, length * (.12 if broken else .28))]
        tips.append(antlers.tube(line, [r, r * .85, r * .60, r * .55 if broken else .002], sides=22, step=.006, ridge=.2,
                                 k=u * .5, tip_k=.55 if broken else 1))
    for _ in range(4):  # Roots that climb it.
        m = beam[: int(len(beam) * pick(.20, .42))][::7]
        a = pick(0, TAU) + np.linspace(0, pick(5, 10), len(m))
        out = unit(m - (HEAD + at(0, -.08, .78)))
        off = (out * np.cos(a)[:, None] + at(0, 1, 0) * np.sin(a)[:, None]) * np.linspace(.046, .036, len(m))[:, None]
        head_roots.tube(m + off, [.010, .009, .006, .0015], sides=9)
say("antlers")

# --- Mantle and things from the barrow -------------------------------------

rows = spline(np.array([(2.38, .15, .125, .00), (2.27, .31, .185, -.03), (1.85, .40, .26, -.05), (1.25, .47, .34, -.08), (.62, .58, .45, -.12)]), 60)
hung = []
for a in np.r_[np.linspace(1.30, TAU - 1.30, 78), rng.uniform(1.5, TAU - 1.5, 30)]:
    end = int(pick(34, 60))
    wander = np.cumsum(rng.normal(size=60)) * .007
    lift = pick(.98, 1.06)
    p = np.c_[np.sin(a + wander) * rows[:, 1] * lift, rows[:, 3] + np.cos(a + wander) * rows[:, 2] * lift, rows[:, 0]][:end]
    mantle.tube(p[::5], np.array([.6, 1, 1, .8, .25]) * pick(.006, .015), sides=10, step=.014, wobble=.02)
    hung.append(p)
for s in (-1, 1):  # Thorns that stand up from the shoulders.
    for _ in range(13):
        p = at(s * pick(.16, .34), pick(-.12, .05), 2.30)
        d = unit(at(s * pick(.2, 1.), pick(-.8, .1), pick(.6, 1.4)))
        h = pick(.10, .26)
        mantle.tube([p - d * .03, p + d * h * .5, p + d * h + at(-s * .02, 0, h * .25)], [.017, .012, .001], sides=11, step=.007)
    lathe(bronze, at(s * .165, .135, 2.275), (s * .30, 1, .25), [(-.012, .046), (-.004, .050), (.004, .046), (.006, .036), (.014, .030),
                                                             (.012, .020), (.020, .014), (.024, .002)], 48)  # Brooches.
center, turn = at(0, .045, 2.375), np.linspace(0, TAU, 200)
ring = center + np.c_[np.sin(turn) * .158, np.cos(turn) * .150, -np.cos(turn) * .050]
out = unit(ring - center)
for phase in (0, TAU / 3, 2 * TAU / 3):  # A twisted torque.
    bronze.tube((ring + (out * np.cos(turn * 24 + phase)[:, None] + at(0, 0, 1) * np.sin(turn * 24 + phase)[:, None]) * .0095)[:-1],
                [.0095, .0095], sides=10, step=.005, ridge=.05)


def frame(axis):
    c = unit(np.array(axis, float))
    a = unit(np.cross(c, [0, 1., .01]))
    return a, np.cross(c, a), c


def sword(p, way, length, width=.024):
    p, way = np.array(p, float), unit(np.array(way, float))
    flat = unit(np.cross(way, [.3, 1, .1]))
    iron.tube([p - way * .15, p + way * length * .5, p + way * length], [width] * 3, sides=14, step=.008, ridge=.10, wide=(flat, 5.5))
    g = p + way * length
    bronze.tube([g - flat * .080 + way * .016, g, g + flat * .080 + way * .016], [.010, .014, .010], sides=12, step=.006, ridge=.12)
    dark.tube([g, g + way * .06, g + way * .11], [.011, .013, .011], sides=12, step=.004, ridge=.3)
    ball(bronze, g + way * .125, .019, 16, .15, 0)


def skull(p, way, up, size=1.):
    """A person's skull, without the jaw."""
    p = np.array(p, float)
    b = unit(np.array(way, float))
    c = unit(np.array(up, float) - b * (np.array(up, float) @ b))
    a = np.cross(b, c)

    def shape(q):
        q = (q - p) / size
        m = np.stack([np.abs(q @ a), q @ b, q @ c], -1)
        d = egg(m, (0, -.022, .022), (.070, .088, .070))
        d = smin(d, egg(m, (0, .040, -.035), (.044, .040, .042)), .025)
        d = smin(d, rod(m, (.012, .066, .012), (.050, .046, .010), .010, .008), .010)
        d = smin(d, rod(m, (.056, .030, -.022), (.064, -.015, -.018), .007, .007), .010)
        d = smax(d, -egg(m, (.029, .072, -.008), (.0185, .026, .0165)), .006)
        d = smax(d, -egg(m, (0, .082, -.034), (.0085, .020, .0140)), .004)
        d = smax(d, -np.maximum(np.abs(np.abs(m[..., 0] % .0105 - .00525) - .00525) - .0009, m[..., 2] + .060), .002)
        return (smax(d, -.074 - m[..., 2], .004) + (noise(q, 60) - .5) * .003) * size

    carve(p - .13 * size, p + .13 * size, .0026, shape, bone)


def helmet(p, up, size=1.):
    a, b, c = frame(up)
    lathe(iron, p, c, np.array([(0, .112), (-.004, .118), (.012, .119), (.016, .113), (.060, .106), (.105, .080), (.135, .045), (.150, .012),
                                (.170, .006), (.176, .001)]) * size, 48)
    lathe(bronze, p, c, np.array([(.000, .1195), (.004, .1215), (.018, .1215), (.022, .1165)]) * size, 48)
    bands = np.linspace(0, np.pi, 15)
    for d in (a, b):  # Two bands that cross on top.
        bronze.tube([p + (d * np.cos(x) * .115 + c * (.012 + np.sin(x) * .137)) * size for x in bands], [.011 * size] * 2,
                    sides=10, step=.006, ridge=.05, wide=(np.cross(c, d), 2.2))


sword((.10, -.20, 1.10), (.45, -.62, .80), .46)
sword((-.24, .16, .60), (-.55, .50, .85), .40)
sword((.27, .10, .55), (.80, .10, .75), .38)
for p, way in (((-.20, -.22, .75), (-.35, -.6, 1)), ((.14, .27, .42), (.28, .55, 1))):  # Broken spears.
    p, way = at(*p), unit(at(*way))
    wood.tube([p - way * .2, p + way * .25, p + way * .52], [.012, .012, .010], sides=10, ridge=.15)
skull((.085, .335, .52), (.25, 1, -.05), (.25, .1, 1), .92)
skull((-.235, .245, .33), (-.6, 1, -.25), (-.3, .1, 1), .90)
skull((-.40, -.22, .22), (-1, -.4, -.1), (.2, 0, 1), .92)
helmet(at(-.04, .560, .150), (-.30, .42, .86))
helmet(at(.45, .20, .19), (.50, .15, .85), .95)
helmet(at(.05, -.50, .20), (.1, -.7, .7), .95)
SHIELD, facing = at(.27, -.335, .60), unit(at(.55, -.90, .22))
lathe(wood, SHIELD, facing, [(-.010, .002), (-.010, .205), (.000, .215), (.008, .205), (.014, .120), (.018, .055), (.018, .002)], 56)
lathe(bronze, SHIELD, facing, [(.012, .062), (.018, .062), (.022, .048), (.050, .030), (.058, .004)], 40)
lathe(bronze, SHIELD, facing, [(-.012, .204), (-.006, .222), (.006, .222), (.012, .204)], 56)
for a in np.linspace(0, TAU, 9, False):  # Roots that hold what they took.
    x, y, _ = frame(facing)
    d = x * np.cos(a) + y * np.sin(a)
    skirt.tube([SHIELD - facing * .06 + d * .25, SHIELD + facing * .012 + d * .215, SHIELD + facing * .030 + d * pick(.09, .16)],
               [.013, .012, .001], sides=10, step=.007)
for p, r in ((at(.085, .335, .52), .085), (at(-.235, .245, .33), .083), (at(-.40, -.22, .22), .085), (at(-.05, .505, .17), .125),
             (at(.42, .18, .24), .118), (at(.05, -.50, .24), .118)):
    for _ in range(4):
        a, w = pick(0, TAU), pick(.8, 1.8) * rng.choice([-1, 1])
        n = np.linspace(-1.4, pick(.1, .7), 9)
        skirt.tube([p + at(np.sin(a + w * x) * np.cos(x), np.cos(a + w * x) * np.cos(x), np.sin(x)) * (r + .010) for x in n],
                   np.array([1, 1, .8, .1]) * pick(.007, .012), sides=9, step=.007)
say("things")

# --- Growth ----------------------------------------------------------------

rooted = (trunk, skirt, arm_r, arm_l, neck_, mantle, head_roots, staff)
for part in rooted:
    v = np.vstack(part.v)
    n = np.zeros_like(v)
    f = np.vstack(part.f)
    side = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for c in range(4):
        np.add.at(n, f[:, c], side)
    part.normal = unit(n)

fires = [(HEART, .24), (LAMP, .20)]


def mossy(p):
    """How thick moss grows at a point."""
    hot = (np.linalg.norm(p - HEART, axis=1) < .20) | (np.linalg.norm(p - LAMP - [0, 0, -.05], axis=1) < .13)
    band = np.interp(p[:, 2], [.02, .15, .6, 1.2, 1.9, 2.3], [.35, .25, .06, .10, .45, 1.])
    for hand in ((-.70, .50, 2.02), (.53, .37, 1.75)):
        hot |= np.linalg.norm(p - hand, axis=1) < .20
    on_head = np.where(np.linalg.norm(p - HEAD, axis=1) < .30, .5, 1.)
    return band * on_head * np.clip((noise(p, 6.5) - .40) * 5, 0, 1) * ~hot


before = {part: (np.vstack(part.v), part.normal) for part in rooted}
for part, count, share in ((trunk, 34_000, 1), (mantle, 60_000, 1), (skirt, 52_000, 1), (arm_r, 9_000, 1), (arm_l, 16_000, 1), (head_roots, 14_000, 1),
                           (staff, 7_000, 1)):
    v, n = before[part]
    grow(moss, v, n, mossy, count, -.1, .009, .022, .0025, .9)
    grow(moss, v, n, mossy, count // 22, .35, .030, .065, .0022, .45)
for part, count in ((trunk, 120), (skirt, 420), (arm_r, 70), (arm_l, 90), (mantle, 180), (head_roots, 90), (staff, 80)):  # Rootlets.
    v, n = before[part]
    for i in rng.integers(len(v), size=count):
        p, d = v[i], n[i]
        if p[2] < .05 or min(np.linalg.norm(p - q) for q in (HEAD + [0, .15, 0], (-.70, .50, 2.02), (.53, .37, 1.75))) < .19:
            continue
        size = pick(.03, .12)
        b = unit(np.cross(d, rng.normal(size=3)))
        part.tube([p, p + d * size * .3, p + (d * .5 + b * .4) * size, p + (d * .4 + b * .9 - at(0, 0, .4)) * size],
                  [.0042, .0036, .0024, .0006], sides=6, step=.012)
for p in hung:
    for _ in range(10):
        tuft(lichen, p[int(pick(3, len(p) - 1))], 7, .10, .34, .022, .0025)
    tuft(lichen, p[-1], 8, .08, .26, .012, .0025)
for _ in range(60):
    line = tips[rng.integers(len(tips))]
    tuft(lichen, line[int(pick(.08, .78) * len(line))], 10, .05, .26, .009, .0017)
for part, count in ((arm_l, 46), (arm_r, 30)):
    v, n = before[part]
    low = v[(n[:, 2] < -.3) & (np.abs(v[:, 0]) < .62)]
    for i in rng.integers(len(low), size=count):
        tuft(lichen, low[i], 8, .06, .24, .010)
for x in np.linspace(-.095, .095, 45):  # A beard from under the mask.
    tuft(beard, HEAD + at(x, .135 - 6 * x * x, -.215 + 3.5 * x * x), 22, .14, .46 - 1.7 * abs(x), .008, .0014)
say("grown")

# --- Materials -------------------------------------------------------------


def patina():
    """Bronze that is green in its hollows and worn bright on its ridges."""
    s = court.Shader("Mask")
    pos = s.geometry("Position")
    open_ = s.ramp(s.cavity(.018), (.45, 0.), (.95, 1.))
    ridge = s.ramp(s.geometry("Pointiness"), (.50, 0.), (.56, 1.))
    blotch, fine = s.noise(pos, 17, 8, rough=.68), s.noise(pos, 120, 6)
    green = s.mix(s.noise(pos, 45, 6), (.020, .105, .085), (.100, .260, .200))
    brown = s.mix(fine, (.055, .026, .010), (.120, .062, .022))
    crust = s.mix(s.ramp(blotch, (.42, 0.), (.60, 1.)), brown, green)
    bare = s.math("MULTIPLY", s.math("MAXIMUM", s.ramp(blotch, (.38, 1.), (.50, 0.)), ridge), open_)
    c = s.mix(bare, crust, (.52, .29, .095))
    c = s.mix(s.ramp(s.cavity(.03), (.15, .85), (.7, 0.)), c, (.008, .012, .009))
    s.set(Base_Color=c, Metallic=s.math("ADD", .25, s.math("MULTIPLY", bare, .75)), Roughness=s.mix(bare, (.72,) * 3, (.30,) * 3))
    s.bump(s.math("ADD", s.math("MULTIPLY", blotch, .8), fine), .0022)
    return s.m


for name in list(bpy.data.objects.keys()):
    bpy.data.objects.remove(bpy.data.objects[name])
bark, gold = court.bark(fires), court.metal("Bronze", (.40, .22, .075), (.024, .075, .058), .47)
moss_ = court.leafy("Moss", (.014, .030, .005), (.050, .080, .011), (.140, .165, .026), .15)
lichen_ = court.leafy("Lichen", (.055, .070, .034), (.120, .140, .070), (.230, .240, .140), .1)
fire = court.fire()
for parts, material in [
    ([*rooted], bark), ([bone], court.old_bone()), ([antlers], court.horn()), ([mask], patina()),
    ([mask_trim], court.metal("Cord", (.62, .37, .12), (.030, .110, .085), .40)), ([bronze, staff_things], gold),
    ([iron], court.metal("Iron", (.30, .29, .28), (.060, .024, .011), .47)),
    ([dark], court.plain("Dark", (.006, .004, .003), .95)), ([wood], court.plain("Wood", (.075, .045, .026), .8)),
    ([moss], moss_), ([lichen, beard], lichen_), ([heart, head_fire, staff_fire], fire),
]:
    for part in parts:
        part.build(material)

if "--" in sys.argv:
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1], compress=True)
    say("saved")
