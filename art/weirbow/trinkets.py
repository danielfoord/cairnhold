"""What hangs from their belts: floats and a knife, a coil of line with hooks, a wooden duck to call others
down, or a net rolled up; and the pot of embers for burning arrows. All of it is on the upright trunk."""

import numpy as np

from cloth import rumple
from garb import OFF, UP, cork, hang, ring
from kit import TAU, carve, egg, noise, rod, say, smax, smin, spline, unit
from shapes import dome, lathe, outward, ramp, ribbon, sheet
from stance import at


def loop(leather, turn, wide, low):
    """A loop over the belt. Gives back where it ends below."""
    p, n, t = hang(turn, 0, OFF + .0058)
    line = spline([p - UP * low + n * .004, p - UP * .032 + n * .001, p, p + UP * .026, p + UP * .032 - n * .006], 50)
    ribbon(leather, line, np.cross(t, unit(np.gradient(line, axis=0))) * np.sign(np.cross(t, UP) @ n), wide, .0036, 1.)
    return p - UP * low, n, t


def cord(part, points, r, n=60):
    part.tube(spline(points, n), [r, r], sides=7, step=.004, ridge=.25)


def floats(corks, dyed, line, leather):
    """Net floats on a cord, striped so that they show on the water."""
    p, n, t = loop(leather, 38, .022, .036)
    c = p + n * .030
    for i, (dx, dz, r) in enumerate(((-.018, -.040, .0270), (.024, -.074, .0290), (-.014, -.116, .0275))):
        q = c + t * dx + UP * dz + n * (.004 + .004 * i)
        axis = unit(t * (.9 - .5 * i) + UP * (.3 + .5 * i) + n * .3)
        s = np.linspace(-np.pi / 2, np.pi / 2, 26)
        shape = np.c_[np.sin(s) * r * 1.12, np.maximum(np.cos(s) * r, .0004)]
        lathe(corks, q, axis, shape, 30, rough=.0014)
        near = np.abs(shape[:, 0]) < r * .34
        lathe(dyed, q, axis, np.c_[shape[near, 0], shape[near, 1] + .0009], 30)
        cord(line, [p + n * .006, c * .6 + q * .4 + n * .010 - UP * .004, q + axis * r * 1.1], .0022)
        cord(line, [q - axis * r * 1.05, q - axis * r * 1.25 - UP * .004, q - axis * r * 1.2 - UP * .012], .0026, 12)
    say("floats")


def knife(steel, wood, leather, gold):
    """A short broad blade for gutting, in a sheath behind the hip."""
    p, n, t = loop(leather, -62, .028, .045)
    c = p + n * .016 - UP * .010
    down = unit(-UP + t * .24 + n * .06)
    wide = unit(t - down * (t @ down))
    flat = np.cross(down, wide)
    m = np.stack([wide, down, flat], 1)

    def sheath(q):
        x, y, z = np.moveaxis((q - c) @ m, -1, 0)
        w = np.interp(y, [0, .03, .11, .150, .168], [.0200, .0205, .0175, .0100, .0020])
        d = smax(((np.abs(x) / w) ** 2.2 + (np.abs(z) / .0085) ** 2.2) ** (1 / 2.2) - 1, -1., .01) * .0085
        return smax(smax(d, y - .166, .003), -y, .002) + (noise(q, 90) - .5) * .001

    carve(c - .19, c + .19, .0022, sheath, leather)
    s = np.linspace(0, 1, 30)
    lathe(wood, c - down * .008, -down, np.c_[np.r_[0, s * .098, .099], np.r_[.002, .0125 + .0020 * np.cos(s * 9) + .0030 * (s > .85), .002]], 22, squash=(1.2, .8), first=wide)
    lathe(gold, c - down * .004, -down, [(-.004, .0100), (-.003, .0165), (.004, .0165), (.006, .0110)], 24, squash=(1.2, .8), first=wide)
    lathe(gold, c + down * .150, down, [(-.010, .0120), (.000, .0105), (.012, .0060), (.020, .0010)], 20, squash=(1., .8), first=wide)
    dome(steel, c - down * .107, -down, .0052)


def coil(line, corks, steel, leather):
    """A long line, coiled, and a cork with hooks in it."""
    p, n, t = loop(leather, 36, .024, .034)
    c = p + n * .018 - UP * .062
    a = np.linspace(0, TAU, 90)
    for i in range(9):
        r = .052 + .0040 * np.sin(i * 2.4)
        q = c + n * (.0075 * (i % 3) - .002) + t * .004 * np.cos(i * 2.9) + UP * .003 * np.sin(i * 1.7)
        line.tube(q + t * np.cos(a)[:, None] * r * .74 + UP * np.sin(a)[:, None] * r * 1.18 + n * (.005 * np.sin(a * 2 + i))[:, None], [.0032, .0032], sides=7, step=.004, ridge=.25)
    for i in range(5):  # Bound at the top.
        ring(line, c + UP * (.052 + .0050 * i - .008) + n * .006, unit(UP + t * .1), .0150, .0030)
    q, m, u = hang(14, .060, OFF + .024)
    cord(line, [hang(16, 0, OFF + .010)[0], q + UP * .030 + m * .004, q + UP * .016], .0022, 30)
    cork(corks, q, UP, .0170, .040)
    for i in range(6):
        w = i * 1.05 + .3
        out = unit(m * np.cos(w) + u * np.sin(w))
        b = q + out * .0165 + UP * (.010 - .007 * (i % 3))
        steel.tube(spline([b, b + out * .010 + UP * .002, b + out * .015 - UP * .009, b + out * .008 - UP * .018, b + out * .002 - UP * .012], 24), [.0011, .0013, .0004], sides=6, step=.002, ridge=0)


def duck(wood, dark, bill_, line, leather):
    """A duck of painted wood, that swims among the reeds and calls others down."""
    p, n, t = loop(leather, 156, .022, .036)
    c = p + n * .064 - UP * .098
    ahead = unit(t * -.86 + UP * .42 + n * .10)
    up = unit(UP * .9 + n * .35 - ahead * ((UP * .9 + n * .35) @ ahead))
    m = np.stack([np.cross(ahead, up), ahead, up], 1)
    place = lambda q: (q - c) @ m

    def body(q):
        r = place(q)
        d = egg(r, (0, 0, 0), (.0440, .0830, .0360))
        d = smin(d, egg(r, (0, -.078, .016), (.0200, .0290, .0110)), .020)  # The tail.
        d = smax(d, -.0270 - r[..., 2], .004)  # Flat below.
        d = smin(d, rod(r, (0, .056, .020), (0, .070, .052), .0200, .0165), .016)
        d = smin(d, egg(r, (0, .078, .066), (.0200, .0255, .0200)), .006)
        d = d + .0016 * np.exp(-((r[..., 2] - .004 - .16 * r[..., 1]) / .0014) ** 2) * (r[..., 1] < .042) * (r[..., 1] > -.075)
        return d + (noise(q * 1., 70) - .5) * .0016

    def tone(q):
        """Pale below, slate on the wings, and a dark head with a white ring round the neck."""
        x, y, z = np.moveaxis(place(q), -1, 0)
        back = .78 - .62 * ramp(z - .16 * y, .002, .007)
        return np.where((y > .046) & (z > .036), np.where(z < .046, 1., .0), back)

    carve(c - .125, c + .125, .0022, body, wood, k=tone, flow=place)
    beak = lambda q: smin(egg(place(q), (0, .107, .060), (.0105, .0190, .0042)), egg(place(q), (0, .096, .064), (.0085, .0110, .0075)), .006)
    carve(c - .125, c + .125, .0018, beak, bill_)
    for s in (-1, 1):
        dome(dark, c + m @ at(s * .0172, .0860, .0715), m @ at(s, .25, .2), .0030, .8, 12)
    neck = c + m @ at(0, .064, .036)
    ring(line, neck, m @ unit(at(0, .5, 1)), .0215, .0026)
    cord(line, [neck + m @ at(0, -.021, .006), c * .5 + p * .5 + n * .012, p + n * .005], .0024)
    cord(line, [c + m @ at(0, -.050, .034), c * .4 + p * .6 - n * .004, p + n * .003], .0024)
    say("duck")


def net(rope, corks, leather):
    """A net rolled round itself, tied to the belt behind the right hip, with its floats."""
    angles = np.linspace(76, -8, 60)
    line = np.array([hang(a, .046 + .016 * np.sin((a - 34) / 42 * np.pi / 2) ** 2, OFF + .036)[0] for a in angles])
    way = unit(np.gradient(line, axis=0))
    side = unit(np.cross(way, UP))
    top = np.cross(side, way)
    u = np.linspace(0, 1, 60)
    r = .0400 * np.clip(np.sin(np.pi * np.clip(u * .96 + .02, 0, 1)), 0, 1) ** .32 * (1 - .20 * np.exp(-((u - .22) / .03) ** 2) - .20 * np.exp(-((u - .78) / .03) ** 2))
    th = np.linspace(0, TAU, 72, False)
    core = line[:, None] + (side[:, None] * np.cos(th)[:, None] + top[:, None] * np.sin(th)[:, None]) * r[:, None, None]
    core = rumple(core, True, .05, .02, .006, 1., lean=9., seed=3)
    sheet(rope, core, outward(core, True, core.mean(1, keepdims=True)), .0010, True, back=False, k=-1.)
    for i in range(16):  # Its meshes.
        for e in (-1, 1):
            w = i * TAU / 16 + e * u * 5.2 + .25 * np.sin(u * 11 + i)
            q = line + (side * np.cos(w)[:, None] + top * np.sin(w)[:, None]) * (r + .0026)[:, None]
            rope.tube(q[2:-2], [.0019, .0019], sides=5, step=.006, ridge=.2)
    for f in (.22, .78):
        i = int(f * 59)
        for d in (-.006, 0, .006):
            ring(rope, line[i] + way[i] * d, way[i], r[i] + .0050, .0032)
        q, n = line[i], unit(line[i] * [1, 1, 0] - at(0, -.014, 0))
        b = hang(angles[i], 0, OFF + .006)[0]
        ribbon(leather, spline([q - n * .030 - UP * .040, q + n * .040 - UP * .012, q + n * .030 + UP * .030, b + UP * .030 + n * .004, b + UP * .034 - n * .008], 50), unit(n + UP * .3), .0200, .0036, 1.)
    for i, w in ((8, .5), (16, 1.3), (27, .4), (37, 1.2), (50, .6)):
        q = line[i] + (unit(line[i] * [1, 1, 0]) * np.cos(w) - UP * np.sin(w) * .8) * (r[i] + .010)
        cork(corks, q, unit(way[i] + UP * .3 * np.sin(i)), .0150, .030, 18)
    say("net")


def tongue(part, base, high, wide, lean=(0, 0, 0), seed=0.):
    """One tongue of flame, that goes up from a point."""
    t = np.linspace(0, 1, 22)
    sway = np.stack([noise(np.stack([t * 2.2 + seed + i * 5, 0 * t, 0 * t], -1), 1.) - .5 for i in (0, 1)], -1)
    c = np.asarray(base) + UP * (high * t)[:, None] + np.asarray(lean, float) * (high * t ** 1.6)[:, None] + np.c_[sway * (high * .75 * t)[:, None], 0 * t]
    r = wide * np.sin(np.pi * np.clip(t * .93 + .06, 0, 1) ** .62) ** .9 * (1 - .35 * t) + .0004
    th = np.linspace(0, TAU, 14, False)
    v = c[:, None] + np.stack([np.cos(th)[None] * r[:, None], np.sin(th)[None] * r[:, None], 0 * r[:, None] * th[None]], -1)
    i, j = np.arange(21)[:, None] * 14, np.arange(14)[None]
    f = np.stack([i + j, i + (j + 1) % 14, i + 14 + (j + 1) % 14, i + 14 + j], -1).reshape(-1, 4)
    part.add(v.reshape(-1, 3), f, v.reshape(-1, 3), np.repeat(t, 14))


def blaze(part, base, size, count=6, seed=0, lean=(0, 0, 0)):
    """A small fire."""
    own = np.random.default_rng(seed + 40)
    tongue(part, base, size, size * .165, lean, seed)
    for i in range(count):
        a, r = i * TAU / count + own.uniform(0, 1), size * own.uniform(.10, .20)
        tongue(part, np.asarray(base) + at(np.cos(a) * r, np.sin(a) * r, -size * .05), size * own.uniform(.42, .85), size * own.uniform(.065, .115), lean, seed + i * 3.1)


POT = dict(turn=-30, low=.150, off=.054, r=.0680)


def pot(gold, iron, coals, leather):
    """A pot with holes that hangs from three chains, full of embers. Gives back where its fire is."""
    p, n, t = loop(leather, POT["turn"], .030, .040)
    c = hang(POT["turn"], POT["low"] + .040, OFF + POT["off"])[0]
    r = POT["r"]
    a, b = t, n

    def shell(q):
        x, y, z = (q - c) @ a, (q - c) @ b, q[..., 2] - c[2]
        d = egg(np.stack([x, y, z], -1), (0, 0, 0), (r, r, r * .92))
        turn, far = np.arctan2(y, x), np.hypot(x, y)
        d = smax(np.abs(d) - .0024, z - .036, .002)
        for z0, count, shift, size in ((.010, 9, 0., .0120), (-.022, 9, .5, .0105)):
            w = ((turn / TAU * count + shift) % 1. - .5) * TAU / count * far
            h = z - z0
            drop = np.hypot(w * (1 + .9 * np.clip(h / size, 0, 1.5)), h * .72) - size * .80
            d = smax(d, -drop, .0016)
        rim = np.hypot(far - r * .87, z - .038) - .0055
        foot = smax(np.abs(far - .030) - .004, np.abs(z + r * .92) - .008, .002)
        return np.minimum(np.minimum(d, rim), foot)

    carve(c - r * 1.25, c + r * 1.25, .0020, shell, gold)
    mound = lambda q: smax(egg(q, c + at(0, 0, -.004), (r * .90, r * .90, r * .82)), q[..., 2] - c[2] - .030 + (noise(q, 55) - .5) * .026 + 6 * ((q[..., :2] - c[:2]) ** 2).sum(-1), .004) + (noise(q, 100) - .5) * .006
    carve(c - r, c + r, .0028, mound, coals, k=lambda q: np.clip(.55 + .45 * noise(q, 40) + ramp(q[..., 2] - c[2], -.03, .03) * .35, 0, 1))
    top = p + n * .020 + UP * .002
    ring(iron, top, t, .0125, .0030)
    for w in (.5, .5 + TAU / 3, .5 + 2 * TAU / 3):
        q = c + (a * np.cos(w) + b * np.sin(w)) * r * .87 + UP * .040
        links = 7
        for i in range(links):
            m = q + (top - q) * (i + .5) / links
            along = unit(top - q)
            x = unit(np.cross(along, at(.2, .9, .1)))
            y = np.cross(along, x)
            x, y = (x, y) if i % 2 else (y, x)
            s = np.linspace(0, TAU, 24)
            long = np.linalg.norm(top - q) / links * .68
            iron.tube(m + along * (np.sin(s) * long)[:, None] + x * (np.cos(s) * .0052)[:, None], [.0017, .0017], sides=6, step=.002, ridge=0)
    say("pot")


def fire_at():
    """Where the fire in the pot is, on the upright trunk."""
    return hang(POT["turn"], POT["low"] + .040, OFF + POT["off"])[0] + at(0, 0, .034)
