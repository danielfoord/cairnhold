"""The quiver: a wide basket woven like an eel trap, slung on the back, with a thick bunch of arrows
standing out of it. It is made on the upright trunk and keeps its shape."""

import numpy as np

import bow
import stance as S
from kit import TAU, noise, rng, say, spline, unit
from shapes import dome, lathe, move, ribbon
from stance import at

LOW, HIGH = at(-.150, -.228, .990), at(.135, -.272, 1.512)  # The middle of its bottom and of its mouth.
AXIS = unit(HIGH - LOW)
LONG = np.linalg.norm(HIGH - LOW)
SIDE = unit(np.cross(AXIS, at(0, -1, 0)))
OUT = np.cross(SIDE, AXIS) * np.sign(np.cross(SIDE, AXIS) @ at(0, -1, 0))  # Away from the back.
SHAPE = spline([(-.02, .038, 0), (.04, .050, 0), (.16, .068, 0), (.34, .088, 0), (.54, .0985, 0), (.72, .0945, 0), (.86, .0840, 0), (.93, .0850, 0), (1.0, .1060, 0)], 200)
FLAT = .86


def radius(t):
    return np.interp(t, SHAPE[:, 0], SHAPE[:, 1])


def around(t, turn, more=0.):
    r = radius(t) + more
    return LOW + AXIS * (np.asarray(t) * LONG)[..., None] + SIDE * (np.cos(turn) * r)[..., None] + OUT * (np.sin(turn) * r * FLAT)[..., None]


def matrix():
    """How it hangs in the pose that was taken."""
    c = at(0, -.15, 1.27)
    f = S.frame_at(c)
    return f, S.put(c) - f @ c


def basket(willow, dyed, rope, lining, wood, leather, brass):
    stakes, rows = 20, 62
    turn = np.linspace(0, TAU, 121)
    for i in range(rows):
        t = .02 + .955 * i / (rows - 1)
        wild = (noise(np.stack([np.cos(turn) * 2, np.sin(turn) * 2, 0 * turn + i * 1.7], -1), 1.) - .5) * .0042
        weave = .0036 * np.cos(turn * stakes / 2 + np.pi * (i % 2))
        line = around(t + wild, turn, weave + .0010 * np.sin(turn + i))
        teal = 24 <= i <= 30 or i in (20, 34)
        (dyed if teal else willow).tube(line, [.0042, .0040], sides=6, step=.0060, ridge=.10, k=.35 + .5 * rng.random())
    for j in range(stakes):
        t = np.linspace(-.01, .985, 40)
        willow.tube(around(t, np.full(40, j * TAU / stakes)), [.0038, .0044, .0044, .0036], sides=7, step=.010, ridge=.08, k=.25)
    # The mouth is bound with rope, over a hoop.
    n = 260
    turn = np.linspace(0, TAU, n)
    for phase in (0, np.pi):
        line = around(np.full(n, .995) + .010 * np.cos(turn * 26 + phase), turn, .0060 * np.sin(turn * 26 + phase))
        rope.tube(line, [.0078, .0078], sides=8, step=.0045, ridge=.12)
    for t in (.32, .76):
        line = around(np.full(90, t), np.linspace(0, TAU, 90), .0085)
        leather.tube(line, [.0058, .0058], sides=10, step=.006, ridge=.05, k=0.)
    profile = [(t * LONG, max(radius(t) - .0070, .004)) for t in np.linspace(.02, .985, 30)]
    lathe(lining, LOW, AXIS, profile, 40, squash=(1, FLAT), first=SIDE)
    lathe(lining, LOW, AXIS, [(.70 * LONG, .0005), (.70 * LONG, .088)], 40, squash=(1, FLAT), first=SIDE)
    # A wooden plug with a loop of rope closes the small end, as on a trap.
    lathe(wood, LOW, -AXIS, [(-.012, .030), (.000, .0420), (.010, .0440), (.026, .0410), (.034, .0300), (.040, .0100), (.041, .0005)], 30, rough=.001, squash=(1, FLAT), first=SIDE)
    ring = LOW - AXIS * .050 + SIDE * np.cos(np.linspace(0, TAU, 40))[:, None] * .016 - AXIS * np.sin(np.linspace(0, TAU, 40))[:, None] * .022
    rope.tube(ring, [.0045, .0045], sides=8, step=.003, ridge=.25)
    # Tabs that the strap is buckled to.
    for t, turn_ in ((.90, -.55), (.12, np.pi + .55)):
        c = around(np.full(1, t), np.full(1, turn_), .012)[0]
        out = unit(c - (LOW + AXIS * t * LONG))
        s = np.linspace(-.045, .045, 16)
        ribbon(leather, c + AXIS * s[:, None], out, .034, .0045, 1.)
        for e in (-.034, .034):
            dome(brass, c + AXIS * e + out * .0024, out, .0052)
    say("basket")


def bunch(count, spread, seed):
    """Where arrows stand: how far each comes out, and its matrix from the arrow's space."""
    own = np.random.default_rng(seed)
    a = np.arange(count) * 2.39996
    r = spread * np.sqrt((np.arange(count) + .5) / count)
    for i in range(count):
        c = HIGH + SIDE * np.cos(a[i]) * r[i] + OUT * np.sin(a[i]) * r[i] * FLAT
        lean = AXIS + (SIDE * np.cos(a[i]) + OUT * np.sin(a[i])) * r[i] * 1.9 + own.normal(size=3) * .028
        way = unit(lean)
        x = unit(np.cross(way, at(np.cos(i * 1.9), np.sin(i * 1.9), .2)))
        yield i, c, way, x, own


def arrows(wood, silk, feathers, count=17):
    """Point down, so that a great bunch of pale feathers stands behind their right shoulder."""
    for i, c, way, x, own in bunch(count, .066, 8):
        out = own.uniform(.155, .245) - .0004 * i
        turn = np.stack([x, -way, np.cross(x, -way)], 1)
        shift = c + way * out
        first = {p: len(p.v) for p in (wood, silk, feathers)}
        bow.shaft(wood, silk, long=.32)
        bow.feathering(feathers, low=.022, long=.150, high=.031, first=own.uniform(0, 2), k=(.02, .02, -2. if i % 3 else .55), splay=.004)
        for p, n in first.items():
            move(p, turn, shift, n)
    say("arrows")


def pitch_arrows(wood, iron, coals, collar, count=13):
    """Point up: a cluster of heads bound in cloth and pitch, that smoulder in a collar of iron."""
    for i, c, way, x, own in bunch(count, .070, 9):
        out = own.uniform(.105, .180)
        turn = np.stack([x, way, np.cross(x, way)], 1)
        first = {p: len(p.v) for p in (wood, iron, coals)}
        lathe(wood, (0, -.30, 0), (0, 1, 0), [(0, .0005), (0, .0055), (.31, .0055), (.31, .0005)], 10)
        firehead(coals, iron, 0., own.uniform(0, 9))
        for p, n in first.items():
            move(p, turn, c + way * out, n)
    turn = np.linspace(0, TAU, 80)
    for t, r in ((1.010, .012), (.965, .002)):
        collar.tube(around(np.full(80, t), turn, r), [.0062, .0062], sides=10, step=.006, ridge=.12)
    say("pitch arrows")


def firehead(coals, iron, y, seed):
    """Cloth wound round the shaft in pitch, burning, with the point of the arrow in front of it. `k` is
    how hot it is."""
    n, m = 34, 22
    t = np.linspace(0, 1, n)[:, None]
    a = np.arange(m)[None] / m * TAU
    r = .0235 * np.clip(np.sin(np.pi * np.clip(t * .94 + .03, 0, 1)), 0, 1) ** .50
    lap = ((t * 5 + a / TAU) % 1.)
    r = r + .0035 * lap ** .7 * np.sin(np.pi * t) ** .5
    q = np.stack(np.broadcast_arrays(np.cos(a) * r, y - .066 + .078 * t, np.sin(a) * r), -1)
    lump = noise(q + seed, 90) - .5
    q = q + unit(q * [1, 0, 1]) * (lump * .0070)[..., None]
    i, j = np.arange(n - 1)[:, None] * m, np.arange(m)[None]
    f = np.stack([i + j, i + m + j, i + m + (j + 1) % m, i + (j + 1) % m], -1).reshape(-1, 4)
    hot = np.clip(1.2 - lap * 1.0 + lump * 1.2, 0, 1)
    coals.add(q.reshape(-1, 3), f, q.reshape(-1, 3) + seed, hot.reshape(-1))
    lathe(iron, (0, y + .004, 0), (0, 1, 0), [(0, .0060), (.008, .0080), (.020, .0085), (.044, .0045), (.060, .0004)], 8)


