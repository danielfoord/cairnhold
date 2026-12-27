"""The round shield: boards with a rim of brass, a bridge with a gatehouse over two waves on
its face, and a strap and a grip behind it.

In its own space: x along the forearm, y up, and z out of its face.
"""

import numpy as np

import stance as S
from kit import TAU, carve, noise, smax, spline, unit
from shapes import dome, lathe, move, quads, ramp, ribbon, sew

R = S.SHIELD_R
FRAME = np.stack([S.SHIELD_ALONG, S.SHIELD_UP, S.SHIELD_OUT], 1)
THICK = .0105


def dish(x, y):
    """How far out the face is."""
    return -.062 * (x * x + y * y) / (R * R)


def local(p):
    return (np.asarray(p, float) - S.SHIELD) @ FRAME


def in_place(parts):
    for part in parts:
        move(part, FRAME, S.SHIELD)


# --- The device ----------------------------------------------------------------

def box(x, y, cx, cy, w, h):
    a, b = np.abs(x - cx) - w, np.abs(y - cy) - h
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0)


def arch(x, y, cx, foot, half, tall):
    """An opening with a round top."""
    top = foot + tall
    return np.where(y > top, np.hypot(x - cx, y - top) - half, np.maximum(np.abs(x - cx) - half, foot - y))


def deck(x):
    return .058 - .55 * x * x


def bridge(x, y):
    d = np.maximum(np.abs(y - (deck(x) - .067)) - .067, np.hypot(x, y) - R + .024) * .93
    for cx, half, tall in ((0, .062, .040), (-.158, .050, .024), (.158, .050, .024), (-.292, .044, .006), (.292, .044, .006)):
        d = np.maximum(d, -arch(x, y, cx, deck(cx) - .150, half, tall))
    return d


def gatehouse(x, y):
    """It stands on the bridge, with a door and battlements."""
    tower = np.maximum(box(x, y, 0, .115, .064, .066), -box(x, y, 0, .186, .013, .020))
    tower = np.minimum(tower, box(x, y, 0, .164, .077, .007))
    for s in (-1, 1):
        tower = np.minimum(tower, box(x, y, s * .064, .180, .013, .018))
    tower = np.maximum(tower, -box(x, y, 0, .192, .013, .012))
    tower = np.maximum(tower, -arch(x, y, 0, .070, .026, .036))
    return tower


def waves(x, y):
    d = np.full(np.shape(x), 9.)
    for at, shift in ((-.158, 0.), (-.258, np.pi)):
        line = at + .021 * np.sin(x * TAU / .205 + shift)
        steep = np.sqrt(1 + (.021 * TAU / .205 * np.cos(x * TAU / .205 + shift)) ** 2)
        d = np.minimum(d, np.abs(y - line) / steep - .0165)
    return np.maximum(d, np.hypot(x, y) - R + .034)


def boards(r, rows):
    """A grid of points for each board, how far they are from its edges, and which board it is."""
    cuts = -.300 + .088 * np.arange(-1, 9)
    cuts = np.r_[-r * .9999, cuts[np.abs(cuts) < r - .012], r * .9999]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        x = np.r_[a, a + .0012, a + .0028, np.linspace(a + .007, b - .007, 9), b - .0028, b - .0012, b]
        y = np.linspace(-1, 1, rows)[:, None] * np.sqrt(r * r - x * x)
        x = np.broadcast_to(x, y.shape)
        yield x, y, np.minimum(x - a, b - x), i


def face(part):
    """The boards in front, and the raised work. `k` is 1 where it's ivory and 2 for brass paint."""
    for x, y, near, _ in boards(R, 190):
        z = dish(x, y) + (noise(np.stack([x, y, 0 * x], -1), 16) - .5) * .0014 - .0012 * (1 - ramp(near, 0, .0024))
        part.add(np.stack([x, y, z], -1).reshape(-1, 3), quads(*x.shape), np.stack([x, y, np.hypot(x, y) / R], -1).reshape(-1, 3), 0.)

    def raised(shape, high):
        def solid(p):
            x, y = p[..., 0], p[..., 1]
            return smax(shape(x, y), np.abs(p[..., 2] - dish(x, y)) - high - (noise(p, 60) - .5) * .0006, .0022)
        return solid

    flow = lambda p: np.stack([p[:, 0], p[:, 1], np.hypot(p[:, 0], p[:, 1]) / R], -1)
    carve((-R, -.12, -.08), (R, .08, .012), .0026, raised(bridge, .0042), part, k=1., flow=flow)
    carve((-.09, .03, -.02), (.09, .21, .014), .0022, raised(gatehouse, .0062), part, k=2., flow=flow)
    carve((-R, -.31, -.08), (R, -.12, .012), .0026, raised(waves, .0036), part, k=1., flow=flow)
    # A parapet along the bridge, in gold.
    for s in (-1, 1):
        x = s * np.linspace(.080, R - .030, 60)
        y = deck(x) + .001
        part.tube(np.stack([x, y, dish(x, y) + .0040], -1), [.0048, .0048], sides=10, step=.004, ridge=.03, k=2.)
    in_place([part])


# --- What holds it -------------------------------------------------------------

def build(parts):
    back, iron, brass, leather, pad = (parts[n] for n in ("Back", "Iron", "Brass", "Leather", "Pad"))
    for x, y, near, i in boards(R * .985, 170):
        z = dish(x, y) - THICK + .0022 * (1 - ramp(near, 0, .0028)) + (noise(np.stack([x, y * .08, 0 * x + i], -1), 30) - .5) * .0016
        back.add(np.stack([x, y, z], -1).reshape(-1, 3), quads(*x.shape)[:, ::-1], np.stack([x + i * 1.37, y + i * .7, 0 * x], -1).reshape(-1, 3), 0.)
    # The rim: folded over the edge, hammered, and nailed.
    turn = np.linspace(0, TAU, 420, False)
    section = np.array([(-.030, .0022), (-.029, .0040), (-.016, .0052), (-.004, .0062), (.0035, .0040), (.0050, -.0050), (.0035, -.0140), (-.004, -.0165), (-.017, -.0150), (-.0185, -.0130)])
    section = spline(section, 26)
    q = []
    for along, out in section:
        a = R + along + (noise(np.stack([np.cos(turn) * 4, np.sin(turn) * 4, 0 * turn], -1), 1.) - .5) * .0022
        q.append(np.stack([np.cos(turn) * a, np.sin(turn) * a, dish(a, 0) + out + (noise(np.stack([np.cos(turn) * 13, np.sin(turn) * 13, 0 * turn + along * 90], -1), 1.) - .5) * .0011], -1))
    brass.add(np.array(q).reshape(-1, 3), quads(26, 420, True), np.array(q).reshape(-1, 3), 0.)
    for a in np.linspace(0, TAU, 28, False) + .05:
        p = np.array([np.cos(a), np.sin(a), 0]) * (R - .016)
        dome(brass, p + [0, 0, dish(p[0], p[1]) + .0050], (np.cos(a) * .25, np.sin(a) * .25, 1), .0062, .6, 14)
    behind = lambda x, y: dish(x, y) - THICK
    # Two bars across the boards.
    for y0 in (.175, -.150):
        x = np.linspace(-1, 1, 60) * np.sqrt((R - .022) ** 2 - y0 * y0)
        ribbon(iron, np.stack([x, 0 * x + y0, behind(x, y0) - .0012], -1), (0, 0, -1), .0260, .0032)
        for a in np.linspace(-.9, .9, 8):
            dome(iron, (a * x[-1], y0, behind(a * x[-1], y0) - .0028), (0, 0, -1), .0052)
    # The grip: wood wrapped in leather, on an iron bow that is nailed to the boards.
    g = local(S.GRIP[-1])
    up = np.array([0, 1., 0])
    s = np.linspace(-.0560, .0560, 90)
    lathe(leather, g, up, np.c_[s, S.GRIP_R[-1] - .0008 + .0010 * np.sin(s * TAU / .0072) - .003 * np.abs(s / .056) ** 6], 26, first=(1, 0, 0))
    for e in (-1, 1):
        far = g[1] + e * .118
        bow = [g + up * e * .040, g + up * e * .060, g + up * e * .074 + [0, 0, .010], (g[0], g[1] + e * .084, behind(g[0], far) - .012), (g[0], g[1] + e * .096, behind(g[0], far) - .0035), (g[0], far + e * .020, behind(g[0], far) - .0030)]
        iron.tube(bow, [.0075, .0070, .0062, .0062, .0075, .0085], sides=14, step=.003, ridge=.04, wide=((1, 0, 0), 1.25))
        for y in (.104, .126):
            dome(iron, (g[0], g[1] + e * y, behind(g[0], g[1] + e * y) - .0085), (0, 0, -1), .0050)
    # The strap round the forearm, and a pad for it.
    a, b = local(S.ELBOW[-1]), local(S.WRIST[-1])
    way = unit(b - a)
    c = a + way * .095
    side = unit(np.cross([0, 0, 1.], way))
    side = side * np.sign(side[1])
    lift = np.array([0, 0, 1.])
    tall, deep = .0625, .0665
    ring = [c + side * .118 + lift * 0, c + side * .092, c + side * (tall + .010) - lift * .004, c + side * tall * .86 - lift * deep * .66, c + side * .030 - lift * deep,
            c - side * .030 - lift * deep, c - side * tall * .86 - lift * deep * .66, c - side * (tall + .010) - lift * .004, c - side * .092, c - side * .118]
    ring = np.array(ring)
    for i, off in ((0, .0030), (1, .0036), (2, .018), (7, .018), (8, .0036), (9, .0030)):
        ring[i, 2] = behind(ring[i, 0], ring[i, 1]) - off
    line = spline(ring, 130)
    ribbon(leather, line, unit(line - c - [0, 0, .02]), .0460, .0042, 0.)
    n = np.cross(np.gradient(line, axis=0), way)
    n = unit(n) * np.sign((unit(n) * (line - c)).sum(-1))[:, None]
    for e in (-1, 1):
        sew(leather, (line + way * e * .0190 + n * .0021)[8:-8], n[8:-8], .0080, .0009, 2.)
    for end in (0, 9):
        for e in (-1, 1):
            p = ring[end] * .75 + ring[1 if end == 0 else 8] * .25 + way * e * .012
            dome(iron, (p[0], p[1], behind(p[0], p[1]) - .0055), (0, 0, -1), .0060)

    def cushion(p):
        q = p - (c + way * .045)
        u, v = q @ way, q @ side
        puff = .0125 + .0022 * np.abs(np.cos(u * TAU / .062)) ** .5
        flat = (np.maximum(np.abs(u) / .125, 1e-6) ** 5 + np.maximum(np.abs(v) / .068, 1e-6) ** 5) ** .2 - 1
        return smax(flat * .06, np.abs(p[..., 2] - behind(p[..., 0], p[..., 1]) + .006) - puff * np.clip(1 - np.clip(flat + 1, 0, 1) ** 6 * .6, .2, 1), .006)

    middle = c + way * .045
    carve((middle[0] - .14, middle[1] - .10, -.075), (middle[0] + .14, middle[1] + .10, .0), .0022, cushion, pad)
    in_place(parts.values())
