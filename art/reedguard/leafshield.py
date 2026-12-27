"""The shield: tall and narrow like a leaf, ivory with a teal middle, a gold rib and veins.

It hangs from a strap over the right shoulder, and the forearm goes through one loop.
The hand reaches almost to the front edge, where it holds a loop of cord. To thrust, it lets go of
that and takes the pike, and the shield stays where it is.

In its own space: x along the forearm, y up, and z out of its face.
"""

import numpy as np

import stance as S
from kit import TAU, carve, noise, smax, spline, unit
from shapes import buckle, dome, lathe, move, quads, ramp, ribbon, sew
from stance import at

H, W = S.SHIELD_H, S.SHIELD_W
FRAME = np.stack([S.SHIELD_ALONG, S.SHIELD_UP, S.SHIELD_OUT], 1)
THICK, WIDEST = .0110, .61  # `WIDEST` is how far up it is widest, from 0 to 1.


def half(y, scale=1.):
    """Half its width at a height."""
    t = np.clip((np.asarray(y, float) / scale + H) / (2 * H), 0, 1)
    low, high = np.clip((WIDEST - t) / WIDEST, 0, 1), np.clip((t - WIDEST) / (1 - WIDEST), 0, 1)
    return W * scale * (1 - np.where(t < WIDEST, low ** 1.95, high ** 2.15)) * (1 - .10 * np.exp(-(t / .07) ** 2) - .12 * np.exp(-((1 - t) / .05) ** 2))


def dish(x, y):
    """How far out the face is. It is bent round the arm, with a ridge down the middle."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return -.048 * (x / W) ** 2 - .030 * ((y - .1) / H) ** 2 + .0100 * np.exp(-np.abs(x) / .030) - .0035 * np.sin(np.clip(np.abs(x) / W, 0, 1) * np.pi) * np.sin((y + .3 * np.abs(x)) * 21) * .55


def local(p):
    return (np.asarray(p, float) - S.SHIELD) @ FRAME


def keep_behind(p, gap):
    """Moves points of cloth or straps that would go through the shield to behind it."""
    q = local(p)
    over = (np.abs(q[..., 0]) < half(q[..., 1]) + .02) & (np.abs(q[..., 1]) < H) & (q[..., 2] > -.16)
    return p - S.SHIELD_OUT * (over * np.maximum(q[..., 2] - dish(q[..., 0], q[..., 1]) + THICK + gap, 0))[..., None]


def outline(n=500, scale=1., inset=0.):
    """Points round the edge, and which way is out of it."""
    t = (1 - np.cos(np.linspace(0, np.pi, n // 2))) / 2
    y = (-H + 2 * H * t) * scale
    x = half(y, scale)
    line = np.concatenate([np.stack([x, y], -1), np.stack([-x, y], -1)[::-1][1:-1]])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([line, line[:1]]), axis=0), axis=1))]
    at_ = np.linspace(0, far[-1], n, False)
    line = np.stack([np.interp(at_, far, np.r_[line[:, i], line[0, i]]) for i in range(2)], -1)
    way = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    for _ in range(3):
        way = way * .5 + (np.roll(way, 1, 0) + np.roll(way, -1, 0)) * .25
    out = unit(np.stack([way[:, 1], -way[:, 0]], -1))
    return line - out * inset, out


def in_place(parts):
    for part in parts:
        move(part, FRAME, S.SHIELD)


def panel(part, off, scale=1., rows=320, columns=112, flip=False, k=0.):
    """The face or the back, as a grid that narrows with the leaf."""
    y = -(np.cos(np.linspace(.02, np.pi - .02, rows))) * H * scale
    s = np.sin(np.linspace(-np.pi / 2, np.pi / 2, columns))
    x = s[None] * half(y, scale)[:, None]
    y = np.broadcast_to(y[:, None], x.shape)
    edge = half(y, scale) - np.abs(x)
    p = np.stack([x, y, dish(x, y) + off(x, y, edge)], -1)
    part.add(p.reshape(-1, 3), quads(rows, columns)[:, ::-1 if flip else 1], np.stack([x, y, edge], -1).reshape(-1, 3), k)


VEINS = [(-.40, .16), (-.27, .19), (-.13, .20), (.01, .20), (.15, .19), (.28, .16), (.39, .12)]


def vein(y0, rise, side, n=60, reach=.965):
    """A line that leaves the rib and bends up towards the edge."""
    t = np.linspace(0, 1, n)
    y = y0 + rise * t ** 1.35
    x = side * (.006 + (half(y) * reach - .006) * t)
    return x, y, t


def face(part):
    """What is painted: `k` is 0 on ivory, 1 on teal and 2 on gold. `flow` is along, up, and how far from the edge."""
    dents = lambda x, y: (noise(np.stack([x, y, 0 * x], -1), 13) - .5) * .0052 - .0075 * np.clip(noise(np.stack([x, y, 0 * x + 4], -1), 9) - .70, 0, 1) * 4
    panel(part, lambda x, y, e: dents(x, y))
    raised = lambda x, y, e: dents(x, y) + .0034 * ramp(e, 0, .0022)
    panel(part, raised, .60, 230, 76, k=1.)
    flow = lambda p: np.stack([p[..., 0], p[..., 1], half(p[..., 1]) - np.abs(p[..., 0])], -1)
    # A gold line round the teal.
    line, _ = outline(420, .60)
    q = np.c_[line, dish(*line.T) + dents(*line.T) + .0026]
    first = len(part.v)
    part.tube(np.vstack([q, q[:1]]), [.0042, .0042], sides=10, step=.004, ridge=.03, k=2.)
    # The rib, and the veins.
    y = np.linspace(-H * .985, H * .985, 220)
    q = np.stack([0 * y, y, dish(0, y) + dents(0 * y, y) + .0042], -1)
    part.tube(q, np.interp(np.linspace(0, 1, 9), [0, .12, .5, .8, 1], [.0045, .0095, .0125, .0100, .0045]), sides=16, step=.005, ridge=.03, k=2., wide=((1, 0, 0), 1.15))
    for y0, rise in VEINS:
        for s in (-1, 1):
            x, y, t = vein(y0, rise, s)
            q = np.stack([x, y, dish(x, y) + dents(x, y) + .0012 + .0030 * ramp(half(y, .60) - np.abs(x), -.002, .002)], -1)
            part.tube(q, [.0052, .0044, .0036, .0026, .0010], sides=10, step=.004, ridge=.03, k=2.)
    for i in range(first, len(part.v)):  # The gold is painted: it needs no `flow` of its own.
        part.flow[i] = flow(part.v[i])
    in_place([part])


def build(back, brass, iron, leather, pad, cord):
    panel(back, lambda x, y, e: -THICK + (noise(np.stack([x * 9, y, 0 * x], -1), 9) - .5) * .0016 - .0010 * np.exp(-((np.abs((x + .3) % .058 - .029)) / .0012) ** 2), .992, 220, 70, True)
    # The rim is folded over the edge, hammered and nailed.
    line, out = outline(640)
    section = spline(np.array([(-.0190, .0030), (-.0180, .0052), (-.0100, .0064), (-.0020, .0068), (.0040, .0040), (.0052, -.0050), (.0036, -.0150), (-.0040, -.0175), (-.0150, -.0160), (-.0165, -.0135)]), 24)
    q = []
    turn = np.linspace(0, TAU, 640, False)
    for along, z in section:
        p = line + out * (along + (noise(np.stack([np.cos(turn) * 9, np.sin(turn) * 9, 0 * turn], -1), 1.) - .5) * .0030)[:, None]
        q.append(np.c_[p, dish(line[:, 0] * .97, line[:, 1]) + z + (noise(np.stack([np.cos(turn) * 17, np.sin(turn) * 17, 0 * turn + along * 90], -1), 1.) - .5) * .0014])
    q = np.array(q)
    brass.add(q.reshape(-1, 3), quads(24, 640, True), q.reshape(-1, 3), 0.)
    for i in range(10, 640, 20):
        p = line[i] - out[i] * .0105
        dome(brass, (*p, dish(p[0] * .97, p[1]) + .0062), (out[i, 0] * .25, out[i, 1] * .25, 1), .0050, .6, 12)
    behind = lambda x, y: dish(x, y) - THICK
    # Two bars across the back.
    for y0 in (.265, -.145):
        w = half(y0) - .022
        x = np.linspace(-w, w, 60)
        ribbon(iron, np.stack([x, 0 * x + y0, behind(x, y0) - .0012], -1), (0, 0, -1), .0240, .0032)
        for a in np.linspace(-.9, .9, 6):
            dome(iron, (a * w, y0, behind(a * w, y0) - .0028), (0, 0, -1), .0050)
    # The loop that the hand holds, of cord, at the front edge.
    g = local(S.GRIP[-1])
    line = np.array([(g[0] - .012, g[1] + .112, behind(g[0] - .012, g[1] + .112) - .002), (g[0] - .006, g[1] + .086, g[2] * .55 + behind(g[0], g[1]) * .45), (g[0], g[1] + .052, g[2]), (g[0], g[1], g[2]), (g[0], g[1] - .052, g[2]),
                     (g[0] - .006, g[1] - .086, g[2] * .55 + behind(g[0], g[1]) * .45), (g[0] - .012, g[1] - .112, behind(g[0] - .012, g[1] - .112) - .002)])
    c = spline(line, 150)
    for i in range(3):
        a = np.linspace(0, 26, 150) + i * TAU / 3
        cord.tube(c + np.stack([np.cos(a), 0 * a, np.sin(a)], -1) * .0050, [.0055, .0055], sides=9, step=.003, ridge=.15)
    s = np.linspace(-.046, .046, 80)
    lathe(leather, g, (0, 1., 0), np.c_[s, S.GRIP_R[-1] - .0006 + .0008 * np.sin(s * TAU / .0070) - .003 * np.abs(s / .046) ** 6], 26, first=(1, 0, 0))
    for e in (0, -1):
        lathe(iron, line[e] - [0, 0, .002], (0, 0, -1), [(-.004, .0140), (.0, .0145), (.003, .0120), (.0045, .0060), (.0045, .0005)], 22)
    # The loop round the forearm, over the bracer, and a pad under it.
    a, b = local(S.ELBOW[-1]), local(S.WRIST[-1])
    way = unit(b - a)
    c = a + way * .134
    side = unit(np.cross([0, 0, 1.], way))
    side = side * np.sign(side[1])
    lift = np.array([0, 0, 1.])
    tall, deep = .0590, .0640
    ring = np.array([c + side * .124, c + side * .096, c + side * (tall + .010) - lift * .004, c + side * tall * .86 - lift * deep * .66, c + side * .030 - lift * deep,
                     c - side * .030 - lift * deep, c - side * tall * .86 - lift * deep * .66, c - side * (tall + .010) - lift * .004, c - side * .096, c - side * .124])
    for i, off in ((0, .0030), (1, .0036), (2, .018), (7, .018), (8, .0036), (9, .0030)):
        ring[i, 2] = behind(ring[i, 0], ring[i, 1]) - off
    line = spline(ring, 130)
    n = unit(np.cross(np.gradient(line, axis=0), way))
    n = n * np.sign((n * (line - c)).sum(-1))[:, None]
    ribbon(leather, line, n, .0560, .0044, 0.)
    for e in (-1, 1):
        sew(leather, (line + way * e * .0235 + n * .0022)[8:-8], n[8:-8], .0085, .0009, 2.)
    i = 40
    buckle(brass, line[i] + n[i] * .0034, n[i], line[i + 1] - line[i - 1], .0660, .0300, .0027)
    for end in (0, 9):
        for e in (-1, 1):
            p = ring[end] * .75 + ring[1 if end == 0 else 8] * .25 + way * e * .016
            dome(iron, (p[0], p[1], behind(p[0], p[1]) - .0055), (0, 0, -1), .0062)

    def cushion(p):
        q = p - (c + way * .040)
        u, v = q @ way, q @ side
        puff = .0130 + .0022 * np.abs(np.cos(u * TAU / .062)) ** .5
        flat = (np.maximum(np.abs(u) / .115, 1e-6) ** 5 + np.maximum(np.abs(v) / .072, 1e-6) ** 5) ** .2 - 1
        return smax(flat * .06, np.abs(p[..., 2] - behind(p[..., 0], p[..., 1]) + .006) - puff * np.clip(1 - np.clip(flat + 1, 0, 1) ** 6 * .6, .2, 1), .006)

    middle = c + way * .040
    carve((middle[0] - .14, middle[1] - .10, -.085), (middle[0] + .14, middle[1] + .10, .0), .0028, cushion, pad)
    for x, y in RINGS:  # Where the rings of the shoulder strap are fastened.
        z = behind(x, y) - .004
        lathe(iron, (x, y, z + .002), (0, 0, -1), [(-.002, .0170), (.001, .0175), (.004, .0150), (.0045, .0005)], 22)
    in_place([back, brass, iron, leather, pad, cord])


RINGS = [(.112, .325), (-.096, .325)]  # In front, and behind.


def ring_at(i, off=.042):
    """Where a strap goes through the ring, or how far `off` the back of the shield."""
    x, y = RINGS[i]
    return S.SHIELD + FRAME @ np.array([x, y, dish(x, y) - THICK - off])


def strap(leather, brass, clouds, more=.0040):
    """The strap over the right shoulder. It lies on whatever is worn there: `clouds` are the
    points of that."""
    points = np.concatenate(clouds)
    points = points[(points[:, 2] > 1.02)]
    high = S.trunk(points)
    # Round the body, from the front ring over the shoulder to the ring behind.
    path = [ring_at(0), ring_at(0) * .6 + at(-.10, .17, 1.27) * .4 + at(0, .01, .012), at(-.095, .165, 1.285), at(.005, .150, 1.375), at(.080, .095, 1.470), at(.108, .010, 1.530), at(.092, -.080, 1.480), at(.020, -.150, 1.375), at(-.085, -.165, 1.270),
            at(-.200, -.130, 1.180) * .5 + ring_at(1) * .5 + at(-.02, -.03, .01), ring_at(1)]
    line = spline(path, 260)
    free = np.zeros(260, bool)
    free[:34], free[-44:] = True, True
    for step in range(60):
        d = S.trunk(line)
        near = np.empty(260)
        for i, p in enumerate(line):
            close = np.abs(points - p).max(1) < .026
            near[i] = high[close].max() if close.any() else .030
        want = near + more
        n = np.stack([S.trunk(line + e) - S.trunk(line - e) for e in np.eye(3) * .003], -1)
        push = np.where(free, np.maximum(want - d, 0), want - d)
        line = line + unit(n) * (push * .8)[:, None]
        inner = line[1:-1] * .4 + (line[:-2] + line[2:]) * .3
        line[1:-1] = inner
        if step > 54:
            line = line + unit(n) * np.maximum(want - S.trunk(line), 0)[:, None]
    for _ in range(12):
        line = keep_behind(line, .024)
        line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
    n = unit(np.stack([S.trunk(line + e) - S.trunk(line - e) for e in np.eye(3) * .003], -1))
    way = unit(np.gradient(line, axis=0))
    for i in [*range(33, -1, -1), *range(216, 260)]:  # Off the body it doesn't twist.
        last = n[i + 1 if i < 100 else i - 1]
        n[i] = unit(last - way[i] * (way[i] @ last))
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    ends = []
    for e, d, along in ((0, -way[0], far), (-1, way[-1], far[-1] - far)):
        # Each end goes through a ring, back along itself, and is held by a stud.
        ring, m = line[e].copy(), n[e]
        line = line + m * (.0060 * np.clip(1 - along / .060, 0, 1) ** 2)[:, None]
        t = np.linspace(0, np.pi, 12)[1:]
        bend = ring + (m * np.cos(t)[:, None] + d * np.sin(t)[:, None]) * .0060
        out = m * np.cos(t)[:, None] + d * np.sin(t)[:, None]
        i = np.arange(260)[(along > .004) & (along < .052)]
        i = i[np.argsort(along[i])]
        back = line[i] - n[i] * (.0050 + .0070 * np.clip(1 - along[i] / .030, 0, 1))[:, None]
        ends.append((np.concatenate([bend, back]), np.concatenate([out, -n[i]])))
        i = i[-4]
        dome(brass, line[i] + n[i] * .0024, n[i], .0062)
        side = np.cross(d, m)
        side = unit(side - S.SHIELD_OUT * (side @ S.SHIELD_OUT))
        t = np.linspace(0, TAU, 60)
        middle = (ring + ring_at(e, .002)) / 2
        reach = (ring - ring_at(e, .002)) / 2
        brass.tube(middle + side * np.cos(t)[:, None] * .0265 + reach * np.sin(t)[:, None], [.0032, .0032], sides=10, step=.003, ridge=0)
    (first, first_out), (last, last_out) = ends
    ribbon(leather, np.concatenate([first[::-1], line, last]), np.concatenate([first_out[::-1], n, last_out]), .0400, .0042, 0.)
    side = np.cross(way, n)
    for e in (-1, 1):
        sew(leather, line[4:-4] + side[4:-4] * e * .0160 + n[4:-4] * .0022, n[4:-4], .0085, .0009, 2.)
    i = 78
    buckle(brass, line[i] + n[i] * .0034, n[i], way[i], .0500, .0330, .0030)
    tail = line[i + 3:i + 30] + n[i + 3:i + 30] * .0044
    ribbon(leather, tail, n[i + 3:i + 30], .0390 * np.r_[np.full(23, 1.), .92, .75, .5, .2], .0036, 1.)
    ribbon(brass, line[i + 17:i + 20] + n[i + 17:i + 20] * .0060, n[i + 17:i + 20], .0440, .0030)
