"""Ways to make things: sheets, straps, turned shapes, plate armour, stitches and buckles.

Several of these started as helpers in the Fordwright's and the Fordlance's `build.py`.
"""

import numpy as np

from kit import TAU, carve, noise, settle, slope, smax, spline, unit


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def table(x, rows):
    """Reads smooth curves through rows of (x, values...)."""
    rows = np.asarray(rows, float)
    fine = spline(rows, 160)
    return [np.interp(x, fine[:, 0], fine[:, i]) for i in range(1, rows.shape[1])]


def quads(rows, columns, around=False):
    i = np.arange(rows - 1)[:, None] * columns
    j = np.arange(columns if around else columns - 1)[None]
    j2 = (j + 1) % columns
    return np.stack([i + j, i + j2, i + columns + j2, i + columns + j], -1).reshape(-1, 4)


def normals(p, closed):
    across = np.roll(p, -1, 1) - np.roll(p, 1, 1) if closed else np.gradient(p, axis=1)
    return unit(np.cross(across, np.gradient(p, axis=0)))


def lengths(p):
    """Metres across and down a grid of points."""
    long = lambda axis: np.linalg.norm(np.diff(p, axis=axis, prepend=np.take(p, [0], axis)), axis=2).cumsum(axis)
    return long(1), long(0)


def outward(p, closed, middle):
    """Normals that point away from a line or a point."""
    n = normals(p, closed)
    return n if (n * (p - middle)).sum(-1).mean() > 0 else -n


def sheet(part, p, out, thick, closed=False, flow=None, k=0., missing=None, back=True):
    """Cloth with two sides from a grid of points. The points are the middle of it. `flow`
    has metres across and down, unless it is given. The `back` can be left out if nobody
    can see it."""
    rows, columns = p.shape[:2]
    thick = np.broadcast_to(thick, (rows, columns))[..., None]
    v = np.concatenate([(p + out * thick / 2).reshape(-1, 3), (p - out * thick / 2).reshape(-1, 3)])
    f, half = quads(rows, columns, closed), rows * columns
    if missing is not None:
        f = f[~missing.reshape(-1)[f].any(1)]
    a, b, c = p.reshape(-1, 3)[f[:, 0]], p.reshape(-1, 3)[f[:, 1]], p.reshape(-1, 3)[f[:, 2]]
    if (np.cross(b - a, c - a) * out.reshape(-1, 3)[f[:, 0]]).sum() < 0:
        f = f[:, ::-1]
    if flow is None:
        x, y = lengths(p)
        flow = np.stack([x.mean(0)[None].repeat(rows, 0), y, 0 * y], -1)
    flow, k = flow.reshape(-1, 3), np.broadcast_to(k, (rows, columns)).reshape(-1)
    if not back:
        part.add(v[:half], f, flow, k)
        return
    e = np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)])
    key = np.sort(e, 1) @ [half, 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    e = e[first[count == 1]]  # Edges that only one face has.
    rim = np.stack([e[:, 1], e[:, 0], e[:, 0] + half, e[:, 1] + half], 1)
    f = np.concatenate([f, f[:, ::-1] + half, rim])
    part.add(v, f, np.tile(flow, (2, 1)), np.tile(k, 2))


def frame(axis):
    axis = unit(np.asarray(axis, float))
    a = unit(np.cross(axis, [0, 0, 1.] if abs(axis[2]) < .9 else [0, 1., 0]))
    return a, np.cross(axis, a), axis


def lathe(part, center, axis, profile, sides=48, k=0., rough=0., squash=(1, 1), first=None):
    """Turns a profile of (along, radius) around an axis. `first` is where `squash[0]` points."""
    a, b, c = frame(axis)
    if first is not None:
        a = unit(first - c * (np.asarray(first) @ c))
        b = np.cross(c, a)
    s, r = np.array(profile, float).T
    th = np.linspace(0, TAU, sides, endpoint=False)
    ring = a * np.cos(th)[:, None] * squash[0] + b * np.sin(th)[:, None] * squash[1]
    v = np.array(center) + c * s[:, None, None] + ring * r[:, None, None]
    if rough:
        v = v + ring * ((noise(v, 45) - .5) * rough)[..., None]
    flow = np.stack(np.broadcast_arrays(np.cos(th)[None] * r[:, None], np.sin(th)[None] * r[:, None], s[:, None]), -1)
    part.add(v.reshape(-1, 3), quads(len(s), sides, True), flow.reshape(-1, 3), k)


def dome(part, center, out, r, tall=.6, sides=12, k=0.):
    """A rivet, a nail or a boss."""
    a = np.linspace(0, np.pi / 2, max(4, sides // 3))
    lathe(part, center, out, np.vstack([[-.4 * r, r], np.c_[np.sin(a) * r * tall, np.maximum(np.cos(a) * r, 1e-5)]]), sides, k)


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


def sew(part, line, out, gap=.0075, r=.0009, k=0.):
    """Stitches along a line that lies on a surface."""
    line = np.asarray(line, float)
    out = np.broadcast_to(out, line.shape)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    read = lambda x: np.array([np.interp(x, far, line[:, i]) for i in range(3)])
    for a in np.arange(gap * .3, far[-1] - gap, gap):
        lift = out[min(np.searchsorted(far, a + gap * .3), len(out) - 1)] * r * 1.1
        part.tube([read(a), read(a + gap * .3) + lift, read(a + gap * .62)], [r, r * 1.15, r], sides=5, step=.002, ridge=0, k=k)


def buckle(part, center, out, along, wide, long, r=.0021):
    """A square buckle with a tongue. `along` is the way that the strap runs."""
    out = unit(out)
    t = unit(along - out * (along @ out))
    u = np.cross(out, t)
    turn = np.linspace(0, TAU, 41)
    square = lambda w: np.sign(w) * np.abs(w) ** .42
    part.tube(center + t * square(np.cos(turn))[:, None] * long / 2 + u * square(np.sin(turn))[:, None] * wide / 2, [r, r], sides=10,
              step=.002, ridge=.05)
    part.tube([center - t * long * .5, center + out * r * 1.2, center + t * long * .58 + out * r * .8], [r * .75, r * .75, r * .55], sides=8, step=.002,
              ridge=0)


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


def tube_of(path, radii, columns, step, extra, looser=1.0):
    """A tube along a path, and what it would be if it hung free."""
    path = np.array(path, float)
    far = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
    rows = int(far * extra / step)
    c = spline(path, rows)
    t = unit(np.gradient(c, axis=0))
    front = np.broadcast_to(np.array([0, 1., 0]), t.shape)
    a = unit(front - t * (front * t).sum(1, keepdims=True))
    b = np.cross(a, t)
    th = np.linspace(0, TAU, columns, False)
    r = np.interp(np.linspace(0, 1, rows), np.linspace(0, 1, len(radii)), radii)
    start = c[:, None] + (b[:, None] * np.cos(th)[:, None] + a[:, None] * np.sin(th)[:, None]) * r[:, None, None]
    ring = np.stack([np.cos(th), np.sin(th)], -1)
    rest = np.concatenate([ring[None] * (r * looser)[:, None, None], np.broadcast_to(np.linspace(0, far * extra, rows)[:, None, None], (rows, columns, 1))], -1)
    return start, rest


def plate(part, trim, low, high, voxel, surface, region, thick=.0032, roll=.0042, k=0.):
    """A piece of plate armour: the part of a surface where `region` is below 0. Its edge is
    rolled over a wire in `trim`."""
    carve(low, high, voxel, lambda p: smax(np.abs(surface(p)) - thick / 2, region(p), .0014), part, k)
    if trim is not None:
        carve(low, high, min(voxel, roll * .55), lambda p: np.hypot(surface(p), region(p)) - roll, trim)


def rivets(part, points, surface, off, r=.0042):
    """Rivets on a surface, near some points."""
    points = settle(surface, np.asarray(points, float), off, 10)
    for p, n in zip(points, slope(surface, points)):
        dome(part, p, n, r)
    return points
