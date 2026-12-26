"""Cloth that falls into its own folds: a grid of points held together by threads."""

import numpy as np

from kit import noise, unit


class Solid:
    """A distance function, sampled once so that cloth can look it up quickly."""

    def __init__(self, shape, low, high, step=.007):
        self.low, self.step = np.array(low, float), step
        n = np.ceil((np.array(high) - self.low) / step).astype(int) + 1
        at = np.stack(np.meshgrid(*[np.arange(c) for c in n], indexing="ij"), -1) * step + self.low
        self.d = np.concatenate([shape(part) for part in np.array_split(at, 24)]).astype(np.float32)

    def __call__(self, p):
        """Distances, and which way is out."""
        q = (p - self.low) / self.step
        i = np.clip(np.floor(q).astype(int), 0, np.array(self.d.shape) - 2)
        f = np.clip(q - i, 0, 1)
        x, y, z = i[:, 0], i[:, 1], i[:, 2]
        c = {(a, b, e): self.d[x + a, y + b, z + e] for a in (0, 1) for b in (0, 1) for e in (0, 1)}
        u, v, w = f.T
        along = lambda b, e: c[0, b, e] * (1 - u) + c[1, b, e] * u
        d = (along(0, 0) * (1 - v) + along(1, 0) * v) * (1 - w) + (along(0, 1) * (1 - v) + along(1, 1) * v) * w
        steep = lambda b, e: c[1, b, e] - c[0, b, e]
        nx = (steep(0, 0) * (1 - v) + steep(1, 0) * v) * (1 - w) + (steep(0, 1) * (1 - v) + steep(1, 1) * v) * w
        ny = (along(1, 0) - along(0, 0)) * (1 - w) + (along(1, 1) - along(0, 1)) * w
        nz = (along(0, 1) - along(0, 0)) * (1 - v) + (along(1, 1) - along(1, 0)) * v
        n = np.stack([nx, ny, nz], 1)
        return d, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


class Drum:
    """What cloth hangs around: how far out points reach, seen from an upright axis."""

    def __init__(self, points, axis, low, high, turns=300, step=.008):
        self.axis, self.low, self.step, self.turns = np.array(axis[:2]), low, step, turns
        rows = int((high - low) / step) + 1
        far = np.zeros((rows, turns))
        q = points[:, :2] - self.axis
        i = np.round((points[:, 2] - low) / step).astype(int)
        j = np.round(np.arctan2(q[:, 1], q[:, 0]) / (2 * np.pi) * turns).astype(int) % turns
        ok = (i >= 0) & (i < rows)
        np.maximum.at(far, (i[ok], j[ok]), np.linalg.norm(q[ok], axis=1))
        for _ in range(3):  # Closes the gaps between points.
            near = np.maximum.reduce([np.roll(far, 1, 1), np.roll(far, -1, 1), np.vstack([far[1:], far[-1:]]), np.vstack([far[:1], far[:-1]])])
            far = np.where(far == 0, near, far)
        self.far = far

    def __call__(self, p):
        q = p[:, :2] - self.axis
        r = np.linalg.norm(q, axis=1)
        a = (np.arctan2(q[:, 1], q[:, 0]) / (2 * np.pi) * self.turns) % self.turns
        b = np.clip((p[:, 2] - self.low) / self.step, 0, len(self.far) - 1.001)
        j, i = np.floor(a).astype(int) % self.turns, np.floor(b).astype(int)
        f, g = a - np.floor(a), b - i
        k = (j + 1) % self.turns
        far = (self.far[i, j] * (1 - f) + self.far[i, k] * f) * (1 - g) + (self.far[i + 1, j] * (1 - f) + self.far[i + 1, k] * f) * g
        return r - far, np.c_[q / np.maximum(r, 1e-6)[:, None], 0 * r]


def outside(p, solid, off, times=1):
    """Pushes cloth out of what it lies on."""
    q = p.reshape(-1, 3)
    for _ in range(times):
        d, n = solid(q)
        q = q + n * np.maximum(off - d, 0)[:, None]
    return q.reshape(p.shape)


def threads(rows, columns, closed, cut=None):
    """Pairs of points to hold together, in groups that don't share a point."""
    grid = np.arange(rows * columns).reshape(rows, columns)
    out = []

    def add(a, b, kind, color):
        a, b, color = a.ravel(), b.ravel(), color.ravel()
        if cut is not None:
            front = [i % columns < columns // 2 for i in (a, b)]
            whole = ~(cut[a] & cut[b] & (front[0] != front[1]))
            a, b, color = a[whole], b[whole], color[whole]
        for c in np.unique(color):
            out.append((a[color == c], b[color == c], kind))

    r, c = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    right = lambda n: np.roll(grid, -n, 1)
    span = lambda n: (slice(None), slice(None) if closed else slice(0, columns - n))
    add(grid[span(1)], right(1)[span(1)], 0, (c % 2)[span(1)])
    add(grid[:-1], grid[1:], 1, (r % 2)[:-1])
    add(grid[:-1][span(1)], np.roll(grid[1:], -1, 1)[span(1)], 2, (r % 2)[:-1][span(1)])
    add(grid[1:][span(1)], np.roll(grid[:-1], -1, 1)[span(1)], 2, (r % 2)[:-1][span(1)])
    add(grid[span(2)], right(2)[span(2)], 3, (c % 4 // 2)[span(2)])
    add(grid[:-2], grid[2:], 3, (r % 4 // 2)[:-2])
    return out


def drape(start, rest, held, solid, off, closed=True, steps=160, rounds=10, stiff=.10, cut=None, weight=9.8, inside=None, grip=.5):
    """Lets cloth fall. `rest` has where each point would be if the cloth weren't forced into
    place: only its lengths count. Points with `held` 1 don't move. Where `cut` is set, the
    first half of the columns isn't joined to the second. `off` is how far cloth
    stays above the solid, and `inside` how far away it may get. With more `grip` it slides
    less."""
    rows, columns = start.shape[:2]
    p, flat = start.reshape(-1, 3).astype(np.float64).copy(), rest.reshape(rows * columns, -1)
    free = 1. - held.reshape(-1)
    off = np.broadcast_to(off, (rows, columns)).reshape(-1)
    inside = None if inside is None else np.broadcast_to(inside, (rows, columns)).reshape(-1)
    pull = []
    for a, b, kind in threads(rows, columns, closed, cut):
        long = np.linalg.norm(flat[a] - flat[b], axis=1) if flat.shape[1] == 3 else None
        both = np.maximum(free[a] + free[b], 1e-9)
        pull.append((a, b, long, free[a] / both, free[b] / both, (1., 1., .35, stiff)[kind], kind))
    last, dt = p.copy(), 1 / 90
    anchor = p.copy()
    for step in range(steps):
        speed = (p - last) * (.965 if step < steps * .7 else .80)
        last = p.copy()
        p = p + (speed + [0, 0, -weight * dt * dt]) * np.minimum(free * 1e9, 1)[:, None]
        for _ in range(rounds):
            for a, b, long, wa, wb, how, kind in pull:
                d = p[b] - p[a]
                now = np.sqrt((d * d).sum(1)) + 1e-9
                miss = (now - long) / now * how
                if kind == 3:  # Only against bending.
                    miss = np.minimum(miss, 0)
                d *= miss[:, None]
                p[a] += d * wa[:, None]
                p[b] -= d * wb[:, None]
        d, n = solid(p)
        push = np.maximum(off - d, 0)
        if inside is not None:
            push = push - np.maximum(d - inside, 0)
        p += n * (push * (free > 0))[:, None]
        touch = push > 0
        last[touch] += (p[touch] - last[touch]) * grip
        p = p * free[:, None] + anchor * (1 - free[:, None]) if step % 4 == 0 else p
    return p.reshape(rows, columns, 3)


def finer(p, closed=True, times=1):
    """Twice as many points each way, on smooth curves."""
    for _ in range(times):
        for axis in (0, 1):
            q = np.moveaxis(p, axis, 0)
            if axis == 1 and closed:
                a, b, c, d = np.roll(q, 1, 0), q, np.roll(q, -1, 0), np.roll(q, -2, 0)
                mid = (9 * (b + c) - a - d) / 16
                q = np.stack([q, mid], 1).reshape(-1, *q.shape[1:])
            else:
                wide = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
                mid = (9 * (wide[1:-2] + wide[2:-1]) - wide[:-3] - wide[3:]) / 16
                out = np.empty((2 * len(q) - 1, *q.shape[1:]))
                out[::2], out[1::2] = q, mid
                q = out
            p = np.moveaxis(q, 0, axis)
    return p


def rumple(p, closed, along, across, depth, part=1., lean=0., seed=0.):
    """Presses creases into cloth. They run `along` metres down the cloth and are `across`
    metres apart, and `part` says how strong they are at each point. `lean` makes them go
    round as they go down."""
    side = np.roll(p, -1, 1) - np.roll(p, 1, 1) if closed else np.gradient(p, axis=1)
    out = unit(np.cross(side, np.gradient(p, axis=0)))
    far = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=2).cumsum(0)
    columns = p.shape[1]
    if closed:
        around = np.linalg.norm(side, axis=2).mean() / 2 * columns / (2 * np.pi)
        turn = np.arange(columns) / columns * 2 * np.pi + lean * far
        q = np.stack([np.cos(turn) * around / across, np.sin(turn) * around / across, far / along], -1)
    else:
        wide = np.linalg.norm(side, axis=2).cumsum(1)
        q = np.stack([(wide + lean * far) / across, 0 * far, far / along], -1)
    total = 0
    for k, much in ((1., 1.), (1.9, .45), (3.7, .16)):
        bent = q * k + (noise(p, 14)[..., None] - .5) * 1.4 + seed + k * 7
        total = total + much * ((1 - np.abs(2 * noise(bent, 1.) - 1)) ** 3 - .33)
    # The middle of the cloth is outside, whichever way the grid turns.
    if closed and (out * (p - p.mean(1, keepdims=True))).sum(-1).mean() < 0:
        out = -out
    return p + out * (total * depth * part)[..., None]


def soft_folds(p, depth, part=1., count=0, pitch=0., lean=0., wander=.5, bow=(0., 0.), seed=0.):
    """Rounded folds in a sleeve. There are `count` of them round it that run down it, or they
    go round it, `pitch` metres apart. `lean` turns them, in radians for each metre, and `bow`
    bends those that go round."""
    even = smooth(p, True, 12)  # Or tight bends would make spikes.
    side = np.roll(even, -1, 1) - np.roll(even, 1, 1)
    out = unit(np.cross(side, np.gradient(even, axis=0)))
    if (out * (p - p.mean(1, keepdims=True))).sum(-1).mean() < 0:
        out = -out
    far = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=2).cumsum(0).mean(1)[:, None]
    turn = np.arange(p.shape[1])[None] / p.shape[1] * 2 * np.pi
    x, y, far = np.broadcast_arrays(np.cos(turn), np.sin(turn), far)
    drift = (noise(np.stack([x * 1.2, y * 1.2, far * 8], -1) + seed, 1.) - .5) * 4 * np.pi * wander
    phase = count * (turn + lean * far) + drift if count else far / pitch * 2 * np.pi + bow[0] * x + bow[1] * y + drift
    much = .25 + 1.5 * noise(np.stack([x * (.6 + count * .22), y * (.6 + count * .22), far * 6], -1) + seed + 9, 1.)
    return p + out * (((.5 + .5 * np.cos(phase)) ** 1.5 - .4) * much * depth * part)[..., None]


def smooth(p, closed=True, times=1):
    for _ in range(times):
        side = (np.roll(p, 1, 1) + np.roll(p, -1, 1)) / 2 if closed else np.concatenate(
            [p[:, :1], (p[:, :-2] + p[:, 2:]) / 2, p[:, -1:]], 1)
        up = np.concatenate([p[:1], (p[:-2] + p[2:]) / 2, p[-1:]])
        p = p * .5 + side * .25 + up * .25
    return p
