"""What is left of the shroud. The cloth falls like the Fordwright's, in fewer steps."""

import numpy as np

from kit import noise, rng, slope, unit
from shapes import at, pick


def sheet(part, p, thick, k, left=None, threads=0, hangs=False):
    """A grid of points as cloth with two faces. `left` is above 0 where some of it is left, at each point.
    If it `hangs`, it does so from its first row."""
    rows, columns = p.shape[:2]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2).mean(1))]
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2).mean(0))]
    flow = np.stack(np.broadcast_arrays(t[None], s[:, None], 0.), -1)
    left = np.ones((rows, columns)) if left is None else left
    keep = (left[:-1, :-1] + left[1:, :-1] + left[:-1, 1:] + left[1:, 1:]) > 0
    if hangs:  # Pieces that nothing holds any more have fallen off.
        held = np.zeros_like(keep)
        held[0], before = keep[0], -1
        while held.sum() > before:
            before = held.sum()
            for axis, way in ((0, 1), (0, -1), (1, 1), (1, -1)):
                near = np.roll(held, way, axis)
                near[(slice(None),) * axis + (0 if way > 0 else -1,)] = False
                held |= near & keep
        keep = held
    # As thin as nothing where it ends, so that its faces meet.
    whole = np.zeros((rows, columns))
    for a in (0, 1):
        for b in (0, 1):
            whole[a : rows - 1 + a, b : columns - 1 + b] += keep
    inner = (whole == 4)[..., None]
    normal = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    # Points at a tear move onto the line where the cloth ends, so that it has no steps.
    down, over = np.gradient(left)
    steep = np.maximum(down ** 2 + over ** 2, 1e-9)
    tear = (whole > 0) & (whole < 4) & (np.abs(left) < 2 * np.sqrt(steep))
    i, j = np.meshgrid(np.arange(rows), np.arange(columns), indexing="ij")
    i = np.clip(i - np.where(tear, np.clip(left * down / steep, -.9, .9), 0), 0, rows - 1.001)
    j = np.clip(j - np.where(tear, np.clip(left * over / steep, -.9, .9), 0), 0, columns - 1.001)
    a, b = i.astype(int), j.astype(int)
    u, v = (i - a)[..., None], (j - b)[..., None]
    p = (p[a, b] * (1 - v) + p[a, b + 1] * v) * (1 - u) + (p[a + 1, b] * (1 - v) + p[a + 1, b + 1] * v) * u
    grid = np.arange(rows * columns).reshape(rows, columns)
    f = np.stack([grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]], -1)[keep]
    flow, k = flow.reshape(-1, 3), np.broadcast_to(k, (rows, columns)).ravel()
    used = np.unique(f)
    new = np.full(rows * columns, -1)
    new[used] = np.arange(len(used))
    for side, faces in ((.5, f), (-.5, f[:, ::-1])):
        part.add((p + normal * thick * side * inner).reshape(-1, 3)[used], new[faces], flow[used], k[used])
    edge = np.argwhere((whole > 0) & (whole < 4) & (np.arange(rows)[:, None] > 1))
    for i, j in edge[rng.integers(len(edge), size=threads)] if threads else ():  # Loose threads.
        a = p[i, j]
        way = unit(p[i, j] - p[max(i - 3, 0), j] + rng.normal(size=3) * .004)
        long = pick(.008, .045)
        part.tube([a, a + way * long * .5 + rng.normal(size=3) * .003, a + way * long * .8 - at(0, 0, long * .2) + rng.normal(size=3) * .005], [.0008, .0007, .0004], sides=4, step=.008,
                  ridge=0, k=pick(.2, .8))


class Solid:
    """A distance function, sampled once so that cloth can look it up quickly."""

    def __init__(self, shape, low, high, step=.010):
        self.low, self.step = np.array(low, float), step
        n = np.ceil((np.array(high) - self.low) / step).astype(int) + 1
        grid = np.stack(np.meshgrid(*[np.arange(c) for c in n], indexing="ij"), -1) * step + self.low
        self.d = np.concatenate([shape(q) for q in np.array_split(grid, 16)])
        self.n = np.stack(np.gradient(self.d, step), -1)

    def __call__(self, p):
        q = np.clip((p - self.low) / self.step, 0, np.array(self.d.shape) - 1.001)
        i = q.astype(int)
        f = q - i
        d, n = 0, 0
        for a in np.ndindex(2, 2, 2):
            w = np.prod(np.where(a, f, 1 - f), axis=1)
            at_ = tuple((i + a).T)
            d, n = d + w * self.d[at_], n + w[:, None] * self.n[at_]
        return d, unit(n)


def drape(start, rest, held, solid, off=.004, closed=False, steps=150, rounds=9, stiff=.12):
    """Lets a grid of cloth fall on something. `rest` has its true size, and points with `held` 1 stay."""
    rows, columns = start.shape[:2]
    grid = np.arange(rows * columns).reshape(rows, columns)
    pairs = []
    for down, over, how in ((0, 1, 1.), (1, 0, 1.), (1, 1, .3), (1, -1, .3), (0, 2, stiff), (2, 0, stiff)):
        a = grid[: rows - down]
        b = np.roll(grid, -over, 1)[down:]
        good = np.ones_like(a, bool)
        if not closed:
            j = np.arange(columns) + over
            good &= (j >= 0) & (j < columns)
        r, c = np.meshgrid(np.arange(a.shape[0]), np.arange(columns), indexing="ij")
        color = (c // max(abs(over), 1)) % 2 if not down else (r // down) % 2
        for shade in (0, 1):
            use = good & (color == shade)
            pairs.append((a[use], b[use], how))
    p, flat, free = start.reshape(-1, 3).copy(), rest.reshape(rows * columns, -1), 1. - held.ravel()
    springs = []
    for a, b, how in pairs:
        both = np.maximum(free[a] + free[b], 1e-9)
        springs.append((a, b, np.linalg.norm(flat[a] - flat[b], axis=1), (free[a] / both)[:, None], (free[b] / both)[:, None], how))
    last = p.copy()
    for step in range(steps):
        speed = (p - last) * (.97 if step < steps * .7 else .82)
        last = p.copy()
        p = p + (speed + [0, 0, -9.8 / 8100]) * free[:, None]
        for _ in range(rounds):
            for a, b, long, wa, wb, how in springs:
                d = p[b] - p[a]
                now = np.linalg.norm(d, axis=1) + 1e-9
                miss = (now - long) / now * how
                miss = np.minimum(miss, 0) if how == stiff else miss
                d *= miss[:, None]
                p[a] += d * wa
                p[b] -= d * wb
        d, n = solid(p)
        push = np.maximum(off - d, 0) * free
        p += n * push[:, None]
        last[push > 0] += (p[push > 0] - last[push > 0]) * .5
    return p.reshape(rows, columns, 3)


def finer(p, closed=False, times=1):
    """Twice as many points each way, on smooth curves."""
    for _ in range(times):
        for axis in (0, 1):
            q = np.moveaxis(p, axis, 0)
            wide = np.concatenate([2 * q[:1] - q[1:2], q, 2 * q[-1:] - q[-2:-1]])
            out = np.empty((2 * len(q) - 1, *q.shape[1:]))
            out[::2], out[1::2] = q, (9 * (wide[1:-2] + wide[2:-1]) - wide[:-3] - wide[3:]) / 16
            p = np.moveaxis(out, 0, axis)
    return p


def bandage(part, shape, line, across, wide, k, off=.0018, rows=110, columns=13, seed=0, ragged=.20, threads=20):
    """A strip of cloth along a line on a surface, creased, with worn edges. `across` is its width's direction."""
    t = np.linspace(0, 1, rows)
    p = np.stack([np.interp(t, np.linspace(0, 1, len(line)), line[:, j]) for j in range(3)], 1)
    way = unit(np.gradient(p, axis=0))
    side = across - way * (across * way).sum(1, keepdims=True) if np.ndim(across) == 2 else np.array(across) - way * (way @ np.array(across))[:, None]
    side = unit(side)
    u = np.linspace(-.5, .5, columns)
    size = wide * (1 + ragged * (noise(np.c_[t * 14, 0 * t, 0 * t] + seed, 1) - .5) * 2)
    q = p[:, None] + side[:, None] * (u[None] * size[:, None])[..., None]
    for _ in range(9):  # Onto the surface, but it bridges hollows.
        n = slope(shape, q.reshape(-1, 3)).reshape(q.shape)
        d = shape(q.reshape(-1, 3)).reshape(q.shape[:2])
        q = q + n * np.maximum(off - d, 0)[..., None] - n * np.clip(d - off, 0, .0015)[..., None]
        smooth = q.copy()
        smooth[1:-1] = q[1:-1] * .4 + (q[:-2] + q[2:]) * .3
        smooth[:, 1:-1] = smooth[:, 1:-1] * .6 + (smooth[:, :-2] + smooth[:, 2:]) * .2
        q = smooth
    n = slope(shape, q.reshape(-1, 3)).reshape(q.shape)
    folds = np.sin(u[None] * 26 + 5 * noise(np.stack(np.broadcast_arrays(t[:, None] * 9, u[None] * 1.5, 0.), -1) + seed, 1))
    q = q + n * (.0016 + .0015 * folds + .0035 * (noise(np.stack(np.broadcast_arrays(t[:, None] * 26, u[None] * 4, 0.), -1) + seed, 1) - .3))[..., None]
    sheet(part, q, .0012, k, threads=threads)
    return q
