"""Scales shaped like the leaves of a reed: broad, pointed, and with a rib down the middle.
They lie on a grid of points, whose rows go down."""

import numpy as np

from kit import noise, unit
from shapes import lengths


def longer(p, far):
    """Carries a grid on below its last row."""
    way = p[-1] - p[-3]
    step = np.linalg.norm(way, axis=1).mean() / 2
    n = int(far / step) + 1
    return np.concatenate([p, p[-1] + way / 2 * np.arange(1, n + 1)[:, None, None]])


def read(m, v, u, closed):
    """The value of a grid between its points. It may go on past the last row."""
    rows, columns = m.shape[:2]
    i, j = np.clip(np.floor(v).astype(int), 0, rows - 2), np.floor(u).astype(int)
    if not closed:
        j = np.clip(j, 0, columns - 2)
    f, g = (v - i)[..., None], (u - j)[..., None]
    a, b = j % columns, (j + 1) % columns
    return (m[i, a] * (1 - g) + m[i, b] * g) * (1 - f) + (m[i + 1, a] * (1 - g) + m[i + 1, b] * g) * f


def leaf(b):
    """Half the width of a scale, from its root at 0 to its tip at 1."""
    root = .86 + .14 * np.clip(b / .25, 0, 1) ** .8
    return root * np.where(b > .28, 1 - np.clip((b - .28) / .72, 0, 1) ** 1.60, 1.) + .010


def scales(part, p, out, wide=.043, step=.040, long=.080, closed=True, off=0., lift=.0070, arch=.0050, thick=.0022, first=0., rows=None,
           keep=None, others=None, seed=2, across=11, down=15):
    """Rows of scales, each half a scale round from the one above. `rows` limits how many there
    are, counted from the top or, below 0, from the end. `keep` says for metres down and turns
    round which there are. A few go to the parts in `others`, which has (part, share)."""
    own = np.random.default_rng(seed)
    far_down = lengths(p)[1].mean(1)[-1]
    p = longer(p, long)
    n_ = np.concatenate([out, np.repeat(out[-1:], len(p) - len(out), 0)])
    x, y = lengths(p)
    fall, columns = y.mean(1), p.shape[1]
    girth = x[:, -1] + (np.linalg.norm(p[:, 0] - p[:, -1], axis=1) if closed else 0)
    line, count, places = np.arange(len(p)), 0, []
    starts = np.arange(first, far_down - step * .5, step)
    chosen = range(len(starts)) if rows is None else range(len(starts))[rows] if isinstance(rows, slice) else rows
    for j, far in enumerate(starts):
        around = np.interp(np.interp(far + step, fall, line), line, girth)
        want = around / wide
        if not count or abs(want / count - 1) > .12:
            count = int(round(want))
        if j not in chosen:
            continue
        turn = (np.arange(count) + .5 * (j % 2)) / count
        places.append(np.stack([np.full(count, far), turn, np.full(count, around), np.full(count, around / count)], 1))
    far, turn, around, room = np.concatenate(places).T
    ok = np.ones(len(far), bool) if keep is None else keep(far, turn)
    far, turn, around, room = far[ok], turn[ok], around[ok], room[ok]
    count = len(far)
    b, s = np.linspace(0, 1, down)[:, None], np.sin(np.linspace(-np.pi / 2, np.pi / 2, across))[None]
    half = leaf(b)
    # Where every point of every scale is: across, down and how high.
    a = s * half * (room * .565)[:, None, None]
    d = np.broadcast_to(b, (down, across)) * (long * own.uniform(.97, 1.03, count))[:, None, None]
    tilt = own.normal(size=count)[:, None, None] * .022
    a, d = a + tilt * d, d - tilt * a
    high = off + lift * own.uniform(.85, 1.20, count)[:, None, None] * (b - .18 * b ** 3) + arch * (1 - s ** 2) * np.sqrt(np.clip(half, 0, 1)) + .0022 * np.exp(-(s * half / .10) ** 2) * (1 - b * .3)
    high = np.broadcast_to(high, a.shape)
    v = np.interp((far[:, None, None] + d).ravel(), fall, line)
    u = ((turn[:, None, None] + a / around[:, None, None]) * (columns if closed else columns - 1)).ravel()
    q, n = read(p, v, u, closed), unit(read(n_, v, u, closed))
    top = (q + n * high.ravel()[:, None]).reshape(count, down, across, 3)
    low = (q + n * (high.ravel() - thick)[:, None]).reshape(count, down, across, 3)
    # The top of it, and its edge down one side, round the tip and up the other.
    edge = np.r_[np.arange(down) * across, (down - 1) * across + np.arange(1, across), np.arange(down - 2, -1, -1) * across + across - 1]
    size, m = down * across, len(edge)
    verts = np.concatenate([top.reshape(count, -1, 3), low.reshape(count, -1, 3)[:, edge]], 1)
    i, j = np.arange(down - 1)[:, None] * across, np.arange(across - 1)[None]
    f = np.stack([i + j, i + j + 1, i + across + j + 1, i + across + j], -1).reshape(-1, 4)
    e = np.arange(m - 1)
    f = np.concatenate([f, np.stack([edge[e], edge[e + 1], size + e + 1, size + e], -1)])
    c = verts[0]
    if np.cross(c[f[0, 1]] - c[f[0, 0]], c[f[0, 3]] - c[f[0, 0]]) @ n[0] < 0:
        f = f[:, ::-1]
    flow = np.stack([a / (room * .565)[:, None, None], d / long, np.broadcast_to(own.random(count)[:, None, None], a.shape)], -1).reshape(count, -1, 3)
    flow = np.concatenate([flow, flow[:, edge]], 1)
    tone = np.clip(own.beta(2.2, 2.2, count) * .8 + .35 * (noise(q.reshape(count, -1, 3)[:, size // 2], 7) - .3), 0, 1)
    pick, share = own.random(count), 0.
    for to, much in [*(others or []), (part, 1.)]:
        which = (pick >= share) & (pick < share + much)
        share += much
        if which.any():
            k = which.sum()
            to.add(verts[which].reshape(-1, 3), (np.arange(k)[:, None, None] * (size + m) + f).reshape(-1, 4), flow[which].reshape(-1, 3), np.repeat(tone[which], size + m))
    return count
