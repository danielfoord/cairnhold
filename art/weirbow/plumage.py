"""Feathers of herons: a short cape of them round the shoulders, white at the neck, blue-grey below
that and dark at the edge. They lie on cloth that is simulated in each pose."""

import numpy as np

import stance as S
from cloth import Solid, drape, finer, outside, smooth
from kit import TAU, noise, rod, say, smin, unit
from scales import longer, read
from shapes import lengths, outward, ramp, sheet
from stance import at

# Down the cloth: where a row starts as a share of it, how long and how wide its feathers are, how
# dark, and how far they stand off.
ROWS = [(.000, .100, .042, .02, .012), (.13, .108, .045, .05, .014), (.27, .116, .049, .14, .015), (.41, .124, .053, .50, .016), (.55, .134, .058, .68, .017), (.68, .150, .062, .97, .017)]


def vane(b):
    """Half the width of a feather, from its root at 0 to its tip at 1."""
    return np.clip(.30 + .70 * np.clip(b / .30, 0, 1) ** .7, 0, 1) * np.sqrt(np.clip(1 - np.clip((b - .60) / .40, 0, 1) ** 2.3, 0, 1)) + .004


def cover(part, p, out, rows=ROWS, seed=5, across=11, down=17):
    """Lays rows of feathers on a closed grid of points whose rows go down."""
    own = np.random.default_rng(seed)
    deep = lengths(p)[1].mean(1)[-1]
    p = longer(p, .20)
    n_ = np.concatenate([out, np.repeat(out[-1:], len(p) - len(out), 0)])
    x, y = lengths(p)
    fall, columns, line = y.mean(1), p.shape[1], np.arange(len(p))
    girth = x[:, -1] + np.linalg.norm(p[:, 0] - p[:, -1], axis=1)
    b = np.linspace(0, 1, down)[:, None]
    s = np.linspace(-1, 1, across)[None]
    for j, (start, long, wide, tone, lift) in enumerate(rows[::-1]):
        far = start * deep
        around = np.interp(np.interp(far + long * .6, fall, line), line, girth)
        count = int(round(around / (wide * .74)))
        turn = (np.arange(count) + .5 * (j % 2) + own.normal(size=count) * .10) / count
        size = own.uniform(.90, 1.10, count)[:, None, None]
        half = vane(b) * wide * .5
        # The barbs part here and there, and close again.
        split = np.ones((count, down, across))
        for _ in range(2):
            where, which, much = own.uniform(.35, .95, count)[:, None, None], own.choice([-1, 1], count)[:, None, None], own.uniform(0, .42, count)[:, None, None]
            split = split - much * np.exp(-((b[None] - where) / .035) ** 2) * (s[None] * which > .3) * np.abs(s[None])
        a = s[None] * half[None] * split * size
        d = far + (b[None] * long + (np.abs(s[None]) * .012 * b[None])) * size + own.normal(size=count)[:, None, None] * .005
        tilt = own.normal(size=count)[:, None, None] * .085
        a, d = a + tilt * (d - far), d - tilt * a
        curl = own.uniform(.5, 1.6, count)[:, None, None]
        high = .0020 + (len(rows) - 1 - j) * .0022 * (1 - b[None]) + lift * (.55 * b[None] + .45 * curl * b[None] ** 3) + .0070 * (1 - np.abs(s[None]) ** 1.7) * np.sqrt(vane(b))[None] + .0010 * np.sin(b[None] * 9 + turn[:, None, None] * 60) * np.abs(s[None])
        v = np.interp(d.ravel(), fall, line)
        u = ((turn[:, None, None] + a / around) * columns).ravel()
        q, n = read(p, v, u, True), unit(read(n_, v, u, True))
        top = (q + n * high.ravel()[:, None]).reshape(count, down, across, 3)
        i, k = np.arange(down - 1)[:, None] * across, np.arange(across - 1)[None]
        f = np.stack([i + k, i + k + 1, i + across + k + 1, i + across + k], -1).reshape(-1, 4)
        c = top[0].reshape(-1, 3)
        if np.cross(c[f[0, 1]] - c[f[0, 0]], c[f[0, 3]] - c[f[0, 0]]) @ n[0] < 0:
            f = f[:, ::-1]
        flow = np.stack(np.broadcast_arrays(s[None] * 1., b[None], own.random(count)[:, None, None]), -1)
        tones = np.clip(tone + own.normal(size=count) * .07, 0, 1)
        part.add(top.reshape(-1, 3), (np.arange(count)[:, None, None] * (down * across) + f).reshape(-1, 4), flow.reshape(-1, 3), np.repeat(tones, down * across))


def raised():
    """The arms that are held up, so that the cape lies on them."""
    return [s for s in S.SIDES if S.ELBOW[s][2] > S.SHOULDER[s][2] - .02]


def shoulders():
    """What the cape lies on when an arm is up: the trunk, and the upper arms in their sleeves. The
    forearms are above it."""
    def shape(p):
        d = S.body(p)
        for s in raised():
            d = smin(d, rod(p, S.SHOULDER[s], S.SHOULDER[s] * .25 + S.ELBOW[s] * .75, .082, .074), .05)
        return d
    e = np.array([*S.SHOULDER.values(), *S.ELBOW.values()])
    return Solid(shape, [*(e.min(0)[:2] - .20), 1.02], [*(e.max(0)[:2] + .20), 1.74], .008)


def cape(feathers, base, rim, cord, solid, hood):
    """`hood` has the points of the hood, which goes under it at the neck."""
    if raised():
        solid = shoulders()
    columns, rows = 150, 44
    turn = (np.arange(columns) + .5) / columns * TAU
    t = np.linspace(0, 1, rows)[:, None]
    back = .5 - .5 * np.sin(turn)
    long = .225 + .045 * back + .012 * np.cos(turn * 2)
    for s in raised():  # And it's longer there, to cover the shoulder, but not into the crook of a bent arm.
        long = long + (.045 if S.FORE[s] @ (S.ELBOW[s] - S.SHOULDER[s]) > 0 else -.020) * np.clip(np.cos(turn) * s, 0, 1) ** 2
    neck = at(0, -.022, 1.520)
    r = .104 + .80 * long * t
    q = np.stack([np.cos(turn)[None] * r * 1.08, np.sin(turn)[None] * r * .98, np.broadcast_to(-.55 * long * t - .034 * np.sin(turn)[None] * (1 - t), r.shape)], -1) + neck
    start = S.put(q)
    # Over raised arms it needs a longer hem, or it's pulled up to the neck.
    wide, steep, grip = (1.24, .10, .92) if raised() else (.74, .70, .25)
    r = .104 + wide * long * t
    rest = np.stack(np.broadcast_arrays(np.cos(turn)[None] * r, np.sin(turn)[None] * r, -long * t * steep), -1)
    held = np.zeros((rows, columns))
    held[:2] = 1
    if raised():  # It begins as a wide cone above the arms, and falls on them.
        r = .104 + .92 * long * t
        q = np.stack([np.cos(turn)[None] * r * 1.08, np.sin(turn)[None] * r * .98, .62 * (r - .104) + .030 * ramp(t, 0., .2) - .034 * np.sin(turn)[None] * (1 - t)], -1) + neck
        start = np.where(held[..., None] > 0, start, S.put(q))
    start = np.where(held[..., None] > 0, start, outside(start, solid, .024, 2))
    p = drape(start, rest, held, solid, .023, steps=190, rounds=16, stiff=.12, weight=12., grip=grip)
    p = smooth(outside(finer(smooth(p, True, 3)), solid, .023, 2), True, 9)
    # It lies on the hood.
    out = outward(smooth(p, True, 4), True, S.put(at(0, -.02, 1.36)))
    p = clear(p, out, hood, .010)
    for i in range(14):  # The collar lies even round the neck.
        soft = p[i]
        for _ in range(60):
            soft = soft * .5 + (np.roll(soft, 1, 0) + np.roll(soft, -1, 0)) * .25
        p[i] += (soft - p[i]) * (1 - i / 14)
    out = outward(smooth(p, True, 4), True, S.put(at(0, -.02, 1.36)))
    p = S.off_string(p, gap=.022 if raised() else .018)
    sheet(base, p[::2, ::2], out[::2, ::2], .0020, True, k=0., back=False)
    first = len(feathers.v)
    cover(feathers, p, out)
    for i in range(first, len(feathers.v)):
        feathers.v[i] = S.off_string(feathers.v[i])
    top = p[1] + out[1] * .008
    rim.tube(np.vstack([top, top[:1]]), [.0082, .0082], sides=12, step=.005, ridge=.12)
    cord.tube(np.vstack([top, top[:1]]) + at(0, 0, -.0065) + np.vstack([out[1], out[1][:1]]) * .0062, [.0030, .0030], sides=8, step=.004, ridge=.25)
    say("cape")
    return p


def clear(p, out, points, gap, reach=.020, times=12):
    """Lifts cloth off points that are below it."""
    low, high = points.min(0), points.max(0)
    cell = .012
    size = np.ceil((high - low) / cell).astype(int) + 1
    first = {}
    for i, key in enumerate(map(tuple, ((points - low) / cell).astype(int))):
        first.setdefault(key, []).append(i)
    lift = np.zeros(p.shape[:2])
    r = int(np.ceil(reach / cell))
    around = [(a, b, c) for a in range(-r, r + 1) for b in range(-r, r + 1) for c in range(-r, r + 1)]
    for i in range(p.shape[0]):
        for j in range(0, p.shape[1], 2):
            key = ((p[i, j] - low) / cell).astype(int)
            if (key < -r).any() or (key > size + r).any():
                continue
            near = [k for a in around for k in first.get((key[0] + a[0], key[1] + a[1], key[2] + a[2]), ())]
            if near:
                q = points[near] - p[i, j]
                up = q @ out[i, j]
                side = np.linalg.norm(q - up[:, None] * out[i, j], axis=1)
                ok = (side < .010) & (np.abs(up) < reach * 1.5)
                if ok.any():
                    lift[i, j] = max(up[ok].max() + gap, 0)
        lift[i, 1::2] = np.maximum(lift[i, ::2], np.roll(lift[i, ::2], -1))
    for _ in range(times):
        wide = np.maximum.reduce([lift * 1., (np.roll(lift, 1, 1) + np.roll(lift, -1, 1)) / 2, (np.vstack([lift[:1], lift[:-1]]) + np.vstack([lift[1:], lift[-1:]])) / 2])
        lift = wide
    return p + out * lift[..., None]


def plume(part, line, side, wide, k, seed=0.):
    """One long feather along a line. `side` is which way it is wide."""
    n, m = len(line), 9
    t, s = np.linspace(0, 1, n)[:, None], np.linspace(-1, 1, m)[None]
    way = unit(np.gradient(line, axis=0))
    side = unit(side - way * (side * way).sum(-1, keepdims=True))
    out = np.cross(way, side)
    half = wide * np.clip(t / .12, .12, 1) ** .7 * np.clip((1.02 - t) / .45, 0, 1) ** .6
    ragged = 1 - .30 * np.clip(noise(np.stack(np.broadcast_arrays(t * 26, np.sign(s) * 3 + seed, 0.), -1), 1.) - .55, 0, 1) * 3
    a = s * half * ragged
    q = line[:, None] + side[:, None] * a[..., None] + out[:, None] * (-.22 * np.abs(a) + .003 * np.sin(t * 9 + seed) * s)[..., None] + way[:, None] * (np.abs(s) * half * .8)[..., None]
    i, j = np.arange(n - 1)[:, None] * m, np.arange(m - 1)[None]
    f = np.stack([i + j, i + j + 1, i + m + j + 1, i + m + j], -1).reshape(-1, 4)
    part.add(q.reshape(-1, 3), f, np.stack(np.broadcast_arrays(s, t, seed), -1).reshape(-1, 3), np.broadcast_to(k, q.shape[:2]).reshape(-1) if np.ndim(k) else k)
    part.tube(line[::4] + out[::4] * .0006, [.0016, .0006], sides=6, step=.008, ridge=0, k=-1.)


