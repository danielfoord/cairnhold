"""The bow, its string, and arrows. In the bow's own space the grip is at 0, x is to the right, y
to the target and z up: `stance.py` says how the limbs bend. A limb is pale willow on the side of the
target and dark horn on the other, with teal silk round both, and it ends in horn and gold."""

import numpy as np

import stance as S
from kit import TAU, noise, unit
from shapes import lathe, move, quads, ramp
from stance import at

ARROW = .775  # From the string to the point.


def sweep(part, c, x, y, across, up, k=0., grain=None):
    """A closed shape along a line. `across` and `up` have each ring of it, along `x` and `y`."""
    n, m = across.shape
    v = c[:, None] + x[:, None] * across[..., None] + y[:, None] * up[..., None]
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    flow = np.stack([across, np.broadcast_to(far[:, None], across.shape), up], -1).reshape(-1, 3) if grain is None else grain
    v = np.concatenate([v.reshape(-1, 3), c[:1] + (x[0] * across[0].mean() + y[0] * up[0].mean()), c[-1:] + (x[-1] * across[-1].mean() + y[-1] * up[-1].mean())])
    flow = np.concatenate([flow, flow[:1], flow[-1:]])
    j = np.arange(m)
    j2 = (j + 1) % m
    f = np.concatenate([quads(n, m, True), np.stack([np.full(m, n * m), j2, j, j], 1), np.stack([np.full(m, n * m + 1), (n - 1) * m + j, (n - 1) * m + j2, (n - 1) * m + j2], 1)])
    q = (n // 2) * m + np.arange(m)
    a, b, d = v[f[q, 0]], v[f[q, 1]], v[f[q, 3]]
    if (np.cross(b - a, d - a) * (a - v[q].mean(0))).sum() < 0:  # A triangle has its last corner twice.
        f = np.where(f[:, 2:3] == f[:, 3:], f[:, [2, 1, 0, 0]], f[:, ::-1])
    part.add(v, f, flow, k)


def section(s):
    """Half the width of the limb, and how thick willow and horn are."""
    w = np.interp(s, [0, .09, .16, .30, .55, .80, .90], [.0195, .0200, .0232, .0225, .0190, .0135, .0100])
    willow = np.interp(s, [0, .09, .30, .55, .80, .90], [.0185, .0180, .0165, .0145, .0110, .0085])
    horn = np.interp(s, [0, .09, .30, .55, .80, .90], [.0170, .0165, .0145, .0125, .0095, .0080])
    return w, willow, horn


def limb(end, willow, horn, silk, gold, tip):
    """`end` is 1 for the upper limb and -1 for the lower one."""
    y, z, turn = S.limb(S.BOW.much)

    def on(s):
        f = lambda m: np.interp(s, S._s, m)
        t = f(turn)
        c = np.stack([0 * s, f(y), f(z) * end], -1)
        return c, np.broadcast_to(at(1, 0, 0), c.shape), np.stack([0 * s, np.cos(t), np.sin(t) * end], -1)

    s = np.linspace(.078, .885, 260)
    c, x, up = on(s)
    w, a, b = section(s)
    turn_ = np.linspace(0, np.pi, 15)
    arc = lambda h: np.sign(np.sin(turn_)) * np.abs(np.sin(turn_))[None] ** .72 * h[:, None]
    lively = 1 + .05 * (noise(np.stack([s * 0, s * 0, s * 9 + end], -1), 1.)[:, None] - .5)
    flat = np.linspace(-1, 1, 7)[1:-1]
    ring = np.concatenate([w[:, None] * np.cos(turn_)[None] * lively, w[:, None] * flat[None]], 1)
    sweep(willow, c, x, up, ring, np.concatenate([arc(a) + .0008, np.full((len(s), 5), .0008)], 1))
    ring = np.concatenate([.95 * w[:, None] * np.cos(turn_)[None], .95 * w[:, None] * flat[None]], 1)
    sweep(horn, c, x, up, ring, -np.concatenate([arc(b) - .0002, np.full((len(s), 5), -.0002)], 1), k=np.r_[np.repeat(np.linspace(0, .8, len(s)), 20), 0, .8])

    def round_(part, low, high, more, wave=0., n=60, k=0.):
        s = np.linspace(low, high, n)
        c, x, up = on(s)
        w, a, b = section(s)
        th = np.linspace(0, TAU, 28, False)
        e = np.ones(n)
        e[[0, -1]] = .90
        grow = more * e + wave * np.abs(np.sin((s - low) / .0030 * np.pi))
        h = np.where(np.sin(th) > 0, a[:, None], b[:, None]) + grow[:, None]
        sweep(part, c, x, up, (w[:, None] + grow[:, None]) * np.sign(np.cos(th)) * np.abs(np.cos(th)) ** .92, h * np.sign(np.sin(th)) * np.abs(np.sin(th)) ** .80, k)

    for low, high in ((.092, .150), (.330, .374), (.560, .600), (.765, .800)):
        round_(silk, low, high, .0016, .0009, 150)
        for s in (low - .0020, high + .0020):
            round_(gold, s - .0028, s + .0028, .0030, 0, 8)
    # Horn where the string sits, with a groove for it, and a gold tip that turns away.
    s = np.linspace(.846, .918, 60)
    c, x, up = on(s)
    w, a, b = section(s)
    th = np.linspace(0, TAU, 28, False)
    r = (w + a + b) / 3 + .0040 * ramp(s, .846, .862) - .0042 * np.exp(-((s - S.NOCK) / .0042) ** 2) + .0016
    r[0] = r[1] * .9
    sweep(tip, c, x, up, r[:, None] * np.cos(th)[None], r[:, None] * np.sin(th)[None] * .95, k=.75)
    s = np.linspace(.914, S.LIMB, 40)
    c, x, up = on(s)
    r = np.interp(s, [.914, .918, .924, .932, .940, S.LIMB], [.0096, .0122, .0100, .0084, .0066, .0030])
    sweep(gold, c, x, up, r[:, None] * np.cos(th)[None], r[:, None] * np.sin(th)[None])


def grip(leather, gold, bone):
    """Eel skin, wound round willow, with a small plate where the arrow passes."""
    y, z, _ = S.limb(S.BOW.much)
    s = np.linspace(-.086, .086, 190)
    c = np.stack([0 * s, np.interp(np.abs(s), S._s, y), np.sign(s) * np.interp(np.abs(s), S._s, z)], -1)
    th = np.linspace(0, TAU, 36, False)
    lap = ((s[:, None] / .0155 + th[None] / TAU) % 1.)
    r = S.GRIP_R - .0016 + .0016 * lap ** .7 + .0020 * np.exp(-(s[:, None] / .035) ** 2) * (np.sin(th) < 0) + .0010 * (np.abs(s[:, None]) > .080)
    x = np.broadcast_to(at(1, 0, 0), c.shape)
    sweep(leather, c, x, np.broadcast_to(at(0, 1, 0), c.shape), r * np.cos(th)[None], r * np.sin(th)[None])
    for e in (-1, 1):
        lathe(gold, (0, np.interp(.087, S._s, y), e * .087), (0, 0, e), [(-.005, .0205), (-.004, .0235), (.004, .0235), (.005, .0205)], 36)
    # The plate.
    t = np.linspace(-1, 1, 24)
    wide = np.sqrt(np.clip(1 - t ** 2, 0, 1)) * .75
    turn = np.pi + np.linspace(-1, 1, 16)[None] * wide[:, None]
    q = np.stack([np.cos(turn) * (S.GRIP_R + .0016), np.sin(turn) * (S.GRIP_R + .0016), np.broadcast_to((S.REST + .012 + t * .020)[:, None], turn.shape)], -1)
    bone.add(q.reshape(-1, 3), quads(24, 16), q.reshape(-1, 3) * 0, .1)


def string(part, serving):
    b = S.BOW
    top, low = at(0, *b.tip), at(0, b.tip[0], -b.tip[1])
    nock = b.nock if b.draw > S.BRACE + .002 else (top + low) / 2 * [1, 1, 0] + at(0, 0, S.REST)
    behind = at(0, -.0085, 0)
    for end, sign in ((top, 1), (low, -1)):
        a, c = end + behind, nock
        way = unit(a - c)
        part.tube([a + way * .002, a * .5 + c * .5, c], [S.STRING_R * .95] * 2, sides=8, step=.02, ridge=0)
        serving.tube([a - way * .002, a - way * .075], [S.STRING_R * 1.45, S.STRING_R * 1.15], sides=9, step=.0022, ridge=.12)
        serving.tube([c, c + way * .085], [S.STRING_R * 1.30, S.STRING_R * 1.30], sides=9, step=.0022, ridge=.12)
        # The loop round the horn.
        th = np.linspace(0, TAU, 40)
        out = np.stack([np.cos(th) * .0150, np.sin(th) * .0145, 0 * th - sign * .006 * np.clip(-np.sin(th), 0, 1)], -1)
        part.tube(end + out, [S.STRING_R * .95] * 2, sides=8, step=.003, ridge=.05)


def feathering(part, r=.0055, low=.036, long=.135, high=.026, turns=3, first=0., k=(0., 0., 1.), splay=0.):
    """Three vanes, cut from the wing of a swan, along an arrow that points to +y from its nock at 0."""
    n, m = 30, 7
    t = np.linspace(0, 1, n)
    shape = high * np.interp(t, [0, .04, .16, .45, .80, 1], [.55, .90, 1.0, .86, .42, .02])
    for i in range(turns):
        a = first + i * TAU / turns
        out, side = at(np.cos(a), 0, np.sin(a)), at(-np.sin(a), 0, np.cos(a))
        u = np.linspace(0, 1, m)[None]
        wave = (noise(np.stack([t * 14 + i * 3, 0 * t, 0 * t + i], -1), 1.) - .5)[:, None] * .006 + splay * u
        back = -.020 * u * (1 + .2 * np.sin(t * 40))[:, None]  # The barbs lean back to the nock.
        q = out * (r + shape[:, None] * u)[..., None] + side * (wave * u + .0016 * np.sin(u * 2))[..., None] + at(0, 1, 0) * (low + long * t[:, None] + back)[..., None]
        flow = np.stack(np.broadcast_arrays(u, t[:, None], i * .37 + first), -1).reshape(-1, 3)
        part.add(q.reshape(-1, 3), quads(n, m), flow, k[i % len(k)])
        part.tube(out * r * .95 + at(0, 1, 0) * (low + long * t[::4])[:, None], [.0011, .0013], sides=6, step=.01, ridge=0, k=-1.)


def shaft(wood, silk, long=ARROW - .055, r=.0055):
    lathe(wood, (0, 0, 0), (0, 1, 0), np.c_[[.0045, 0, 0, .004, .012, .024, .10, long * .5, long, long], [.0020, .0040, .0052, .0060, .0062, r, r, r * 1.05, r * .95, .0005]], 12)
    for a, b in ((.026, .035), (.168, .180)):
        s = np.linspace(a, b, 14)
        lathe(silk, (0, 0, 0), (0, 1, 0), np.c_[np.r_[a, s, b], np.r_[r * .9, r + .0008 + .0004 * np.abs(np.sin(s * 2400)), r * .9]], 12)


def broadhead(steel, gold, at_=ARROW):
    """A leaf with a rib, on a socket."""
    n, x = 34, np.linspace(-1, 1, 11)
    t = np.linspace(0, 1, n)
    w = .0150 * np.interp(t, [0, .10, .32, .60, .85, 1], [.18, .55, 1., .72, .28, .02])
    rib = np.interp(t, [0, .6, 1], [.0052, .0030, .0006])
    top = (1 - np.abs(x)[None] ** .8) * rib[:, None] + .0004
    y = at_ - .068 + .068 * t
    rows = [np.stack(np.broadcast_arrays(x[None] * w[:, None], y[:, None], e * top), -1) for e in (1, -1)]
    v = np.concatenate([rows[0], rows[1][:, ::-1]], 1)
    steel.add(v.reshape(-1, 3), quads(n, 22, True), np.stack(np.broadcast_arrays(0., 0., y[:, None] + 0 * v[..., 0]), -1).reshape(-1, 3), 0.)
    lathe(gold, (0, at_ - .092, 0), (0, 1, 0), [(-.002, .0050), (0, .0066), (.010, .0070), (.026, .0050), (.032, .0030)], 16)


def arrow_frame():
    """Where the arrow on the string is: its nock, and the matrix that turns +y along it."""
    b = S.BOW
    nock = b.nock
    way = unit(at(-(S.GRIP_R + .0062), 0, S.REST) - nock)
    x = unit(np.cross(way, at(0, 0, 1)))
    turn = np.stack([x, way, np.cross(x, way)], 1)
    return b.world(nock + way * .001), b.frame.T @ turn


def in_place(parts, first):
    for part in parts:
        move(part, S.BOW.frame.T, S.BOW.grip, first.get(part, 0))

