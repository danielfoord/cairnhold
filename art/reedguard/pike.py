"""The pike, made to look like a bulrush: an ash pole with bands like the knots of a reed, a
thick brown winding near its top that keeps the water from running down, and a head like a leaf.

In its own space: z goes up the pole from the ground.
"""

import numpy as np

import stance as S
from kit import TAU, carve, noise, rod, smax, spline, unit
from shapes import dome, frame, lathe, move, quads, ribbon, table

FOOT = S.on_pike(np.array(0.))
_a = unit(np.cross([0, 1., 0], S.PIKE_UP))
FRAME = np.stack([_a, np.cross(S.PIKE_UP, _a), S.PIKE_UP], 1)  # Its x goes to their right.
WOUND = (2.80, 3.06)  # Where the winding is.
NECK = 3.235  # Where the head starts.


def radius(z):
    return np.interp(z, [0, .2, 1.3, 2.4, 3.1, NECK], [.0195, .0200, .0192, .0178, .0160, .0150])


def in_place(*parts):
    for part in parts:
        move(part, FRAME, FOOT)


def pole(wood, iron, brass, brown, leather, cord):
    z = np.linspace(.10, NECK, 700)
    th = np.linspace(0, TAU, 28, False)
    near = np.stack(np.broadcast_arrays(np.cos(th)[None] * .02, np.sin(th)[None] * .02, z[:, None] * .12), -1)
    r = radius(z)[:, None] * (1 + .030 * (noise(near, 60) - .5)) + .0012 * (noise(near + 5, 25) - .5)
    v = np.stack(np.broadcast_arrays(np.cos(th)[None] * r, np.sin(th)[None] * r, z[:, None]), -1)
    wood.add(v.reshape(-1, 3), quads(len(z), 28, True), np.stack([v[..., 0], v[..., 2], v[..., 1]], -1).reshape(-1, 3), 0.)
    # The shoe, with a blunt spike for the river bed.
    lathe(iron, (0, 0, 0), (0, 0, 1), [(.0, .0010), (.004, .0060), (.030, .0105), (.060, .0140), (.066, .0205), (.072, .0225), (.078, .0215), (.130, .0222), (.200, .0212), (.204, .0220), (.210, .0218), (.212, .0200)], 30, rough=.0012)
    for a in (0, np.pi):
        dome(iron, (np.cos(a) * .0212, np.sin(a) * .0212, .170), (np.cos(a), np.sin(a), 0), .0042)
    # Knots of a reed.
    for h in (.62, 1.72, 2.24, 2.70):
        r = radius(h)
        lathe(brass, (0, 0, h), (0, 0, 1), [(-.0130, r - .001), (-.0125, r + .0020), (-.0040, r + .0026), (-.0025, r + .0058), (.0025, r + .0058), (.0040, r + .0026), (.0125, r + .0020), (.0130, r - .001)], 30)
    # Leather where the hands go: at rest, and lower down for the thrust.
    for low, high in ((1.17, 1.56), (.78, 1.06)):
        n = int((high - low) / .0021)
        s = np.linspace(low, high, n)
        turn = (s - low) / .0245
        t = turn[:, None] - th[None] / TAU
        t = t - np.floor(t)
        r = radius(s)[:, None] + .0012 + .0013 * (1 - t) - .0010 * np.exp(-(t / .06) ** 2)
        v = np.stack(np.broadcast_arrays(np.cos(th)[None] * r, np.sin(th)[None] * r, s[:, None]), -1)
        leather.add(v.reshape(-1, 3), quads(n, 28, True), np.stack([v[..., 0], v[..., 2], v[..., 1]], -1).reshape(-1, 3), 0.)
        for h in (low, high):
            for i in range(3):
                q = np.stack([np.cos(th) * (radius(h) + .0024), np.sin(th) * (radius(h) + .0024), 0 * th + h + (i - 1) * .0036], -1)
                cord.tube(np.vstack([q, q[:1]]), [.0021, .0021], sides=7, step=.003, ridge=.2)
    # The winding: tarred hair, packed tight like the seeds of a bulrush.
    low, high = WOUND
    n, m = 320, 150
    s, th = np.linspace(low, high, n), np.linspace(0, TAU, m, False)
    x = (s - low) / (high - low)
    r = .0160 + .0215 * np.clip(1 - np.abs(2 * x - 1) ** 7, 0, 1) ** .55
    near = np.stack(np.broadcast_arrays(np.cos(th)[None] * .035, np.sin(th)[None] * .035, s[:, None]), -1)
    r = r[:, None] * (1 + .10 * (noise(near, 26) - .5)) + .0030 * (noise(near, 330) - .5) + .0022 * (noise(near + 9, 150) - .5)
    v = np.stack(np.broadcast_arrays(np.cos(th)[None] * r, np.sin(th)[None] * r, s[:, None]), -1)
    brown.add(v.reshape(-1, 3), quads(n, m, True), v.reshape(-1, 3), x[:, None].repeat(m, 1).ravel())
    for h in (low - .004, high + .002):
        for i in range(4):
            q = np.stack([np.cos(th) * .0195, np.sin(th) * .0195, 0 * th + h + (i - 1.5) * .0042], -1)
            cord.tube(np.vstack([q, q[:1]]), [.0025, .0025], sides=7, step=.003, ridge=.2)
    in_place(wood, iron, brass, brown, leather, cord)


def blade(part, start, long, widths, thick, rib, bend=None, nicks=0., n=300, m=41):
    """A leaf with a rib. `widths` has rows of (0 to 1 along it, half its width)."""
    u = np.linspace(0, 1, n)
    w, = table(u, widths)
    w = np.maximum(w, .0003)
    t = np.interp(u, [0, .75, .95, 1], [thick, thick * .7, thick * .4, .0004])
    x = np.sin(np.linspace(-np.pi / 2, np.pi / 2, m))
    ax = np.abs(x)[None]
    high = t[:, None] * np.maximum(1 - ax ** 1.1, 0) + rib * np.exp(-(x[None] * w[:, None] / .0062) ** 2) * np.interp(u, [0, .8, .97, 1], [1, .7, .1, 0])[:, None] + .0003
    bite = nicks * np.clip(noise(np.stack([u * 30, 0 * u + 3., 0 * u], -1), 1.) - .68, 0, 1) * 5
    side = np.stack([x[None] * (w * (1 - bite * .05))[:, None], high, np.broadcast_to((start + u * long)[:, None], high.shape)], -1)
    v = np.concatenate([side, side[:, ::-1] * [1, -1, 1]], 1)
    flow = np.stack([v[..., 0], np.sign(v[..., 1]) * .5, v[..., 2]], -1)
    if bend is not None:
        v = bend(v)
    part.add(v.reshape(-1, 3), quads(n, 2 * m, True), flow.reshape(-1, 3), 0.)


def collar(brass, low, high, r, swell):
    """The socket, with leaves round it."""
    s = np.linspace(0, 1, 30)
    line = r + swell * np.exp(-((s - .50) / .16) ** 2) + swell * .55 * np.exp(-((s - .04) / .05) ** 2) + swell * .4 * np.exp(-((s - .92) / .05) ** 2)
    line = np.r_[r * .6, line, .008]
    lathe(brass, (0, 0, 0), (0, 0, 1), np.c_[np.r_[low, low + s * (high - low), high + .003], line], 36)


def plain(steel, brass):
    """A narrow leaf, worn from the whetstone."""
    collar(brass, NECK - .055, NECK + .045, .0170, .0085)
    blade(steel, NECK + .030, .345, [(0, .0125), (.10, .0165), (.26, .0315), (.40, .0365), (.55, .0335), (.75, .0220), (.92, .0085), (1, .0003)], .0046, .0052, nicks=1.)
    in_place(steel, brass)


def river(steel, brass):
    """River Steel: a leaf half as long again and twice as wide, that is broad enough to see
    from the other bank, and two smaller ones that curl away from it below."""
    collar(brass, NECK - .060, NECK + .070, .0190, .0135)
    blade(steel, NECK + .045, .570, [(0, .0150), (.07, .0220), (.18, .0560), (.29, .0790), (.38, .0820), (.50, .0720), (.66, .0500), (.82, .0290), (.93, .0130), (1, .0003)], .0066, .0066, n=420, m=61)
    for s in (-1, 1):
        start = NECK + .040
        def bend(v, s=s):
            u = (v[..., 2] - start) / .205
            c = spline([(s * .010, 0, start), (s * .040, 0, start + .035), (s * .082, 0, start + .062), (s * .118, 0, start + .060), (s * .138, 0, start + .034), (s * .140, 0, start + .006)], 80)
            at = np.linspace(0, 1, 80)
            p = np.stack([np.interp(u, at, c[:, i]) for i in range(3)], -1)
            way = unit(np.gradient(c, axis=0))
            side = np.stack([way[:, 2], 0 * at, -way[:, 0]], -1)
            q = np.stack([np.interp(u, at, side[:, i]) for i in range(3)], -1)
            return p + q * v[..., :1] + np.array([0, 1., 0]) * v[..., 1:2]
        blade(steel, start, .205, [(0, .0100), (.15, .0145), (.40, .0215), (.62, .0190), (.84, .0095), (1, .0003)], .0045, .0030, bend, n=120, m=25)
    for i in range(3):  # Rings of the socket.
        lathe(brass, (0, 0, NECK - .066 - i * .012), (0, 0, 1), [(-.004, .0150), (-.003, .0195), (.003, .0195), (.004, .0150)], 30)
    in_place(steel, brass)
