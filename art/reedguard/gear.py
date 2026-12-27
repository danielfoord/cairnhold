"""The belt, and what each of them carries: a hooked knife for cutting reeds, a line with a lead
to sound a ford, pipes made from reeds, or a gourd for water."""

import numpy as np

import stance as S
from cloth import smooth
from kit import TAU, carve, egg, noise, rod, settle, slope, smax, smin, spline, unit
from shapes import buckle, dome, frame, lathe, outward, quads, ribbon, sew, sheet
from stance import at

OFF = .0350  # The belt lies on the scales.
UP = at(0, 0, 1)


def on_belt(turn, drop=0., off=OFF):
    """A point of the belt, and which way is out. `turn` is in degrees, from their right."""
    a = np.radians(np.atleast_1d(np.asarray(turn, float)))
    p = S.waist(a, off, drop)
    return p, unit(slope(S.trunk, p) * [1, 1, 0])


def hang(turn, drop, off):
    p, n = on_belt(turn, drop, off)
    return p[0], n[0], unit(np.cross(UP, n[0]))


def belt(leather, brass, pouch):
    line, out = on_belt(np.linspace(0, 360, 260)[:-1])
    line, out = smooth(line[None], True, 10)[0], unit(smooth(out[None], True, 10)[0])
    ribbon(leather, line, out, .0540, .0056, closed=True)
    for e in (-1, 1):
        sew(leather, line + out * .0029 + UP * e * .0225, out, .0090, .0010, 2.)
        ribbon(leather, line + out * .0012 + UP * e * .0262, out, .0050, .0072, 1., closed=True)
    # The buckle is a plate with waves on it.
    p, n, t = hang(96, 0, OFF + .0070)

    def plate(q):
        q = q - p
        x, y, z = q @ t, q @ UP, q @ n
        d = (np.abs(x / .0410) ** 4 + np.abs(y / .0345) ** 4) ** .25 - 1
        top = .0030 - .8 * x * x * 6
        for y0 in (-.0130, .0, .0130):
            top = top + .0016 * np.exp(-((y - y0 - .0034 * np.sin(x * 190 + y0 * 90)) / .0022) ** 2) * (np.abs(d) > .12)
        top = top + .0018 * np.exp(-((d + .07) / .045) ** 2)
        return smax(d * .035, np.abs(z - top + .003) - .003, .0012)

    carve(p - .058, p + .058, .0011, plate, brass)
    for a in (72, 62, 120, 130):
        q, m, _ = hang(a, 0, OFF + .0030)
        dome(brass, q, m, .0056)
    # The end of it is tucked under itself and hangs down.
    c, m = on_belt(np.linspace(82, 70, 8), 0, OFF + .0062)
    q, side = c[-1], unit(np.cross(UP, m[-1]))
    fall = [q + m[-1] * .006 + UP * .020 - side * .004, q + m[-1] * .012 - UP * .012 - side * .004, q + m[-1] * .020 - UP * .070 - side * .006, q + m[-1] * .034 - UP * .135 - side * .003, q + m[-1] * .044 - UP * .185]
    line = spline(fall, 80)
    way = unit(np.gradient(line, axis=0))
    face = unit(np.cross(way, np.cross(np.broadcast_to(m[-1], way.shape), way)))
    ribbon(leather, line, face, np.interp(np.linspace(0, 1, 80), [0, .90, 1], [.0420, .0420, .0060]), .0042)
    # A pouch behind their right hip.
    p, n, t = hang(-52, .078, OFF + .030)

    def bag(q):
        q = np.stack([(q - p) @ t, (q - p) @ n, (q - p) @ UP], -1)
        x, y, z = np.abs(q[..., 0]) / (.062 - .12 * q[..., 2]), np.abs(q[..., 1]) / (.028 - .12 * q[..., 2]), np.abs(q[..., 2]) / .054
        d = ((x ** 3.2 + y ** 3.2 + z ** 3.2) ** (1 / 3.2) - 1) * .031
        lid = smax(np.abs(d - .0026) - .0017, np.maximum(-.024 + .44 * np.abs(q[..., 0]) - q[..., 2], -.014 - q[..., 1]), .002)
        return np.minimum(d + (noise(q * [1, 1, .6], 55) - .5) * .0055, lid)

    carve(p - .095, p + .095, .0019, bag, pouch)
    q = settle(bag, np.array([p + n * .040 - UP * .012]), .0010, 8)
    dome(brass, q[0], n, .0070)
    for e in (-1, 1):
        c = p + t * e * .030
        b = hang(-52, 0, OFF + .0054)[0] + t * e * .030
        line = spline([c + UP * .014 + n * .026, c + UP * .040 + n * .010, b - UP * .030, b, b + UP * .026, b + UP * .0325 - n * .004, b + UP * .028 - n * .010], 60)
        ribbon(pouch, line, np.cross(t, unit(np.gradient(line, axis=0))) * np.sign(np.cross(t, UP) @ n), .0190, .0034, 1.)


def strand(part, line, r):
    """Rope of three strands along a line, as the Bridgeward's."""
    far = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    n = int(far / (r * .75))
    c = spline(line, n)
    way = unit(np.gradient(c, axis=0))
    a = np.zeros_like(c)
    a[0] = frame(way[0])[0]
    for i in range(1, n):
        a[i] = unit(a[i - 1] - way[i] * (a[i - 1] @ way[i]))
    b = np.cross(way, a)
    turn = np.linspace(0, far, n) / (r * 7) * TAU
    th = np.linspace(0, TAU, 7, False)
    for phase in (0, TAU / 3, 2 * TAU / 3):
        out = a * np.cos(turn + phase)[:, None] + b * np.sin(turn + phase)[:, None]
        up = np.cross(way, out)
        v = c[:, None] + out[:, None] * r * .52 + (out[:, None] * np.cos(th)[:, None] + up[:, None] * np.sin(th)[:, None]) * r * .56
        part.add(v.reshape(-1, 3), quads(n, 7, True), np.stack(np.broadcast_arrays(th[None] * r, np.linspace(0, far, n)[:, None], phase), -1).reshape(-1, 3), 0.)


def loop(leather, turn, wide, low):
    """A loop over the belt. Gives back where it ends below."""
    p, n, t = hang(turn, 0, OFF + .0062)
    line = spline([p - UP * low + n * .004, p - UP * .034 + n * .001, p, p + UP * .028, p + UP * .034 - n * .006], 50)
    ribbon(leather, line, np.cross(t, unit(np.gradient(line, axis=0))) * np.sign(np.cross(t, UP) @ n), wide, .0036, 1.)
    return p - UP * low, n, t


def knife(steel, wood, leather, brass):
    """The hook that cuts reeds: a short handle, and a blade that bends like a claw."""
    p, n, t = loop(leather, 18, .030, .055)
    c = p + n * .014 - UP * .004
    down = unit(-UP + n * .10 - t * .10)
    ahead = unit(t - down * (t @ down))
    flat = np.cross(down, ahead)
    ring = c + ahead * np.cos(np.linspace(0, TAU, 40))[:, None] * .019 + flat * np.sin(np.linspace(0, TAU, 40))[:, None] * .015
    ribbon(leather, ring, unit(ring - c), .0260, .0032, 1.)
    s = np.linspace(-.062, .060, 50)
    lathe(wood, c, -down, np.c_[np.r_[-.064, s, .063], np.r_[.002, .0125 + .0022 * np.cos((s + .062) / .122 * TAU) + .0028 * (s > .046), .004]], 26, squash=(1.15, .85), first=ahead)
    lathe(brass, c + down * .064, down, [(-.006, .0135), (-.005, .0155), (.005, .0145), (.007, .0090)], 26)
    n_ = 120
    u = np.linspace(0, 1, n_)
    line = spline([(0, .062), (.006, .110), (.030, .165), (.080, .195), (.130, .180), (.158, .138)], n_)
    way = unit(np.gradient(line, axis=0))
    inner = np.stack([way[:, 1], -way[:, 0]], -1)
    w = np.interp(u, [0, .1, .5, .8, 1], [.0085, .0100, .0130, .0095, .0004])
    x = np.linspace(-1, 1, 15)
    high = .0026 * np.clip(1 - np.clip((x + .3) / 1.3, 0, 1) ** 1.2, 0, 1) * np.clip((1 + x) * 6 + .3, 0, 1)
    q = line[:, None] + inner[:, None] * (x[None] * w[:, None])[..., None] * -1
    v = np.concatenate([c + ahead * q[..., :1] + down * q[..., 1:] + flat * h for h in (high[None, :, None] + .0002, -high[None, :, None] - .0002)], 1)
    v[:, 15:] = v[:, 15:][:, ::-1]
    f = quads(n_, 30, True)
    steel.add(v.reshape(-1, 3), f, np.stack(np.broadcast_arrays(np.r_[x, x[::-1]][None] * .01, 0., u[:, None] * .3), -1).reshape(-1, 3), 0.)


def lead(cord, metal, rag, leather):
    """A line with rags knotted in at every foot, and a lead at its end."""
    p, n, t = loop(leather, 14, .024, .040)
    c = p + n * .020 - UP * .060
    for i in range(7):
        a = np.linspace(0, TAU, 80)
        r = .050 + .004 * np.sin(i * 2.4)
        q = c + n * (.0060 * (i % 3) - .004) + t * .003 * np.cos(i * 2.9)
        ring = q + t * np.cos(a)[:, None] * r * .62 + UP * np.sin(a)[:, None] * r * (1.30 + .03 * (i % 2)) + n * (.006 * np.sin(a * 2 + i))[:, None]
        strand(cord, ring + unit(ring - q) * (.008 * (i // 3)), .0044)
    tail = spline([c + UP * .06 + n * .018, c + t * .014 + n * .022, c - UP * .080 + t * .018 + n * .020, c - UP * .165 + t * .014 + n * .018], 60)
    strand(cord, tail, .0040)
    a, b = tail[-1], unit(at(.02, .03, -1))
    lathe(metal, a, b, [(-.004, .0040), (0, .0075), (.012, .0095), (.050, .0155), (.072, .0165), (.080, .0120), (.081, .0005)], 24, rough=.0016)
    for i in (22, 40, 52):
        q = tail[i]
        lathe(rag, q, b, [(-.007, .0040), (-.004, .0085), (.004, .0085), (.007, .0040)], 14, rough=.003)
        for e in (-1, 1):
            u = np.linspace(0, 1, 9)
            line = spline([q, q + t * e * .010 + n * .006 - UP * .006, q + t * e * .014 + n * .007 - UP * .026], 9)
            ribbon(rag, line, n, .0080 + .004 * u, .0014)


def pipes(reed, cord, leather):
    """Seven reeds, from long to short, that they play in the evening."""
    p, n, t = loop(leather, 18, .022, .050)
    c = p + n * .016 - UP * .010
    lean = unit(-UP + t * .16 + n * .08)
    across = unit(t - lean * (t @ lean))
    out = np.cross(lean, across) * np.sign(np.cross(lean, across) @ n)
    for i in range(7):
        long, r = .150 - .0145 * i, .0088 - .00045 * i
        q = c + across * (i - 3) * .0166 + out * .0030 * np.sin(i * 2.1)
        s = np.linspace(0, long, 40)
        knot = .0011 * np.exp(-((s - long * .45) / .0022) ** 2)
        lathe(reed, q, lean, np.c_[np.r_[.010, 0, 0, s, long], np.r_[r * .70, r * .70, r, r + knot, .0005]], 20, rough=.0005)
    for s in (.022, .060):
        for j in range(4):
            a = np.linspace(0, TAU, 80, False)
            ring = c + lean * (s + j * .0040) + across * (np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .35 * .0615)[:, None] + out * (np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .6 * .0115)[:, None]
            cord.tube(np.vstack([ring, ring[:1]]), [.0021, .0021], sides=7, step=.003, ridge=.25)
    cord.tube([c + lean * .022 - across * .030 + out * .010, p + n * .006 + UP * .012, c + lean * .022 + across * .030 + out * .010], [.0022, .0022], sides=7, step=.003, ridge=.25)


def gourd(skin, cork, cord, leather):
    """A gourd in a net of cord."""
    p, n, t = loop(leather, 16, .024, .046)
    c = p + n * .046 - UP * .100
    lean = unit(UP - n * .16)
    shape = [(-.062, .0008), (-.058, .0200), (-.044, .0380), (-.022, .0480), (.004, .0470), (.026, .0350), (.040, .0245), (.052, .0225), (.066, .0250), (.078, .0215), (.088, .0130), (.098, .0105), (.104, .0110)]
    fine = spline(shape, 60)
    lathe(skin, c, lean, fine, 48, rough=.0018)
    lathe(cork, c + lean * .100, lean, [(0, .0080), (.012, .0092), (.017, .0086), (.018, .0004)], 18, rough=.001)
    a, b, _ = frame(lean)
    r = lambda s: np.interp(s, fine[:, 0], fine[:, 1]) + .0012
    for i in range(9):
        for e in (-1, 1):
            s = np.linspace(-.050, .046, 30)
            w = i * TAU / 9 + e * (s + .05) * 9.
            cord.tube(c + lean * s[:, None] + (a * np.cos(w)[:, None] + b * np.sin(w)[:, None]) * r(s)[:, None], [.0014, .0014], sides=6, step=.003, ridge=.2)
    for s in (-.050, .046, .050):
        w = np.linspace(0, TAU, 60)
        cord.tube(c + lean * s + (a * np.cos(w)[:, None] + b * np.sin(w)[:, None]) * (r(np.array(s)) + .001), [.0024, .0024], sides=7, step=.003, ridge=.2)
    cord.tube([c + lean * .050 + n * .026, p + n * .012 + UP * .010, c + lean * .050 - n * .024], [.0026, .0026], sides=7, step=.003, ridge=.25)
