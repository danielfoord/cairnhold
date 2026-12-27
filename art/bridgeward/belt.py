"""The belt, the scabbard and a pouch, and what only some of them carry: the key of the
bridge's gate, a line to throw to people in the river, a horn, or a scarf."""

import numpy as np

import stance as S
from cloth import smooth
from kit import TAU, carve, noise, settle, slope, smax, spline, unit
from shapes import buckle, dome, frame, lathe, outward, quads, ribbon, sew, sheet
from stance import at

OFF = .0275  # The belt lies on the coat.


def on_belt(turn, drop=0., off=OFF):
    """A point of the belt, and which way is out. `turn` is in degrees, from their right."""
    a = np.radians(np.atleast_1d(np.asarray(turn, float)))
    p = S.waist(a, off, drop)
    n = slope(S.trunk, p) * [1, 1, 0]
    return p, unit(n)


def build(leather, brass, scabbard, pouch):
    turn = np.linspace(0, 360, 260)[:-1]
    line, out = on_belt(turn)
    line, out = smooth(line[None], True, 8)[0], unit(smooth(out[None], True, 8)[0])
    ribbon(leather, line, out, .0460, .0050, closed=True)
    up = np.array([0, 0, 1.])
    for e in (-1, 1):
        sew(leather, line + out * .0026 + up * e * .0185, out, .0085, .0009, 2.)
    # The buckle, and the end that hangs from it.
    p, n = (a[0] for a in on_belt(78, 0, OFF + .0045))
    t = unit(np.cross(up, n))
    buckle(brass, p, n, t, .0640, .0460, .0042)
    for a in (92, 101, 110):
        q, m = (x[0] for x in on_belt(a, 0, OFF + .0026))
        dome(brass, q, m, .0050)
    c, m = on_belt(np.linspace(80, 64, 12), 0, OFF + .0058)
    fall = np.array([c[-1] + t * -.012 + m[-1] * .004, c[-1] + t * -.020 + m[-1] * .012 - up * .030, c[-1] + t * -.022 + m[-1] * .022 - up * .085, c[-1] + t * -.019 + m[-1] * .034 - up * .150, c[-1] + t * -.016 + m[-1] * .044 - up * .205])
    line = spline(np.vstack([c, fall]), 90)
    way = unit(np.gradient(line, axis=0))
    face = unit(np.cross(way, np.cross(np.broadcast_to(m[-1], way.shape), way)))
    ribbon(leather, line, face, np.interp(np.linspace(0, 1, 90), [0, .93, 1], [.0400, .0400, .0240]), .0040)
    ribbon(brass, line[-9:-1], face[-9:-1], np.linspace(.0415, .0300, 8), .0058)
    # The scabbard on their left hip, in a second belt that hangs from the first.
    top = on_belt(176, .010, OFF + .022)[0][0]
    along = unit(at(-.15, -.50, -.85))
    flat = unit(on_belt(176)[1][0] - along * (on_belt(176)[1][0] @ along))
    wide = np.cross(along, flat)
    middle = lambda s: top + along * (np.asarray(s)[..., None] - .075) + flat * (.012 * np.clip(np.asarray(s) / .8, 0, 1) ** 2)[..., None]

    def tube(part, low, high, grow, step=.006, closed=True):
        s = np.arange(low, high, step)
        w = np.interp(s, [0, .70, .80, .86], [.0375, .0350, .0290, .0060]) + grow
        h = np.interp(s, [0, .70, .84, .86], [.0110, .0092, .0070, .0040]) + grow
        th = np.linspace(0, TAU, 44, False)
        c, d = np.cos(th), np.sin(th)
        v = middle(s)[:, None] + (wide * (np.sign(c) * np.abs(c) ** .9)[:, None])[None] * w[:, None, None] + (flat * (np.sign(d) * np.abs(d) ** 1.1)[:, None])[None] * h[:, None, None]
        part.add(v.reshape(-1, 3), quads(len(s), 44, True), np.stack(np.broadcast_arrays(c[None] * .03, s[:, None], 0.), -1).reshape(-1, 3), 0.)
        if closed:
            for i in (0, len(s) - 1):
                part.add(np.vstack([v[i], v[i].mean(0)]), np.stack([np.arange(44), (np.arange(44) + 1) % 44, np.full(44, 44), np.full(44, 44)], 1)[:, :: 1 if i else -1], np.zeros((45, 3)), 0.)

    tube(scabbard, 0, .861, 0)
    tube(brass, -.004, .052, .0030, .004)
    tube(brass, .770, .866, .0030, .004)
    for s in (.052, .770):
        th = np.linspace(0, TAU, 60)
        w, h = np.interp(s, [0, .70, .80], [.0375, .0350, .0290]) + .003, np.interp(s, [0, .70, .84], [.0110, .0092, .0070]) + .003
        brass.tube(middle(np.array(s)) + wide * np.cos(th)[:, None] * w + flat * np.sin(th)[:, None] * h, [.0022, .0022], sides=8, step=.003, ridge=0)
    for s, a in ((.075, 160), (.215, 212)):
        th = np.linspace(0, TAU, 80)[:-1]
        c = middle(np.array(s))
        ring = c + wide * np.cos(th)[:, None] * .0405 + flat * np.sin(th)[:, None] * .0150
        ribbon(leather, ring, unit(ring - c), .0240, .0034, 1., closed=True)
        start = on_belt(a, .012, OFF + .004)[0][0]
        end = c + flat * .0160
        out = unit(flat + .4 * unit((start - S.trunk(start[None])[0]) * 0 + on_belt(a)[1][0]))
        ribbon(leather, spline([start + up * .016, start, start * .5 + end * .5 + out * .010, end, end + along * .010], 40), out, .0220, .0034, 1.)
        dome(brass, end + flat * .0030, flat, .0062)
    # A pouch, on the right and a little behind.
    p, n = (a[0] for a in on_belt(-34, .070, OFF + .030))
    t = unit(np.cross(up, n))

    def bag(q):
        q = np.stack([(q - p) @ t, (q - p) @ n, (q - p) @ up], -1)
        x, y, z = np.abs(q[..., 0]) / (.056 - .10 * q[..., 2]), np.abs(q[..., 1]) / (.027 - .10 * q[..., 2]), np.abs(q[..., 2]) / .047
        d = ((x ** 3.6 + y ** 3.6 + z ** 3.6) ** (1 / 3.6) - 1) * .030
        lid = smax(np.abs(d - .0024) - .0016, np.maximum(-.014 + 7. * q[..., 0] ** 2 - q[..., 2], -.014 - q[..., 1]), .002)
        return np.minimum(d + (noise(q * [1, 1, .6], 60) - .5) * .004, lid)

    carve(p - .085, p + .085, .0018, bag, pouch)
    q = settle(bag, np.array([p + n * .035 + up * .004]), .0010, 8)
    dome(brass, q[0], n, .0070)
    for e in (-1, 1):
        c = p + t * e * .026
        b = on_belt(-34, 0, OFF + .0048)[0][0] + t * e * .026  # Over the belt.
        line = spline([c + up * .010 + n * .024, c + up * .034 + n * .010, b - up * .026, b, b + up * .022, b + up * .0285 - n * .004, b + up * .024 - n * .010], 60)
        ribbon(leather, line, np.cross(t, unit(np.gradient(line, axis=0))) * np.sign(np.cross(t, up) @ n), .0170, .0032, 1.)


def hang(turn, drop, off):
    p, n = on_belt(turn, drop, off)
    return p[0], n[0], unit(np.cross([0, 0, 1.], n[0]))


def key(iron, ring):
    """The key of the bridge's gate, on a ring."""
    p, n, t = hang(38, .028, OFF + .016)
    a = np.linspace(0, TAU, 50)
    ring.tube(p + t * np.cos(a)[:, None] * .0230 + at(0, 0, 1) * np.sin(a)[:, None] * .0270, [.0026, .0026], sides=10, step=.003, ridge=0)
    down = unit(at(.03, .05, -1) + n * .10)
    c = p + at(0, 0, -.0270) + n * .004
    across = unit(t - down * (t @ down))
    bow = c + down * .020
    iron.tube(bow + across * np.cos(a)[:, None] * .0190 + down * np.sin(a)[:, None] * .0190, [.0040, .0040], sides=12, step=.003, ridge=.05)
    iron.tube([bow + down * .018, bow + down * .070, bow + down * .128], [.0052, .0046, .0052], sides=14, step=.003, ridge=.03)
    for s in (.030, .036):
        lathe(iron, bow + down * s, down, [(-.003, .005), (0, .0082), (.003, .005)], 20)
    for s, long in ((.104, .026), (.116, .020), (.124, .028)):
        iron.tube([bow + down * s, bow + down * s + across * long], [.0046, .0046], sides=8, step=.003, ridge=0, wide=(down, .8))


def rope(line, strap):
    """A coil with a loop at its end, to throw to people in the river."""
    p, n, t = hang(-62, .105, OFF + .028)
    up = at(0, 0, 1)
    for i in range(6):
        a = np.linspace(0, TAU, 90)
        r = .062 + .004 * np.sin(i * 2.4)
        c = p + n * (.0065 * (i % 3) - .004) + up * .002 * np.sin(i * 1.7) + t * .002 * np.cos(i * 2.9)
        ring = c + t * np.cos(a)[:, None] * r * .86 + up * np.sin(a)[:, None] * r * (1.12 + .02 * (i % 2)) + n * (.006 * np.sin(a * 2 + i))[:, None]
        strand(line, ring + unit(ring - c) * (.0105 * (i // 3)), .0052)
    end = [p + up * .070 + t * .010 + n * .020, p + t * .030 + n * .026, p - up * .075 + t * .036 + n * .024, p - up * .150 + t * .030 + n * .016]
    strand(line, spline(end, 60), .0052)
    loop = p + up * .068
    ribbon(strap, spline([loop - n * .006 - up * .030, loop + n * .026 - up * .020, loop + n * .024 + up * .012, loop + n * .002 + up * .046], 40), n, .0200, .0034, 1.)


def strand(part, line, r):
    """Rope of three strands along a line."""
    far = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    n = int(far / .0036)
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


def horn(bone, brass):
    """To call across the water."""
    p, n, t = hang(30, .060, OFF + .034)
    up = at(0, 0, 1)
    line = spline([p + t * .075 + up * .030, p + t * .030 - up * .008, p - t * .030 - up * .026, p - t * .080 - up * .012, p - t * .115 + up * .026], 60)
    bone.tube(line, [.0290, .0230, .0175, .0120, .0080], sides=32, step=.003, ridge=.03, k=0., tip_k=1.)
    way = unit(np.gradient(line, axis=0))
    for i, r in ((1, .0300), (24, .0205), (56, .0092)):
        lathe(brass, line[i], way[i], [(-.006, r - .003), (-.005, r), (.005, r - .0005), (.006, r - .003)], 32)
    for i in (24, 50):
        brass.tube([line[i] + n * .010, line[i] * .5 + (p + up * .070) * .5, p + up * .072 - n * .010], [.0018, .0018], sides=6, step=.003, ridge=.3)


def scarf(part):
    """Wound twice round the neck, with one end on the chest."""
    turn = np.linspace(0, TAU, 220, False)
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    for i, (z, lean, r, off) in enumerate(((1.532, .044, .0200, .046), (1.556, .036, .0175, .042))):
        c = at(.008, -.018, z) - at(0, 0, 1) * (lean * np.sin(turn))[:, None] + way * .10
        for _ in range(30):  # It lies on the mail.
            c = c + slope(S.trunk, c) * (off + r * .7 - S.trunk(c))[:, None] * [.8, .8, .25]
            c = smooth(c[None], True, 3)[0]
        t = unit(np.roll(c, -1, 0) - np.roll(c, 1, 0))
        out = slope(S.trunk, c)
        out = unit(out - t * (out * t).sum(-1, keepdims=True))
        up = np.cross(out, t)
        th = np.linspace(0, TAU, 40, False)
        near = np.stack(np.broadcast_arrays(np.cos(turn)[:, None] * 2, np.sin(turn)[:, None] * 2, th[None] * .3), -1)
        fold = 1 + .20 * np.sin(th * 5 + turn[:, None] * 2 + i) * (.4 + noise(near, 1.))
        v = c[:, None] + (out[:, None] * np.cos(th)[None, :, None] * .72 + up[:, None] * np.sin(th)[None, :, None] * 1.25) * (r * fold)[..., None]
        part.add(v.reshape(-1, 3), np.concatenate([quads(220, 40, True), np.stack([219 * 40 + np.arange(40), 219 * 40 + (np.arange(40) + 1) % 40, (np.arange(40) + 1) % 40, np.arange(40)], -1)]),
                 np.stack(np.broadcast_arrays(th[None] * r, turn[:, None] * .1, 0.), -1).reshape(-1, 3), 0.)
    u, v = np.linspace(-1, 1, 36)[None], np.linspace(0, 1, 60)[:, None]
    start = at(.052, .098, 1.500)
    x = start[0] + .012 * v + u * (.022 + .018 * v)
    z = start[2] - .235 * v - .010 * np.abs(u) * v
    chest = np.stack(np.broadcast_arrays(x, 0 * x + .20, z), -1)
    for _ in range(14):  # Clear of the breastplate.
        chest[..., 1] -= (S.trunk(chest) - .062) * .8
    chest[..., 1] += .0060 * np.sin(u * 5.5 + 1.2 * v) * (1 - .4 * v)
    chest = smooth(chest, False, 2)
    sheet(part, chest, outward(chest, False, at(0, -.1, 1.4)), .0034)
    for a in np.linspace(-.95, .95, 22):  # A fringe.
        p = np.array([np.interp(a, u[0], chest[-1, :, i]) for i in range(3)])
        part.tube([p, p + at(.001, .002, -.014), p + at(.002 * np.sin(a * 40), .002, -.028)], [.0013, .0012, .0008], sides=5, step=.004, ridge=.2)
