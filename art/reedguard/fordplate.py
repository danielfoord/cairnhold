"""Ford Plate: a breastplate with a keel like a boat's, shoulders of three broad leaves that
stand out from the arm, and leaves over the thighs. It goes over the scales, where the cape was."""

import numpy as np

import stance as S
from cloth import Drum, smooth
from kit import carve, egg, noise, settle, slope, smax, spline, unit
from shapes import buckle, dome, outward, plate, ramp, ribbon, rivets, sheet, table
from stance import at

VOXEL = .0028


def bottom(p):
    return S.BELT + .036 - .13 * (p[..., 0] - S.WAIST[0])


def dents(p, much=1.):
    """What pikes and hooves have left."""
    return (noise(p, 17) - .5) * .0026 * much + .0075 * much * np.clip(noise(p + 2., 13) - .70, 0, 1) * 3


def cuirass(p):
    """The surface of the breastplate and the backplate."""
    q = S.twist(p)
    z, x = q[..., 2], q[..., 0]
    d = S.trunk(p) - .0400 - .0110 * ramp(z, 1.16, 1.30)  # Room for the scales.
    d = d - .0150 * np.exp(-(np.maximum(z - bottom(p), 0) / .018) ** 2)
    front = ramp(q[..., 1], .00, .05)
    keel = .0200 * np.exp(-np.abs(x) / .030) * np.exp(-((z - 1.225) / .115) ** 2)
    fan = np.abs(x) / (.055 + .55 * np.clip(z - 1.09, 0, 1))  # Flutes that spread upwards, like reeds.
    flutes = .0026 * np.abs(np.sin(fan * np.pi * 1.55)) ** .7 * ramp(np.abs(x), .012, .030) * ramp(z, 1.12, 1.16) * ramp(-z, -1.415, -1.375)
    return (d - front * (keel + flutes) + dents(p)) * .95


def cut(p, front):
    """Above 0 outside a plate: the neck, the arms, the belt, and where front and back meet."""
    q = S.twist(p)
    x, y, z = np.abs(q[..., 0]), q[..., 1], q[..., 2]
    neck_ = 1.462 - (.050 if front else .018) * np.exp(-(x / .064) ** 4)
    wide, = table(np.clip(z, 1.18, 1.48), [(1.18, .240), (1.225, .212), (1.255, .176), (1.290, .150), (1.340, .131), (1.400, .121), (1.480, .114)])
    d = smax(z - neck_, (x - wide) * .80, .012)
    return smax(smax(d, bottom(p) - z, .004), -y - .012 if front else y + .020, .010)


def body(steel, brass, straps):
    for front in (True, False):
        low, high = (at(-.27, -.05, 1.05), at(.27, .27, 1.49)) if front else (at(-.27, -.27, 1.05), at(.27, .01, 1.51))
        plate(steel, brass, low, high, VOXEL, cuirass, lambda p: cut(p, front), .0036, .0046)
        for x in np.linspace(-.100, .100, 7):
            q = at(x + S.WAIST[0], .17 if front else -.19, 0)
            rivets(brass, [q + at(0, 0, bottom(q) + .028)], cuirass, .0018, .0044)
    for s in S.SIDES:
        line = spline([(s * .088, .135, 1.420), (s * .087, .090, 1.482), (s * .085, .020, 1.524), (s * .084, -.040, 1.532), (s * .086, -.105, 1.492), (s * .088, -.140, 1.425)], 80)
        line = settle(S.trunk, line, .0460, 8)
        for _ in range(40):
            line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
            line = line + slope(S.trunk, line) * np.maximum(.0440 - S.trunk(line), 0)[:, None]
        out = slope(S.trunk, line)
        ribbon(straps, line, out, .0300, .0044, 1.)
        i = 14
        buckle(brass, line[i] + out[i] * .0032, out[i], line[i + 1] - line[i - 1], .0400, .0280, .0027)
        for z in (1.140, 1.200):
            a = np.linspace(-.080, .060, 40)
            p = np.stack([np.full(40, s * .21), a - .015, np.full(40, z)], -1)
            for _ in range(20):
                p = p - at(s, 0, 0) * (cuirass(p) - .0032)[:, None] * .9
            ribbon(straps, p, slope(cuirass, p), .0220, .0038, 1.)
            for i in (3, 36):
                n = slope(cuirass, p[i][None])[0]
                dome(brass, p[i] + n * .0016, n, .0050)


def shoulders(plates, trims):
    """Three leaves on each, one under the other. Their points stand out from the arm."""
    for s in S.SIDES:
        steel, brass = plates[s], trims[s]
        arm = unit(S.ELBOW[s] - S.SHOULDER[s])
        c = S.SHOULDER[s] + at(s * .012, .000, -.012)
        ahead = at(0, 1., 0) + arm * .15 * (s == 1)
        ahead = unit(ahead)
        up = unit(at(s * .10, 0, 1.) - ahead * (at(s * .10, 0, 1.) @ ahead))
        out = np.cross(ahead, up) * 1.
        out = out * np.sign(out[0]) * s
        size = np.array([.1120, .1300, .1020])

        def place(p):
            q = np.stack([(p - c) @ out, (p - c) @ ahead, (p - c) @ up], -1)
            return q, np.degrees(np.arctan2(q[..., 0], q[..., 2]))

        # Where each ends at its sides, how much farther its point goes, and how wide it is. Each
        # starts under the one above it, comes in below its edge, and spreads out again.
        leaves = ((26, 34, .140), (62, 32, .134), (94, 28, .124))
        side = lambda q, wide: np.clip(np.abs(q[..., 1]) / wide, 0, 1)
        ends = lambda i, q: leaves[i][0] + leaves[i][1] * (1 - side(q, leaves[i][2]) ** 1.3)

        def high(i, q, a):
            end = ends(i, q)
            flare = .0260 * np.clip((a - end + 30) / 30, 0, 1.2) ** 2
            if i == 0:
                return .0250 + flare
            over = ends(i - 1, q)
            return high(i - 1, q, np.minimum(a, over)) - .0068 - .0170 * ramp(a, over, over + 18) + flare

        for i, (_, _, wide) in enumerate(leaves):
            first = -58 if i == 0 else leaves[i - 1][0] - 14

            def surface(p):
                q, a = place(p)
                y = side(q, wide)
                rib = .0060 * np.exp(-np.abs(q[..., 1]) / .012) * ramp(a, first, first + 30)
                flute = .0026 * np.abs(np.cos(y * np.pi * 2.5)) ** .8 * ramp(a, first + 6, first + 24)
                return (egg(q, (0, 0, 0), size) - high(i, q, a) - rib - flute + dents(p, .35)) * .90

            def low_edge(p):
                q, a = place(p)
                far = np.maximum(np.linalg.norm(q[..., [0, 2]], axis=-1), .06) * np.pi / 180
                d = smax((a - ends(i, q)) * far * .80, np.abs(q[..., 1]) - wide, .018)
                return smax(d, (.142 if s == 1 else .126) - s * p[..., 0], .010) if i == 0 else d

            def edge(p):
                q, a = place(p)
                far = np.maximum(np.linalg.norm(q[..., [0, 2]], axis=-1), .06) * np.pi / 180
                return smax(low_edge(p), (first - a) * far, .004)

            plate(steel, None, c - .235, c + .235, .0030, surface, edge, .0036)
            shown = lambda p: (first + (12 if i else 0) - place(p)[1]) * .002
            carve(c - .235, c + .235, .0024, lambda p: smax(np.hypot(surface(p), low_edge(p)) - .0046, shown(p), .002), brass)
            a = np.radians(leaves[i][0] - 16)
            rivets(brass, [c + out * np.sin(a) * .15 + up * np.cos(a) * .15 + ahead * y for y in (-.088, .088)], surface, .0018, .0050)


THIGHS = [(1, 55, .335, .076), (1, 2, .300, .080), (-1, 125, .335, .076), (-1, 180, .300, .080)]  # Side, direction, length, half the width.


def thighs(plates, trims, straps, cloud):
    """Leaves that hang from the belt over the thighs, each made of four plates."""
    drum = Drum(cloud, S.WAIST, .50, 1.12)
    for s, turn, long, wide in THIGHS:
        t, x = np.linspace(0, 1, 120)[:, None], np.linspace(-1, 1, 61)[None]
        shape = np.interp(t, np.linspace(0, 1, 60), .80 + .20 * np.sin(np.linspace(0, 1, 60) * np.pi / 1.1)) * np.where(t > .58, 1 - np.clip((t - .58) / .42, 0, 1) ** 1.9, 1.)
        w = wide * np.maximum(shape, .015)
        a0 = np.radians(turn)
        z = S.BELT - .020 * np.cos(a0) - .044 - long * t + 0 * x
        r = .235 + .10 * t
        a = a0 + x * w / r
        for _ in range(3):
            q = np.stack(np.broadcast_arrays(np.cos(a), np.sin(a), z), -1) * [1, 1, 1]
            p = np.stack([S.WAIST[0] + np.cos(a) * .3, S.WAIST[1] + np.sin(a) * .3, z], -1)
            far = .3 - drum(p.reshape(-1, 3))[0].reshape(a.shape)
            a = a0 + x * w / far
        far = np.maximum(far, np.maximum.accumulate(far, 0) - .012)
        for _ in range(60):
            far = smooth(far[..., None], False, 1)[..., 0]
        far = far + .028 + .012 * t - .010 * x ** 2
        level = far.mean(1)
        for _ in range(200):
            level[1:-1] = level[1:-1] * .5 + (level[:-2] + level[2:]) * .25
        a = a0 + x * w / level[:, None]  # Its edges are straight, whatever the cloth below does.
        step = t * 4
        lap = (.0052 * (step - np.floor(np.minimum(step, 3.999)))) * (t < 1)
        rib = .0085 * np.exp(-np.abs(x * w) / .012)
        p = np.stack([S.WAIST[0] + np.cos(a) * far, S.WAIST[1] + np.sin(a) * far, np.broadcast_to(z, a.shape)], -1)
        n = outward(smooth(p, False, 4), False, at(*S.WAIST, .9))
        p = p + n * (lap + rib - dents(p, .25))[..., None]
        sheet(plates[s], p, outward(p, False, at(*S.WAIST, .9)), .0036)
        edge = np.concatenate([p[:, 0], p[-1, 1:-1], p[::-1, -1], p[0, ::-1][1:-1]])
        trims[s].tube(np.vstack([edge, edge[:1]]), [.0042, .0042], sides=10, step=.003, ridge=.02)
        for i in (15, 45, 75):
            for j in (6, 54):
                dome(trims[s], p[i, j] + n[i, j] * .0018, n[i, j], .0046)
        for j in (14, 46):  # Straps to the belt.
            q, m = p[4, j], n[4, j]
            top = at(q[0], q[1], S.BELT - .020 * np.cos(a0) + .020)
            top = top - m * (np.linalg.norm(top[:2] - S.WAIST) - (np.linalg.norm(S.waist(np.array([a0]), .0430)[0][:2] - S.WAIST)))
            line = spline([q + m * .004 - at(0, 0, .010), q + m * .005 + at(0, 0, .012), top * .6 + q * .4 + m * .004, top], 40)
            ribbon(straps[s], line, np.broadcast_to(m, line.shape), .0240, .0036, 1.)
            dome(trims[s], line[3] + m * .0022, m, .0050)
