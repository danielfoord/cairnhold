"""Ford Plate: a breastplate and a backplate, shoulder plates ribbed like a river shell, and
greaves that rise to a point at the knee. It goes over the coat and the mail, and nothing has to come off."""

import numpy as np

import boots
import stance as S
from kit import egg, settle, slope, smax, spline, unit
from shapes import buckle, dome, plate, ramp, ribbon, rivets, table
from stance import at

VOXEL = .0026


def cuirass(p):
    """The surface of the breastplate and the backplate."""
    q = S.twist(p)
    z, x = q[..., 2], q[..., 0]
    above = z - bottom(p)
    d = S.trunk(p) - .0350 - .0095 * ramp(z, 1.17, 1.25)  # Room for the mail.
    d = d - .0130 * np.exp(-(np.maximum(above, 0) / .016) ** 2)  # It turns out over the belt.
    front = ramp(q[..., 1], .00, .05)
    d = d - .0070 * front * np.exp(-np.abs(x) / .024) * ramp(z, 1.10, 1.22) * ramp(-z, -1.42, -1.36)  # A keel.
    return d * .95


def bottom(p):
    return S.BELT + .032 + .14 * (p[..., 0] - S.WAIST[0])


def cut(p, front):
    """Above 0 outside a plate: the neck, the arms, the belt, and where front and back meet."""
    q = S.twist(p)
    x, y, z = np.abs(q[..., 0]), q[..., 1], q[..., 2]
    neck = 1.468 - (.058 if front else .022) * np.exp(-(x / .064) ** 4)
    wide, = table(np.clip(z, 1.18, 1.48), [(1.18, .230), (1.225, .205), (1.255, .172), (1.290, .146), (1.340, .127), (1.400, .118), (1.480, .112)])
    seam = -y - .012 if front else y + .020
    d = smax(z - neck, (x - wide) * .80, .012)
    return smax(smax(d, bottom(p) - z, .004), seam, .010)


def body(steel, brass, straps):
    for front in (True, False):
        low, high = (at(-.25, -.05, 1.06), at(.26, .25, 1.49)) if front else (at(-.25, -.26, 1.06), at(.26, .01, 1.51))
        region = lambda p: cut(p, front)
        plate(steel, brass, low, high, VOXEL, cuirass, region, .0034, .0044)
        # Rivets along the belt.
        for x in np.linspace(-.095, .095, 7):
            q = at(x + S.WAIST[0], .16 if front else -.18, 0)
            rivets(brass, [q + at(0, 0, bottom(q) + .026)], cuirass, .0018, .0042)
    # A bridge on the breast: two arches, one in the other, that spring from the sides.
    for wide, tall, r in ((.112, .150, .0030), (.092, .122, .0019)):
        a = np.linspace(.06, np.pi - .06, 90)
        x, z = np.cos(a) * wide, 1.180 + np.sin(a) * tall
        p = np.stack([x + .004, 0 * a + .19, z], -1)
        way = at(0, 1., 0)
        for _ in range(16):
            p = p - way * (cuirass(p) - .0022)[:, None] * .9
        brass.tube(p, [r, r], sides=10, step=.003, ridge=0, wide=((0, 1, 0), .7))
    # Straps over the shoulders, and at the sides.
    for s in S.SIDES:
        line = spline([(s * .090, .125, 1.425), (s * .089, .085, 1.480), (s * .087, .020, 1.520), (s * .086, -.040, 1.528), (s * .088, -.100, 1.490), (s * .090, -.135, 1.430)], 80)
        line = settle(S.trunk, line, .0420, 8)
        for _ in range(40):  # Taut, on the mail.
            line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
            line = line + slope(S.trunk, line) * np.maximum(.0385 - S.trunk(line), 0)[:, None]
        out = slope(S.trunk, line)
        ribbon(straps, line, out, .0270, .0040, 1.)
        i = 14
        buckle(brass, line[i] + out[i] * .0030, out[i], line[i + 1] - line[i - 1], .0370, .0260, .0025)
        for i in (3, 76):
            dome(brass, line[i] + out[i] * .0015, out[i], .0052)
        for z in (1.135, 1.190):
            a = np.linspace(-.075, .055, 40)
            p = np.stack([np.full(40, s * .20), a - .015, np.full(40, z)], -1)
            for _ in range(20):
                p = p - at(s, 0, 0) * (cuirass(p) - .0030)[:, None] * .9
            ribbon(straps, p, slope(cuirass, p), .0200, .0036, 1.)
            for i in (3, 36):
                dome(brass, p[i] + slope(cuirass, p[i][None])[0] * .0014, slope(cuirass, p[i][None])[0], .0046)


def shoulders(plates, trims):
    for s in S.SIDES:
        steel, brass = plates[s], trims[s]
        a, b = S.SHOULDER[s], S.ELBOW[s]
        down = unit(b - a)
        out = unit(at(s, -.02, .42))
        outer = unit(out - down * (out @ down))
        ahead = unit(np.cross(outer, down)) * s
        ahead = ahead * np.sign(ahead[1])
        c = a * .90 + b * .10 + at(s * .006, -.002, .008)
        hinge = c - outer * .015 + at(-s * .050, 0, .085)
        spread = unit(outer * .62 + down * .78)

        def ribs(p):
            q = p - hinge
            return np.arctan2(q @ ahead, q @ spread), np.linalg.norm(q, axis=-1)

        # Lames below, that follow the arm.
        for far, r in ((.118, .0900), (.086, .0965)):
            m = a + down * far
            tube = lambda p: np.linalg.norm((p - m) - ((p - m) @ down)[..., None] * down, axis=-1) - r - .16 * ((p - m) @ down) * -1
            edge = lambda p: smax(np.abs((p - m) @ down) - .0230, .012 - (p - m) @ outer, .012)
            plate(steel, brass, m - .14, m + .14, VOXEL, tube, edge, .0030, .0036)

        def shell(p):
            q = np.stack([(p - c) @ outer, (p - c) @ ahead, (p - c) @ down], -1)
            turn, far = ribs(p)
            d = egg(q, (0, 0, 0), (.1130, .1240, .1080))
            return d - .0046 * np.abs(np.cos(turn * 5.5)) ** .8 * ramp(far, .02, .09) + .0023

        def edge(p):
            turn, _ = ribs(p)
            d = smax((p - c) @ down - .0500 - .0100 * np.abs(np.cos(turn * 5.5)) ** .6, -.030 - (p - c) @ outer, .03)
            return smax(d, .074 - s * p[..., 0], .015)

        plate(steel, brass, c - .17, c + .17, .0024, shell, edge, .0034, .0046)
        p = settle(shell, hinge[None] + at(s * .012, 0, .02), .0, 10)[0]
        dome(brass, p, slope(shell, p[None])[0], .0125, .6, 20)


def legs(plates, trims, leathers):
    for s, foot in S.FEET.items():
        steel, brass, straps = plates[s], trims[s], leathers[s]
        surface = lambda p: smooth_shaft(foot.local(p), foot)

        def smooth_shaft(q, foot):
            c = foot.middle(np.clip(q[..., 2], .08, .48))
            x = q[..., 0] - c[..., 0]
            return boots.shaft(q, foot) - .0125 - .0170 * ramp(q[..., 2], .400, .485) - .0055 * np.exp(-np.abs(x) / .010) * (q[..., 1] > c[..., 1])

        def edge(p):
            q = foot.local(p)
            c = foot.middle(np.clip(q[..., 2], .08, .48))
            x, z = q[..., 0] - c[..., 0], q[..., 2]
            turn = np.abs(np.arctan2(x, q[..., 1] - c[..., 1] + .004))
            wide = (turn - np.radians(74)) * .058
            return smax(smax(wide, (z - .408 - .080 * np.exp(-(turn / .62) ** 2)) * .8, .02), .1420 + .035 * np.cos(np.clip(turn, 0, 1.5)) ** 2 - z, .012)

        m = foot.world(foot.middle(np.array(.31)))
        plate(steel, brass, m - [.13, .13, .20], m + [.13, .13, .20], VOXEL, surface, edge, .0032, .0040)
        for z in (.215, .345):  # Straps behind.
            turn = np.radians(np.linspace(70, 290, 70))
            q = foot.middle(np.full(70, z)) + np.stack([np.sin(turn) * .07, np.cos(turn) * .07, 0 * turn], -1)
            q = settle(lambda q: boots.shaft(q, foot), q, .0062, 9)
            q[:, 2] = z
            n = slope(lambda q: boots.shaft(q, foot), q) @ foot.frame
            ribbon(straps, foot.world(q), n, .0200, .0034, 1.)
