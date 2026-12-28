"""Boots for marshes: one soft hide gathered round the toes, on a sole of cork, tied at the ankle
and below the knee, with the top folded over to show its fleece. How a foot is built up is the
Bridgeward's and the Reedguard's; the last, the seams and all that is on it are new.

In the space of `stance.Foot`: x to the outside, y to the toes, z up from the ground.
"""

import numpy as np

import stance as S
from cloth import finer, rumple, smooth, soft_folds
from kit import TAU, carve, egg, noise, rod, say, settle, slope, smax, smin, spline, unit
from shapes import dome, lengths, outward, ramp, ribbon, sew, sheet, table, tube_of
from stance import at

# From the heel to the toes: the middle, half the width to the inside and the outside, and how high it is.
LAST = [(-.0790, .000, .012, .012, .052), (-.0700, .000, .0255, .0255, .080), (-.0430, .000, .0335, .0338, .106), (.0000, .0008, .0325, .0350, .121),
        (.0370, .0018, .0318, .0385, .113), (.0730, .0008, .0392, .0452, .0925), (.1080, -.0028, .0470, .0482, .0740), (.1390, -.0062, .0476, .0455, .0645),
        (.1660, -.0085, .0442, .0412, .0588), (.1850, -.0100, .0374, .0340, .0540), (.1970, -.0108, .0275, .0245, .0475), (.2045, -.0112, .0165, .0145, .0405), (.2080, -.0114, .0050, .0040, .0350)]
# The leg: height, then how far it is to the front, the back and the side.
LEG = [(.080, .0440, .0530, .0392), (.130, .0418, .0445, .0378), (.180, .0430, .0470, .0395), (.240, .0452, .0580, .0465), (.300, .0480, .0675, .0535),
       (.350, .0502, .0680, .0560), (.400, .0530, .0630, .0570), (.450, .0565, .0620, .0590), (.500, .0590, .0620, .0600)]
SOLE, TOP = .0175, .405


def floor(y):
    """How high the underside of the sole is, without the heel."""
    return .0030 + .0110 * ramp(-y, -.075, -.018) + .0125 * ramp(y, .138, .238)


def foot_part(q):
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    s = np.clip(y, LAST[0][0], LAST[-1][0])
    cx, inner, outer, high = table(s, LAST)
    u = x - cx
    w = inner + (outer - inner) / (1 + np.exp(-np.clip(u / .006, -30, 30)))
    base = floor(s) + SOLE - .004
    t = np.maximum(z - base, 0) / (high - base)
    d = ((np.abs(u) / w) ** 2.7 + t ** 2.15) ** (1 / 2.4) - 1
    d = d * np.minimum(w, high - base) * .85
    return np.hypot(np.maximum(d, 0), y - s) + np.minimum(d, 0)


def shaft(q, foot):
    """The leg, without creases."""
    z = np.clip(q[..., 2], LEG[0][0], LEG[-1][0])
    c = foot.middle(z)
    u, v = q[..., 0] - c[..., 0], q[..., 1] - c[..., 1] + .002
    front, back, side = table(z, LEG)
    more = .5 + .5 * S.GIRTH
    deep = (back + (front - back) / (1 + np.exp(-np.clip(v / .010, -30, 30)))) * more
    side = side * more
    d = (((np.abs(u) / side) ** 2.1 + (np.abs(v) / deep) ** 2.1) ** (1 / 2.1) - 1) * np.minimum(side, deep) * .95
    return np.maximum(d, LEG[0][0] - q[..., 2])


SEAM = ([.02, .06, .10, .146], [.0200, .0222, .0270, .0280])  # Half the width of the piece over the toes and the instep.
CAP = .036  # How far it goes on in front of that, in a round.


def _sway(y):
    return -.0025 - .035 * np.clip(y - .06, 0, .10)


def seam(q):
    """How far a point is outside the piece over the toes and the instep."""
    y = q[..., 1]
    w = np.interp(y, *SEAM)
    return np.hypot(q[..., 0] - _sway(y), np.maximum(y - SEAM[0][-1], 0) * w / CAP) - w


def seam_line(n):
    """The line itself, from above: along the outside, round the toes and back."""
    last = SEAM[0][-1]
    y = np.linspace(.064, last, 30)
    a = np.linspace(0, np.pi, 50)
    one = np.c_[np.interp(y, *SEAM), y]
    front = np.c_[np.cos(a) * SEAM[1][-1], last + np.sin(a) * CAP]
    p = np.vstack([one, front[1:-1], (one * [-1, 1])[::-1]])
    p[:, 0] += _sway(p[:, 1])
    far = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    t = np.linspace(0, far[-1], n)
    return np.stack([np.interp(t, far, p[:, 0]), np.interp(t, far, p[:, 1]), 0 * t], -1)


def upper(q, foot, creased=True):
    """The hide, as a solid."""
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    d = smin(foot_part(q), shaft(q, foot) - .0035, .028)
    d = smin(d, rod(q, (.001, .010, .104), (-.001, .072, .069), .0262, .0232), .020)  # The instep.
    d = smin(d, egg(q, (.0285, -.004, .098), (.016, .020, .020)), .014)  # Ankles.
    d = smin(d, egg(q, (-.0285, .004, .104), (.016, .020, .020)), .014)
    if not creased:
        return d
    n = noise(q + foot.origin, 22)
    c = foot.middle(np.clip(z, .09, .48))
    around = np.arctan2(x - c[..., 0], y - c[..., 1])
    # Pulled in at the ankle by its cord, so that the hide above it bags over.
    d = d + .0050 * np.exp(-((z - .150 - .10 * (y - .01)) / .010) ** 2)
    slack = np.exp(-((z - .182) / .026) ** 2)
    d = d - .0060 * slack * (.55 + .9 * n)
    wave = np.sin(z * 190 + 1.6 * np.sin(around * 2 + foot.side) + n * 8)
    d = d + .0030 * ramp(z, .150, .185) * (1 - ramp(z, .300, .380)) * (wave - .4 * np.abs(wave)) * (.35 + 1.1 * n)
    gather = np.sin(around * 17 + n * 4)
    d = d + .0013 * gather * np.exp(-((z - .150) / .030) ** 2)
    turn = np.arctan2(z - .045, y + .055)  # Across the front of the ankle.
    near = np.exp(-(((y - .038) / .034) ** 2 + ((z - .112) / .028) ** 2))
    d = d + .0021 * near * np.sin(turn * 21 + n * 9 + x * 24)
    near = np.exp(-((y - .104 - .20 * x) / .020) ** 2) * ramp(z, .032, .058)  # Where the toes bend.
    d = d + .0021 * near * np.sin((y - .20 * x) * 540 + n * 8)
    # The gathers: the sides are pleated into the seam round the toes.
    e = seam(q)
    front = ramp(y, .050, .085) * ramp(z, .034, .044)
    fan = np.arctan2(x + .006, y - .118) * 34 + (y < .118) * 0
    fan = np.where(y < .118, np.sign(x + .006) * (np.pi / 2 * 34) + (.118 - y) * 620 * np.sign(x + .006), fan)
    d = d + front * (.0022 * np.sin(fan) * np.exp(-(np.maximum(e, 0) / .015) ** 2) * (e > 0) * ramp(e, 0, .003) - .0022 * np.exp(-((e - .0008) / .0016) ** 2))
    d = d + (noise(q, 95) - .5) * .0010
    back = np.exp(-(np.abs(x) / .0016)) * ramp(-y, .035, .045) * .0014  # The seam at the heel.
    return d - back


def outline(q):
    """The sole from above."""
    s = np.clip(q[..., 1], LAST[0][0], LAST[-1][0])
    cx, inner, outer, _ = table(s, LAST)
    u = q[..., 0] - cx
    side = np.where(u < 0, -u - inner, u - outer)
    return np.hypot(np.maximum(side, 0), q[..., 1] - s) + np.minimum(side, 0) - .0046


def feet(hide, sole, cork, cord, voxel=.0025):
    for s, foot in S.FEET.items():
        up = foot.world(foot.middle(np.array([.13, TOP])))
        ends = np.vstack([foot.world([(x, y, z) for x in (-.076, .076) for y in (-.10, .222) for z in (-.004, .14)]), up + [[.092, .092, 0]], up - [[.092, .092, 0]]])
        low, high = ends.min(0), ends.max(0)

        def skin(p):
            q = foot.local(p)
            d = smax(upper(q, foot), floor(q[..., 1]) + SOLE - .001 - q[..., 2], .002)
            return np.maximum(d, q[..., 2] - TOP)

        carve(low, [high[0], high[1], TOP + .01], voxel, skin, hide[s])

        def under(p, top, more=0.):
            q = foot.local(p)
            y, z = q[..., 1], q[..., 2]
            out, base = outline(q) + more, floor(y)
            if top:  # The welt, that the hide is sewn to.
                return smax(smax(out + .0006 * np.sin(np.arctan2(q[..., 0], y - .06) * 200), z - base - SOLE, .0016), base + SOLE - .0055 - z, .0016)
            d = smax(smax(out + .0016, z - base - SOLE + .0050, .001), base - z, .0022)
            heel = smax(smax(smax(out + .0026 + .05 * np.clip(.030 - z, 0, 1), y + .008 - .7 * q[..., 0] ** 2 / .03, .003), z - base - .004, .001), -z, .0015)
            layers = .0009 * np.exp(-(((z - base) % .0062 - .0031) / .0007) ** 2)
            return smin(d, heel, .0015) + layers + (noise(p, 120) - .5) * .0014

        carve(low, [high[0], high[1], .06], voxel, lambda p: under(p, True), sole[s])
        carve(low, [high[0], high[1], .06], voxel, lambda p: under(p, False), cork[s])
        surface = lambda q: upper(q, foot)
        path = seam_line(120)  # Stitches along the seam round the toes, straight below where it is seen.
        path[:, 2] = .13
        for _ in range(60):
            path[:, 2] -= np.maximum(surface(path), -.002) * .7
        sew(cord[s], foot.world(path), slope(surface, path) @ foot.frame, .0078, .0010, 2.)
        # The cord at the ankle, twice round, with a knot on the outside.
        turn = np.linspace(0, TAU, 110)
        plain = lambda q: upper(q, foot)
        for z0, lean in ((.1450, .12), (.1530, .08)):
            ring = foot.middle(np.full(110, z0)) + np.stack([np.sin(turn) * .066, np.cos(turn) * .066, 0 * turn], -1)
            for _ in range(9):
                ring = settle(plain, ring, .0016, 2)
                ring[:, 2] += (z0 + lean * (ring[:, 1] - .01) - ring[:, 2]) * .9
            cord[s].tube(foot.world(ring), [.0030, .0030], sides=8, step=.003, ridge=.25, k=1.)
        knot(cord[s], foot.world(ring[27]), unit((ring[27] - foot.middle(.15)) * [1, 1, 0]) @ foot.frame, .0030, .045)
    say("feet")


def knot(cord, c, out, r, long):
    t = np.cross(out, [0, 0, 1.])
    down = at(0, 0, -1)
    cord.tube([c - t * r * 2.2, c + out * r * 2, c + t * r * 2.2], [r * 1.7, r * 2.2, r * 1.7], sides=10, step=.002, ridge=.3, k=1.)
    for e, more in ((-1, 1.), (1, .78)):
        cord.tube([c, c + t * e * r * 3.4 + out * r * 2 + down * long * .15, c + t * e * r * 4.4 + out * r * 1.2 + down * long * .6 * more, c + t * e * r * 3.2 + out * r * .8 + down * long * more], [r * .9, r * .85, r * .85, r * 1.2], sides=8, step=.003, ridge=.25, k=1.)


def cuffs(fleece, cord):
    """The folded tops, below the knee."""
    for s, foot in S.FEET.items():
        n = 120
        turn = np.arange(n) / n * TAU
        rows = []
        for z, off in ((TOP - .018, .0030), (TOP + .004, .0036), (TOP + .014, .0062), (TOP + .017, .0100), (TOP + .011, .0140), (TOP - .004, .0160), (TOP - .022, .0165), (TOP - .038, .0158), (TOP - .050, .0135)):
            z = z + .014 * np.cos(turn) * (z > TOP - .03) + .008 * np.sin(turn * 3 + s) * (z < TOP - .02)
            c = foot.middle(z)
            way = np.stack([np.sin(turn), np.cos(turn), 0 * turn], -1)
            p = c + way * .055
            for _ in range(14):
                p = p + way * ((off - shaft(p, foot)) * .9)[:, None]
            rows.append(p)
        p = finer(np.array(rows), True, 1)
        p = p + unit(outward(p, True, p.mean(1, keepdims=True))) * ((noise(p, 55) - .5) * .006 + (noise(p, 24) - .5) * .008)[..., None]
        p = foot.world(p)
        sheet(fleece[s], p, outward(p, True, p.mean(1, keepdims=True)), .0045, True)
        ring = foot.middle(np.full(n, TOP - .066)) + np.stack([np.sin(turn) * .07, np.cos(turn) * .07, 0 * turn], -1)
        for _ in range(8):
            ring = settle(lambda q: upper(q, foot), ring, .0018, 2)
            ring[:, 2] += (TOP - .066 - ring[:, 2]) * .9
        ribbon(cord[s], foot.world(ring), unit(np.stack([np.sin(turn), np.cos(turn), 0 * turn], -1)) @ foot.frame, .0125, .0030, 1., closed=True)
    say("cuffs")


def trousers(parts, solid):
    """Linen, wide at the knee, that goes into the boots."""
    from cloth import outside
    clouds = []
    for s, part in parts.items():
        foot, hip, knee = S.FEET[s], S.HIP[s], S.KNEE[s]
        end = foot.world(foot.middle(TOP - .02))
        front = at(np.sin(S.KNEES[s]), np.cos(S.KNEES[s]), 0)
        big = .55 + .45 * S.GIRTH
        p, _ = tube_of([hip + at(0, -.004, .016), hip * .5 + knee * .5, knee + front * .006, knee * .45 + end * .55 - front * .004, end], [.100 * big, .096 * big, .084, .076, .076, .070, .060], 96, .0080, 1., 1.)
        p = outside(p, solid, .0065, 3)
        t = np.linspace(0, 1, len(p))[:, None]
        turn = np.arange(p.shape[1]) / p.shape[1] * TAU
        behind = np.clip(.55 - np.sin(turn + S.KNEES[s]), .2, 1)[None]
        p = finer(smooth(p, True, 6))
        t = np.linspace(0, 1, len(p))[:, None]
        turn = np.arange(p.shape[1]) / p.shape[1] * TAU
        behind = np.clip(.55 - np.sin(turn + S.KNEES[s]), .25, 1)[None]
        p = soft_folds(p, .0130, np.exp(-((t - .74) / .16) ** 2) * behind, pitch=.050, bow=(1.1, .8), seed=3 + s)
        p = soft_folds(p, .0080, ramp(t, .1, .4) * (1 - ramp(t, .9, 1)), count=5, lean=2.2 * s, wander=.8, seed=8 + s)
        p = rumple(p, True, .12, .050, .0040, .6, lean=2. * s, seed=s)
        p = outside(smooth(p, True, 1), solid, .0045, 1)
        clouds.append(p.reshape(-1, 3))  # The skirt keeps clear of this, and the cloth is then drawn in below it.
        p = p - outward(p, True, p.mean(1, keepdims=True)) * (.0075 * ramp(p[..., 2], .62, .74) + .0110 * ramp(p[..., 2], .72, .80))[..., None]
        sheet(part, p, outward(p, True, p.mean(1, keepdims=True)), .0030, True, back=False)
        assert lengths(p)[1].max() < 1.5
    say("trousers")
    return clouds


def toes(nails):
    """What the soles stand on."""
    for s, foot in S.FEET.items():
        for y in (-.062, -.030, .085, .120, .155):
            for x in (-.022, .018):
                dome(nails[s], foot.world((x, y, .0024 if y < 0 else floor(np.array([y]))[0] + .0002)), (0, 0, -1.), .0050, .5, 8)
