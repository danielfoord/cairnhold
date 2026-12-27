"""Waders for standing in a river: oiled leather to the middle of the thigh, with strips of
waxed linen wound round the calf so that the water can't fill them, and a strap under the foot
so that the mud can't pull them off.

In the space of `stance.Foot`: x to the outside, y to the toes, z up from the ground.
"""

import numpy as np

import stance as S
from cloth import finer, rumple, smooth, soft_folds
from cloak import crumple
from kit import TAU, carve, egg, noise, rod, say, settle, slope, smax, smin, spline, unit
from shapes import buckle, dome, outward, ramp, ribbon, sew, sheet, table, tube_of
from stance import FEET, at

# From the heel to the toes: the middle, half the width to the inside and the outside, and how high it is.
LAST = [(-.0800, .000, .012, .012, .050), (-.0715, .000, .0250, .0250, .077), (-.0440, .000, .0338, .0342, .103), (.0000, .0010, .0332, .0355, .119),
        (.0360, .0020, .0325, .0390, .112), (.0720, .0010, .0395, .0455, .092), (.1080, -.0025, .0478, .0492, .0745), (.1400, -.0055, .0482, .0468, .0655),
        (.1680, -.0070, .0452, .0428, .0600), (.1870, -.0078, .0385, .0358, .0545),
        (.1990, -.0082, .0285, .0258, .0470), (.2065, -.0084, .0175, .0155, .0400), (.2100, -.0085, .0050, .0040, .0340)]
# The leg: height, then how far it is to the front, the back and the side.
LEG = [(.080, .0445, .0525, .0390), (.130, .0430, .0450, .0385), (.180, .0448, .0480, .0408), (.240, .0472, .0600, .0480), (.300, .0498, .0700, .0555),
       (.350, .0518, .0705, .0580), (.400, .0540, .0640, .0580), (.450, .0560, .0600, .0580), (.500, .0580, .0600, .0590)]
SOLE, WOUND = .0155, (.118, .412)  # How thick the sole is, and from where to where the linen goes.


def floor(y):
    """How high the underside of the sole is, without the heel."""
    return .0035 + .0125 * ramp(-y, -.075, -.018) + .0120 * ramp(y, .140, .240)


def foot_part(q):
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    s = np.clip(y, LAST[0][0], LAST[-1][0])
    cx, inner, outer, high = table(s, LAST)
    u = x - cx
    w = inner + (outer - inner) / (1 + np.exp(-np.clip(u / .006, -30, 30)))
    base = floor(s) + SOLE - .004
    t = np.maximum(z - base, 0) / (high - base)
    d = ((np.abs(u) / w) ** 2.8 + t ** 2.2) ** (1 / 2.45) - 1
    d = d * np.minimum(w, high - base) * .85
    return np.hypot(np.maximum(d, 0), y - s) + np.minimum(d, 0)


def shaft(q, foot):
    """The leg, without creases."""
    z = np.clip(q[..., 2], LEG[0][0], LEG[-1][0])
    c = foot.middle(z)
    u, v = q[..., 0] - c[..., 0], q[..., 1] - c[..., 1] + .002
    front, back, side = table(z, LEG)
    deep = back + (front - back) / (1 + np.exp(-np.clip(v / .010, -30, 30)))
    d = (((np.abs(u) / side) ** 2.1 + (np.abs(v) / deep) ** 2.1) ** (1 / 2.1) - 1) * np.minimum(side, deep) * .95
    return np.maximum(d, LEG[0][0] - q[..., 2])


def upper(q, foot, creased=True):
    """The leather, as a solid."""
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    d = smin(foot_part(q), shaft(q, foot), .026)
    d = smin(d, rod(q, (.001, .010, .102), (-.001, .074, .068), .0265, .0235), .020)  # The instep.
    d = smin(d, egg(q, (.028, -.004, .096), (.016, .020, .020)), .014)  # Ankles.
    d = smin(d, egg(q, (-.028, .004, .102), (.016, .020, .020)), .014)
    if creased:
        n = noise(q + foot.origin, 24)
        turn = np.arctan2(z - .045, y + .055)
        near = np.exp(-(((y - .040) / .036) ** 2 + ((z - .112) / .030) ** 2))
        d = d + .0036 * near * np.sin(turn * 21 + n * 9 + x * 24)
        near = np.exp(-(((y + .052) / .022) ** 2 + ((z - .108) / .030) ** 2))
        d = d + .0024 * near * np.sin(z * 260 + n * 8 + x * 40)
        near = np.exp(-((y - .102 - .20 * x) / .020) ** 2) * ramp(z, .030, .058) * (1 - ramp(z, .100, .125))  # Where the toes bend.
        d = d + .0021 * near * np.sin((y - .20 * x) * 560 + n * 8)
        d = d + .0016 * (noise(q * [1, .6, 1] + foot.side, 32) - .5) * ramp(y, .03, .10)  # The toes have pushed it out of shape.
        d = d + (noise(q, 95) - .5) * .0011
    # Cut from one piece, with a rand of thicker leather round the foot, and a seam up the instep.
    rand = ramp(-z, -.0440 - .012 * ramp(-y, -.02, .05) - .016 * ramp(y, .15, .20), -.0425 - .012 * ramp(-y, -.02, .05) - .016 * ramp(y, .15, .20))
    return d - .0021 * rand + .0014 * np.exp(-((x + .006) / .0014) ** 2) * ramp(y, .050, .056) * ramp(z, .045, .050)


def outline(q):
    """The sole from above."""
    s = np.clip(q[..., 1], LAST[0][0], LAST[-1][0])
    cx, inner, outer, _ = table(s, LAST)
    u = q[..., 0] - cx
    side = np.where(u < 0, -u - inner, u - outer)
    return np.hypot(np.maximum(side, 0), q[..., 1] - s) + np.minimum(side, 0) - .0052


def winding(q, foot):
    """The linen: each turn lies over the top of the one below it."""
    z = q[..., 2]
    c = foot.middle(np.clip(z, .09, .48))
    turn = np.arctan2(q[..., 0] - c[..., 0], q[..., 1] - c[..., 1]) / TAU
    far = (z - WOUND[0]) / .0385 - turn + .60 * (noise(q * [1, 1, .4] + foot.side, 15) - .5) + .20 * np.sin(turn * TAU * 2 + foot.side) + .22 * np.sin(z * 41 + foot.side * 2)
    t = far - np.floor(far)
    edge = ramp(t, 0, .035)  # The lower edge of a turn, which is on top.
    d = shaft(q, foot) - .0036 - .0034 * (1 - t) ** 1.3 * edge * (.6 + .8 * noise(q + 4, 12))
    pulled = np.sin((t * 5.5 + turn * 3 + 3 * noise(q, 20)) * TAU) * .00042 * (1 - t)
    return d - pulled - (noise(q * [1, 1, 2.2], 48) - .5) * .0022


def build(leather, sole, nails, linen, cord, strap, brass, voxel=.0020):
    for s, foot in FEET.items():
        ends = np.vstack([foot.world([(x, y, z) for x in (-.078, .078) for y in (-.10, .225) for z in (-.004, .14)]),
                          foot.world(foot.middle(np.array([.13, .42]))) + [[.088, .088, 0]], foot.world(foot.middle(np.array([.13, .42]))) - [[.088, .088, 0]]])
        low, high = ends.min(0), ends.max(0)

        def skin(p):
            q = foot.local(p)
            d = smax(upper(q, foot), floor(q[..., 1]) + SOLE - .001 - q[..., 2], .002)
            return np.maximum(d, q[..., 2] - .150)

        carve(low, [high[0], high[1], .16], voxel, skin, leather[s])

        def under(p):
            q = foot.local(p)
            y, z = q[..., 1], q[..., 2]
            out, base = outline(q), floor(y)
            welt = smax(smax(out + .0007 * np.sin(np.arctan2(q[..., 0], y - .06) * 190), z - base - SOLE, .0018), base - z, .0022)
            welt = welt + .0010 * np.exp(-((z - base - .0080) / .0008) ** 2)  # Two layers.
            heel = smax(smax(smax(out + .0020 + .05 * np.clip(.030 - z, 0, 1), y + .010 - .7 * q[..., 0] ** 2 / .03, .003), z - base - .004, .001), .0035 - z, .0015)
            return smin(welt, heel, .0015) + (noise(p, 85) - .5) * .0016

        carve(low, [high[0], high[1], .06], voxel, under, sole[s])
        for y in np.r_[np.linspace(-.066, -.022, 3), np.linspace(.066, .188, 7)]:  # What it stands on.
            cx, inner, outer, _ = table(np.array([y]), LAST)
            for x in (cx - inner + .006, cx, cx + outer - .006):
                dome(nails[s], foot.world((x[0], y, .0042 if y < 0 else floor(np.array([y]))[0] + .0002)), (0, 0, -1.), .0056, .75, 10)

        def bound(p):
            q = foot.local(p)
            return smax(smax(winding(q, foot), WOUND[0] - .004 + .25 * (q[..., 1] - .01) - q[..., 2], .004), q[..., 2] - WOUND[1], .004)

        carve(low * [1, 1, 0] + [0, 0, .09], [high[0], high[1], .425], .0020, bound, linen[s])
        # The seam up the instep, and the welt.
        surface = lambda q: upper(q, foot)
        for x in (-.0105, -.0015):
            line = settle(surface, spline([(x, .058, .110), (x - .001, .085, .092), (x - .002, .115, .078), (x - .003, .150, .066), (x - .003, .172, .058)], 90), .0002, 9)
            sew(leather[s], foot.world(line), slope(surface, line) @ foot.frame, .0075, .0009, 2.)
        # The strap goes under the foot in front of the heel, crosses the instep and closes round the ankle.
        plain = lambda q: upper(q, foot, creased=False)
        for path, wide in (([(.050, .010, .030), (.046, .026, .070), (.018, .046, .110), (-.020, .040, .124), (-.046, .010, .126), (-.044, -.032, .122), (-.010, -.060, .118), (.030, -.046, .116), (.046, -.012, .114), (.034, .026, .116)], .0200),
                           ([(-.050, .010, .030), (-.046, .024, .070), (-.022, .046, .106), (.012, .050, .108), (.036, .030, .106)], .0200)):
            line = settle(plain, spline(np.array(path), 130), .0032, 9)
            for _ in range(10):
                line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
            line = line + slope(plain, line) * np.maximum(.0030 - np.minimum(plain(line), winding(line, foot) if line[:, 2].min() > .1 else 9.), 0)[:, None]
            n = slope(plain, line) @ foot.frame
            ribbon(strap[s], foot.world(line), n, wide, .0038, 1.)
        i = len(line) - 14
        t = unit(line[i + 1] - line[i - 1])
        buckle(brass[s], foot.world(line[i] + (n[i] @ foot.frame.T) * .0032), n[i], t @ foot.frame, .0290, .0215, .0021)
        # A cord holds the end of the linen, with a knot on the outside.
        turn = np.linspace(0, TAU, 130)
        for z0, lean in ((.3930, .10), (.4020, -.08)):
            z = np.full(130, z0)
            ring = foot.middle(z) + np.stack([np.sin(turn) * .075, np.cos(turn) * .075, 0 * turn], -1)
            for _ in range(10):
                ring = settle(lambda q: winding(q, foot), ring, .0022, 2)
                ring[:, 2] += (z0 + lean * (ring[:, 1] - .01) - ring[:, 2]) * .9
            cord[s].tube(foot.world(ring), [.0030, .0030], sides=8, step=.003, ridge=.25)
        k = foot.world(ring[30]) + (ring[30] - foot.middle(.40)) @ foot.frame * .05
        out = unit((ring[30] - foot.middle(.40)) @ foot.frame * [1, 1, 0])
        t = np.cross(out, [0, 0, 1.])
        cord[s].tube([k - t * .006, k + out * .006, k + t * .006], [.0050, .0066, .0050], sides=10, step=.002, ridge=.3)
        for e, long in ((-1, .062), (1, .048)):
            cord[s].tube([k, k + t * e * .010 + out * .006 - at(0, 0, .010), k + t * e * .013 + out * .003 - at(0, 0, long * .6), k + t * e * .009 + out * .002 - at(0, 0, long)], [.0027, .0026, .0026, .0036], sides=8, step=.003, ridge=.25)
    say("feet")


def legs(parts, garter, brass, solid):
    """The waders above the linen. They are loose, and sag at the knee."""
    clouds = []
    for s, part in parts.items():
        foot = FEET[s]
        end = foot.world(foot.middle(.375))
        hip, knee = S.HIP[s], S.KNEE[s]
        front = at(np.sin(S.KNEES[s]), np.cos(S.KNEES[s]), 0)
        start, rest = tube_of([hip + at(-s * .004, -.006, .010), hip * .5 + knee * .5 + at(s * .004, 0, 0), knee + front * .006, knee * .5 + end * .5 - front * .006, end],
                              [.092, .092, .087, .080, .076, .068, .052], 104, .0085, 1.075, 1.05)
        rows = len(start)
        held = np.zeros(start.shape[:2])
        held[:3], held[-3:] = 1, 1
        off = np.full(rows, .0075)
        off[-6:] = -.02
        p = finer(crumple(start, rest, solid, off[:, None], held, steps=150, rounds=18, stiff=.42, weight=5., grip=.9))
        t = np.linspace(0, 1, len(p))[:, None]
        turn = np.arange(p.shape[1]) / p.shape[1] * TAU
        behind = np.clip(.55 - np.sin(turn + S.KNEES[s]), .15, 1)[None]
        p = rumple(smooth(p, True, 4), True, .16, .060, .0040, .5 + .5 * t, lean=2. * s, seed=s)
        p = soft_folds(p, .0100, np.exp(-((t - .72) / .12) ** 2) * behind, pitch=.046, bow=(.9, .7), seed=3 + s)
        p = soft_folds(p, .0070, ramp(t, .80, .90) * (1 - ramp(t, .95, .99)), pitch=.030, bow=(1.4, .8), wander=.9, seed=8 + s)
        q = foot.local(p)
        tuck = 1 - ramp(q[..., 2], .400, .425)  # Under the linen.
        deep = np.maximum(shaft(q, foot) + .0015, 0) * tuck
        p = smooth(p - slope(lambda q: shaft(foot.local(q), foot), p) * deep[..., None], True, 2)
        out = outward(p, True, p.mean(1, keepdims=True))
        sheet(part, p, out, .0030, True, back=False)
        # A garter over the knee, which hangs from the belt under the skirt.
        i = int(np.argmin(np.abs(p[..., 2].mean(1) - (knee[2] + .078))))
        ring = p[i] + out[i] * .0022
        ribbon(garter[s], ring, out[i], .0230, .0040, 1., closed=True)
        j = int(np.argmax(out[i] @ (front * .5 - at(s * .9, 0, 0))))  # Inside, where the skirt doesn't touch it.
        buckle(brass[s], ring[j] + out[i, j] * .0032, out[i, j], ring[(j + 1) % len(ring)] - ring[j - 1], .0310, .0220, .0021)
        clouds.append(p.reshape(-1, 3))
    say("waders")
    return clouds
