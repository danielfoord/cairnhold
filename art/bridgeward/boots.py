"""Tall boots for wet stone: a thick sole with nails in it, and three straps up the side.

In the space of `stance.Foot`: x to the outside, y to the toes, z up from the ground.
"""

import numpy as np

from kit import TAU, carve, egg, noise, rod, settle, slope, smax, smin, spline, unit
from shapes import buckle, dome, ramp, ribbon, sew, table
from stance import FEET

# From the heel to the toes: the middle, half the width to the inside and the outside, and how high it is.
LAST = [(-.0800, .000, .012, .012, .052), (-.0720, .000, .0235, .0235, .076), (-.0450, .000, .0325, .0330, .104), (.0000, .0010, .0325, .0345, .122),
        (.0350, .0020, .0305, .0375, .116), (.0700, .0010, .0365, .0430, .096), (.1080, -.0030, .0465, .0465, .0745), (.1400, -.0070, .0460, .0430, .0635),
        (.1700, -.0092, .0440, .0398, .0572), (.1890, -.0105, .0378, .0335, .0512),
        (.2020, -.0112, .0275, .0240, .0430), (.2090, -.0115, .0170, .0145, .0360), (.2125, -.0116, .0050, .0040, .0310)]
# The leg of the boot: height, then how far it is to the front, the back and the side.
LEG = [(.080, .0450, .0540, .0400), (.130, .0445, .0470, .0395), (.180, .0465, .0490, .0420), (.240, .0490, .0590, .0485), (.300, .0520, .0680, .0550),
       (.350, .0545, .0700, .0580), (.400, .0570, .0670, .0590), (.450, .0590, .0650, .0600), (.480, .0600, .0650, .0605)]
SOLE = .0125


def floor(y):
    """How high the underside of the sole is, without the heel."""
    arch = .0150 * ramp(-y, -.080, -.020)
    return .0040 + arch + .0140 * ramp(y, .135, .235)


def foot_part(q):
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    s = np.clip(y, LAST[0][0], LAST[-1][0])
    cx, inner, outer, high = table(s, LAST)
    u = x - cx
    w = inner + (outer - inner) / (1 + np.exp(-np.clip(u / .006, -30, 30)))
    base = floor(s) + SOLE - .004
    t = np.maximum(z - base, 0) / (high - base)
    d = ((np.abs(u) / w) ** 2.7 + t ** 2.15) ** (1 / 2.4) - 1
    return np.hypot(np.maximum(d * np.minimum(w, high - base) * .85, 0), y - s) + np.minimum(d * np.minimum(w, high - base) * .85, 0)


def shaft(q, foot):
    """The leg of the boot, without creases."""
    z = np.clip(q[..., 2], LEG[0][0], LEG[-1][0])
    c = foot.middle(z)
    u, v = q[..., 0] - c[..., 0], q[..., 1] - c[..., 1] + .002
    front, back, side = table(z, LEG)
    deep = back + (front - back) / (1 + np.exp(-np.clip(v / .010, -30, 30)))
    d = (((np.abs(u) / side) ** 2.1 + (np.abs(v) / deep) ** 2.1) ** (1 / 2.1) - 1) * np.minimum(side, deep) * .95
    return np.maximum(d, LEG[0][0] - q[..., 2])


def top(q):
    """Above 0 beyond the top edge, which is higher in front."""
    return (q[..., 2] - .436 - .16 * np.clip(q[..., 1] - .01, -.07, .07)) * .95


def upper(q, foot, more=0., creased=True):
    """The leather of a boot, as a solid."""
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    d = smin(foot_part(q), shaft(q, foot), .026)
    d = smin(d, rod(q, (.001, .010, .105), (-.001, .072, .070), .0265, .0230), .020)  # The instep.
    d = smin(d, egg(q, (.028, -.004, .098), (.016, .020, .020)), .014)  # Ankles.
    d = smin(d, egg(q, (-.028, .004, .104), (.016, .020, .020)), .014)
    if creased:
        n = noise(q + foot.origin, 24)
        # Across the ankle, where it bends; down the front of it, and at the heel.
        turn = np.arctan2(z - .045, y + .055)
        near = np.exp(-(((y - .036) / .034) ** 2 + ((z - .128) / .034) ** 2))
        d = d + .0034 * near * np.sin(turn * 24 + n * 8 + x * 20)
        near = np.exp(-(((y + .050) / .024) ** 2 + ((z - .135) / .036) ** 2))
        d = d + .0024 * near * np.sin(z * 270 + n * 8 + x * 40)
        near = np.exp(-((y - .096 - .22 * x) / .017) ** 2) * ramp(z, .030, .060) * (1 - ramp(z, .100, .125))  # Where the toes bend.
        d = d + .0016 * near * np.sin((y - .22 * x) * 640 + n * 7)
        c = foot.middle(np.clip(z, .09, .48))
        around = np.arctan2(x - c[..., 0], y - c[..., 1])
        slack = ramp(z, .150, .200) * (1 - ramp(z, .350, .420))  # The leg has sagged.
        wave = np.sin(z * 118 + 1.3 * np.sin(around + 1.) + n * 6)
        d = d + .0036 * slack * (wave - .35 * np.abs(wave)) * (.35 + n)
        d = d + (noise(q, 95) - .5) * .0009
    # Pieces sewn on top: a cap over the toes, one round the heel, and a flap down the side.
    toe = ramp(y + .9 * np.abs(x + .008) ** 1.5 * 6, .1330, .1345) * ramp(-z, -.110, -.105)
    heel = ramp(-y - .55 * (z - .050), -.0015, .0000) * ramp(-z, -.0880, -.0865)
    c = foot.middle(np.clip(z, .09, .48))
    flap = ramp(x - c[..., 0], .000, .002) * ramp(y - c[..., 1] - .012, -.0010, .0005) * ramp(z, .118, .124)
    return d - .0017 * np.maximum(np.maximum(toe, heel), flap) - more


def outline(q):
    """The sole from above."""
    s = np.clip(q[..., 1], LAST[0][0], LAST[-1][0])
    cx, inner, outer, _ = table(s, LAST)
    u = q[..., 0] - cx
    return np.hypot(np.maximum(np.where(u < 0, -u - inner, u - outer), 0), q[..., 1] - s) + np.minimum(np.where(u < 0, -u - inner, u - outer), 0) - .0048


def build(boots, soles, nails_, buckles, voxel=.0022):
    for s, foot in FEET.items():
        boot, sole, nails, brass = boots[s], soles[s], nails_[s], buckles[s]
        ends = np.vstack([foot.world([(x, y, z) for x in (-.075, .075) for y in (-.10, .225) for z in (-.004, .14)]),
                          foot.world(foot.middle(np.array([.30, .46])) + np.array([[0, 0, 0], [0, 0, .01]])) + [[.085, .085, 0]],
                          foot.world(foot.middle(np.array([.30, .46]))) - [[.085, .085, 0]]])
        low, high = ends.min(0), ends.max(0)

        def leather(p):
            q = foot.local(p)
            d = upper(q, foot)
            d = smax(d, floor(q[..., 1]) + SOLE - .001 - q[..., 2], .002)
            d = smax(d, top(q) - (noise(p, 40) - .5) * .003, .002)
            return smax(d, -np.maximum(shaft(q, foot) + .0050, .375 - q[..., 2]), .002)

        carve(low, high, voxel, leather, boot)

        def under(p):
            q = foot.local(p)
            y, z = q[..., 1], q[..., 2]
            out, base = outline(q), floor(y)
            welt = smax(smax(out + .0007 * np.sin(np.arctan2(q[..., 0], y - .06) * 210), z - base - SOLE, .0018), base - z, .0022)
            heel = smax(smax(smax(out + .0022 + .05 * np.clip(.030 - z, 0, 1), y + .006 - .9 * q[..., 0] ** 2 / .03, .003), z - base - .004, .001), .0035 - z, .0015)
            heel = heel + .0008 * np.exp(-(((z - .0035) % .0072 - .0036) / .0007) ** 2)
            return smin(welt, heel, .0015) + (noise(p, 85) - .5) * .0011

        carve(low, high, voxel, under, sole)
        # Nails under the edge, which are what it stands on.
        for y in np.r_[np.linspace(-.066, -.018, 4), np.linspace(.070, .185, 8)]:
            cx, inner, outer, _ = table(np.array([y]), LAST)
            for x in (cx - inner + .005, cx + outer - .005):
                dome(nails, foot.world((x[0], y, .0042 if y < 0 else floor(np.array([y]))[0] + .0002)), (0, 0, -1.), .0050, .84, 10)

        surface = lambda q: upper(q, foot)
        plain = lambda q: upper(q, foot, creased=False)

        def seam(points, gap=.0062):
            line = settle(surface, spline(np.array(points, float), 120), .0002, 9)
            sew(boot, foot.world(line), slope(surface, line) @ foot.frame, gap, .0008, 2.)

        for shift in (0, .0038):
            seam([(.046, .1040 + shift, .020), (.040, .1160 + shift, .042), (.022, .1280 + shift, .062), (-.008, .1330 + shift, .068), (-.034, .1240 + shift, .056),
                  (-.050, .1080 + shift, .022)])
            seam([(.038, .004 - shift, .026), (.040, -.012 - shift, .060), (.036, -.026 - shift, .0835 - shift)])
            seam([(-.038, .004 - shift, .026), (-.038, -.012 - shift, .060), (-.036, -.026 - shift, .0835 - shift)])
        z = np.linspace(.128, .430, 12)
        c = foot.middle(z)
        seam(np.stack([c[:, 0] + .06, c[:, 1] + .0165, z], -1))
        turn = np.linspace(0, TAU, 120)[:-1]  # The top edge is bound.
        c = foot.middle(np.full(119, .43))
        ring = c + np.stack([np.sin(turn) * .07, np.cos(turn) * .07, 0 * turn], -1)
        for _ in range(12):
            ring = settle(lambda q: shaft(q, foot), ring, .0008, 2)
            ring[:, 2] -= top(ring) + .004
        out = slope(lambda q: shaft(q, foot), ring) @ foot.frame
        ribbon(boot, foot.world(ring), out, .0140, .0062, 1., closed=True)
        # Straps, with buckles on the outside.
        for height, tilt, wide in ((.168, .28, .0190), (.292, .04, .0190), (.402, .12, .0210)):
            turn = np.linspace(0, TAU, 160)[:-1]
            ring = foot.middle(np.full(159, height)) + np.stack([np.sin(turn) * .075, np.cos(turn) * .075, 0 * turn], -1)
            for _ in range(10):
                ring = settle(plain, ring, .0034, 2)
                ring[:, 2] += (height + tilt * (ring[:, 1] - .01) - ring[:, 2]) * .9
            for _ in range(8):
                ring = ring * .5 + (np.roll(ring, 1, 0) + np.roll(ring, -1, 0)) * .25
            out = slope(plain, ring)
            ribbon(boot, foot.world(ring), out @ foot.frame, wide, .0038, 1., closed=True)
            i = 31
            n, t = out[i], unit(ring[i + 1] - ring[i - 1])
            buckle(brass, foot.world(ring[i] + n * .0032), n @ foot.frame, t @ foot.frame, wide + .009, .0200, .0019)
            line = ring[i + 2:i + 17] + out[i + 2:i + 17] * np.linspace(.0036, .0046, 15)[:, None]  # The loose end.
            ribbon(boot, foot.world(line), out[i + 2:i + 17] @ foot.frame, wide * np.r_[np.full(12, .92), .75, .5, .15], .0030, 1.)
