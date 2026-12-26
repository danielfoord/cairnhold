"""The Fordwright's head and neck, sculpted from formulas.

In metres, in the head's own space: the eyes are at height 0, the face looks along +Y, and
the crown is .1185 above. `figure.py` says where the head goes.
"""

import numpy as np

from kit import carve, egg, noise, rng, rod, settle, slope, smax, smin, spline, unit

EYE = np.array([.0315, .0700, .0005])
BALL = .0123


def mirrored(p):
    return np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)


def path(p, points, radii, k=.003):
    """A bent rod through several points."""
    d = None
    for a, b, ra, rb in zip(points[:-1], points[1:], radii[:-1], radii[1:]):
        one = rod(p, a, b, ra, rb)
        d = one if d is None else smin(d, one, k)
    return d


def far_from(p, points):
    d = np.full(p.shape[:-1], 9.)
    for a, b in zip(points[:-1], points[1:]):
        d = np.minimum(d, rod(p, a, b, 0, 0))
    return d


# Lines that weather has cut into the face: how deep, how wide, and where.
LINES = [
    (.0021, .0026, [(0, .100, .052), (.018, .098, .0545), (.036, .088, .050), (.046, .078, .046)]),
    (.0018, .0025, [(0, .100, .063), (.020, .096, .066), (.036, .086, .062)]),
    (.0013, .0022, [(.003, .099, .0425), (.020, .097, .045), (.032, .090, .043)]),
    (.0020, .0018, [(.0050, .099, .031), (.0058, .097, .020), (.0052, .095, .013)]),  # Between the brows.
    (.0015, .0014, [(.0500, .066, .0015), (.0575, .056, .0050), (.0620, .046, .0095)]),  # Beside the eyes.
    (.0015, .0014, [(.0500, .066, -.0010), (.0590, .055, -.0015), (.0650, .044, -.0010)]),
    (.0013, .0014, [(.0490, .067, -.0040), (.0570, .057, -.0080), (.0620, .048, -.0115)]),
    (.0026, .0028, [(.0165, .104, -.0310), (.0215, .100, -.0430), (.0300, .092, -.0560), (.0330, .085, -.0680)]),
    (.0016, .0024, [(.0285, .090, -.0700), (.0305, .084, -.0800), (.0290, .080, -.0890)]),  # Below the mouth.
    (.0011, .0015, [(.0200, .083, -.0170), (.0300, .084, -.0205), (.0410, .077, -.0185)]),  # Below the eyes.
    (.0013, .0040, [(.0460, .064, -.0330), (.0500, .052, -.0480), (.0480, .046, -.0620)]),
    (.0012, .0020, [(0, .012, -.128), (.022, .006, -.126), (.040, -.010, -.118)]),  # Around the neck.
    (.0012, .0020, [(0, .006, -.146), (.024, .000, -.143), (.044, -.018, -.134)]),
]

LIP_HIGH = ([(0, .0990, -.0615), (.0065, .0995, -.0606), (.0165, .0948, -.0626), (.0270, .0868, -.0655)],
            [.0024, .0028, .0024, .0010])
LIP_LOW = ([(0, .0955, -.0705), (.0100, .0947, -.0702), (.0190, .0906, -.0686), (.0265, .0862, -.0664)],
           [.0038, .0037, .0027, .0010])
MOUTH = [(0, .1010, -.0658), (.0080, .1000, -.0652), (.0170, .0955, -.0657), (.0290, .0870, -.0662)]


def opening(m):
    """Where the lids are open: below 0 inside."""
    t = (m[..., 0] - EYE[0]) / .0152
    lift = .0011 * t
    arch = np.clip(1 - np.abs(t) ** 2.2, 0, 1)
    high = EYE[2] + lift + .0035 * np.clip(1 - np.abs(t + .12) ** 2.3, 0, 1)
    low = EYE[2] + lift - .0035 * arch
    return np.maximum(np.maximum(m[..., 2] - high, low - m[..., 2]), np.maximum(np.abs(t) * .0152 - .0152, .064 - m[..., 1]))


def ear(m):
    """Set back at an angle, so that it stands out behind."""
    y, z = (m[..., 1] + .006) / .9, (m[..., 2] + .004) / .9
    q = np.stack([m[..., 0] - .0730 + .36 * np.minimum(y, 0), y, z + .10 * y], -1)
    q = q + .0012 * (noise(m, 60) - .5)[..., None]
    d = egg(q, (.0010, -.0150, -.0020), (.0042, .0175, .0275))
    d = smax(d, -egg(q, (.0085, -.0125, -.0055), (.0085, .0098, .0130)), .003)
    rim = [(.0010, -.0040, -.0060), (.0030, -.0025, .0080), (.0036, -.0080, .0215), (.0040, -.0190, .0245),
           (.0042, -.0295, .0150), (.0040, -.0315, .0000), (.0030, -.0270, -.0150), (.0020, -.0190, -.0260)]
    d = smin(d, path(q, rim, [.0018, .0026, .0030, .0031, .0030, .0027, .0024, .0024], .002), .0025)
    fold = [(.0035, -.0110, .0125), (.0050, -.0205, .0075), (.0052, -.0225, -.0040), (.0042, -.0170, -.0170)]
    d = smin(d, path(q, fold, [.0018, .0025, .0026, .0022], .002), .003)
    d = smin(d, egg(q, (.0030, -.0015, -.0085), (.0030, .0036, .0062)), .003)
    return smin(d, egg(q, (.0018, -.0120, -.0310), (.0038, .0080, .0085)), .005)


def bare(p):
    """The skin before weather and years."""
    p = np.asarray(p, float)
    # No face is the same on both sides.
    p = p - np.stack([.0016 * np.sin(p[..., 2] * 22), 0 * p[..., 0], .0010 * np.sin(p[..., 0] * 30)], -1)
    m = mirrored(p)
    d = egg(m, (0, -.0100, .0320), (.0765, .0925, .0865))
    d = smin(d, egg(m, (0, .0300, .0400), (.0600, .0610, .0560)), .020)
    d = smin(d, egg(m, (0, .0300, -.0300), (.0600, .0560, .0560)), .020)
    d = smin(d, egg(m, (0, .0240, -.0680), (.0480, .0520, .0360)), .020)
    d = smin(d, rod(m, (.0610, -.0020, -.0100), (.0500, .0030, -.0600), .0120, .0135), .014)
    d = smin(d, rod(m, (.0500, .0030, -.0610), (.0190, .0720, -.0990), .0135, .0145), .013)
    d = smin(d, egg(m, (0, .0610, -.0600), (.0370, .0345, .0300)), .018)
    d = smin(d, egg(m, (0, .0800, -.1000), (.0205, .0175, .0155)), .012)
    d = smin(d, egg(m, (.0460, .0530, -.0250), (.0200, .0220, .0150)), .024)
    d = smin(d, rod(m, (.0520, .0460, -.0190), (.0670, .0040, -.0090), .0070, .0050), .018)
    d = smax(d, -egg(m, (.0760, .0560, .0260), (.0200, .0300, .0240)), .020)  # Temples.
    d = smax(d, -egg(m, (.0660, .0770, -.0560), (.0160, .0240, .0220)), .034)  # Lean cheeks.
    d = smax(d, -egg(m, (.0335, .0985, .0010), (.0200, .0190, .0140)), .011)
    d = smin(d, path(m, [(.0070, .0885, .0160), (.0270, .0872, .0215), (.0480, .0720, .0175)], [.0074, .0080, .0056]), .010)
    # Lids around the eye, the fold above them, and the bag below.
    lid = egg(m, EYE, (.0170, .0144, .0140))
    d = smin(d, lid, .0035)
    d = smin(d, path(m, [(.0170, .0795, .0068), (.0300, .0858, .0098), (.0420, .0785, .0070), (.0500, .0675, -.0005)],
                     [.0024, .0034, .0038, .0022]), .0036)
    d = smin(d, path(m, [(.0200, .0785, -.0105), (.0310, .0822, -.0135), (.0430, .0740, -.0100)], [.0016, .0021, .0014]), .0055)
    # Nose, a little crooked: it has been broken.
    bend = np.array([1., 0, 0]) * .0016 * np.exp(-((p[..., 2:3] + .006) / .010) ** 2)
    n = mirrored(p - bend)
    d = smin(d, path(n, [(0, .0850, .0140), (0, .0975, -.0060), (0, .1080, -.0280)], [.0064, .0074, .0080]), .010)
    d = smin(d, egg(n, (0, .1115, -.0330), (.0094, .0095, .0088)), .007)
    d = smin(d, egg(n, (.0125, .0985, -.0362), (.0066, .0112, .0078)), .0050)
    d = smin(d, rod(n, (0, .1090, -.0390), (0, .0970, -.0455), .0034, .0044), .004)
    d = smax(d, -egg(n, (.0068, .1030, -.0428), (.0032, .0066, .0034)), .0020)
    d = d + .0012 * np.exp(-((n[..., 0] - .0200) ** 2 + (n[..., 2] + .034) ** 2) / .0035 ** 2) * (n[..., 1] > .08)
    # Mouth.
    d = d + .0012 * np.exp(-(m[..., 0] / .0030) ** 2 - ((m[..., 2] + .0530) / .0050) ** 2) * (m[..., 1] > .08)
    d = smin(d, path(m, *LIP_HIGH), .0040)
    d = smin(d, path(m, *LIP_LOW), .0045)
    d = smax(d, -(far_from(m, MOUTH) - .0009), .0018)
    # Neck.
    q = rod(m, (0, -.0270, -.0500), (0, -.0430, -.2100), .0500, .0560)
    q = smin(q, rod(m, (.0560, -.0240, -.0300), (.0130, .0060, -.1720), .0100, .0085), .012)
    q = smin(q, egg(m, (0, .0170, -.1220), (.0110, .0120, .0170)), .012)
    d = smin(d, q, .014)
    near = m[..., 0] > .055
    if near.any():
        d = np.where(near, smin(d, ear(m), .0045), d)
    return d


for one in LINES:  # Onto the skin.
    one[2][:] = settle(bare, spline(one[2], 7), 0, 9)


def skin(p):
    p = np.asarray(p, float)
    m = mirrored(p)
    d = bare(p)
    for deep, wide, points in LINES:
        d = d + deep * np.exp(-(far_from(m, points) / wide) ** 2)
    d = d + (noise(p, 42) - .5) * .0011 + (noise(p, 110) - .5) * .0005
    return smax(d, -opening(m), .0010)


def skull(p):
    """What the hair lies on."""
    m = mirrored(p)
    d = egg(m, (0, -.0100, .0320), (.0765, .0925, .0865))
    d = smin(d, egg(m, (0, .0300, .0400), (.0600, .0610, .0560)), .020)
    d = smin(d, rod(m, (.0610, -.0020, -.0100), (.0500, .0030, -.0600), .0120, .0135), .014)
    return smin(d, rod(m, (0, -.0270, -.0500), (0, -.0430, -.2100), .0500, .0560), .014)


def tint(p):
    """How red the skin is, how much hair grows in it, and whether it's a nail."""
    m = mirrored(p)
    lips = np.minimum(path(m, *LIP_HIGH), path(m, *LIP_LOW))
    red = np.clip(1.15 - np.maximum(lips - .0004, 0) / .0022, 0, 1)
    glow = lambda at, r, much: much * np.exp(-((m - np.array(at)) ** 2).sum(-1) / r ** 2)
    red = np.maximum(red, glow((0, .116, -.034), .016, .55) + glow((.045, .065, -.028), .024, .42)
                     + glow((.082, -.02, 0), .030, .50) + glow((.032, .078, -.004), .013, .30))
    beard = np.clip((-.030 - m[..., 2] + .25 * np.clip(.05 - m[..., 1], 0, .1)) * 40, 0, 1) * np.clip((m[..., 2] + .135) * 60, 0, 1)
    beard = beard * np.clip((m[..., 1] + .005) * 60, 0, 1) * np.clip(lips / .003, 0, 1)
    scalp = np.clip(-hairline(p) * 120 + .5, 0, 1)
    return np.stack([red, np.maximum(beard * .55, scalp), 0 * red], -1)


def hairline(p):
    """Below 0 where hair grows."""
    m = mirrored(p)
    front = m[..., 1] - (.062 - .55 * np.clip(m[..., 0] - .030, 0, 1) + .45 * (m[..., 2] - .075))
    side = -.012 - m[..., 2] + .85 * np.clip(m[..., 1] - .004, 0, 1) - 1.4 * np.clip(-m[..., 1] - .022, 0, .040)
    around_ear = .0300 - np.hypot(m[..., 1] + .018, (m[..., 2] + .002) * .85) - 9 * np.clip(.060 - m[..., 0], 0, 1)
    return np.maximum(np.maximum(front, side), around_ear) + (noise(p, 120) - .5) * .006


def strands(part, p, r, k):
    """Many hairs at once. `p` has the points of each, `r` its thickness at each point."""
    n, c = p.shape[:2]
    t = unit(np.gradient(p, axis=1))
    a = unit(np.cross(t, np.array([.31, .52, .79])))
    b = np.cross(t, a)
    th = np.arange(3) * 2 * np.pi / 3
    v = p[:, :, None] + (a[:, :, None] * np.cos(th)[:, None] + b[:, :, None] * np.sin(th)[:, None]) * np.broadcast_to(r, (n, c))[..., None, None]
    i = (np.arange(n)[:, None, None] * c + np.arange(c - 1)[None, :, None]) * 3
    j = np.arange(3)[None, None]
    j2 = (j + 1) % 3
    f = np.stack([i + j, i + j2, i + 3 + j2, i + 3 + j], -1).reshape(-1, 4)
    flow = np.stack(np.broadcast_arrays(np.linspace(0, 1, c)[None, :, None], 0., np.arange(n)[:, None, None]), -1)
    part.add(v.reshape(-1, 3), f, np.broadcast_to(flow, (n, c, 3, 3)).reshape(-1, 3), np.repeat(k, c * 3))


TIE = np.array([0, -.1120, -.0480])


def scatter(count, low, high, keep):
    """Points on the skin where `keep` is above 0, as likely as it is high."""
    p = settle(skin, rng.uniform(low, high, (count, 3)), 0, 9)
    good = (np.abs(skin(p)) < .001) & (rng.random(count) < keep(p))
    return p[good]


def build(skin_, eyes, hair, lashes):
    box = np.array([.105, .150, .215])
    middle = np.array([0, 0, -.085])
    carve(middle - box, middle + box, .00115, lambda p: smax(skin(p), -.205 - p[..., 2], .004), skin_, flow=tint)
    # Eyes: `k` is the angle from where they look.
    for s in (-1, 1):
        at = EYE * [s, 1, 1]
        gaze = unit(np.array([.05 - s * .02, 1, -.05]))
        th, ph = np.meshgrid(np.linspace(0, np.pi, 90), np.linspace(0, 2 * np.pi, 96, False), indexing="ij")
        a = unit(np.cross(gaze, [0, 0, 1.]))
        b = np.cross(gaze, a)
        d = gaze * np.cos(th)[..., None] + (a * np.cos(ph)[..., None] + b * np.sin(ph)[..., None]) * np.sin(th)[..., None]
        r = BALL + .0009 * np.clip(1 - (th / .50) ** 2, 0, 1)
        i, j = np.arange(89)[:, None] * 96, np.arange(96)[None]
        f = np.stack([i + j, i + 96 + j, i + 96 + (j + 1) % 96, i + (j + 1) % 96], -1).reshape(-1, 4)
        eyes.add((at + d * r[..., None]).reshape(-1, 3), f, np.stack([np.cos(ph), np.sin(ph), th], -1).reshape(-1, 3), th.reshape(-1))
        # The wet corner.
        carve(at - .02, at + .02, .0008, lambda p: egg(p, (s * .0178, .0765, -.0002), (.0022, .0030, .0016)), skin_,
              flow=lambda p: np.broadcast_to([1.2, 0, 0], p.shape))
        # Lashes.
        for high, count in ((True, 75), (False, 45)):
            t = np.linspace(-.92, .95, count) + rng.normal(size=count) * .01
            x = EYE[0] + t * .0152
            z = EYE[2] + .0011 * t + (.0035 * np.clip(1 - np.abs(t + .12) ** 2.3, 0, 1) if high else -.0035 * (1 - np.abs(t) ** 2.2))
            y = EYE[1] + np.sqrt(np.clip(.0138 ** 2 - (x - EYE[0]) ** 2 * .72 - (z - EYE[2]) ** 2, 0, 1))
            root = np.stack([x, y, z], -1)
            way = np.stack([t * .55, 1 + 0 * t, np.full(count, .15 if high else -.45)], -1) + rng.normal(size=(count, 3)) * .10
            u = np.linspace(0, 1, 5)[None, :, None]
            length = (.0062 if high else .0036) * (.7 + .3 * rng.random(count))[:, None, None]
            line = root[:, None] + unit(way)[:, None] * u * length + np.array([0, 0, .5 if high else -.2]) * u * u * length
            strands(lashes, line * [s, 1, 1], np.linspace(.00013, .00004, 5)[None], np.full(count, .05))

    # Eyebrows, thick and going grey.
    for s in (-1, 1):
        n = 520
        t = rng.beta(1.1, 1.25, n)
        line = spline([(.0080, .100, .0105), (.0200, .100, .0165), (.0340, .092, .0220), (.0465, .079, .0205), (.0540, .070, .0140)], 200)
        c = line[(t * 199).astype(int)] + np.array([0, 0, 1.]) * (rng.normal(size=n) * .0021 * (1.25 - .8 * t))[:, None]
        root = settle(skin, c * [s, 1, 1], -.0003, 6)
        out = slope(skin, root)
        way = unit(np.stack([s * (.35 + .9 * t), 0 * t, .85 - 1.35 * t], -1) + rng.normal(size=(n, 3)) * .22)
        way = unit(way - out * (way * out).sum(-1, keepdims=True) + out * .32)
        u = np.linspace(0, 1, 6)[None, :, None]
        length = rng.uniform(.0060, .0115, n)[:, None, None]
        p = root[:, None] + way[:, None] * u * length - out[:, None] * u * u * length * .22
        strands(hair, p, np.linspace(.00019, .00005, 6)[None], np.clip(.35 + rng.normal(size=n) * .28, 0, 1))

    # Three days of beard.
    root = scatter(60_000, (-.075, -.01, -.135), (.075, .12, -.02), lambda p: tint(p)[..., 1] * (hairline(p) > .004) * .62)
    out = slope(skin, root)
    n = len(root)
    way = unit(out * .55 + [0, .10, -.75] + rng.normal(size=(n, 3)) * .25)
    u = np.linspace(0, 1, 3)[None, :, None]
    p = root[:, None] - out[:, None] * .0002 + way[:, None] * u * rng.uniform(.0016, .0042, n)[:, None, None]
    grey = np.clip(.62 + rng.normal(size=n) * .30 + .3 * (np.abs(root[:, 0]) < .022), 0, 1)
    strands(hair, p, np.linspace(.00015, .00007, 3)[None], grey)

    # Hair, combed back to a cord at the nape.
    root = scatter(27_000, (-.085, -.115, -.075), (.085, .085, .125), lambda p: (hairline(p) < 0) * 1.)
    n, c = len(root), 16
    u = np.linspace(0, 1, c)
    middle = np.array([0, -.012, .025])
    a, b = root - middle, TIE - middle
    away = np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1))
    side = np.sign(root[:, :1]) * .35
    p = (a[:, None] * np.sin((1 - u)[None] * away[:, None])[..., None] + b * np.sin(u[None] * away[:, None])[..., None]) / np.sin(np.maximum(away, .02))[:, None, None]
    p = p + middle + np.stack([side * np.sin(u * np.pi)[None] * .010, 0 * side * u, 0 * side * u], -1)
    lay = (.0010 + .0060 * rng.random(n) ** 1.5)[:, None] * np.sin(np.clip(u * 3.2, 0, np.pi / 2))[None]
    lay = lay * (1 + .5 * (noise(np.repeat(root[:, None], c, 1) * [1, .3, 1], 70) - .5))
    wild = rng.random(n) < .035
    lay[wild] += (rng.random(wild.sum()) * .010)[:, None] * np.sin(u * np.pi)[None]
    p[:, 1:] = settle(skull, p[:, 1:].reshape(-1, 3), 0, 6).reshape(n, c - 1, 3)
    p = p + slope(skull, p.reshape(-1, 3)).reshape(n, c, 3) * lay[..., None]
    end = TIE + unit(p[:, -1] - TIE - [0, .02, 0]) * [.0085, .004, .0085] * np.sqrt(rng.random(n))[:, None]
    gather = np.clip((u - .72) / .28, 0, 1)[None, :, None] ** 1.5
    p = p * (1 - gather) + (end[:, None] + np.array([0, -.010, 0])) * gather
    tone = np.clip(.40 + .9 * (noise(root * [1, .4, .6], 55) - .5) + rng.normal(size=n) * .16
                   + .35 * np.exp(-((np.abs(root[:, 0]) - .066) / .012) ** 2), 0, 1)
    strands(hair, p, np.linspace(.00062, .00036, c)[None], tone)
    # The tail.
    n = 1500
    turn, far = rng.random(n) * 2 * np.pi, np.sqrt(rng.random(n))
    line = spline([TIE + [0, -.010, 0], TIE + [0, -.026, -.010], TIE + [.004, -.033, -.045], TIE + [.010, -.026, -.085], TIE + [.012, -.022, -.105]], 14)
    wide = np.interp(np.linspace(0, 1, 14), [0, .12, .45, .8, 1], [.0085, .0095, .0150, .0110, .0030])
    p = line[None] + np.stack([np.cos(turn) * far, .8 * np.sin(turn) * far, 0 * far], -1)[:, None] * wide[None, :, None]
    p = p + (noise(p * [1, 1, .5] + rng.random((n, 1, 3)) * .02, 60)[..., None] - .5) * .006
    keep = rng.uniform(.75, 1, n)
    p = np.stack([np.stack([np.interp(np.linspace(0, q, 14), np.linspace(0, 1, 14), one[:, i]) for i in range(3)], 1) for one, q in zip(p, keep)])
    strands(hair, p, np.linspace(.00055, .00020, 14)[None], np.clip(.42 + rng.normal(size=n) * .2, 0, 1))
