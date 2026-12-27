"""Faces for the Bridgewards. Each is made from a few numbers, so that a new one is cheap.

In metres, in the head's own space: the eyes are at height 0, the face looks along +Y, and
the crown is .1185 above. `stance.py` says where the head goes.

As on the Fordwright, a face is one surface: how far it is from an upright axis, for each
direction and height, with lips, folds and wrinkles as relief on it. Here that surface comes
from three curves: the profile, how wide the head is, and how square it is. The nose,
eyelids, ears, jaw and neck are shapes that are blended into it.
"""

import numpy as np

from kit import carve, egg, noise, rng, rod, settle, slope, smax, smin, spline, unit
import stance as S
from shapes import ramp, table

BALL = .0123
AXIS = -.004  # Where the upright axis is, along y.
STEP = .0004
WIDE = .085  # Metres for a turn of one radian, on the map.
TURNS = np.arange(-1.92, 1.92, STEP / WIDE)
LEVELS = np.arange(-.138, .100, STEP)

# Height, how far forward, half the width, and how square it is from above.
CURVES = [(-.142, .0640, .0330, 1.95), (-.124, .0840, .0385, 1.95), (-.113, .0925, .0430, 2.00), (-.103, .0952, .0470, 2.02), (-.094, .0936, .0505, 2.05), (-.084, .0905, .0540, 2.10),
          (-.076, .0922, .0560, 2.12), (-.067, .0948, .0585, 2.15), (-.058, .0954, .0608, 2.18), (-.048, .0942, .0640, 2.25), (-.036, .0910, .0675, 2.38), (-.024, .0884, .0700, 2.50),
          (-.012, .0868, .0718, 2.58), (.000, .0866, .0730, 2.60), (.012, .0898, .0738, 2.55), (.022, .0946, .0744, 2.45), (.035, .0940, .0748, 2.40), (.052, .0908, .0742, 2.35),
          (.070, .0842, .0706, 2.30), (.085, .0745, .0645, 2.25), (.102, .0560, .0550, 2.20)]

LOOKS = {
    # A man in his thirties, with a short beard.
    "A": dict(jaw=.0030, cheek=.0022, hollow=.0012, brow=.0024, age=.55, chin=.0010, seed=3, beard="short", moustache=.012,
              nose=dict(bridge=.0015, tip=.0008, long=0., wide=1.02, hump=.0010, bent=.0004), lips=(.90, .95, .0262), eyes=dict(open=.0033, low=.0044, tilt=.0008), brows=(1.15, 540)),
    # A woman of about twenty-eight.
    "B": dict(jaw=-.0050, cheek=.0034, hollow=-.0010, brow=-.0024, age=.05, chin=-.0040, seed=5, beard=None, neck=.86, slim=.085, rouge=1.,
              nose=dict(bridge=-.0030, tip=-.0020, long=-.0040, wide=1.04, hump=-.0016, bent=0.), lips=(2.05, 1.85, .0245), eyes=dict(open=.0056, low=.0051, tilt=.0018), brows=(.62, 380)),
    # A man of sixty, with a long beard.
    "C": dict(jaw=.0010, cheek=.0010, hollow=.0030, brow=.0032, age=1.35, chin=.0004, seed=9, beard="long", moustache=.030,
              nose=dict(bridge=.0024, tip=.0030, long=.0030, wide=1.14, hump=.0026, bent=-.0010), lips=(.70, .75, .0258), eyes=dict(open=.0027, low=.0042, tilt=-.0004), brows=(1.45, 620)),
    # A youth, clean-shaven.
    "D": dict(jaw=-.0012, cheek=-.0004, hollow=-.0012, brow=.0002, age=.12, chin=-.0004, seed=14, beard=None,
              nose=dict(bridge=-.0002, tip=.0012, long=.0008, wide=1.0, hump=0., bent=.0018), lips=(1.25, 1.30, .0252), eyes=dict(open=.0040, low=.0046, tilt=.0004), brows=(1.0, 460)),
}


def mirrored(p):
    return np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)


def path(p, points, radii, k=.003):
    """A bent rod through several points."""
    d = None
    for a, b, ra, rb in zip(points[:-1], points[1:], radii[:-1], radii[1:]):
        one = rod(p, a, b, ra, rb)
        d = one if d is None else smin(d, one, k)
    return d


def blur(m, size):
    """Softens a map. `size` is in metres."""
    n = max(1, int(round(size / STEP)))
    weights = np.exp(-.5 * (np.arange(-3 * n, 3 * n + 1) / n) ** 2)
    weights /= weights.sum()
    for axis in (0, 1):
        m = np.apply_along_axis(lambda row: np.convolve(np.pad(row, 3 * n, "edge"), weights, "valid"), axis, m)
    return m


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


def locks(part, p, out, wide, k):
    """As `strands`, but flat, so that they take a third of the faces. `out` is which way they
    face, and `k` is for each lock or for each point of it."""
    n, c = p.shape[:2]
    side = unit(np.cross(unit(np.gradient(p, axis=1)), out)) * np.broadcast_to(wide, (n, c))[..., None] / 2
    v = np.stack([p - side, p + side], 2)
    i = (np.arange(n)[:, None] * c + np.arange(c - 1)[None]) * 2
    f = np.stack([i, i + 1, i + 3, i + 2], -1).reshape(-1, 4)
    flow = np.stack(np.broadcast_arrays(np.linspace(0, 1, c)[None, :, None], np.array([0, 1.]), np.arange(n)[:, None, None]), -1)
    k = np.broadcast_to(np.asarray(k)[..., None] if np.ndim(k) == 1 else k, (n, c))
    part.add(v.reshape(-1, 3), f, flow.reshape(-1, 3), np.repeat(k.reshape(-1), 2))


class Face:
    def __init__(self, jaw=0., cheek=0., hollow=0., brow=0., chin=0., age=0., seed=1, beard=None, moustache=.012, neck=1., slim=0., rouge=.62,
                 nose=None, lips=(1., 1., .0262), eyes=None, brows=(1., 480)):
        self.beard_kind, self.moustache, self.neck, self.age, self.seed = beard, moustache, neck, age, seed
        self.nose_, self.eyes_, self.brows = nose, eyes, brows
        self.rouge = rouge
        self.eye = np.array([.0315, .0702, .0005])
        self.local = np.random.default_rng(seed)
        curves = np.array(CURVES)
        z = curves[:, 0]
        curves[:, 2] += jaw * np.exp(-((z + .078) / .024) ** 2) + cheek * .5 * np.exp(-((z + .012) / .020) ** 2)
        curves[:, 1] += chin * np.exp(-((z + .104) / .012) ** 2)
        curves[:, 2] *= 1 - slim * np.interp(z, [-.115, -.095, -.040, -.010], [1.5, 1., .25, 0])
        f, w, n = table(LEVELS, curves)
        # Where a ray from the axis meets each level.
        s, c = np.abs(np.sin(TURNS))[:, None], np.cos(TURNS)[:, None]
        d = np.where(c > 0, f - AXIS, .094)
        self.base = ((s / w) ** n + (np.abs(c) / d) ** n) ** (-1 / n)
        self._place()
        self.relief = np.zeros(self.base.shape)
        self.creases = np.zeros(self.base.shape)
        swell = self.swell
        # The big shapes: sockets, cheekbones, brows, temples, and where the muzzle meets the cheeks.
        swell(.0300, .0010, .0165, .0100, -.0094)
        swell(.0170, .0040, .0060, .0100, -.0030)
        swell(.0440, -.0170, .0150, .0100, .0026 + cheek, -.28)
        swell(.0260, .0215, .0160, .0056, .0014 + brow, -.10)
        swell(.0440, .0140, .0090, .0070, .0020 + brow * .4, -.5)
        swell(.0560, .0340, .0110, .0180, -.0022)
        swell(.0440, -.0480, .0110, .0150, -.0012 - hollow, -.35)
        swell(.0240, -.0300, .0090, .0100, .0010)
        swell(0, .0480, .0300, .0140, .0010)
        swell(.0110, -.1020, .0085, .0070, .0010 + chin * .5)
        self.base = blur(self.base + self.relief, .0014)
        self._place()
        self.relief = np.zeros(self.base.shape)
        self._skin_folds()
        self._mouth(*lips)
        self.relief = self.relief + (noise(self.place, 45) - .5) * .0007 + (noise(self.place, 130) - .5) * .00032
        self.steep = 1 / np.sqrt(1 + np.gradient(self.base, STEP, axis=1) ** 2 + (np.gradient(self.base, STEP / WIDE, axis=0) / self.base) ** 2)
        self.face = self.base + self.relief

    # --- The face as a map ---

    def _place(self):
        self.place = np.stack([self.base * np.sin(TURNS)[:, None], AXIS + self.base * np.cos(TURNS)[:, None], np.broadcast_to(LEVELS, self.base.shape)], -1)
        self.x, self.z = np.abs(self.place[..., 0]), self.place[..., 2]
        self.side = np.sign(self.place[..., 0])
        self.front = np.abs(TURNS)[:, None] < 1.35

    def swell(self, x, z, wide, tall, much, turn=0.):
        a, b = (self.x - x) * np.cos(turn) + (self.z - z) * np.sin(turn), (self.z - z) * np.cos(turn) - (self.x - x) * np.sin(turn)
        self.relief = self.relief + much * np.exp(-(a / wide) ** 2 - (b / tall) ** 2) * self.front

    def on_base(self, x, z):
        """The point of the map that is seen from the front at x, z."""
        j = int(np.clip((z - LEVELS[0]) / STEP, 0, len(LEVELS) - 1))
        inside = np.abs(TURNS) < 1.3
        turn = np.interp(x, self.place[inside, j, 0], TURNS[inside])
        r = np.interp(turn, TURNS, self.base[:, j])
        return np.array([r * np.sin(turn), AXIS + r * np.cos(turn), z])

    def along(self, points):
        """How far each place on the map is from a line, and how far along it that is."""
        line = np.array([self.on_base(x, z) for x, z in spline(points, 40)])
        d, t = np.full(self.base.shape, 1.), np.zeros(self.base.shape)
        near = ((self.place > line.min(0) - .016) & (self.place < line.max(0) + .016)).all(-1)
        p = self.place[near]
        best, where = np.full(len(p), 9.), np.zeros(len(p))
        for i, (a, b) in enumerate(zip(line[:-1], line[1:])):
            h = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
            far = np.linalg.norm(p - a - h[:, None] * (b - a), axis=1)
            closer = far < best
            best[closer], where[closer] = far[closer], (i + h[closer]) / 39
        d[near], t[near] = best, where
        return d, t

    def wrinkle(self, points, deep, wide, both=True, ends=.6):
        """A line in the skin that fades out at its ends, with fuller skin beside it."""
        for s in ((-1, 1) if both else (1,)):
            q = np.array(points, float) + self.local.normal(size=(len(points), 2)) * .0006
            d, t = self.along(q * [s, 1])
            much = deep * self.local.uniform(.70, 1.2) * np.sin(np.pi * np.clip(t, .02, .98)) ** ends * (.6 + .8 * noise(self.place + s + self.seed, 130))
            self.relief = self.relief - much * np.exp(-(d / wide) ** 2) + much * .40 * np.exp(-((d - 2.3 * wide) / (1.5 * wide)) ** 2)
            self.creases = np.maximum(self.creases, np.clip(much / .0015, 0, 1) * np.exp(-(d / (wide * 1.2)) ** 2))

    def _skin_folds(self):
        age, swell, wrinkle = self.age, self.swell, self.wrinkle
        swell(.0300, -.0110, .0110, .0030, .0003 + .0006 * age, -.10)  # Below the eye.
        swell(.0215, -.0165, .0100, .0022, -.0004 - .0007 * age, -.62)
        swell(.0385, .0125, .0130, .0045, .0006 + .0010 * age, -.22)  # The brow hangs over the lid.
        swell(.0390, -.0760, .0090, .0110, .0012 * max(age - .5, 0))  # Jowls.
        fold = [(.0185, -.0330), (.0232, -.0395), (.0298, -.0480), (.0340, -.0590), (.0352, -.0700)]
        line = spline(fold, 60)
        for s in (-1, 1):  # From the nose to beside the mouth: the cheek is fuller than the lip.
            d, t = self.along(np.array(fold) * [s, 1])
            outer = (self.x > np.interp(-self.z, -line[:, 1], line[:, 0])) & (self.side == s)
            fade = np.sin(np.pi * np.clip(t * .92 + .08, 0, 1)) ** .5 * (1 - .55 * t) * (.45 + .60 * age)
            self.relief += np.where(outer, np.exp(-(d / .0090) ** 2) * (1 - np.exp(-(d / .0036) ** 2)), 0) * .0018 * fade
            self.relief -= .0007 * np.exp(-(d / .0022) ** 2) * fade
            self.creases = np.maximum(self.creases, .32 * fade * np.exp(-(d / .0020) ** 2))
        if age > .3:
            for z, deep in ((.0400, .0008), (.0480, .0011), (.0560, .0010), (.0640, .0006)):
                wrinkle([(-.044, z - .003), (-.029, z + .002), (-.011, z + .0008), (.002, z - .0006), (.015, z + .0012), (.030, z + .0020), (.044, z - .004)], deep * age, .0016, False)
            wrinkle([(.0060, .0310), (.0068, .0220), (.0056, .0135)], .0012 * age, .0014)
            for (x, z), deep in (((.0585, .0100), .0004), ((.0620, .0040), .0008), ((.0612, -.0040), .0009), ((.0570, -.0110), .0005)):
                wrinkle([(.0502, .0005 + z * .30), (.0545, z * .62), (x, z)], deep * age, .0012)
            wrinkle([(.0200, -.0130), (.0300, -.0168), (.0420, -.0142)], .0006 * age, .0010)
            wrinkle([(.0230, -.0178), (.0312, -.0215), (.0402, -.0200)], .0005 * age, .0010)
            wrinkle([(.0440, -.0360), (.0486, -.0480), (.0472, -.0620)], .0010 * age, .0022)
        wrinkle([(.0185, -.0108), (.0300, -.0140), (.0430, -.0108)], .0004 + .0003 * age, .0009)
        wrinkle([(-.0165, -.0805), (-.0085, -.0835), (0, -.0843), (.0085, -.0835), (.0165, -.0805)], .0007, .0026, False)

    def _mouth(self, high, low, corner):
        curve = lambda *points: np.interp(self.x, *np.array(spline(points, 60)).T)
        middle = lambda z, full: -.0676 + (z + .0676) * full
        part = curve((0, -.0676), (.0055, -.0668), (.0145, -.0675), (.0215, -.0679), (corner, -.0684)) + .0003 * np.sin(self.place[..., 0] * 90 + self.seed)
        over = curve((0, middle(-.0627, high)), (.0055, middle(-.0611, high)), (.0150, middle(-.0638, high)), (.0220, middle(-.0663, high)), (corner, -.0683))
        under = curve((0, middle(-.0757, low)), (.0090, middle(-.0753, low)), (.0170, middle(-.0732, low)), (.0230, middle(-.0705, low)), (corner, -.0685))
        ends = np.sqrt(np.clip(1 - (self.x / corner) ** 2, 0, 1)) * self.front
        t = np.clip((self.z - part) / np.maximum(over - part, 1e-4), 0, 1)
        lips = .0021 * high ** .9 * np.sin(np.pi * t ** .62) * ends
        t = np.clip((part - self.z) / np.maximum(part - under, 1e-4), 0, 1)
        lips = lips + .0030 * low ** .9 * np.sin(np.pi * t ** .66) * ends
        red = ((self.z < over) & (self.z > under) & (self.x < corner) & self.front).astype(float)
        lips = lips + .00016 * red * np.sin(self.place[..., 0] * 3900 + 3 * noise(self.place, 300))  # Fine upright lines.
        self.relief = self.relief + blur(lips, .0007)
        parting = np.exp(-((self.z - part) / .00075) ** 2) * np.clip((corner + .0015 - self.x) / .003, 0, 1) * self.front
        self.relief = self.relief - .0025 * parting
        self.relief = self.relief - .0016 * np.exp(-((self.x - corner - .0008) ** 2 + (self.z + .0688) ** 2) / .0030 ** 2) * self.front
        self.swell(.0045, -.0550, .0016, .0056, .0006, .12)  # Between the nose and the lip.
        self.swell(0, -.0550, .0024, .0056, -.0008)
        self.creases = np.maximum(self.creases, parting)
        self.lips = blur(red, .0011)

    def read(self, m, p):
        """Looks a map up, for any points."""
        a = np.clip((np.arctan2(p[..., 0], p[..., 1] - AXIS) - TURNS[0]) * WIDE / STEP, 0, len(TURNS) - 1.001)
        b = np.clip((p[..., 2] - LEVELS[0]) / STEP, 0, len(LEVELS) - 1.001)
        i, j = a.astype(int), b.astype(int)
        f, g = a - i, b - j
        return (m[i, j] * (1 - f) + m[i + 1, j] * f) * (1 - g) + (m[i, j + 1] * (1 - f) + m[i + 1, j + 1] * f) * g

    # --- The head as a shape ---

    def lids(self, t):
        """How far the lids are open, above and below the middle, from corner to corner."""
        e = self.eyes_
        lift = e["tilt"] * t
        return lift + e["open"] * np.clip(1 - np.abs(t + .16) ** 2.3, 0, 1), lift - e["low"] * np.clip(1 - np.abs(t - .10) ** 2.4, 0, 1)

    def opening(self, m):
        """Where the lids are open: below 0 inside."""
        t = (m[..., 0] - self.eye[0]) / .0150
        high, low = self.lids(t)
        z = m[..., 2] - self.eye[2]
        return np.maximum(np.maximum(z - high, low - z), np.maximum(np.abs(t) * .0150 - .0150, .064 - m[..., 1]))

    def nose(self, p):
        n = self.nose_
        long, wide, tip = n["long"], n["wide"], n["tip"]
        bend = np.array([1., 0, 0]) * n["bent"] * np.exp(-((p[..., 2:3] + .012) / .012) ** 2)
        q = mirrored(p - bend)
        b, h = n["bridge"], n["hump"]
        d = path(q, [(0, .0826 + b * .5, .0165), (0, .0896 + b, .0040), (0, .0972 + b + h, -.0110), (0, .1052 + tip, -.0265 - long)], [.0070, .0061, .0064, .0070], .006)
        d = smin(d, rod(q, (0, .0850, .0000), (0, .0950, -.0330 - long), .0070, .0092), .006)
        d = smin(d, rod(q, (.0068 * wide, .0835, -.0020), (.0108 * wide, .0900, -.0315 - long), .0045, .0058), .009)
        d = smin(d, egg(q, (0, .1070 + tip, -.0318 - long), (.0090 * wide, .0088, .0078)), .009)
        d = smin(d, egg(q, (.0124 * wide, .0962, -.0360 - long), (.0053 * wide, .0110, .0072)), .0050)
        d = smin(d, rod(q, (0, .1052 + tip, -.0380 - long), (0, .0958, -.0442 - long * .6), .0030, .0040), .004)
        d = d + .0010 * np.exp(-(((q[..., 0] - .0125 * wide) / .0030) ** 2 + ((q[..., 2] + .0285 + long) / .0030) ** 2)) * (q[..., 1] > .085)
        return smax(d, -egg(q, (.0068 * wide, .0992, -.0424 - long), (.0033 * wide, .0062, .0036)), .0018)

    def ear(self, m):
        at = np.array([.0705, -.0030, -.0095])
        back, up = unit(np.array([.38, -.92, 0])), np.array([.14, -.16, .97])
        up = unit(up - back * (up @ back))
        out = np.cross(up, back)
        q = (m - at) @ np.stack([back, out * np.sign(out[0]), up]).T
        q = q + .0008 * (noise(m + self.seed, 60) - .5)[..., None]
        d = egg(q, (.0160, .0000, .0030), (.0160, .0034, .0256))
        d = smin(d, egg(q, (.0082, -.0050, -.0010), (.0095, .0080, .0195)), .005)  # What joins it to the head.
        d = smin(d, egg(q, (.0105, .0004, -.0220), (.0078, .0034, .0078)), .006)  # Lobe.
        d = smax(d, -egg(q, (.0122, .0075, -.0010), (.0083, .0080, .0122)), .003)
        rim = [(.0058, .0010, -.0005), (.0058, .0024, .0098), (.0102, .0034, .0220), (.0184, .0042, .0276), (.0272, .0046, .0230),
               (.0314, .0046, .0112), (.0308, .0042, -.0010), (.0254, .0034, -.0117), (.0188, .0018, -.0210)]
        d = smin(d, path(q, rim, [.0016, .0021, .0025, .0027, .0027, .0025, .0022, .0020, .0016], .002), .0022)
        fold = [(.0165, .0020, .0190), (.0208, .0036, .0108), (.0221, .0040, .0010), (.0186, .0036, -.0092), (.0136, .0030, -.0141)]
        d = smin(d, path(q, fold, [.0016, .0022, .0025, .0024, .0022], .002), .003)
        return smin(d, egg(q, (.0030, .0026, -.0050), (.0036, .0030, .0060)), .003)

    def bald(self, p):
        """The head without its nose, ears, lids, jaw and neck."""
        far = np.hypot(p[..., 0], p[..., 1] - AXIS)
        d = (far - self.read(self.face, p)) * self.read(self.steep, p)
        turn = np.abs(np.arctan2(p[..., 0], p[..., 1] - AXIS))
        much = (1 - ramp(turn, 1.32, 1.75)) * (1 - ramp(p[..., 2], .056, .086))
        return d * much + skull(p) * (1 - much)

    def skin(self, p):
        p = np.asarray(p, float)
        m = mirrored(p)
        d = self.bald(p)
        # The jaw is cut off below. Its edge goes up towards the ear.
        wide = np.clip(m[..., 0] / .040, 0, 1) ** 1.2
        low = -.1185 + (.0850 - np.maximum(m[..., 1], -.040)) * (.08 + .46 * wide)
        d = smax(d, (low - p[..., 2]) * .9, .013)
        # Lids: a sharp fold above, and below they run into the cheek.
        d = smin(d, egg(m, self.eye, (.0170, .0142, .0140)), .0026 + .0050 * ramp(-p[..., 2], -.004, .006))
        d = smin(d, self.nose(p), .0075)
        n = self.neck
        q = rod(m, (0, -.0270, -.0500), (0, -.0430, -.2100), .0520 * n, .0580 * n)
        q = smin(q, rod(m, (.0500 * n, -.0260, -.0300), (.0130, -.0010, -.1720), .0110, .0100), .024)
        q = smin(q, egg(m, (0, .0150, -.1240), (.0105, .0115 if n > .95 else .0070, .0160)), .012)
        d = smin(d, q, .014)
        near = m[..., 0] > .052
        if near.any():
            d = np.where(near, smin(d, self.ear(m), .0050), d)
        d = d + (noise(p, 110) - .5) * .0004
        return smax(d, -self.opening(m), .0009)

    # --- Colour ---

    def beard(self, p):
        """How thick a beard grows."""
        if not self.beard_kind:
            return 0 * p[..., 0]
        a = degrees(p)
        grows = ramp(np.interp(a, *BEARD.T) - p[..., 2] + (noise(p + self.seed, 80) - .5) * .008, -.005, .010)
        grows = grows * ramp(p[..., 2], -.146, -.122) * (1 - ramp(a, 80, 94))
        bare = np.exp(-((np.abs(p[..., 0]) - .0170) ** 2 + (p[..., 2] + .0815) ** 2) / .0050 ** 2) * .55
        lips = ramp(self.read(self.lips, p), .10, .45)
        return grows * (1 - bare) * (1 - lips)

    def tint(self, p):
        """How red the skin is, how much hair grows in it, and whether it's a nail."""
        m = mirrored(p)
        glow = lambda at, r, much: much * np.exp(-((m - np.array(at)) ** 2).sum(-1) / r ** 2)
        red = glow((0, .108, -.034), .017, .50) + glow((.013, .100, -.036), .009, .35) + glow((.044, .068, -.022), .023, .50)
        red = red + glow((.080, -.018, -.006), .026, .75) + glow((0, .095, -.104), .014, .25) + glow((0, .097, .022), .014, .22) + glow((0, .02, -.16), .05, .30)
        red = np.maximum(red * (.55 + .9 * noise(p + self.seed, 55)), self.read(self.lips, p) * self.rouge)
        rim = np.clip(1 - np.abs(self.opening(m)) / .0016, 0, 1) * (m[..., 1] > .072)  # Lids are red at the edge.
        nape = ramp(-p[..., 1], .010, .050) * ramp(p[..., 2], -.090, -.050) * .8
        return np.stack([np.clip(np.maximum(red, rim * .8), 0, 1), np.maximum(self.beard(p) * .85, nape), 0 * red], -1)

    def worn(self, p):
        """Creases, and dark skin round the eyes."""
        m = mirrored(p)
        around = np.exp(-(np.linalg.norm((m - self.eye) * [1, .6, 1.15], axis=-1) / .0170) ** 4) * (.28 + .14 * self.age)
        return np.clip(np.maximum(self.read(self.creases, p) * (p[..., 1] > 0), around), 0, 1)

    # --- Parts ---

    def scatter(self, count, low, high, keep):
        """Points on the skin where `keep` is above 0, as likely as it is high."""
        p = settle(self.skin, rng.uniform(low, high, (count, 3)), 0, 9)
        return p[(np.abs(self.skin(p)) < .001) & (rng.random(count) < keep(p))]

    def build(self, skin, eyes, hair, voxel=.0013):
        box = np.array([.105, .150, .200])
        middle = np.array([0, 0, -.070])
        carve(middle - box, middle + box, voxel, lambda p: smax(self.skin(p), -.178 - p[..., 2], .004), skin, flow=self.tint, k=self.worn)
        for s in (-1, 1):
            at = self.eye * [s, 1, 1]
            gaze = unit(np.array([.015 - s * .03, 1, -.030]))  # `k` is the angle from where they look.
            th, ph = np.meshgrid(np.linspace(0, np.pi, 48), np.linspace(0, 2 * np.pi, 48, False), indexing="ij")
            a = unit(np.cross(gaze, [0, 0, 1.]))
            b = np.cross(a, gaze)
            d = gaze * np.cos(th)[..., None] + (a * np.cos(ph)[..., None] + b * np.sin(ph)[..., None]) * np.sin(th)[..., None]
            r = BALL + .0009 * np.clip(1 - (th / .50) ** 2, 0, 1)
            i, j = np.arange(47)[:, None] * 48, np.arange(48)[None]
            f = np.stack([i + j, i + 48 + j, i + 48 + (j + 1) % 48, i + (j + 1) % 48], -1).reshape(-1, 4)
            eyes.add((at + d * r[..., None]).reshape(-1, 3), f, np.stack([np.cos(ph), np.sin(ph), d[..., 2]], -1).reshape(-1, 3), th.reshape(-1))
            carve(at - .02, at + .02, .0008, lambda p: egg(p, (s * .0178, .0760, -.0004), (.0020, .0028, .0015)), skin,
                  flow=lambda p: np.broadcast_to([.9, 0, 0], p.shape))  # The wet corner.
            for upper, count in ((True, 48), (False, 18)):
                t = np.linspace(-.85, .95, count) + rng.normal(size=count) * .02
                x = self.eye[0] + t * .0150
                z = self.eye[2] + self.lids(t)[0 if upper else 1]
                y = self.eye[1] + np.sqrt(np.clip(.0139 ** 2 - (x - self.eye[0]) ** 2 * .70 - (z - self.eye[2]) ** 2, 0, 1))
                way = np.stack([t * .55, 1 + 0 * t, np.full(count, .0 if upper else -.45)], -1) + rng.normal(size=(count, 3)) * .14
                u = np.linspace(0, 1, 5)[None, :, None]
                length = (.0050 if upper else .0024) * (.6 + .4 * rng.random(count))[:, None, None]
                line = np.stack([x, y, z], -1)[:, None] + unit(way)[:, None] * u * length + np.array([0, 0, .45 if upper else -.2]) * u * u * length
                strands(hair, line * [s, 1, 1], np.linspace(.00011, .00003, 5)[None], np.full(count, .10))
            # Eyebrows.
            thick, n = self.brows
            t = rng.beta(1.05, 1.35, n)
            line = spline([(.0095, .100, .0155), (.0200, .100, .0200), (.0340, .092, .0238), (.0460, .079, .0208), (.0535, .070, .0145)], 200)
            c = line[(t * 199).astype(int)] + np.array([0, 0, 1.]) * (rng.normal(size=n) * .0020 * thick * (1.25 - .85 * t))[:, None]
            root = settle(self.skin, c * [s, 1, 1], -.0002, 6)
            out = slope(self.skin, root)
            way = unit(np.stack([s * (.45 + .9 * t), 0 * t, .62 - 1.15 * t], -1) + rng.normal(size=(n, 3)) * .20)
            way = unit(way - out * (way * out).sum(-1, keepdims=True) + out * .20)
            u = np.linspace(0, 1, 5)[None, :, None]
            length = rng.uniform(.0055, .0095, n)[:, None, None] * (.8 + .2 * thick)
            p = root[:, None] + way[:, None] * u * length - out[:, None] * u * u * length * .20
            strands(hair, p, np.linspace(.00017, .00004, 5)[None], np.clip(.40 + rng.normal(size=n) * .22, 0, 1))
        if self.beard_kind:
            self.grow_beard(hair)

    def grow_beard(self, hair):
        """Locks that go down from the skin. A long beard has a body below them."""
        long = self.beard_kind == "long"
        root = self.scatter(52_000 if not long else 34_000, (-.080, -.01, -.150), (.080, .12, -.02), lambda p: self.beard(p) * (.80 if not long else .60))
        out = slope(self.skin, root)
        n = len(root)
        a = degrees(root) / 90
        lip = np.exp(-(((root[:, 2] + .053) / .008) ** 2)) * (np.abs(root[:, 0]) < .030)
        length = np.where(lip > .4, .0075, np.interp(-root[:, 2], [.02, .06, .10, .13], [.0045, .0075, .0115, .0100]))
        if long:
            length = np.where(lip > .4, .010, np.interp(-root[:, 2], [.03, .06, .085, .11, .14], [.008, .018, .050, .070, .045]))
        length = length * rng.uniform(.7, 1.1, n)
        c = 4 if not long else 9
        u = np.linspace(0, 1, c)[None, :, None]
        clump = np.stack([noise(root * [1, 1, .5] + i * 7, 95) - .5 for i in range(3)], -1)
        down = np.stack([-root[:, 0] * (5 if not long else 7), .10 + 0 * a, np.full(n, -1.)], -1)
        way = unit(unit(down) + out * (.42 if not long else .30) + clump * (.9 if not long else .7) + rng.normal(size=(n, 3)) * (.16 if not long else .08))
        side = np.sign(root[:, 0])[:, None] * [1, 0, 0]
        way = np.where(lip[:, None] > .4, unit(side * 1.0 + out * .35 + np.array([0, 0, -.75]) + rng.normal(size=(n, 3)) * .14), way)
        far = length[:, None, None]
        wavy = np.stack([noise(np.stack(np.broadcast_arrays(root[:, None, i] * 90, u[..., 0] * 2.2, i * 5.), -1), 1.) - .5 for i in range(3)], -1) * u * far * (.5 if long else .25)
        p = root[:, None] - out[:, None] * .0003 + wavy + way[:, None] * u * far + unit(down)[:, None] * u * u * far * .35 - out[:, None] * u * u * far * .18
        d = self.skin(p.reshape(-1, 3)).reshape(n, c)
        lift = np.maximum((.0012 + .002 * rng.random((n, 1))) * np.minimum(u[..., 0] * 3, 1) - d, 0)
        p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        tone = np.clip(.42 + rng.normal(size=n) * .18 + (.5 - noise(root, 60)) * .5 + .18 * (np.abs(root[:, 0]) < .012), 0, 1)
        facing = out[:, None] + rng.normal(size=(n, 1, 3)) * .35
        wide = np.interp(u[0, :, 0], [0, .3, .8, 1], [.0004, .0005, .00045, .00015] if not long else [.0005, .0008, .0007, .0002])
        locks(hair, p, facing, wide[None], tone)
        # The moustache, combed to the sides.
        n = 900 if not long else 1800
        x = np.sign(rng.uniform(-1, 1, n)) * rng.beta(1.0, 1.5, n) * .024
        root = settle(self.skin, np.stack([x, np.full(n, .100), -.0510 - .0030 * np.abs(x) / .024 - rng.uniform(0, .0075, n)], -1), 0, 8)
        out = slope(self.skin, root)
        c = 7
        u = np.linspace(0, 1, c)[None, :, None]
        side = np.sign(x)[:, None] * [1, 0, 0]
        far = (self.moustache * rng.uniform(.7, 1.05, n))[:, None, None]
        way = unit(side * .95 + np.array([0, .10, -.55]) + out * .30 + rng.normal(size=(n, 3)) * .10)
        p = root[:, None] + way[:, None] * u * far + np.array([0, -.10, -.55 if long else -.25]) * u * u * far * (1 if long else .8)
        d = self.skin(p.reshape(-1, 3)).reshape(n, c)
        lift = np.maximum((.0014 + (.0040 if long else .0016) * rng.random((n, 1))) * np.minimum(u[..., 0] * 3 + .2, 1) - d, 0)
        p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .3, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0004, .0007, .0006, .0002])[None],
              np.clip(.50 + rng.normal(size=n) * .18, 0, 1))
        if long:  # The body of it, that the locks lie on.
            low = [(0, .078, -.098), (0, .088, -.128), (.002, .083, -.160)]
            mass = lambda p: smin(path(p, low, [.024, .018, .005], .01), egg(p, (0, .062, -.100), (.040, .022, .020)), .012) + (noise(p * [1, 1, .14], 210) - .5) * .009
            carve((-.06, .02, -.19), (.06, .13, -.07), .0018, mass, hair, k=.36, flow=lambda p: np.stack([0 * p[..., 0], 0 * p[..., 0], p[..., 0]], -1))
            # More locks on the front of it.
            n = 5200
            root = np.stack([rng.normal(size=n) * .017, np.full(n, .110), rng.uniform(-.150, -.072, n)], -1)
            root = settle(lambda p: np.minimum(mass(p), self.skin(p)), root, .0004, 8)
            root = root[self.read(self.lips, root) < .15]
            n = len(root)
            u = np.linspace(0, 1, 8)[None, :, None]
            far = (.034 * rng.uniform(.6, 1.1, n))[:, None, None]
            bend = np.stack([noise(np.stack([root[:, 0] * 130, root[:, 2] * 22, np.full(n, i * 5.)], -1), 1.) - .5 for i in range(3)], -1)
            way = unit(np.array([0, .10, -1.]) + root * [-5, 0, 0] + bend * .8 + rng.normal(size=(n, 3)) * .07)
            p = root[:, None] + way[:, None] * u * far + np.array([0, .16, 0]) * (u - u * u) * far + bend[::-1][:, None] * .012 * u * u
            locks(hair, p, np.array([0, 1., .1]) + rng.normal(size=(n, 1, 3)) * .4, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0004, .0008, .0007, .0002])[None],
                  np.clip(.50 + rng.normal(size=n) * .20 + bend[:, 0] * .8, 0, 1))


BEARD = np.array([(0, -.0490), (8, -.0490), (15, -.0465), (22, -.0500), (30, -.0580), (46, -.0560), (60, -.0420), (70, -.0230), (82, -.0060), (95, -.0060)])


def degrees(p):
    return np.degrees(np.abs(np.arctan2(p[..., 0], p[..., 1] - AXIS)))


def skull(p):
    m = mirrored(p)
    d = egg(m, (0, -.0100, .0320), (.0765, .0925, .0865))
    d = smin(d, egg(m, (0, .0300, .0400), (.0600, .0610, .0560)), .020)
    d = smin(d, rod(m, (.0590, -.0060, -.0100), (.0490, .0010, -.0580), .0120, .0130), .014)
    return smin(d, rod(m, (0, -.0270, -.0500), (0, -.0430, -.2100), .0500, .0560), .014)


def braid(hair, r):
    """Three locks of hair, plaited, that hang from the neck over the right shoulder. Not in
    the head's space, as they lie on the mail."""
    n = 200
    line = np.array([(.020, -.060, 1.610), (.062, -.066, 1.575), (.098, -.030, 1.540), (.112, .030, 1.520), (.112, .090, 1.470), (.104, .130, 1.400), (.098, .150, 1.320), (.095, .155, 1.250)])
    c = spline(line, n)
    for _ in range(12):
        c = c + slope(S.trunk, c) * np.maximum(.052 * ramp(np.arange(n), 10, 60) - S.trunk(c), 0)[:, None]
        c[1:-1] = c[1:-1] * .5 + (c[:-2] + c[2:]) * .25
    t = unit(np.gradient(c, axis=0))
    side = unit(np.cross(t, slope(S.trunk, c)))
    out = np.cross(side, t)
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    taper = np.interp(far / far[-1], [0, .1, .75, .88, 1], [.85, 1, .72, .55, .25]) * r
    for i in range(3):
        a = far / (r * 5.2) * 2 * np.pi + i * 2 * np.pi / 3
        plait = np.interp(far / far[-1], [0, .84, .90, 1], [1, 1, .5, .4])
        middle = c + side * (np.sin(a) * taper * .62 * plait)[:, None] + out * (np.sin(2 * a) * taper * .34 * plait)[:, None]
        m = 210
        th, q = rng.random(m) * 2 * np.pi, np.sqrt(rng.random(m))
        way = unit(np.gradient(middle, axis=0))
        x = unit(np.cross(way, out))
        y = np.cross(way, x)
        p = middle[None] + (x[None] * (np.cos(th) * q)[:, None, None] * .62 + y[None] * (np.sin(th) * q)[:, None, None] * .50) * taper[None, :, None]
        locks(hair, p[:, ::3], (x[None] * np.cos(th)[:, None, None] + y[None] * np.sin(th)[:, None, None])[:, ::3], np.full((1, len(c[::3])), .0016),
              np.clip(.42 + rng.normal(size=m) * .2, 0, 1))
        hair.tube(middle[::4], taper[::4] * .50, sides=10, step=.004, ridge=.1, k=.2)
