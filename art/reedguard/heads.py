"""Faces of the Reedguard: veterans, with weather, scars and a look of their own. The way a
face is made is the Bridgeward's `faces.py`. Added here: frowns and squints, one side that
differs from the other, deeper folds, scars, stubble, and hair below the helmet.

In metres, in the head's own space: the eyes are at height 0, and the face looks along +Y.
"""

import numpy as np

import faces
from faces import BALL, locks, mirrored, strands
from kit import carve, egg, noise, rng, settle, slope, smax, spline, unit
from shapes import ramp, ribbon, sheet

LOOKS = {
    # A man of fifty, broken-nosed, with grey stubble and a scar through his brow.
    "A": dict(jaw=.0036, cheek=.0014, hollow=.0022, brow=.0030, age=1.15, chin=.0016, seed=23, beard="stubble", rouge=.40,
              nose=dict(bridge=.0022, tip=.0004, long=.0016, wide=1.12, hump=.0030, bent=.0026), lips=(.62, .74, .0268),
              eyes=dict(open=.0027, low=.0036, tilt=-.0002), brows=(1.35, 520),
              frown=1.0, squint=.8, mouth=-.0010, uneven=1.2, hair=.020,
              scars=[[(.0290, .0360), (.0335, .0260), (.0350, .0170)], [(.0400, -.0170), (.0420, -.0280), (.0400, -.0400)]]),
    # A woman of forty-five, with her hair tied behind.
    "B": dict(jaw=-.0062, cheek=.0040, hollow=-.0010, brow=-.0032, age=.20, chin=-.0044, seed=31, beard=None, neck=.84, slim=.105, rouge=.95,
              nose=dict(bridge=-.0022, tip=-.0014, long=-.0034, wide=.90, hump=.0008, bent=-.0004), lips=(1.75, 1.70, .0240),
              eyes=dict(open=.0050, low=.0047, tilt=.0014), brows=(.62, 400),
              frown=.22, squint=.25, mouth=.0005, uneven=.55, hair=.050, bun=True, scars=[[(-.0180, -.0480), (-.0205, -.0560), (-.0215, -.0650)]]),
    # A man past sixty, dark, with a full white beard.
    "C": dict(jaw=.0008, cheek=.0030, hollow=.0028, brow=.0034, age=1.50, chin=.0004, seed=47, beard="full", moustache=.018, rouge=.55,
              nose=dict(bridge=-.0010, tip=.0026, long=.0010, wide=1.26, hump=.0004, bent=.0004), lips=(1.25, 1.40, .0272),
              eyes=dict(open=.0030, low=.0040, tilt=-.0006), brows=(1.25, 520),
              frown=.55, squint=.6, mouth=.0010, uneven=1.1, hair=.016, scars=[]),
    # A man of forty, lean, who has lost an eye. Moustache, and a chin he shaves when he can.
    "D": dict(jaw=.0004, cheek=.0038, hollow=.0040, brow=.0018, age=.85, chin=.0020, seed=58, beard="stubble", moustache=.034, rouge=.45,
              nose=dict(bridge=.0030, tip=.0018, long=.0034, wide=.98, hump=.0034, bent=-.0012), lips=(.80, .85, .0256),
              eyes=dict(open=.0034, low=.0038, tilt=.0008), brows=(1.10, 480),
              frown=.75, squint=.35, mouth=-.0004, uneven=1.3, hair=.034, patch=1,
              scars=[[(.0235, .0410), (.0300, .0300), (.0320, .0215)], [(.0335, -.0150), (.0365, -.0260), (.0362, -.0350)]]),
}


class Veteran(faces.Face):
    def __init__(self, frown=0., squint=0., mouth=0., uneven=1., hair=.02, bun=False, patch=0, scars=(), **more):
        self.frown, self.squint, self.tilted, self.uneven = frown, squint, mouth, uneven
        self.hair_long, self.bun, self.patch, self.scars = hair, bun, patch, scars
        self.kind = more.get("beard")
        if self.kind:
            more["beard"] = "short"  # Where it grows is the same for all.
        super().__init__(**more)

    # --- Relief ---

    def _skin_folds(self):
        age, swell, wrinkle, f, q = self.age, self.swell, self.wrinkle, self.frown, self.squint
        super()._skin_folds()
        # Brows drawn down and together: a bulge over the nose, and two folds between.
        swell(.0105, .0165, .0070, .0060, .0024 * f)
        swell(.0215, .0145, .0110, .0040, .0018 * f, .22)
        swell(0, .0165, .0034, .0080, -.0011 * f)
        if f > .3:
            wrinkle([(.0052, .0335), (.0066, .0235), (.0050, .0120)], .0017 * f, .0013)
            wrinkle([(.0120, .0300), (.0128, .0240), (.0110, .0190)], .0008 * f, .0012)
            wrinkle([(-.0085, .0085), (0, .0068), (.0085, .0085)], .0010 * f, .0012, False)
        # Half-closed against the glare on the water.
        swell(.0310, -.0100, .0125, .0034, .0011 * q, -.06)
        swell(.0480, .0040, .0060, .0080, .0010 * q)
        for z, long in ((.0085, .0640), (.0020, .0665), (-.0055, .0650), (-.0125, .0615)):
            wrinkle([(.0495, z * .35), (.0550, z * .75), (long, z * 1.25 + .0005)], (.0006 + .0008 * q) * age, .0011)
        # What age takes from the cheeks and gives to the chin.
        swell(.0300, -.0190, .0115, .0052, .0010 * age, -.18)
        swell(.0330, -.0265, .0130, .0050, -.0010 * age, -.35)
        swell(.0290, -.0800, .0050, .0110, .0011 * age)
        wrinkle([(.0262, -.0705), (.0288, -.0800), (.0282, -.0905)], .0012 * max(age - .2, 0), .0017)
        if age > .7 and self.kind != "full":
            for x in (.0040, .0105, .0165):
                wrinkle([(x, -.0535), (x * 1.06, -.0590)], .0004 * age, .0009)
        # Nobody's face is the same on both sides, or smooth.
        self.relief += (noise(self.place + self.seed, 24) - .5) * .0036 * self.uneven * self.front
        self.relief += (noise(self.place + self.seed + 3, 62) - .5) * .0013 * self.uneven
        self.scarred = np.zeros(self.base.shape)
        for line in self.scars:
            d, t = self.along(line)
            fade = np.sin(np.pi * np.clip(t, .03, .97)) ** .4
            self.relief += fade * (.0007 * np.exp(-((d - .0021) / .0011) ** 2) - .0013 * np.exp(-(d / .0012) ** 2))
            self.scarred = np.maximum(self.scarred, fade * np.exp(-(d / .0022) ** 2))

    def _mouth(self, high, low, corner):
        keep = self.z
        self.z = keep + self.tilted * self.place[..., 0] / .025 + .0016 * (self.x / corner) ** 2 * (self.frown - .3) * (self.x < .04)
        super()._mouth(high, low, corner)
        self.z = keep
        # Pressed together: the corners sink in, and the chin comes up.
        self.swell(.0290, -.0700, .0032, .0050, -.0009)
        self.swell(0, -.0965, .0120, .0070, .0009 * self.frown)

    def skin(self, p):
        d = super().skin(p)
        m = mirrored(p)
        x, z = m[..., 0] - self.eye[0], m[..., 2] - self.eye[2]
        near = (m[..., 1] > .055) & (np.abs(x) < .024) & (np.abs(z) < .022)
        t = np.clip(1 - (x / .0185) ** 2, 0, 1)
        fold = .0036 + .0058 * t ** .7 - .0016 * self.squint  # Above the lid, and the bag below it.
        bag = -.0052 - .0064 * t ** .7
        d = d + near * (.0011 * np.exp(-((z - fold) / .0010) ** 2) * t ** .5 + .0006 * self.age * np.exp(-((z - bag) / .0010) ** 2) * t ** .5)
        return d + (noise(p, 230) - .5) * .00028 + (noise(p, 420) - .5) * .00016

    # --- Colour ---

    def beard(self, p):
        thick = super().beard(p)
        if self.kind == "full":
            thick = np.minimum(thick * 1.3, 1)
        return thick

    def tint(self, p):
        """As before, with the last number for scars instead of nails."""
        t = super().tint(p)
        m = mirrored(p)
        glow = lambda at, r, much: much * np.exp(-((m - np.array(at)) ** 2).sum(-1) / r ** 2)
        red = t[..., 0] + (glow((.040, .074, -.018), .017, .45) + glow((0, .110, -.030), .010, .40) + glow((0, .095, .030), .020, .15)) * (noise(p + self.seed, 90) + .2)
        grown = self.beard(p) * .45 if self.kind == "stubble" else 0 * red
        lid = np.exp(-(np.linalg.norm((m - self.eye) * [1, .6, 1.1], axis=-1) / .0165) ** 4) * .35
        return np.stack([np.clip(np.maximum(red, lid), 0, 1), np.maximum(np.where(self.kind == "stubble", grown, t[..., 1]), self.hairline(p) * .7), 0 * red], -1)

    def worn(self, p):
        return np.clip(super().worn(p) - .9 * self.read(self.scarred, p) * (p[..., 1] > 0), -1, 1)

    # --- Hair ---

    def hairline(self, p):
        """How thick hair grows below the helmet: at the temples, over the ears and at the nape."""
        a = faces.degrees(p)
        low = np.interp(a, [60, 72, 82, 90, 104, 118, 135, 180], [.045, .012, -.030, -.026, .010, -.030, -.062, -.072])
        z = p[..., 2] + (noise(p + self.seed, 70) - .5) * .008
        ear = np.exp(-(np.linalg.norm((mirrored(p) - [.0800, -.016, -.006]) * [.5, 1, .72], axis=-1) / .0215) ** 6)
        return ramp(z - low, -.004, .008) * ramp(a, 66, 76) * (1 - ramp(p[..., 2], .055, .070)) * (1 - ear)

    def grow_hair(self, hair):
        n = 24_000
        root = self.scatter(n, (-.085, -.115, -.085), (.085, .055, .060), lambda p: self.hairline(p))
        out = slope(self.skin, root)
        n, c = len(root), 6
        behind = ramp(-root[:, 1], -.030, .030)
        down = np.stack([-root[:, 0] * 2.5 * behind, -.75 * (1 - behind) - .15, -1. + 0 * behind], -1)
        if self.bun:  # Combed back to the knot.
            down = unit(np.array([0, -.098, -.040]) - root) + np.array([0, 0, -.10])
        clump = np.stack([noise(root * [1, 1, .4] + i * 7, 80) - .5 for i in range(3)], -1)
        way = unit(unit(down) + out * (.16 if not self.bun else .02) + clump * (.7 if not self.bun else .12) + rng.normal(size=(n, 3)) * .06)
        way = unit(way - out * np.minimum((way * out).sum(-1, keepdims=True), 0))
        far = (self.hair_long * rng.uniform(.6, 1.05, n) * np.where(behind > .5, 1., .55 if not self.bun else 1.))[:, None, None]
        u = np.linspace(0, 1, c)[None, :, None]
        p = root[:, None] + way[:, None] * u * far + unit(np.array([0, 0, -1.]) + clump * .8)[:, None] * u * u * far * (.45 if not self.bun else .0)
        d = self.skin(p.reshape(-1, 3)).reshape(n, c)
        lift = np.maximum((.0010 + .0035 * rng.random((n, 1))) * np.minimum(u[..., 0] * 3 + .1, 1) - d, 0)
        p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        tone = np.clip(.45 + rng.normal(size=n) * .20 + (.5 - noise(root, 50)) * .4, 0, 1)
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .35, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0008, .0013, .0011, .0003])[None], tone)
        if self.bun:
            c0 = np.array([0, -.112, -.040])
            m = 3400
            th, ph = rng.uniform(0, 2 * np.pi, m), rng.uniform(-1.2, 1.2, m)
            t = np.linspace(0, 1.5, 10)[None]
            a = th[:, None] + t * 1.5
            r = .0255 * np.cos(ph)[:, None] * (1 + .08 * np.sin(a * 3 + ph[:, None] * 4)) + rng.uniform(-.0012, .0012, m)[:, None]
            q = c0 + np.stack([np.cos(a) * r * 1.05, np.sin(ph)[:, None] * .0190 + .004 * np.sin(a * 2), np.sin(a) * r], -1)
            locks(hair, q, unit(q - c0), np.full((1, 10), .0015), np.clip(.42 + rng.normal(size=m) * .22, 0, 1))
            carve(c0 - .035, c0 + .035, .002, lambda p: egg(p, c0, (.0245, .0180, .0235)), hair, k=.2, flow=lambda p: 0 * p)

    def grow_stubble(self, hair, count=22_000):
        root = self.scatter(count, (-.080, -.01, -.150), (.080, .12, -.02), lambda p: self.beard(p) * (.45 + .75 * noise(p + 5, 90)))
        out = slope(self.skin, root)
        n = len(root)
        way = unit(out * .75 + np.array([0, .1, -.9]) + rng.normal(size=(n, 3)) * .30)
        u = np.linspace(0, 1, 3)[None, :, None]
        p = root[:, None] - out[:, None] * .0002 + way[:, None] * u * rng.uniform(.0012, .0036, n)[:, None, None]
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .4, np.array([[.00026, .00024, .00008]]), np.clip(.50 + rng.normal(size=n) * .30, 0, 1))

    def grow_full(self, hair):
        """A thick beard, a hand long at the chin, in curling locks."""
        n = 27_000
        root = self.scatter(n, (-.080, -.01, -.150), (.080, .12, -.02), lambda p: self.beard(p) * .85)
        out = slope(self.skin, root)
        n, c = len(root), 7
        lip = np.exp(-(((root[:, 2] + .053) / .008) ** 2)) * (np.abs(root[:, 0]) < .030)
        length = np.where(lip > .4, .0095, np.interp(-root[:, 2], [.02, .05, .08, .105, .13], [.006, .015, .029, .040, .030])) * rng.uniform(.7, 1.1, n)
        u = np.linspace(0, 1, c)[None, :, None]
        clump = np.stack([noise(root * [1, 1, .6] + i * 7, 62) - .5 for i in range(3)], -1)
        down = np.stack([-root[:, 0] * 4, .25 + 0 * lip, -np.ones(n)], -1)
        side = np.sign(root[:, 0])[:, None] * [1, 0, 0]
        way = unit(unit(down) + out * .55 + clump * 1.6 + rng.normal(size=(n, 3)) * .10)
        way = np.where(lip[:, None] > .4, unit(side + out * .35 + np.array([0, 0, -.75]) + rng.normal(size=(n, 3)) * .14), way)
        far = length[:, None, None]
        curl = np.stack([np.sin(u[..., 0] * 7 + clump[:, i:i + 1] * 25 + i * 2) for i in range(3)], -1) * u * far * .085
        p = root[:, None] - out[:, None] * .0003 + way[:, None] * u * far + curl + unit(down)[:, None] * u * u * far * .30 - out[:, None] * u * u * far * .15
        d = self.skin(p.reshape(-1, 3)).reshape(n, c)
        lift = np.maximum((.0014 + .006 * rng.random((n, 1))) * np.minimum(u[..., 0] * 3, 1) - d, 0)
        p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        tone = np.clip(.50 + rng.normal(size=n) * .18 + clump[:, 0] * .9, 0, 1)
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .4, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0006, .0010, .0009, .0002])[None], tone)

    def grow_moustache(self, hair, n, droop=.35):
        x = np.sign(rng.uniform(-1, 1, n)) * rng.beta(1.0, 1.35, n) * .027
        root = settle(self.skin, np.stack([x, np.full(n, .100), -.0505 - .0035 * np.abs(x) / .024 - rng.uniform(0, .0085, n)], -1), 0, 8)
        out = slope(self.skin, root)
        c = 9
        u = np.linspace(0, 1, c)[None, :, None]
        side = np.sign(x)[:, None] * [1, 0, 0]
        far = (self.moustache * rng.uniform(.65, 1.05, n) * np.interp(np.abs(x), [0, .02], [1, .8]))[:, None, None]
        way = unit(side * .95 + np.array([0, .12, -.42]) + out * .34 + rng.normal(size=(n, 3)) * .08)
        p = root[:, None] + way[:, None] * u * far + (np.array([0, -.16, -droop]) + side[:, None] * .1) * u * u * far
        d = self.skin(p.reshape(-1, 3)).reshape(n, c)
        lift = np.maximum((.0016 + .0042 * rng.random((n, 1))) * np.minimum(u[..., 0] * 3 + .2, 1) - d, 0)
        p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .3, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0005, .0009, .0008, .0002])[None], np.clip(.50 + rng.normal(size=n) * .20, 0, 1))

    def eyebrows(self, hair, s):
        thick, n = self.brows
        t = rng.beta(1.05, 1.35, n)
        f = self.frown * (1.15 if s > 0 else .85)
        up = (.0016 if s * self.tilted > 0 else 0) - .0006
        line = spline([(.0098 - .0010 * f, .100, .0172 - .0024 * f + up * .3), (.0200, .100, .0200 - .0026 * f + up), (.0340, .092, .0236 - .0010 * f + up), (.0460, .079, .0206 + up * .6), (.0535, .070, .0145)], 200)
        c = line[(t * 199).astype(int)] + np.array([0, 0, 1.]) * (rng.normal(size=n) * .0021 * thick * (1.25 - .85 * t))[:, None]
        root = settle(self.skin, c * [s, 1, 1], -.0002, 6)
        out = slope(self.skin, root)
        way = unit(np.stack([s * (.45 + .9 * t), 0 * t, .62 - 1.15 * t], -1) + rng.normal(size=(n, 3)) * (.20 + .10 * self.age))
        way = unit(way - out * (way * out).sum(-1, keepdims=True) + out * (.20 + .12 * self.age))
        u = np.linspace(0, 1, 5)[None, :, None]
        length = rng.uniform(.0055, .0100, n)[:, None, None] * (.8 + .2 * thick)
        p = root[:, None] + way[:, None] * u * length - out[:, None] * u * u * length * .20
        strands(hair, p, np.linspace(.00019, .00004, 5)[None], np.clip(.42 + rng.normal(size=n) * .24, 0, 1))

    def eyeball(self, eyes, skin, hair, s):
        at = self.eye * [s, 1, 1]
        gaze = unit(np.array([-.05 - s * .03, 1, -.015]))
        th, ph = np.meshgrid(np.linspace(0, np.pi, 56), np.linspace(0, 2 * np.pi, 56, False), indexing="ij")
        a = unit(np.cross(gaze, [0, 0, 1.]))
        b = np.cross(a, gaze)
        d = gaze * np.cos(th)[..., None] + (a * np.cos(ph)[..., None] + b * np.sin(ph)[..., None]) * np.sin(th)[..., None]
        r = BALL + .0009 * np.clip(1 - (th / .50) ** 2, 0, 1)
        i, j = np.arange(55)[:, None] * 56, np.arange(56)[None]
        f = np.stack([i + j, i + 56 + j, i + 56 + (j + 1) % 56, i + (j + 1) % 56], -1).reshape(-1, 4)
        eyes.add((at + d * r[..., None]).reshape(-1, 3), f, np.stack([np.cos(ph), np.sin(ph), d[..., 2]], -1).reshape(-1, 3), th.reshape(-1))
        carve(at - .02, at + .02, .0008, lambda p: egg(p, (s * .0178, .0760, -.0004), (.0020, .0028, .0015)), skin, flow=lambda p: np.broadcast_to([.9, 0, 0], p.shape))
        for upper, count in ((True, 54), (False, 22)):
            t = np.linspace(-.85, .95, count) + rng.normal(size=count) * .02
            x, z = self.eye[0] + t * .0150, self.eye[2] + self.lids(t)[0 if upper else 1]
            y = self.eye[1] + np.sqrt(np.clip(.0139 ** 2 - (x - self.eye[0]) ** 2 * .70 - (z - self.eye[2]) ** 2, 0, 1))
            way = np.stack([t * .55, 1 + 0 * t, np.full(count, -.10 if upper else -.45)], -1) + rng.normal(size=(count, 3)) * .14
            u = np.linspace(0, 1, 5)[None, :, None]
            length = (.0050 if upper else .0024) * (.6 + .4 * rng.random(count))[:, None, None]
            line = np.stack([x, y, z], -1)[:, None] + unit(way)[:, None] * u * length + np.array([0, 0, .42 if upper else -.2]) * u * u * length
            strands(hair, line * [s, 1, 1], np.linspace(.00012, .00003, 5)[None], np.full(count, .10))

    def build(self, skin, eyes, hair, cover=None, voxel=.00125):
        box, middle = np.array([.105, .150, .200]), np.array([0, 0, -.070])
        carve(middle - box, middle + box, voxel, lambda p: smax(smax(self.skin(p), -.178 - p[..., 2], .004), p[..., 2] - .074, .004), skin, flow=self.tint, k=self.worn)
        for s in (-1, 1):
            if s != self.patch:
                self.eyeball(eyes, skin, hair, s)
            self.eyebrows(hair, s)
        self.grow_hair(hair)
        if self.kind == "stubble":
            self.grow_stubble(hair)
        if self.kind == "full":
            self.grow_full(hair)
        if self.kind and self.moustache > .015:
            self.grow_moustache(hair, 2400 if self.kind == "stubble" else 1500, .35 if self.kind == "full" else .75)
        if self.patch:
            self.eye_patch(cover)

    def eye_patch(self, leather):
        s = self.patch
        a, r = np.linspace(0, 2 * np.pi, 80, False), np.linspace(.02, 1, 16)[:, None]
        x = s * (.0318 + np.cos(a)[None] * .0205 * r)
        z = .0030 + np.sin(a)[None] * r * np.where(np.sin(a) > 0, .0150, .0215)[None]
        p = np.stack([x, np.full(x.shape, .125), z], -1)
        for _ in range(30):
            p[..., 1] -= np.clip(self.skin(p) - .0022, -.004, .01) * .7
        p[..., 1] = np.maximum(p[..., 1], .0800 + .006 * (1 - r) ** .5 - ((np.abs(x) - .0318) / .0205) ** 2 * .0075)
        y = p[..., 1].copy()  # It is stiff: what is below it doesn't show, except at its rim.
        flat = y.copy()
        for _ in range(60):
            flat = (flat + np.roll(flat, 1, 1) + np.roll(flat, -1, 1)) / 3
            flat[1:-1] = flat[1:-1] * .5 + (flat[:-2] + flat[2:]) * .25
            flat[0] = flat[1].mean()
        high = max((y - flat)[r[:, 0] < .85].max(), 0) + .0012
        p[..., 1] = y * r ** 6 + (flat + high * (1 - r ** 4)) * (1 - r ** 6)
        out = np.broadcast_to(unit(np.array([s * .35, 1, 0])), p.shape)
        sheet(leather, p, out, .0022, True)
        edge = p[-1] + out[-1] * .0010
        leather.tube(np.vstack([edge, edge[:1]]), [.0012, .0012], sides=7, step=.002, ridge=.05, k=1.)
        for path in ([(s * .048, .090, .0130), (s * .066, .060, .0230), (s * .082, .020, .0330), (s * .086, -.010, .0400)], [(s * .017, .115, .0145), (s * .002, .112, .0285), (-s * .022, .108, .0400), (-s * .036, .096, .0480)]):
            line = settle(self.skin, spline(path, 60), .0016, 9)
            ribbon(leather, line, slope(self.skin, line), .0058, .0018, 1.)

