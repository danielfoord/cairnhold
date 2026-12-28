"""Faces of the Weirbow: river folk of all ages. A face is made as the Bridgeward's `faces.py` and the
Reedguard's `heads.py` do it, from other numbers; the hair is new, as it has to come out of a hood.

In metres, in the head's own space: the eyes are at height 0, and the face looks along +Y.
"""

import numpy as np

import faces
import heads
from faces import locks
from kit import noise, rng, slope, unit
from shapes import ramp

LOOKS = {
    # A fowler in his forties, long-faced, with a short beard going grey.
    "A": dict(jaw=-.0010, cheek=.0030, hollow=.0022, brow=.0020, age=.80, chin=.0022, seed=71, beard="short", moustache=.014, rouge=.50,
              nose=dict(bridge=.0030, tip=.0012, long=.0030, wide=.98, hump=.0022, bent=-.0008), lips=(.80, .95, .0258),
              eyes=dict(open=.0036, low=.0040, tilt=.0002), brows=(1.10, 480), frown=.45, squint=.55, mouth=.0004, uneven=.95, hair=.036, scars=[]),
    # A woman of about twenty-five.
    "B": dict(jaw=-.0040, cheek=.0026, hollow=-.0030, brow=-.0036, age=.02, chin=-.0050, seed=83, beard=None, neck=.84, slim=.055, rouge=1.,
              nose=dict(bridge=-.0026, tip=-.0004, long=-.0040, wide=.92, hump=-.0010, bent=0.), lips=(1.95, 1.90, .0238),
              eyes=dict(open=.0056, low=.0050, tilt=.0016), brows=(.70, 420), frown=.10, squint=.10, mouth=.0003, uneven=.35, hair=.110, scars=[]),
    # A boy of seventeen, dark, all eyes and cheekbones.
    "C": dict(jaw=-.0030, cheek=.0032, hollow=.0002, brow=-.0010, age=.02, chin=-.0020, seed=97, beard=None, neck=.88, slim=.030, rouge=.7,
              nose=dict(bridge=-.0020, tip=.0014, long=-.0014, wide=1.20, hump=-.0004, bent=.0006), lips=(1.70, 1.70, .0262),
              eyes=dict(open=.0054, low=.0048, tilt=.0008), brows=(.95, 460), frown=.05, squint=.05, mouth=-.0003, uneven=.45, hair=.045, curl=1., scars=[]),
    # An eel catcher of nearly seventy, broad, with white whiskers and a shaven chin.
    "D": dict(jaw=.0042, cheek=.0036, hollow=-.0006, brow=.0034, age=1.55, chin=.0012, seed=109, beard="whiskers", moustache=.012, rouge=.75,
              nose=dict(bridge=-.0004, tip=.0036, long=.0020, wide=1.24, hump=.0010, bent=.0014), lips=(.70, .85, .0270),
              eyes=dict(open=.0028, low=.0036, tilt=-.0010), brows=(1.55, 620), frown=.30, squint=.85, mouth=.0008, uneven=1.25, hair=.055, scars=[]),
}


class Fowler(heads.Veteran):
    def __init__(self, curl=0., **more):
        self.curl = curl
        super().__init__(**more)

    def beard(self, p):
        thick = super().beard(p)
        if self.kind == "whiskers":  # Down the cheeks, and not on the chin or the lip.
            a = faces.degrees(p)
            thick = np.maximum(thick * ramp(a, 26, 42), .22 * thick)
        return thick

    def hairline(self, p):
        """All of the head, down to the brow and round the ears. The hood hides most of it."""
        a = faces.degrees(p)
        low = np.interp(a, [0, 25, 45, 60, 72, 82, 95, 120, 180], [.066, .064, .056, .044, .010, -.024, -.020, -.030, -.060])
        return ramp(p[..., 2] + (noise(p + self.seed, 70) - .5) * .008 - low, -.004, .008)

    def grow_hair(self, hair):
        """Locks that fall from under the edge of the hood, on both sides of the face."""
        n = 11_000
        root = self.scatter(n, (-.085, .000, -.030), (.085, .105, .078), lambda p: self.hairline(p) * ramp(-faces.degrees(p), -104, -92))
        out = slope(self.skin, root)
        n, c = len(root), 12
        side = np.sign(root[:, 0] + .008)[:, None] * [1., 0, 0]
        clump = np.stack([noise(root * [1, 1, .5] + i * 7, 62) - .5 for i in range(3)], -1)
        down = unit(side * np.interp(np.abs(root[:, 0]), [0, .05, .08], [1.5, .55, .05])[:, None] + np.array([0, -.35, -1.]))
        way = unit(down + clump * .55 + rng.normal(size=(n, 3)) * .05)
        way = unit(way - out * np.minimum((way * out).sum(-1, keepdims=True), 0) + out * .12)
        u = np.linspace(0, 1, c)[None, :, None]
        far = (self.hair_long * rng.uniform(.55, 1.05, n))[:, None, None]
        turn = u[..., 0] * (5 + 9 * self.curl) + clump[:, :1] * 20
        bend = np.stack([np.sin(turn), np.cos(turn * .9), .3 * np.sin(turn * 1.3 + 1)], -1) * far * u * (.045 + .13 * self.curl)
        p = root[:, None] + way[:, None] * u * far + bend + np.array([0, -.04, -.55]) * u * u * far * (1 - .5 * self.curl)
        for _ in range(3):
            d = self.skin(p.reshape(-1, 3)).reshape(n, c)
            lift = np.maximum((.0016 + .0065 * rng.random((n, 1))) * np.minimum(u[..., 0] * 3 + .1, 1) - d, 0)
            p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        for _ in range(4):  # The hood presses it down.
            q = p.reshape(-1, 3)
            edge = np.interp(q[:, 2], [-.084, -.010, .056, .076, .100], [.029, .036, .066, .086, .096]) - .10 * np.maximum(.06 - np.abs(q[:, 0]), 0)
            room = .0032 + .030 * ramp(q[:, 1] - edge, .000, .030)
            over = np.maximum(self.skin(q) - room, 0)
            p = (q - slope(self.skin, q) * over[:, None]).reshape(p.shape)
        tone = np.clip(.45 + rng.normal(size=n) * .16 + (.5 - noise(root, 50)) * .5, 0, 1)
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .35, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0007, .0012, .0010, .0002])[None], tone)

    def build(self, skin, eyes, hair, voxel=.0013):
        kind = self.kind
        super().build(skin, eyes, hair, None, voxel)
        if kind == "short":
            self.grow_beard(hair)
        if kind == "whiskers":
            self.grow_whiskers(hair)
            self.grow_stubble(hair, 7000)

    def grow_whiskers(self, hair):
        n = 15_000
        root = self.scatter(n, (-.085, -.01, -.120), (.085, .10, .0), lambda p: self.beard(p) * ramp(faces.degrees(p), 30, 46))
        out = slope(self.skin, root)
        n, c = len(root), 7
        clump = np.stack([noise(root * [1, 1, .6] + i * 7, 60) - .5 for i in range(3)], -1)
        down = unit(np.stack([np.sign(root[:, 0]) * .45, np.full(n, -.10), np.full(n, -1.)], -1))
        way = unit(down + out * .75 + clump * 1.3 + rng.normal(size=(n, 3)) * .12)
        u = np.linspace(0, 1, c)[None, :, None]
        far = (np.interp(-root[:, 2], [.0, .03, .07, .10], [.012, .022, .030, .024]) * rng.uniform(.6, 1.1, n))[:, None, None]
        curl = np.stack([np.sin(u[..., 0] * 7 + clump[:, i:i + 1] * 25 + i * 2) for i in range(3)], -1) * u * far * .10
        p = root[:, None] + way[:, None] * u * far + curl + down[:, None] * u * u * far * .35
        d = self.skin(p.reshape(-1, 3)).reshape(n, c)
        lift = np.maximum((.0014 + .006 * rng.random((n, 1))) * np.minimum(u[..., 0] * 3, 1) - d, 0)
        p = p + slope(self.skin, p.reshape(-1, 3)).reshape(n, c, 3) * lift[..., None]
        locks(hair, p, out[:, None] + rng.normal(size=(n, 1, 3)) * .4, np.interp(u[0, :, 0], [0, .3, .8, 1], [.0006, .0010, .0009, .0002])[None], np.clip(.55 + rng.normal(size=n) * .18 + clump[:, 0] * .8, 0, 1))
