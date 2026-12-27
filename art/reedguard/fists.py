"""Old soldiers' hands round a pole and a loop of cord, in the space of `stance.Hand`. The
fingers are laid round what they hold by the Bridgeward's `hands.py`; here are thicker joints,
veins, folds and scars."""

import numpy as np

import stance as S
from hands import Fist, wrap
from kit import carve, egg, noise, rod, smax, smin, spline, unit
from stance import at

# Along the grip, where the knuckle is, how long the three bones are, and how thick.
FINGERS = [
    (.0310, (.0215, .0315), (.0450, .0270, .0225), .0099),
    (.0098, (.0250, .0330), (.0490, .0305, .0240), .0102),
    (-.0116, (.0225, .0320), (.0460, .0290, .0235), .0097),
    (-.0318, (.0150, .0295), (.0360, .0215, .0205), .0085),
]


class Grip(Fist):
    def __init__(self, side):
        self.side, self.r = side, S.GRIP_R[side]
        self.more = S.HANDS[side].more
        self.bones = []
        lean = .016 if side == 1 else .005  # The fingers lie a little across a pole.
        for i, (a, knuckle, bones, thick) in enumerate(FINGERS):
            line = wrap((knuckle[0], knuckle[1] + self.more), bones, self.r + thick * .88)
            self.bones.append((np.c_[line, a + np.linspace(0, lean, 4) - .0012 * i], thick))
        low = -(self.r + .0190)
        self.thumb = np.array([(-.0560, .0050 + self.more, .0250), (-.0365, -.0170 + self.more * .4, .0440), (-.0090, low - .0050, .0480), (.0185, low - .0075, .0410)])
        fore = S.FORE[side] @ S.HANDS[side].frame.T
        self.lean = fore[2] / max(fore[0], .3)
        # Veins on the back, from the wrist to between the knuckles.
        m = self.more
        self.veins = [spline(np.array(p) + [0, m, 0], 14) for p in (
            [(-.075, .0290, .010), (-.050, .0325, .015), (-.022, .0362, .0195), (.004, .0368, .0205)],
            [(-.040, .0338, .0165), (-.024, .0362, .006), (-.004, .0378, -.0006)],
            [(-.070, .0285, -.012), (-.045, .0318, -.0135), (-.018, .0346, -.0195), (.002, .0342, -.0215)])]

    def __call__(self, q):
        held = np.hypot(q[..., 0], q[..., 1])
        s = self.straight(q)
        w = s - [0, self.more, 0]
        d = None
        for a, b, ra, rb in [((-.074, .0185, .013), (.0165, .0262, .0295), .0120, .0100), ((-.074, .0200, .004), (.0195, .0275, .0098), .0130, .0104),
                             ((-.074, .0190, -.007), (.0170, .0265, -.0112), .0130, .0100), ((-.072, .0165, -.016), (.0100, .0242, -.0298), .0124, .0092)]:
            one = rod(w, a, b, ra, rb)
            d = one if d is None else smin(d, one, .009)
        d = smin(d, egg(w, (-.046, .0050, -.0175), (.031, .0130, .0155)), .012)  # The heel of the hand.
        d = smin(d, egg(w, (-.047, .0000, .0220), (.027, .0150, .0150)), .012)  # The ball of the thumb.
        for points, thick in self.bones:
            one = None
            for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
                t = thick * (1, .93, .85)[i]
                piece = rod(q, a, b, t * .97, t * (.90 if i < 2 else .78))
                piece = smin(piece, egg(q, a, (t * 1.03, t * 1.03, t * 1.00)), .004)  # Joints, thick from work.
                middle = (a + b) / 2
                piece = smin(piece, egg(q, middle - unit(at(*middle[:2], 0)) * t * .10, (t * 1.04, t * 1.04, t * 1.10)), .006)
                one = piece if one is None else smin(one, piece, .0020)
            for i in (1, 2):
                c = points[i]
                out, way = unit(at(*c[:2], 0)), unit(at(*(points[i + 1] - points[i - 1])[:2], 0))
                for shift in (-.0034, -.0016, .0002, .0020):
                    one = one + .0008 * np.exp(-(((q - c) @ way - shift + .0006 * np.sin((q[..., 2] - c[2]) * 500)) / .00065) ** 2) * np.clip(((q - c) @ out) / .006, 0, 1)
            d = smin(d, one, .0034)
            d = smin(d, egg(q, points[0] + at(-.001, .0034, 0), (thick * 1.05, thick * .86, thick * .90)), .0045)  # Knuckles.
        t = self.thumb
        one = smin(rod(q, t[0], t[1], .0152, .0118), rod(q, t[1], t[2], .0112, .0102), .004)
        one = smin(one, rod(q, t[2], t[3], .0106, .0084), .003)
        one = smin(one, egg(q, t[2], (.0117, .0117, .0114)), .003)
        way = unit(t[2] - t[1])
        for shift in (-.0024, 0., .0024):
            one = one + .0006 * np.exp(-(((q - t[2]) @ way - shift) / .0007) ** 2) * (q[..., 1] < t[2][1])
        d = smin(d, one, .0050)
        for points, _ in self.bones:  # Tendons.
            d = smin(d, rod(s, (-.044, .0318 + self.more, points[0, 2] * .55 + .001), points[0] + (-.004, .0066, 0), .0012, .0024), .0060)
        for line in self.veins:
            vein = None
            for a, b in zip(line[:-1:2], line[2::2]):
                one = rod(s, a, b, .0012, .0012)
                vein = one if vein is None else np.minimum(vein, one)
            d = smin(d, vein, .0050)
        return smax(d, -(held - self.r - .0004), .0012)


FISTS = {s: Grip(s) for s in S.SIDES}


def skin(p, side):
    q = S.HANDS[side].local(p)
    d = smin(S.forearm(p, side), FISTS[side](q), .016)
    folds = np.exp(-((q[..., 0] + .070) / .012) ** 2) * np.sin(q[..., 0] * 1500 + 3 * noise(p, 60)) * .00035
    return d + folds + (noise(p, 60) - .5) * .0012 + (noise(p, 170) - .5) * .0005 + (noise(p, 420) - .5) * .00022


def tint(p, side):
    q = S.HANDS[side].local(p)
    return np.stack([FISTS[side].red(q) * (.45 + .5 * noise(p, 60)), .15 * np.clip((-.055 - q[..., 0]) * 20, 0, 1), FISTS[side].nails(q)], -1)


def creases(p, side):
    """Dirt stays between the fingers, and in the folds of the joints."""
    q = S.HANDS[side].local(p)
    worn = 0 * q[..., 0]
    for points, thick in FISTS[side].bones:
        for c in points[1:3]:
            worn = np.maximum(worn, .55 * np.exp(-(np.linalg.norm(q - c, axis=-1) / (thick * 1.1)) ** 4) * (noise(p, 300) > .45))
        worn = np.maximum(worn, .8 * np.exp(-(np.linalg.norm(q - points[3], axis=-1) / (thick * .95)) ** 6) * (1 - np.minimum(FISTS[side].nails(q) * 1.3, 1)) * .6)
    return worn


def build(parts, voxel=.00130):
    """The hand, and as much of the forearm as may show in the bracer."""
    for s, part in parts.items():
        up = S.WRIST[s] - S.FORE[s] * .075
        points = np.array([up, S.GRIP[s], S.WRIST[s]])
        carve(points.min(0) - .078, points.max(0) + .078, voxel, lambda p: smax(skin(p, s), (up - p) @ S.FORE[s], .004), part, flow=lambda p: tint(p, s), k=lambda p: creases(p, s))
