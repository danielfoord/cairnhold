"""Bare hands round a grip, in the space of `stance.Hand`. The method is the Fordwright's:
fingers are straight bones that go round a circle, and touch it."""

import numpy as np

import stance as S
from kit import carve, egg, noise, rod, smax, smin, unit
from stance import at

# Along the grip, where the knuckle is, how long the three bones are, and how thick.
FINGERS = [
    (.0305, (.0215, .0315), (.0440, .0265, .0225), .0096),
    (.0095, (.0250, .0330), (.0480, .0300, .0240), .0099),
    (-.0115, (.0225, .0320), (.0450, .0285, .0235), .0094),
    (-.0310, (.0150, .0295), (.0355, .0215, .0205), .0082),
]


def wrap(start, lengths, r):
    """Straight pieces that go round a circle, each one touching it."""
    points = [np.array(start, float)]
    for long in lengths:
        p = points[-1]
        far = max(np.linalg.norm(p), r * 1.0001)
        out = np.arctan2(-p[1], -p[0]) + np.arcsin(min(r / far, 1))
        points.append(p + long * at(np.cos(out), np.sin(out)))
    return np.array(points)


class Fist:
    def __init__(self, side):
        self.side, self.r = side, S.GRIP_R[side]
        self.bones = []
        for a, knuckle, bones, thick in FINGERS:
            line = wrap(knuckle, bones, self.r + thick * .88)
            self.bones.append((np.c_[line, a + np.linspace(0, .007, 4)], thick))
        # It comes down behind the grip, and lies across the first two fingers.
        low = -(self.r + .0190)
        self.thumb = np.array([(-.0560, .0050, .0250), (-.0345, -.0170, .0425), (-.0075, low - .0060, .0430), (.0185, low - .0090, .0310)])
        # In the palm's space, where the forearm comes in: the wrist is bent sideways.
        fore = S.FORE[side] @ S.HANDS[side].frame.T
        self.lean = fore[2] / max(fore[0], .3)

    def straight(self, q):
        """Undoes the bend at the wrist."""
        back = np.clip(-q[..., 0] - .030, 0, .09)
        return q + np.stack([0 * back, 0 * back, self.lean * back * .75], -1)

    def __call__(self, q):
        held = np.hypot(q[..., 0], q[..., 1])
        s = self.straight(q)
        d = None
        for a, b, ra, rb in [((-.072, .0185, .013), (.0165, .0265, .0290), .0118, .0098), ((-.072, .0200, .004), (.0195, .0278, .0095), .0128, .0102),
                             ((-.072, .0190, -.007), (.0170, .0268, -.0110), .0128, .0098), ((-.070, .0165, -.016), (.0100, .0245, -.0290), .0122, .0090)]:
            one = rod(s, a, b, ra, rb)
            d = one if d is None else smin(d, one, .010)
        d = smin(d, egg(s, (-.046, .0050, -.0170), (.030, .0125, .0150)), .012)  # The heel of the hand.
        d = smin(d, egg(s, (-.047, .0005, .0215), (.026, .0145, .0145)), .012)  # The ball of the thumb.
        for points, thick in self.bones:
            one = None
            for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
                w = thick * (1, .94, .87)[i]
                piece = rod(q, a, b, w, w * (.93 if i < 2 else .80))
                piece = smin(piece, egg(q, a, (w * 1.05, w * 1.05, w * 1.06)), .003)
                middle = (a + b) / 2
                piece = smin(piece, egg(q, middle - unit(at(*middle[:2], 0)) * w * .18, (w * 1.02,) * 3), .004)  # Pads.
                one = piece if one is None else smin(one, piece, .0022)
            for i in (1, 2):  # Creases over the joints.
                c = points[i]
                out, way = unit(at(*c[:2], 0)), unit(at(*(points[i + 1] - points[i - 1])[:2], 0))
                for shift in (-.0024, 0., .0024):
                    one = one + .0007 * np.exp(-(((q - c) @ way - shift) / .0008) ** 2) * np.clip(((q - c) @ out) / .006, 0, 1)
            d = smin(d, one, .0040)
            d = smin(d, egg(q, points[0] + at(-.001, .0030, 0), (thick * 1.02, thick * .80, thick * .92)), .005)  # Knuckles.
        t = self.thumb
        one = smin(rod(q, t[0], t[1], .0150, .0116), rod(q, t[1], t[2], .0110, .0100), .004)
        one = smin(one, rod(q, t[2], t[3], .0104, .0084), .003)
        one = smin(one, egg(q, t[2], (.0113, .0113, .0110)), .003)
        d = smin(d, one, .0050)
        for points, _ in self.bones:  # Tendons on the back.
            d = smin(d, rod(s, (-.060, .0305, points[0, 2] * .35 + .001), points[0] + (-.004, .0065, 0), .0015, .0023), .005)
        return smax(d, -(held - self.r - .0004), .0012)

    def nails(self, q):
        """How much of a nail a point is."""
        on = np.zeros(q.shape[:-1])
        tips = [(p[-1], p[-2], w, unit(at(*p[-1][:2], 0))) for p, w in self.bones]
        tips.append((self.thumb[3], self.thumb[2], .0108, at(.1, -1, .25)))
        for tip, before, thick, out in tips:
            way = unit(tip - before)
            out = unit(out - way * (out @ way))
            side = np.cross(way, out)
            r = q - tip + way * .0015
            x, y, h = (r @ way) / .0062, (r @ side) / (thick * .62), (r @ out) / thick
            on = np.maximum(on, np.clip((1 - x ** 4 - y ** 4) * 4, 0, 1) * np.clip((h - .30) * 8, 0, 1) * np.clip((1.25 - h) * 8, 0, 1))
        return on

    def red(self, q):
        """How red the skin is, on the joints."""
        red = np.zeros(q.shape[:-1])
        for points, thick in self.bones:
            for i, c in enumerate(points[:3]):
                red = np.maximum(red, (.65, .55, .45)[i] * np.exp(-(np.linalg.norm(q - c, axis=-1) / (thick * 1.35)) ** 4))
        return red


FISTS = {s: Fist(s) for s in S.SIDES}


def skin(p, side):
    q = S.HANDS[side].local(p)
    d = smin(S.forearm(p, side), FISTS[side](q), .016)
    return d + (noise(p, 60) - .5) * .0011 + (noise(p, 170) - .5) * .0004


def tint(p, side):
    q = S.HANDS[side].local(p)
    return np.stack([FISTS[side].red(q), .15 * np.clip((-.055 - q[..., 0]) * 20, 0, 1), FISTS[side].nails(q)], -1)


def build(parts, voxel=.0012):
    """The hand, and as much of the forearm as may show in the sleeve."""
    for s, part in parts.items():
        up = S.WRIST[s] - S.FORE[s] * .085
        points = np.array([up, S.GRIP[s], S.WRIST[s]])
        carve(points.min(0) - .075, points.max(0) + .075, voxel, lambda p: smax(skin(p, s), (up - p) @ S.FORE[s], .004), part, flow=lambda p: tint(p, s))
