"""Hands that shoot: one round the grip of the bow, and one with three fingers on the string. The
arm that draws is bare, so it comes with its hand.

In the space of `stance.Hand`: from the wrist, `u` to the knuckles, `v` out of the back of the
hand, and `a` to the side of the thumb. Fingers round a grip are laid as the Bridgeward's are. Each
piece of a finger is flatter than it is wide, thins out to its tip, and has its joints and pads.
"""

import numpy as np

import stance as S
from kit import carve, egg, noise, rod, smax, smin, spline, unit
from shapes import ramp, ribbon
from stance import at

# Where each knuckle is, how long the three bones are, and how thick the finger is at its root.
FINGERS = [((.1000, .0108, .0290), (.0450, .0265, .0215), .0097), ((.1045, .0128, .0072), (.0490, .0300, .0230), .0100),
           ((.1000, .0108, -.0142), (.0455, .0285, .0225), .0095), ((.0900, .0062, -.0338), (.0355, .0205, .0195), .0083)]
PALM = [((.008, .0000, .0130), (.0985, .0074, .0284), .0118, .0102), ((.008, .0015, .0045), (.1030, .0092, .0074), .0128, .0104),
        ((.008, .0005, -.0065), (.0985, .0076, -.0138), .0126, .0100), ((.010, -.0020, -.0150), (.0890, .0034, -.0326), .0118, .0090)]
THIN = (1., .88, .79, .66)  # At the three joints, and at the tip.


def wrap(start, lengths, r):
    """Straight pieces that go round a circle, each one touching it."""
    points = [np.array(start, float)]
    for long in lengths:
        p = points[-1]
        far = max(np.linalg.norm(p), r * 1.0001)
        out = np.arctan2(-p[1], -p[0]) + np.arcsin(min(r / far, 1))
        points.append(p + long * np.array([np.cos(out), np.sin(out)]))
    return np.array(points)


def curled(knuckle, bones, angles, lean=0.):
    """A finger whose joints are bent by so many degrees each."""
    p, turn = [np.array(knuckle, float)], 0
    for long, angle in zip(bones, angles):
        turn += np.radians(angle)
        p.append(p[-1] + long * unit(at(np.cos(turn), -np.sin(turn), np.sin(np.radians(lean)))))
    return np.array(p)


def grown(hold, r):
    """The joints of the four fingers and the thumb."""
    if hold in ("bow", "arrow"):
        c, fingers = S.HELD[hold], []
        for i, (k, bones, thick) in enumerate(FINGERS):
            line = wrap((k[0] - c[0], k[1] - c[1]), bones, r + thick * .86)
            fingers.append(np.c_[line + c[:2], k[2] + np.linspace(0, .010, 4) - .0012 * i])
        low = c[1] - r
        thumb = np.array([(.0270, -.0150, .0250), (.0465, -.0290, .0440), (.0720, low - .0060, .0475), (.0985, low - .0085, .0400)])
        return fingers, thumb
    if hold == "string":
        spread = (.0052, -.0032, -.0040, -.004)
        fingers = [curled(np.array(k) + at(0, 0, d), bones, angles) for (k, bones, _), angles, d in zip(FINGERS, ((12, 74, 58), (10, 76, 58), (14, 74, 58), (48, 78, 50)), spread)]
        for f, (k, _, _), d in zip(fingers, FINGERS, spread):
            f[0] = k
        # The knuckles aren't level, but the string is straight: every finger reaches for it.
        for f in fingers[:3]:
            shift = np.array([S.HOOK[0] + .0144 - f[2, 0] * .5 - f[1, 0] * .5, 0, 0])
            f[1:] += shift
        return fingers, np.array([(.0290, -.0120, .0250), (.0520, -.0260, .0345), (.0800, -.0370, .0255), (.0985, -.0400, .0110)])
    if hold == "loose":
        fingers = [curled(k, bones, angles, lean) for (k, bones, _), angles, lean in zip(FINGERS, ((22, 34, 20), (28, 38, 22), (33, 42, 24), (38, 44, 26)), (5, 1, -2, -6))]
        return fingers, np.array([(.0270, -.0120, .0260), (.0510, -.0230, .0420), (.0800, -.0320, .0430), (.1040, -.0380, .0380)])
    raise KeyError(hold)


def piece(p, a, b, out, ra, rb, wide=1.08, flat=.95):
    """One bone with flesh round it, in its own frame: along, across and out."""
    way = unit(b - a)
    out = unit(out - way * (out @ way))
    m = np.stack([way, np.cross(out, way), out], 1)
    q, long = (p - a) @ m, np.linalg.norm(b - a)
    return rod(q, (0, 0, 0), (long, 0, 0), ra, rb, (1, wide, flat)), q, long


class Grasp:
    def __init__(self, side, hold):
        self.side, self.hold = side, hold
        self.fingers, self.thumb = grown(hold, S.GRIP_R if hold == "bow" else .0065)
        self.outs = []
        for f in self.fingers:  # Which way the back of each bone looks.
            ways = unit(np.diff(f, axis=0))
            self.outs.append(unit(np.stack([-ways[:, 1], ways[:, 0], 0 * ways[:, 0]], -1)))
            if self.outs[-1][0] @ at(0, 1, 0) < 0:
                self.outs[-1] = -self.outs[-1]
        w = unit(np.diff(self.thumb, axis=0))
        face = {"bow": at(.1, -1., .5), "arrow": at(.1, -1., .5), "string": at(.3, -.5, .9), "loose": at(.2, -.3, 1.)}[hold]
        self.thumb_out = unit(face - w * (w @ face)[:, None])
        fore = S.FORE[side] @ S.HANDS[side].frame.T
        self.lean, self.nod = fore[2] / max(fore[0], .3), fore[1] / max(fore[0], .3)
        self.veins = [spline(p, 14) for p in ([(.012, .0105, .011), (.036, .0150, .016), (.062, .0178, .0190), (.088, .0178, .0195)],
                                              [(.044, .0162, .0165), (.060, .0186, .0070), (.082, .0202, -.0010)],
                                              [(.014, .0100, -.011), (.038, .0136, -.0135), (.066, .0162, -.0200), (.084, .0148, -.0230)])]

    def straight(self, q):
        """Undoes the bend at the wrist, so that the palm runs into the forearm."""
        back = np.clip(.050 - q[..., 0], 0, .09)
        return q + np.stack([0 * back, self.nod * back * .5, self.lean * back * .7], -1)

    def __call__(self, q):
        s = self.straight(q)
        d = None
        for a, b, ra, rb in PALM:
            one = rod(s, a, b, ra, rb)
            d = one if d is None else smin(d, one, .009)
        d = smin(d, egg(s, (.040, -.0130, -.0180), (.034, .0130, .0155)), .012)  # The heel of the hand.
        d = smin(d, egg(s, (.040, -.0150, .0185), (.029, .0150, .0155)), .012)  # The ball of the thumb.
        for f, out, (_, _, thick) in zip(self.fingers, self.outs, FINGERS):
            one = None
            for i in range(3):
                ra, rb = thick * THIN[i], thick * THIN[i + 1]
                bone, r, long = piece(q, f[i], f[i + 1], out[i], ra * .93, rb * (.96 if i < 2 else .92))
                bone = smin(bone, egg(r, (0, 0, .0004), (ra * 1.02, ra * 1.13, ra * 1.03)), .0035)  # Joints are wider.
                pad = egg(r, (long * (.52 if i < 2 else .56), 0, -ra * .20), (long * .40, ra * .98, ra * .92))
                bone = smin(bone, pad, .004)
                if i:  # Folds in the skin over the joint, and one below it.
                    for shift, deep in ((-.0036, .8), (-.0014, 1.), (.0008, 1.), (.0028, .7)):
                        bone = bone + .00075 * deep * np.exp(-((r[..., 0] - shift - .0005 * np.sin(r[..., 1] * 900)) / .00055) ** 2) * ramp(r[..., 2], .10 * ra, .7 * ra)
                    bone = bone + .0010 * np.exp(-((r[..., 0] - .0010) / .0007) ** 2) * ramp(-r[..., 2], 0, .7 * ra)
                if i == 2:  # The nail, in its bed.
                    x, y = (r[..., 0] - long * .66) / (long * .34), r[..., 1] / (ra * .80)
                    on = np.clip((1 - np.abs(x) ** 4 - y ** 4) * 5, 0, 1) * ramp(r[..., 2], .2 * ra, .5 * ra)
                    rim = np.exp(-((np.abs(x) ** 4 + y ** 4 - 1.15) / .30) ** 2) * ramp(r[..., 2], .2 * ra, .5 * ra)
                    bone = bone - .00045 * on + .00040 * rim
                one = bone if one is None else smin(one, bone, .0022)
            d = smin(d, one, .0034)
            d = smin(d, egg(q, f[0] + at(-.0015, .0030, 0), (thick * 1.10, thick * .84, thick * .92)), .0045)  # Knuckles.
        t, one = self.thumb, None
        for i, (ra, rb) in enumerate(((.0148, .0112), (.0108, .0098), (.0103, .0076))):
            bone, r, long = piece(q, t[i], t[i + 1], self.thumb_out[i], ra * .96, rb * .96, 1.06 if i < 2 else 1.14)
            if i:
                bone = smin(bone, egg(r, (0, 0, 0), (ra * 1.04, ra * 1.12, ra * 1.04)), .003)
                for shift in (-.0024, 0., .0024):
                    bone = bone + .0007 * np.exp(-((r[..., 0] - shift) / .0006) ** 2) * ramp(r[..., 2], .1 * ra, .7 * ra)
            if i == 2:
                bone = smin(bone, egg(r, (long * .55, 0, -ra * .22), (long * .46, ra * 1.02, ra * .84)), .004)
                x, y = (r[..., 0] - long * .70) / (long * .36), r[..., 1] / (ra * .84)
                on = np.clip((1 - np.abs(x) ** 4 - y ** 4) * 5, 0, 1) * ramp(r[..., 2], .2 * ra, .5 * ra)
                bone = bone - .0005 * on
            one = bone if one is None else smin(one, bone, .004)
        d = smin(d, one, .0050)
        for f in self.fingers:  # Tendons.
            d = smin(d, rod(s, (.030, .0112, f[0, 2] * .50 + .001), f[0] + (-.006, .0078, 0), .0010, .0022), .0060)
        for line in self.veins:
            vein = None
            for a, b in zip(line[:-1:2], line[2::2]):
                one = rod(s, a, b, .0010, .0010)
                vein = one if vein is None else np.minimum(vein, one)
            d = smin(d, vein, .0050)
        if self.hold in ("bow", "arrow"):
            r, c = S.GRIP_R if self.hold == "bow" else .0058, S.HELD[self.hold]
            d = smax(d, -(np.hypot(q[..., 0] - c[0], q[..., 1] - c[1]) - r - .0002), .0012)
        return d

    def nails(self, q):
        """How much of a nail a point is."""
        on = np.zeros(q.shape[:-1])
        ends = [(f[2], f[3], o[2], t * THIN[2], .80, .66, .34) for f, o, (_, _, t) in zip(self.fingers, self.outs, FINGERS)]
        ends.append((self.thumb[2], self.thumb[3], self.thumb_out[2], .0103, .84, .70, .36))
        for a, b, out, r, wide, middle, half in ends:
            _, c, long = piece(q, a, b, out, r, r)
            x, y = (c[..., 0] - long * middle) / (long * half), c[..., 1] / (r * wide)
            near = (np.abs(c[..., 0] - long * .7) < .02) & (np.abs(c[..., 1]) < .015) & (np.abs(c[..., 2]) < .014)
            on = np.maximum(on, near * np.clip((1 - np.abs(x) ** 4 - y ** 4) * 5, 0, 1) * ramp(c[..., 2], .35 * r, .6 * r))
        return on

    def red(self, q):
        red = np.zeros(q.shape[:-1])
        for f, (_, _, thick) in zip(self.fingers, FINGERS):
            for i, c in enumerate(f):
                red = np.maximum(red, (.60, .50, .40, .55)[i] * np.exp(-(np.linalg.norm(q - c, axis=-1) / (thick * 1.35)) ** 4))
        return red

    def creases(self, q):
        """Dirt stays in the folds of the joints and round the nails."""
        worn = np.zeros(q.shape[:-1])
        for f, (_, _, thick) in zip(self.fingers, FINGERS):
            for c in f[1:3]:
                worn = np.maximum(worn, .50 * np.exp(-(np.linalg.norm(q - c, axis=-1) / (thick * 1.0)) ** 4) * (noise(q, 420) > .45))
            worn = np.maximum(worn, .55 * np.exp(-(np.linalg.norm(q - f[3], axis=-1) / (thick * .85)) ** 6))
        return worn * (1 - self.nails(q))


def elbow_bones(p, side, d):
    """A bent elbow is not round: the end of the ulna makes its point, with a knob of the upper arm on each
    side, and a ridge of bone runs from it along the forearm."""
    b, way, up = S.ELBOW[side], S.FORE[side], unit(S.ELBOW[side] - S.SHOULDER[side])
    out, hinge = unit(up - way), unit(np.cross(up, way))
    d = d + .0125 * np.exp(-(np.linalg.norm(p - b - out * .016, axis=-1) / .036) ** 2)
    tip = b + out * .0285 - way * .006
    for s in (1, -1):
        d = smin(d, egg(p, b + hinge * s * .0265 + out * .004, (.0135, .0135, .0135)), .014)
    d = smin(d, rod(p, tip, tip + way * .030 - out * .002, .0125, .0110), .012)
    ridge = b + way * S.LOWER * .55 + unit(out - way * (out @ way)) * .024
    return smin(d, rod(p, tip + way * .030 - out * .002, ridge, .0090, .0070), .014)


def arm(p, side):
    d = elbow_bones(p, side, smin(S.forearm(p, side), S.upper_arm(p, side), .018))
    way, inner = S.FORE[side], unit(S.ELBOW[side] - S.SHOULDER[side])
    crook = S.ELBOW[side] + unit(way - inner) * .034
    return d + .0010 * np.exp(-(((p - crook) @ unit(way + inner)) / .0012) ** 2) * np.exp(-(np.linalg.norm(p - crook, axis=-1) / .03) ** 2)


def build(parts, tab, cords, bare=1, fine=.0015):
    """`bare` is the side whose arm shows from above the elbow."""
    for s, part in parts.items():
        grasp, hand = Grasp(s, S.HOLDS[s]), S.HANDS[s]
        whole = s == bare
        up = S.SHOULDER[s] * .50 + S.ELBOW[s] * .50 if whole else S.WRIST[s] - S.FORE[s] * .070
        way = unit(S.ELBOW[s] - S.SHOULDER[s]) if whole else S.FORE[s]
        beyond = lambda p: (up - p) @ way
        far = np.linalg.norm(S.ELBOW[s] - up) if whole else 0

        def skin(p):
            q = hand.local(p)
            d = arm(p, s) if whole else S.forearm(p, s)
            near = np.linalg.norm(q - (.07, 0, 0), axis=-1) < .13
            if near.any():
                d = np.array(d)
                d[near] = smin(d[near], grasp(q[near]), .014)
            d = d + (noise(p, 60) - .5) * .0009 + (noise(p, 170) - .5) * .0004
            cut = beyond(p)
            if whole:  # Only what is above the elbow is cut: the forearm may come back past it.
                cut = np.where(np.linalg.norm(p - S.SHOULDER[s], axis=-1) < np.linalg.norm(p - S.WRIST[s], axis=-1) + .5 * far, cut, -1.)
            return smax(d, cut, .004)

        def tint(p):
            q = hand.local(p)
            along = np.clip((-q[..., 0]) / .25, 0, 1)
            elbow = np.exp(-(np.linalg.norm(p - S.ELBOW[s], axis=-1) / .045) ** 2) * .30 if whole else 0
            return np.stack([np.maximum(grasp.red(q) * (.45 + .5 * noise(p, 60)), elbow), .10 * ramp(along, .1, .4), grasp.nails(q)], -1)

        points = [up, S.WRIST[s], hand.world((.10, 0, 0)), hand.world((.14, -.04, .03)), hand.world((.1, -.04, -.04))] + ([S.ELBOW[s]] if whole else [])
        points = np.array(points)
        carve(points.min(0) - .062, points.max(0) + .062, fine, skin, part, flow=tint, k=lambda p: grasp.creases(hand.local(p)))
        if S.HOLDS[s] == "string":
            finger_tab(tab, cords, grasp, hand)


def finger_tab(leather, cord, grasp, hand):
    """A piece of leather between the string and the fingers, with a slot for the arrow."""
    f, r = grasp.fingers[1], FINGERS[1][2]
    out = grasp.outs[1]
    inner = lambda i, t, more=0.: f[i] * (1 - t) + f[i + 1] * t - out[i] * (r * (THIN[i] * (1 - t) + THIN[i + 1] * t) + .0017 + more)
    line = np.array([inner(0, .55, .001), inner(0, .85), inner(1, .35), inner(1, .70), inner(2, .30), inner(2, .65), inner(2, 1.05), inner(2, 1.30, .001)])
    line = spline(line, 60)
    face = unit(np.cross(np.gradient(line, axis=0), at(0, 0, 1)))
    for a, wide in ((.0345, .0205), (-.0080, .0360)):
        p = line * [1, 1, 0] + at(0, 0, a)
        ribbon(leather, hand.world(p), face @ hand.frame, wide, .0022, 0.)
    for i, t in ((0, .62),):  # It hangs from a cord round the finger.
        c = f[i] * (1 - t) + f[i + 1] * t
        way = unit(f[i + 1] - f[i])
        a = np.linspace(0, 2 * np.pi, 40)
        ring = c + (out[i] * np.cos(a)[:, None] + np.cross(way, out[i]) * np.sin(a)[:, None] * 1.08) * (r * .97 + .0010)
        cord.tube(hand.world(ring), [.0013, .0013], sides=7, step=.002, ridge=.2)
