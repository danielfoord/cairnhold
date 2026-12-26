"""How the Fordwright stands: joints, the body under the clothes, and hands on a mallet.

Metres. They look along +Y, and their right is +X. Their weight is on the right leg: that
hip is higher and further out, and that shoulder lower. The left knee is bent and turned out.
"""

import numpy as np

from kit import egg, noise, rod, smax, smin, unit


def at(*p):
    return np.array(p, float)


HEAD = at(-.002, .022, 1.6615)  # Between the eyes: 1.78 m to the crown.
HEAD_TURN = np.radians([-3, 5, -13])  # Pitch, roll and yaw.

HIP = {1: at(.130, -.004, .930), -1: at(-.052, .008, .888)}
ANKLE = {1: at(.104, -.016, .088), -1: at(-.214, .104, .088)}
THIGH, SHIN = .4327, .4133
TOES = {1: np.radians(12), -1: np.radians(-36)}  # Which way the feet point.

SHOULDER = {1: at(.178, -.024, 1.405), -1: at(-.197, .008, 1.459)}

# The mallet: from the lower hand towards the head.
SHAFT = unit(at(-.74, .16, .65))
GRIP = {1: at(.245, .262, 1.000)}
GRIP[-1] = GRIP[1] + SHAFT * .43
WOOD = .0185  # Radius of its shaft.
UPPER, LOWER = .300, .262


def bend(shoulder, wrist, a, b, pole):
    """Where the elbow is."""
    way = wrist - shoulder
    far = min(np.linalg.norm(way), (a + b) * .999)
    way = way / np.linalg.norm(way)
    x = (a * a - b * b + far * far) / (2 * far)
    side = unit(pole - way * (pole @ way))
    return shoulder + way * x + side * np.sqrt(max(a * a - x * x, 0))


KNEE = {s: bend(HIP[s], ANKLE[s], THIGH, SHIN, at(np.sin(TOES[s]), np.cos(TOES[s]), 0)) for s in (1, -1)}
LEAN = {1: -.010, -1: .020}  # How far the wrist is from square to the shaft.


class Hand:
    """Its own space: `u` from the wrist to the knuckles, `v` out of the back, and `a` along
    the shaft to the side of the thumb. The shaft is at u = v = 0."""

    def __init__(self, side):
        self.side = side
        u = unit(at(-.1, .8, -.3))
        for _ in range(6):
            a = SHAFT
            v = unit(np.cross(u, a) * side)
            self.wrist = GRIP[side] + u * -.083 + v * .020 + a * (LEAN[side] - .002)
            pole = at(.55, -.75, -.45) if side == 1 else at(-.80, -.15, -.62)
            self.elbow = bend(SHOULDER[side], self.wrist, UPPER, LOWER, pole)
            u = unit(self.wrist - self.elbow)
            u = unit(u - a * (u @ a) * .92)
            u = unit(u - a * (u @ a))
        self.frame = np.stack([u, v, a])

    def world(self, q):
        return GRIP[self.side] + np.asarray(q, float) @ self.frame

    def local(self, p):
        return (p - GRIP[self.side]) @ self.frame.T


def wrap(start, lengths, r):
    """Straight pieces that go round a circle, each one touching it."""
    points = [np.array(start, float)]
    for long in lengths:
        p = points[-1]
        far = max(np.linalg.norm(p), r * 1.0001)
        way = -np.arctan2(p[1], p[0])  # Clockwise.
        turn = np.arcsin(min(r / far, 1))
        out = np.arctan2(-p[1], -p[0]) + turn
        points.append(p + long * at(np.cos(out), np.sin(out)))
    return np.array(points)


# Along the shaft, where the knuckle is, how long the three bones are, and how thick.
FINGERS = [
    (.0320, (.0200, .0325), (.0450, .0270, .0225), .0100),
    (.0105, (.0235, .0335), (.0490, .0305, .0235), .0103),
    (-.0110, (.0205, .0325), (.0455, .0285, .0230), .0097),
    (-.0315, (.0130, .0305), (.0360, .0220, .0205), .0086),
]
THUMB = [(-.0560, .0060, .0260), (-.0310, -.0180, .0450), (-.0030, -.0345, .0500), (.0230, -.0265, .0470)]


def finger_points():
    out = []
    for n, (a, knuckle, bones, thick) in enumerate(FINGERS):
        round_ = wrap(knuckle, bones, WOOD + thick * .90)
        slant = np.linspace(0, .006, 4)  # They aren't quite square to the shaft.
        out.append((np.c_[round_, a + slant], thick))
    return out


BONES = finger_points()


def hand(q, lean):
    """The hand as a shape, in its own space."""
    straight = q
    q = q - np.stack([0 * q[..., 0], 0 * q[..., 0], lean * np.clip(-q[..., 0] / .083, 0, 1.2)], -1)
    d = None
    palm = [((-.070, .018, .012), (.016, .0275, .0300), .0120, .0100), ((-.070, .019, .003), (.019, .0285, .0100), .0130, .0104),
            ((-.070, .018, -.007), (.016, .0275, -.0110), .0130, .0100), ((-.068, .016, -.016), (.009, .0255, -.0300), .0125, .0092)]
    for a, b, ra, rb in palm:
        one = rod(q, a, b, ra, rb)
        d = one if d is None else smin(d, one, .010)
    d = smin(d, egg(q, (-.045, .004, -.018), (.030, .012, .015)), .012)  # The heel of the hand.
    d = smin(d, egg(q, (-.046, .000, .022), (.026, .014, .014)), .012)  # The ball of the thumb.
    for points, thick in BONES:
        one = None
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            w = thick * (1, .95, .88)[i]
            piece = rod(q, a, b, w, w * (.95 if i < 2 else .80))
            joint = egg(q, a + (0, 0, 0), (w * 1.06, w * 1.06, w * 1.05))
            piece = smin(piece, joint, .003)
            middle = (a + b) / 2  # The pads.
            inward = -unit(np.r_[middle[:2], 0])
            piece = smin(piece, egg(q, middle + inward * w * .18, (w * 1.02, w * 1.02, w * 1.02)), .004)
            one = piece if one is None else smin(one, piece, .0022)
        # Creases over the joints.
        for i in (1, 2):
            c = points[i]
            out = unit(np.r_[c[:2], 0])
            for shift in (-.0022, .0004, .0028):
                far = np.abs((q - c) @ unit(np.r_[points[i + 1 if i < 3 else i][:2] - points[i - 1][:2], 0]) - shift)
                one = one + .0007 * np.exp(-(far / .0008) ** 2) * np.clip(((q - c) @ out) / .006, 0, 1)
        d = smin(d, one, .0042)
    t = np.array(THUMB)
    one = smin(rod(q, t[0], t[1], .0150, .0118), rod(q, t[1], t[2], .0112, .0102), .004)
    one = smin(one, rod(q, t[2], t[3], .0106, .0086), .003)
    one = smin(one, egg(q, t[2], (.0116, .0116, .0112)), .003)
    d = smin(d, one, .0055)
    for points, _ in BONES:  # Tendons on the back.
        d = smin(d, rod(q, (-.060, .0290, points[0, 2] * .35 + .001), points[0] + (-.004, .0070, 0), .0016, .0024), .005)
    return smax(d, -(np.hypot(straight[..., 0], straight[..., 1]) - WOOD - .0004), .0012)


def nails(q):
    """How much of a nail a point is."""
    on = np.zeros(q.shape[:-1])
    for tip, before, thick in [(p[-1], p[-2], w) for p, w in BONES] + [(np.array(THUMB[3]), np.array(THUMB[2]), .0108)]:
        way = unit(tip - before)
        mid = tip - way * .0015
        out = unit(np.r_[mid[:2], 0])
        out = unit(out - way * (out @ way))
        side = np.cross(way, out)
        r = q - mid
        x, y, h = (r @ way) / .0062, (r @ side) / (thick * .62), (r @ out) / thick
        on = np.maximum(on, np.clip((1 - x ** 4 - y ** 4) * 4, 0, 1) * np.clip((h - .30) * 8, 0, 1))
    return on


HANDS = {side: Hand(side) for side in (1, -1)}
ELBOW = {side: HANDS[side].elbow for side in (1, -1)}
WRIST = {side: HANDS[side].wrist for side in (1, -1)}


def forearm(p, side):
    """Bare, from the elbow to the wrist."""
    a, b = ELBOW[side], WRIST[side]
    way = unit(b - a)
    back = HANDS[side].frame[1]
    back = unit(back - way * (back @ way))
    across = np.cross(way, back)
    q = np.stack([(p - a) @ across, (p - a) @ back, (p - a) @ way], -1)
    long = np.linalg.norm(b - a)
    d = rod(q, (0, 0, 0), (0, 0, long * .45), .0400, .0405, (1.08, .98, 1))
    d = smin(d, rod(q, (0, 0, long * .42), (0, 0, long * .98), .0385, .0230, (1.18, .90, 1)), .030)
    d = smin(d, egg(q, (.021, .008, long * .24), (.0270, .0270, .0850)), .016)  # Muscles.
    d = smin(d, egg(q, (-.020, -.012, long * .26), (.0265, .0260, .0800)), .016)
    d = smin(d, rod(q, (.020, .014, long * .30), (.010, .017, long * .80), .0130, .0080), .012)
    d = smin(d, egg(q, (-.0200, .0120, long * .97), (.0095, .0095, .0120)), .008)  # The knob of the wrist.
    # Veins and tendons.
    s = q[..., 2] / long
    for x0, x1, phase in ((.012, -.006, .3), (-.012, .008, 2.)):
        line = x0 + (x1 - x0) * s + .006 * np.sin(s * 9 + phase)
        d = d - .0015 * np.exp(-((q[..., 0] - line) / .0026) ** 2) * (q[..., 1] > 0) * np.clip((s - .25) * 6, 0, 1)
    return d


def arm_skin(p, side):
    h = HANDS[side]
    q = h.local(p)
    d = smin(forearm(p, side), hand(q, LEAN[side]), .016)
    return d + (noise(p, 60) - .5) * .0011 + (noise(p, 170) - .5) * .0004


def arm_tint(p, side):
    h = HANDS[side]
    q = h.local(p)
    red = np.zeros(p.shape[:-1])
    for points, thick in BONES:
        for i, c in enumerate(points[:3]):
            red = np.maximum(red, (.65, .55, .45)[i] * np.exp(-(np.linalg.norm(q - c, axis=-1) / (thick * 1.35)) ** 4))
    hairy = .22 * np.clip((-.055 - q[..., 0]) * 20, 0, 1)
    return np.stack([red, hairy, nails(q)], -1)


def leg(p, side, more=0.):
    d = rod(p, HIP[side], KNEE[side], .0870 + more, .0560 + more, (1, 1.05, 1))
    d = smin(d, rod(p, KNEE[side], ANKLE[side], .0540 + more, .0370 + more), .03)
    calf = KNEE[side] * .68 + ANKLE[side] * .32 + at(0, -.022, 0)
    return smin(d, egg(p, calf, (.048 + more, .050 + more, .105)), .03)


def trunk(p):
    d = egg(p, (-.007, -.010, 1.305), (.158, .112, .190))
    d = smin(d, egg(p, (.021, -.002, 1.100), (.142, .106, .130)), .06)
    d = smin(d, egg(p, (.040, -.012, .956), (.166, .118, .110)), .05)
    d = smin(d, egg(p, (-.009, .050, 1.335), (.125, .060, .075)), .05)  # Chest.
    d = smin(d, rod(p, SHOULDER[1] - (.03, 0, 0), SHOULDER[-1] + (.03, 0, 0), .0600, .0600), .05)
    for side in (1, -1):
        d = smin(d, rod(p, (side * .035, -.030, 1.520), SHOULDER[side] + (-side * .035, -.005, .012), .040, .040), .05)
    return smin(d, rod(p, (0, -.022, 1.42), (0, -.010, 1.56), .058, .054), .03)


def upper_arm(p, side):
    d = rod(p, SHOULDER[side], ELBOW[side], .0560, .0430)
    return smin(d, egg(p, SHOULDER[side] * .55 + ELBOW[side] * .45 + at(0, .012, 0), (.050, .050, .080)), .03)


def body(p):
    d = trunk(p)
    for side in (1, -1):
        d = smin(d, leg(p, side), .02)
        d = smin(d, upper_arm(p, side), .025)
    return d
