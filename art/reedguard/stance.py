"""How the Reedguard stands: joints, the body under the clothes, and what the hands hold.

Metres. They look along +Y, and their right is +X. Their weight is on the left leg, which is
behind: that hip is higher, and that shoulder lower. The right foot is out in front, beside the
pike, which stands on its own shoe. The method, and how a body is built up, are the Bridgeward's.
"""

import numpy as np

from kit import egg, rod, smin, unit
from shapes import around, ramp, table

SIDES = {1: "Right", -1: "Left"}


def at(*p):
    return np.array(p, float)


def turned(pitch, roll, yaw):
    """A rotation from three angles in degrees: nod, tilt and turn."""
    a, b, c = np.radians([pitch, roll, yaw])
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    z = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return z @ y @ x


HEAD = at(-.013, .020, 1.6815)  # Between the eyes: 1.80 m to the crown.
HEAD_FRAME = turned(-1.5, -1.5, 4)

HIP = {1: at(.052, -.006, .910), -1: at(-.126, -.030, .938)}
ANKLE = {1: at(.188, .118, .090), -1: at(-.122, -.066, .090)}
THIGH, SHIN = .436, .420
TOES = {1: np.radians(29), -1: np.radians(-21)}  # Which way the feet point.
KNEES = {1: np.radians(24), -1: np.radians(-17)}

SHOULDER = {1: at(.183, -.016, 1.468), -1: at(-.183, .008, 1.440)}
UPPER, LOWER = .300, .260


def bend(top, end, a, b, pole):
    """Where the joint between two bones is."""
    way = end - top
    far = min(np.linalg.norm(way), (a + b) * .9995)
    way = way / np.linalg.norm(way)
    x = (a * a - b * b + far * far) / (2 * far)
    side = unit(pole - way * (pole @ way))
    return top + way * x + side * np.sqrt(max(a * a - x * x, 0))


KNEE = {s: bend(HIP[s], ANKLE[s], THIGH, SHIN, at(np.sin(KNEES[s]), np.cos(KNEES[s]), 0)) for s in SIDES}

# Arms, from the shoulder on: which way the bones point.
ELBOW = {1: SHOULDER[1] + UPPER * unit(at(.46, -.02, -.89)), -1: SHOULDER[-1] + UPPER * unit(at(-.60, -.05, -.80))}
FORE = {1: unit(at(.30, .84, .40)), -1: unit(at(.56, .82, -.06))}
WRIST = {s: ELBOW[s] + LOWER * FORE[s] for s in SIDES}
# What the hands hold, towards the side of the thumb: the pike, and a loop at the shield's edge.
SHIELD_OUT = unit(at(-.810, .580, .070))
SHAFT = {1: unit(at(-.006, -.014, 1))}
SHAFT[-1] = unit(at(0, 0, 1) - SHIELD_OUT * SHIELD_OUT[2])
GRIP_R = {1: .0190, -1: .0125}


class Hand:
    """Its own space: `u` from the wrist to the knuckles, `v` out of the back, and `a` along
    what it holds to the side of the thumb, which is at u = v = 0."""

    def __init__(self, side):
        self.side = side
        self.more = GRIP_R[side] - .0150  # The palm is that much farther from a thicker grip.
        a = SHAFT[side]
        u = unit(FORE[side] - a * (FORE[side] @ a))
        v = np.cross(u, a) * side
        self.frame = np.stack([u, v, a])
        self.origin = WRIST[side] + u * .084 - v * (.020 + self.more) + a * (.004 + .020 * (side == 1))

    def world(self, q):
        return self.origin + np.asarray(q, float) @ self.frame

    def local(self, p):
        return (p - self.origin) @ self.frame.T


HANDS = {side: Hand(side) for side in SIDES}
GRIP = {side: HANDS[side].origin for side in SIDES}

# The pike stands upright through the right hand. `on_pike` finds a height on it.
PIKE_UP = SHAFT[1]


def on_pike(z):
    return GRIP[1] + PIKE_UP * ((np.asarray(z, float) - GRIP[1][2]) / PIKE_UP[2])[..., None]


# The shield: its middle, along the forearm, and up. Half its height and half its width.
SHIELD_UP = SHAFT[-1]
SHIELD_ALONG = np.cross(SHIELD_OUT, SHIELD_UP)
if SHIELD_ALONG @ FORE[-1] < 0:
    SHIELD_ALONG = -SHIELD_ALONG
SHIELD_H, SHIELD_W = .600, .238
SHIELD = GRIP[-1] - SHIELD_ALONG * .205 + SHIELD_OUT * .086 - SHIELD_UP * .190

# --- The body ----------------------------------------------------------------

# Height, middle across and along, half the width, and how deep it is in front and behind.
TRUNK = [(.800, -.038, -.018, .150, .088, .105), (.880, -.038, -.018, .166, .096, .128), (.945, -.038, -.018, .169, .100, .126), (1.010, -.032, -.017, .156, .100, .104),
         (1.080, -.022, -.014, .141, .101, .090), (1.140, -.013, -.013, .140, .104, .090), (1.220, -.006, -.012, .151, .113, .100), (1.310, -.001, -.012, .164, .122, .114),
         (1.390, .001, -.014, .165, .112, .118), (1.450, 0, -.018, .146, .084, .106), (1.500, -.002, -.018, .098, .062, .082), (1.540, -.004, -.012, .062, .054, .064)]


def twist(p):
    """Undoes the turn of the chest over the hips."""
    a = np.radians(4.5) * ramp(p[..., 2], .98, 1.36)
    return np.stack([p[..., 0] * np.cos(a) - p[..., 1] * np.sin(a), p[..., 0] * np.sin(a) + p[..., 1] * np.cos(a), p[..., 2]], -1)


def trunk(p):
    p = np.asarray(p, float)
    q = twist(p)
    z = q[..., 2] + .090 * (q[..., 0] + .04) * (1 - ramp(q[..., 2], 1.02, 1.30)) - .060 * q[..., 0] * ramp(q[..., 2], 1.10, 1.36)
    cx, cy, w, f, b = table(z, TRUNK)
    u, v = q[..., 0] - cx, q[..., 1] - cy
    deep = b + (f - b) / (1 + np.exp(-np.clip(v / .012, -30, 30)))
    n = 2.35
    d = ((np.abs(u) / w) ** n + (np.abs(v) / deep) ** n) ** (1 / n) - 1
    d = d * np.minimum(w, deep) * .92
    d = np.maximum(d, np.maximum(.79 - z, z - 1.545))
    for s in SIDES:  # Chest, shoulder blades, and from the neck to the shoulders.
        a = SHOULDER[s]
        d = smin(d, egg(p, at(a[0] * .42, a[1] * .42 + .078, a[2] - .080), (.090, .050, .074)), .05)
        d = smin(d, egg(p, at(a[0] * .52, a[1] * .52 - .078, a[2] - .092), (.078, .046, .095)), .05)
        d = smin(d, rod(p, (s * .030, -.036, 1.532), a + (-s * .030, -.008, .010), .036, .044), .05)
        d = smin(d, rod(p, a * .3 + at(0, -.02, 1.44 * .7), a - (s * .02, 0, 0), .060, .054), .05)
    return smin(d, rod(p, (-.004, -.030, 1.43), (-.011, -.012, 1.60), .060, .0545), .035)


def upper_arm(p, side):
    a, b = SHOULDER[side], ELBOW[side]
    d = rod(p, a, b, .0520, .0400)
    d = smin(d, egg(p, a * .82 + b * .18 + at(side * .010, 0, 0), (.054, .058, .078)), .03)
    return smin(d, egg(p, a * .50 + b * .50 + at(0, .010, 0), (.046, .049, .085)), .03)


def forearm(p, side):
    """From the elbow to the wrist, which is wider than it's thick."""
    a, b = ELBOW[side], WRIST[side]
    way = unit(b - a)
    back = HANDS[side].frame[1]
    back = unit(back - way * (back @ way))
    across = np.cross(way, back)
    q = np.stack([(p - a) @ across, (p - a) @ back, (p - a) @ way], -1)
    long = np.linalg.norm(b - a)
    d = rod(q, (0, 0, 0), (0, 0, long * .42), .0390, .0410, (1.06, 1, 1))
    d = smin(d, rod(q, (0, 0, long * .40), (0, 0, long * .99), .0385, .0222, (1.22, .90, 1)), .030)
    d = smin(d, egg(q, (.018, .006, long * .24), (.028, .028, .080)), .016)
    d = smin(d, egg(q, (-.018, -.010, long * .26), (.027, .027, .078)), .016)
    return smin(d, egg(q, (-side * .0185, .0125, long * .965), (.0090, .0092, .0115)), .008)  # The knob of the wrist.


def leg(p, side, more=0.):
    a, b, c = HIP[side], KNEE[side], ANKLE[side]
    front = at(np.sin(KNEES[side]), np.cos(KNEES[side]), 0)
    d = rod(p, a, b, .0830 + more, .0520 + more, (1, 1.05, 1))
    d = smin(d, egg(p, a * .62 + b * .38 + front * .018, (.074 + more, .076 + more, .150)), .04)
    d = smin(d, rod(p, b, c, .0480 + more, .0350 + more), .03)
    d = smin(d, egg(p, b + front * .012, (.046 + more, .046 + more, .052 + more)), .02)
    return smin(d, egg(p, b * .70 + c * .30 - front * .026, (.049 + more, .047 + more, .100)), .03)


def body(p):
    d = trunk(p)
    for side in SIDES:
        d = smin(d, leg(p, side), .02)
        d = smin(d, upper_arm(p, side), .025)
    return d


WAIST = at(-.024, -.014)
BELT = 1.062


def waist(turn, off, drop=0.):
    """The line of the belt. It tilts with the hips."""
    return around(trunk, WAIST, BELT - .020 * np.cos(turn) - drop, turn, off)


# --- Feet ----------------------------------------------------------------------

class Foot:
    """Its own space: x to the outside, y to the toes, z up from the ground."""

    def __init__(self, side):
        a = TOES[side]
        self.side = side
        self.origin = ANKLE[side] * [1, 1, 0]
        self.frame = np.stack([at(np.cos(a), -np.sin(a), 0) * side, at(np.sin(a), np.cos(a), 0), at(0, 0, 1)])
        self.shin = self.local(KNEE[side]) - self.local(ANKLE[side])

    def local(self, p):
        return (p - self.origin) @ self.frame.T

    def world(self, q):
        return np.asarray(q, float) @ self.frame + self.origin

    def middle(self, z):
        """The middle of the shin at a height."""
        z = np.asarray(z, float)
        return at(0, 0, ANKLE[self.side][2]) + self.shin * ((z - ANKLE[self.side][2]) / self.shin[2])[..., None]


FEET = {s: Foot(s) for s in SIDES}
