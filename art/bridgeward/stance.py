"""How the Bridgeward stands: joints, the body under the clothes, and what the hands hold.

Metres. They look along +Y, and their right is +X. Their weight is on the right leg, which
is behind: that hip is higher, and that shoulder lower. The left side is turned forward,
with the shield.
"""

import numpy as np

from kit import egg, rod, smin, unit
from shapes import ramp, table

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


HEAD = at(.014, .020, 1.6815)  # Between the eyes: 1.80 m to the crown.
HEAD_FRAME = turned(-2, 1.5, -5)

HIP = {1: at(.130, -.036, .938), -1: at(-.046, -.010, .908)}
ANKLE = {1: at(.128, -.095, .090), -1: at(-.142, .150, .090)}
THIGH, SHIN = .436, .420
TOES = {1: np.radians(33), -1: np.radians(-13)}  # Which way the feet point.
KNEES = {1: np.radians(26), -1: np.radians(-14)}

SHOULDER = {1: at(.183, -.034, 1.436), -1: at(-.183, .008, 1.470)}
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
ELBOW = {1: SHOULDER[1] + UPPER * unit(at(.44, -.22, -.87)), -1: SHOULDER[-1] + UPPER * unit(at(-.66, .20, -.74))}
FORE = {1: unit(at(.30, .88, -.32)), -1: unit(at(.640, .760, -.110))}
WRIST = {s: ELBOW[s] + LOWER * FORE[s] for s in SIDES}
# What the hands hold, towards the side of the thumb: the sword, and the grip of the shield.
SHIELD_OUT = unit(at(-.750, .640, .085))
SHAFT = {1: unit(at(.40, .26, .88))}
SHAFT[-1] = unit(at(0, 0, 1) - SHIELD_OUT * SHIELD_OUT[2])
GRIP_R = {1: .0152, -1: .0145}


class Hand:
    """Its own space: `u` from the wrist to the knuckles, `v` out of the back, and `a` along
    what it holds to the side of the thumb, which is at u = v = 0."""

    def __init__(self, side):
        self.side = side
        a = SHAFT[side]
        u = unit(FORE[side] - a * (FORE[side] @ a))
        v = np.cross(u, a) * side
        if side == 1:  # The sword lies a little across the palm.
            u, v = unit(u), unit(v)
        self.frame = np.stack([u, v, a])
        self.origin = WRIST[side] + u * .084 - v * .020 + a * .004

    def world(self, q):
        return self.origin + np.asarray(q, float) @ self.frame

    def local(self, p):
        return (p - self.origin) @ self.frame.T


HANDS = {side: Hand(side) for side in SIDES}
GRIP = {side: HANDS[side].origin for side in SIDES}

# The shield: its middle, across it and up.
SHIELD_UP = SHAFT[-1]
SHIELD_ALONG = np.cross(SHIELD_OUT, SHIELD_UP)
if SHIELD_ALONG @ FORE[-1] < 0:
    SHIELD_ALONG = -SHIELD_ALONG
SHIELD_R = .395
BEHIND = .088  # From the grip to the middle of the shield's face.
SHIELD = GRIP[-1] - SHIELD_ALONG * .170 + SHIELD_OUT * BEHIND - SHIELD_UP * .080

# --- The body ----------------------------------------------------------------

# Height, middle across and along, half the width, and how deep it is in front and behind.
TRUNK = [(.800, .042, -.022, .150, .088, .105), (.880, .042, -.022, .166, .096, .128), (.945, .042, -.022, .169, .100, .126), (1.010, .036, -.020, .156, .100, .104),
         (1.080, .024, -.016, .139, .099, .090), (1.140, .014, -.014, .137, .102, .090), (1.220, .006, -.012, .149, .112, .100), (1.310, .001, -.012, .163, .122, .114),
         (1.390, -.001, -.014, .164, .112, .118), (1.450, 0, -.018, .146, .084, .106), (1.500, .002, -.018, .098, .062, .082), (1.540, .004, -.012, .062, .054, .064)]


def twist(p):
    """Undoes the turn of the chest over the hips."""
    a = np.radians(5.5) * ramp(p[..., 2], .98, 1.36)
    return np.stack([p[..., 0] * np.cos(a) - p[..., 1] * np.sin(a), p[..., 0] * np.sin(a) + p[..., 1] * np.cos(a), p[..., 2]], -1)


def trunk(p):
    p = np.asarray(p, float)
    q = twist(p)
    z = q[..., 2] - .090 * (q[..., 0] - .04) * (1 - ramp(q[..., 2], 1.02, 1.30)) + .060 * q[..., 0] * ramp(q[..., 2], 1.10, 1.36)
    cx, cy, w, f, b = table(z, TRUNK)
    u, v = q[..., 0] - cx, q[..., 1] - cy
    deep = b + (f - b) / (1 + np.exp(-np.clip(v / .012, -30, 30)))
    n = 2.35
    d = ((np.abs(u) / w) ** n + (np.abs(v) / deep) ** n) ** (1 / n) - 1
    d = d * np.minimum(w, deep) * .92
    d = np.maximum(d, np.maximum(.79 - z, z - 1.545))
    d = smin(d, egg(p, SHOULDER[1] * .42 + at(0, .078, 1.360 - 1.436 * .42), (.090, .050, .074)), .05)  # Chest.
    d = smin(d, egg(p, SHOULDER[-1] * .42 + at(0, .076, 1.372 - 1.470 * .42), (.090, .050, .074)), .05)
    for s in SIDES:  # Shoulder blades, and from the neck to the shoulders.
        d = smin(d, egg(p, SHOULDER[s] * .52 + at(0, -.078, 1.350 - SHOULDER[s][2] * .52), (.078, .046, .095)), .05)
        d = smin(d, rod(p, (s * .030, -.036, 1.532), SHOULDER[s] + (-s * .030, -.008, .010), .036, .044), .05)
        d = smin(d, rod(p, SHOULDER[s] * .3 + at(0, -.02, 1.44 * .7), SHOULDER[s] - (s * .02, 0, 0), .060, .054), .05)
    return smin(d, rod(p, (.004, -.030, 1.43), (.011, -.012, 1.60), .060, .0545), .035)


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
    d = smin(d, rod(q, (0, 0, long * .40), (0, 0, long * .99), .0385, .0218, (1.22, .90, 1)), .030)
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


WAIST = at(.026, -.016)
BELT = 1.062


def waist(turn, off, drop=0.):
    """The line of the belt. It tilts with the hips."""
    from shapes import around
    return around(trunk, WAIST, BELT + .022 * np.cos(turn) - drop, turn, off)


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
