"""How the Weirbow stand: joints, the body under the clothes, the bow, and what the hands hold.

Metres. They look along +Y, and their right is +X. Bodies are built up as the Bridgeward's and the
Reedguard's are, but one trunk is made upright, in a space of its own, and bent into each pose:
`put` takes a point of it there and `undo` takes it back. So what sits on the trunk is made once.

`take(name)` chooses a pose. Everything below reads the pose that was taken last.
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


def bend(top, end, a, b, pole):
    """Where the joint between two bones is."""
    way = end - top
    far = min(np.linalg.norm(way), (a + b) * .9995)
    way = way / np.linalg.norm(way)
    x = (a * a - b * b + far * far) / (2 * far)
    side = unit(pole - way * (pole @ way))
    return top + way * x + side * np.sqrt(max(a * a - x * x, 0))


THIGH, SHIN, UPPER, LOWER = .436, .420, .290, .254

# Pelvis and chest: how far they are moved, how far they are turned to the left, and how much higher
# their right side is. Heads: where the middle between the eyes is, and nod, tilt and turn. Feet: where
# the ankle is, which way the toes point, to the right above 0, and which way the knee does. `bow`:
# where the hand holds it, where an arrow would point, which way is up, and how far it is drawn.
POSES = {
    # An arrow on the string, and the bow held low: the weight is on the right leg.
    "ready": dict(
        pelvis=(.034, -.020, -.006, -14, 4.5), chest=(.004, -.018, -.006, -20, -3.0), head=((-.002, .012, 1.676), (-3, -2, 3)),
        feet={1: ((.112, -.088, .090), 40, 34), -1: ((-.120, .140, .090), -9, -4)},
        bow=((-.285, .440, 1.080), (-.26, .92, -.20), (.17, 0., 1.), .225),
        left=dict(hold="bow", pole=(-.75, -.45, -.30)), right=dict(hold="string", pole=(1., .0, -.15))),
    # Full draw. The left side is towards the target, which is ahead.
    "drawn": dict(
        pelvis=(.000, -.005, -.034, -62, 0.), chest=(-.004, -.030, -.034, -78, 1.5), head=((.004, .016, 1.644), (2, 3, -13)),
        feet={1: ((.030, -.262, .090), 82, 74), -1: ((-.040, .262, .090), 34, 40)},
        bow=(None, (0., .995, .080), (.25, 0., 1.), .668),
        left=dict(hold="bow", pole=(-.80, 0., -.62)), right=dict(hold="string", pole=(.36, -.62, .52)), lift={1: (.0, -.030, .030), -1: (.0, .034, .016)}),
}
# Who has which build: how thick, how broad in the shoulders, and how wide in the hips.
BUILDS = {"A": (.96, .955, 1.0), "B": (1.0, .98, 1.0), "C": (.90, .94, .97), "D": (1.09, 1.03, 1.03)}

# --- The bow ---------------------------------------------------------------------
# In its own space the grip is at 0, x is to the right, y to the target and z up. The string sits at
# `NOCK` along each limb, and the arrow `REST` above the middle of the grip, on the left.

LIMB, NOCK, REST, BRACE = .945, .895, .041, .170
_s = np.linspace(0, LIMB, 400)


def limb(much):
    """The line of a limb that is bent by `much`: how far to the target and up, along `_s`."""
    turn = -.10 * ramp(_s, .10, .40) + much * ramp(_s, .07, .95) ** 1.0 - .62 * ramp(_s, .800, LIMB + .02)
    step = _s[1]
    y = np.cumsum(-np.sin(turn)) * step
    z = np.cumsum(np.cos(turn)) * step
    return y - y[0], z - z[0], turn


def _tip(much):
    y, z, _ = limb(much)
    return np.array([np.interp(NOCK, _s, y), np.interp(NOCK, _s, z)])


def _solve(f, low, high):
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if f(middle) < 0 else (low, middle)
    return (low + high) / 2


BRACED = _solve(lambda m: -_tip(m)[0] - BRACE, 0., 2.)
STRING = 2 * _tip(BRACED)[1]  # The length of the string never changes.


def bent(draw):
    """How much the limbs are bent when the string is drawn that far from the grip."""
    if draw <= BRACE:
        return BRACED

    def slack(m):
        y, z = _tip(m)
        return STRING - np.hypot(y + draw, z - REST) - np.hypot(y + draw, z + REST)
    return _solve(slack, BRACED, 2.6)


class Bow:
    def __init__(self, grip, aim, up, draw):
        self.grip, self.draw, self.much = np.array(grip, float), draw, bent(draw)
        y = unit(at(*aim))
        z = unit(at(*up) - y * (at(*up) @ y))
        self.frame = np.stack([np.cross(y, z), y, z])
        self.tip = _tip(self.much)
        self.nock = np.array([0, -max(draw, BRACE), REST])  # Where the arrow meets the string.

    def world(self, q):
        return self.grip + np.asarray(q, float) @ self.frame

    def local(self, p):
        return (p - self.grip) @ self.frame.T


# --- Hands -------------------------------------------------------------------------

GRIP_R, STRING_R = .0200, .0030
HOOK = np.array([.1311, -.0179, .0175])  # Where the string is in the hand that draws it.


class Hand:
    """Its own space: from the wrist, `u` to the knuckles, `v` out of the back, and `a` to the side
    of the thumb."""

    def __init__(self, side, wrist, u, a):
        self.side, self.wrist = side, wrist
        u = unit(u - a * (u @ a))
        self.frame = np.stack([u, np.cross(u, a) * side, a])

    def world(self, q):
        return self.wrist + np.asarray(q, float) @ self.frame

    def local(self, p):
        return (p - self.wrist) @ self.frame.T


HELD = np.array([.0800, -.0225 - (GRIP_R - .015), .004])  # Where the middle of the bow's grip is in the hand.

# --- The pose ------------------------------------------------------------------------


def _lerp(z, i):
    w = ramp(z, .96, 1.36)
    return PELVIS[i] * (1 - w) + CHEST[i] * w


def put(q):
    """From the upright trunk to the pose."""
    q = np.asarray(q, float)
    z = q[..., 2]
    a, r = np.radians(_lerp(z, 3)), np.radians(_lerp(z, 4))
    x, y = q[..., 0] * np.cos(r), q[..., 1]
    return np.stack([x * np.cos(a) - y * np.sin(a) + _lerp(z, 0), x * np.sin(a) + y * np.cos(a) + _lerp(z, 1), z + q[..., 0] * np.sin(r) + _lerp(z, 2)], -1)


def undo(p):
    p = np.asarray(p, float)
    z = p[..., 2]
    for _ in range(4):
        a, r = np.radians(_lerp(z, 3)), np.radians(_lerp(z, 4))
        dx, dy = p[..., 0] - _lerp(z, 0), p[..., 1] - _lerp(z, 1)
        x, y = (dx * np.cos(a) + dy * np.sin(a)) / np.cos(r), dy * np.cos(a) - dx * np.sin(a)
        z = p[..., 2] - _lerp(z, 2) - x * np.sin(r)
    return np.stack([x, y, z], -1)


def frame_at(q):
    """How the trunk is turned at a point of it: a matrix whose columns are its axes."""
    e = np.eye(3) * .01
    m = np.stack([unit(put(q + d) - put(q - d)) for d in e], 1)
    u, _, v = np.linalg.svd(m)
    return u @ v


def take(name, look="A"):
    """Chooses a pose and a build."""
    g = globals()
    p = POSES[name]
    g["POSE"], g["LOOK"] = name, look
    g["GIRTH"], g["BROAD"], g["HIPS"] = BUILDS[look]
    g["PELVIS"], g["CHEST"] = p["pelvis"], p["chest"]
    g["HEAD"], g["HEAD_FRAME"] = at(*p["head"][0]), turned(*p["head"][1])
    g["HIP"] = {s: put(at(s * .089 * HIPS, -.018, .918)) for s in SIDES}
    g["ANKLE"] = {s: at(*p["feet"][s][0]) for s in SIDES}
    g["TOES"] = {s: np.radians(p["feet"][s][1]) for s in SIDES}
    g["KNEES"] = {s: np.radians(p["feet"][s][2]) for s in SIDES}
    g["KNEE"] = {s: bend(HIP[s], ANKLE[s], THIGH, SHIN, at(np.sin(KNEES[s]), np.cos(KNEES[s]), 0)) for s in SIDES}
    g["SHOULDER_REST"] = {s: at(s * .181 * BROAD, -.010, 1.452) for s in SIDES}
    lift = p.get("lift", {})
    g["SHOULDER"] = {s: put(SHOULDER_REST[s]) + at(*lift.get(s, (0, 0, 0))) for s in SIDES}
    grip, aim, up, draw = p["bow"]
    if grip is None:  # At full draw, the string comes to the corner of the mouth.
        nock = HEAD + HEAD_FRAME @ at(.0420, .0760, -.0690)
        trial = Bow((0, 0, 0), aim, up, draw)
        grip = nock - trial.world(trial.nock)
    g["BOW"] = Bow(grip, aim, up, draw)
    g["ELBOW"], g["WRIST"], g["FORE"], g["HANDS"], g["HOLDS"] = {}, {}, {}, {}, {}
    for s, how in ((1, p["right"]), (-1, p["left"])):
        g["HOLDS"][s] = how["hold"]
        if "wrist" in how:  # The hand has been placed.
            wrist, u, a = at(*how["wrist"]), unit(at(*how["u"])), unit(at(*how["a"]))
            hand = Hand(s, wrist, u, a)
        else:
            held, a, spot = {"bow": (BOW.grip, BOW.frame[2], HELD), "string": (BOW.world(BOW.nock), BOW.frame[2], HOOK),
                             "arrow": (at(*how.get("arrow", (0, 0, 0))), unit(at(*how.get("way", (0, 0, 1)))), HELD)}[how["hold"]]
            u = BOW.frame[1]
            for _ in range(12):
                hand = Hand(s, held, u, a)
                wrist = held - spot @ hand.frame
                elbow = bend(SHOULDER[s], wrist, UPPER, LOWER, at(*how["pole"]))
                u = unit(unit(wrist - elbow) + how.get("along", .35) * BOW.frame[1])
            hand = Hand(s, wrist, u, a)
        g["HANDS"][s], g["WRIST"][s] = hand, wrist
        g["ELBOW"][s] = bend(SHOULDER[s], wrist, UPPER, LOWER, at(*how["pole"]))
        g["FORE"][s] = unit(wrist - ELBOW[s])
        far = np.linalg.norm(wrist - SHOULDER[s]) / (UPPER + LOWER)
        if far > .999:
            print(f"{name}: the {SIDES[s].lower()} arm is too short by {(far - 1) * (UPPER + LOWER) * 100:.1f} cm")
    g["FEET"] = {s: Foot(s) for s in SIDES}


# --- The body ----------------------------------------------------------------

# Of the upright trunk: height, middle along, half the width, and how deep it is in front and behind.
TRUNK = [(.800, -.018, .150, .088, .105), (.880, -.018, .166, .096, .128), (.945, -.018, .168, .100, .126), (1.010, -.017, .154, .100, .104),
         (1.080, -.014, .139, .100, .090), (1.140, -.013, .138, .103, .090), (1.220, -.012, .150, .113, .100), (1.310, -.012, .163, .122, .114),
         (1.390, -.014, .164, .112, .118), (1.450, -.018, .145, .084, .106), (1.500, -.018, .098, .062, .082), (1.540, -.012, .062, .054, .064)]


def torso(q):
    """The upright trunk, without neck and arms."""
    z = q[..., 2]
    cy, w, f, b = table(z, TRUNK)
    low = 1 - ramp(z, 1.0, 1.2)
    w = w * (GIRTH * (1 - low) + (GIRTH * .5 + HIPS * .5) * low)
    v = q[..., 1] - cy
    deep = (b + (f - b) / (1 + np.exp(-np.clip(v / .012, -30, 30)))) * (.35 + .65 * GIRTH)
    n = 2.35
    d = ((np.abs(q[..., 0]) / w) ** n + (np.abs(v) / deep) ** n) ** (1 / n) - 1
    d = d * np.minimum(w, deep) * .92
    d = np.maximum(d, np.maximum(.79 - z, z - 1.545))
    m = np.stack([np.abs(q[..., 0]), q[..., 1], z], -1)
    a = SHOULDER_REST[1]
    d = smin(d, egg(m, at(a[0] * .42, .072, 1.372), (.090, .050 * GIRTH, .074)), .05)  # Chest, and shoulder blades.
    d = smin(d, egg(m, at(a[0] * .52, -.084, 1.360), (.078, .046, .095)), .05)
    return smin(d, rod(m, (.03, -.03, 1.40), a - (.03, 0, .01), .060, .052), .05)


def trunk(p):
    """As it is in the pose, with the neck, and with the shoulders where the arms have moved them."""
    p = np.asarray(p, float)
    d = torso(undo(p))
    for s in SIDES:
        d = smin(d, rod(p, put(at(s * .030, -.034, 1.520)), SHOULDER[s] - (SHOULDER[s] - put(at(0, -.02, 1.45))) * .14 + at(0, 0, .010), .038, .044), .05)
    return smin(d, neck(p), .035)


def neck(p):
    return rod(p, put(at(0, -.028, 1.43)), HEAD + HEAD_FRAME @ at(0, -.036, -.080), .060, .0545)


def upper_arm(p, side):
    a, b = SHOULDER[side], ELBOW[side]
    out = unit(a - put(at(0, 0, 1.40)))
    much = .5 + .5 * GIRTH
    d = rod(p, a, b, .0510 * much, .0385 * much)
    d = smin(d, egg(p, a * .82 + b * .18 + out * .008, (.054 * much, .058 * much, .066 * much)), .03)
    inner = unit(FORE[side] - unit(b - a) * (FORE[side] @ unit(b - a)) + 1e-6)
    d = smin(d, egg(p, a * .48 + b * .52 + inner * .012, (.045 * much,) * 3), .03)  # Biceps, and what is behind it.
    d = smin(d, egg(p, a * .60 + b * .40 - inner * .014, (.044 * much,) * 3), .03)
    return smin(d, egg(p, b - inner * .012 + unit(b - a) * .004, (.026, .026, .026)), .012)  # The point of the elbow.


def forearm(p, side):
    """From the elbow to the wrist, which is wider than it's thick."""
    a, b = ELBOW[side], WRIST[side]
    much = .5 + .5 * GIRTH
    way = unit(b - a)
    back = HANDS[side].frame[1]
    back = unit(back - way * (back @ way))
    across = np.cross(way, back)
    q = np.stack([(p - a) @ across, (p - a) @ back, (p - a) @ way], -1)
    long = np.linalg.norm(b - a)
    d = rod(q, (0, 0, 0), (0, 0, long * .42), .0375 * much, .0395 * much, (1.06, 1, 1))
    d = smin(d, rod(q, (0, 0, long * .40), (0, 0, long * .99), .0370 * much, .0212, (1.24, .90, 1)), .030)
    d = smin(d, egg(q, (.019, .008, long * .24), (.027 * much, .027 * much, .080)), .012)  # The two bundles of muscle.
    d = smin(d, egg(q, (-.018, -.012, long * .27), (.026 * much, .026 * much, .080)), .012)
    d = smin(d, egg(q, (.002, .020, long * .34), (.013, .013, .085)), .010)
    return smin(d, egg(q, (-side * .0185, .0125, long * .965), (.0090, .0092, .0115)), .008)  # The knob of the wrist.


def leg(p, side, more=0.):
    a, b, c = HIP[side], KNEE[side], ANKLE[side]
    front = at(np.sin(KNEES[side]), np.cos(KNEES[side]), 0)
    much = more + .080 * (GIRTH - 1) * .5
    d = rod(p, a, b, .0830 + much, .0510 + much, (1, 1.05, 1))
    d = smin(d, egg(p, a * .62 + b * .38 + front * .018, (.074 + much, .076 + much, .150)), .04)
    d = smin(d, rod(p, b, c, .0470 + much, .0350 + more), .03)
    d = smin(d, egg(p, b + front * .012, (.046 + much, .046 + much, .052 + much)), .02)
    return smin(d, egg(p, b * .70 + c * .30 - front * .026, (.049 + much, .047 + much, .100)), .03)


def body(p):
    d = trunk(p)
    for side in SIDES:
        d = smin(d, leg(p, side), .02)
        d = smin(d, upper_arm(p, side), .025)
    return d


BELT = 1.052  # The height of the belt on the upright trunk.


def waist(turn, off, drop=0.):
    """The line of the belt, on the upright trunk."""
    return around(torso, (0, -.014), BELT - drop - .012 * np.sin(turn), turn, off)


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


take("ready")
