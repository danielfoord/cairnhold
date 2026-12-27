"""The Rootwright's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are. `animate` makes one
action per clip.

It looks along +Y, and its right side is +X. A positive pitch lifts the nose, a positive
yaw turns to its left, and a positive roll leans to its right. The maul is put where a
clip wants it, and the right arm follows. The left hand goes to a place on the ground or
on the haft, and the feet to places on the ground.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bones  # noqa: E402
from bones import ease, keys, pieces, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't
# slide.
RUN, WALK = 3.0, 1.2
# Seconds that a round of work takes, and when its blow lands.
WORK, WORK_HIT = 2.0, .9


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / np.linalg.norm(v)


# --- Its body at rest, as in build.py --------------------------------------

SIDE = {"R": 1, "L": -1}
SHOULDER = {s: at(x * .50, .06, 1.20) for s, x in SIDE.items()}
ELBOW = {"R": at(.95, -.12, .90), "L": at(-.90, -.05, .88)}
HAFT_LOW, HAFT_TOP = at(.84, .52, .03), at(1.035, .425, 1.40)
LENGTH, HAFT = np.linalg.norm(HAFT_TOP - HAFT_LOW), unit(HAFT_TOP - HAFT_LOW)
GRIP = HAFT_LOW * .41 + HAFT_TOP * .59
WRIST = {"R": GRIP + at(.105, -.165, -.02), "L": at(-.87, .40, .748)}
HIP = {s: at(x * .20, -.05, .74) for s, x in SIDE.items()}
KNEE = {s: at(x * .42, .125, .40) for s, x in SIDE.items()}
ANKLE = {s: at(x * .385, -.045, .12) for s, x in SIDE.items()}
TOES = {s: unit(at(x * .225, .975, 0)) for s, x in SIDE.items()}  # Which way they point.
BALL = {s: ANKLE[s] * [1, 1, 0] + TOES[s] * .15 for s in SIDE}  # Heels lift around it.
# The open hand: along its fingers, out of its back, and towards its thumb.
V = unit(at(.12, .46, -.88))
B = at(-.22, .88, .42)
B = unit(B - V * (B @ V))
U = np.cross(V, B)
PALM = WRIST["L"] + V * .1495
KNUCKLES, JOINTS = PALM + V * .100 + B * .010, PALM + V * .190 + B * .030
THUMB = PALM + U * .1365 - V * .0455 - B * .013
TIPS = at(-.71, .58, .02)  # Of its claws, on which it leans.
LOW, HIGH = at(.59, -.32, 1.690), at(-1.00, -.40, 2.000)  # The load.
ALONG = unit(HIGH - LOW)
OVER = unit(at(0, 0, 1) - ALONG * ALONG[2])
BEHIND = np.cross(ALONG, OVER)
CROWN, CROWN_TIP = LOW + ALONG * .95, LOW + ALONG * 1.40
SECTORS = {"crown_up": OVER, "crown_back": unit(BEHIND - OVER * .5), "crown_front": unit(-BEHIND - OVER * .5)}

# Name: parent, head, tail.
BONES = {
    "root": (None, at(0, 0, 0), at(0, .3, 0)),
    "hips": ("root", at(0, -.05, .72), at(0, -.05, .90)),
    "chest": ("hips", at(0, -.05, .90), at(0, -.05, 1.25)),
    "head": ("chest", at(0, .36, 1.09), at(0, .80, 1.06)),
    "whiskers_R": ("head", at(.12, .76, 1.00), at(.30, .80, .85)),
    "whiskers_L": ("head", at(-.12, .76, 1.00), at(-.30, .80, .85)),
    "sprout": ("head", at(.02, .61, 1.27), at(.04, .62, 1.45)),
    "load": ("chest", at(-.05, -.36, 1.62), at(-.35, -.36, 1.68)),
    "crown": ("load", CROWN, CROWN_TIP),
    **{name: ("crown", CROWN_TIP, CROWN_TIP + way * .3) for name, way in SECTORS.items()},
    "pouch": ("hips", at(-.205, .30, .74), at(-.205, .33, .50)),
    "coil": ("hips", at(.235, .32, .68), at(.235, .32, .44)),
}
for s in SIDE:
    BONES |= {
        f"{s}_upper": ("chest", SHOULDER[s], ELBOW[s]), f"{s}_fore": (f"{s}_upper", ELBOW[s], WRIST[s]),
        f"{s}_hand": (f"{s}_fore", WRIST[s], GRIP if s == "R" else KNUCKLES),
        f"{s}_thigh": ("hips", HIP[s], KNEE[s]), f"{s}_shin": (f"{s}_thigh", KNEE[s], ANKLE[s]),
        f"{s}_foot": (f"{s}_shin", ANKLE[s], BALL[s]), f"{s}_toes": (f"{s}_foot", BALL[s], BALL[s] + TOES[s] * .25),
    }
BONES |= {
    "L_fingers": ("L_hand", KNUCKLES, JOINTS), "L_claws": ("L_fingers", JOINTS, JOINTS + V * .2),
    "L_thumb": ("L_hand", THUMB, THUMB + U * .15 + V * .1), "maul": ("R_hand", GRIP, HAFT_TOP),
}


# --- Weights ---------------------------------------------------------------

def weights(v, t, part):
    """How much each point follows each bone. `part` has the name of its shape."""
    label = pieces(len(v), t)
    first = np.unique(label, return_index=True)[1]
    middle = np.stack([np.bincount(label, v[:, i]) / np.bincount(label) for i in range(3)], 1)[label]
    w = {name: np.zeros(len(v)) for name in BONES}
    is_in = lambda *names: np.isin(part, names)
    # What moves in one piece: leaves go by their feet, and claws and shelves by their middle.
    stiff = np.array([name in ("Leaves", "Sprout") or name.startswith("Lichen") for name in part])
    p = np.where(stiff[:, None], v[first][label], v)
    p = np.where(is_in("ClawsLeft", "ClawsRight", "Fungus")[:, None], middle, p)
    x, y, z = p.T

    def split(parent, child, share):
        w[child] += w[parent] * share
        w[parent] *= 1 - share

    w["hips"][:] = 1
    split("hips", "chest", ease((z - .72) / .30))
    split("chest", "head", is_in("Body") * .85 * ease((y - .34) / .22) * ease((z - .88) / .10))
    split("chest", "load", is_in("Body") * ease((z - 1.66) / .25))
    for name, bone in (("Head", "head"), ("Sprout", "sprout"), ("Pouch", "pouch"), ("Coil", "coil"),
                       ("Haft", "maul"), ("Stone", "maul"), ("HandRight", "R_hand"), ("ClawsRight", "R_hand"),
                       ("HandLeft", "L_hand"), ("ClawsLeft", "L_hand"), ("Poles", "load"), ("Balls", "load"),
                       ("Rope", "load"), ("Leaves", "load"), ("LichenLoad", "load")):
        for from_ in ("hips", "chest"):
            split(from_, bone, is_in(name) * 1.)
    for s, side in SIDE.items():
        word = "Right" if s == "R" else "Left"
        for from_ in ("hips", "chest"):
            split(from_, f"whiskers_{s}", is_in("Feelers") * (x * side > 0))
            split(from_, f"{s}_upper", is_in("Arm" + word, "LichenArm" + word) | (is_in("Fungus") & (x * side > .56)))
        across = unit(unit(WRIST[s] - ELBOW[s]) + unit(ELBOW[s] - SHOULDER[s]))
        split(f"{s}_upper", f"{s}_fore", ease(((p - ELBOW[s]) @ across + .07) / .14))
        split(f"{s}_fore", f"{s}_hand", ease(((p - WRIST[s]) @ unit(WRIST[s] - ELBOW[s]) + .06) / .08))
        for from_ in ("hips", "chest"):
            split(from_, f"{s}_thigh", is_in("Leg" + word, "Foot" + word) * 1.)
        across = unit(unit(ANKLE[s] - KNEE[s]) + unit(KNEE[s] - HIP[s]))
        split(f"{s}_thigh", "hips", .7 * ease((z - .66) / .14))
        split(f"{s}_thigh", f"{s}_shin", ease(((p - KNEE[s]) @ across + .07) / .14))
        split(f"{s}_shin", f"{s}_foot", np.maximum(ease((.19 - z) / .09), is_in("Foot" + word) * ease((.24 - z) / .06)))
        split(f"{s}_foot", f"{s}_toes", ease(((p - ANKLE[s]) @ TOES[s] - .10) / .10))
    # The fingers of the open hand.
    q = p - PALM
    fork = q - U * .13 - V * .02
    thumb = ease((fork @ U - .62 * (fork @ V)) / .03) * ease((fork @ U + .02) / .04)
    split("L_hand", "L_thumb", thumb * is_in("HandLeft", "ClawsLeft"))
    split("L_hand", "L_fingers", np.maximum(ease((q @ V - .075) / .05), is_in("ClawsLeft")))
    split("L_fingers", "L_claws", np.maximum(ease((q @ V - .165) / .05), is_in("ClawsLeft")))
    # The crown sways by itself, and each side of it a little more.
    s = (p - LOW) @ ALONG
    split("load", "crown", ease((s - .80) / .40))
    off = p - LOW - s[:, None] * ALONG
    off /= np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1e-6)
    shares = np.stack([np.maximum(off @ way, 0) ** 1.5 + .05 for way in SECTORS.values()])
    out = ease((s - 1.15) / .50) * .9
    crown = w["crown"].copy()
    for name, share in zip(SECTORS, shares / shares.sum(0)):
        w[name] += crown * out * share
    w["crown"] *= 1 - out
    return w


def attach(rig, ob, part):
    bones.attach(rig, ob, part, weights)


def make_rig():
    return bones.make_rig(BONES)


# --- Posing ----------------------------------------------------------------

def moved(by):
    m = np.eye(4)
    m[:3, 3] = by
    return m


def turned(axis, angle, about=(0, 0, 0)):
    m = np.array(Matrix.Rotation(angle, 4, np.asarray(axis, float)))
    return moved(about) @ m @ moved(-np.asarray(about, float))


def about(point, pitch=0., yaw=0., roll=0.):
    return np.array(bones.about(point, pitch, yaw, roll))


def framed(old, new, from_, to):
    """The move that takes three axes to three others, and one point to another."""
    m = np.eye(4)
    m[:3, :3] = np.stack(new, 1) @ np.stack(old, 1).T
    return moved(to) @ m @ moved(-np.asarray(from_))


def go(m, p):
    return m[:3, :3] @ p + m[:3, 3]


def bent(points, start, end, pole):
    """Two bones from a socket that put a joint at `end`, bent towards the pole: a move for each."""
    a, b, c = points
    one, two = np.linalg.norm(b - a), np.linalg.norm(c - b)
    way = end - start
    far = np.clip(np.linalg.norm(way), abs(one - two) + .02, (one + two) * .999)
    way = unit(way)
    side = unit(pole - way * (pole @ way))
    cos = (one**2 + far**2 - two**2) / (2 * one * far)
    middle = start + way * one * cos + side * one * np.sqrt(max(1 - cos * cos, 0))
    rest_way = unit(c - a)
    rest_side = unit((b - a) - rest_way * ((b - a) @ rest_way))
    old, new = np.cross(rest_side, rest_way), np.cross(side, way)
    axes = lambda d, n: (d, n, np.cross(d, n))
    first = framed(axes(unit(b - a), old), axes(unit(middle - start), new), a, start)
    second = framed(axes(unit(c - b), old), axes(unit(start + way * far - middle), new), b, middle)
    return first, second


def half_turned(m, hand, joint, end):
    """Turns a forearm around itself by half as much as the hand is, so that the wrist doesn't wring."""
    way = unit(go(m, end) - go(m, joint))
    q = Matrix((hand[:3, :3] @ m[:3, :3].T).tolist()).to_quaternion()
    angle = 2 * np.arctan2(np.array([q.x, q.y, q.z]) @ way, q.w)
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    return turned(way, angle * .5, go(m, joint)) @ m


class Pose:
    """What the body does at one moment. Turns are pitch, yaw and roll in radians."""

    def __init__(self):
        self.hips, self.hips_turn = at(0, 0, 0), [0., 0., 0.]
        self.over = 0.  # Rolls it onto its left side, when it lies on its back.
        self.chest, self.head = [0., 0., 0.], [0., 0., 0.]
        self.load_at, self.load = at(0, 0, 0), [0., 0., 0.]
        self.crown = [0., 0., 0.]
        self.sway = [0., 0., 0.]  # Of the three sides of the crown.
        self.whiskers = self.sprout = 0.
        self.pouch, self.coil = [0., 0.], [0., 0.]  # Pitch and roll.
        # Of each foot: right, forward, up, how far its heel is off the ground, toes, and yaw.
        self.feet = {s: [0., 0., 0., 0., 0., 0.] for s in SIDE}
        self.knees = {s: at(x * .53, .84, .17) for s, x in SIDE.items()}
        # The maul: its grip, which way the haft points, and which way from there the wrist is.
        self.grip, self.haft, self.wrist = GRIP, HAFT, at(0, -1, 0)
        # The open hand: how far its tips are from where they rest, and its turn around them.
        # Or how far from the grip it holds the haft, and which way its fingers go around that.
        self.tips, self.hand, self.holds, self.fingers = at(0, 0, 0), [0., 0., 0.], None, V
        self.limp = None  # How much, where its palm is, along its fingers, and out of its back.
        self.curl = [0., 0., 0.]  # Fingers, their claws, and the thumb.
        self.elbows = {"R": at(.72, -.62, -.30), "L": at(-.75, -.55, -.35)}


def matrices(pose, exact=False):
    """Where each bone is, as a move from its rest position. `exact` gives how far each limb falls short too."""
    joint = {name: b[1] for name, b in BONES.items()}
    m = {"root": np.eye(4)}
    m["hips"] = moved(pose.hips) @ about(joint["hips"], 0, 0, -pose.over) @ about(joint["hips"], *pose.hips_turn)
    m["chest"] = m["hips"] @ about(joint["chest"], *pose.chest)
    m["head"] = m["chest"] @ about(joint["head"], *pose.head)
    for s, side in SIDE.items():
        m[f"whiskers_{s}"] = m["head"] @ about(joint[f"whiskers_{s}"], pose.whiskers, 0, pose.whiskers * .6 * side)
    m["sprout"] = m["head"] @ about(joint["sprout"], pose.sprout, 0, pose.sprout * .7)
    m["load"] = m["chest"] @ moved(pose.load_at) @ about(joint["load"], *pose.load)
    m["crown"] = m["load"] @ about(joint["crown"], *pose.crown)
    for (name, way), sway in zip(SECTORS.items(), pose.sway):
        m[name] = m["crown"] @ turned(np.cross(ALONG, way), sway, joint[name])
    m["pouch"] = m["hips"] @ about(joint["pouch"], pose.pouch[0], 0, pose.pouch[1])
    m["coil"] = m["hips"] @ about(joint["coil"], pose.coil[0], 0, pose.coil[1])

    haft = unit(pose.haft)
    back = unit(pose.wrist - haft * (pose.wrist @ haft))
    rest_back = unit(at(0, -1, 0) - HAFT * -HAFT[1])
    m["maul"] = framed((HAFT, rest_back, np.cross(HAFT, rest_back)), (haft, back, np.cross(haft, back)), GRIP, pose.grip)
    m["R_hand"] = m["maul"]
    if pose.holds is None:
        m["L_hand"] = moved(pose.tips) @ about(TIPS, *pose.hand)
    else:  # Its thumb towards the stone.
        place = pose.grip + haft * pose.holds
        fingers = unit(pose.fingers - haft * (pose.fingers @ haft))
        out = np.cross(haft, fingers)
        m["L_hand"] = framed((U, V, B), (haft, fingers, out), PALM + V * .055 - B * .088, place)
    if pose.limp:
        much, place, fingers, out = pose.limp
        out = unit(out - unit(fingers) * (out @ unit(fingers)))
        lying = framed((U, V, B), (np.cross(unit(fingers), out), unit(fingers), out), PALM, place)
        m["L_hand"] = np.array(Matrix(m["L_hand"].tolist()).lerp(Matrix(lying.tolist()), much))
    fold = np.cross(B, V)
    m["L_fingers"] = m["L_hand"] @ turned(fold, pose.curl[0], KNUCKLES)
    m["L_claws"] = m["L_fingers"] @ turned(fold, pose.curl[1], JOINTS)
    m["L_thumb"] = m["L_hand"] @ turned(V, pose.curl[2], THUMB)
    short = {}
    for s in SIDE:
        socket, end = go(m["chest"], SHOULDER[s]), go(m[f"{s}_hand"], WRIST[s])
        m[f"{s}_upper"], fore = bent((SHOULDER[s], ELBOW[s], WRIST[s]), socket, end, pose.elbows[s])
        short[f"{s} hand"] = np.linalg.norm(go(fore, WRIST[s]) - end)
        m[f"{s}_fore"] = half_turned(fore, m[f"{s}_hand"], ELBOW[s], WRIST[s])

        x, y, z, heel, toe, yaw = pose.feet[s]
        flat = moved((x, y, z)) @ about(ANKLE[s], 0, yaw)
        m[f"{s}_foot"] = flat @ about(BALL[s], -heel)
        m[f"{s}_toes"] = flat @ about(BALL[s], toe)
        socket, end = go(m["hips"], HIP[s]), go(m[f"{s}_foot"], ANKLE[s])
        m[f"{s}_thigh"], m[f"{s}_shin"] = bent((HIP[s], KNEE[s], ANKLE[s]), socket, end, pose.knees[s])
        short[f"{s} foot"] = np.linalg.norm(go(m[f"{s}_shin"], ANKLE[s]) - end)
    m = {name: Matrix(x.tolist()) for name, x in m.items()}
    return (m, short) if exact else m


# --- Clips -----------------------------------------------------------------

def loop(t, length, *points):
    """A smooth curve through (time, value) points that ends as it begins."""
    before, after = [(a - length, b) for a, b in points], [(a + length, b) for a, b in points]
    return keys(t, *before, *points, *after)


def looped(t, length, *points):
    return at(*[loop(t, length, *[(a, b[i]) for a, b in points]) for i in range(len(points[0][1]))])


def curve(t, *points):
    return at(*[keys(t, *[(a, b[i]) for a, b in points]) for i in range(len(points[0][1]))])


def step(u, phase, down, stride, lift, heel=.55):
    """A foot in a cycle: forward, up, heel and toes. On the ground it moves back as fast as the
    body goes forward."""
    q, reach = (u - phase) % 1.0, stride * down
    if q < down:
        s = q / down
        return reach * (.5 - s), 0., heel * ease((s - .62) / .38), 0.
    s = (q - down) / (1 - down)
    # It leaves and lands at the speed of the ground, so that it neither jerks nor stubs.
    speed = -stride * (1 - down)
    forward = (2*s**3 - 3*s**2 + 1) * -reach / 2 + (s**3 - 2*s**2 + s) * speed + (3*s**2 - 2*s**3) * reach / 2 + (s**3 - s**2) * speed
    up = lift * np.sin(np.pi * s ** .85) ** 1.3
    return forward, up, heel * (1 - ease(s / .55)), -min(up * 2.4, .5)  # Toes droop as far as there is room.


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    breath = wave(u * 2)
    p.hips = at(.012 * wave(u), 0, -.022 + .007 * breath)
    p.hips_turn = [0, 0, .010 * wave(u)]
    p.chest = [.004 + .020 * breath, .018 * wave(u, .1), .008 * wave(u, .4)]
    look = loop(t, 4, (0, .10), (.5, .34), (1.3, .36), (1.9, -.10), (2.4, -.30), (3.2, -.26), (3.7, .02))
    p.head = [.02 + .05 * wave(u, .35) + .015 * breath, look, .07 * wave(u, .6)]
    p.load = [.010 * wave(u * 2, -.10), 0, .010 * wave(u, -.10)]
    p.crown = [.020 * wave(u * 2, .30), .018 * wave(u, .2), .022 * wave(u * 2, -.18)]
    p.sway = [.055 * wave(u * 2, .15), .060 * wave(u * 3, .4), .050 * wave(u * 3, .75)]
    p.whiskers, p.sprout = .13 * wave(u * 2, .2) + .05 * wave(u * 5), .10 * wave(u * 2, .5) + .04 * wave(u * 5, .3)
    p.pouch, p.coil = [.02 * wave(u * 2, .3), .025 * wave(u)], [.02 * wave(u * 2, .5), .025 * wave(u, .1)]
    # The maul stands on the ground, and it leans on its claws.
    p.haft = unit(HAFT + at(.010 * wave(u, .2), .008 * wave(u), 0))
    p.grip = HAFT_LOW + p.haft * LENGTH * .59 - at(0, 0, .027)
    p.tips = at(0, 0, -.028)
    p.hand = [.02 * breath, 0, 0]
    return p


def carried(p, swing, up=0.):
    """The maul hangs from the right hand, with the stone in front."""
    p.grip = go(np.array(about(at(.50, .06, 1.20), swing)), at(.90, .14, .47)) + at(0, 0, up)
    p.haft = unit(at(.03, .985, .15 + swing * .35))
    p.wrist = at(-.10, .05, 1)
    p.elbows["R"] = at(.75, -.65, 0)


def walk(u):
    p = Pose()
    p.hips = at(-.045 * wave(u, .08), .015 * wave(u * 2, .1), -.085 + .018 * np.cos(4 * np.pi * (u - .30)))
    p.hips_turn = [-.10, .10 * wave(u, .12), -.055 * wave(u, .05)]
    p.chest = [-.10 + .02 * wave(u * 2, .2), -.16 * wave(u, .12), .085 * wave(u, .0)]
    p.head = [.17 - .02 * wave(u * 2, .1), .05 * wave(u, .2), -.03 * wave(u)]
    p.load = [.015 + .035 * wave(u * 2, -.02), .03 * wave(u, -.10), .045 * wave(u, -.14)]
    p.load_at = at(0, 0, .010 * wave(u * 2, -.10))
    p.crown = [.05 * wave(u * 2, -.18), .05 * wave(u, -.22), .06 * wave(u * 2, -.25) + .03 * wave(u, -.2)]
    p.sway = [.10 * wave(u * 2, .5), .09 * wave(u * 2, .15), .09 * wave(u * 2, -.2)]
    p.whiskers, p.sprout = .16 * wave(u * 2, .3), .20 * wave(u * 2, .6) - .1
    p.pouch, p.coil = [.10 * wave(u * 2, .2), .09 * wave(u, .3)], [.10 * wave(u * 2, .4), .09 * wave(u, .4)]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toe = step(u, phase, .60, WALK, .17)
        p.feet[s] = [-SIDE[s] * .03, y + .02, z, heel, toe, 0]
    carried(p, .14 * wave(u, .02), .015 * wave(u * 2, .2))
    reach(p, u, .55, .42, WALK, .16, .06, (.12, -.20))
    return p


def reach(p, u, phase, down, stride, lift, ahead, rock):
    """The free hand goes along on its claws, and rocks over them."""
    y, z, _, _ = step(u, phase, down, stride, lift)
    q = ((u - phase) % 1.0) / down
    tilt = np.interp(q, [0, 1], rock) if q < 1 else keys(q, (1, rock[1]), (1 + (1 / down - 1) * .35, -.62), (1 / down, rock[0]))
    slack = np.sin(np.pi * np.clip((q - 1) / (1 / down - 1), 0, 1)) ** 2
    p.tips = at(.06, y + ahead - .85 * lift * slack, z - .012)
    p.hand = [tilt, 0, 0]
    p.curl = [.35 * slack, .40 * slack, .2 * slack]


def run(u):
    """A lope: from the left foot to the right one, over, and onto the claws of the free hand."""
    p = Pose()
    down, hand = .27, .56
    p.hips = at(-.02 * wave(u, -.10), .05 * np.cos(2 * np.pi * (u - .42)), -.115 + .060 * np.cos(2 * np.pi * (u - .60)))
    p.hips_turn = [-.24 - .10 * np.cos(2 * np.pi * (u - .60)), .12 * np.cos(2 * np.pi * (u - .10)), -.05 * np.cos(2 * np.pi * (u - .66))]
    p.chest = [-.16 - .15 * np.cos(2 * np.pi * (u - .68)), -.22 * np.cos(2 * np.pi * (u - .56)), -.10 * np.cos(2 * np.pi * (u - .66))]
    p.head = [.36 + .16 * np.cos(2 * np.pi * (u - .70)), .10 * np.cos(2 * np.pi * (u - .56)), .06 * np.cos(2 * np.pi * (u - .60))]
    p.load = [.02 + .10 * np.cos(2 * np.pi * (u - .78)), .06 * np.cos(2 * np.pi * (u - .70)), .08 * np.cos(2 * np.pi * (u - .80))]
    p.load_at = at(0, 0, .015 + .030 * np.cos(2 * np.pi * (u - .74)))
    p.crown = [.13 * np.cos(2 * np.pi * (u - .90)), .08 * np.cos(2 * np.pi * (u - .85)), .13 * np.cos(2 * np.pi * (u - .92))]
    p.sway = [.16 * wave(u, .30) + .06 * wave(u * 2), .14 * wave(u, .10) + .06 * wave(u * 2, .3), .14 * wave(u, -.10) + .06 * wave(u * 2, .6)]
    p.whiskers, p.sprout = -.35 + .18 * wave(u, .1), -.30 + .28 * wave(u, .2)
    p.pouch, p.coil = [.24 * wave(u, .5), .12 * wave(u, .3)], [.24 * wave(u, .6), .12 * wave(u, .4)]
    for s, phase in ("L", .0), ("R", .14):
        y, z, heel, toe = step(u, phase, down, RUN, .24, .70)
        p.feet[s] = [-SIDE[s] * .05, y, z, heel, toe, 0]
    carried(p, -.10 + .30 * np.cos(2 * np.pi * (u - .30)), .05 * np.cos(2 * np.pi * (u - .85)))
    reach(p, u, hand, .24, RUN, .30, .24, (.20, -.30))
    return p


HOLD = -.54  # Where the open hand holds the haft for a blow, from the grip.


def work(t):  # 2 seconds, a loop: the maul goes up over the head, and down in front.
    p, h = Pose(), WORK_HIT
    now = lambda *points: loop(t, WORK, *points)
    lands = lambda *points: looped(t, WORK, *points)
    up, back = h - .36, h + .10  # The top of the swing, and the end of the bounce.
    p.hips = lands((0, (.0, .03, -.09)), (.28, (.0, -.05, -.05)), (up, (.0, -.07, -.03)), (h, (.02, .13, -.15)),
                   (back, (.02, .12, -.135)), (1.45, (.01, .09, -.13)))
    p.hips_turn = [now((0, -.08), (up, .04), (h, -.20), (1.45, -.17)), now((0, .0), (up, -.10), (h, .14), (1.45, .11)), 0]
    p.chest = [now((0, -.08), (.28, .08), (up, .15), (h, -.30), (back, -.25), (1.45, -.24)),
               now((0, .02), (up, -.10), (h, .16), (1.45, .13)), now((0, 0), (up, .05), (h, -.05), (1.45, -.04))]
    p.head = [now((0, .10), (up, -.02), (h, .30), (back, .24), (1.45, .28)), now((0, 0), (up, .16), (h, -.22), (1.45, -.18)), 0]
    p.load = [now((0, .02), (up, .05), (h - .06, .10), (h + .06, -.13), (h + .22, .05), (h + .38, -.02), (1.6, .0)), 0,
              now((0, 0), (up, .03), (h + .08, -.05), (h + .26, .02), (1.6, 0))]
    p.crown = [now((0, .0), (up, .04), (h, .16), (h + .10, -.20), (h + .26, .10), (h + .44, -.04), (1.6, .01)), 0,
               now((0, .0), (up, -.04), (h, .14), (h + .11, -.16), (h + .28, .08), (h + .46, -.03), (1.6, .01))]
    p.sway = [now((0, .02), (h, -.12), (h + .12, .24), (h + .28, -.12), (h + .46, .05), (1.7, -.02)),
              now((0, -.03), (h, .10), (h + .14, -.20), (h + .30, .12), (h + .48, -.04), (1.7, .02)),
              now((0, .03), (h, .10), (h + .13, -.22), (h + .29, .12), (h + .47, -.05), (1.7, .02))]
    p.whiskers = now((0, 0), (up, -.10), (h, .30), (h + .14, -.25), (h + .32, .08), (1.6, 0))
    p.sprout = now((0, 0), (up, -.10), (h, .35), (h + .12, -.40), (h + .30, .15), (1.6, 0))
    p.pouch = [now((0, 0), (up, -.08), (h + .05, .22), (h + .25, -.08), (1.6, 0)), 0.]
    p.coil = [now((0, 0), (up, -.06), (h + .07, .22), (h + .28, -.08), (1.6, 0)), 0.]
    p.feet = {"L": [-.02, .20, 0, 0, 0, 0], "R": [.03, -.16, 0, now((0, .05), (up, 0), (h, .22), (1.45, .18)), 0, -.12]}
    # The lower hand, and which way the haft points from there: up beside the head, then out in front.
    low = lands((0, (-.12, .62, .77)), (.28, (.20, .63, .77)), (up, (.28, .61, .78)), (h - .20, (.13, .64, .84)), (h - .10, (-.12, .58, .83)), (h, (-.40, .44, .73)),
                (h + .07, (-.40, .43, .755)), (h + .15, (-.40, .44, .73)), (1.45, (-.40, .44, .73)))
    # Turns by about as much from each frame to the next, and fastest when it lands.
    tilt = now((0, .72), (.28, 1.42), (up, 1.78), (h - .20, 1.44), (h - .10, .78), (h, -.24), (h + .07, -.19), (h + .15, -.24), (1.45, -.24))
    aside = now((0, .60), (.28, .60), (up, .60), (h, .38), (1.45, .38))
    p.haft = unit(at(np.sin(aside) * max(np.cos(tilt), .28), np.cos(aside) * np.cos(tilt), np.sin(tilt)))
    p.grip, p.holds = low - p.haft * HOLD, HOLD
    p.wrist = lands((0, (.65, -.60, .30)), (.28, (.55, -.80, .10)), (up, (.55, -.80, -.10)), (h, (.75, -.30, .55)), (1.45, (.75, -.30, .55)))
    p.fingers = lands((0, (.70, .10, -.55)), (.28, (.95, .20, -.10)), (up, (1, .25, 0)), (h, (.15, -.25, -.95)), (1.45, (.15, -.25, -.95)))
    p.elbows = {"R": at(.85, -.30, -.45), "L": at(-.60, .45, -.60)}
    p.curl = [1.05, 1.30, 1.10]
    return p


def die(t):  # 2.2 seconds: it reels, the load pulls it over backwards, and it ends on its side.
    p = idle(0)
    fall, still = 1.12, 1.75  # When it hits the ground, and when it has come to rest.
    p.hips = curve(t, (0, p.hips), (.28, (.02, .05, -.10)), (.62, (-.03, -.10, -.04)), (.88, (-.05, -.28, -.14)), (fall, (-.06, -.42, -.21)),
                   (fall + .12, (-.06, -.44, -.15)), (still, (-.02, -.44, -.17)), (2.2, (-.02, -.44, -.17)))
    p.hips_turn = [keys(t, (0, 0), (.28, -.16), (.62, .18), (.88, .76), (fall, 1.36), (fall + .12, 1.27), (fall + .26, 1.36), (2.2, 1.36)),
                   keys(t, (0, 0), (.62, .10), (fall, .16), (2.2, .16)), keys(t, (0, 0), (.62, -.08), (fall, -.04), (2.2, -.04))]
    p.over = keys(t, (.62, 0), (fall, .12), (fall + .14, .16), (still, .90), (still + .10, .86), (2.2, .86))
    p.chest = [keys(t, (0, 0), (.28, -.22), (.62, .10), (.88, .10), (fall, .06), (fall + .14, .20), (still, .16), (2.2, .16)),
               keys(t, (0, 0), (.4, -.10), (.9, .06), (still, .10), (2.2, .10)), keys(t, (0, 0), (.62, -.10), (still, -.04), (2.2, -.04))]
    p.head = [keys(t, (0, 0), (.28, .10), (.62, .30), (.95, -.45), (fall + .06, .30), (fall + .28, .30), (still, .80), (2.2, .80)),
              keys(t, (0, p.head[1]), (.5, .0), (1.2, .20), (still, .30), (2.2, .30)), keys(t, (0, 0), (.6, .10), (1.2, -.1), (still, -.45), (2.2, -.45))]
    # The bundle stays flat on the ground when its bearer rolls over on it.
    p.load = [keys(t, (0, 0), (.28, -.10), (.62, .16), (fall, .02), (fall + .10, -.16), (fall + .3, -.08), (2.2, -.08)),
              keys(t, (0, 0), (.62, -.06), (fall, -.20), (fall + .14, -.18), (still, -.90), (still + .10, -.86), (2.2, -.86)),
              keys(t, (0, 0), (.28, .05), (.62, -.16), (fall, .0), (2.2, .0))]
    p.load_at = curve(t, (0, (0, 0, 0)), (.88, (0, 0, 0)), (fall + .1, (0, .06, .02)), (still, (.10, .06, .04)), (2.2, (.10, .06, .04)))
    p.crown = [keys(t, (0, 0), (.30, -.12), (.66, .20), (fall, .10), (fall + .12, -.25), (fall + .30, -.10), (2.2, -.12)),
               keys(t, (.66, 0), (fall - .04, -.62), (fall + .12, -.50), (still, -.24), (2.2, -.24)), keys(t, (0, 0), (.66, -.20), (fall, -.05), (fall + .12, .12), (fall + .4, .0), (2.2, 0))]
    p.sway = [keys(t, (0, 0), (.6, .10), (fall, -.15), (fall + .13, .30), (fall + .35, .05), (2.2, .05)),
              keys(t, (0, 0), (.6, -.10), (fall, -.45), (fall + .13, -.95), (fall + .35, -.85), (2.2, -.85)),
              keys(t, (0, 0), (.6, -.10), (fall, .20), (fall + .13, -.25), (fall + .35, .10), (2.2, .10))]
    p.whiskers = keys(t, (0, 0), (.6, .3), (fall, -.5), (fall + .2, .4), (1.8, .1), (2.2, .1))
    p.sprout = keys(t, (0, 0), (.6, .4), (fall, -.6), (fall + .2, .5), (1.8, .2), (2.2, .2))
    p.pouch = [keys(t, (0, 0), (.6, .3), (fall, -.4), (fall + .15, .2), (still, -.45), (2.2, -.45)), keys(t, (fall, 0), (still, .35), (2.2, .35))]
    p.coil = [keys(t, (0, 0), (.6, .3), (fall, -.4), (fall + .15, .4), (still, -1.0), (2.2, -1.0)), keys(t, (fall, 0), (still, .7), (2.2, .7))]
    # A step back that doesn't save it, a kick in the air, and its legs drop to its left.
    for s, side, late, end, yaw, knee in (("L", -1, 0., (-.29, .05, .15), .70, (-.8, .6, .25)), ("R", 1, .07, (-.36, .15, .15), .60, (-.35, .7, .75))):
        p.feet[s] = [*curve(t, (0, (0, 0, 0)), (.40 + late, (0, 0, 0)), (.60 + late, (0, -.12, .09)), (.76 + late, (side * .02, -.10, .0)),
                            (.92 + late, (side * .02, .02, .06)), (fall + .06 + late, (side * .06, .24, .40)), (fall + .40 + late, end), (2.2, end)),
                     keys(t, (0, 0), (.42 + late, .2), (.70 + late, 0), (.92 + late, 0), (fall + .1 + late, -.45), (fall + .40 + late, -.38), (2.2, -.38)),
                     0., keys(t, (.8, 0), (fall + .40, yaw), (2.2, yaw))]
        p.knees[s] = curve(t, (.7, p.knees[s]), (fall, (side * .5, .5, .7)), (fall + .40, knee), (2.2, knee))
    # The hand never lets go: the arm falls out to the side with the maul.
    p.grip = curve(t, (0, p.grip), (.30, (.94, .44, .86)), (.66, (1.00, .20, 1.12)), (.90, (1.10, -.30, .95)), (fall + .04, (1.06, -.72, .20)),
                   (fall + .14, (1.04, -.72, .27)), (fall + .26, (1.00, -.72, .175)), (still, (.78, -.60, .175)), (2.2, (.78, -.60, .175)))
    p.haft = unit(curve(t, (0, p.haft), (.30, (.10, .10, 1)), (.66, (.30, -.10, .95)), (.90, (.58, -.48, .62)), (fall + .04, (.60, -.80, .10)),
                        (fall + .14, (.58, -.80, .14)), (fall + .26, (.58, -.80, .08)), (still, (.50, -.86, .08)), (2.2, (.50, -.86, .08))))
    p.wrist = curve(t, (0, (0, -1, 0)), (.66, (-.4, -.8, .2)), (fall, (-.55, -.10, .9)), (2.2, (-.55, -.10, .9)))
    p.tips = curve(t, (0, p.tips), (.25, (0, .02, -.02)), (.62, (-.25, .10, .60)), (2.2, (-.25, .10, .60)))
    p.hand = curve(t, (0, p.hand), (.62, (.9, .1, .0)), (2.2, (.9, .1, .0)))
    p.limp = (ease((t - .52) / .50), curve(t, (.5, (-1.05, .20, 1.10)), (.88, (-1.15, -.25, .95)), (fall + .06, (-1.28, -.62, .13)), (fall + .18, (-1.28, -.62, .24)),
                                            (fall + .32, (-1.28, -.62, .13)), (2.2, (-1.28, -.62, .13))),
              curve(t, (.5, (-.6, .4, .5)), (.88, (-.7, -.1, .6)), (fall + .06, (-.88, .46, -.02)), (2.2, (-.88, .46, -.02))),
              curve(t, (.5, (0, .6, .8)), (.88, (0, .3, .9)), (fall + .06, (.05, .1, -1.)), (2.2, (.05, .1, -1.))))
    p.curl = [keys(t, (0, 0), (.62, -.25), (fall, .1), (1.8, .35), (2.2, .35)), keys(t, (0, 0), (.62, -.1), (fall, .1), (1.8, .40), (2.2, .40)),
              keys(t, (0, 0), (fall, .1), (1.8, .3), (2.2, .3))]
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "die": (die, 2.2),
    "idle": (idle, 4.0),
    "run": (run, 1.0),
    "walk": (walk, 1.0),
    "work": (work, WORK),
}


def animate(rig):
    bones.animate(rig, CLIPS, matrices)
