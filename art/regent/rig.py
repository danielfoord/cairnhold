"""The Antler Regent's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are. `animate` makes one
action per clip.

It looks along +Y, and its right side is +X. A positive pitch lifts the nose, a positive
yaw turns to its left, and a positive roll leans to its right. It has no legs: it goes on
eight groups of roots, which are numbered from the front around its right side. Each has a
`tip`, which holds the ground, and a `hem`, which bends between that and the trunk. The staff
is put where a clip wants it, and the right arm follows, and so does the left arm its hand.
"""

import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bones  # noqa: E402
from bones import FPS, TAU, ease, keys, pieces, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that roots which
# hold the ground don't slide.
RUN, WALK = 4.0, 1.6
# Seconds that each blow takes, and when it lands.
STRIKE, STRIKE_HIT = 1.1, 0.5
SWEEP, SWEEP_HIT = 1.1, 0.5
CALL, GRASP, RAISE, DIE = 2.2, 1.8, 2.2, 3.0


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --- Its body at rest, as in build.py --------------------------------------

SIDE = {"R": 1, "L": -1}
HEART, LAMP = at(0, .05, 1.96), at(.56, .40, 2.62)
SHOULDER = {s: at(x * .27, -.02, 2.26) for s, x in SIDE.items()}
ELBOW = {"R": at(.47, -.09, 1.86), "L": at(-.50, .00, 1.92)}
WRIST = {"R": at(.520, .275, 1.735), "L": at(-.66, .42, 1.99)}
BENDS = {s: unit(ELBOW[s] - (SHOULDER[s] + WRIST[s]) / 2) for s in SIDE}  # Which way elbows point.
FOOT = at(.525, .37, .0)  # Of the staff.
GRIP = at(.545, .395, 1.745)
HAFT = unit(LAMP - FOOT)
BELOW = (GRIP - FOOT) @ HAFT  # How far its foot is from the hand.
FOOT = GRIP - HAFT * BELOW
# The open hand: along its fingers, out of its palm, and towards its thumb.
V = unit(at(-.45, .85, .28))
D = at(.05, -.30, 1.)
D = unit(D - V * (D @ V))
U = np.cross(D, V)
PALM = WRIST["L"] + V * .070
KNUCKLES, JOINTS = PALM + V * .045, PALM + V * .140 + D * .012
THUMB = PALM - V * .022 + U * .046
CHIN = at(0, .335, 2.67)
# The mantle hangs on three sides: which way each goes, and where it bends.
SIDES = {"L": np.radians(-100), "B": np.radians(180), "R": np.radians(100)}
OUT = {s: at(np.sin(a), np.cos(a), 0) for s, a in SIDES.items()}
BACK = {"L": 1, "B": 0, "R": -1}  # Which way sideways is backwards.
HEIGHTS = 2.26, 1.72, 1.20, .62
DRAPE = {s: [at(np.sin(a) * w, m + np.cos(a) * d, z) for z, w, d, m in
             zip(HEIGHTS, (.31, .41, .475, .58), (.185, .28, .345, .45), (-.03, -.06, -.08, -.12))] for s, a in SIDES.items()}
# The outermost points of the antlers, by which they lie on the ground.
CROWN = [at(x * a, y, z) for x in (-1, 1) for a, y, z in (
    (.10, .02, 4.38), (.42, -.02, 4.42), (.72, .02, 4.20), (.90, -.06, 3.86), (.90, .02, 3.58), (.78, .02, 3.28))]
# Where its lower edges are, to keep them off the ground: for each side and part.
EDGES = {s: [[at(np.sin(a + b) * w * 1.08, m + np.cos(a + b) * d * 1.08, z) for b in (-.6, -.3, 0, .3, .6)] for z, w, d, m in
             ((HEIGHTS[1], .41, .28, -.06), (HEIGHTS[2], .475, .345, -.08), (.46, .60, .47, -.13))] for s, a in SIDES.items()}


def spoke(k, r, z):
    """A place on the way that a group of roots goes."""
    a = (k + .5) * TAU / 8
    return at(np.sin(a) * r, np.cos(a) * r - .06, z)


HIP, HEM, TIP, END = ([spoke(k, r, z) for k in range(8)] for r, z in ((.27, .50), (.47, .13), (.76, .045), (1.40, .008)))
AWAY = [unit(END[k] * [1, 1, 0] + [0, .06, 0]) for k in range(8)]

# Name: parent, head, tail.
BONES = {
    "root": (None, at(0, 0, 0), at(0, .3, 0)),
    "base": ("root", at(0, -.02, .50), at(0, -.02, 1.10)),
    "waist": ("base", at(0, -.02, 1.10), at(0, -.02, 1.62)),
    "chest": ("waist", at(0, -.02, 1.62), at(0, -.02, 2.30)),
    "neck": ("chest", at(0, .02, 2.34), at(0, .10, 2.66)),
    "head": ("neck", at(0, .10, 2.66), at(0, .10, 3.10)),
    "beard": ("head", CHIN, CHIN - at(0, 0, .35)),
    "wisps": ("head", at(0, .10, 3.60), at(0, .10, 3.40)),  # Lichen on the antlers.
    "heart": ("chest", HEART, HEART + at(0, 0, .15)),
    "R_upper": ("chest", SHOULDER["R"], ELBOW["R"]), "R_fore": ("R_upper", ELBOW["R"], WRIST["R"]),
    "R_sleeve": ("R_fore", ELBOW["R"] - at(0, 0, .02), ELBOW["R"] - at(0, 0, .22)),
    "staff": ("R_fore", GRIP, LAMP),  # With the hand, which never lets go.
    "flame": ("staff", LAMP - at(0, 0, .02), LAMP + at(0, 0, .13)),
    "tokens": ("staff", LAMP - at(0, 0, .17), LAMP - at(0, 0, .40)),
    "L_upper": ("chest", SHOULDER["L"], ELBOW["L"]), "L_fore": ("L_upper", ELBOW["L"], WRIST["L"]),
    "L_sleeve": ("L_fore", ELBOW["L"] - at(0, 0, .02), ELBOW["L"] - at(0, 0, .22)),
    "L_hand": ("L_fore", WRIST["L"], KNUCKLES),
    "L_fingers": ("L_hand", KNUCKLES, JOINTS), "L_claws": ("L_fingers", JOINTS, JOINTS + V * .10 + D * .05),
    "L_thumb": ("L_hand", THUMB, THUMB + V * .06 + U * .10 + D * .05),
}
for s, line in DRAPE.items():
    BONES |= {f"drape_{s}{i + 1}": (f"drape_{s}{i}" if i else "chest", line[i], line[i + 1]) for i in range(3)}
for k in range(8):
    # The tips belong to the ground, so that they don't slide between two frames.
    BONES |= {f"hem_{k + 1}": ("base", HEM[k], TIP[k]), f"tip_{k + 1}": ("root", TIP[k], END[k])}


# --- Weights ---------------------------------------------------------------

DROP = at(0, 0, .33, .33, .67, .67, 1)  # How far down a blade of lichen its points are.


def weights(v, t, part, root):
    """How much each point follows each bone. `part` has the name of its shape, and `root` which
    group of roots it belongs to and how far along its root it is."""
    label = pieces(len(v), t)
    middle = np.stack([np.bincount(label, v[:, i]) / np.bincount(label) for i in range(3)], 1)[label]
    w = {name: np.zeros(len(v)) for name in BONES}
    is_in = lambda *names: np.isin(part, names)
    lichen = np.char.startswith(part, "Fringe")
    p = v.copy()
    # What moves in one piece goes by its middle.
    stiff = is_in("Skulls", "Helmets", "Shield", "Swords", "Spears")
    p[stiff] = middle[stiff]
    p[is_in("Shield")] = .27, -.335, .60
    x, y, z = p.T

    def split(parent, child, share):
        w[child] += w[parent] * share
        w[parent] *= 1 - share

    w["base"][:] = 1
    split("base", "waist", ease((z - .86) / .50))
    split("waist", "chest", ease((z - 1.36) / .50))
    # The roots: from the trunk to the hem by height, and to the tips by how far along they are.
    sector, share = root.T
    low = ease((.62 - z) / .44) * np.where(stiff, .85, 1)
    a = np.arctan2(x, y + .06) % TAU / (TAU / 8) - .5
    for k in range(8):
        beside = np.abs((a - k + 4) % 8 - 4)
        mine = np.where(sector >= 0, sector == k, np.where(stiff, beside <= .5, ease(1 - beside)))
        w[f"hem_{k + 1}"] += w["base"] * low * mine
        split(f"hem_{k + 1}", f"tip_{k + 1}", np.maximum(ease((share - .69) / .15),
            ease((np.hypot(x, y + .06) - .62) / .22) * (sector >= 0)))
    w["base"] *= 1 - low
    # Straight from the trunk to what it bears.
    def give(names, bone):
        here = is_in(*names.split(",")) if isinstance(names, str) else names
        for name in w:
            w[name][here] = 0
        w[bone][here] = 1

    give("Skull,Mask,Beard,Antlers,Fringe antlers,Fringe beard", "head")
    split("head", "neck", is_in("Skull") * ease((2.72 - z) / .16))
    split("neck", "chest", is_in("Skull") * ease((2.44 - z) / .16))
    hangs = np.zeros(len(v))
    hangs[lichen] = np.tile(DROP, lichen.sum() // 7)
    split("head", "wisps", is_in("Fringe antlers") * hangs)
    split("head", "beard", is_in("Beard", "Fringe beard") * ease((CHIN[2] + .01 - z) / .10))
    give("Heart", "heart"), give("Flame", "flame"), give("Pole,Cage,HandRight", "staff"), give("Tokens", "staff")
    split("staff", "tokens", is_in("Tokens") * ease((LAMP[2] - .16 - z) / .05))
    give("Ribs,Torque,Brooches,Thorns", "chest")
    for s, side in SIDE.items():
        word, hand = ("Right", "staff") if s == "R" else ("Left", "L_hand")
        sleeve = is_in("Fringe arms") & (x * side > 0)
        q = np.where(sleeve[:, None], v, p)
        if sleeve.any():  # A blade goes by the arm that it hangs from.
            q[sleeve] = np.repeat(v[sleeve][::7], 7, 0)
        give(is_in("Arm" + word) | sleeve, f"{s}_upper")
        split("chest", f"{s}_upper", is_in("Body") * .55 * ease((x * side - .20) / .14) * ease((z - 2.0) / .12))
        # Its inner end stays with the shoulder.
        split(f"{s}_upper", "chest", is_in("Arm" + word) * .6 * ease((.29 - x * side) / .10))
        across = unit(unit(WRIST[s] - ELBOW[s]) + unit(ELBOW[s] - SHOULDER[s]))
        split(f"{s}_upper", f"{s}_fore", ease(((q - ELBOW[s]) @ across + .06) / .12))
        split(f"{s}_fore", hand, is_in("Arm" + word) * ease(((p - WRIST[s]) @ unit(WRIST[s] - ELBOW[s]) + .08) / .08))
        split(f"{s}_fore", f"{s}_sleeve", sleeve * hangs)
    give("HandLeft", "L_hand")
    q = p - PALM
    ahead, aside = q @ V, q @ U
    split("L_hand", "L_fore", is_in("HandLeft") * ease((-.075 - ahead) / .03))
    split("L_hand", "L_thumb", is_in("HandLeft") * ease((aside - .044 - .45 * np.maximum(ahead, -.03)) / .02))
    split("L_hand", "L_fingers", is_in("HandLeft") * ease((ahead - .034) / .028))
    split("L_fingers", "L_claws", ease((ahead - .124) / .03))
    # The mantle: by which side it is on, and how far down.
    cloak = is_in("Cloak", "Fringe mantle", "Fringe edge")
    give(cloak, "chest")
    turn = np.abs(np.arctan2(x, y + .07 + .03 * (z - 1.2)))
    back = ease((turn - np.radians(108)) / np.radians(58))
    for s in SIDES:
        mine = back if s == "B" else (1 - back) * (x * OUT[s][0] > 0)
        w[f"drape_{s}1"] += w["chest"] * cloak * mine * ease((HEIGHTS[0] + .06 - z) / .16)
        split(f"drape_{s}1", f"drape_{s}2", ease((HEIGHTS[1] + .16 - z) / .32))
        split(f"drape_{s}2", f"drape_{s}3", ease((HEIGHTS[2] + .16 - z) / .32))
    w["chest"] *= 1 - cloak * ease((HEIGHTS[0] + .06 - z) / .16)
    # Moss goes with what it grows on.
    moss = np.char.startswith(part, "Moss")
    ground = np.flatnonzero(~moss & ~lichen)
    tree = KDTree(len(ground))
    for i in ground:
        tree.insert(v[i], i)
    tree.balance()
    of = np.array([tree.find(q)[1] for q in v[moss][::4]]).repeat(4)
    for name in w:
        w[name][moss] = w[name][of]
    # The game takes four bones for a point.
    names = list(w)
    every = np.stack([w[n] for n in names])
    every[every < np.sort(every, 0)[-4]] = 0
    return dict(zip(names, every / every.sum(0)))


def attach(rig, ob, part, root):
    bones.attach(rig, ob, part, lambda v, t, part: weights(v, t, part, root))


def make_rig():
    return bones.make_rig(BONES)


# --- Posing ----------------------------------------------------------------

def moved(by):
    m = np.eye(4)
    m[:3, 3] = by
    return m


def turned(axis, angle, about=(0, 0, 0)):
    m = np.array(Matrix.Rotation(angle, 4, Vector(axis)))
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


def swung(a, b, share=1.):
    """The shortest turn that takes one direction to another, or a share of it."""
    q = Vector(a).rotation_difference(Vector(b))
    return np.array(Quaternion().slerp(q, share).to_matrix())


def placed(turn, from_, to):
    m = np.eye(4)
    m[:3, :3] = turn
    return moved(to) @ m @ moved(-np.asarray(from_))


def scaled(m, center, by):
    return m @ moved(center) @ np.diag([by, by, by, 1.]) @ moved(-center)


def bent(points, start, end, pole):
    """Two bones from a socket that put a joint at `end`, bent towards the pole: a move for each."""
    a, b, c = points
    one, two = np.linalg.norm(b - a), np.linalg.norm(c - b)
    way = end - start
    far = np.clip(np.linalg.norm(way), abs(one - two) + .02, (one + two) * .998)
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
    share = .5 * angle * min((np.pi - abs(angle)) / .9, 1)  # Half a turn is the same either way.
    return turned(way, share, go(m, joint)) @ m


class Pose:
    """What the body does at one moment. Turns are pitch, yaw and roll in radians."""

    def __init__(self):
        self.base_at, self.base = at(0, 0, 0), [0., 0., 0.]
        self.waist, self.chest, self.neck, self.head = ([0., 0., 0.] for _ in range(4))
        self.beard = [0., 0.]  # Forward and to the right.
        self.wisps = at(0, 0, 0)  # How far the ends of its lichen are from where they hang.
        self.sleeves, self.tokens = {s: at(0, 0, 0) for s in SIDE}, [0., 0.]
        self.heart = self.flame = 1.  # How large.
        # The staff: where the hand is, which way the lantern is from there, and if need be which way the wrist is.
        self.grip, self.haft, self.wrist = GRIP, HAFT, None
        # The open hand: where its palm is, which way its fingers point, and which way the palm faces.
        self.palm, self.point, self.face = PALM, V, D
        self.curl = [0., 0., 0.]  # Fingers, their claws, and the thumb.
        self.elbows = dict(BENDS)
        self.shrug = {s: at(0, 0, 0) for s in SIDE}
        # For each side of the mantle, how far out its three parts swing, and how far sideways.
        self.drape = {s: [0., 0., 0.] for s in SIDES}
        self.aside = {s: [0., 0., 0.] for s in SIDES}
        self.stiff = 0.  # How much the mantle goes with the chest, not straight down.
        # Of each group of roots: how far its tips are from where they rest, and how far their ends
        # are up, or, if that is below 0, their inner parts. Then how far the hem is from where it would be.
        self.tips, self.lift, self.hems = [at(0, 0, 0)] * 8, [0.] * 8, [at(0, 0, 0)] * 8


def torso(pose):
    joint = {name: b[1] for name, b in BONES.items()}
    m = {"root": np.eye(4)}
    m["base"] = moved(pose.base_at) @ about(joint["base"], *pose.base)
    for name, turn in ("waist", pose.waist), ("chest", pose.chest), ("neck", pose.neck), ("head", pose.head):
        m[name] = m[BONES[name][0]] @ about(joint[name], *turn)
    if pose.stiff:  # When it falls, its antlers meet the ground.
        neck = m["neck"]
        nod = lambda more: neck @ about(joint["head"], pose.head[0] - more, *pose.head[1:])
        m["head"] = nod(first(lambda more: min(go(nod(more), p)[2] for p in CROWN) - .035, 0., 1.2))
    return m


DOWN = at(0, 0, -1)


def hanging(m, share):
    """The turn of something that hangs from this by its own weight."""
    turn = m[:3, :3]
    return swung(turn @ DOWN, DOWN, share) @ turn


def draped(m, pose, s):
    """Three bones that hang on one side of the trunk, and lie on it if it leans that way."""
    chest, trunk = m["chest"], unit(go(m["base"], at(0, -.02, .8)) - go(m["chest"], at(0, -.02, 2.2)))
    ahead = chest[:3, :3] @ at(0, 1, 0) * [1, 1, 0] - trunk * [1, 1, 0] * .5
    ahead = unit(ahead)
    right = np.cross(ahead, at(0, 0, 1))
    f, r = trunk @ ahead, trunk @ right
    if s == "B":
        f, r = f if f < 0 else f * .15, r * .8
    else:
        f, r = f * .6, r if r * OUT[s][0] > 0 else r * .2
    upright = np.stack([right, ahead, at(0, 0, 1)], 1)
    down = f * ahead + r * right + DOWN * np.sqrt(max(1 - f * f - r * r, .01))
    free, along = (Matrix(x.tolist()).to_quaternion() for x in (swung(DOWN, unit(down)) @ upright, chest[:3, :3]))
    here = go(chest, DRAPE[s][0])
    made, least = [], pose.stiff
    for i in range(3):
        def part(share, more=0.):
            turn = np.array(free.slerp(along, share).to_matrix())
            out, across = turn @ OUT[s], turn @ np.cross(at(0, 0, 1), OUT[s])
            swing = turned(np.cross(turn @ DOWN, out), pose.drape[s][i] + more) @ turned(np.cross(turn @ DOWN,
                across), pose.aside[s][i])
            flat = turned(at(0, 0, 1), .9 * BACK[s] * pose.stiff)[:3, :3]  # On the ground it falls open.
            return placed(swing[:3, :3] @ turn @ flat, DRAPE[s][i], here)

        # When the ground is in its way it lies more along the trunk, and then flat below that.
        height = lambda share, more=0.: min(go(part(share, more), q)[2] for q in EDGES[s][i]) - .03
        if height(1.) >= 0:
            least = max(least, first(lambda n: height(n), least, 1.))
            made.append(part(least))
        else:
            least = 1.
            made.append(part(1., first(lambda n: height(1., n), 0., -1.1)))
        here = go(made[-1], DRAPE[s][i + 1])
    return made


def first(height, a, b):
    """The first value on the way from one to another for which something is not below 0."""
    if height(a) >= 0:
        return a
    for _ in range(14):
        a, b = (a, (a + b) / 2) if height((a + b) / 2) >= 0 else ((a + b) / 2, b)
    return b


def rooted(m, tip, k, more):
    """The part between the trunk and the tips. It arches when they are close, and stretches when they are far."""
    a, b, c = HIP[k], HEM[k], TIP[k]
    start, end = go(m["base"], a), go(tip, c)
    share = np.linalg.norm(b - a) / (np.linalg.norm(b - a) + np.linalg.norm(c - b))
    was, now = np.linalg.norm(c - a), np.linalg.norm(end - start)
    sag = b - (a + (c - a) * share)
    turn = m["base"][:3, :3]
    slack = max(was - now, 0)
    arch = .20 * (1 - np.exp(-3.5 * slack**2 / (slack + .08)))
    middle = start + (end - start) * share + turn @ sag * min(was / max(now, 1e-6),
        1.) ** 2 + (turn @ AWAY[k] * .35 + [0, 0, .8]) * arch + more
    middle[2] = max(middle[2], .145)  # It is that thick there.
    one = swung(turn @ (b - a), middle - start) @ turn
    two = swung(tip[:3, :3] @ (c - b), end - middle) @ tip[:3, :3]
    both = Matrix(one.tolist()).to_quaternion().slerp(Matrix(two.tolist()).to_quaternion(), .5)
    return placed(np.array(both.to_matrix()), b, middle)


def held(shoulder, s, hand):
    """A hand that is out of reach: the shoulder comes a little closer, and then the hand does."""
    way = go(hand, WRIST[s]) - shoulder[s]
    far = np.linalg.norm(way) - .995 * (np.linalg.norm(ELBOW[s] - SHOULDER[s]) + np.linalg.norm(WRIST[s] - ELBOW[s]))
    if far <= 0:
        return hand
    give = .06 * (1 - np.exp(-far / .06))
    shoulder[s] = shoulder[s] + unit(way) * give
    return moved(-unit(way) * (far - give)) @ hand


def matrices(pose, exact=False):
    """Where each bone is, as a move from its rest position. `exact` gives how far each hand is from where it should be too."""
    m = torso(pose)
    head = m["head"]
    m["beard"] = placed(hanging(head, .75) @ about((0, 0, 0), pose.beard[0], 0, -pose.beard[1])[:3, :3], CHIN, go(head, CHIN))
    drop = at(0, 0, -.17)
    m["wisps"] = moved(drop - head[:3, :3] @ drop + pose.wisps) @ head
    m["heart"] = scaled(m["chest"], HEART, pose.heart)

    haft = unit(pose.haft)
    shoulder = {s: go(m["chest"], SHOULDER[s]) + pose.shrug[s] for s in SIDE}
    back = pose.wrist
    if back is None:  # The hand holds it from where the elbow is.
        back = shoulder["R"] + unit(pose.elbows["R"]) * .30 - pose.grip
    back = unit(back - haft * (back @ haft))
    rest_back = WRIST["R"] - GRIP
    rest_back = unit(rest_back - HAFT * (rest_back @ HAFT))
    m["staff"] = held(shoulder, "R", framed((HAFT, rest_back, np.cross(HAFT, rest_back)),
        (haft, back, np.cross(haft, back)), GRIP, pose.grip))
    m["flame"] = scaled(m["staff"], LAMP - at(0, 0, .02), pose.flame)
    top = LAMP - at(0, 0, .17)
    m["tokens"] = placed(hanging(m["staff"], .85 * (1 - pose.stiff)) @ about((0, 0, 0), pose.tokens[0], 0,
        -pose.tokens[1])[:3, :3], top, go(m["staff"], top))
    ahead = unit(pose.point)
    face = unit(pose.face - ahead * (pose.face @ ahead))
    m["L_hand"] = held(shoulder, "L", framed((V, D, U), (ahead, face, np.cross(face, ahead)), PALM, pose.palm))
    m["L_fingers"] = m["L_hand"] @ turned(np.cross(V, D), pose.curl[0], KNUCKLES)
    m["L_claws"] = m["L_fingers"] @ turned(np.cross(V, D), pose.curl[1], JOINTS)
    m["L_thumb"] = m["L_hand"] @ turned(np.cross(U, D * .6 + V * .4), pose.curl[2], THUMB)
    short = {}
    for s, hand in ("R", "staff"), ("L", "L_hand"):
        end = go(m[hand], WRIST[s])
        m[f"{s}_upper"], fore = bent((SHOULDER[s], ELBOW[s], WRIST[s]), shoulder[s], end, pose.elbows[s])
        short[s] = np.linalg.norm(go(m[hand], GRIP if s == "R" else PALM) - (pose.grip if s == "R" else pose.palm))
        m[f"{s}_fore"] = fore = half_turned(fore, m[hand], ELBOW[s], WRIST[s])
        m[f"{s}_sleeve"] = moved(drop - fore[:3, :3] @ drop + pose.sleeves[s]) @ fore
    for s in SIDES:
        for i, move in enumerate(draped(m, pose, s)):
            m[f"drape_{s}{i + 1}"] = move
    for k in range(8):
        axis = np.cross(AWAY[k], at(0, 0, 1))
        up = at(0, 0, .28 * max(np.sin(pose.lift[k]), 0))  # What is inside of where it turns goes down.
        tip = moved(pose.tips[k] + up) @ turned(axis, pose.lift[k], TIP[k] if pose.lift[k] > 0 else END[k])
        m[f"tip_{k + 1}"], m[f"hem_{k + 1}"] = tip, rooted(m, tip, k, pose.hems[k])
    m = {name: Matrix(x.tolist()) for name, x in m.items()}
    return (m, short) if exact else m


# --- Clips -----------------------------------------------------------------

def loop(t, length, *points):
    """A smooth curve through (time, value) points that ends as it begins."""
    before, after = [(a - length, b) for a, b in points], [(a + length, b) for a, b in points]
    return keys(t, *before, *points, *after)


def curve(t, *points):
    return at(*[keys(t, *[(a, b[i]) for a, b in points]) for i in range(len(points[0][1]))])


def round_(k):
    """Its place from the front on its own side, from 0 to 3, and that side."""
    return (k, 1) if k < 4 else (7 - k, -1)


def crawl(p, u, stride, down, gap, lift, ahead, wide):
    """The roots reach forwards, take hold and drag, in waves from front to back, the left side half
    a cycle after the right. On the ground they go back as fast as the body goes forward."""
    for k in range(8):
        n, side = round_(k)
        q = (u - n * gap - (0 if side > 0 else .5)) % 1.0
        reach, middle = stride * down, ahead * (1 - n / 1.5)
        if q < down:
            p.tips[k] = at(0, middle + reach * (.5 - q / down), 0)
            continue
        s = (q - down) / (1 - down)
        speed = -stride * (1 - down)  # They leave and land at the speed of the ground.
        y = (2*s**3 - 3*s**2 + 1) * -reach / 2 + (s**3 - 2*s**2 + s) * speed + (3*s**2 - 2*s**3) * reach / 2 + (s**3 - s**2) * speed
        air = np.sin(np.pi * s) ** 1.3
        clear = .040 * ease(s * 16) * ease((1 - s) * 16)  # Off the ground before it slides on it.
        p.tips[k] = at(side * wide[n] * air, middle + y, lift * (1 - .16 * n) * air + clear)
        # The inner part comes up first and the ends trail. Then they are flung out, and land.
        p.lift[k] = keys(s, (0, 0), (.34, -.36), (.60, -.06), (.80, .24), (1, 0))


def breathing(p, u, beats):
    """The ember beats, twice in quick succession and then not for a while."""
    q = (u * beats) % 1.0
    p.heart = 1 + .10 * np.exp(-((q - .12) / .07) ** 2) + .07 * np.exp(-((q - .36) / .09) ** 2)
    p.flame = 1 + .05 * wave(u * beats * 2, .3) + .04 * wave(u * beats * 3, .1)


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    breath = wave(u * 2 - .25)
    p.base_at = at(.010 * wave(u), .006 * wave(u, .3), .006 * breath)
    p.base = [.006 * wave(u, .2), .018 * wave(u, .05), .010 * wave(u)]
    p.waist = [-.010 + .008 * wave(u, .1), .022 * wave(u, -.02), .012 * wave(u, -.05)]
    p.chest = [.004 + .022 * breath, .026 * wave(u, -.08), .012 * wave(u, -.12)]
    p.neck = [-.010 * breath, .030 * wave(u, -.12), 0]
    look = loop(t, 4, (0, .02), (.6, .17), (1.5, .19), (2.2, -.05), (2.8, -.20), (3.5, -.14))
    p.head = [-.025 + .020 * wave(u, .4) - .010 * breath, look, .035 * wave(u, .3)]
    breathing(p, u, 3)
    p.beard = [.05 * wave(u * 2, .1), .06 * wave(u, .1)]
    p.wisps = at(.030 * wave(u, .15), .022 * wave(u * 2, .4), 0)
    p.tokens = [.05 * wave(u * 2, .2), .06 * wave(u * 3, .5)]
    for s, late in ("R", .1), ("L", .35):
        p.sleeves[s] = at(.018 * wave(u, late), .016 * wave(u * 2, late), 0)
    for s, late in ("L", .0), ("B", .15), ("R", .32):
        p.drape[s] = [.020 + .014 * wave(u * 2, late - i * .10) + (.012 + .016 * i) * wave(u, late - i * .12) for i in range(3)]
        p.aside[s] = [.014 * wave(u, late + .2 - i * .1) * (1 + i) for i in range(3)]
    # The staff stands on the ground.
    p.haft = unit(HAFT + at(.012 * wave(u, .02), .008 * wave(u, .25), 0))
    p.grip = FOOT + p.haft * BELOW
    p.palm = PALM + at(.012 * wave(u, .3), .015 * wave(u, .1), .022 * wave(u * 2, -.32))
    p.face = D + at(.10 * wave(u, .2), .10 * wave(u * 2, .1), 0)
    p.curl = [.06 + .10 * wave(u, .05), .10 + .10 * wave(u, -.05), .06 * wave(u, .1)]
    # Now one group of roots shifts, and then another. Meanwhile some ends feel about.
    for k, (out, back, far) in {0: (.3, 2.6, .07), 2: (1.5, 3.5, .06), 3: (.9, 2.9, -.05), 5: (.1, 2.0, .07),
        6: (1.2, 3.2, .06)}.items():
        there = loop(t, 4, (out, 0), (out + .55, 1), (back, 1), (back + .55, 0))
        up = sum(np.sin(np.pi * np.clip(((t - when) % 4) / .55, 0, 1)) ** 2 for when in (out, back))
        p.tips[k] = AWAY[k] * far * there + at(0, 0, .035 * up)
        p.lift[k] = .10 * up
    for k, late in (1, 0), (4, .45), (7, .7):
        p.lift[k] = .075 * max(wave(u, late), 0) ** 2
    return p


GUARD_GRIP, GUARD_HAFT = at(.52, .74, 1.76), unit(at(-.06, .40, .91))
GUARD_PALM, GUARD_POINT, GUARD_FACE = at(-.60, .66, 1.72), unit(at(.05, .90, .30)), unit(at(.55, .20, .50))


def guard():
    """Leaning in, with the staff before it. Blows begin and end here."""
    p = Pose()
    p.base_at, p.base = at(0, .08, -.02), [-.09, .06, 0]
    p.waist, p.chest = [-.09, .06, 0], [-.09, .10, .02]
    p.neck, p.head = [.05, -.06, 0], [.10, -.13, -.02]
    p.grip, p.haft = GUARD_GRIP, GUARD_HAFT
    p.palm, p.point, p.face = GUARD_PALM, GUARD_POINT, GUARD_FACE
    p.curl = [.25, .35, .15]
    p.drape = {"L": [.07, .05, .04], "B": [.03, .03, .03], "R": [.08, .06, .05]}
    p.beard = [.05, 0.]
    # The front ones are set wide, and the back ones push.
    p.tips = [AWAY[k] * (.08, .05, .02, .06)[round_(k)[0]] for k in range(8)]
    return p


def ready(t):  # 2.4 seconds, a loop.
    p, u = guard(), t / 2.4
    breath = 1 - np.cos(TAU * u)
    p.base_at = p.base_at + at(.025 * wave(u), .012 * breath, -.010 * breath)
    p.base = [p.base[0] - .008 * breath, p.base[1] + .020 * wave(u), .014 * wave(u)]
    p.waist = [p.waist[0] - .006 * breath, p.waist[1] + .018 * wave(u, -.06) + .0066, .0]
    p.chest = [p.chest[0] + .012 * breath, p.chest[1] + .020 * wave(u, -.1) + .0118, p.chest[2] + .010 * wave(u)]
    p.head = [p.head[0] - .012 * breath, p.head[1] - .045 * wave(u, -.08) - .0217, p.head[2] - .010 * wave(u)]
    p.heart, p.flame = 1 + .045 * breath, 1 + .05 * breath + .03 * wave(u * 3)
    p.beard = [p.beard[0] + .05 * wave(u * 2, 0), .05 * wave(u)]
    p.wisps, p.tokens = at(.025 * wave(u), .020 * wave(u * 2), 0), [.06 * wave(u * 2), .06 * wave(u)]
    p.sleeves = {s: at(.012 * wave(u), .012 * wave(u * 2), 0) for s in SIDE}
    for s, late in ("L", .1), ("B", .3), ("R", .5):
        p.drape[s] = [x + .010 * (1 + i) * (wave(u, late - .1 * i) - wave(0, late - .1 * i)) for i, x in enumerate(p.drape[s])]
    p.grip = p.grip + at(.012 * wave(u), .020 * breath, -.012 * breath)
    p.haft = unit(p.haft + at(.02 * wave(u, 0), .012 * breath, 0))
    p.palm = p.palm + at(.020 * wave(u), .018 * breath, .020 * breath)
    p.curl = [p.curl[0] - .06 * breath, p.curl[1] + .05 * breath, p.curl[2]]
    for k in range(8):
        p.lift[k] = .05 * max(wave(u, -.13 * k) - max(wave(0, -.13 * k), 0) * np.cos(np.pi * u) ** 2,
            0) ** 2 if k % 3 == 1 else 0.
    return p


def walk(u):
    """It leans on its staff, which stands on the ground for half of the cycle."""
    p = Pose()
    pull = wave(u * 2, -.02)  # Each side heaves it on.
    p.base_at = at(-.045 * wave(u, .02), .030 * pull, .035 + .016 * wave(u * 2, .20))
    p.base = [-.05 - .018 * wave(u * 2, .1), .07 * wave(u, .05), -.045 * wave(u, .02)]
    p.waist = [-.05 - .016 * wave(u * 2, .02), .05 * wave(u, .0), .030 * wave(u, -.03)]
    p.chest = [-.035 + .020 * wave(u * 2, -.08), .05 * wave(u, -.06), .030 * wave(u, -.08)]
    p.neck = [.04 - .012 * wave(u * 2, -.10), -.05 * wave(u, -.05), 0]
    p.head = [.07 - .020 * wave(u * 2, -.16), -.07 * wave(u, -.06), -.020 * wave(u, -.1)]
    breathing(p, u, 1)
    p.beard, p.wisps = [.03 + .07 * wave(u * 2, -.2), .09 * wave(u, -.12)], at(.045 * wave(u, -.15),
        -.05 + .03 * wave(u * 2, -.25), 0)
    p.tokens = [-.10 + .12 * wave(u * 2, -.1), .12 * wave(u, .1)]
    p.sleeves = {s: at(.02 * wave(u, -.2), -.04 + .02 * wave(u * 2, -.3), 0) for s in SIDE}
    for s, late in ("L", .0), ("B", .12), ("R", .5):
        p.drape[s] = [(.06, .10,
            .15)[i] * (1.2 if s == "B" else .8) + .035 * (1 + i) * wave(u * (2 if s == "B" else 1),
            late - .12 * i) for i in range(3)]
        p.aside[s] = [BACK[s] * .05 * (1 + i) + .025 * (1 + i) * wave(u, -.10 - .10 * i) for i in range(3)]
    crawl(p, u, WALK, 16 / 30, 4 / 30, .17, .09, (.03, .10, .10, .04))
    # The foot of the staff comes down in front, and stays there while the body goes past.
    down = 16 / 30
    q, reach = (u - 14 / 30) % 1.0, WALK * down
    if q < down:
        foot = at(.74, .62 - reach * q / down, .0)
    else:
        s = (q - down) / (1 - down)
        speed = -WALK * (1 - down)
        y = (2*s**3 - 3*s**2 + 1) * -reach + (s**3 - 2*s**2 + s) * speed + (s**3 - s**2) * speed
        foot = at(.74 + .05 * np.sin(np.pi * s), .62 + y, .22 * np.sin(np.pi * s ** .9) ** 1.2)
    hand = at(.64, .50 + (foot[1] - .20) * .42, 1.72) + at(0, 0, foot[2] * .8)
    p.haft = unit(hand - foot)
    p.grip = foot + p.haft * BELOW
    chest = torso(p)["chest"]
    p.palm = go(chest, at(-.60, .42 + .13 * wave(u, .30), 1.86 + .04 * wave(u * 2, .2)))
    p.point, p.face = unit(at(-.25, .85, .10 + .2 * wave(u, .25))), unit(at(.35, -.10, .75))
    p.curl = [.18 + .12 * wave(u, .2), .25 + .12 * wave(u, .1), .1]
    return p


def run(u):
    """It leans in and glides, and its roots haul it along. The lantern goes first."""
    p = Pose()
    pull = wave(u * 2, -.06)
    p.base_at = at(-.040 * wave(u, .0), .045 * pull, .055 + .028 * wave(u * 2, .16))
    p.base = [-.21 - .030 * wave(u * 2, .08), .10 * wave(u, .02), -.050 * wave(u, .0)]
    p.waist = [-.15 - .028 * wave(u * 2, .0), .06 * wave(u, -.04), .035 * wave(u, -.05)]
    p.chest = [-.09 + .030 * wave(u * 2, -.08), .06 * wave(u, -.09), .035 * wave(u, -.10)]
    p.neck = [.12 - .015 * wave(u * 2, -.10), -.07 * wave(u, -.06), 0]
    p.head = [.21 - .030 * wave(u * 2, -.16), -.09 * wave(u, -.08), -.03 * wave(u, -.1)]
    breathing(p, u, 1)
    p.beard, p.wisps = [-.45 + .13 * wave(u * 2, -.22), .14 * wave(u, -.12)], at(.05 * wave(u, -.15),
        -.115 + .035 * wave(u * 2, -.25), .02)
    p.tokens = [-.40 + .16 * wave(u * 2, -.1), .16 * wave(u, .1)]
    p.sleeves = {s: at(.02 * wave(u, -.2), -.11 + .03 * wave(u * 2, -.3), .02) for s in SIDE}
    for s, late in ("L", .0), ("B", .15), ("R", .5):
        n = 2 if s == "B" else 1
        p.drape[s] = [(.20, .42, .60)[i] * (1. if s == "B" else .55) + (.05, .09, .15)[i] * wave(u * n,
            late - .15 * i) for i in range(3)]
        p.aside[s] = [BACK[s] * (.20, .38, .50)[i] + (.03, .07, .12)[i] * wave(u * (3 - n), -.10 - .13 * i) for i in range(3)]
    crawl(p, u, RUN, 7 / 30, 4 / 30, .30, .10, (.05, .16, .16, .06))
    chest = torso(p)["chest"]
    p.grip = go(chest, at(.66, .50, 1.98)) + at(0, .02 * wave(u * 2, .2), .02 * wave(u * 2, .1))
    p.haft = unit(at(-.20 + .05 * wave(u, .1), .66 + .04 * wave(u * 2, .0), .74))
    p.palm = go(chest, at(-.58, .50 + .12 * wave(u, .32), 1.84 + .05 * wave(u * 2, .2)))
    p.point, p.face = unit(at(-.22, .90, -.05 + .20 * wave(u, .25))), unit(at(.75, .10, -.45))
    p.curl = [.10 + .22 * wave(u, .2), .25 + .22 * wave(u, .1), .1]
    p.elbows["L"] = at(-.75, -.45, -.35)
    return p


def headed(way, tilt):
    """A direction: how far to the right of straight ahead, and how far above level."""
    return at(np.sin(way) * np.cos(tilt), np.cos(way) * np.cos(tilt), np.sin(tilt))


def stepped(p, t, k, *points, high=.15):
    """A group of roots goes from place to place: (when it lets go, when it lands, where). If not
    `high` they stay on the ground."""
    g = p.tips[k]
    for begin, end, to in points:
        s = np.clip((t - begin) / (end - begin), 0, 1)
        air = np.sin(np.pi * s)
        far = np.linalg.norm((to - g)[:2])
        up = high * air * min(far * 4, 1) + .27 * high * ease(s * 9) * ease((1 - s) * 9)
        g = g * [1, 1, 0] + (to - g * [1, 1, 0]) * ease((s - .06) / .88) + at(0, 0, up)
        if high and 0 < s < 1:
            p.lift[k] = keys(s, (0, 0), (.4, -.20), (.75, .18), (1, 0))
    p.tips[k] = g


def swinging(p, t, *points):
    """The mantle after a sudden move: (when, how far its ends swing out). The upper parts go first."""
    for s in SIDES:
        rest = p.drape[s]
        p.drape[s] = [rest[i] + keys(t - .045 * i, *points) * (.45, .80, 1.1)[i] * (1 if s == "B" else .6) for i in range(3)]


def strike(t):  # Over the head, and down in front with the lantern.
    p, h, end = guard(), STRIKE_HIT, STRIKE
    k = lambda *points: keys(t, *points)
    p.base_at = curve(t, (0, p.base_at), (.10, (.02, .0, -.05)), (.26, (.0, -.08, .05)), (h, (-.02, .30, -.12)),
        (.60, (-.02, .31, -.10)), (.76, (-.02, .27, -.09)), (end, p.base_at))
    p.base = [k((0, -.09), (.11, -.05), (.26, .10), (h, -.20), (.60, -.18), (.76, -.17), (end, -.09)),
        k((0, .06), (.26, -.16), (h, .12), (.76, .11), (end, .06)), k((0, 0), (.26, -.07), (h, .02), (end, 0))]
    p.waist = [k((0, -.09), (.11, -.04), (.26, .13), (h, -.27), (.60, -.24), (.76, -.23), (end, -.09)),
        k((0, .06), (.26, -.20), (h, .14), (.76, .13), (end, .06)), k((0, 0), (.26, -.08), (h, .03), (end, 0))]
    p.chest = [k((0, -.09), (.11, -.02), (.26, .15), (h, -.24), (.60, -.20), (.76, -.20), (end, -.09)),
        k((0, .10), (.26, -.26), (h, .20), (.76, .18), (end, .10)), k((0, .02), (.26, -.09), (h, .05), (end, .02))]
    p.neck = [k((0, .05), (.26, -.04), (h, .18), (.76, .16), (end, .05)), k((0, -.06), (.26, .22), (h, -.12), (end, -.06)), 0]
    p.head = [k((0, .10), (.26, -.03), (h, .22), (.60, .12), (.76, .18), (end, .10)), k((0, -.13), (.26, .28),
        (h, -.22), (.76, -.20), (end, -.13)), k((0, -.02), (.26, -.03), (h, -.06), (end, -.02))]
    p.grip = curve(t, (0, p.grip), (.12, (.70, .42, 2.10)), (.25, (.74, -.10, 2.52)), (.34, (.74, .54, 2.55)),
        (.42, (.58, 1.08, 1.98)), (h, (.38, 1.24, 1.26)), (.57, (.36, 1.23, 1.35)), (.68, (.36, 1.20, 1.28)),
        (.78, (.38, 1.16, 1.30)), (end, p.grip))
    tilt = k((0, 1.15), (.12, 1.55), (.25, 2.05), (.34, 1.44), (.42, .56), (h, -.34), (.57, -.21), (.68, -.30),
        (.78, -.24), (end, 1.15))
    aside = k((0, -.06), (.12, .24), (.25, .46), (.34, .30), (.42, .05), (h, -.18), (.78, -.16), (end, -.06))
    p.haft = unit(at(aside, np.cos(tilt), np.sin(tilt)))
    p.palm = curve(t, (0, p.palm), (.13, (-.74, .70, 1.95)), (.26, (-.86, .55, 2.20)), (h, (-.94, .45, 1.62)),
        (.62, (-.92, .30, 1.48)), (.80, (-.88, .42, 1.50)), (end, p.palm))
    p.point = unit(curve(t, (0, p.point), (.26, (-.45, .75, .55)), (h, (-.70, .10, .10)), (.80, (-.60, .45, .10)),
        (end, p.point)))
    p.face = unit(curve(t, (0, p.face), (.26, (.55, .55, .20)), (h, (.20, .30, -.80)), (.80, (.30, .20, -.70)), (end, p.face)))
    p.curl = [k((0, .25), (.26, -.10), (h, .65), (.80, .50), (end, .25)), k((0, .35), (.26, .10), (h, .70),
        (.80, .55), (end, .35)), k((0, .15), (.26, -.1), (h, .4), (end, .15))]
    p.elbows["R"] = curve(t, (0, BENDS["R"]), (.26, (.90, -.35, .10)), (h, (.90, -.25, .30)), (.78, (.90, -.20, .30)),
        (end, BENDS["R"]))
    p.shrug["R"] = curve(t, (0, (0, 0, 0)), (.26, (0, 0, .05)), (h, (0, .04, -.02)), (.78, (0, .03, 0)), (end, (0, 0, 0)))
    p.flame, p.heart = k((0, 1), (.26, .90), (h, 1.40), (.75, 1.12), (end, 1)), k((0, 1), (.30, .95), (h, 1.14), (end, 1))
    p.beard = [k((0, .05), (.26, -.15), (h, .20), (.62, .45), (.80, .05), (end, .05)), 0.]
    p.wisps = curve(t, (0, (0, 0, 0)), (.30, (0, .06, 0)), (.46, (0, -.12, .02)), (.60, (0, .10, 0)),
        (.80, (0, -.03, 0)), (end, (0, 0, 0)))
    p.tokens = [k((0, 0), (.26, .4), (h, -.9), (.64, .6), (.84, -.2), (end, 0)), 0.]
    p.sleeves = {s: curve(t, (0, (0, 0, 0)), (.44, (0, -.07, .02)), (.60, (0, .06, 0)), (.80, (0, -.02, 0)),
        (end, (0, 0, 0))) for s in SIDE}
    swinging(p, t, (0, 0), (.24, .02), (h, .34), (.64, .40), (.86, .08), (end, 0))
    for n in 0, 7:  # It treads forward with the blow.
        stepped(p, t, n, (.20, .46, p.tips[n] + at(0, .24, 0)), (.78, 1.04, p.tips[n]))
    return p


def sweep(t):  # From its left across the front, at the height of a person's chest.
    p, h, end = guard(), SWEEP_HIT, SWEEP
    k = lambda *points: keys(t, *points)
    p.base_at = curve(t, (0, p.base_at), (.30, (-.05, .0, -.10)), (h, (.0, .22, -.10)), (.66, (.05, .22, -.08)), (end, p.base_at))
    p.base = [k((0, -.09), (.30, -.04), (h, -.15), (.70, -.13), (end, -.09)), k((0, .06), (.32, .32), (h, .06),
        (.66, -.16), (end, .06)), k((0, 0), (.32, -.05), (h, .03), (.66, .05), (end, 0))]
    p.waist = [k((0, -.09), (.30, -.07), (h, -.16), (.70, -.14), (end, -.09)), k((0, .06), (.33, .34), (h, .04),
        (.67, -.15), (end, .06)), k((0, 0), (.32, -.06), (h, .04), (.66, .06), (end, 0))]
    p.chest = [k((0, -.09), (.30, -.10), (h, -.17), (.70, -.13), (end, -.09)), k((0, .10), (.34, .42), (h, .06),
        (.68, -.12), (end, .10)), k((0, .02), (.32, -.06), (h, .06), (.66, .08), (end, .02))]
    p.neck = [k((0, .05), (h, .12), (end, .05)), k((0, -.06), (.32, -.34), (h, -.04), (.68, .14), (end, -.06)), 0]
    p.head = [k((0, .10), (.30, .08), (h, .18), (end, .10)), k((0, -.13), (.32, -.50), (h, -.08), (.68, .20),
        (end, -.13)), k((0, -.02), (.32, .02), (h, -.05), (end, -.02))]
    p.grip = curve(t, (0, p.grip), (.20, (.16, .90, 1.78)), (.32, (-.02, .92, 1.58)), (.40, (.06, 1.02, 1.55)),
        (h, (.44, 1.14, 1.55)), (.60, (.70, .98, 1.58)), (.72, (.74, .88, 1.64)), (end, p.grip))
    way = k((0, -.15), (.20, -1.05), (.32, -1.82), (.40, -1.45), (h, -.10), (.60, .34), (.72, .40), (end, -.15))
    tilt = k((0, 1.15), (.20, .42), (.32, -.18), (h, -.26), (.60, -.20), (.72, .02), (end, 1.15))
    p.haft = headed(way, tilt)
    p.palm = curve(t, (0, p.palm), (.18, (-.90, .10, 1.80)), (.32, (-.92, -.22, 1.88)), (h, (-.94, .28, 1.92)),
        (.68, (-.74, .74, 1.88)), (end, p.palm))
    p.point = unit(curve(t, (0, p.point), (.20, (-.80, .30, .20)), (.32, (-.95, -.10, .25)), (h, (-.90, .30, .30)),
        (.68, (-.35, .85, .30)), (end, p.point)))
    p.face = unit(curve(t, (0, p.face), (.32, (.10, .60, -.60)), (h, (.20, .70, -.50)), (end, p.face)))
    p.curl = [k((0, .25), (.32, .05), (h, .50), (end, .25)), k((0, .35), (.32, .20), (h, .60), (end, .35)), .15]
    p.elbows["L"] = curve(t, (0, BENDS["L"]), (.32, (-.30, -.95, .20)), (h, (-.40, -.90, .10)), (end, BENDS["L"]))
    p.elbows["R"] = curve(t, (0, BENDS["R"]), (.32, (.70, .30, .55)), (h, (.85, -.10, .50)), (.70, (.80, -.50, .20)),
        (end, BENDS["R"]))
    p.flame, p.heart = k((0, 1), (.32, .92), (h, 1.35), (.80, 1.1), (end, 1)), k((0, 1), (h, 1.10), (end, 1))
    p.beard = [.05, k((0, 0), (.32, -.25), (h, .15), (.68, .45), (.90, -.1), (end, 0))]
    p.wisps = curve(t, (0, (0, 0, 0)), (.24, (.10, 0, 0)), (.46, (-.12, -.04, .02)), (.68, (-.08, 0, .01)),
        (.88, (.05, 0, 0)), (end, (0, 0, 0)))
    p.tokens = [k((0, 0), (h, -.4), (.66, .3), (end, 0)), k((0, 0), (.32, .6), (h, -.9), (.66, -.6), (.88, .3), (end, 0))]
    p.sleeves = {s: curve(t, (0, (0, 0, 0)), (.24, (.08, 0, 0)), (.46, (-.10, 0, .02)), (.68, (-.05, 0, 0)),
        (end, (0, 0, 0))) for s in SIDE}
    swinging(p, t, (0, 0), (.30, .12), (h, .30), (.66, .34), (.88, .06), (end, 0))
    turn = k((0, 0), (.24, .22), (.36, .10), (h + .04, -.34), (.70, -.22), (.90, .10), (end, 0))  # It is flung around.
    for s in SIDES:
        p.aside[s] = [turn * (.4, .8, 1.1)[i] for i in range(3)]
    for n in 0, 7:
        stepped(p, t, n, (.20, .46, p.tips[n] + at(-.06, .20, 0)), (.78, 1.04, p.tips[n]))
    return p


CALLS, GRIPS, HAULS = .42, .38, .40  # When the main moment of each comes.


def call(t):  # The staff goes up, and the open hand lifts the dead out of the ground.
    p, h, end = guard(), CALLS, CALL
    k = lambda *points: keys(t, *points)
    held = ease((t - h) / .2) * ease((1.5 - t) / .3)  # It strains to keep them up.
    p.base_at = curve(t, (0, p.base_at), (.13, (0, .04, -.13)), (h, (0, .03, .07)), (.60, (0, .02, .045)),
        (1.35, (0, .0, .06)), (1.80, (0, .06, -.04)), (end, p.base_at))
    p.base = [k((0, -.09), (.13, -.16), (h, .03), (1.35, .05), (1.80, -.08), (end, -.09)), k((0, .06), (h, .02),
        (1.35, -.02), (end, .06)), k((0, 0), (h, -.03), (1.35, -.02), (end, 0))]
    p.waist = [k((0, -.09), (.13, -.17), (h, .06), (.60, .03), (1.35, .07), (1.80, -.08), (end, -.09)),
        k((0, .06), (h, .0), (1.35, -.04), (end, .06)), k((0, 0), (h, -.04), (1.35, -.03), (end, 0))]
    p.chest = [k((0, -.09), (.13, -.16), (h, .08), (.60, .04), (1.35, .09), (1.80, -.07), (end, -.09)),
        k((0, .10), (h, .02), (1.35, -.03), (end, .10)), k((0, .02), (h, -.06), (1.35, -.05), (end, .02))]
    p.neck = [k((0, .05), (.13, .02), (h, .10), (1.35, .12), (end, .05)), k((0, -.06), (h, .02), (end, -.06)), 0]
    p.head = [k((0, .10), (.13, .02), (h, .16), (1.35, .20), (1.75, .04), (end, .10)), k((0, -.13), (h, -.02),
        (1.35, .06), (end, -.13)), k((0, -.02), (h, .02), (end, -.02))]
    p.grip = curve(t, (0, p.grip), (.13, (.57, .72, 1.685)), (h, (.68, .50, 2.84)), (.58, (.67, .50, 2.78)),
        (1.35, (.67, .46, 2.86)), (1.80, (.60, .66, 2.05)), (end, p.grip)) + at(.004 * wave(t * 8),
        .004 * wave(t * 7), .006 * wave(t * 9)) * held
    p.haft = unit(curve(t, (0, p.haft), (.13, (-.04, .26, .96)), (h, (.07, .05, .99)), (1.35, (.08, .0, .99)),
        (1.80, (.0, .28, .95)), (end, p.haft)))
    p.shrug = {"R": curve(t, (0, (0, 0, 0)), (h, (.02, .02, .08)), (1.35, (.02, .02, .08)), (end, (0, 0, 0))),
        "L": curve(t, (0, (0, 0, 0)), (.8, (-.01, .02, .05)), (1.35, (-.01, .02, .06)), (end, (0, 0, 0)))}
    p.palm = curve(t, (0, p.palm), (.14, (-.56, .86, 1.22)), (h, (-.72, .70, 1.98)), (.80, (-.80, .54, 2.48)),
        (1.35, (-.82, .48, 2.60)), (1.80, (-.70, .64, 1.95)), (end, p.palm)) + at(.004 * wave(t * 7), 0,
        .007 * wave(t * 8)) * held
    p.point = unit(curve(t, (0, p.point), (.14, (-.10, .95, -.20)), (h, (-.38, .85, .10)), (.95, (-.45, .75, .40)),
        (1.35, (-.45, .70, .50)), (end, p.point)))
    p.face = unit(curve(t, (0, p.face), (.14, (.0, .15, 1.)), (h, (.05, -.15, 1.)), (.95, (.15, -.35, .95)),
        (1.35, (.15, -.45, .90)), (end, p.face)))
    p.curl = [k((0, .25), (.14, -.12), (h, .02), (.95, .40), (1.35, .50), (end, .25)) + .03 * wave(t * 8) * held,
        k((0, .35), (.14, -.05), (h, .15), (.95, .45), (1.35, .50), (end, .35)), k((0, .15), (h, -.05), (1.0, .3),
        (end, .15))]
    p.elbows["R"] = curve(t, (0, BENDS["R"]), (h, (.95, -.20, -.10)), (1.35, (.95, -.20, -.10)), (end, BENDS["R"]))
    p.elbows["L"] = curve(t, (0, BENDS["L"]), (h, (-.85, -.35, -.55)), (1.35, (-.85, -.35, -.55)), (end, BENDS["L"]))
    p.flame = k((0, 1), (.13, .85), (h, 1.45), (.62, 1.22), (.85, 1.38), (1.35, 1.28), (end, 1)) + .04 * wave(t * 6) * held
    p.heart = k((0, 1), (.13, .92), (h, 1.18), (.70, 1.05), (.95, 1.16), (1.35, 1.10), (end, 1))
    p.beard = [k((0, .05), (.13, .15), (.38, -.25), (.62, .30), (.95, .08), (end, .05)), 0.]
    p.wisps = curve(t, (0, (0, 0, 0)), (.28, (0, .02, -.03)), (.50, (0, .05, .05)), (.72, (0, -.04, 0)),
        (1.0, (0, .01, 0)), (end, (0, 0, 0)))
    p.tokens = [k((0, 0), (h, -.4), (.62, .4), (.85, -.2), (1.1, .1), (end, 0)), k((0, 0), (.50, .3), (.75, -.2),
        (1.0, .1), (end, 0))]
    p.sleeves = {s: curve(t, (0, (0, 0, 0)), (.34, (0, 0, -.05)), (.56, (0, .04, .03)), (.80, (0, -.02, 0)),
        (end, (0, 0, 0))) for s in SIDE}
    swinging(p, t, (0, 0), (.16, .10), (.48, .42), (.78, .12), (1.05, .22), (1.40, .15), (1.70, .02), (end, 0))
    for n in range(8):  # The roots brace: first every other one, and then the rest.
        late, turn = .035 * round_(n)[0], n % 2
        stepped(p, t, n, (.03 + .15 * turn, .21 + .15 * turn, AWAY[n] * .20), (1.40 + .23 * turn, 1.64 + .23 * turn, p.tips[n]))
        p.hems[n] = at(0, 0, .06) * np.exp(-((t - h - .10 - late) / .10) ** 2) + at(0, 0,
            .035) * np.exp(-((t - .85 - late) / .13) ** 2)
    return p


def grasp(t):  # The foot of the staff goes into the ground, the hand claws shut, and the roots surge out.
    p, h, end = guard(), GRIPS, GRASP
    k = lambda *points: keys(t, *points)
    p.base_at = curve(t, (0, p.base_at), (.18, (0, .03, .06)), (h, (0, .14, -.16)), (.52, (0, .14, -.13)),
        (1.15, (0, .13, -.15)), (end, p.base_at))
    p.base = [k((0, -.09), (.18, .02), (h, -.19), (1.15, -.17), (end, -.09)), k((0, .06), (.18, .0), (h, .10),
        (1.15, .06), (end, .06)), k((0, 0), (h, -.04), (end, 0))]
    p.waist = [k((0, -.09), (.18, .04), (h, -.24), (.54, -.20), (1.15, -.22), (end, -.09)), k((0, .06), (.18, -.04),
        (h, .10), (1.15, .04), (end, .06)), k((0, 0), (h, -.05), (end, 0))]
    p.chest = [k((0, -.09), (.18, .06), (h, -.24), (.54, -.19), (1.15, -.22), (end, -.09)), k((0, .10), (.18, -.06),
        (h, .10), (1.15, .02), (end, .10)), k((0, .02), (h, -.06), (end, .02))]
    p.neck = [k((0, .05), (.18, .04), (h, .16), (1.15, .15), (end, .05)), k((0, -.06), (end, -.06)), 0]
    p.head = [k((0, .10), (.18, .10), (h, .18), (.52, .08), (1.15, .16), (end, .10)), k((0, -.13), (.18, .04),
        (h, -.10), (1.15, -.04), (end, -.13)), k((0, -.02), (h, -.04), (end, -.02))]
    p.grip = curve(t, (0, p.grip), (.18, (.60, .78, 2.34)), (h, (.56, .92, 1.62)), (.50, (.56, .92, 1.635)),
        (1.15, (.56, .92, 1.62)), (1.35, (.55, .88, 1.74)), (end, p.grip))
    p.haft = unit(curve(t, (0, p.haft), (.18, (.03, .16, .98)), (h, (.02, .13, .99)), (1.15, (.02, .13, .99)),
        (1.35, (.0, .18, .98)), (end, p.haft)))
    p.palm = curve(t, (0, p.palm), (.18, (-.64, .84, 2.20)), (h, (-.52, 1.16, 1.50)), (.50, (-.48, 1.10, 1.36)),
        (.75, (-.44, .92, 1.34)), (1.15, (-.44, .86, 1.44)), (end, p.palm))
    p.point = unit(curve(t, (0, p.point), (.18, (-.10, .60, .80)), (h, (.05, .95, -.15)), (.50, (.12, .90, -.40)),
        (1.15, (.15, .95, -.05)), (end, p.point)))
    p.face = unit(curve(t, (0, p.face), (.18, (.85, .30, -.10)), (h, (.30, -.20, -.95)), (.50, (.15, -.45, -.85)),
        (.80, (.55, -.15, -.60)), (1.15, (.90, -.10, .05)), (end, p.face)))
    p.curl = [k((0, .25), (.18, -.30), (.30, -.20), (.46, 1.05), (1.15, 1.15), (end, .25)), k((0, .35), (.18, -.10),
        (.30, .0), (.46, 1.15), (1.15, 1.25), (end, .35)), k((0, .15), (.18, -.25), (.46, .75), (1.15, .85), (end, .15))]
    p.flame = k((0, 1), (.18, .88), (h + .03, 1.42), (.62, 1.12), (.85, 1.25), (1.15, 1.12), (end, 1))
    p.heart = k((0, 1), (.18, .92), (h + .05, 1.18), (.65, 1.0), (.85, 1.12), (end, 1))
    p.beard = [k((0, .05), (.20, -.15), (h, .05), (.52, .40), (.75, .02), (end, .05)), 0.]
    p.wisps = curve(t, (0, (0, 0, 0)), (.20, (0, .03, -.03)), (.42, (0, .02, .07)), (.58, (0, .06, -.02)),
        (.80, (0, -.02, 0)), (end, (0, 0, 0)))
    p.tokens = [k((0, 0), (h + .04, -.6), (.58, .5), (.80, -.2), (end, 0)), k((0, 0), (h + .08, .4), (.66, -.3),
        (.9, .1), (end, 0))]
    p.sleeves = {s: curve(t, (0, (0, 0, 0)), (.30, (0, -.05, .05)), (.50, (0, .04, -.02)), (.70, (0, -.02, 0)),
        (end, (0, 0, 0))) for s in SIDE}
    swinging(p, t, (0, 0), (.18, .02), (.44, .46), (.66, .16), (.90, .05), (end, 0))
    for n in range(8):
        late, turn = .025 * round_(n)[0], n % 2
        far = AWAY[n] * (.56, .54, .48, .38)[round_(n)[0]]
        if t < 1.1:
            stepped(p, t, n, (.05, .20, AWAY[n] * -.10), (.22 + late, .42 + late, far), high=0)
        else:
            rest, p.tips[n] = p.tips[n], far
            stepped(p, t, n, (1.14 + .23 * turn, 1.38 + .23 * turn, rest))
        # Heaves run out along them while they hold.
        p.hems[n] = at(0, 0, 1) * (.22 * np.exp(-((t - .50 - late) / .07) ** 2) + .14 * np.exp(-((t - .74 - late) / .09) ** 2) + .07 * np.exp(-((t - 1.0 - late) / .10) ** 2))
    return p


def raise_(t):  # It bends down, and hauls a mound up out of the earth.
    p, h, end = guard(), HAULS, RAISE
    k = lambda *points: keys(t, *points)
    p.base_at = curve(t, (0, p.base_at), (.34, (.04, .02, -.12)), (h + .06, (.04, .0, -.13)), (.80, (.03, .0, -.04)),
        (1.20, (.0, -.04, .05)), (1.55, (0, .0, .02)), (end, p.base_at))
    p.base = [k((0, -.09), (.34, -.34), (h + .06, -.35), (.80, -.18), (1.20, .05), (1.55, .0), (end, -.09)),
        k((0, .06), (.34, -.14), (.80, -.10), (1.20, .02), (end, .06)), k((0, 0), (.34, -.08), (.80, -.05),
        (1.20, .02), (end, 0))]
    p.waist = [k((0, -.09), (.34, -.36), (h + .06, -.38), (.80, -.21), (1.22, .08), (1.55, .02), (end, -.09)),
        k((0, .06), (.34, -.16), (.80, -.10), (1.22, .05), (end, .06)), k((0, 0), (.34, -.10), (.80, -.06),
        (1.22, .03), (end, 0))]
    p.chest = [k((0, -.09), (.34, -.26), (h + .06, -.31), (.80, -.22), (1.24, .12), (1.55, .04), (end, -.09)),
        k((0, .10), (.34, -.20), (.80, -.10), (1.24, .10), (end, .10)), k((0, .02), (.34, -.16), (.80, -.10),
        (1.24, .04), (end, .02))]
    p.neck = [k((0, .05), (.34, .28), (.80, .16), (1.24, .0), (end, .05)), k((0, -.06), (.34, .10), (1.24, -.05), (end, -.06)), 0]
    p.head = [k((0, .10), (.34, .30), (h + .08, .20), (.80, .16), (1.24, .08), (end, .10)), k((0, -.13), (.34, .16),
        (.80, .10), (1.24, -.10), (end, -.13)), k((0, -.02), (.34, .06), (1.24, -.02), (end, -.02))]
    # It leans on the staff, which stands on the ground.
    foot = curve(t, (0, GUARD_GRIP - GUARD_HAFT * BELOW), (.10, (.66, .28, .12)), (.24, (.74, .42, .0)),
        (1.45, (.74, .42, .0)), (1.62, (.70, .30, .10)), (end, GUARD_GRIP - GUARD_HAFT * BELOW))
    p.haft = unit(curve(t, (0, p.haft), (.24, (-.06, .34, .93)), (.36, (-.08, .44, .89)), (.80, (-.08, .34, .93)),
        (1.22, (-.10, .10, .99)), (1.45, (-.10, .13, .98)), (end, p.haft)))
    p.grip = foot + p.haft * BELOW
    p.palm = curve(t, (0, p.palm), (.16, (-.52, 1.10, 1.45)), (.34, (-.36, 1.40, .62)), (h + .06, (-.36, 1.38, .58)),
        (.62, (-.38, 1.32, .80)), (.90, (-.46, 1.14, 1.46)), (1.22, (-.58, .46, 2.42)), (1.50, (-.60, .52, 2.34)),
        (end, p.palm))
    p.point = unit(curve(t, (0, p.point), (.16, (.0, .80, -.40)), (.34, (.05, .35, -.92)),
        (h + .06, (.05, .30, -.95)), (.62, (.05, .70, -.60)), (.90, (-.05, .95, .10)), (1.22, (-.15, .70, .60)),
        (1.50, (-.15, .75, .55)), (end, p.point)))
    p.face = unit(curve(t, (0, p.face), (.16, (.90, -.20, -.20)), (.34, (.10, -.95, -.25)),
        (h + .06, (.10, -.95, -.20)), (.62, (.12, -.66, -.72)), (.90, (.40, .05, -.90)), (1.22, (.92, -.10, -.15)),
        (1.50, (.55, -.45, .60)), (end, p.face)))
    p.curl = [k((0, .25), (.20, -.15), (.32, -.05), (h + .08, .90), (1.18, 1.0), (1.42, .10), (end, .25)),
        k((0, .35), (.20, .05), (.32, .10), (h + .08, .95), (1.18, 1.05), (1.42, .20), (end, .35)),
        k((0, .15), (.20, -.2), (h + .08, .65), (1.18, .7), (1.42, -.05), (end, .15))]
    p.elbows["L"] = curve(t, (0, BENDS["L"]), (.34, (-.95, -.25, .30)), (.80, (-.95, -.30, .10)),
        (1.22, (-.80, -.50, -.45)), (end, BENDS["L"]))
    p.elbows["R"] = curve(t, (0, BENDS["R"]), (.34, (.95, -.30, .10)), (1.22, (.80, -.55, -.30)), (end, BENDS["R"]))
    p.shrug["L"] = curve(t, (0, (0, 0, 0)), (.34, (0, .05, -.05)), (.80, (0, .03, -.02)), (1.22, (0, .02, .05)), (end, (0, 0, 0)))
    p.flame = k((0, 1), (.30, .90), (h + .08, 1.25), (.90, 1.10), (1.22, 1.42), (1.60, 1.12), (end, 1))
    p.heart = k((0, 1), (.30, .95), (h + .08, 1.14), (.80, 1.08), (1.22, 1.18), (end, 1))
    p.beard = [k((0, .05), (.34, .10), (.50, -.10), (1.10, -.25), (1.36, .25), (1.7, .05), (end, .05)), 0.]
    p.wisps = curve(t, (0, (0, 0, 0)), (.24, (0, -.10, .03)), (.46, (0, .08, 0)), (1.05, (0, .07, -.02)),
        (1.34, (0, -.08, .02)), (1.60, (0, .02, 0)), (end, (0, 0, 0)))
    p.tokens = [k((0, 0), (.24, -.5), (.46, .4), (1.05, .3), (1.34, -.4), (1.6, .1), (end, 0)), 0.]
    p.sleeves = {s: curve(t, (0, (0, 0, 0)), (.24, (0, -.06, .03)), (.46, (0, .05, 0)), (.90, (0, .02, -.04)),
        (1.32, (0, -.04, .02)), (end, (0, 0, 0))) for s in SIDE}
    swinging(p, t, (0, 0), (.24, .20), (.42, .10), (.80, .02), (1.20, .10), (1.42, .30), (1.70, .05), (end, 0))
    for n in range(8):  # The front ones step apart for the mound, and the back ones hold it all.
        i, side = round_(n)
        to = p.tips[n] + (at(side * .24, -.02, 0) if i == 0 else at(side * .08, .06, 0) if i == 1 else AWAY[n] * .16)
        turn = n % 2
        stepped(p, t, n, (.03 + .15 * turn, .20 + .15 * turn, to), (1.40 + .23 * turn, 1.64 + .23 * turn, p.tips[n]))
        p.hems[n] = at(0, 0, .07 if i < 2 else .03) * np.exp(-((t - .62 - .05 * i) / .14) ** 2)
    return p


FALLS = 2.02  # When its back hits the ground.


def die(t):  # Its fire goes out. It sags on its staff, twists, and goes over backwards like a felled tree.
    p, h, end = guard(), FALLS, DIE
    k = lambda *points: keys(t, *points)
    p.base_at = curve(t, (0, p.base_at), (.16, (.0, -.06, .0)), (.70, (.03, .08, -.17)), (1.10, (.02, .02, -.15)),
        (1.50, (.0, -.10, -.10)), (h, (.0, -.16, -.07)), (h + .12, (.0, -.17, -.03)), (h + .26, (.0, -.17, -.075)),
        (end, (.0, -.17, -.075)))
    p.base = [k((0, -.09), (.16, .06), (.70, -.16), (1.10, .04), (1.45, .32), (1.75, .84), (h, 1.44), (h + .12, 1.37),
        (h + .26, 1.44), (end, 1.44)),
              k((0, .06), (.16, -.02), (.70, .16), (1.20, -.12), (h, -.26), (end, -.26)), k((0, 0), (.70, .05),
                  (1.20, -.05), (h, .03), (end, .03))]
    p.waist = [k((0, -.09), (.16, .08), (.70, -.24), (1.15, .06), (1.50, .16), (1.85, .10), (h + .06, .30),
        (h + .22, .20), (end, .20)), k((0, .06), (.70, .22), (1.25, -.24), (h, -.09), (end, -.09)), k((0, 0),
        (.70, .10), (1.25, -.10), (h, .04), (end, .04))]
    p.chest = [k((0, -.09), (.16, .10), (.70, -.28), (1.15, .06), (1.50, .18), (1.85, .02), (h + .08, .20),
        (h + .24, .07), (end, .07)), k((0, .10), (.70, .22), (1.25, -.30), (h, -.04), (end, -.04)), k((0, .02),
        (.70, .08), (1.25, -.10), (h, .02), (end, .02))]
    p.neck = [k((0, .05), (.16, .16), (.70, -.16), (1.15, .10), (1.50, .14), (1.88, -.22), (h + .10, .10),
        (h + .26, -.05), (end, -.05)), k((0, -.06), (.70, -.10), (1.25, .16), (h, .05), (end, .05)), 0]
    p.head = [k((0, .10), (.16, .28), (.70, -.24), (1.15, .06), (1.50, .10), (1.88, -.26), (h + .12, .05),
        (h + .28, -.11), (end, -.11)), k((0, -.13), (.70, .06), (1.25, .22), (h, .07), (end, .07)), k((0, -.02),
        (.70, .10), (1.25, -.06), (h, -.02), (end, -.02))]
    # The hand never lets go of the staff. It leans on that at first, and then drags it down with it.
    lies = lambda *q: about((0, 0, 0), 0, -.26)[:3, :3] @ at(*q)
    foot = at(.70, .52, 0)
    up = lambda x, y, z: foot + unit(at(x, y, z)) * BELOW
    p.grip = curve(t, (0, p.grip), (.16, (.66, .60, 1.86)), (.36, up(-.02, .16, .98)), (.70, up(-.06, .36, .93)),
        (1.08, up(-.06, .06, .99)), (1.40, (.72, -.02, 1.92)), (1.70, lies(.86, -.62, 1.46)),
                   (h + .04, lies(.95, -1.30, .16)), (h + .15, lies(.95, -1.30, .24)), (h + .27,
                       lies(.95, -1.30, .150)), (end, lies(.95, -1.30, .150)))
    p.haft = unit(curve(t, (0, p.haft), (.16, (.0, .16, .98)), (.36, (-.02, .16, .98)), (.70, (-.06, .36, .93)),
        (1.10, (-.06, .08, .99)), (1.40, (.04, -.10, .99)), (1.70, lies(.25, -.62, .75)),
                        (h + .04, lies(.10, -.99, .06)), (h + .15, lies(.10, -.98, .10)), (h + .27,
                            lies(.10, -.99, .030)), (end, lies(.10, -.99, .030))))
    p.wrist = None if t < 1.2 else unit(curve(t, (1.2, (-.35, -.80, .25)), (1.7, lies(-.75, -.45, .45)),
        (h, lies(-.80, -.15, .55)), (end, lies(-.80, -.15, .55))))
    p.elbows["R"] = curve(t, (0, BENDS["R"]), (.70, (.85, -.50, .0)), (1.40, (.90, -.40, -.10)),
        (h, lies(.55, .60, .55)), (end, lies(.55, .60, .55)))
    p.palm = curve(t, (0, p.palm), (.18, (-.55, .74, 2.02)), (.50, (-.30, .50, 1.86)), (.90, (-.24, .58, 1.62)),
        (1.25, (-.42, .56, 1.98)), (1.60, (-.80, .30, 2.08)), (1.84, lies(-1.02, -.62, 1.55)),
                   (h + .08, lies(-1.06, -1.42, .20)), (h + .20, lies(-1.06, -1.42, .27)), (h + .33,
                       lies(-1.06, -1.42, .10)), (end, lies(-1.06, -1.42, .10)))
    p.point = unit(curve(t, (0, p.point), (.18, (-.15, .60, .75)), (.50, (.55, -.10, .55)), (.90, (.60, -.10, .30)),
        (1.25, (-.10, .70, .60)), (1.60, (-.65, .55, .45)), (h + .08, lies(-.92, .30, .10)),
        (h + .33, lies(-.92, .30, .0)), (end, lies(-.92, .30, .0))))
    p.face = unit(curve(t, (0, p.face), (.18, (.30, .75, .0)), (.50, (.45, -.85, .10)), (.90, (.45, -.85, .10)),
        (1.25, (.45, .60, .20)), (1.60, (.30, .75, .45)), (h + .08, lies(0, .15, 1)), (end, lies(0, .10, 1))))
    p.curl = [k((0, .25), (.18, -.20), (.50, .55), (.90, .65), (1.40, -.10), (h, .10), (2.6, .42), (end, .42)),
        k((0, .35), (.18, -.10), (.50, .60), (.90, .70), (1.40, .10), (h, .15), (2.6, .45), (end, .45)),
        k((0, .15), (.18, -.2), (.50, .3), (1.40, -.1), (2.6, .2), (end, .2))]
    p.elbows["L"] = curve(t, (0, BENDS["L"]), (.70, (-.85, -.20, -.50)), (1.40, (-.85, -.40, -.30)),
        (h, lies(-.45, .60, .45)), (end, lies(-.45, .60, .45)))
    # The ember flares once more, gutters, and shrinks.
    p.heart = k((0, 1), (.14, 1.25), (.40, .78), (.62, .95), (1.0, .66), (1.25, .78), (1.7, .55), (2.3, .42),
        (end, .40)) + .04 * wave(t * 5) * ease((1.9 - t) / .6)
    p.flame = k((0, 1), (.14, 1.35), (.40, .70), (.62, .90), (1.0, .55), (1.25, .66), (1.7, .45), (h + .06, .60),
        (2.4, .32), (end, .28)) + .05 * wave(t * 6, .3) * ease((1.9 - t) / .6)
    p.beard = [k((0, .05), (.2, -.3), (.70, .15), (1.2, -.1), (1.8, .6), (h + .1, -.2), (h + .4, .0), (end, .0)),
        k((0, 0), (.9, .15), (1.4, -.2), (2.3, .05), (end, .05))]
    p.stiff = k((1.35, 0), (1.95, 1), (end, 1))
    flop = [k((0, 0), (.2, .25), (.55, .05), (1.2, .02), (1.75, .16), (h, -.04), (end, -.04)), k((0, 0), (.25, .30),
        (.6, .05), (1.2, .04), (1.8, .30), (h + .02, -.06), (end, -.06)), k((0, 0), (.3, .35), (.65, .05), (1.2, .06),
        (1.85, .42), (h + .06, -.09), (end, -.09))]
    for s in SIDES:
        p.drape[s] = [a * (1 - ease((t - 1.3) / .5)) + b * (1 if s == "B" else .5) for a, b in zip(p.drape[s], flop)]
    p.wisps = curve(t, (0, (0, 0, 0)), (.20, (0, .10, 0)), (.50, (0, -.05, 0)), (1.3, (0, .02, 0)),
        (1.8, (0, .10, .02)), (h + .08, (0, -.05, .02)), (2.4, (0, 0, .16)), (end, (0, 0, .16)))
    p.tokens = [k((0, 0), (.2, .4), (.5, -.3), (1.2, .1), (1.8, .5), (h + .1, 0), (end, 0)), 0.]
    p.sleeves = {s: curve(t, (0, (0, 0, 0)), (.2, (0, .06, 0)), (1.2, (0, 0, 0)), (1.8, (0, .06, .02)),
        (h + .1, (0, 0, .06)), (end, (0, 0, .10))) for s in SIDE}
    # The front roots are torn loose and drag after it. The back ones are pushed aside.
    ends = {0: (.10, -.52, .0), 1: (.12, -.42, .0), 2: (.20, -.10, 0), 3: (.34, .10, 0)}
    for n in range(8):
        i, side = round_(n)
        g, to = p.tips[n], lies(*(at(*ends[i]) * (side, 1, 1)))
        late = .05 * i
        draw = ease((t - 1.36 - late) / (h - 1.36))
        up = np.sin(np.pi * np.clip((t - 1.40 - late) / .72, 0, 1))
        p.tips[n] = g + (to - g) * draw + at(0, 0, (.22, .17, .08, .02)[i] * up)
        p.hems[n] = at(0, 0, (.09, .03, .02, .02)[i]) * draw
        p.lift[n] = -(.45, .35, .15, .0)[i] * up + .10 * max(wave(t * 1.4 + .13 * n), 0) * ease(t / .3) * ease((1.2 - t) / .4)
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "call": (call, CALL),
    "die": (die, DIE),
    "grasp": (grasp, GRASP),
    "idle": (idle, 4.0),
    "raise": (raise_, RAISE),
    "ready": (ready, 2.4),
    "run": (run, 1.0),
    "strike": (strike, STRIKE),
    "sweep": (sweep, SWEEP),
    "walk": (walk, 1.0),
}


def animate(rig):
    bpy.context.scene.render.fps = FPS
    rig.animation_data_create()
    for name, (pose, seconds) in CLIPS.items():
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        rig.animation_data.action = action
        for frame in range(round(seconds * FPS) + 1):
            m = matrices(pose(frame / FPS))
            bones.put(rig, m, frame)
            for bone in "heart", "flame":  # These also grow and shrink.
                b = rig.pose.bones[bone]
                b.scale = [m[bone].to_scale()[0]] * 3
                b.keyframe_insert("scale", frame=frame)
