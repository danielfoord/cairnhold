"""The Fordwright's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are. `animate` makes one
action per clip.

They look along +Y, and their right side is +X. A positive pitch lifts the nose, or swings
a leg forward, a positive yaw turns to the left, and a positive roll leans to the right.
A clip puts the mallet somewhere, and says where on its shaft the hands are: the arms
follow, so the hands can slide along it but never leave it. Feet go to places on the ground.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import bones  # noqa: E402
import figure as F  # noqa: E402
from bones import ease, keys, pieces, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't
# slide.
RUN, WALK = 3.4, 1.4
# Seconds that a round of work takes, and when its blow lands.
WORK, WORK_HIT = 1.8, .8


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / np.linalg.norm(v)


# --- The body at rest, as in figure.py -------------------------------------

SIDE = {"R": 1, "L": -1}
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE, GRIP = (
    {s: d[x] for s, x in SIDE.items()} for d in (F.SHOULDER, F.ELBOW, F.WRIST, F.HIP, F.KNEE, F.ANKLE, F.GRIP))
FACING = {s: F.TOES[x] for s, x in SIDE.items()}  # Of the feet: radians to the right.
TOES = {s: at(np.sin(a), np.cos(a), 0) for s, a in FACING.items()}
FLOOR = {s: ANKLE[s] * [1, 1, 0] for s in SIDE}
BALL = {s: FLOOR[s] + TOES[s] * .125 for s in SIDE}  # Heels lift around it.
HEEL = {s: FLOOR[s] - TOES[s] * .060 for s in SIDE}  # Toes lift around it.
PELVIS, WAIST, CHEST = at(.039, 0, .920), at(.024, -.002, 1.060), at(.010, -.008, 1.200)
NECK, SKULL = at(0, -.028, 1.460), at(-.002, -.012, 1.560)
SHAFT = F.SHAFT
BIG, HALF = GRIP["R"] + SHAFT * .945, .176  # The middle of the mallet's head, and half its length.
FACE = unit(np.cross(SHAFT, np.cross(at(.10, 1, -.10), SHAFT)))  # Which way it strikes.
APART = .43  # The hands, along the shaft.
PACK = at(.03, -.190, 1.020)
TAIL, PLUME = at(-.032, -.098, 1.625), at(.086, -.062, 1.715)

# Name: parent, head, tail.
BONES = {
    "root": (None, at(0, 0, 0), at(0, .3, 0)),
    "hips": ("root", PELVIS, WAIST),
    "waist": ("hips", WAIST, CHEST),
    "chest": ("waist", CHEST, NECK),
    "neck": ("chest", NECK, SKULL),
    "head": ("neck", SKULL, SKULL + at(0, 0, .2)),
    "tail": ("head", TAIL, TAIL + at(0, -.02, -.11)),
    "feather": ("head", PLUME, PLUME + at(.05, -.15, .12)),
    "load": ("chest", PACK, PACK + at(.05, -.05, .4)),
    "tools_R": ("hips", at(.19, .0, 1.05), at(.19, .0, .85)),
    "tools_L": ("hips", at(-.12, .08, 1.05), at(-.12, .08, .85)),
}
for s, x in SIDE.items():
    BONES |= {
        f"{s}_collar": ("chest", at(x * .045, -.020, 1.440), SHOULDER[s]),
        f"{s}_upper": (f"{s}_collar", SHOULDER[s], ELBOW[s]), f"{s}_fore": (f"{s}_upper", ELBOW[s], WRIST[s]),
        f"{s}_hand": (f"{s}_fore", WRIST[s], GRIP[s]),
        f"{s}_thigh": ("hips", HIP[s], KNEE[s]), f"{s}_shin": (f"{s}_thigh", KNEE[s], ANKLE[s]),
        f"{s}_foot": (f"{s}_shin", ANKLE[s], BALL[s] + at(0, 0, .03)),
        f"{s}_toes": (f"{s}_foot", BALL[s] + at(0, 0, .03), BALL[s] + TOES[s] * .10 + at(0, 0, .03)),
        f"{s}_front": ("hips", HIP[s], HIP[s] + at(0, .10, -.35)), f"{s}_back": ("hips", HIP[s], HIP[s] - at(0, .10, .35)),
        f"{s}_side": ("hips", HIP[s], HIP[s] + at(x * .10, 0, -.35)),
    }
BONES["mallet"] = ("R_hand", GRIP["R"], BIG)


# --- Weights ---------------------------------------------------------------

def weights(v, t, part):
    """How much each point follows each bone. `part` has the name of its shape."""
    w = {name: np.zeros(len(v)) for name in BONES}
    x, y, z = v.T
    is_in = lambda *names: np.isin(part, names)

    def split(parent, child, share):
        w[child] += w[parent] * share
        w[parent] *= 1 - share

    def across(before, joint, after):
        """How far past a bent joint, square to both sides of it alike."""
        return (v - joint) @ unit(unit(after - joint) + unit(joint - before))

    w["hips"][is_in("Torso")] = 1
    split("hips", "waist", ease((z - 1.075) / .08))
    split("waist", "chest", ease((z - 1.150) / .11))
    for name, bone in (("Head", "head"), ("Hat", "head"), ("Feather", "feather"), ("Mallet", "mallet"), ("Shaft", "mallet"),
                       ("Planks", "load"), ("Rope", "load"), ("Frame", "load")):
        w[bone][is_in(name)] = 1
    split("head", "neck", is_in("Head") * ease((1.590 - z) / .05))
    split("neck", "chest", is_in("Head") * ease((1.500 - z) / .05))
    w["chest"][is_in("Shirt")] = 1
    split("chest", "neck", is_in("Torso") * .8 * ease((z - 1.480) / .05))
    split("head", "tail", is_in("Head") * ease((-.092 - y) / .018) * ease((1.655 - z) / .05))
    split("feather", "head", ease(1 - np.linalg.norm(v - PLUME, axis=1) / .08))
    label = pieces(len(v), t)
    count = np.bincount(label)
    middle = (np.bincount(label, x) / count)[label]
    for s, side in SIDE.items():
        word = "Right" if s == "R" else "Left"
        split("chest", f"{s}_collar", is_in("Torso", "Shirt") * .85 * ease((x * side - .07) / .09) * ease((z - 1.30) / .10))
        split(f"{s}_collar", f"{s}_upper", is_in("Torso") * .40 * ease((x * side - .125) / .06) * ease((z - 1.27) / .06))
        w[f"{s}_upper"][is_in("Sleeve" + word, "Arm" + word)] = 1
        split(f"{s}_upper", f"{s}_collar", .70 * ease((.075 - (v - SHOULDER[s]) @ unit(ELBOW[s] - SHOULDER[s])) / .11))
        split(f"{s}_upper", f"{s}_fore", ease((across(SHOULDER[s], ELBOW[s], WRIST[s]) + .055) / .11))
        split(f"{s}_fore", f"{s}_hand", ease(((v - WRIST[s]) @ unit(WRIST[s] - ELBOW[s]) + .035) / .05))
        w[f"{s}_thigh"][is_in("Trouser" + word, "Boot" + word)] = 1
        split(f"{s}_thigh", "hips", .8 * ease((z - .83) / .12))
        split(f"{s}_thigh", f"{s}_shin", ease((across(HIP[s], KNEE[s], ANKLE[s]) + .065) / .13))
        split(f"{s}_shin", f"{s}_foot", is_in("Boot" + word) * ease((.165 - z) / .08))
        split(f"{s}_foot", f"{s}_toes", ease(((v - FLOOR[s]) @ TOES[s] - .090) / .06))
        w[f"tools_{s}"][is_in("Tools") & (middle * side > 0)] = 1  # Those at each side go together.
    # The skirts of the tunic and the apron go before the thighs, hang behind them, or lie
    # on their outer sides.
    cloth = is_in("Skirt", "Apron")
    right = ease((x - .035) / BLEND + .5)
    hang = ease((1.055 - z) / .075)
    w["hips"][cloth] = (1 - hang)[cloth]
    for s, share in ("R", right), ("L", 1 - right):
        out, ahead = np.maximum((x - .035) * SIDE[s], 0) / .20, (y - .015) / .13
        size = np.maximum(np.hypot(out, ahead), 1e-6)
        aside = ease((out / size - .35) / .45)
        front = ease((ahead / size + .35) / .70)
        w[f"{s}_side"][cloth] = (hang * share * aside)[cloth]
        w[f"{s}_front"][cloth] = (hang * share * (1 - aside) * front)[cloth]
        w[f"{s}_back"][cloth] = (hang * share * (1 - aside) * (1 - front))[cloth]
    return w


def attach(rig, ob, part):
    bones.attach(rig, ob, part, weights)


def make_rig():
    return bones.make_rig(BONES)


# --- Posing ----------------------------------------------------------------

def turn(pitch=0., yaw=0., roll=0.):
    return np.array(bones.about((0, 0, 0), pitch, yaw, roll))[:3, :3]


def put(r, from_, to):
    """The move that turns by `r`, and takes one point to another."""
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, to - r @ from_
    return m


def go(m, p):
    return m[:3, :3] @ p + m[:3, 3]


def between(a, b, share):
    """Part of the way from one turn to another."""
    a, b = (Matrix(m.tolist()).to_quaternion() for m in (a, b))
    return np.array(a.slerp(b, float(share)).to_matrix())


def around(axis, angle):
    return np.array(Matrix.Rotation(angle, 3, axis.tolist()))


def shortest(a, b):
    """The shortest turn from one direction to another."""
    axis = np.cross(a, b)
    size = np.linalg.norm(axis)
    return around(axis / size, np.arctan2(size, a @ b)) if size > 1e-9 else np.eye(3)


def bent(points, start, end, pole):
    """Two bones from a socket that put a joint at `end`, bent towards the pole: a move for each."""
    a, b, c = points
    one, two = np.linalg.norm(b - a), np.linalg.norm(c - b)
    way = end - start
    far = np.clip(np.linalg.norm(way), abs(one - two) + .02, (one + two) * .9995)
    way = unit(way)
    side = unit(pole - way * (pole @ way))
    cos = (one**2 + far**2 - two**2) / (2 * one * far)
    middle = start + way * one * cos + side * one * np.sqrt(max(1 - cos * cos, 0))
    rest_way = unit(c - a)
    rest_side = unit((b - a) - rest_way * ((b - a) @ rest_way))
    old, new = np.cross(rest_side, rest_way), np.cross(side, way)
    axes = lambda d, n: np.stack([d, n, np.cross(d, n)], 1)
    first = axes(unit(middle - start), new) @ axes(unit(b - a), old).T
    second = axes(unit(start + way * far - middle), new) @ axes(unit(c - b), old).T
    return put(first, a, start), put(second, b, middle)


REST_LOOK = turn(F.HEAD_TURN[0], F.HEAD_TURN[2], F.HEAD_TURN[1])
PULL = 1  # How far one thigh takes the cloth over the other along.
CLEAR = .13  # How far cloth stays off a thigh that pushes it, in radians.
BLEND = .26  # How wide the cloth between the two thighs is, that follows both.
INWARD = .7  # How much of a thigh's swing towards the other one the cloth follows.
UNDER = .9  # How much such a swing pushes the cloth ahead.
UPRIGHT = {"hips": .227, "chest": -.075}  # Takes the weight off one leg, and evens the shoulders.


class Pose:
    """What the body does at one moment. Turns are pitch, yaw and roll in radians, and are
    those of the world, not from the bone before."""

    def __init__(self):
        self.even = 0.  # From standing on one leg to standing on both.
        self.hips, self.hips_turn, self.chest = at(0, 0, 0), [0., 0., 0.], [0., 0., 0.]
        self.look = [F.HEAD_TURN[0], F.HEAD_TURN[2], F.HEAD_TURN[1]]
        self.over = np.eye(3)  # Turns the whole body, for a fall.
        self.shrug = {"R": [0., 0.], "L": [0., 0.]}  # Shoulders: up and forward, in metres.
        self.load_at, self.load = at(0, 0, 0), [0., 0., 0.]  # From the chest.
        self.tail, self.feather, self.tools, self.slip = [0., 0.], 0., [0., 0.], at(0, 0, 0)  # Of what hangs at the right.
        self.hang = 0.  # How far the skirts swing forward.
        # Of each foot: where its ankle is over, how high, which way it points, heel up, toes up.
        self.feet = {s: [*ANKLE[s][:2], 0., FACING[s], 0., 0.] for s in SIDE}
        self.loose = {}  # Or how much its ankle is somewhere else, where, and its turn.
        self.knees = {}
        # The mallet: where the right hand holds it, which way its shaft points and its face,
        # and how far along it the left hand is. They go with the chest, or stay in the world.
        self.grip, self.shaft, self.face, self.apart = GRIP["R"], SHAFT, FACE, APART
        self.with_chest = 1.
        self.elbows = {"R": at(.55, -.75, -.45), "L": at(-.80, -.15, -.62)}  # From the chest.


def matrices(pose, exact=False):
    """Where each bone is, as a move from its rest position. `exact` gives how far each limb falls short too."""
    p, m, short = pose, {"root": np.eye(4)}, {}
    lean = lambda turns, name: turn(turns[0], turns[1], turns[2] + p.even * UPRIGHT[name])
    hips, chest, look = p.over @ lean(p.hips_turn, "hips"), p.over @ lean(p.chest, "chest"), p.over @ turn(*p.look) @ REST_LOOK.T
    m["hips"] = put(hips, PELVIS, PELVIS + p.hips)
    m["waist"] = put(between(hips, chest, .5), WAIST, go(m["hips"], WAIST))
    m["chest"] = put(chest, CHEST, go(m["waist"], CHEST))
    m["neck"] = put(between(chest, look, .5), NECK, go(m["chest"], NECK))
    m["head"] = put(look, SKULL, go(m["neck"], SKULL))
    m["tail"] = m["head"] @ put(turn(p.tail[0], 0, p.tail[1]), TAIL, TAIL)
    m["feather"] = m["head"] @ put(turn(p.feather), PLUME, PLUME)
    m["load"] = m["chest"] @ put(turn(*p.load), PACK, PACK + p.load_at)

    # The mallet, and the arms that hold it.
    grip = go(m["chest"], p.grip) * p.with_chest + p.grip * (1 - p.with_chest)
    held = between(np.eye(3), chest, p.with_chest)
    shaft = unit(held @ p.shaft)
    face = held @ p.face
    face = unit(face - shaft * (face @ shaft))
    axes = lambda a, b: np.stack([a, b, np.cross(a, b)], 1)
    m["mallet"] = put(axes(shaft, face) @ axes(SHAFT, FACE).T, GRIP["R"], grip)
    for s, side in SIDE.items():
        root = BONES[f"{s}_collar"][1]
        way = SHOULDER[s] - root
        up, forward = p.shrug[s]
        m[f"{s}_collar"] = m["chest"] @ put(shortest(way, way + at(0, forward, up)), root, root)
        socket, pole = go(m[f"{s}_collar"], SHOULDER[s]), chest @ unit(p.elbows[s])
        here = grip + shaft * (p.apart if s == "L" else 0)
        # The hand goes round the shaft until the wrist is as straight as it can be. As in
        # figure.py: from the wrist to the knuckles, out of the back, and along the shaft.
        fore = here - socket
        for _ in range(15):
            knuckles = unit(fore - shaft * (fore @ shaft))
            back = unit(np.cross(knuckles, shaft) * side)
            wrist = here + knuckles * -.083 + back * .020 + shaft * (F.LEAN[side] - .002)
            fore = wrist - F.bend(socket, wrist, F.UPPER, F.LOWER, pole)
        hand = np.stack([knuckles, back, shaft], 1) @ F.HANDS[side].frame
        m[f"{s}_hand"] = put(hand, WRIST[s], wrist)
        m[f"{s}_upper"], fore = bent((SHOULDER[s], ELBOW[s], WRIST[s]), socket, wrist, pole)
        short[f"{s} hand"] = np.linalg.norm(go(fore, WRIST[s]) - wrist)
        # The forearm turns by half as much as the hand, so that the wrist doesn't wring.
        joint = go(fore, ELBOW[s])
        along = unit(go(fore, WRIST[s]) - joint)
        q = Matrix((hand @ fore[:3, :3].T).tolist()).to_quaternion()
        angle = 2 * np.arctan2(np.array([q.x, q.y, q.z]) @ along, q.w)
        angle = (angle + np.pi) % (2 * np.pi) - np.pi
        m[f"{s}_fore"] = put(around(along, angle * .5) @ fore[:3, :3], ELBOW[s], joint)

        # The legs.
        x, y, z, facing, heel, toes = p.feet[s]
        flat = put(turn(0, FACING[s] - facing), FLOOR[s], at(x, y, z))
        up = lambda point, angle: put(around(unit(np.cross(TOES[s], [0, 0, 1.])), angle), point, point)
        m[f"{s}_foot"] = flat @ up(HEEL[s], toes) @ up(BALL[s], -heel)
        m[f"{s}_toes"] = flat @ up(HEEL[s], toes)
        if s in p.loose:
            share, ankle, r = p.loose[s]
            r = between(m[f"{s}_foot"][:3, :3], r, share)
            ankle = go(m[f"{s}_foot"], ANKLE[s]) * (1 - share) + ankle * share
            m[f"{s}_foot"] = put(r, ANKLE[s], ankle)
            m[f"{s}_toes"] = m[f"{s}_foot"] @ up(BALL[s], heel * (1 - share))
        socket, end = go(m["hips"], HIP[s]), go(m[f"{s}_foot"], ANKLE[s])
        ahead = p.knees.get(s, at(np.sin(facing), np.cos(facing), 0))
        m[f"{s}_thigh"], m[f"{s}_shin"] = bent((HIP[s], KNEE[s], ANKLE[s]), socket, end, ahead)
        short[f"{s} foot"] = np.linalg.norm(go(m[f"{s}_shin"], ANKLE[s]) - end)

    # Skirts hang down, unless a thigh is in the way. The other thigh pulls at them too.
    thigh = {s: hips.T @ m[f"{s}_thigh"][:3, :3] for s in SIDE}
    swung = {s: np.arctan2(*(thigh[s] @ (KNEE[s] - HIP[s]))[1:] * [1, -1]) - np.arctan2(*(KNEE[s] - HIP[s])[1:] * [1, -1])
             for s in SIDE}
    # Cloth goes out with a thigh, but only partly in: or one half of the apron folds over the
    # other. A thigh that comes in gets under cloth that lies further back, and pushes it ahead.
    aside = {s: thigh[s] @ turn(swung[s]).T for s in SIDE}
    outward = {s: (aside[s] @ at(0, 0, -1.))[0] * SIDE[s] for s in SIDE}
    reach = {s: {1: swung[s] + UNDER * max(-outward[s], 0), -1: swung[s]} for s in SIDE}
    for s, other in ("R", "L"), ("L", "R"):
        along = between(np.eye(3), aside[s], INWARD + (1 - INWARD) * ease(outward[s] / .10))
        for name, way in ("front", 1), ("back", -1):
            hang = p.hang + PULL * max((reach[other][way] - p.hang) * way, 0) * way
            past = (reach[s][way] - hang) * way
            pushed = along @ turn(reach[s][way] + way * CLEAR * ease(past / .30))
            m[f"{s}_{name}"] = m["hips"] @ put(between(turn(hang), pushed, ease((past + .14) / .28)), HIP[s], HIP[s])
        m[f"{s}_side"] = m["hips"] @ put(between(turn(p.hang), thigh[s], .97), HIP[s], HIP[s])
        joint, slip = BONES[f"tools_{s}"][1], p.slip if s == "R" else 0
        m[f"tools_{s}"] = m["hips"] @ put(turn(max(swung[s], 0) * .45 + p.tools[0], 0, p.tools[1]), joint, joint + slip)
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


def step(u, phase, down, stride, lift, heel, strike, late=.55):
    """A foot in a cycle: forward, up, heel up and toes up. On the ground it moves back as fast
    as the body goes forward."""
    q, reach = (u - phase) % 1.0, stride * down
    if q < down:
        s = q / down
        return reach * (.5 - s), 0., heel * ease((s - late) / (1 - late)) * .75, strike * (1 - ease(s / .28))
    s = (q - down) / (1 - down)
    # It leaves at the speed of the ground, and has begun to go back when it lands.
    speed = -stride * (1 - down)
    forward = ((2*s**3 - 3*s**2 + 1) * -reach / 2 + (s**3 - 2*s**2 + s) * speed * .8
               + (3*s**2 - 2*s**3) * reach / 2 + (s**3 - s**2) * speed * .30)
    up = lift * np.sin(np.pi * s ** .75) ** 1.4
    raised = heel * keys(s, (0, .75), (.16, 1), (.62, .10), (.80, 0), (1, 0))
    return forward, up, raised, strike * ease((s - .62) / .38)


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    now = lambda *points: loop(t, 4, *points)
    breath = wave(u * 2, -.10)
    shift = now((.2, 0), (1.0, .0), (1.75, 1), (2.9, 1), (3.7, 0))  # The weight, from right to left.
    hitch = now((0, 0), (2.05, 0), (2.22, -1), (2.42, .8), (2.62, 0), (3.9, 0))  # Settles the load.
    p.even = .55 * shift
    p.hips = at(-.050 * shift, .004 * wave(u), -.006 - .014 * shift + .010 * min(hitch, 0))
    p.hips_turn = [0, .03 * shift, 0]
    p.chest = [.022 * breath - .02 * shift + .03 * hitch, .04 * shift, .025 * shift]
    p.look = [F.HEAD_TURN[0] + now((.0, .0), (.9, -.07), (1.9, .05), (2.9, .03), (3.7, .0)) + .012 * breath,
              now((0, F.HEAD_TURN[2]), (.45, -.42), (1.15, -.44), (1.9, .30), (2.75, .36), (3.6, F.HEAD_TURN[2])),
              F.HEAD_TURN[1] * (1 - .8 * shift)]
    for s in SIDE:
        p.shrug[s] = [.006 * breath + .016 * max(hitch, 0) + .004, 0]
    p.load = [.010 * wave(u * 2, -.2) - .02 * hitch, 0, .012 * wave(u, -.1)]
    p.load_at = at(0, 0, .010 * now((0, 0), (2.10, 0), (2.27, -1), (2.48, 1), (2.68, 0), (3.9, 0)))
    p.tail, p.feather = [.05 * breath, .10 * now((0, 0), (.6, 1), (1.5, -1.2), (2.3, .8), (3, 0))], .05 * wave(u * 3, .2)
    p.tools, p.hang = [.02 * wave(u * 2, .2), .03 * wave(u, .1)], .015 * wave(u, .3)
    p.grip = GRIP["R"] + at(0, 0, .006 * breath - .012 * shift)
    p.shaft = unit(SHAFT + at(0, .03 * wave(u, .1), .05 * shift + .02 * breath))
    return p


def walk(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))  # Twice a cycle.
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    p.even = 1.
    p.hips = at(-.036 - .022 * once(.31), 0, -.062 + .016 * beat(.33))
    p.hips_turn = [-.07, -.09 * once(.02), -.035 * once(.30)]
    p.chest = [-.13 + .012 * beat(.15), .07 * once(.04), .030 * once(.33)]
    p.look = [-.07 - .010 * beat(.15), .02 * once(.1), 0]
    for s in SIDE:
        p.shrug[s] = [.004 * beat(.42), 0]
    p.load, p.load_at = [.016 * beat(.42), .02 * once(.16), .020 * once(.42)], at(0, 0, .007 * beat(.44))
    p.tail, p.feather = [-.04 + .10 * beat(.5), .10 * once(.45)], .09 * beat(.46)
    p.tools, p.hang = [.05 * beat(.2), .04 * once(.45)], -.02 + .05 * beat(.2)
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, .62, WALK, .085, .62, .30)
        p.feet[s] = [SIDE[s] * .088, y + .010, z, SIDE[s] * .14, heel, toes]
    p.grip = at(.235, .272, 1.045) + at(.010 * once(.05), 0, .008 * beat(.42))
    p.shaft = unit(at(-.80, .14, .56 + .025 * beat(.45)))
    return p


def run(u):
    """Leaning into it, with the mallet across the body and the load bouncing behind."""
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    down = .25
    p.even = 1.
    p.hips = at(-.036 - .012 * once(.12), 0, -.061 + .030 * beat(.375))
    p.hips_turn = [-.20 + .03 * beat(.10), -.15 * once(.0), -.055 * once(.14)]
    p.chest = [-.33 + .035 * beat(.36), .13 * once(.02), .045 * once(.16)]
    p.look = [-.17 + .02 * beat(.40), .03 * once(.02), 0]
    for s in SIDE:
        p.shrug[s] = [.010 * beat(.47) + .006, .010]
    p.load, p.load_at = [.035 * beat(.50), .04 * once(.18), .045 * once(.30)], at(0, 0, .016 * beat(.475))
    p.tail, p.feather = [-.30 + .28 * beat(.52), .16 * once(.35)], -.05 + .17 * beat(.50)
    p.tools, p.hang = [-.04 + .16 * beat(.24), .07 * once(.35)], -.12 + .10 * beat(.22)
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, down, RUN, .235, 1.05, .10, .30)
        p.feet[s] = [SIDE[s] * .070, y - .055, z, SIDE[s] * .08, heel, toes]
    p.grip = at(.235, .285, 1.110) + at(.025 * once(.04), .015 * once(.04), .014 * beat(.46))
    p.shaft = unit(at(-.86, .12 - .10 * once(.04), .42 + .05 * beat(.48)))
    p.apart = .40
    p.elbows = {"R": at(.65, -.75, -.30), "L": at(-.85, -.20, -.45)}
    return p


def work(t):  # 1.8 seconds, a loop: the mallet goes up over the left shoulder, and down in front.
    p, h = Pose(), WORK_HIT
    now = lambda *points: loop(t, WORK, *points)
    goes = lambda *points: looped(t, WORK, *points)
    top, back = h - .30, h + .10  # The top of the swing, and the end of the bounce.
    p.even, p.with_chest = 1., 0.
    p.hips = goes((0, (-.03, .02, -.10)), (.25, (-.07, -.03, -.055)), (top, (-.075, -.055, -.040)), (h - .10, (-.02, .035, -.10)),
                  (h, (.0, .055, -.185)), (back, (.0, .055, -.175)), (1.30, (-.01, .045, -.15)))
    p.hips_turn = [now((0, -.18), (top, .02), (h, -.42), (1.30, -.36)), now((0, .10), (top, .26), (h, -.10), (1.30, -.05)), 0]
    p.chest = [now((0, -.30), (.25, -.05), (top, .10), (h - .10, -.35), (h, -.78), (back, -.74), (1.30, -.66)),
               now((0, .14), (top, .42), (h - .10, .10), (h, -.10), (1.30, -.04)),
               now((0, 0), (top, -.05), (h, .03), (1.30, .02))]
    p.look = [now((0, -.24), (top, -.10), (h, -.60), (1.30, -.54)), now((0, .0), (top, -.06), (h, .0), (1.30, .0)), now((0, 0), (top, .10), (h - .19, .15), (h, 0), (1.30, 0))]
    p.feet = {"R": [.135, .150, 0, .12, now((0, 0), (top, .10), (h - .08, 0), (1.30, 0)), 0],
              "L": [-.165, -.170, 0, -.55, now((0, .10), (top, 0), (h, .34), (1.30, .26)), 0]}
    # Where the right hand is, and which way the shaft points: up and back beside the head, then out in front.
    p.grip = goes((0, (.06, .40, .88)), (.25, (-.03, .36, 1.13)), (top, (-.08, .33, 1.29)), (h - .19, (-.06, .46, 1.29)), (h - .10, (.02, .50, 1.12)),
                  (h, (.05, .47, .66)), (back, (.05, .46, .69)), (1.30, (.05, .46, .70)), (1.55, (.055, .46, .77)))
    tilt = now((0, .55), (.25, 1.35), (top, 2.38), (h - .19, 1.98), (h - .10, 1.10), (h, -.17), (back, -.09), (1.30, -.15))
    aside = now((0, .30), (.25, .55), (top, .56), (h - .19, .46), (h - .10, .26), (h, .05), (1.30, .06))
    p.shaft = unit(at(-np.sin(aside), np.cos(aside) * np.cos(tilt), np.cos(aside) * np.sin(tilt)))
    p.face = at(0, np.sin(tilt), -np.cos(tilt))
    p.apart = now((0, .22), (.25, .40), (top, .42), (h - .10, .24), (h, .13), (back, .13), (1.30, .13), (1.55, .14))
    for s in SIDE:
        p.shrug[s] = [now((0, .0), (top, .050), (h, .0), (1.30, .0)), now((0, .03), (top, .02), (h, .05), (1.30, .05))]
    p.elbows = {"R": goes((0, (.80, -.40, -.50)), (top, (.75, -.10, -.65)), (h, (.90, -.20, -.10)), (1.30, (.90, -.25, -.20))),
                "L": goes((0, (-.85, -.10, -.50)), (top, (-.95, -.05, -.15)), (h, (-.95, -.10, -.10)), (1.30, (-.95, -.10, -.20)))}
    p.load = [now((0, 0), (top, .02), (h - .05, .04), (h + .06, -.06), (h + .20, .03), (h + .34, -.01), (1.5, 0)), 0,
              now((0, 0), (top, -.03), (h + .08, .03), (h + .24, -.015), (1.5, 0))]
    p.load_at = at(0, 0, now((0, 0), (h - .06, .012), (h + .06, -.012), (h + .20, .008), (h + .34, 0), (1.6, 0)))
    p.tail = [now((0, 0), (top, .15), (h - .05, .50), (h + .12, -.35), (h + .30, .12), (1.5, 0)), 0]
    p.feather = now((0, 0), (top, -.10), (h - .04, .22), (h + .08, -.28), (h + .22, .14), (h + .36, -.05), (1.5, 0))
    p.tools = [now((0, 0), (top, -.05), (h + .05, .25), (h + .24, -.06), (1.5, .04)), 0]
    p.hang = now((0, .04), (top, -.02), (h + .04, .22), (h + .22, .08), (1.30, .10))
    return p


def die(t):  # 2.2 seconds: the knees give way, the load drags them over, and they end on their right side.
    p = idle(0)
    fall, still = 1.12, 1.62  # When the shoulder hits the ground, and when all has come to rest.
    p.even = keys(t, (0, 0), (.4, .5), (fall, .8), (2.2, .8))
    over = keys(t, (.22, 0), (.55, .16), (.82, .62), (fall, 1.52), (fall + .11, 1.44), (fall + .24, 1.52), (2.2, 1.52))
    p.over = turn(0, 0, over)
    p.hips = curve(t, (0, p.hips), (.20, (-.02, .02, -.07)), (.52, (-.02, .05, -.36)), (.72, (.03, .05, -.50)), (fall - .10, (.13, .03, -.70)),
                   (fall + .10, (.17, .02, -.74)), (still, (.17, .02, -.735)), (2.2, (.17, .02, -.735)))
    p.hips_turn = [keys(t, (0, 0), (.25, -.18), (.60, .05), (fall, -.10), (2.2, -.10)), keys(t, (0, 0), (.6, -.05), (fall, .06), (2.2, .06)), 0]
    p.chest = [keys(t, (0, 0), (.18, .07), (.50, -.42), (.80, -.30), (fall, -.20), (still, -.26), (2.2, -.26)),
               keys(t, (0, 0), (.50, -.12), (fall, .10), (2.2, .10)), keys(t, (0, 0), (.50, .06), (.8, -.10), (fall, .06), (2.2, .04))]
    p.look = [keys(t, (0, p.look[0]), (.18, .16), (.50, -.45), (.85, -.10), (fall + .04, -.30), (still, -.34), (2.2, -.34)),
              keys(t, (0, p.look[1]), (.50, -.10), (2.2, .05)),
              keys(t, (0, p.look[2]), (.50, .16), (.90, -.30), (fall + .05, .08), (still, .04), (2.2, .04))]
    for s, side in SIDE.items():
        p.shrug[s] = [keys(t, (0, 0), (.20, .03), (.6, .0), (2.2, 0)), keys(t, (0, 0), (fall, .03), (2.2, .03))]
    p.load = [keys(t, (0, 0), (.30, -.05), (.62, .05), (fall, .02), (fall + .10, -.04), (still, .0), (2.2, 0)), 0,
              keys(t, (0, 0), (.45, .05), (.80, .05), (fall - .05, -.09), (fall + .10, -.04), (still, -.07), (2.2, -.07))]
    p.tail = [keys(t, (0, 0), (.5, .4), (fall, -.2), (fall + .15, .3), (still, .1), (2.2, .1)), keys(t, (.6, 0), (fall, -.4), (still, .7), (2.2, .7))]
    p.feather = keys(t, (0, 0), (.3, .2), (.6, -.3), (fall, .2), (fall + .12, -.35), (still, -.1), (2.2, -.1))
    p.tools = [keys(t, (0, 0), (.5, .3), (fall, .1), (2.2, .2)), keys(t, (.5, 0), (fall, -.3), (fall + .15, .15), (still, .10), (2.2, .10))]
    p.slip = at(-.095, .015, 0) * ease((t - .7) / .4)
    p.hang = keys(t, (0, 0), (.5, .30), (fall, .1), (2.2, .15))
    # Down on the knees first. Then the legs lie on each other, half drawn up.
    side_on = turn(0, 0, 1.50)
    for s, x, z, y, late in (("R", .43, .094, -.30, 0.), ("L", .50, .235, -.20, .05)):
        heel = keys(t, (.10, 0), (.55, 1.05), (.80, 1.15), (2.2, 1.15))
        foot = p.feet[s]
        p.feet[s] = [*curve(t, (.2, foot[:2]), (.6, (foot[0], foot[1] - .06)), (2.2, (foot[0], foot[1] - .06))), 0, foot[3], heel, 0]
        p.loose[s] = (ease((t - .68 - late) / .42), at(-x, y, z) + at(0, 0, keys(t, (.7, .07 if s == "R" else .24), (fall + .06 + late, .03), (fall + .16 + late, 0), (2.2, 0))),
                      side_on @ turn(-.75 if s == "R" else -.55))
        p.knees[s] = curve(t, (.2, at(np.sin(foot[3]), np.cos(foot[3]), 0)), (.9, (SIDE[s] * .15, 1, 0)), (fall, (0, 1, .05)), (2.2, (0, 1, .05)))
    # The mallet drops across the thighs, and then lies before them.
    loose = ease((t - .50) / .55)
    p.with_chest = 1 - loose
    lies = curve(t, (.4, (.20, .36, .80)), (.8, (.28, .38, .46)), (fall + .02, (.40, .33, .075)), (fall + .12, (.40, .33, .10)),
                 (fall + .22, (.40, .33, .060)), (2.2, (.40, .33, .060)))
    p.grip = (GRIP["R"] + at(0, .05, .11) * ease((t - .15) / .35)) * (1 - loose) + lies * loose
    p.face = unit(FACE * (1 - loose) + at(-.24, .97, 0) * loose)
    p.elbows["R"] = curve(t, (.55, p.elbows["R"]), (fall - .1, (-.12, .30, -.90)), (2.2, (-.12, .30, -.90)))
    lies = curve(t, (.4, SHAFT), (.8, (-.05, .50, .60)), (fall + .02, (.97, .24, .05)), (fall + .12, (.97, .24, .10)),
                 (fall + .22, (.97, .24, .035)), (2.2, (.97, .24, .035)))
    p.shaft = unit(SHAFT * (1 - loose) + lies * loose)
    p.apart = keys(t, (0, APART), (.6, APART), (.95, .28), (2.2, .28))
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
