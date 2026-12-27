"""The Bridgeward's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are. `animate` makes one
action per clip.

They look along +Y, and their right side is +X. A positive pitch lifts the nose, or swings
a leg forward, a positive yaw turns to the left, and a positive roll leans to the right.
A clip says where the shield and the sword are, and the arms follow. The shield is strapped to
the forearm, so they move as one. Feet go to places on the ground, and roll over their soles.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import bones  # noqa: E402
import stance as S  # noqa: E402
from bones import ease, keys, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't
# slide.
RUN, WALK = 3.6, 1.4
# Seconds that a blow takes, and when it lands: a thrust, and a cut from above.
STAB, STAB_HIT = 1.1, 0.45
STRIKE, STRIKE_HIT = 1.1, 0.45


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / np.linalg.norm(v)


# --- The body at rest, as in stance.py -------------------------------------

SIDE = {"R": 1, "L": -1}
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE = ({s: d[x] for s, x in SIDE.items()} for d in (S.SHOULDER, S.ELBOW, S.WRIST, S.HIP, S.KNEE, S.ANKLE))
FACING = {s: S.TOES[x] for s, x in SIDE.items()}  # Of the feet: radians to the right.
TOES = {s: at(np.sin(a), np.cos(a), 0) for s, a in FACING.items()}
FLOOR = {s: ANKLE[s] * [1, 1, 0] for s in SIDE}
PELVIS, WAIST, CHEST, NECK = at(.042, -.022, .945), at(.026, -.016, 1.065), at(.010, -.014, 1.215), at(.007, -.024, 1.525)
GRIP, SHAFT = S.GRIP[1], S.SHAFT[1]
HILT = at(-.21, .02, 1.075)  # Where the scabbard hangs.
SHEATH = unit(at(-.15, -.50, -.85))
SOLE = [(.112, .0045), (.165, .0075), (.200, .0142), (.2115, .022)]  # Its front from the side. Heels lift around it.
HEEL = -.077  # Toes lift around this.

# Name: parent, head, tail. The left hand goes with its forearm, and the shield too.
BONES = {
    "hips": (None, PELVIS, WAIST),
    "spine": ("hips", WAIST, CHEST),
    "chest": ("spine", CHEST, NECK),
    "head": ("chest", NECK, NECK + at(0, 0, .2)),
    "scabbard": ("hips", HILT, HILT + SHEATH * .3),
}
for s in SIDE:
    BONES |= {
        f"{s}_upper": ("chest", SHOULDER[s], ELBOW[s]), f"{s}_fore": (f"{s}_upper", ELBOW[s], WRIST[s]),
        f"{s}_thigh": ("hips", HIP[s], KNEE[s]), f"{s}_shin": (f"{s}_thigh", KNEE[s], ANKLE[s]),
        f"{s}_foot": (f"{s}_shin", ANKLE[s], FLOOR[s] + TOES[s] * .13 + at(0, 0, .03)),
        f"{s}_front": ("hips", HIP[s], HIP[s] + at(0, .10, -.35)), f"{s}_back": ("hips", HIP[s], HIP[s] - at(0, .10, .35)),
    }
BONES["R_hand"] = ("R_fore", WRIST["R"], GRIP)


# --- Weights ---------------------------------------------------------------

BLEND = .26  # How wide the cloth between the two thighs is, that follows both.
MIDDLE = at(.036, -.010, 0)  # Of the skirt.


def skirted(w, v, some):
    """The skirt goes before the thighs, hangs behind them, or lies on their outer sides."""
    x, y, z = v.T
    right = ease((x - MIDDLE[0]) / BLEND + .5)
    hang = ease((1.050 - z) / .090)
    w["hips"][some] = (1 - hang)[some]
    for s, share in ("R", right), ("L", 1 - right):
        out, ahead = np.maximum((x - MIDDLE[0]) * SIDE[s], 0) / .20, (y - MIDDLE[1]) / .16
        size = np.maximum(np.hypot(out, ahead), 1e-6)
        aside = ease((out / size - .40) / .55)
        front = ease((ahead / size + .35) / .70)
        w[f"{s}_thigh"][some] = (hang * share * aside)[some]
        w[f"{s}_front"][some] = (hang * share * (1 - aside) * front)[some]
        w[f"{s}_back"][some] = (hang * share * (1 - aside) * (1 - front))[some]


def weights(v, t, part):
    """How much each point follows each bone. `part` has the name of its shape."""
    w = {name: np.zeros(len(v)) for name in BONES}
    x, y, z = v.T
    begins = lambda *names: np.char.startswith(part[:, None], names).any(1)

    def split(parent, child, share):
        w[child] += w[parent] * share
        w[parent] = w[parent] * (1 - share)

    def across(before, joint, after):
        """How far past a bent joint, square to both sides of it alike."""
        return (v - joint) @ unit(unit(after - joint) + unit(joint - before))

    for name, bone in (("Head", "head"), ("Helmet", "head"), ("Peak", "head"), ("Crest", "head"), ("Collar", "chest"), ("Scarf", "chest"), ("Braid", "head"), ("Mantle", "chest"),
                       ("Cuirass", "chest"), ("PlateStrap", "chest"), ("Coat", "hips"), ("Belt", "hips"), ("Scabbard", "scabbard"), ("HandLeft", "L_fore"), ("Shield", "L_fore"),
                       ("HandRight", "R_hand"), ("Blade", "R_hand"), ("Guard", "R_hand"), ("Pommel", "R_hand"), ("Grip", "R_hand"), ("River", "R_hand")):
        w[bone][begins(name)] = 1
    split("head", "chest", begins("Head") * ease((1.590 - z) / .07) * np.where(y > .06, .35, 1.))
    split("head", "chest", begins("Braid") * ease((1.600 - z) / .09))
    split("chest", "head", begins("Collar", "Scarf") * .35 * ease((z - 1.53) / .05))
    split("hips", "spine", begins("Coat") * ease((z - 1.075) / .07))
    split("spine", "chest", begins("Coat") * ease((z - 1.140) / .13))
    split("chest", "spine", begins("Cuirass") * .5 * ease((1.150 - z) / .06))
    for s, side in SIDE.items():
        word = "Right" if s == "R" else "Left"
        out = unit(ELBOW[s] - SHOULDER[s])
        along = (v - SHOULDER[s]) @ out
        split("chest", f"{s}_upper", begins("Mantle", "ScarfEnd") * .80 * ease((x * side - .100) / .14) * ease((z - 1.18) / .10))
        w[f"{s}_upper"][begins("MailSleeve" + word, "Sleeve" + word, "Cuff" + word, "ShoulderPlate" + word, "Lames" + word)] = 1
        split(f"{s}_upper", "chest", begins("MailSleeve" + word, "Sleeve" + word) * .60 * ease((.100 - along) / .13))
        split(f"{s}_upper", "chest", begins("ShoulderPlate" + word) * .50)
        split(f"{s}_upper", f"{s}_fore", begins("Sleeve" + word, "Cuff" + word) * ease((across(SHOULDER[s], ELBOW[s], WRIST[s]) + .050) / .10))
        w[f"{s}_thigh"][begins("Trouser" + word)] = 1
        w[f"{s}_shin"][begins("Boot" + word, "Greave" + word)] = 1
        split(f"{s}_thigh", "hips", begins("Trouser" + word) * .8 * ease((z - .80) / .12))
        split(f"{s}_thigh", f"{s}_shin", begins("Trouser" + word) * ease((across(HIP[s], KNEE[s], ANKLE[s]) + .060) / .12))
        split(f"{s}_shin", f"{s}_foot", begins("Boot" + word) * ease((.165 - z) / .08))
    split("R_hand", "R_fore", begins("HandRight") * .5 * ease((-.085 - S.HANDS[1].local(v)[:, 0]) / .02))
    skirted(w, v, begins("Skirt", "Gore"))
    hung = begins("BeltTail")
    skirted(w, v - at(0, .02, 0), hung)
    for name in "Key", "Rope", "Horn", "Pouch":  # These are stiff, and lie on the skirt.
        some = part == name
        if some.any():
            one = {bone: np.zeros(1) for bone in BONES}
            skirted(one, v[some].mean(0)[None], np.ones(1, bool))
            for bone in BONES:
                w[bone][some] = one[bone][0]
    # No more than four for each.
    names = list(w)
    all_ = np.stack([w[n] for n in names], 1)
    all_[all_ < np.sort(all_, 1)[:, -4][:, None]] = 0
    all_ /= all_.sum(1, keepdims=True)
    return dict(zip(names, all_.T))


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


def axes(a, b):
    b = unit(b - a * (b @ a))
    return np.stack([a, b, np.cross(a, b)], 1)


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
    first = axes(unit(middle - start), new) @ axes(unit(b - a), old).T
    second = axes(unit(start + way * far - middle), new) @ axes(unit(c - b), old).T
    return put(first, a, start), put(second, b, middle)


def levelled(left, right):
    """The turn that puts what is on both sides level, and square to the way ahead."""
    way = right - left
    yaw = turn(0, -np.arctan2(way[1], way[0]))
    way = yaw @ way
    return turn(0, 0, np.arctan2(way[2], way[0])) @ yaw


EVEN = {"hips": levelled(HIP["L"], HIP["R"]), "chest": levelled(SHOULDER["L"], SHOULDER["R"])}  # From standing on one leg to standing on both.
SHIELD = np.stack([S.SHIELD_ALONG, S.SHIELD_UP, S.SHIELD_OUT], 1)
PULL = 1  # How far one thigh takes the cloth over the other along.
CLEAR = .13  # How far cloth stays off a thigh that pushes it, in radians.
INWARD = .7  # How much of a thigh's swing towards the other one the cloth follows.
UNDER = .9  # How much such a swing pushes the cloth ahead.


LYING = .035  # How high the middle of the scabbard is over the ground, if it lies there.
HEM = {(s, name): np.array([MIDDLE + at(x * SIDE[s], y, .49) for x, y in ((.02, .22 * way), (.13, .18 * way), (.18, .12 * way))]) for s in SIDE for name, way in (("front", 1), ("back", -1))}


def off_ground(hips, r, joint, hem):
    """Turns a part of the skirt further, if it's in the ground."""
    low = lambda more: min(go(hips, turn(more) @ r @ (q - joint) + joint)[2] for q in hem)
    if low(0) > .012:
        return r
    way = 1 if low(.02) > low(-.02) else -1
    tries = np.arange(0, 1.8, .02) * way
    heights = np.array([low(x) for x in tries])
    enough = np.flatnonzero(heights > .012)
    i = enough[0] if len(enough) else int(np.argmax(heights))
    x = tries[i]
    if len(enough) and i:  # Exactly as far as it needs, so that it moves smoothly.
        x = tries[i - 1] + (tries[i] - tries[i - 1]) * (.012 - heights[i - 1]) / (heights[i] - heights[i - 1])
    return turn(x) @ r


class Pose:
    """What the body does at one moment. Turns are pitch, yaw and roll in radians, and are
    those of the world, not from the bone before."""

    def __init__(self):
        self.even = 1.  # 0 is the stance of the high-detail model, with the weight on one leg.
        self.hips, self.hips_turn, self.chest, self.look = at(0, 0, 0), [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]
        self.over = np.eye(3)  # Turns the whole body, for a fall.
        # Of each foot: where its ankle is over, how high, which way it points, heel up, toes up.
        self.feet = {s: [*ANKLE[s][:2], 0., FACING[s], 0., 0.] for s in SIDE}
        self.loose = {}  # Or how much its ankle is somewhere else, where, and its turn.
        self.knees = {}
        # Where the sword is held and which way it points. Where the middle of the shield is, and
        # which way it faces and which way is up on it. They go with the chest, or stay in the world.
        self.grip, self.shaft, self.elbow = GRIP, SHAFT, at(.60, -.70, -.45)
        self.shield, self.faces, self.up = S.SHIELD, S.SHIELD_OUT, S.SHIELD_UP
        self.with_chest = 1.
        # Or how much the arms are somewhere else in the world: where the sword is held, which way it
        # points, where the left elbow is, which way the shield faces, and which way the forearm points.
        self.laid = 0., None
        self.plumb = 1.  # How much the skirt hangs straight down. If they lie, it doesn't.
        self.hang = [0., 0.]  # How far the skirt swings forward, in front and behind.
        self.sag = 0.  # How far its front sinks on to the thighs, if they lie.
        self.sheath = [0., 0.]  # The scabbard: pitch and roll.
        self.lies = 0., SHEATH  # Or how much it points somewhere else.


def matrices(pose, exact=False):
    """Where each bone is, as a move from its rest position. `exact` tells how far each limb falls short too."""
    p, m, short = pose, {}, {}
    even = {name: between(np.eye(3), r, p.even) for name, r in EVEN.items()}
    hips, chest, look = p.over @ turn(*p.hips_turn) @ even["hips"], p.over @ turn(*p.chest) @ even["chest"], p.over @ turn(*p.look) @ S.HEAD_FRAME.T
    m["hips"] = put(hips, PELVIS, PELVIS + p.hips)
    m["spine"] = put(between(hips, chest, .5), WAIST, go(m["hips"], WAIST))
    m["chest"] = put(chest, CHEST, go(m["spine"], CHEST))
    m["head"] = put(look, NECK, go(m["chest"], NECK))
    held = between(np.eye(3), chest, p.with_chest)
    placed = lambda q: go(m["chest"], q) * p.with_chest + q * (1 - p.with_chest)

    # The shield, and the arm that is strapped to it.
    out = unit(held @ p.faces)
    up = held @ p.up
    up = unit(up - out * (up @ out))
    r = np.stack([np.cross(out, up), up, out], 1) @ SHIELD.T
    grip, shaft, wish = placed(p.grip), unit(held @ p.shaft), placed(p.shield) + r @ (ELBOW["L"] - S.SHIELD)
    share, there = p.laid
    if share > 0:
        out = unit(there[3])
        along = unit(there[4] - out * (there[4] @ out))
        r = between(r, np.stack([along, np.cross(along, out), out], 1) @ SHIELD.T, share)
        grip, shaft, wish = grip * (1 - share) + there[0] * share, unit(shaft * (1 - share) + unit(there[1]) * share), wish * (1 - share) + there[2] * share
    socket = go(m["chest"], SHOULDER["L"])
    joint = socket + unit(wish - socket) * S.UPPER
    short["shield"] = np.linalg.norm(wish - joint)
    m["L_fore"] = put(r, ELBOW["L"], joint)
    one, two = unit(ELBOW["L"] - SHOULDER["L"]), unit(joint - socket)
    old, new = np.cross(one, WRIST["L"] - ELBOW["L"]), np.cross(two, r @ (WRIST["L"] - ELBOW["L"]))
    m["L_upper"] = put(axes(two, new) @ axes(one, old).T, SHOULDER["L"], socket)

    # The sword. The hand goes round its grip until the wrist is as straight as it can be.
    socket, pole = go(m["chest"], SHOULDER["R"]), chest @ unit(p.elbow)
    fore = grip - socket
    for _ in range(15):
        knuckles = unit(fore - shaft * (fore @ shaft))
        back = np.cross(knuckles, shaft)
        wrist = grip - knuckles * .084 + back * .020 - shaft * .004
        fore = wrist - S.bend(socket, wrist, S.UPPER, S.LOWER, pole)
    hand = np.stack([knuckles, back, shaft], 1) @ S.HANDS[1].frame
    m["R_hand"] = put(hand, WRIST["R"], wrist)
    m["R_upper"], fore = bent((SHOULDER["R"], ELBOW["R"], WRIST["R"]), socket, wrist, pole)
    short["sword"] = np.linalg.norm(go(fore, WRIST["R"]) - wrist)
    # The forearm turns by half as much as the hand, so that the wrist doesn't wring.
    joint = go(fore, ELBOW["R"])
    along = unit(go(fore, WRIST["R"]) - joint)
    q = Matrix((hand @ fore[:3, :3].T).tolist()).to_quaternion()
    angle = 2 * np.arctan2(np.array([q.x, q.y, q.z]) @ along, q.w)
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    m["R_fore"] = put(around(along, angle * .5) @ fore[:3, :3], ELBOW["R"], joint)
    short["wrist"] = np.arccos(np.clip(knuckles @ along, -1, 1))

    # The legs.
    for s in SIDE:
        x, y, z, facing, heel, toes = p.feet[s]
        flat = put(turn(0, FACING[s] - facing), FLOOR[s], at(x, y, z))
        level = np.cross(TOES[s], [0, 0, 1.])
        spot = lambda y, z: FLOOR[s] + TOES[s] * y + at(0, 0, z)
        rolls = SOLE[0][0]  # It rolls over the front of its sole, and doesn't slide.
        for (a, b), (c, d), k in zip(SOLE, SOLE[1:] + [(9, 9)], range(9)):
            if heel <= np.arctan2(d - b, c - a) or k == len(SOLE) - 1:
                break
            rolls += np.hypot(c - a, d - b)
        m[f"{s}_foot"] = flat @ (put(around(level, -heel), spot(a, b), spot(rolls, 0)) if heel > 0 else put(around(level, toes), spot(HEEL, 0), spot(HEEL, 0)))
        if s in p.loose:
            share, ankle, r = p.loose[s]
            here = m[f"{s}_foot"]
            m[f"{s}_foot"] = put(between(here[:3, :3], r, share), ANKLE[s], go(here, ANKLE[s]) * (1 - share) + ankle * share)
        socket, end = go(m["hips"], HIP[s]), go(m[f"{s}_foot"], ANKLE[s])
        ahead = p.knees.get(s, at(np.sin(facing), np.cos(facing), 0))
        m[f"{s}_thigh"], m[f"{s}_shin"] = bent((HIP[s], KNEE[s], ANKLE[s]), socket, end, ahead)
        short[f"{s} foot"] = np.linalg.norm(go(m[f"{s}_shin"], ANKLE[s]) - end)

    # The skirt hangs down, unless a thigh is in the way. The other thigh pulls at it too.
    thigh = {s: hips.T @ m[f"{s}_thigh"][:3, :3] for s in SIDE}
    swung = {s: np.arctan2(*(thigh[s] @ (KNEE[s] - HIP[s]))[1:] * [1, -1]) - np.arctan2(*(KNEE[s] - HIP[s])[1:] * [1, -1]) for s in SIDE}
    # Cloth goes out with a thigh, but only partly in. A thigh that comes in gets under cloth that
    # lies further back, and pushes it ahead.
    aside = {s: thigh[s] @ turn(swung[s]).T for s in SIDE}
    outward = {s: (aside[s] @ at(0, 0, -1.))[0] * SIDE[s] for s in SIDE}
    reach = {s: {1: swung[s] + UNDER * max(-outward[s], 0) - p.sag, -1: swung[s]} for s in SIDE}
    below = hips.T @ at(0, 0, -1.)
    plumb = np.arctan2(below[1], -below[2]) * p.plumb  # Which way is down for the hips.
    for s, other in ("R", "L"), ("L", "R"):
        along = between(np.eye(3), aside[s], INWARD + (1 - INWARD) * ease(outward[s] / .10))
        for name, way, loose in ("front", 1, p.hang[0]), ("back", -1, p.hang[1]):
            loose += plumb
            hang = loose + PULL * max((reach[other][way] - loose) * way, 0) * way
            past = (reach[s][way] - hang) * way
            pushed = along @ turn(reach[s][way] + way * CLEAR * ease(past / .30))
            r = between(turn(hang), pushed, ease((past + .14) / .28))
            m[f"{s}_{name}"] = m["hips"] @ put(off_ground(m["hips"], r, HIP[s], HEM[s, name]), HIP[s], HIP[s])
    r = hips @ turn(p.sheath[0], 0, p.sheath[1])
    share, way = p.lies
    r = between(r, shortest(r @ SHEATH, unit(way)) @ r, share)
    top, way = go(m["hips"], HILT), r @ SHEATH
    deepest = (LYING - top[2]) / .80
    if way[2] < deepest:  # Its tip slides over the ground.
        flat = unit(way * [1, 1, 0]) * np.sqrt(max(1 - deepest ** 2, 0))
        r = shortest(way, flat + at(0, 0, deepest)) @ r
    m["scabbard"] = put(r, HILT, top)
    m = {name: Matrix(m[name].tolist()) for name in BONES}
    return (m, short) if exact else m


# --- Clips -----------------------------------------------------------------

def loop(t, length, *points):
    """A smooth curve through (time, value) points that ends as it begins."""
    before, after = [(a - length, b) for a, b in points], [(a + length, b) for a, b in points]
    return keys(t, *before, *points, *after)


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
    shift = now((.2, 0), (1.1, .0), (1.9, 1), (3.0, 1), (3.8, 0))  # The weight, from right to left.
    p.even = .10 + .50 * shift
    p.hips = at(-.045 * shift, .006 * wave(u), -.006 - .010 * shift)
    p.hips_turn = [0, .03 * shift, 0]
    p.chest = [.014 * breath - .015 * shift, .05 * shift - .02, .015 * shift]
    p.look = [now((0, -.02), (.9, -.05), (1.9, .02), (3.0, -.03)) + .010 * breath, now((0, .06), (.5, -.36), (1.25, -.40), (2.0, .34), (3.0, .40), (3.7, .10)), .02 * wave(u)]
    p.grip = at(.350, .085, .945 + .006 * breath)
    p.shaft = unit(at(.06 + .03 * wave(u, .1), .88, -.30 + .05 * wave(u, .3)))
    p.elbow = at(.60, -.80, -.10)
    p.shield = at(-.285, .225, 1.110 + .006 * breath)
    p.faces, p.up = unit(at(-.66, .75, .06 + .015 * breath)), at(-.03, 0, 1)
    p.hang = [.012 * wave(u, .3)] * 2
    p.sheath = [.02 * wave(u, .1), .02 * wave(u, .35)]
    return p


def ready(t):  # 2 seconds, a loop: an enemy is in reach.
    p, u = Pose(), t / 2
    sway, dip = wave(u), wave(u * 2, .1)
    p.hips = at(-.030 + .006 * sway, -.010 + .012 * sway, -.105 + .008 * dip)
    p.hips_turn = [-.06, -.42 + .015 * sway, 0]
    p.chest = [-.17 + .012 * dip, -.44 - .025 * sway, .02]
    p.look = [-.07, -.03 + .03 * wave(u, .2), .02]
    p.feet = {"R": [.150, -.250, 0, .85, 0, 0], "L": [-.135, .235, 0, .02, 0, 0]}
    p.with_chest = .6
    p.grip = at(.400 + .004 * sway, .015 - .012 * sway, 1.150 + .008 * dip)
    p.shaft = unit(at(-.06 + .02 * sway, .74, .66 + .03 * wave(u, .3)))
    p.elbow = at(.62, -.62, -.50)
    p.shield = at(-.120, .400 + .006 * sway, 1.225 + .008 * dip)
    p.faces, p.up = unit(at(-.22, .96, .10)), at(.05, 0, 1)
    p.hang = [.01 * sway] * 2
    return p


def walk(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))  # Twice a cycle.
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    p.hips = at(-.038 - .020 * once(.31), 0, -.052 + .015 * beat(.33))
    p.hips_turn = [-.05, -.10 * once(.02), -.035 * once(.30)]
    p.chest = [-.09 + .012 * beat(.15), .06 * once(.04) - .06, .025 * once(.33)]
    p.look = [-.03 - .008 * beat(.15), .02 * once(.1), 0]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, .60, WALK, .075, .62, .26)
        p.feet[s] = [SIDE[s] * .088, y - .012, z, SIDE[s] * .12, heel, toes]
    p.grip = at(.365, .070 + .060 * once(.04), .965 + .008 * beat(.42))
    p.shaft = unit(at(.07, .90, -.06 + .07 * once(.10) + .03 * beat(.45)))
    p.elbow = at(.80, -.60, -.30)
    p.shield = at(-.215, .345, 1.185 + .008 * beat(.42))
    p.faces, p.up = unit(at(-.42, .88, .24)), at(.03 * once(.3), 0, 1)
    p.hang = [-.02 + .04 * beat(.2)] * 2
    p.sheath = [.05 * once(.45), .03 * beat(.2)]
    return p


def run(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    down = .26
    p.hips = at(-.036 - .012 * once(.12), 0, -.074 + .032 * beat(.385))
    p.hips_turn = [-.16 + .03 * beat(.10), -.17 * once(.0), -.050 * once(.14)]
    p.chest = [-.27 + .030 * beat(.36), .10 * once(.02) - .08, .040 * once(.16)]
    p.look = [-.10 + .02 * beat(.40), .03 * once(.02), 0]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, down, RUN, .235, 1.05, .10, .30)
        p.feet[s] = [SIDE[s] * .070, y - .045, z, SIDE[s] * .08, heel, toes]
    p.grip = at(.365 + .010 * once(.3), .060 + .095 * once(.02), 1.040 + .018 * beat(.46))
    p.shaft = unit(at(.04, .88, .20 + .10 * once(.06) + .04 * beat(.48)))
    p.elbow = at(.74, -.66, -.24)
    p.shield = at(-.125 + .012 * once(.05), .425 - .020 * once(.02), 1.265 + .016 * beat(.46))
    p.faces, p.up = unit(at(-.26, .92, .40)), at(.05 * once(.2), 0, 1)
    p.hang = [-.10 + .08 * beat(.22), -.16 + .10 * beat(.24)]
    p.sheath = [-.10 + .10 * beat(.30), .05 * once(.35)]
    return p


def released(p):
    """Leaves the sword and the shield where they are in the world."""
    chest = np.array(matrices(p)["chest"])
    held = between(np.eye(3), chest[:3, :3], p.with_chest)
    placed = lambda q: go(chest, q) * p.with_chest + q * (1 - p.with_chest)
    p.grip, p.shield = placed(p.grip), placed(p.shield)
    p.shaft, p.faces, p.up = (unit(held @ q) for q in (p.shaft, p.faces, p.up))
    p.with_chest = 0.
    arm = np.array(matrices(p)["L_fore"])
    p.arms = p.grip, p.shaft, go(arm, ELBOW["L"]), p.faces, arm[:3, :3] @ S.SHIELD_ALONG
    return p


def stepped(t, foot, leaves, lands, to, back, home, high=.07):
    """A foot that goes somewhere, and home again later."""
    x, y, _, facing, _, _ = foot
    go_, come = ease((t - leaves) / (lands - leaves)), ease((t - back) / (home - back))
    share = go_ - come
    lift = high * (np.sin(np.pi * go_) + .8 * np.sin(np.pi * come))
    return [x + (to[0] - x) * share, y + (to[1] - y) * share, lift, facing + (to[2] - facing) * share, 0., .30 * np.sin(np.pi * go_) + .22 * np.sin(np.pi * go_) * go_]


def stab(t):  # 1.1 seconds: a thrust past the edge of the shield, with a step into it.
    p, h = released(ready(0)), STAB_HIT
    to = lambda now, *rest: keys(t, (0, now), *rest, (STAB, now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (STAB, now))
    back = h - .27  # Drawn back furthest.
    p.hips = goes(p.hips, (back, (-.015, -.075, -.125)), (h, (-.050, .225, -.180)), (h + .09, (-.050, .235, -.178)), (.92, p.hips))
    p.hips_turn = [to(p.hips_turn[0], (h, -.12), (h + .09, -.12), (.92, p.hips_turn[0])), to(p.hips_turn[1], (back, -.55), (h, -.02), (h + .09, .0), (.92, p.hips_turn[1])), 0]
    p.chest = [to(p.chest[0], (back, -.12), (h, -.31), (h + .09, -.32), (.92, p.chest[0])), to(p.chest[1], (back, -.70), (h, .44), (h + .09, .46), (.92, p.chest[1])), to(.02, (h, .05), (.92, .02))]
    p.look = [to(p.look[0], (h, -.06), (.92, p.look[0])), to(p.look[1], (back, .02), (h, .06), (.92, p.look[1])), .02]
    p.feet["L"] = stepped(t, p.feet["L"], back - .02, h - .05, (-.140, .560, .02), .62, .90)
    p.feet["R"] = [.150, -.250, 0, to(.85, (h, .60), (.92, .85)), to(0, (back, .0), (h, .42), (h + .09, .44), (.92, .02)), 0]
    p.grip = goes(p.grip, (back, (.385, -.170, 1.125)), (h - .09, (.300, .360, 1.090)), (h, (.180, .770, 1.075)), (h + .08, (.180, .765, 1.070)), (.78, (.310, .200, 1.100)), (.96, p.grip))
    p.shaft = unit(goes(p.shaft, (back, (.05, .95, .30)), (h - .09, (.0, .98, .16)), (h, (-.09, .99, .09)), (h + .08, (-.09, .99, .07)), (.78, (.0, .92, .36)), (.96, p.shaft)))
    p.elbow = goes(p.elbow, (back, (.60, -.78, .10)), (h, (.75, -.25, -.55)), (.90, p.elbow))
    p.shield = goes(p.shield, (back, p.shield + at(-.075, .025, .010)), (h, (-.300, .585, 1.165)), (h + .09, (-.300, .585, 1.165)), (.92, p.shield))
    p.faces = unit(goes(p.faces, (back, p.faces), (h, (-.38, .92, .08)), (h + .09, (-.38, .92, .08)), (.92, p.faces)))
    p.hang = [0, to(0, (h, -.06), (h + .16, .10), (.92, 0))]
    p.sheath = [to(0, (back, .05), (h, -.14), (h + .16, .10), (.92, 0)), 0]
    return p


def strike(t):  # 1.1 seconds: a cut from above, over the shield.
    p, h = released(ready(0)), STRIKE_HIT
    to = lambda now, *rest: keys(t, (0, now), *rest, (STRIKE, now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (STRIKE, now))
    top, through = h - .19, h + .10
    p.hips = goes(p.hips, (top, (-.020, -.045, -.085)), (h, (-.045, .220, -.172)), (through, (-.045, .230, -.195)), (.94, p.hips))
    p.hips_turn = [to(p.hips_turn[0], (top, .02), (h, -.13), (through, -.16), (.94, p.hips_turn[0])), to(p.hips_turn[1], (top, -.55), (h, -.08), (through, .0), (.94, p.hips_turn[1])), 0]
    p.chest = [to(p.chest[0], (top, .06), (h, -.34), (through, -.44), (.94, p.chest[0])), to(p.chest[1], (top, -.68), (h, .26), (through, .40), (.94, p.chest[1])), to(.02, (top, -.10), (h, .08), (.94, .02))]
    p.look = [to(p.look[0], (top, .02), (h, -.10), (through, -.16), (.94, p.look[0])), to(p.look[1], (h, .04), (.94, p.look[1])), .02]
    p.feet["L"] = stepped(t, p.feet["L"], top - .08, h - .03, (-.150, .500, .02), .64, .92)
    p.feet["R"] = [.150, -.250, 0, to(.85, (through, .62), (.94, .85)), to(0, (top, .10), (h, .34), (through, .44), (.94, .02)), 0]
    p.grip = goes(p.grip, (.13, (.390, .020, 1.480)), (top, (.270, -.010, 1.790)), (h - .09, (.200, .300, 1.800)), (h, (.150, .740, 1.380)), (through, (.130, .680, 1.080)), (.76, (.280, .280, 1.050)), (.97, p.grip))
    p.shaft = unit(goes(p.shaft, (.13, (.05, .30, .95)), (top, (.02, -.90, .40)), (h - .09, (.0, -.32, .95)), (h, (-.06, .97, .22)), (through, (-.12, .96, -.22)), (.76, (-.02, .95, .28)), (.97, p.shaft)))
    p.elbow = goes(p.elbow, (top, (.80, .15, -.30)), (h, (.75, -.20, -.60)), (through, (.75, -.35, -.50)), (.94, p.elbow))
    p.shield = goes(p.shield, (top, (-.170, .440, 1.200)), (h, (-.310, .500, 1.075)), (through, (-.330, .480, 1.060)), (.94, p.shield))
    p.faces = unit(goes(p.faces, (top, (-.20, .96, .16)), (h, (-.42, .90, .10)), (through, (-.46, .88, .08)), (.94, p.faces)))
    p.hang = [0, to(0, (h, -.08), (h + .18, .10), (.94, 0))]
    p.sheath = [to(0, (top, .06), (h, -.16), (h + .18, .10), (.94, 0)), 0]
    return p


def laid(t, *keys_):
    """What `Pose.laid` wants, from (time, the five of it)."""
    return [curve(t, *[(k[0], np.asarray(k[i], float)) for k in keys_]) for i in range(1, 6)]


FLAT = {"R": turn(1.15, -.70, 0), "L": turn(1.20, .45, 0)}  # How feet lie on their heels, with the toes up and out.


def die(t):  # 2 seconds: struck, their knees give way, and they fall on their back.
    p, down, still = released(ready(0)), 1.00, 1.45
    to = lambda now, *rest: keys(t, (0, now), *rest)
    p.over = turn(to(0, (.45, .06), (.66, .34), (down, 1.50), (down + .10, 1.44), (still, 1.50), (2., 1.50)), 0, to(0, (.5, .10), (down, .16), (still, .10), (2., .10)))
    p.hips = curve(t, (0, p.hips), (.14, (-.03, -.07, -.120)), (.34, (.0, -.09, -.27)), (.58, (.02, -.17, -.52)), (.80, (.04, -.34, -.765)), (.89, (.05, -.38, -.745)), (down, (.05, -.40, -.775)), (2., (.05, -.40, -.775)))
    p.hips_turn = [to(p.hips_turn[0], (.14, .08), (.40, -.10), (down, .05), (2., .05)), to(p.hips_turn[1], (.6, -.20), (down, -.05), (2., -.05)), 0]
    p.chest = [to(p.chest[0], (.12, .16), (.42, -.30), (.75, -.42), (down, -.08), (down + .09, -.14), (still, .0), (2., .0)),
               to(p.chest[1], (.12, -.72), (.5, -.30), (down, .06), (2., .06)), to(.02, (.14, -.14), (.5, .12), (down, .0), (2., .0))]
    p.look = [to(p.look[0], (.12, .20), (.42, -.55), (.80, -.62), (down + .03, -.10), (down + .12, -.20), (still, -.10), (2., -.10)),
              to(p.look[1], (.45, .25), (down, .10), (still, .42), (2., .42)), to(.02, (.45, .16), (down, .05), (2., .05))]
    late = ease((t - .62) / .42)
    for s, there, away in ("R", (.40, .235, .102), .02), ("L", (-.150, .425, .104), .08):
        p.loose[s] = (ease((t - .58 - away) / .42), at(*there) + at(0, 0, keys(t, (.8, .10), (down + .06 + away, .05), (down + .16 + away, 0), (2., 0))), FLAT[s])
        x, y, _, facing, _, _ = p.feet[s]
        p.feet[s] = [x, y + .04 * ease((t - .1) / .3) * (s == "R"), 0, facing, keys(t, (.15, 0), (.55, .55 if s == "R" else .30), (2., .2)), 0]
    p.knees = {"R": curve(t, (.3, (.75, .66, 0)), (.75, (.70, .5, .5)), (down + .1, (.92, .10, .36)), (2., (.92, .10, .36))),
               "L": curve(t, (.3, (.02, 1, 0)), (.75, (-.15, .5, .8)), (down + .1, (-.05, 0, .95)), (2., (-.05, 0, .95)))}
    p.laid = 1., laid(
        t, (0, *p.arms),
        (.16, (.46, -.08, 1.16), (.20, .72, .66), (-.30, .12, 1.18), (-.40, .90, .16), (.90, .42, .10)),
        (.48, (.52, -.02, .66), (.22, .97, .05), (-.24, .14, .92), (-.55, .80, .20), (.70, .60, -.20)),
        (.76, (.66, -.36, .42), (.15, .98, .15), (-.35, -.36, .56), (-.66, .30, .68), (-.10, .95, -.20)),
        (down + .03, (.665, -.62, .080), (.0, 1, .02), (-.365, -.86, .240), (-.36, .02, .93), (-.90, .35, .0)),
        (down + .13, (.665, -.62, .105), (.0, 1, .07), (-.368, -.86, .238), (-.33, .02, .94), (-.90, .35, .0)),
        (still, (.665, -.62, .062), (.0, 1, -.01), (-.368, -.86, .226), (-.38, .02, .92), (-.90, .35, .0)),
        (2., (.665, -.62, .062), (.0, 1, -.01), (-.368, -.86, .226), (-.38, .02, .92), (-.90, .35, .0)))
    p.elbow = curve(t, (0, p.elbow), (.6, (.85, -.4, -.3)), (down, (.30, .20, -.90)), (2., (.30, .20, -.90)))
    p.plumb = 1 - late
    p.sag = .38 * late
    p.hang = [to(0, (.45, .20), (.80, .20), (down, -.25), (still, -.38), (2., -.38)), to(0, (.45, -.12), (.75, .10), (down, .20), (2., .20))]
    p.lies = late, at(-.42, .90, -.06)
    return p


def down(t):  # 1 second: run over by a horse. Flat after a quarter of it, and up again by the end.
    p, end = released(ready(0)), released(ready(0))
    to = lambda now, *rest: keys(t, (0, now), *rest)
    home = lambda now, *rest: keys(t, (0, now), *rest, (1., now))
    p.over = turn(to(0, (.08, .30), (.21, 1.42), (.27, 1.50), (.36, 1.42), (.56, .52), (.76, .06), (1., 0)), 0, to(0, (.25, -.10), (.55, .18), (.8, .05), (1., 0)))
    p.hips = curve(t, (0, p.hips), (.08, (-.01, -.17, -.16)), (.21, (.0, -.42, -.755)), (.27, (.0, -.45, -.775)), (.37, (.0, -.46, -.765)), (.55, (.02, -.33, -.62)), (.76, (.0, -.09, -.33)), (1., end.hips))
    p.hips_turn = [home(p.hips_turn[0], (.25, .10), (.55, -.10)), home(p.hips_turn[1], (.25, -.05), (.60, -.35)), 0]
    p.chest = [home(p.chest[0], (.10, -.30), (.25, -.05), (.36, -.30), (.56, -.62), (.76, -.52)), home(p.chest[1], (.25, .10), (.56, -.30)), home(.02, (.25, 0), (.56, .16), (.8, .06))]
    p.look = [home(p.look[0], (.10, -.45), (.24, -.12), (.36, -.45), (.56, -.30), (.76, -.05)), home(p.look[1], (.3, .10)), .02]
    for s, up, lands, on in ("L", (-.17, .30, .26), .40, end.feet["L"]), ("R", (.22, .22, .38), .47, end.feet["R"]):
        share = ease(t / .12) * (1 - ease((t - lands + .13) / .13))
        p.loose[s] = share, curve(t, (0, ANKLE[s] * [0, 0, 1] + at(*on[:2], 0)), (.12, (up[0], up[1] * .5, up[2] * .6)), (.24, up), (lands, (on[0], on[1] - .02, .16))), turn(.75 * ease(t / .2), -FACING[s] * .5)
        p.feet[s] = [*on[:4], keys(t, (0, 0), (lands, 0), (.62, .42 if s == "R" else .10), (.95, 0)), 0]
    p.knees = {"L": curve(t, (0, (.02, 1, 0)), (.25, (-.25, .3, .9)), (.55, (-.25, .7, .6)), (1., (.02, 1, 0))), "R": curve(t, (0, (.75, .66, 0)), (.25, (.45, .3, .8)), (.55, (.65, .55, .45)), (1., (.75, .66, 0)))}
    p.laid = 1., laid(
        t, (0, *p.arms),
        (.10, (.46, -.10, .98), (.30, .75, .55), (-.27, -.05, 1.12), (-.12, .95, .28), (.97, .15, .10)),
        (.24, (.64, -.62, .11), (.10, .98, .16), (-.36, -.80, .46), (-.10, .34, .93), (.93, .34, .0)),
        (.37, (.60, -.60, .085), (.10, .99, .05), (-.34, -.76, .53), (-.12, .40, .90), (.95, .30, .0)),
        (.56, (.50, -.36, .20), (.25, .95, .15), (-.26, -.08, .82), (-.24, .82, .50), (.97, .20, -.05)),
        (.76, (.42, -.12, .74), (.12, .86, .48), (-.22, .30, .98), (-.24, .94, .22), (.97, .22, .0)),
        (1., *end.arms))
    p.elbow = curve(t, (0, p.elbow), (.25, (.50, .10, -.85)), (.56, (.80, -.55, -.10)), (1., end.elbow))
    low = keys(t, (0, 0), (.20, 1), (.40, 1), (.70, 0), (1., 0))
    p.plumb = 1 - low
    p.sag = .45 * low
    p.hang = [home(0, (.10, .0), (.25, -.30), (.38, -.40), (.55, -.10)), home(0, (.10, .10), (.25, .22), (.5, .15))]
    p.lies = keys(t, (0, 0), (.18, 1), (.50, 1), (.82, 0), (1., 0)), curve(t, (0, SHEATH), (.22, (-.45, .89, .0)), (.45, (-.45, .85, -.20)), (.75, (-.35, -.60, -.70)), (1., SHEATH))
    return p


def tumble(t):  # 1.5 seconds: killed at a run. They pitch over the shield, and roll on to their back.
    p = run(.36)
    to = lambda now, *rest: keys(t, (0, now), *rest)
    still = 1.20
    spin = keys(t, (0, 0), (.10, .22), (.28, 1.30), (.46, 2.75), (.62, 4.00), (.76, 4.62), (.86, 4.78), (.98, 4.70), (still, 4.72), (1.5, 4.72))
    lead = keys(t, (0, 0), (.20, -.45), (.50, -.60), (.80, -.25), (still, -.12), (1.5, -.12))
    p.over = turn(-spin) @ turn(0, lead)
    p.hips = curve(t, (0, p.hips), (.10, (-.03, .52, -.10)), (.28, (-.02, 1.22, -.30)), (.38, (-.01, 1.52, -.08)), (.47, (.0, 1.75, -.19)),
                   (.62, (.02, 2.10, -.56)), (.76, (.03, 2.33, -.755)), (.86, (.04, 2.42, -.735)), (.98, (.04, 2.47, -.775)), (1.5, (.04, 2.48, -.775)))
    p.hips_turn = [to(p.hips_turn[0], (.3, -.15), (.8, .05), (1.5, .05)), to(p.hips_turn[1], (.3, 0), (1.5, 0)), to(p.hips_turn[2], (.3, 0), (1.5, 0))]
    p.chest = [to(p.chest[0], (.28, -.40), (.46, -.95), (.62, -.70), (.78, -.10), (.90, -.14), (still, 0), (1.5, 0)), to(p.chest[1], (.3, .10), (.8, .06), (1.5, .06)), to(p.chest[2], (.3, 0), (1.5, 0))]
    p.look = [to(p.look[0], (.12, .20), (.28, -.50), (.40, -1.10), (.52, -1.20), (.64, -1.00), (.80, -.10), (.92, -.22), (still, -.10), (1.5, -.10)), to(p.look[1], (.3, .1), (.9, -.10), (still, -.38), (1.5, -.38)), 0]
    for s, there, away in ("R", (.24, .80, .108), .0), ("L", (-.30, .62, .114), .05):
        here = p.feet[s]
        side = SIDE[s] * .11
        # First they trail behind, then go over the top, bent, and slap down in front.
        path = curve(t, (0, (here[0], here[1], ANKLE[s][2] + here[2])), (.14, (side, .02 - away, .34)), (.30, (side, .52 - away, .80)), (.46, (side * 1.3, 1.55 - away * 2, 1.12)), (.62, (side * 1.6, 2.45, .86)),
                     (.76 + away, (there[0] * .9, 2.42 + there[1], .22)), (.84 + away, (there[0], 2.46 + there[1], there[2])),
                     (.93 + away, (there[0], 2.47 + there[1], there[2] + .03)), (1.03 + away, (there[0], 2.48 + there[1], there[2])), (1.5, (there[0], 2.48 + there[1], there[2])))
        r = turn(-keys(t, (0, 0), (.14, .9), (.30, 1.7), (.46, 3.1), (.62, 4.3), (.80, 5.1), (1.5, 5.12)), keys(t, (.5, 0), (.9, -.6 * SIDE[s]), (1.5, -.7 * SIDE[s])))
        p.loose[s] = ease(t / .08), path, r
        bend = unit(turn(-keys(t, (0, 0), (.14, .45), (.30, 1.25), (.46, 2.3), (.62, 3.5), (.80, 4.45), (1.5, 4.55))) @ at(SIDE[s] * .15, 1, 0))
        p.knees[s] = bend
    p.with_chest = 1.
    p.grip = to(p.grip[0], (1.5, .40)), to(p.grip[1], (.30, .28), (.6, .24), (1.5, .2)), to(p.grip[2], (.3, 1.22), (1.5, 1.2))
    p.grip = at(*p.grip)
    p.shaft = unit(curve(t, (0, p.shaft), (.30, (.55, .55, .60)), (.6, (.50, .35, .80)), (1.5, (.5, .3, .8))))
    p.shield = curve(t, (0, p.shield), (.25, (-.10, .36, 1.28)), (.60, (-.18, .32, 1.24)), (1.5, (-.18, .32, 1.24)))
    p.faces = unit(curve(t, (0, p.faces), (.25, (-.20, .96, .20)), (.60, (-.40, .90, .10)), (1.5, (-.40, .90, .10))))
    p.laid = ease((t - .56) / .26), laid(
        t, (.56, (.70, 1.95, .45), (.6, .3, .6), (-.40, 1.75, .50), (-.5, .2, .8), (-.60, .60, .10)),
        (.84, (.66, 2.12, .090), (.10, .99, .05), (-.43, 1.95, .240), (-.36, .05, .93), (-.94, .25, .0)),
        (.94, (.66, 2.14, .115), (.10, .99, .08), (-.43, 1.96, .238), (-.33, .02, .94), (-.94, .25, .0)),
        (still, (.66, 2.14, .062), (.10, .99, -.01), (-.43, 1.96, .226), (-.38, .02, .92), (-.94, .25, .0)),
        (1.5, (.66, 2.14, .062), (.10, .99, -.01), (-.43, 1.96, .226), (-.38, .02, .92), (-.94, .25, .0)))
    p.elbow = curve(t, (0, p.elbow), (.5, (.8, -.5, -.2)), (.9, (.30, -.3, -.90)), (1.5, (.30, -.30, -.90)))
    p.plumb = 1 - ease(t / .25)
    p.sag = .10 * ease((t - .66) / .3)
    p.hang = [to(p.hang[0], (.3, .30), (.6, .25), (.85, -.10), (1., -.30), (1.5, -.30)), to(p.hang[1], (.3, -.25), (.5, -.10), (.8, .22), (1.5, .20))]
    p.sheath = [to(p.sheath[0], (.35, -.35), (.7, 0), (1.5, 0)), 0]
    p.lies = ease((t - .60) / .22), at(-.52, .85, -.02)
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "die": (die, 2.0),
    "down": (down, 1.0),
    "idle": (idle, 4.0),
    "ready": (ready, 2.0),
    "run": (run, 1.0),
    "stab": (stab, STAB),
    "strike": (strike, STRIKE),
    "tumble": (tumble, 1.5),
    "walk": (walk, 1.0),
}


def animate(rig):
    bones.animate(rig, CLIPS, matrices)
