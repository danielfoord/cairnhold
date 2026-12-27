"""The Reedguard's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are. `animate` makes one
action per clip.

They look along +Y, and their right side is +X. A positive pitch lifts the nose, or swings
a leg forward, a positive yaw turns to the left, and a positive roll leans to the right.
A clip says where the pike is and where on it the hands are, and the arms follow. The right
hand never leaves the pike, but may slide on it. The left one holds the cord of the shield, or
the pike too: then the shield stays on the forearm, which goes through its loop, and moves
aside as far as the pike needs. The way it is written is the Bridgeward's.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path.append(os.path.join(os.path.dirname(HERE), "bridgeward"))
import bones  # noqa: E402
import leafshield  # noqa: E402
import pike  # noqa: E402
import stance as S  # noqa: E402
from bones import ease, keys, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't
# slide.
RUN, WALK = 3.6, 1.4
# Seconds that a blow takes, and when it lands: from high, down over the shield, and level.
STAB, STAB_HIT = 1.1, 0.45
THRUST, THRUST_HIT = 1.1, 0.45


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
PELVIS, WAIST, CHEST, NECK = at(-.037, -.020, .945), at(-.024, -.016, 1.065), at(-.008, -.014, 1.215), at(-.007, -.024, 1.525)
SEAT = (HIP["R"] + HIP["L"]) / 2  # What the skirt swings from.
LOOP = ELBOW["L"] + S.FORE[-1] * .134  # Where the forearm goes through the loop of the shield.
SHIELD = np.stack([S.SHIELD_ALONG, S.SHIELD_UP, S.SHIELD_OUT], 1)
TIP = S.SHIELD + SHIELD @ at(0, -S.SHIELD_H - .005, -.03)  # The lower end of the shield.
RINGS = [leafshield.ring_at(i) for i in (0, 1)]
HELD = float((S.GRIP[1] - pike.FOOT) @ S.PIKE_UP)  # How far up the pike the right hand is.
SOLE = [(.112, .0045), (.165, .0075), (.200, .0142), (.2115, .022)]  # Its front from the side. Heels lift around it.
HEEL = -.077  # Toes lift around this.

# Name: parent, head, tail.
BONES = {
    "hips": (None, PELVIS, WAIST),
    "spine": ("hips", WAIST, CHEST),
    "chest": ("spine", CHEST, NECK),
    "head": ("chest", NECK, NECK + at(0, 0, .2)),
    "front": ("hips", SEAT, SEAT + at(0, .10, -.35)),
    "back": ("hips", SEAT, SEAT - at(0, .10, .35)),
}
for s in SIDE:
    BONES |= {
        f"{s}_upper": ("chest", SHOULDER[s], ELBOW[s]), f"{s}_fore": (f"{s}_upper", ELBOW[s], WRIST[s]), f"{s}_hand": (f"{s}_fore", WRIST[s], S.GRIP[SIDE[s]]),
        f"{s}_thigh": ("hips", HIP[s], KNEE[s]), f"{s}_shin": (f"{s}_thigh", KNEE[s], ANKLE[s]),
        f"{s}_foot": (f"{s}_shin", ANKLE[s], FLOOR[s] + TOES[s] * .13 + at(0, 0, .03)),
    }
BONES["pike"] = ("R_hand", S.GRIP[1], S.GRIP[1] + S.PIKE_UP * .5)
BONES["shield"] = ("L_fore", LOOP, LOOP + S.SHIELD_OUT * .2)


# --- Weights ---------------------------------------------------------------

def skirted(w, v, some):
    """The skirt goes before the thighs, hangs behind them, or lies on their outer sides."""
    x, y, z = v.T
    hang = ease((1.045 - z) / .100)
    w["hips"][some] = (1 - hang)[some]
    out, ahead = (x - SEAT[0]) / .20, (y - SEAT[1]) / .16
    size = np.maximum(np.hypot(out, ahead), 1e-6)
    aside = ease((np.abs(out) / size - .42) / .55)
    front = ease((ahead / size + .35) / .70)
    for s, side in SIDE.items():
        w[f"{s}_thigh"][some] = (hang * aside * (out * side > 0))[some]
    w["front"][some] = (hang * (1 - aside) * front)[some]
    w["back"][some] = (hang * (1 - aside) * (1 - front))[some]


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

    strap = begins("ShieldStrap")
    for bone, names in {"head": "Head Helmet Finial Brim Band Badge ClothEnd Sprig", "chest": "Collar Cape Pin ShoulderScales ShieldStrap Cuirass PlateStrap", "hips": "Scales Belt",
                        "pike": "Pole Pike River", "shield": "Shield", "R_hand": "HandRight", "L_hand": "HandLeft", "L_fore": "ShieldLoop"}.items():
        w[bone][begins(*names.split()) & ~((strap | begins("ShieldLoop")) & (bone == "shield"))] = 1
    w["hips"][begins("BeltTail")] = 0
    split("head", "chest", begins("Head") * ease((1.590 - z) / .07) * np.where(y > .06, .35, 1.))
    split("chest", "head", begins("Collar") * .35 * ease((z - 1.53) / .05))
    skirted(w, v, begins("Skirt", "Gore", "Hem", "ThighPlate", "BeltTail") | begins("Scales") & (z < 1.045))
    split("hips", "spine", begins("Scales") * ease((z - 1.075) / .07))
    split("spine", "chest", begins("Scales") * ease((z - 1.140) / .13))
    split("chest", "spine", begins("Cuirass") * .5 * ease((1.150 - z) / .06))
    cape = part == "Cape"  # It hangs from the shoulders, and its lower end lies on the hips.
    split("chest", "spine", cape * (1 - ease((z - 1.140) / .13)))
    split("spine", "hips", cape * (1 - ease((z - 1.075) / .07)))
    near = np.min([np.linalg.norm(v - r, axis=1) for r in RINGS], 0)
    split("chest", "shield", strap * (1 - ease((near - .02) / .20)))
    for s, side in SIDE.items():
        word = "Right" if s == "R" else "Left"
        along = (v - SHOULDER[s]) @ unit(ELBOW[s] - SHOULDER[s])
        # What lies over an arm goes where the arm goes.
        away = np.linalg.norm(v - SHOULDER[s] - np.clip(along, 0, S.UPPER)[:, None] * unit(ELBOW[s] - SHOULDER[s]), axis=1)
        for bone in "chest", "spine", "hips":
            split(bone, f"{s}_upper", (cape | begins("ShoulderScales")) * (1 - .60 * ease((.100 - along) / .13)) * ease((CLOTH[0] - away) / CLOTH[1]) * ease((x * side - .06) / .10))
        w[f"{s}_upper"][begins("ArmScales" + word, "Sleeve" + word, "Leaf" + word)] = 1
        split(f"{s}_upper", "chest", begins("ArmScales" + word, "Sleeve" + word) * .60 * ease((.100 - along) / .13))
        split(f"{s}_upper", "chest", begins(f"Leaf{word}0") * .55 + begins(f"Leaf{word}1") * .35 + begins(f"Leaf{word}2") * .20)
        split(f"{s}_upper", f"{s}_fore", begins("Sleeve" + word) * ease((across(SHOULDER[s], ELBOW[s], WRIST[s]) + .050) / .10))
        w[f"{s}_fore"][begins("Bracer" + word)] = 1
        split(f"{s}_hand", f"{s}_fore", begins("Hand" + word) * .8 * ease((-.070 - S.HANDS[side].local(v)[:, 0]) / .03))
        w[f"{s}_thigh"][begins("Wader" + word)] = 1
        w[f"{s}_shin"][begins("Boot" + word)] = 1
        split(f"{s}_thigh", "hips", begins("Wader" + word) * .8 * ease((z - .80) / .12))
        split(f"{s}_thigh", f"{s}_shin", begins("Wader" + word) * ease((across(HIP[s], KNEE[s], ANKLE[s]) + .060) / .12))
        split(f"{s}_shin", f"{s}_foot", begins("Boot" + word) * ease((.165 - z) / .08))
    for name in "Knife", "KnifeHandle", "Lead", "LeadEnd", "Pipes", "Gourd", "Pouch":  # These are stiff, and lie on the skirt.
        some = part == name
        if some.any():
            one = {bone: np.zeros(1) for bone in BONES}
            middle = v[some].mean(0) if name[:4] not in ("Knif", "Lead") else GEAR[name[:4]]
            skirted(one, middle[None], np.ones(1, bool))
            for bone in BONES:
                w[bone][some] = one[bone][0]
    # No more than four for each.
    names = list(w)
    all_ = np.stack([w[n] for n in names], 1)
    all_[all_ < np.sort(all_, 1)[:, -4][:, None]] = 0
    all_ /= all_.sum(1, keepdims=True)
    return dict(zip(names, all_.T))


CLOTH = .26, .14  # The cape and the scales on the shoulders follow an arm that is nearer than this, and fully if it's that much nearer.
GEAR = {"Knif": at(.19, .06, .92), "Lead": at(.20, .055, .90)}  # Things of two parts, which move as one.


def attach(rig, ob, part):
    bones.attach(rig, ob, part, weights)


def make_rig():
    return bones.make_rig(BONES)


# --- Turning ---------------------------------------------------------------

def turn(pitch=0., yaw=0., roll=0.):
    a, b, c = pitch, yaw, roll
    x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    y = np.array([[np.cos(c), 0, np.sin(c)], [0, 1, 0], [-np.sin(c), 0, np.cos(c)]])
    z = np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    return z @ x @ y


def leaning(forward, yaw, right=0.):
    """The pitch, yaw and roll of someone who turns first, and then leans to where the enemy is."""
    m = turn(-forward) @ turn(0, 0, right) @ turn(0, yaw)
    return [np.arcsin(m[2, 1]), np.arctan2(-m[0, 1], m[1, 1]), np.arctan2(-m[2, 0], m[2, 2])]


def put(r, from_, to):
    """The move that turns by `r`, and takes one point to another."""
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, to - r @ from_
    return m


def go(m, p):
    return m[:3, :3] @ p + m[:3, 3]


def around(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def spun(r):
    """The axis and the angle of a turn."""
    a = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    size, cos = np.linalg.norm(a), np.trace(r) - 1
    if size > 1e-7:
        return a / size, np.arctan2(size, cos)
    if cos > 0:
        return at(1, 0, 0), 0.
    m = (r + np.eye(3)) / 2
    i = np.argmax(np.diag(m))
    return unit(m[:, i]), np.pi


def between(a, b, share):
    """Part of the way from one turn to another."""
    axis, angle = spun(b @ a.T)
    return around(axis, angle * float(share)) @ a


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


# --- Posing ----------------------------------------------------------------

EVEN = {"hips": levelled(HIP["L"], HIP["R"]), "chest": levelled(SHOULDER["L"], SHOULDER["R"])}  # From standing on one leg to standing on both.
CLEAR = .13  # How far cloth stays off a thigh that pushes it, in radians.
UNDER = .5  # How much a thigh that swings towards the other one pushes the cloth ahead.
HEM = {name: np.array([SEAT * [1, 1, 0] + at(x, y * way, .50) for x, y in ((0, .22), (.12, .20), (-.12, .20), (.18, .14), (-.18, .14))]) for name, way in (("front", 1), ("back", -1))}


def off_ground(hips, r, hem):
    """Turns a part of the skirt further, if it's in the ground."""
    low = lambda more: min(go(hips, turn(more) @ r @ (q - SEAT) + SEAT)[2] for q in hem)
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
        # The pike: where its foot is, which way it points, and how far up it each hand is.
        self.butt, self.way, self.right, self.left = pike.FOOT, S.PIKE_UP, HELD, 1.40
        self.hold = 0.  # How much the left hand is on the pike, instead of on the shield's cord.
        self.elbow, self.elbow_left = at(.60, -.70, -.45), at(-.75, -.30, -.60)
        # Where the middle of the shield is, which way it faces and which way is up on it. They
        # go with the chest, or stay in the world. On the pike, `free` is how far it turns on the
        # forearm to face there, and it doesn't matter where it is.
        self.shield, self.faces, self.up = S.SHIELD, S.SHIELD_OUT, S.SHIELD_UP
        self.with_chest, self.free = 1., .5
        self.drop = 0.  # How far down the shield hangs from the forearm then.
        self.plumb = 1.  # How much the skirt hangs straight down. If they lie, it doesn't.
        self.hang = [0., 0.]  # How far the skirt swings forward, in front and behind.
        self.sag = 0.  # How far its front sinks on to the thighs, if they lie.


def hand_on(side, grip, shaft, socket, pole):
    """A hand round a pole: where its wrist is, and its turn. It goes round the pole until the
    wrist is as straight as it can be."""
    hand = S.HANDS[side]
    fore = grip - socket
    for _ in range(15):
        knuckles = unit(fore - shaft * (fore @ shaft))
        back = np.cross(knuckles, shaft) * side
        wrist = grip - knuckles * .084 + back * (.020 + (hand.more if side == 1 else .0040)) - shaft * (.004 + .020 * (side == 1))
        fore = wrist - S.bend(socket, wrist, S.UPPER, S.LOWER, pole)
    return wrist, np.stack([knuckles, back, shaft], 1) @ hand.frame


def reachable(side, s, butt, way, socket, long=.553):
    """How far up the pike a hand is that would hold it at `s`: it slides nearer if the arm is too short."""
    along = (socket - butt) @ way
    aside = np.linalg.norm(butt + way * along - socket)
    room = np.sqrt(max(long ** 2 - (max(aside, .084) - .084) ** 2, .02 ** 2))
    middle = along + (.024 if side == 1 else .004)
    x = (s - middle) / room
    return middle + room * np.sign(x) * (abs(x) if abs(x) < .9 else .9 + .1 * np.tanh((abs(x) - .9) / .1))


def arm(s, socket, wrist, hand, pole, twist):
    """The two bones to a wrist. `twist` is how much of the hand's turn round the forearm that follows."""
    upper, fore = bent((SHOULDER[s], ELBOW[s], WRIST[s]), socket, wrist, pole)
    joint = go(fore, ELBOW[s])
    along = unit(go(fore, WRIST[s]) - joint)
    axis, angle = spun(hand @ fore[:3, :3].T)
    # The part of it that is round the forearm.
    angle = 2 * np.arctan2(np.sin(angle / 2) * (axis @ along), np.cos(angle / 2))
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    return upper, put(around(along, angle * twist) @ fore[:3, :3], ELBOW[s], joint), np.linalg.norm(go(fore, WRIST[s]) - wrist), along


def set_aside(r, spot, butt, way, limb, drop, hold):
    """How far the shield moves on the forearm, in its own directions. If it stands, the board
    goes up until it isn't in the ground. If the left hand has the pike, as much as `hold` says,
    it goes to the elbow until the pike passes its edge. And it goes out until it is in front of
    the arm and the leg. `limb` has points of those, and how thick they are there."""
    world = r @ SHIELD
    moved = at(0, -drop * hold, 0)
    moved[1] += max(.025 - (spot + r @ (TIP - LOOP) + world @ moved)[2], 0) / max(world[2, 1], .4) * ease((world[2, 1] - .25) / .45)
    local = lambda q: world.T @ (q - spot) + SHIELD.T @ (LOOP - S.SHIELD) - moved
    d = world.T @ way
    for _ in range(5):
        x, y, z = local(butt)
        if abs(d[2]) > .05:
            x, y = x + d[0] * (-.02 - z) / d[2], y + d[1] * (-.02 - z) / d[2]
            if abs(y) < S.SHIELD_H and x > -.05:
                moved[0] -= max(float(leafshield.half(y)) + .040 / max(abs(d[2]), .3) - x, 0) * hold
        for q, thick in limb:
            x, y, z = local(q)
            inside = min(leafshield.half(y) - abs(x), S.SHIELD_H - abs(y)) + .05
            deep = max(z + thick - leafshield.dish(x, y) + leafshield.THICK, 0)
            moved[2] += deep * ease(inside / .05) * (1 - ease((deep - .18) / .14))  # What is far in front of it stays there.
    return moved


def matrices(pose, exact=False):
    """Where each bone is, as a move from its rest position. `exact` tells how far each limb falls short too."""
    p, m, short = pose, {}, {}
    even = {name: between(np.eye(3), r, p.even) for name, r in EVEN.items()}
    hips, chest, look = p.over @ turn(*p.hips_turn) @ even["hips"], p.over @ turn(*p.chest) @ even["chest"], p.over @ turn(*p.look) @ S.HEAD_FRAME.T
    m["hips"] = put(hips, PELVIS, PELVIS + p.hips)
    m["spine"] = put(between(hips, chest, .5), WAIST, go(m["hips"], WAIST))
    m["chest"] = put(chest, CHEST, go(m["spine"], CHEST))
    m["head"] = put(look, NECK, go(m["chest"], NECK))

    # The pike. The flat of its head stays level.
    way = unit(np.asarray(p.way, float))
    x = unit(at(1, 0, 0) - way * way[0])
    m["pike"] = put(np.stack([x, np.cross(way, x), way], 1) @ pike.FRAME.T, pike.FOOT, p.butt)
    socket, pole = go(m["chest"], SHOULDER["R"]), chest @ unit(p.elbow)
    held = reachable(1, p.right, p.butt, way, socket)
    wrist, hand = hand_on(1, p.butt + way * held, way, socket, pole)
    m["R_upper"], m["R_fore"], short["right"], along = arm("R", socket, wrist, hand, pole, .5)
    m["R_hand"] = put(hand, WRIST["R"], wrist)
    short["wrist"] = np.arccos(np.clip(hand @ S.HANDS[1].frame[0] @ along, -1, 1))

    # The shield, and the arm in its loop.
    held = between(np.eye(3), chest, p.with_chest)
    out = unit(held @ p.faces)
    up = held @ p.up
    up = unit(up - out * (up @ out))
    r = np.stack([np.cross(out, up), up, out], 1) @ SHIELD.T
    socket = go(m["chest"], SHOULDER["L"])
    wish = go(m["chest"], p.shield) * p.with_chest + p.shield * (1 - p.with_chest) + r @ (ELBOW["L"] - S.SHIELD)
    joint = socket + unit(wish - socket) * S.UPPER
    short["shield"] = np.linalg.norm(wish - joint) * (1 - p.hold)
    wrist, hand, pole = joint + r @ (WRIST["L"] - ELBOW["L"]), r, unit(joint - socket)
    if p.hold > 0:
        pole_ = chest @ unit(p.elbow_left)
        wrist_, hand_ = hand_on(-1, p.butt + way * reachable(-1, p.left, p.butt, way, socket), way, socket, pole_)
        wrist, hand, pole = wrist * (1 - p.hold) + wrist_ * p.hold, between(hand, hand_, p.hold), pole * (1 - p.hold) + pole_ * p.hold
    m["L_upper"], m["L_fore"], short["left"], along = arm("L", socket, wrist, hand, pole, 1 - .5 * p.hold)
    m["L_hand"] = put(hand, WRIST["L"], wrist)
    if p.hold > 0:  # The board stays along the forearm, but turns round it to face the enemy.
        close = axes(along, out) @ axes(S.FORE[-1], S.SHIELD_OUT).T
        r = between(r, between(close, r, p.free), p.hold)
    board, spot = r, go(m["L_fore"], LOOP)
    # The legs.
    for s in SIDE:
        x, y, z, facing, heel, toes = p.feet[s]
        flat = put(turn(0, FACING[s] - facing), FLOOR[s], at(x, y, z))
        level = np.cross(TOES[s], [0, 0, 1.])
        sole = lambda y, z: FLOOR[s] + TOES[s] * y + at(0, 0, z)
        rolls = SOLE[0][0]  # It rolls over the front of its sole, and doesn't slide.
        for (a, b), (c, d), k in zip(SOLE, SOLE[1:] + [(9, 9)], range(9)):
            if heel <= np.arctan2(d - b, c - a) or k == len(SOLE) - 1:
                break
            rolls += np.hypot(c - a, d - b)
        m[f"{s}_foot"] = flat @ (put(around(level, -heel), sole(a, b), sole(rolls, 0)) if heel > 0 else put(around(level, toes), sole(HEEL, 0), sole(HEEL, 0)))
        if s in p.loose:
            share, ankle, r = p.loose[s]
            here = m[f"{s}_foot"]
            m[f"{s}_foot"] = put(between(here[:3, :3], r, share), ANKLE[s], go(here, ANKLE[s]) * (1 - share) + ankle * share)
        socket, end = go(m["hips"], HIP[s]), go(m[f"{s}_foot"], ANKLE[s])
        ahead = p.knees.get(s, at(np.sin(facing), np.cos(facing), 0))
        m[f"{s}_thigh"], m[f"{s}_shin"] = bent((HIP[s], KNEE[s], ANKLE[s]), socket, end, ahead)
        short[f"{s} foot"] = np.linalg.norm(go(m[f"{s}_shin"], ANKLE[s]) - end)

    # The board stays in front of the arm and the leg behind it.
    joint = lambda bone, a, b, x: go(m[bone], a + (b - a) * x)
    limb = [(joint("L_thigh", HIP["L"], KNEE["L"], x), .108) for x in (.55, .7, .85)] + [(joint("L_shin", KNEE["L"], ANKLE["L"], x), .088 - .03 * x) for x in (0, .2, .4, .6, .8)]
    limb += [(joint("L_upper", SHOULDER["L"], ELBOW["L"], x), thick) for x, thick in ((.5, .088), (.75, .080), (1, .058))]
    palm = go(m["L_hand"], S.GRIP[-1])
    limb += [(q, thick - .12 * (1 - p.hold)) for q, thick in [(go(m["L_fore"], ELBOW["L"] + S.FORE[-1] * x), .046) for x in (.06, .13, .20)] + [(wrist, .036), (wrist * .4 + palm * .6, .040)]]
    moved = set_aside(board, spot, p.butt, way, limb, p.drop, p.hold)
    m["shield"] = put(board, LOOP, spot + board @ SHIELD @ moved)
    short["aside"], short["up"], short["out"] = -moved[0], moved[1], moved[2]

    # The skirt hangs down, unless a thigh is in the way.
    swung = []
    for s in SIDE:
        one, two = KNEE[s] - HIP[s], hips.T @ m[f"{s}_thigh"][:3, :3] @ (KNEE[s] - HIP[s])
        inward = max(-two[0] * SIDE[s] / np.linalg.norm(two), 0)
        swung.append((np.arctan2(two[1], -two[2]) - np.arctan2(one[1], -one[2]), inward))
    below = hips.T @ at(0, 0, -1.)
    plumb = np.arctan2(below[1], -below[2]) * p.plumb  # Which way is down for the hips.
    for name, way, loose in ("front", 1, p.hang[0]), ("back", -1, p.hang[1]):
        hang = loose + plumb
        reach = max(way * a + (UNDER * i if way == 1 else 0) for a, i in swung) * way - p.sag * (way == 1)
        past = (reach - hang) * way
        r = turn(hang + way * soft(past + CLEAR * ease(past / .30 + .5)))
        m[name] = m["hips"] @ put(off_ground(m["hips"], r, HEM[name]), SEAT, SEAT)
    m = {name: Matrix(m[name].tolist()) for name in BONES}
    return (m, short) if exact else m


def soft(x, wide=.12):
    """x, but never below 0, without a corner."""
    return (x + np.sqrt(x * x + wide * wide)) / 2 - wide * .06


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


def sloped(up, right=0.):
    """A way ahead, so many radians up and to the right."""
    return at(np.sin(right) * np.cos(up), np.cos(right) * np.cos(up), np.sin(up))


BRACED = at(.425, -.500, .010)  # Where the pike's foot stands, against the foot behind.


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    now = lambda *points: loop(t, 4, *points)
    breath = wave(u * 2, -.10)
    shift = now((.2, 0), (1.1, .0), (1.9, 1), (3.0, 1), (3.8, 0))  # The weight, from left to right.
    p.even = .10 + .50 * shift
    p.hips = at(.045 * shift, .006 * wave(u), -.006 - .010 * shift)
    p.hips_turn = [0, -.03 * shift, 0]
    p.chest = [.014 * breath - .015 * shift, .02 - .05 * shift, -.015 * shift]
    p.look = [now((0, -.02), (.9, -.05), (1.9, .02), (3.0, -.03)) + .010 * breath, now((0, .06), (.5, -.36), (1.25, -.40), (2.0, .34), (3.0, .40), (3.7, .10)), .02 * wave(u)]
    p.way = unit(S.PIKE_UP + at(.010 * wave(u, .15) - .012 * shift, .012 * wave(u, .35), 0))
    p.right = HELD - .010 - .010 * shift
    p.shield = S.SHIELD + at(.0, .0, .006 * breath)
    p.faces = unit(S.SHIELD_OUT + at(0, .02 * wave(u, .2), .015 * breath))
    p.hang = [.012 * wave(u, .3)] * 2
    return p


def ready(t):  # 4 seconds, a loop: an enemy is in reach. They brace the pike for a charge.
    p, u = Pose(), t / 4
    breath = wave(u * 2, -.10)
    press = loop(t, 4, (.1, 0), (1.2, 1), (2.1, .55), (3.0, .95), (3.9, 0))  # Into the pike, and back.
    sway = loop(t, 4, (0, 0), (.9, 1), (1.9, .2), (2.8, -1), (3.7, -.2))  # From foot to foot.
    p.hips = at(.070 + .026 * sway, -.030 + .066 * press, -.432 + .016 * breath - .034 * press)
    p.hips_turn = leaning(.20 + .04 * press, -.62, .06 + .04 * sway)
    p.chest = leaning(.62 + .085 * press - .050 * breath, -.75 + .05 * sway, .30 + .04 * sway)
    p.look = [-.12 + .03 * breath - .04 * press, loop(t, 4, (0, -.02), (.7, .16), (1.5, .14), (2.2, -.20), (3.0, -.18), (3.7, -.02)), .04]
    p.feet = {"R": [.130, -.585, 0, 1.00, 0, 0], "L": [-.090, .370, 0, -.04, 0, 0]}
    p.knees = {"R": at(.75, .60, .20), "L": at(-.10, 1, .2)}
    p.with_chest, p.hold = 0., 1.
    p.butt, p.way = BRACED, sloped(.450 + .006 * breath - .006 * press, -.01 + .004 * wave(u, .4))
    p.right, p.left = .96, 1.37
    p.elbow, p.elbow_left = at(.90, -.55, .10), at(-.80, .10, -.60)
    p.faces, p.up, p.free = unit(at(-.22, .96, .12)), at(.10, -.05, 1), .5
    p.hang = [.02 * breath] * 2
    return p


def carry(p, hand, way, right):
    """Puts the pike where the right hand is."""
    p.way, p.right = unit(way), right
    p.butt = np.asarray(hand, float) - p.way * right


def walk(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))  # Twice a cycle.
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    p.hips = at(.037 - .020 * once(.31), 0, -.052 + .015 * beat(.33))
    p.hips_turn = [-.05, -.10 * once(.02), -.035 * once(.30)]
    p.chest = [-.09 + .012 * beat(.15), .05 * once(.04) + .02, .025 * once(.33)]
    p.look = [-.03 - .008 * beat(.15), .02 * once(.1), 0]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, .60, WALK, .075, .62, .26)
        p.feet[s] = [SIDE[s] * .088, y - .012, z, SIDE[s] * .12, heel, toes]
    carry(p, at(.372, .215 + .022 * once(.04), 1.235 + .010 * beat(.40)), sloped(np.pi / 2 - .16 - .020 * beat(.45), .02 + .02 * once(.2)), 1.12)
    p.shield = S.SHIELD + at(-.010, .015 - .012 * once(.04), .008 * beat(.42))
    p.faces, p.up = unit(at(-.76, .64, .07)), S.SHIELD_UP + at(0, .03 * once(.1), 0)
    p.hang = [-.02 + .04 * beat(.2)] * 2
    return p


def run(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    down = .26
    p.hips = at(.036 - .012 * once(.12), 0, -.086 + .030 * beat(.385))
    p.hips_turn = [-.16 + .03 * beat(.10), -.17 * once(.0), -.050 * once(.14)]
    p.chest = [-.25 + .030 * beat(.36), .07 * once(.02) - .06, .035 * once(.16)]
    p.look = [-.10 + .02 * beat(.40), .03 * once(.02), 0]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, down, RUN, .235, 1.05, .10, .30)
        p.feet[s] = [SIDE[s] * .070, y - .045, z, SIDE[s] * .08, heel, toes]
    carry(p, at(.385 + .008 * once(.3), .270 + .045 * once(.02), 1.120 + .020 * beat(.44)), sloped(np.pi / 2 - .54 - .035 * beat(.50), .03 + .03 * once(.15)), 1.10)
    p.shield = at(-.325, .240 - .015 * once(.02), 1.045 + .016 * beat(.44))
    p.faces, p.up = unit(at(-.74, .66, .12)), at(-.06 + .04 * once(.2), .10, 1)
    p.hang = [-.10 + .08 * beat(.22), -.16 + .10 * beat(.24)]
    return p


def stepped(t, foot, leaves, lands, to, back, home, high=.07):
    """A foot that goes somewhere, and home again later."""
    x, y, _, facing, _, _ = foot
    go_, come = ease((t - leaves) / (lands - leaves)), ease((t - back) / (home - back))
    share = go_ - come
    lift = high * (np.sin(np.pi * go_) + .8 * np.sin(np.pi * come))
    return [x + (to[0] - x) * share, y + (to[1] - y) * share, lift, facing + (to[2] - facing) * share, 0., .30 * np.sin(np.pi * go_) + .22 * np.sin(np.pi * go_) * go_]


def thrust(t):  # 1.1 seconds: a level thrust, with a step into it.
    p, h, back, end = ready(0), THRUST_HIT, THRUST_HIT - .24, .98
    to = lambda now, *rest: keys(t, (0, now), *rest, (end, now), (THRUST, now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (end, now), (THRUST, now))
    hand = p.butt + unit(p.way) * p.right
    p.hips = goes(p.hips, (back, (.010, -.130, -.320)), (h, (.010, .110, -.310)), (h + .09, (.010, .120, -.315)))
    p.hips_turn = goes(p.hips_turn, (back, leaning(.10, -.85, .04)), (h, leaning(.24, -.60)), (h + .09, leaning(.24, -.59)))
    p.chest = goes(p.chest, (back, leaning(.24, -1.10, .08)), (h, leaning(.62, -.70, .08)), (h + .09, leaning(.64, -.68, .08)))
    p.look = [to(p.look[0], (back, -.04), (h, -.10)), to(p.look[1], (h, -.04)), .04]
    p.feet["L"] = stepped(t, p.feet["L"], back - .04, h - .04, (-.115, .510, .0), .60, .88)
    p.feet["R"] = [.130, -.585, 0, to(1.0, (h, .80), (h + .12, .80)), to(0, (back, 0), (h, .40), (h + .10, .42), (.86, .0)), 0]
    p.knees = {"R": goes(p.knees["R"], (back, (.55, .75, .25)), (h, (.40, .85, .1)), (h + .12, (.40, .85, .1))), "L": p.knees["L"]}
    p.way = unit(goes(p.way, (.10, sloped(.30, .02)), (back, sloped(.08, .07)), (h, sloped(.015, .08)), (h + .08, sloped(.010, .08)), (.78, sloped(.24, .05))))
    p.right = to(p.right, (back, .84), (h, .80), (h + .08, .80), (.80, .92))
    hand = goes(hand, (.045, (.468, .300, .500)), (.10, (.460, .170, .620)), (back, (.420, -.200, .840)), (h - .08, (.410, .250, .880)), (h, (.400, .520, .870)), (h + .08, (.400, .515, .865)), (.78, (.450, .340, .640)), (.90, (.462, .350, .500)))
    p.butt = hand - p.way * p.right
    p.left = to(p.left, (back, 1.42), (h, 1.16), (h + .08, 1.16), (.80, 1.33))
    p.elbow = goes(p.elbow, (back, (.75, -.70, .10)), (h, (.85, -.35, -.35)))
    p.faces = unit(goes(p.faces, (h, (-.35, .92, .10))))
    p.hang = [0, to(0, (h, -.06), (h + .16, .08))]
    return p


def stab(t):  # 1.1 seconds: from high, down over the shield.
    p, h, top, end = ready(0), STAB_HIT, STAB_HIT - .19, .98
    to = lambda now, *rest: keys(t, (0, now), *rest, (end, now), (STAB, now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (end, now), (STAB, now))
    hand = p.butt + unit(p.way) * p.right
    p.hips = goes(p.hips, (top, (.010, -.070, -.180)), (h, (.010, .110, -.240)), (h + .09, (.010, .120, -.260)))
    p.hips_turn = goes(p.hips_turn, (top, leaning(.02, -.80, .02)), (h, leaning(.18, -.60)), (h + .09, leaning(.20, -.59)))
    p.chest = goes(p.chest, (top, leaning(.02, -1.05, .02)), (h, leaning(.44, -.66, .04)), (h + .09, leaning(.50, -.64, .04)))
    p.look = [to(p.look[0], (top, .02), (h, -.14), (h + .09, -.16)), to(p.look[1], (h, -.04)), .04]
    p.feet["L"] = stepped(t, p.feet["L"], top - .08, h - .03, (-.115, .480, .0), .62, .90)
    p.feet["R"] = [.130, -.585, 0, to(1.0, (h, .80), (h + .12, .80)), to(0, (top, .10), (h, .42), (h + .10, .44), (.86, .0)), 0]
    p.knees = {"R": goes(p.knees["R"], (top, (.50, .80, .25)), (h, (.40, .85, .1)), (h + .12, (.40, .85, .1))), "L": p.knees["L"]}
    p.way = unit(goes(p.way, (.12, sloped(.22, .03)), (top, sloped(.05, .08)), (h, sloped(-.16, .08)), (h + .09, sloped(-.19, .08)), (.76, sloped(.20, .06))))
    p.right = to(p.right, (top, .86), (h, .84), (h + .08, .84), (.80, .92))
    hand = goes(hand, (.045, (.475, .280, .560)), (.12, (.540, .050, .980)), (.19, (.550, -.120, 1.300)), (top, (.450, -.190, 1.490)), (h - .07, (.420, .120, 1.500)), (h, (.400, .370, 1.420)), (h + .07, (.430, .385, 1.370)), (.60, (.550, .220, 1.250)), (.67, (.555, .200, 1.030)), (.77, (.500, .265, .760)), (.90, (.468, .340, .510)))
    p.butt = hand - p.way * p.right
    p.left = to(p.left, (top, 1.36), (h, 1.20), (h + .08, 1.20), (.80, 1.33))
    p.elbow = goes(p.elbow, (top, (.95, -.20, -.15)), (h, (.95, -.15, -.25)))
    p.elbow_left = goes(p.elbow_left, (top, (-.75, .35, -.55)), (h, (-.75, .35, -.55)))
    p.faces = unit(goes(p.faces, (top, (-.35, .92, .16)), (h, (-.35, .92, .10))))
    p.drop = to(0, (top, .16), (h, .16), (h + .08, .15), (.66, .10), (.82, 0))
    p.hang = [0, to(0, (h, -.08), (h + .18, .08))]
    return p


FLAT = {"R": turn(1.15, -.70, 0), "L": turn(1.20, .45, 0)}  # How feet lie on their heels, with the toes up and out.
LAID = .006  # How much a pike on the ground slopes: it lies on its foot and on the winding.


def die(t):  # 2 seconds: struck, their knees give way, and they fall on their back.
    p, down, still = ready(0), .92, 1.36
    to = lambda now, *rest: keys(t, (0, now), *rest)
    p.over = turn(to(0, (.30, .10), (.55, .55), (down, 1.50), (down + .10, 1.44), (still, 1.50), (2., 1.50)), 0, to(0, (.5, -.08), (down, -.12), (still, -.08), (2., -.08)))
    p.hips = curve(t, (0, p.hips), (.14, (.02, -.09, -.43)), (.34, (.0, -.20, -.50)), (.58, (-.02, -.34, -.66)), (.78, (-.03, -.42, -.765)), (.86, (-.03, -.44, -.745)), (down, (-.03, -.45, -.775)), (2., (-.03, -.45, -.775)))
    p.hips_turn = curve(t, (0, p.hips_turn), (.40, (-.10, -.30, 0)), (down, (.05, .05, 0)), (2., (.05, .05, 0)))
    p.chest = curve(t, (0, p.chest), (.12, leaning(.30, -.95, .10)), (.42, (-.34, -.45, .06)), (.72, (-.40, -.10, .02)), (down, (-.08, .02, 0)), (down + .09, (-.14, .02, 0)), (still, (0, .02, 0)), (2., (0, .02, 0)))
    p.look = [to(p.look[0], (.12, .20), (.42, -.50), (.74, -.60), (down + .03, -.10), (down + .12, -.20), (still, -.10), (2., -.10)),
              to(p.look[1], (.45, .20), (down, .05), (still, -.42), (2., -.42)), to(.04, (.45, -.12), (down, .0), (2., .0))]
    late = ease((t - .50) / .40)
    for s, there, away in ("R", (.260, .240, .102), .02), ("L", (-.170, .420, .104), .08):
        p.loose[s] = (ease((t - .46 - away) / .42), at(*there) + at(0, 0, keys(t, (.7, .10), (down + .06 + away, .05), (down + .16 + away, 0), (2., 0))), FLAT[s])
        x, y, _, facing, _, _ = p.feet[s]
        p.feet[s] = [x, y, 0, facing, keys(t, (.10, 0), (.45, .45 if s == "R" else .25), (2., .2)), 0]
    p.knees = {"R": curve(t, (0, p.knees["R"]), (.6, (.70, .55, .5)), (down + .1, (.55, .10, .60)), (2., (.55, .10, .60))),
               "L": curve(t, (0, p.knees["L"]), (.6, (-.25, .6, .8)), (down + .1, (-.30, 0, .95)), (2., (-.30, 0, .95)))}
    # The pike drops flat beside them, and slides through the hand.
    p.way = unit(curve(t, (0, p.way), (.14, sloped(.60, .02)), (.36, sloped(.60, .04)), (.50, sloped(.36, .05)), (.64, sloped(.10, .05)), (.74, sloped(LAID, .05)), (2., sloped(LAID, .05))))
    p.butt = curve(t, (0, p.butt), (.12, (.480, -.500, .020)), (.30, (.520, -.520, .040)), (.45, (.530, -.640, .060)), (.62, (.530, -.800, .032)), (down, (.520, -.980, .032)), (2., (.520, -.980, .032)))
    p.right = to(p.right, (.20, .92), (.42, .80), (.64, .45), (down, .42), (2., .42))
    p.elbow = curve(t, (0, p.elbow), (.5, (.85, -.4, -.3)), (down, (.70, -.60, -.35)), (2., (.70, -.60, -.35)))
    p.hold = 1 - ease((t - .08) / .34)
    p.with_chest = ease((t - .05) / .35)
    p.faces = unit(curve(t, (0, p.faces), (.30, (-.45, .88, .10)), (.60, (-.30, .95, .05)), (down, (-.10, 1, .0)), (2., (-.10, 1, .0))))
    round_ = keys(t, (0, 0), (.26, .10), (.78, 1), (2., 1))  # The arm swings up and out, and the shield with it.
    p.up = curve(t, (0, p.up), (.20, (.05, 0, 1)), (2., (.05, 0, 1))) if t < .20 else at(-np.sin(np.pi * round_), 0, np.cos(np.pi * round_))
    p.shield = curve(t, (0, S.SHIELD), (.30, (-.36, .36, 1.16)), (.60, (-.62, .26, 1.34)), (down, (-.72, .07, 1.30)), (2., (-.72, .07, 1.30)))
    p.plumb = 1 - late
    p.sag = .30 * late
    p.hang = [to(0, (.45, .20), (.74, .15), (down, -.25), (still, -.34), (2., -.34)), to(0, (.45, -.12), (.70, .10), (down, .20), (2., .20))]
    return p


def down(t):  # 1 second: run over by a horse. Flat after a quarter of it, and up again by the end.
    p, end = ready(0), ready(0)
    to = lambda now, *rest: keys(t, (0, now), *rest)
    home = lambda now, *rest: keys(t, (0, now), *rest, (1., now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (1., now))
    p.over = turn(to(0, (.08, .35), (.20, 1.42), (.26, 1.50), (.36, 1.42), (.56, .52), (.74, .08), (.9, 0), (1., 0)), 0, to(0, (.25, .10), (.55, -.14), (.8, -.04), (1., 0)))
    p.hips = goes(p.hips, (.08, (.01, -.17, -.50)), (.20, (.0, -.42, -.755)), (.26, (.0, -.45, -.775)), (.37, (.0, -.46, -.765)), (.55, (.0, -.34, -.66)), (.76, (.02, -.12, -.50)))
    p.hips_turn = goes(p.hips_turn, (.22, (.10, -.05, 0)), (.40, (.05, -.05, 0)), (.60, leaning(.10, -.40)))
    p.chest = goes(p.chest, (.08, (-.30, -.30, 0)), (.22, (-.05, .0, 0)), (.36, (-.30, .0, 0)), (.56, (-.62, -.30, .10)), (.76, leaning(.62, -.62, .15)))
    p.look = [home(p.look[0], (.10, -.45), (.24, -.12), (.36, -.45), (.56, -.30), (.76, -.08)), home(p.look[1], (.3, .10)), .04]
    for s, up, lands in ("L", (-.19, .30, .26), .42), ("R", (.24, .16, .36), .50):
        on = end.feet[s]
        share = ease(t / .12) * (1 - ease((t - lands + .13) / .13))
        p.loose[s] = share, curve(t, (0, ANKLE[s] * [0, 0, 1] + at(*on[:2], 0)), (.12, (up[0], up[1] * .5, up[2] * .6)), (.24, up), (lands, (on[0], on[1] - .02, .16))), turn(.75 * ease(t / .2), -FACING[s] * .5)
        p.feet[s] = [*on[:4], keys(t, (0, 0), (lands, 0), (.64, .30 if s == "R" else .08), (.90, 0)), 0]
    p.knees = {"L": curve(t, (0, p.knees["L"]), (.25, (-.30, .3, .9)), (.55, (-.25, .7, .6)), (1., p.knees["L"])), "R": curve(t, (0, p.knees["R"]), (.25, (.45, .3, .8)), (.55, (.65, .55, .45)), (1., p.knees["R"]))}
    p.way = unit(goes(p.way, (.09, sloped(.52, .04)), (.20, sloped(.10, .06)), (.25, sloped(LAID, .06)), (.40, sloped(LAID, .06)), (.56, sloped(.46, .05)), (.80, sloped(.46, .02))))
    p.butt = goes(p.butt, (.10, (.500, -.560, .050)), (.22, (.530, -.900, .032)), (.32, (.540, -.960, .032)), (.42, (.530, -.940, .032)), (.60, (.500, -.700, .032)), (.76, (.470, -.510, .016)))
    p.right = home(p.right, (.10, .84), (.22, .42), (.34, .42), (.46, .62), (.58, .86), (.74, .95))
    p.elbow = goes(p.elbow, (.25, (.70, -.60, -.30)), (.56, (.85, -.55, .0)))
    p.hold = 1 - ease(t / .14) + ease((t - .62) / .28)
    p.with_chest = ease(t / .14) - ease((t - .60) / .28)
    # They hold the shield over themselves.
    p.faces = unit(goes(p.faces, (.14, (-.16, .98, .05)), (.36, (-.16, .98, .0)), (.56, (-.30, .94, .10))))
    p.up = goes(p.up, (.14, (.05, 0, 1)), (.52, (.05, 0, 1)))
    p.shield = goes(at(-.20, .44, 1.16), (.25, (-.20, .40, 1.14)), (.50, (-.20, .52, 1.10)), (.64, (-.20, .56, 1.16)))
    low = keys(t, (0, 0), (.20, 1), (.40, 1), (.70, 0), (1., 0))
    p.plumb = 1 - low
    p.sag = .30 * low
    p.hang = [home(0, (.10, .0), (.25, -.30), (.38, -.36), (.55, -.10)), home(0, (.10, .10), (.25, .22), (.5, .15))]
    return p


def tumble(t):  # 1.5 seconds: killed at a run. They pitch over the shield, and roll on to their back.
    p = run(.36)
    to = lambda now, *rest: keys(t, (0, now), *rest)
    still = 1.20
    spin = keys(t, (0, 0), (.10, .22), (.28, 1.30), (.46, 2.75), (.62, 4.00), (.76, 4.62), (.86, 4.78), (.98, 4.70), (still, 4.72), (1.5, 4.72))
    lead = keys(t, (0, 0), (.20, .30), (.50, .40), (.80, .16), (still, .08), (1.5, .08))
    p.over = turn(-spin) @ turn(0, lead)
    p.hips = curve(t, (0, p.hips), (.10, (.03, .52, -.10)), (.28, (.02, 1.22, -.30)), (.38, (.01, 1.52, -.08)), (.47, (.0, 1.75, -.19)),
                   (.62, (-.02, 2.10, -.56)), (.76, (-.03, 2.33, -.755)), (.86, (-.04, 2.42, -.735)), (.98, (-.04, 2.47, -.775)), (1.5, (-.04, 2.48, -.775)))
    p.hips_turn = curve(t, (0, p.hips_turn), (.3, (-.15, 0, 0)), (.8, (.05, 0, 0)), (1.5, (.05, 0, 0)))
    p.chest = curve(t, (0, p.chest), (.28, (-.40, -.10, 0)), (.46, (-.95, -.08, 0)), (.62, (-.70, -.06, 0)), (.78, (-.10, -.06, 0)), (.90, (-.14, -.06, 0)), (still, (0, -.06, 0)), (1.5, (0, -.06, 0)))
    p.look = [to(p.look[0], (.12, .20), (.28, -.50), (.40, -1.10), (.52, -1.20), (.64, -1.00), (.80, -.10), (.92, -.22), (still, -.10), (1.5, -.10)), to(p.look[1], (.3, -.1), (.9, .10), (still, .38), (1.5, .38)), 0]
    for s, there, away in ("R", (.26, .80, .108), .0), ("L", (-.24, .62, .114), .05):
        here = p.feet[s]
        side = SIDE[s] * .11
        # First they trail behind, then go over the top, bent, and slap down in front.
        path = curve(t, (0, (here[0], here[1], ANKLE[s][2] + here[2])), (.14, (side, .02 - away, .34)), (.30, (side, .52 - away, .80)), (.46, (side * 1.3, 1.55 - away * 2, 1.12)), (.62, (side * 1.6, 2.45, .86)),
                     (.76 + away, (there[0] * .9, 2.42 + there[1], .22)), (.84 + away, (there[0], 2.46 + there[1], there[2])),
                     (.93 + away, (there[0], 2.47 + there[1], there[2] + .03)), (1.03 + away, (there[0], 2.48 + there[1], there[2])), (1.5, (there[0], 2.48 + there[1], there[2])))
        r = turn(-keys(t, (0, 0), (.14, .9), (.30, 1.7), (.46, 3.1), (.62, 4.3), (.80, 5.1), (1.5, 5.12)), keys(t, (.5, 0), (.9, -.6 * SIDE[s]), (1.5, -.7 * SIDE[s])))
        p.loose[s] = ease(t / .08), path, r
        p.knees[s] = unit(turn(-keys(t, (0, 0), (.14, .45), (.30, 1.25), (.46, 2.3), (.62, 3.5), (.80, 4.45), (1.5, 4.55))) @ at(SIDE[s] * .15, 1, 0))
    # The pike flies ahead and falls flat, and they come down beside it with a hand on it.
    p.way = unit(curve(t, (0, p.way), (.12, sloped(.80, .06)), (.28, sloped(.36, .08)), (.44, sloped(.06, .08)), (.52, sloped(.045, .08)), (.60, sloped(LAID, .08)), (1.5, sloped(LAID, .08))))
    p.butt = curve(t, (0, p.butt), (.12, (.42, .30, .28)), (.28, (.46, .72, .30)), (.44, (.48, 1.02, .16)), (.52, (.49, 1.10, .060)), (.60, (.54, 1.15, .032)), (.80, (.56, 1.20, .032)), (1.5, (.56, 1.20, .032)))
    p.right = to(p.right, (.28, .85), (.44, .62), (.60, .70), (.80, .98), (1.5, .98))
    p.elbow = curve(t, (0, p.elbow), (.5, (.8, -.5, -.2)), (.76, (.90, .15, -.40)), (1.5, (.90, .15, -.40)))
    p.faces = unit(curve(t, (0, p.faces), (.30, (-.45, .88, .10)), (.62, (-.30, .95, .0)), (.90, (-.10, 1, .0)), (1.5, (-.10, 1, .0))))
    flung = keys(t, (0, 0), (.44, 0), (.90, 1), (1.5, 1))  # As when they die.
    p.up = curve(t, (0, p.up), (.40, (.05, 0, 1)), (1.5, (.05, 0, 1))) if t < .44 else at(.05 * (1 - flung) - np.sin(np.pi * flung), 0, np.cos(np.pi * flung))
    p.shield = curve(t, (0, p.shield), (.30, (-.300, .400, 1.100)), (.50, (-.320, .420, 1.160)), (.70, (-.62, .260, 1.340)), (.92, (-.72, .070, 1.300)), (1.5, (-.72, .070, 1.300)))
    p.plumb = 1 - ease(t / .25)
    p.sag = .10 * ease((t - .66) / .3)
    p.hang = [to(p.hang[0], (.3, .30), (.6, .25), (.85, -.10), (1., -.30), (1.5, -.30)), to(p.hang[1], (.3, -.25), (.5, -.10), (.8, .22), (1.5, .20))]
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "die": (die, 2.0),
    "down": (down, 1.0),
    "idle": (idle, 4.0),
    "ready": (ready, 4.0),
    "run": (run, 1.0),
    "stab": (stab, STAB),
    "thrust": (thrust, THRUST),
    "tumble": (tumble, 1.5),
    "walk": (walk, 1.0),
}


def animate(rig):
    bones.animate(rig, CLIPS, matrices)
