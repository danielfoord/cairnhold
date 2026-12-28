"""The Weirbow's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are. `animate` makes one
action per clip.

They look along +Y, and their right side is +X. A positive pitch lifts the nose, or swings
a leg forward, a positive yaw turns to the left, and a positive roll leans to the right.
A clip says where the bow is, which way it points and how far it is drawn. The left hand never
leaves it. The right one is on the string or somewhere else, and an arrow is on the string, in
that hand, or gone. The way it is written is the Bridgeward's and the Reedguard's.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path += [os.path.join(os.path.dirname(HERE), other) for other in ("reedguard", "bridgeward")]
import bones  # noqa: E402
import creel  # noqa: E402
import stance as S  # noqa: E402
from bones import ease, keys, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't
# slide.
RUN, WALK = 3.6, 1.4
# Seconds that a blow takes, and when it lands. A shot ends with the next arrow on the string,
# and must be over before the simulation shoots again. When enemies are upon them, they stab with
# an arrow.
SHOOT, SHOOT_HIT = 1.9, 0.95
STAB, STAB_HIT = 1.1, 0.45
# How bright what burns is in the file. The game has its own numbers.
FIRE = 7.0


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / np.linalg.norm(v)


# --- The body at rest, as in stance.py -------------------------------------

S.take("rest")
SIDE = {"R": 1, "L": -1}
SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE = ({s: d[x] for s, x in SIDE.items()} for d in (S.SHOULDER, S.ELBOW, S.WRIST, S.HIP, S.KNEE, S.ANKLE))
FACING = {s: S.TOES[x] for s, x in SIDE.items()}  # Of the feet: radians to the right.
TOES = {s: at(np.sin(a), np.cos(a), 0) for s, a in FACING.items()}
FLOOR = {s: ANKLE[s] * [1, 1, 0] for s in SIDE}
PELVIS, WAIST, CHEST, NECK = (S.put(at(0, y, z)) for y, z in ((-.018, .945), (-.014, 1.065), (-.014, 1.215), (-.026, 1.525)))
SEAT = (HIP["R"] + HIP["L"]) / 2  # What the skirt swings from.
HEAD = S.HEAD
SOLE = [(.112, .0045), (.165, .0075), (.196, .0142), (.2085, .022)]  # Its front from the side. Heels lift around it.
HEEL = -.077  # Toes lift around this.
BOW, HANDS = S.BOW, {s: S.HANDS[x] for s, x in SIDE.items()}
BRACE, REST = S.BRACE, S.REST  # How far the string is from the grip, and how high the arrow lies above that.
NOCK, FLIES = S.ARROW  # Of the arrow in the right hand.
FIST = {s: S.HELD[k] for s, k in (("R", "arrow"), ("L", "bow"))}  # Where what a hand holds is in it.
_turn, _shift = creel.matrix()
QUIVER, OUT = _turn @ (creel.HIGH + creel.SIDE * .030) + _shift, _turn @ creel.AXIS  # The middle of its mouth, and the way out.
FULL = S.POSES["drawn"]["bow"][3]  # How far the string is from the grip at full draw.
IN_QUIVER = .225  # How far an arrow comes out of it.
JAW = HEAD + at(*S.POSES["drawn"]["anchor"])  # Where it comes to then.


def _limbs():
    """How the limbs move when the string is drawn: a turn and a shift that take the end of a limb where it
    has to be, and how much each place along it follows them. Together they are nearly the curve that
    stance.py works out."""
    line = lambda draw: np.stack(S.limb(S.bent(draw))[:2], 1)
    old, moves = line(0), []
    hinge, tip = at(0, .25), int(np.argmin(np.abs(S._s - S.NOCK)))
    for draw in DRAWS:
        new = line(draw)
        a, b = old[tip] - hinge, new[tip] - hinge
        angle = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
        turned = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        moves.append([angle, *(new[tip] - turned @ old[tip])])
    goes = old @ turned.T + moves[-1][1:] - old
    share = ((new - old) * goes).sum(1) / np.maximum((goes ** 2).sum(1), 1e-9)
    share = np.where(S._s < .30, 0, np.clip(share, 0, 1))
    share = np.maximum.accumulate(np.where(S._s > S.NOCK - .02, 1, share))
    return np.array(moves), np.convolve(np.pad(share, 20, "edge"), np.ones(41) / 41, "valid")


DRAWS = np.linspace(BRACE, FULL, 16)
MOVES, FOLLOWS = _limbs()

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
        f"{s}_upper": ("chest", SHOULDER[s], ELBOW[s]), f"{s}_fore": (f"{s}_upper", ELBOW[s], WRIST[s]), f"{s}_hand": (f"{s}_fore", WRIST[s], HANDS[s].world(FIST[s])),
        f"{s}_thigh": ("hips", HIP[s], KNEE[s]), f"{s}_shin": (f"{s}_thigh", KNEE[s], ANKLE[s]),
        f"{s}_foot": (f"{s}_shin", ANKLE[s], FLOOR[s] + TOES[s] * .13 + at(0, 0, .03)),
    }
BONES |= {f"limb_{name}": ("L_hand", BOW.world(at(0, 0, e * .10)), BOW.world(at(0, -.10, e * .60))) for name, e in (("up", 1), ("low", -1))}
BONES["string"] = ("L_hand", BOW.world(at(0, -BRACE, REST)), BOW.world(at(0, -BRACE - .1, REST)))
BONES["arrow"] = ("R_hand", NOCK, NOCK + FLIES * .3)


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

    for bone, names in {"head": "Head Bill Plume Cap Hood", "chest": "Cape Creel Quiver PlateStrap Cuirass ShoulderStrap", "hips": "Coat Belt", "L_hand": "HandLeft Bow String",
                        "arrow": "Arrow FireTip"}.items():
        w[bone][begins(*names.split()) & ~(begins("Cape") & (bone == "head"))] = 1
    split("head", "chest", begins("Hood") * ease((1.560 - z) / .090))
    split("head", "chest", begins("Head") * ease((1.560 - z) / .06) * .6)
    skirted(w, v, begins("Skirt"))
    split("hips", "spine", begins("Coat") * ease((z - 1.075) / .07))
    split("spine", "chest", begins("Coat") * ease((z - 1.140) / .13))
    split("chest", "spine", begins("Cuirass") * .5 * ease((1.150 - z) / .06))
    strap = begins("CapeStrap", "PlateStrap")
    split("chest", "spine", strap * (1 - ease((z - 1.140) / .13)))
    split("spine", "hips", strap * (1 - ease((z - 1.075) / .07)))
    cape = (part == "Cape") | (part == "CapeTips")
    for s, side in SIDE.items():
        word = "Right" if s == "R" else "Left"
        along = (v - SHOULDER[s]) @ unit(ELBOW[s] - SHOULDER[s])
        # What lies over an arm goes where the arm goes.
        away = np.linalg.norm(v - SHOULDER[s] - np.clip(along, 0, S.UPPER)[:, None] * unit(ELBOW[s] - SHOULDER[s]), axis=1)
        split("chest", f"{s}_upper", cape * ease((along + .045) / .17) * ease((CLOTH[0] - away) / CLOTH[1]))
        w[f"{s}_upper"][begins("Sleeve" + word) | begins("HandRight") & (s == "R")] = 1
        split(f"{s}_upper", "chest", begins("Sleeve" + word) * .60 * ease((.100 - along) / .13))
        split(f"{s}_upper", f"{s}_fore", begins("Sleeve" + word, "HandRight") * (w[f"{s}_upper"] > 0) * ease((across(SHOULDER[s], ELBOW[s], WRIST[s]) + .050) / .10))
        w[f"{s}_fore"][begins("Bracer") & (s == "L")] = 1
        palm = HANDS[s].local(v)[:, 0]
        if s == "R":
            split("R_fore", "R_hand", begins("HandRight") * ease((palm + .045) / .06))
        else:
            split("L_hand", "L_fore", begins("HandLeft") * ease((.015 - palm) / .06))
        w[f"{s}_thigh"][begins("Trouser" + word)] = 1
        w[f"{s}_shin"][begins("Boot" + word, "Cuff" + word, "Shin" + word, "Knee" + word)] = 1
        split(f"{s}_thigh", "hips", begins("Trouser" + word) * .8 * ease((z - .80) / .12))
        split(f"{s}_thigh", f"{s}_shin", begins("Trouser" + word) * ease((across(HIP[s], KNEE[s], ANKLE[s]) + .060) / .12))
        split(f"{s}_shin", f"{s}_thigh", begins("Knee" + word) * .5)
        split(f"{s}_shin", f"{s}_foot", begins("Boot" + word) * ease((.165 - z) / .08))
    w["L_upper"][begins("Shell", "Lame")] = 1
    split("L_upper", "chest", begins("Shell") * .5 + begins("Lame0") * .10)
    # The bow, and its string, which is tied to both ends of it.
    q = BOW.local(v)
    y, high, _ = S.limb(S.BRACED)
    bends = np.interp(np.abs(q[:, 2]), high, FOLLOWS)
    for name, e in ("Upper", "up"), ("Lower", "low"):
        split("L_hand", "limb_" + e, begins("Bow" + name) * bends)
        tied = part == "String" + name
        split("L_hand", "limb_" + e, tied * (np.abs(q[:, 2]) > .5))
        split("L_hand", "string", tied * 1.)
    for name in "Corks", "Knife", "Duck", "Net", "Coil", "Pot":  # These are stiff, and lie on the skirt.
        some = begins(name)
        if some.any():
            one = {bone: np.zeros(1) for bone in BONES}
            skirted(one, GEAR[name][None], np.ones(1, bool))
            for bone in BONES:
                w[bone][some] = one[bone][0]
    # No more than four for each.
    names = list(w)
    all_ = np.stack([w[n] for n in names], 1)
    all_[all_ < np.sort(all_, 1)[:, -4][:, None]] = 0
    all_ /= all_.sum(1, keepdims=True)
    return dict(zip(names, all_.T))


CLOTH = .27, .13  # The cape follows an arm that is nearer than this, and fully if it's that much nearer.
# Where what hangs from the belt swings from.
GEAR = {"Corks": at(.13, .13, .95), "Knife": at(.06, -.18, .95), "Duck": at(-.18, .04, .95), "Net": at(.16, .08, .99), "Coil": at(.13, .13, .95), "Pot": at(.19, -.12, .95)}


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


# --- Posing ----------------------------------------------------------------

CLEAR = .21  # How far cloth stays off a thigh that pushes it, in radians.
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
        self.hips, self.hips_turn, self.chest, self.look = at(0, 0, 0), [0., 0., 0.], [0., 0., 0.], [0., 0., 0.]
        self.over = np.eye(3)  # Turns the whole body, for a fall.
        self.lift = {}  # How far a shoulder is moved, in the directions of the chest.
        # Of each foot: where its ankle is over, how high, which way it points, heel up, toes up.
        self.feet = {s: [*ANKLE[s][:2], 0., FACING[s], 0., 0.] for s in SIDE}
        self.loose = {}  # Or how much its ankle is somewhere else, where, and its turn.
        self.knees = {}
        # The bow: where the hand holds it, where an arrow would point, which way is up on it, and how
        # far the string is behind it. `anchor` is how much it is where the string comes to the jaw
        # at full draw, instead.
        self.grip, self.aim, self.up, self.draw, self.anchor = at(-.36, .26, 1.), at(0, 1, 0), at(0, 0, 1), BRACE, 0.
        self.pole, self.pole_left = at(.60, -.80, -.20), at(-.60, -.80, -.20)  # Where the elbows go.
        # The right hand: how much it is on the string. Or where it is, and where its thumb is.
        # `reaches` is how much it is on an arrow in the quiver, and how far out that arrow is.
        self.on, self.right, self.thumb, self.reaches, self.out = 0., at(.36, .16, .98), at(0, .3, 1), 0., .235
        # The arrow: how much it is on the string, or which way it points in the hand and how far the
        # hand is from its nock. `flown` is how far it has gone since it left the string. Below 0 it's one of those in the quiver.
        self.nocked, self.shaft, self.reach, self.flown = 0., at(0, .3, 1), .30, None
        self.jaw, self.past = 0., 0.  # How much the right hand is where it let go of the string, and how far behind that.
        self.plumb = 1.  # How much the skirt hangs straight down. If they lie, it doesn't.
        self.hang = [0., 0.]  # How far the skirt swings forward, in front and behind.
        self.sag = 0.  # How far its back sinks on to the legs, if they lie on their face.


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


def held(aim, up):
    """How the bow is turned from how it is at rest."""
    y = unit(np.asarray(aim, float))
    z = unit(np.asarray(up, float) - y * (np.asarray(up, float) @ y))
    return np.stack([np.cross(y, z), y, z], 1) @ BOW.frame


def grasp(spot, thumb, socket, pole, aim, much):
    """Where the wrist of the right hand is when it has something at a spot, and its turn. The knuckles look
    where the forearm does, and as `much` as that where an arrow would point."""
    hand, a = HANDS["R"], unit(np.asarray(thumb, float))
    u = spot - socket
    for _ in range(15):
        u = unit(u - a * (u @ a))
        frame = np.stack([u, np.cross(u, a), a])
        wrist = spot - FIST["R"] @ frame
        u = unit(wrist - S.bend(socket, wrist, S.UPPER, S.LOWER, pole)) + much * aim
    return wrist, frame.T @ hand.frame


def matrices(pose, exact=False):
    """Where each bone is, as a move from its rest position. `exact` tells how far each limb falls short too."""
    p, m, short = pose, {}, {}
    hips, chest, look = p.over @ turn(*p.hips_turn), p.over @ turn(*p.chest), p.over @ turn(*p.look)
    m["hips"] = put(hips, PELVIS, PELVIS + p.hips)
    m["spine"] = put(between(hips, chest, .5), WAIST, go(m["hips"], WAIST))
    m["chest"] = put(chest, CHEST, go(m["spine"], CHEST))
    m["head"] = put(look, NECK, go(m["chest"], NECK))
    socket = {s: go(m["chest"], SHOULDER[s] + p.lift.get(s, 0)) for s in SIDE}

    # The bow, and the hand that never leaves it.
    r = held(p.aim, p.up)
    place = lambda q: r @ BOW.frame.T @ np.asarray(q, float)  # From the bow's own space.
    aim, up = place((0, 1, 0)), place((0, 0, 1))
    grip = np.asarray(p.grip, float)
    if p.anchor:
        grip = grip * (1 - p.anchor) + (go(m["head"], JAW) - place((0, -FULL, REST))) * p.anchor
    m["L_hand"] = put(r, BOW.grip, grip)
    m["L_upper"], m["L_fore"], short["left"], along = arm("L", socket["L"], go(m["L_hand"], WRIST["L"]), r, p.pole_left, .5)
    short["left wrist"] = np.arccos(np.clip(r @ HANDS["L"].frame[0] @ along, -1, 1))
    angle, y, z = (np.interp(p.draw, DRAWS, MOVES[:, i]) for i in range(3))
    for name, e in ("up", 1), ("low", -1):
        bends = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle) * e], [0, np.sin(angle) * e, np.cos(angle)]])
        m["limb_" + name] = m["L_hand"] @ put(BOW.frame.T @ bends @ BOW.frame, BOW.grip, BOW.world(at(0, y, z * e)))
    nock = grip + place((0, -p.draw, REST))
    m["string"] = put(r, BOW.world(at(0, -BRACE, REST)), nock)

    # The other hand.
    spot, thumb = np.asarray(p.right, float), unit(np.asarray(p.thumb, float))
    shaft = unit(np.asarray(p.shaft, float))
    reach = p.reach
    spot = spot * (1 - p.jaw) + (go(m["head"], JAW) - aim * p.past) * p.jaw
    if p.reaches:
        share = p.reaches
        spot = spot * (1 - share) + go(m["chest"], QUIVER + OUT * p.out) * share
        thumb, shaft = (unit(a * (1 - share) - chest @ OUT * share) for a in (thumb, shaft))
        reach = reach * (1 - share) + .03 * share
    spot, thumb = spot * (1 - p.on) + nock * p.on, unit(thumb * (1 - p.on) + up * p.on)
    wrist, hand = grasp(spot, thumb, socket["R"], unit(np.asarray(p.pole, float)), aim, .35 * p.on)
    m["R_upper"], m["R_fore"], short["right"], along = arm("R", socket["R"], wrist, hand, p.pole, .5)
    m["R_hand"] = put(hand, WRIST["R"], wrist)
    short["right wrist"] = np.arccos(np.clip(hand @ HANDS["R"].frame[0] @ along, -1, 1))

    # The arrow. Its feathers are always turned the same way on the string.
    beside = unit(np.cross(FLIES, at(.1, .2, 1.)))
    own = np.stack([np.cross(FLIES, beside), beside, FLIES], 1)
    aimed = lambda way, side: (lambda x: np.stack([np.cross(way, x), x, way], 1) @ own.T)(unit(side - way * (side @ way)))
    on_string = place(at(-(S.GRIP_R + .0062), 0, REST)) + grip - nock
    here, there = spot - shaft * reach, nock
    turned = between(aimed(shaft, unit(np.cross(shaft, thumb) + 1e-6)), aimed(unit(on_string), place((1, 0, 0))), p.nocked)
    end = here * (1 - p.nocked) + there * p.nocked
    if p.flown is not None:
        if p.flown < 0:
            turned, end = aimed(-chest @ OUT, unit(np.cross(-chest @ OUT, hand @ HANDS["R"].frame[2]))), go(m["chest"], QUIVER + OUT * (IN_QUIVER + .03))
        else:
            end = end + unit(on_string) * p.flown
    m["arrow"] = put(turned, NOCK, end)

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
        reach = max(way * a + (UNDER * i if way == 1 else 0) for a, i in swung) * way + p.sag * (way == -1)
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


def stepped(t, foot, leaves, lands, to, back, home, high=.07):
    """A foot that goes somewhere, and home again later."""
    x, y, _, facing, _, _ = foot
    go_, come = ease((t - leaves) / (lands - leaves)), ease((t - back) / (home - back))
    share = go_ - come
    lift = high * (np.sin(np.pi * go_) + .8 * np.sin(np.pi * come))
    return [x + (to[0] - x) * share, y + (to[1] - y) * share, lift, facing + (to[2] - facing) * share, 0., .30 * np.sin(np.pi * go_) + .22 * np.sin(np.pi * go_) * go_]


# Side on, with the left foot towards the enemy, as they stand at full draw in stance.py.
STANCE = {s: [*S.POSES["drawn"]["feet"][x][0][:2], 0., np.radians(S.POSES["drawn"]["feet"][x][1]), 0., 0.] for s, x in SIDE.items()}
# In the game, arrows leave at such an angle.
RISES = .47
UPWARD = at(0, np.cos(RISES), np.sin(RISES))


def idle(t):  # 4 seconds, a loop. The bow stands beside them, and they turn an arrow in their hand.
    p, u = Pose(), t / 4
    now = lambda *points: loop(t, 4, *points)
    breath = wave(u * 2, -.10)
    shift = now((.2, 0), (1.1, 0), (1.9, 1), (3.0, 1), (3.8, 0))  # The weight, from left to right.
    p.hips = at(-.028 + .058 * shift, .006 * wave(u), -.012 - .004 * wave(u, .25))
    p.hips_turn = [0, .10 - .16 * shift, -.055 + .110 * shift]
    p.chest = [.014 * breath - .010, .16 - .26 * shift, .035 - .070 * shift]
    look = now((0, .10), (.5, -.34), (1.25, -.40), (1.9, .10), (2.5, .16), (3.2, .42), (3.7, .30))
    eyes = now((.9, 0), (1.9, 1), (2.7, 1), (3.2, 0))  # They look at the arrow.
    p.look = [-.02 + .010 * breath - .16 * eyes, look * (1 - eyes) - .22 * eyes, .02 * wave(u) + .05 * eyes]
    p.feet = {"R": [.118, .020, 0, .42, 0, 0], "L": [-.118, -.010, 0, -.30, 0, 0]}
    p.grip = at(-.365 + .010 * shift, .255 + .006 * wave(u, .3), 1.005 + .006 * breath)
    p.aim, p.up = at(-.42, .90, -.02 + .02 * wave(u, .2)), at(-.03 + .02 * shift, .05 + .02 * wave(u, .1), 1)
    p.right = at(.345, .165, .985 + .006 * breath) + at(-.045, .100, .150) * eyes
    p.thumb = p.shaft = unit(at(.10, .60, -.62) * (1 - eyes) + at(-.30, .62, .52) * eyes)
    p.reach = .22
    p.pole = at(.75, -.80, -.30)
    p.hang = [.012 * wave(u, .3)] * 2
    return p


def ready(t):  # 4 seconds, a loop: side on, with an arrow on the string.
    p, u = Pose(), t / 4
    breath = wave(u * 2, -.10)
    sway = loop(t, 4, (0, 0), (.9, 1), (1.9, .2), (2.8, -1), (3.7, -.2))  # From foot to foot.
    p.feet = {s: list(foot) for s, foot in STANCE.items()}
    p.hips = at(-.004, -.010 + .022 * sway, -.062 - .006 * wave(u * 2, .2))
    p.hips_turn = [0, -.98 + .02 * sway, .02 * sway]
    p.chest = leaning(.10 - .012 * breath, -.84 + .03 * sway, .015 * sway)
    p.look = [-.06 + .01 * breath, loop(t, 4, (0, -.06), (.7, .14), (1.5, .10), (2.2, -.22), (3.0, -.20), (3.7, -.06)), .02]
    p.grip = at(.030, .455 + .012 * sway, 1.125 + .008 * breath)
    p.aim, p.up, p.draw = at(.04, .95, -.24 + .012 * wave(u, .4)), at(.42, .10, 1), .215
    p.on = p.nocked = 1.
    p.pole, p.pole_left = at(.75, -.80, -.10), at(-.80, .10, -.60)
    p.hang = [.02 * sway] * 2
    return p


def walk(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))  # Twice a cycle.
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    p.hips = at(-.020 * once(.31), 0, -.045 + .015 * beat(.33))
    p.hips_turn = [-.05, -.10 * once(.02), -.035 * once(.30)]
    p.chest = [-.08 + .012 * beat(.15), .06 * once(.04), .025 * once(.33)]
    p.look = [-.03 - .008 * beat(.15), .02 * once(.1), 0]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, .60, WALK, .075, .62, .26)
        p.feet[s] = [SIDE[s] * .088, y - .012, z, SIDE[s] * .12, heel, toes]
    # The bow lies level in the left hand, and the arms swing against the legs.
    p.grip = at(-.300, .070 - .070 * once(.04), .905 + .010 * beat(.40))
    p.aim, p.up = at(-.18, .14 - .10 * once(.04), -1), at(.04, 1, .16 + .030 * once(.10))
    p.right = at(.330, .150 + .085 * once(.04), .985 + .012 * beat(.42) + .020 * once(.04))
    p.thumb = p.shaft = at(.10, .80, .55 + .05 * once(.1))
    p.reach = .25
    p.pole, p.pole_left = at(.55, -1., -.20), at(-.50, -1., .10)
    p.hang = [-.02 + .04 * beat(.2)] * 2
    return p


def run(u):
    p = Pose()
    beat = lambda phase: np.cos(4 * np.pi * (u - phase))
    once = lambda phase: np.cos(2 * np.pi * (u - phase))
    down = .26
    p.hips = at(-.012 * once(.12), 0, -.080 + .030 * beat(.385))
    p.hips_turn = [-.16 + .03 * beat(.10), -.17 * once(.0), -.050 * once(.14)]
    p.chest = [-.27 + .030 * beat(.36), .15 * once(.02), .035 * once(.16)]
    p.look = [-.09 + .02 * beat(.40), .03 * once(.02), 0]
    for s, phase in ("L", 0), ("R", .5):
        y, z, heel, toes = step(u, phase, down, RUN, .235, 1.05, .10, .30)
        p.feet[s] = [SIDE[s] * .070, y - .045, z, SIDE[s] * .08, heel, toes]
    p.grip = at(-.325 - .010 * once(.3), .155 - .125 * once(.04), .955 + .020 * beat(.44) - .030 * once(.04))
    p.aim, p.up = at(-.22, .30 - .22 * once(.04), -1), at(.06, 1, .34 + .08 * once(.10))
    p.right = at(.315 - .035 * once(.02), .180 + .195 * once(.02), 1.075 + .075 * once(.02) + .020 * beat(.44))
    p.thumb = p.shaft = at(.16, .62 - .20 * once(.05), 1)
    p.reach = .27
    p.pole, p.pole_left = at(.45, -1., .05), at(-.45, -1., .20)
    p.hang = [-.10 + .08 * beat(.22), -.16 + .10 * beat(.24)]
    return p


def shoot(t):  # 1.9 seconds: they raise the bow, draw, loose, and take the next arrow from the quiver.
    p, h, end = ready(0), SHOOT_HIT, 1.82
    to = lambda now, *rest: keys(t, (0, now), *rest, (end, now), (SHOOT, now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (end, now), (SHOOT, now))
    p.hips = goes(p.hips, (.40, (.0, -.020, -.050)), (h, (.0, -.030, -.046)), (h + .12, (.0, -.018, -.046)), (h + .42, (.0, .0, -.050)))
    p.hips_turn = goes(p.hips_turn, (.45, (0, -1.10, .10)), (h + .10, (0, -1.10, .10)), (h + .42, (0, -.96, .02)))
    p.chest = goes(p.chest, (.45, (.02, -1.34, .27)), (h, (.03, -1.37, .29)), (h + .10, (.03, -1.42, .29)), (h + .40, (.05, -1.02, .12)), (h + .62, (-.02, -.92, .06)))
    p.look = goes(p.look, (.34, (.10, -.10, .06)), (h, (.13, -.11, .08)), (h + .14, (.13, -.09, .05)), (h + .44, (-.02, -.10, -.04)), (h + .68, (-.16, -.16, .02)))
    p.lift = {"L": at(-.033, .007, .010) * to(0, (.42, 1), (h + .06, 1), (h + .34, 0)), "R": at(-.056, -.041, -.004) * to(0, (.30, .1), (.58, 1), (h + .08, 1.1), (h + .34, 0)) + at(-.012, -.014, .040) * to(0, (h + .08, 0), (h + .34, 1), (h + .60, 0))}
    p.anchor = to(0, (.08, 0), (.46, 1), (h + .08, 1), (h + .36, 0))
    # When it comes down again, the bow waits for the next arrow a little higher.
    p.grip = goes(p.grip, (h + .08, (-.02, .56, 1.32)), (h + .42, (-.04, .52, 1.30)), (h + .66, (.0, .48, 1.21)))
    p.aim = goes(unit(p.aim), (.44, UPWARD), (h + .02, UPWARD), (h + .14, UPWARD - at(0, 0, .06)), (h + .42, (-.06, .97, .06)), (h + .66, (.02, .97, -.12)))
    p.up = goes(p.up, (.44, (.10, 0, 1)), (h + .06, (.10, 0, 1)), (h + .40, (.38, .05, 1)))
    loose = t - h
    p.on, p.nocked, p.reach = 1., 1., .03
    if loose <= 0:
        p.draw = keys(t, (0, p.draw), (.16, .24), (.60, FULL - .015), (h, FULL))
    else:
        p.draw = BRACE + .05 * np.exp(-loose / .05) * np.sin(loose * 90) + (.215 - BRACE) * ease((loose - .70) / .15)
        p.on = ease((loose - .58) / .18)
        p.nocked = 1. if loose < 1 / 30 else p.on
        p.jaw = 1 - ease((loose - .08) / .14)
        p.past = .085 * ease(loose / .10)
        p.reaches = ease((loose - .12) / .20) * (1 - ease((loose - .42) / .16))
        p.out = keys(loose, (0, IN_QUIVER), (.38, IN_QUIVER), (.56, .46), (.9, .46))
        p.right = curve(loose, (0, (.36, -.18, 1.74)), (.40, (.34, -.08, 1.84)), (.56, (.33, .22, 1.52)), (.72, (.13, .34, 1.31)), (.95, (.05, .30, 1.20)))
        p.thumb = curve(loose, (0, (-.2, .1, 1)), (.40, (-.45, .20, -.80)), (.56, (-.45, .60, .30)), (.72, (.1, .1, 1)), (.95, (.3, .1, 1)))
        p.shaft = curve(loose, (0, -OUT), (.42, (-.35, .30, -.80)), (.56, (-.20, .86, -.45)), (.72, (.0, .97, -.16)), (.95, (.04, .95, -.24)))
        p.flown = .60 if loose < 1 / 30 else -1 if loose < .34 else None
    p.pole = goes(p.pole, (.40, (.45, -1., .05)), (.60, (.12, -1., -.22)), (h + .08, (.12, -1., -.20)), (h + .32, (.95, .10, .50)), (h + .46, (.95, -.10, .35)), (h + .66, (.85, -.60, .10)))
    p.pole_left = goes(p.pole_left, (.44, (-.80, 0, -.62)), (h + .06, (-.80, 0, -.62)))
    p.hang = [to(0, (h + .06, .03), (h + .30, 0)), to(0, (h + .06, .04), (h + .30, 0))]
    return p


def stab(t):  # 1.1 seconds: with the arrow in their fist, from high.
    p, h, top, end = ready(0), STAB_HIT, STAB_HIT - .20, 1.0
    to = lambda now, *rest: keys(t, (0, now), *rest, (end, now), (STAB, now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (end, now), (STAB, now))
    p.hips = goes(p.hips, (top, (.0, -.040, -.060)), (h, (.0, .130, -.120)), (h + .09, (.0, .140, -.125)))
    p.hips_turn = goes(p.hips_turn, (top, (0, -1.10, 0)), (h, leaning(.10, -.42)), (h + .09, leaning(.12, -.38)))
    p.chest = goes(p.chest, (top, leaning(-.10, -1.10, .02)), (h, leaning(.42, -.05, .04)), (h + .09, leaning(.48, .04, .04)))
    p.look = goes(p.look, (top, (.0, -.10, 0)), (h, (-.18, -.05, 0)), (h + .09, (-.20, -.05, 0)))
    p.feet["L"] = stepped(t, p.feet["L"], top - .10, h - .04, (-.060, .430, .30), .62, .92, .06)
    x, y, _, facing, _, _ = p.feet["R"]
    p.feet["R"] = [x, y, 0, to(facing, (h, .75), (h + .12, .75)), to(0, (top, .05), (h, .52), (h + .10, .54), (.88, 0)), 0]
    p.lift = {"R": at(-.02, .0, .035) * to(0, (top, 1), (h, .4), (h + .1, .3), (.8, 0))}
    p.on = p.nocked = 1 - ease(t / .13) + ease((t - .80) / .20)
    p.reach = to(.02, (.12, .22), (top, .32), (h + .1, .32), (.80, .05))
    p.right = goes(at(.02, .25, 1.18), (.12, (.22, .10, 1.42)), (top, (.300, -.060, 1.800)), (h - .07, (.200, .350, 1.700)), (h, (.080, .620, 1.390)), (h + .08, (.060, .640, 1.260)), (.72, (.180, .360, 1.200)))
    p.shaft = goes((.04, .95, -.24), (.12, (-.10, .95, .10)), (top, (-.22, .86, -.10)), (h - .07, (-.12, .90, -.38)), (h, (-.02, .78, -.62)), (h + .08, (.0, .70, -.72)), (.72, (.0, .95, -.10)))
    p.thumb = goes((.3, .1, 1), (.12, (.1, -.50, .7)), (top, (.22, -.86, .10)), (h, (.02, -.78, .62)), (h + .08, (.0, -.70, .72)), (.72, (.2, -.3, .8)))
    p.pole = goes(p.pole, (top, (.95, -.25, .15)), (h, (.95, -.20, -.10)), (h + .1, (.95, -.20, -.10)))
    p.grip = goes(p.grip, (top, (-.200, .480, 1.240)), (h, (-.500, .440, 1.120)), (h + .1, (-.510, .430, 1.090)))
    p.aim = goes(p.aim, (top, (-.30, .95, .02)), (h, (-.40, .90, -.12)), (h + .1, (-.40, .90, -.14)))
    p.up = goes(p.up, (h, (.20, .30, 1)), (h + .1, (.20, .30, 1)))
    p.draw = to(p.draw, (.10, BRACE), (.85, BRACE))
    p.hang = [0, to(0, (h, -.08), (h + .16, .08))]
    return p


# How feet lie when someone lies on their front: on the instep, with the soles up.
SINKS = .42  # How far the back of the skirt comes down on to the legs then, in radians.
PRONE = {"R": turn(-2.55, -.35, 0), "L": turn(-2.55, .40, 0)}


def die(t):  # 2 seconds: struck, they go down on their knees, and then on their face.
    p, down, still = ready(0), 1.02, 1.36
    to = lambda now, *rest: keys(t, (0, now), *rest)
    goes = lambda now, *rest: curve(t, (0, now), *rest)
    p.over = turn(to(0, (.14, .10), (.40, .02), (.62, -.16), (.84, -.80), (down, -1.55), (down + .09, -1.50), (still, -1.54), (2., -1.54)), 0, to(0, (.5, .05), (down, -.04), (2., -.04)))
    p.hips = goes(p.hips, (.14, (.0, -.075, -.110)), (.36, (.01, -.060, -.330)), (.56, (.02, -.020, -.450)), (.72, (.02, .080, -.480)), (.84, (.03, .190, -.600)), (down, (.03, .330, -.785)), (down + .09, (.03, .345, -.765)), (still, (.03, .350, -.785)), (2., (.03, .350, -.785)))
    p.hips_turn = goes(p.hips_turn, (.40, (0, -.60, 0)), (.80, (0, -.12, 0)), (down, (0, -.02, 0)), (2., (0, -.02, 0)))
    p.chest = goes(p.chest, (.12, leaning(-.16, -1.0, .06)), (.38, leaning(.30, -.62, .08)), (.60, leaning(.20, -.30, .05)), (.84, (.12, -.10, 0)), (down, (.09, .05, 0)), (down + .08, (.14, .05, 0)), (still, (.09, .05, 0)), (2., (.09, .05, 0)))
    p.look = goes(p.look, (.12, (.34, -.20, .10)), (.40, (-.45, -.10, .05)), (.66, (-.38, -.05, 0)), (.90, (.30, -.55, 0)), (down + .04, (.06, -1.05, 0)), (still, (.0, -1.20, 0)), (2., (.0, -1.20, 0)))
    for s, there, starts in ("R", (.200, -.530, .078), .20), ("L", (-.200, -.500, .078), .30):
        x, y, _, facing, _, _ = p.feet[s]
        p.loose[s] = ease((t - starts) / .34), at(*there) + at(0, 0, .13 * np.sin(np.pi * np.clip((t - starts) / .34, 0, 1))), PRONE[s]
        p.feet[s] = [x, y, 0, facing, .5 * ease((t - .10) / .3), 0]
        front = at(np.sin(facing), np.cos(facing), 0)
        p.knees[s] = goes(front, (.45, at(SIDE[s] * .25, 1, -.10)), (.66, at(SIDE[s] * .35, .60, -.8)), (.90, at(SIDE[s], .10, -.25)), (2., at(SIDE[s], .10, -.20)))
    p.on = p.nocked = 1 - ease((t - .04) / .16)
    p.draw = BRACE + (p.draw - BRACE) * p.on
    p.right = goes(at(.02, .25, 1.18), (.16, (.20, .20, 1.16)), (.40, (.34, .30, .96)), (.66, (.42, .52, .72)), (.86, (.42, .84, .34)), (down, (.42, 1.02, .046)), (2., (.42, 1.02, .046)))
    p.thumb = goes((.3, .1, 1), (.40, (.0, .3, 1)), (.76, (-.6, .4, .5)), (down, (-1, .25, .02)), (2., (-1, .25, .02)))
    p.shaft = goes((.04, .95, -.24), (.30, (.2, .9, .1)), (.76, (.7, .5, .1)), (down, (1, -.25, -.005)), (2., (1, -.25, -.005)))
    p.reach = to(.03, (.30, .22), (2., .30))
    p.pole = goes(p.pole, (.6, (.9, -.5, .2)), (down, (.95, -.30, .10)), (2., (.95, -.30, .10)))
    p.grip = goes(p.grip, (.16, (-.14, .40, 1.10)), (.40, (-.34, .42, .98)), (.66, (-.46, .62, .78)), (.86, (-.48, .92, .40)), (down, (-.480, 1.150, .042)), (2., (-.480, 1.150, .042)))
    p.aim = goes(p.aim, (.40, (-.30, .92, -.20)), (.70, (-.55, .80, -.25)), (down, (-.72, .70, .0)), (2., (-.72, .70, .0)))
    p.up = goes(p.up, (.40, (.35, .35, 1)), (.70, (.70, .60, .75)), (.88, (.70, .72, .25)), (down, (.70, .72, .0)), (2., (.70, .72, .0)))
    p.pole_left = goes(p.pole_left, (.6, (-.9, -.3, .1)), (down, (-.85, -.50, .12)), (2., (-.85, -.50, .12)))
    p.plumb = 1 - ease((t - .62) / .35)
    p.hang = [to(0, (.45, .15), (.80, .10), (down, 0), (2., 0)), to(0, (.45, -.10), (.85, .12), (down + .05, SINKS), (2., SINKS))]
    p.sag = to(0, (.62, 0), (down + .05, SINKS), (2., SINKS))
    return p


def down(t):  # 1 second: run over by a horse. Flat after a quarter of it, and up again by the end.
    p, end = ready(0), ready(0)
    to = lambda now, *rest: keys(t, (0, now), *rest)
    home = lambda now, *rest: keys(t, (0, now), *rest, (1., now))
    goes = lambda now, *rest: curve(t, (0, now), *rest, (1., now))
    p.over = turn(to(0, (.08, -.45), (.21, -1.50), (.27, -1.55), (.36, -1.46), (.52, -.74), (.70, -.16), (.86, 0), (1., 0)), 0, 0)
    p.hips = goes(p.hips, (.08, (.0, .10, -.26)), (.21, (.0, .26, -.770)), (.27, (.0, .27, -.780)), (.36, (.0, .26, -.750)), (.52, (.0, .10, -.560)), (.72, (.0, .0, -.300)))
    p.hips_turn = goes(p.hips_turn, (.20, (0, -.10, 0)), (.40, (0, -.10, 0)), (.66, (0, -.50, 0)))
    p.chest = goes(p.chest, (.20, (.08, -.05, 0)), (.27, (.10, .0, 0)), (.38, (.30, .0, 0)), (.54, (.34, -.10, 0)), (.72, leaning(.42, -.50)))
    p.look = goes(p.look, (.08, (-.30, -.10, 0)), (.24, (.10, -.80, 0)), (.38, (.55, -.20, 0)), (.60, (.40, -.05, 0)))
    for s, there, starts, lands in ("R", (.170, -.610, .078), .02, .66), ("L", (-.190, -.590, .078), .05, .54):
        on = end.feet[s]
        share = ease((t - starts) / .14) * (1 - ease((t - lands + .16) / .16))
        p.loose[s] = share, at(*there) + at(0, 0, keys(t, (0, 0), (.12, .20), (.24, .0), (.34, .0), (lands - .06, .16), (1., .16))), PRONE[s]
        p.feet[s] = [*on[:3], on[3], keys(t, (0, 0), (lands, .35), (.90, 0)), 0]
        front = at(np.sin(on[3]), np.cos(on[3]), 0)
        p.knees[s] = goes(front, (.14, at(SIDE[s] * .6, .20, -1)), (.20, at(SIDE[s], .10, -.25)), (.34, at(SIDE[s], .30, -.25)), (.46, at(SIDE[s] * .8, .9, .1)), (.60, at(SIDE[s] * .4, 1, -.1)))
    p.on = p.nocked = 1 - ease(t / .10) + ease((t - .82) / .16)
    p.draw = BRACE + (p.draw - BRACE) * p.on
    p.reach = home(.03, (.12, .28), (.75, .28))
    p.right = goes(at(.02, .25, 1.18), (.10, (.34, .52, .86)), (.21, (.36, .78, .050)), (.36, (.36, .74, .050)), (.46, (.34, .58, .30)), (.60, (.28, .42, .66)), (.76, (.20, .34, .94)))
    p.thumb = goes((.3, .1, 1), (.20, (-1, .25, .02)), (.42, (-1, .25, .02)), (.74, (.2, .3, 1)))
    p.shaft = goes((.04, .95, -.24), (.20, (1, -.25, .0)), (.42, (1, -.25, .0)), (.74, (.3, .9, .2)))
    p.pole = goes(p.pole, (.21, (.95, -.30, .20)), (.45, (.95, -.50, .20)))
    p.grip = goes(p.grip, (.10, (-.36, .62, .70)), (.21, (-.430, .940, .045)), (.36, (-.430, .900, .045)), (.46, (-.41, .74, .28)), (.60, (-.32, .58, .66)), (.76, (-.12, .47, .94)))
    p.aim = goes(p.aim, (.21, (-.70, .72, .0)), (.42, (-.70, .72, .0)), (.72, (-.20, .95, -.10)))
    p.up = goes(p.up, (.10, (.6, .6, .6)), (.21, (.72, .70, .0)), (.36, (.72, .70, .0)), (.54, (.66, .60, .40)), (.76, (.45, .20, 1)))
    p.pole_left = goes(p.pole_left, (.21, (-.85, -.50, .15)), (.45, (-.85, -.50, .15)))
    low = keys(t, (0, 0), (.20, 1), (.38, 1), (.66, 0), (1., 0))
    p.plumb = 1 - low
    p.hang = [home(0, (.12, .10), (.25, .0), (.55, .10)), home(0, (.12, -.10), (.25, SINKS), (.34, SINKS), (.55, -.10))]
    p.sag = home(0, (.08, 0), (.25, SINKS), (.34, SINKS), (.52, 0))
    return p


def tumble(t):  # 1.5 seconds: killed at a run. They fly on to their front, and slide.
    p, down, still = run(.36), .50, 1.10
    to = lambda now, *rest: keys(t, (0, now), *rest)
    goes = lambda now, *rest: curve(t, (0, now), *rest)
    p.over = turn(to(0, (.12, -.30), (.32, -1.20), (down, -1.66), (down + .12, -1.46), (.80, -1.56), (still, -1.54), (1.5, -1.54)), 0, to(0, (.3, .10), (.6, .05), (1.5, .05)))
    p.hips = goes(p.hips, (.12, (.0, .58, -.10)), (.32, (.01, 1.34, -.36)), (down, (.02, 1.86, -.740)), (down + .10, (.02, 2.10, -.735)), (.78, (.02, 2.34, -.785)), (still, (.02, 2.42, -.785)), (1.5, (.02, 2.42, -.785)))
    p.hips_turn = goes(p.hips_turn, (.3, (.05, 0, 0)), (.6, (.03, .06, 0)), (1.5, (0, .06, 0)))
    p.chest = goes(p.chest, (.16, (.10, -.10, 0)), (.36, (.24, -.06, 0)), (down, (.16, .0, 0)), (down + .12, (.03, .04, 0)), (.85, (.09, .06, 0)), (1.5, (.09, .06, 0)))
    p.look = goes(p.look, (.16, (.30, .05, 0)), (.38, (.60, .10, 0)), (down, (.30, .60, 0)), (.66, (.02, 1.05, 0)), (still, (.0, 1.15, 0)), (1.5, (.0, 1.15, 0)))
    for s, there, away in ("R", (.210, -.880, .078), .0), ("L", (-.190, -.860, .078), .05):
        here = p.feet[s]
        side = SIDE[s] * .12
        path = goes((here[0], here[1], ANKLE[s][2] + here[2]), (.14, (side, .05 - away, .42)), (.32, (side, .62 - away, .92)), (.46, (side * 1.1, 1.10 - away, .86)), (.62 + away, (there[0], 2.10 + there[1], .16)), (.70 + away, (there[0], 2.24 + there[1], .085)),
                    (.80 + away, (there[0], 2.36 + there[1], .12)), (.92 + away, (there[0], 2.40 + there[1], there[2])), (1.5, (there[0], 2.42 + there[1], there[2])))
        p.loose[s] = ease(t / .08), path, turn(-keys(t, (0, 0), (.14, 1.1), (.32, 2.2), (.46, 2.7), (.66, 2.55), (1.5, 2.55)), SIDE[s] * -.38 * ease((t - .3) / .4))
        p.knees[s] = goes(at(SIDE[s] * .1, 1, 0), (.32, at(SIDE[s] * .15, .3, -1)), (.60, at(SIDE[s] * .6, .2, -1)), (.80, at(SIDE[s], .10, -.25)), (1.5, at(SIDE[s], .10, -.20)))
    p.right = goes(p.right, (.14, (.40, .92, 1.10)), (.34, (.42, 1.92, .74)), (down, (.42, 2.48, .20)), (.60, (.42, 2.68, .050)), (.80, (.42, 2.98, .046)), (still, (.42, 3.06, .046)), (1.5, (.42, 3.06, .046)))
    p.thumb = goes(p.thumb, (.30, (-.8, .4, .5)), (down, (-1, .25, .1)), (.62, (-1, .25, .02)), (1.5, (-1, .25, .02)))
    p.shaft = goes(p.shaft, (.30, (.8, .5, .5)), (down, (1, .1, .1)), (.62, (1, -.10, -.005)), (1.5, (1, -.10, -.005)))
    p.pole = goes(p.pole, (down, (.95, -.30, .10)), (1.5, (.95, -.30, .10)))
    p.grip = goes(p.grip, (.14, (-.44, .92, 1.10)), (.34, (-.50, 1.96, .76)), (down, (-.49, 2.56, .22)), (.60, (-.480, 2.780, .060)), (.80, (-.480, 3.130, .044)), (still, (-.480, 3.210, .042)), (1.5, (-.480, 3.210, .042)))
    p.aim = goes(unit(p.aim), (.16, (-.50, .60, -.60)), (.34, (-.70, .70, -.15)), (down, (-.72, .70, .0)), (1.5, (-.72, .70, .0)))
    p.up = goes(unit(p.up), (.16, (.40, .80, .40)), (.34, (.60, .74, .34)), (down, (.68, .72, .08)), (.60, (.70, .72, .0)), (1.5, (.70, .72, .0)))
    p.pole_left = goes(p.pole_left, (down, (-.85, -.50, .12)), (1.5, (-.85, -.50, .12)))
    p.plumb = 1 - ease(t / .30)
    p.hang = [to(p.hang[0], (.3, -.20), (.5, .0), (1.5, .0)), to(p.hang[1], (.3, -.25), (.5, -.20), (.75, SINKS), (1.5, SINKS))]
    p.sag = to(0, (.45, 0), (.75, SINKS), (1.5, SINKS))
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "die": (die, 2.0),
    "down": (down, 1.0),
    "idle": (idle, 4.0),
    "ready": (ready, 4.0),
    "run": (run, 1.0),
    "shoot": (shoot, SHOOT),
    "stab": (stab, STAB),
    "tumble": (tumble, 1.5),
    "walk": (walk, 1.0),
}


def animate(rig):
    bones.animate(rig, CLIPS, matrices)
