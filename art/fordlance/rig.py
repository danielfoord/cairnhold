"""The Fordlance's skeleton and animations, for horse, rider and lance.

`attach` binds meshes to the skeleton by where their points are, so it works on the
high-detail model as well as on the game's. `animate` makes one action per clip.

They look along +Y. A positive pitch lifts the nose, or swings a leg forward.
"""

import os
import sys

import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bones  # noqa: E402
from bones import TAU, about, ease, keys, solve_leg, step, wave  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that hooves
# don't slide: see crates/game/src/riders.rs.
GALLOP, WALK = 5.2, 1.5

SIDE = {"FR": 1, "FL": -1, "HR": 1, "HL": -1}
FETLOCK = .195


def leg_points(leg):
    x = SIDE[leg]
    if leg[0] == "F":
        return [(x * .200, .52, 1.30), (x * .200, .42, 1.02), (x * .188, .505, .605),
                (x * .188, .478, FETLOCK), (x * .188, .56, 0)]
    return [(x * .190, -.60, 1.34), (x * .220, -.44, 1.02), (x * .195, -.83, .65),
            (x * .195, -.812, FETLOCK), (x * .195, -.725, 0)]


HOME = {leg: leg_points(leg)[3][1] for leg in SIDE}

# The rider's joints, and how thick they are there. As in build.py.
SHOULDER, ELBOW, HAND = (.222, -.110, 2.160), (.372, -.205, 1.880), (.515, .050, 1.800)
L_SHOULDER, L_ELBOW, L_HAND = (-.222, -.110, 2.160), (-.335, -.140, 1.870), (-.300, .115, 1.800)
HIP, KNEE, ANKLE = (.125, -.110, 1.69), (.405, .150, 1.400), (.425, -.020, .965)
GRIP, LANCE = Vector((.527, .080, 1.800)), Vector((.004, .105, 1.0)).normalized()
FLAG = GRIP + LANCE * 1.86
left = lambda p: (-p[0], p[1], p[2])

# Name: parent, head, tail.
BONES = {
    "root": (None, (0, 0, 0), (0, .3, 0)),
    "hips": ("root", (0, -.60, 1.36), (0, -.10, 1.36)),
    "chest": ("hips", (0, -.05, 1.36), (0, .50, 1.42)),
    "neck": ("chest", (0, .50, 1.55), (0, .80, 1.85)),
    "crest": ("neck", (0, .80, 1.85), (0, 1.08, 2.12)),
    "head": ("crest", (0, 1.08, 2.12), (0, 1.38, 1.68)),
    "tail": ("hips", (0, -.97, 1.40), (0, -1.06, 1.05)),
    "tail_tip": ("tail", (0, -1.06, 1.05), (0, -1.06, .55)),
    "waist": ("hips", (0, -.11, 1.70), (0, -.10, 1.95)),
    "torso": ("waist", (0, -.10, 1.95), (0, -.09, 2.22)),
    "helm": ("torso", (0, -.08, 2.26), (0, -.06, 2.50)),
    "R_arm": ("torso", SHOULDER, ELBOW),
    "R_fore": ("R_arm", ELBOW, HAND),
    "L_arm": ("torso", L_SHOULDER, L_ELBOW),
    "L_fore": ("L_arm", L_ELBOW, L_HAND),
    "R_thigh": ("waist", HIP, KNEE),
    "R_calf": ("R_thigh", KNEE, ANKLE),
    "L_thigh": ("waist", left(HIP), left(KNEE)),
    "L_calf": ("L_thigh", left(KNEE), left(ANKLE)),
    "lance": ("R_fore", tuple(GRIP), tuple(GRIP + LANCE * 1.5)),
    "pennon": ("lance", tuple(FLAG), tuple(FLAG + Vector((0, -.55, -.05)))),
    "pennon_tip": ("pennon", tuple(FLAG + Vector((0, -.55, -.05))),
                   tuple(FLAG + Vector((0, -1.15, -.22)))),
    "cloak": ("hips", (0, -.34, 1.95), (0, -.82, 1.72)),
    "cloak_tip": ("cloak", (0, -.82, 1.72), (0, -1.17, 1.20)),
}
for leg in SIDE:
    p = leg_points(leg)
    names = [f"{leg}_{n}" for n in ("upper", "mid", "shank", "hoof")]
    for i, name in enumerate(names):
        BONES[name] = (names[i - 1] if i else "chest" if leg[0] == "F" else "hips", p[i], p[i + 1])

# How thick the rider is around each bone.
THICK = {"waist": .17, "torso": .17, "helm": .12, "R_arm": .07, "R_fore": .05, "L_arm": .07,
         "L_fore": .05, "R_thigh": .09, "R_calf": .06, "L_thigh": .09, "L_calf": .06}


# --- Weights ---------------------------------------------------------------

def beyond(v, a, b):
    """How far points are from a line between two points."""
    a, b = np.array(a, float), np.array(b, float)
    along = np.clip((v - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(v - a - along[:, None] * (b - a), axis=1)


def weights(v, t, part):
    """How much each point follows each bone. `part` has the name of its object."""
    x, y, z = v.T
    w = {name: np.zeros(len(v)) for name in BONES}
    is_in = lambda *names: np.isin(part, names)

    # What moves as one with a bone.
    for bone, names in {"head": ("Face", "Crest"), "helm": ("Plumes",), "L_fore": ("Shield",),
                        "lance": ("Lance", "Blade", "RiverBlade", "Pennon")}.items():
        w[bone][is_in(*names)] = 1

    def split(parent, child, share):
        w[child] += w[parent] * share
        w[parent] *= 1 - share

    split("lance", "pennon", is_in("Pennon") * ease((.02 - y) / .30))
    split("pennon", "pennon_tip", ease((-.22 - y) / .40))

    rider = is_in("Rider")
    near = {name: beyond(v, *BONES[name][1:]) - thick for name, thick in THICK.items()}
    least = np.min(list(near.values()), axis=0)
    share = {name: np.exp(-((d - least) / .030) ** 2) for name, d in near.items()}
    total = sum(share.values())
    for name in THICK:
        w[name] += rider * share[name] / total

    cloak = is_in("Cloak")
    w["torso"] += cloak
    split("torso", "cloak", cloak * ease((2.12 - z) / .30))
    split("cloak", "cloak_tip", cloak * ease((-.55 - y) / .45))

    reins = is_in("Reins")
    w["L_fore"] += reins
    split("L_fore", "head", reins * np.clip((y - .12) / 1.05, 0, 1))

    # The horse, and what lies on it.
    horse = is_in("Horse", "Hooves", "Fetlocks", "Mane", "Tail", "Cloth", "Saddle", "Barding")
    w["hips"][horse] = 1
    split("hips", "chest", horse * ease((y + .30) / .55))
    split("hips", "tail", is_in("Tail") * ease((-.90 - y) / .08))
    split("tail", "tail_tip", ease((1.25 - z) / .45))
    for leg, side in SIDE.items():
        front = leg[0] == "F"
        limb = is_in("Horse", "Hooves", "Fetlocks")
        mine = limb * ease((x * side - .03) / .10)
        mine = mine * (ease((y - .15) / .16) if front else ease((-.22 - y) / .16))
        # Below the belly, everything on this side belongs to the leg.
        mine = np.where(limb & (z < .88) & (x * side > 0) & ((y > 0) == front), 1.0, mine)
        body = "chest" if front else "hips"
        split(body, f"{leg}_upper", mine * ease(((1.32 if front else 1.44) - z) / .34))
        split(f"{leg}_upper", f"{leg}_mid", mine * ease(((1.10 if front else 1.10) - z) / .20))
        split(f"{leg}_mid", f"{leg}_shank", mine * ease(((.68 if front else .72) - z) / .15))
        split(f"{leg}_shank", f"{leg}_hoof",
              mine * np.maximum(ease((.24 - z) / .08), is_in("Hooves")))
    # The hem of the cloth gives way to the legs.
    hem = is_in("Cloth") * ease((1.22 - z) / .45) * .62
    for leg, side in SIDE.items():
        front = leg[0] == "F"
        there = ease((y - .12) / .25) if front else ease((-.28 - y) / .25)
        across = np.clip(.5 + x * side / .36, 0, 1)
        for body in ("chest", "hips"):
            w[f"{leg}_mid"] += (moved := w[body] * hem * there * across)
            w[f"{leg}_taken"] = w.get(f"{leg}_taken", 0) + moved
    taken = sum(w.pop(f"{leg}_taken") for leg in SIDE)
    trunk = w["chest"] + w["hips"]
    for body in ("chest", "hips"):
        w[body] *= 1 - np.divide(taken, trunk, out=np.zeros_like(taken), where=trunk > 0)

    # Along the neck, 0 at the shoulders and 1 behind the ears.
    up = ((y - .50) * .58 + (z - 1.55) * .57) / (.58**2 + .57**2)
    collar = is_in("Horse", "Mane") | (is_in("Barding") & (z > 1.50) & (y > .30))
    hangs = is_in("Mane") * .10  # It falls beside the neck, so it's further down.
    # The breast stays behind its cloth when the neck goes down.
    breast = np.where(is_in("Horse"), ease((z - 1.24) / .26), 1)
    split("chest", "neck", collar * breast * ease((up + hangs + .22) / .45) * ease((y - .28) / .30))
    split("neck", "crest", ease((up + hangs - .28) / .42))
    skull = np.where(is_in("Horse"), ease((up - .84) / .22) * (y > .86), ease((up - .86) / .3) * (y > .95))
    split("crest", "head", collar * skull)
    split("neck", "head", collar * skull)
    return w


def attach(rig, ob, part):
    bones.attach(rig, ob, part, weights)


def make_rig():
    return bones.make_rig(BONES)


# --- Posing ----------------------------------------------------------------

UPRIGHT, LEVEL = .105, 1.60  # How far the lance leans forward.


class Pose:
    """What they do at one moment. Angles in radians, distances in metres."""

    def __init__(self):
        self.root = [0.0, 0.0, 0.0]
        self.roll = 0.0  # Of both, over the horse's right side.
        self.hips = [0.0, 0.0, 0.0]
        self.pitch = self.lean = self.twist = 0.0
        self.bend = self.bow = 0.0  # Of the back: up and down, and sideways.
        self.neck = self.crest = self.head = 0.0  # Pitch,
        self.neck_yaw = self.head_yaw = self.head_roll = 0.0
        self.tail = self.tail_side = 0.0
        # Of each leg: how far forward of its home, height, and pitch of the hoof.
        self.feet = {leg: [0.0, 0.0, 0.0] for leg in HOME}
        # The rider.
        self.rise = 0.0  # Out of the saddle.
        self.waist = self.torso = self.helm = 0.0  # Pitch,
        self.waist_yaw = self.torso_yaw = self.helm_yaw = self.torso_roll = 0.0
        self.calves = 0.0
        self.hand = [0.0, 0.0, 0.0]  # From where it is at rest,
        self.shield = [0.0, 0.0, 0.0]  # and the other hand.
        self.aim, self.aside = UPRIGHT, 0.0  # Of the lance: forward, and to the right.
        self.turned = 0.0  # The lance in the hand: 1 has the pennon on the other side.
        self.pennon = self.pennon_side = 0.0
        self.cloak = self.cloak_side = 0.0


def turn_to(rest, wanted, base):
    """The least turn after `base` that points a bone some way."""
    now = base @ Vector(rest).normalized()
    return now.rotation_difference(wanted.normalized()).to_matrix() @ base


def place(at, turn, rest):
    return Matrix.Translation(at) @ turn.to_4x4() @ Matrix.Translation(-Vector(rest))


def solve_arm(b, side, shoulder, elbow, hand, target, pole):
    """Turns an arm so that its hand is at a target. The elbow goes towards the pole."""
    shoulder, elbow, hand = Vector(shoulder), Vector(elbow), Vector(hand)
    base = b["torso"].to_3x3()
    at = b["torso"] @ shoulder
    l1, l2 = (elbow - shoulder).length, (hand - elbow).length
    way = target - at
    far = min(max(way.length, .12), (l1 + l2) * .995)
    way.normalize()
    pole = Vector(pole) - way * way.dot(Vector(pole))
    along = (l1**2 + far**2 - l2**2) / (2 * far)
    bent = at + way * along + pole.normalized() * max(l1**2 - along**2, 0) ** .5
    b[side + "_arm"] = place(at, turn_to(elbow - shoulder, bent - at, base), shoulder)
    b[side + "_fore"] = place(bent, turn_to(hand - elbow, at + way * far - bent, base), elbow)
    return at + way * far


def matrices(pose):
    """Where each bone is, as a move from its rest position."""
    head = {name: Vector(b[1]) for name, b in BONES.items()}
    pivot = Vector((.30, 0, 0))
    root = (Matrix.Translation(pose.root) @ Matrix.Translation(pivot)
            @ Matrix.Rotation(pose.roll, 4, "Y") @ Matrix.Translation(-pivot))
    # Everything is solved upright, and then rolls with the root.
    b = {"hips": Matrix.Translation(pose.hips) @ about(head["hips"], pose.pitch, pose.twist,
                                                       pose.lean)}
    b["chest"] = b["hips"] @ about(head["chest"], pose.bend, pose.bow)
    b["neck"] = b["chest"] @ about(head["neck"], pose.neck, pose.neck_yaw)
    b["crest"] = b["neck"] @ about(head["crest"], pose.crest, pose.neck_yaw * .6)
    b["head"] = b["crest"] @ about(head["head"], pose.head, pose.head_yaw, pose.head_roll)
    b["tail"] = b["hips"] @ about(head["tail"], pose.tail, 0, pose.tail_side)
    b["tail_tip"] = b["tail"] @ about(head["tail_tip"], pose.tail * .6, 0, pose.tail_side)
    for leg, (forward, height, toe) in pose.feet.items():
        body = "chest" if leg[0] == "F" else "hips"
        names = [f"{leg}_{n}" for n in ("upper", "mid", "shank", "hoof")]
        at = b[body] @ head[names[0]]
        pitch = pose.pitch + (pose.bend if leg[0] == "F" else 0)
        turns = [*solve_leg(leg_points(leg), leg[0] == "F", (at.y, at.z), pitch,
                            (HOME[leg] + forward, FETLOCK + height)), toe]
        for i, (name, turn) in enumerate(zip(names, turns)):
            b[name] = (Matrix.Translation(at) @ Matrix.Rotation(turn, 4, "X")
                       @ Matrix.Translation(-head[name]))
            if i < 3:
                at = b[name] @ head[names[i + 1]]

    # The rider keeps upright when the horse pitches.
    b["waist"] = (b["hips"] @ Matrix.Translation((0, 0, pose.rise))
                  @ about(head["waist"], pose.waist - .55 * pose.pitch, pose.waist_yaw))
    b["torso"] = b["waist"] @ about(head["torso"], pose.torso, pose.torso_yaw, pose.torso_roll)
    b["helm"] = b["torso"] @ about(head["helm"], pose.helm, pose.helm_yaw)
    for side in "RL":  # The legs stay with the horse.
        thigh, calf = side + "_thigh", side + "_calf"
        b[thigh] = b["hips"] @ Matrix.Translation((0, 0, pose.rise * .4))
        b[calf] = b[thigh] @ about(head[calf], pose.calves)
    held = b["waist"] @ (Vector(HAND) + Vector(pose.hand))
    held = solve_arm(b, "R", SHOULDER, ELBOW, HAND, held, (.75, -.55, -.45))
    solve_arm(b, "L", L_SHOULDER, L_ELBOW, L_HAND,
              b["waist"] @ (Vector(L_HAND) + Vector(pose.shield)), (-.8, -.4, -.5))
    aim = Vector((np.sin(pose.aside) * np.sin(pose.aim), np.cos(pose.aside) * np.sin(pose.aim),
                  np.cos(pose.aim)))
    turn = (turn_to(LANCE, aim, Matrix.Identity(3))
            @ Matrix.Rotation(np.pi * pose.turned, 3, LANCE))
    b["lance"] = place(held + Vector((.012, .030, 0)), turn, GRIP)
    b["pennon"] = b["lance"] @ about(head["pennon"], pose.pennon, 0, 0) @ about(
        head["pennon"], 0, pose.pennon_side)
    b["pennon_tip"] = b["pennon"] @ about(head["pennon_tip"], pose.pennon * .8, -pose.pennon_side * 1.6)
    b["cloak"] = b["hips"] @ about(head["cloak"], -pose.cloak, pose.cloak_side)
    b["cloak_tip"] = b["cloak"] @ about(head["cloak_tip"], -pose.cloak * 1.2, pose.cloak_side)
    return {"root": root, **{name: root @ matrix for name, matrix in b.items()}}


# --- Clips -----------------------------------------------------------------

def couched(p, on=1.0):
    """The lance level under the arm, and the rider behind it."""
    p.aim += (LEVEL - UPRIGHT) * on
    p.aside += -.015 * on
    p.turned += on
    p.hand[0] -= .095 * on
    p.hand[1] -= .02 * on
    p.hand[2] += .10 * on
    p.waist -= .16 * on
    p.torso -= .14 * on
    p.helm += .18 * on
    p.torso_yaw += .12 * on
    p.shield[1] += .06 * on
    p.shield[2] += .06 * on


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    breath = wave(u * 2)
    p.hips = [.010 * wave(u), 0, -.018 + .007 * breath]
    p.lean, p.bend = .010 * wave(u), .012 * breath
    p.neck = -.04 + .035 * wave(u, .1) + .012 * breath
    p.crest, p.head = -.02 + .02 * wave(u * 2, .3), -.02 + .035 * wave(u, .35)
    p.neck_yaw, p.head_yaw = .06 * wave(u, .6), .05 * wave(u, .45)
    p.tail_side, p.tail = .16 * wave(u * 2, .1), .05 * wave(u)
    p.feet = {"FR": [.05, 0, 0], "FL": [-.05, 0, 0], "HR": [-.04, 0, 0], "HL": [.10, 0, 0]}
    p.torso, p.waist = .015 * breath, .008 * wave(u, .2)
    p.helm, p.helm_yaw = .02 * wave(u, .7), .16 * wave(u, .8)
    p.aim = UPRIGHT + .015 * wave(u, .3)
    p.pennon, p.pennon_side = .42 + .10 * wave(u * 2, .2), .20 * wave(u * 2)
    p.cloak, p.cloak_side = .02 * wave(u * 2, .1), .02 * wave(u)
    return p


def paw(t):  # 3.2 seconds. Starts and ends as the idle does.
    p = idle(0 if t in (0, 3.2) else t * 4 / 3.2)
    on = keys(t, (0, 0), (.5, 1), (2.5, 1), (3.2, 0))
    p.neck += -.30 * on
    p.crest += -.18 * on
    p.head += -.25 * on
    p.hips[1] -= .05 * on
    p.bend -= .03 * on
    scrape = np.clip((t - .55) / .72, 0, 2.5)
    if scrape < 2.5 and t > .55:
        s = scrape % 1.0
        away = keys(t, (.55, 0), (.75, 1), (2.15, 1), (2.35, 0))
        p.feet["FR"] = [.05 + away * keys(s, (0, -.05), (.35, .36), (.55, .34), (1, -.05)),
                        away * keys(s, (0, .05), (.25, .30), (.5, .02), (.85, .0), (1, .05)),
                        away * keys(s, (0, -.5), (.25, -1.0), (.5, .05), (1, -.5))]
    toss = keys(t, (1.8, 0), (2.05, 1), (2.45, -.4), (2.95, 0))
    p.neck += .22 * toss
    p.head += .40 * toss
    p.head_roll += .14 * keys(t, (1.9, 0), (2.1, 1), (2.6, 1), (2.95, 0)) * np.sin(t * 19)
    # The rider steadies the horse.
    p.waist += -.05 * on
    p.shield[1] += -.05 * on
    p.helm += -.12 * on
    return p


def ready(t):  # 2 seconds, a loop: an enemy is in reach.
    p, u = idle(0), t / 2
    p.hips = [.012 * wave(u), 0, -.045 + .012 * wave(u * 2)]
    p.neck, p.crest = .10 + .04 * wave(u), -.12
    p.head = -.12 + .05 * wave(u, .2)
    p.neck_yaw = .05 * wave(u, .4)
    p.tail, p.tail_side = -.25, .22 * wave(u, .1)
    p.feet = {"FR": [.10, 0, 0], "FL": [-.07, 0, 0], "HR": [-.08, 0, 0], "HL": [.12, 0, 0]}
    couched(p, .72)
    p.aim += .015 * wave(u, .3)
    p.shield[0] += .06
    p.shield[2] += .05
    p.pennon, p.pennon_side = .55 + .10 * wave(u), .20 * wave(u, .2)
    p.torso, p.helm_yaw = p.torso + .02 * wave(u), 0
    return p


def walk(u):
    p = Pose()
    p.hips = [.020 * wave(u, .1), 0, -.055 + .012 * wave(u * 2, .2)]
    p.lean, p.twist = .024 * wave(u, .1), .030 * wave(u, .3)
    p.bow, p.bend = -.04 * wave(u, .3), .010 * wave(u * 2)
    p.neck, p.head = -.06 + .05 * wave(u * 2, .1), -.04 - .04 * wave(u * 2, .05)
    p.neck_yaw = .03 * wave(u, .4)
    p.tail, p.tail_side = -.08, .14 * wave(u, .2)
    for leg, phase in [("HL", 0), ("FL", .25), ("HR", .5), ("FR", .75)]:
        p.feet[leg] = step(u, phase, .62, WALK, .14)
    p.waist, p.torso = .035 * wave(u * 2, .3), -.03 * wave(u * 2, .4)
    p.torso_roll, p.helm = -.03 * wave(u, .1), .02 * wave(u * 2, .5)
    p.calves = .04 * wave(u * 2, .2)
    p.aim = UPRIGHT + .03 * wave(u * 2, .3)
    p.pennon, p.pennon_side = .28 + .10 * wave(u * 2), .24 * wave(u, .1)
    p.cloak, p.cloak_side = .03 + .03 * wave(u * 2, .4), .04 * wave(u, .3)
    return p


def gallop(u):
    p = Pose()
    # Hind legs, forelegs, then all four in the air, gathered under the body.
    flight = .84
    beat = lambda late: np.cos(TAU * (u - late))
    p.hips = [0, .03 * wave(u, .3), -.085 + .080 * beat(flight)]
    p.pitch = .11 * beat(.16)
    p.bend = .12 * beat(.40) - .02
    p.twist, p.bow = .02 * wave(u, .2), -.03 * wave(u, .2)
    p.neck = -.34 - .15 * beat(.22)
    p.crest = -.10 - .05 * beat(.30)
    p.head = .40 + .08 * beat(.32)
    p.tail, p.tail_side = -.62 + .20 * wave(u, .1), .10 * wave(u, .3)
    for leg, phase, lift in [("HL", .0, .32), ("HR", .09, .32), ("FL", .38, .42),
                             ("FR", .49, .42)]:
        p.feet[leg] = step(u, phase, .19, GALLOP, lift)
        p.feet[leg][0] += .10 if leg[0] == "F" else .16
    couched(p)
    p.rise = .035 + .030 * beat(flight + .10)
    p.waist += -.06 + .05 * beat(.30)
    p.torso += .05 * beat(.40)
    p.helm += .04 - .05 * beat(.36)
    p.calves = -.10 + .06 * beat(.2)
    p.hand[2] += .015 * beat(flight + .15)
    p.aim += .025 * beat(.05)
    p.pennon = .95 + .14 * wave(u * 2)
    p.pennon_side = .24 * wave(u * 2, .3)
    p.cloak, p.cloak_side = .26 + .09 * beat(.05), .05 * wave(u, .2)
    return p


# When the blow lands.
REAR_HIT, THRUST_HIT = .74, .46


def thrust(t, high):  # 1.2 seconds: back, and home with the horse's weight behind it.
    p, h = ready(0), THRUST_HIT
    back = keys(t, (0, 0), (.24, 1), (h, 0), (1.2, 0))
    home = keys(t, (0, 0), (.24, 0), (h, 1), (.66, .90), (1.2, 0))
    p.hips = [0, -.10 * back + .24 * home, p.hips[2] - .05 * back - .02 * home]
    p.pitch = -.05 * back + .05 * home
    p.neck += .10 * back - .16 * home
    p.head += -.12 * back + .10 * home
    p.tail += -.30 * home
    a, b = p.feet["FR"][0], p.feet["FL"][0]
    p.feet["FR"] = [keys(t, (0, a), (.18, a), (h - .03, .42), (.72, .42), (1.05, a), (1.2, a)),
                    keys(t, (0, 0), (.18, 0), (.31, .17), (h - .03, 0), (.72, 0), (.90, .10),
                         (1.05, 0), (1.2, 0)),
                    keys(t, (0, 0), (.18, 0), (.30, -.8), (h - .03, 0), (.72, 0), (.88, -.6),
                         (1.05, 0), (1.2, 0))]
    p.feet["FL"] = [b, 0, 0]
    p.waist += .16 * back - .26 * home
    p.torso += .08 * back - .14 * home
    p.torso_yaw += -.32 * back + .38 * home
    p.helm += -.10 * back + .26 * home
    p.helm_yaw = .20 * back - .28 * home
    p.hand[1] += -.24 * back + .30 * home
    p.shield[1] += .05 * back - .10 * home
    if high:  # Over the shoulder, and down.
        up = keys(t, (0, 0), (.24, 1), (h, .75), (.70, .60), (1.2, 0))
        p.hand[2] += .36 * up
        p.hand[0] += .03 * up
        p.aim += .22 * back + .62 * home
    else:
        p.hand[2] += -.04 * home
        p.aim += .28 * back + .52 * home
    p.pennon += .35 * home - .3 * back
    p.cloak += .16 * home
    return p


def rear(t):  # 1.6 seconds: up on the hind legs, then down with everything.
    p, h = ready(0), REAR_HIT
    at = p.hips[2]
    p.hips = [0, keys(t, (0, 0), (.20, -.10), (.50, -.12), (h, .24), (.95, .22), (1.6, 0)),
              keys(t, (0, at), (.20, -.16), (.50, -.05), (h, -.13), (.90, -.10), (1.6, at))]
    p.pitch = keys(t, (0, 0), (.18, -.08), (.50, .72), (h, -.09), (.88, -.07), (1.6, 0))
    p.bend = keys(t, (0, 0), (.18, -.08), (.46, .16), (h, -.12), (.95, -.04), (1.6, 0))
    p.neck = keys(t, (0, p.neck), (.20, -.05), (.50, .06), (h, -.40), (.90, -.30), (1.6, p.neck))
    p.crest = keys(t, (0, p.crest), (.48, -.16), (h, -.20), (1.6, p.crest))
    p.head = keys(t, (0, p.head), (.25, .20), (.52, -.40), (h, .05), (1.6, p.head))
    p.tail = keys(t, (0, p.tail), (.5, -.6), (h, .1), (.95, -.35), (1.6, p.tail))
    for leg, up, late in [("FR", 1.10, 0), ("FL", .88, .05)]:
        x = p.feet[leg][0]
        p.feet[leg] = [
            keys(t, (0, x), (.16, x), (.48 + late, .10), (.60 + late, .50), (h, .44), (1.05, .40),
                 (1.6, x)),
            keys(t, (0, 0), (.16, 0), (.48 + late, up), (.60 + late, up * .72), (h, 0), (1.05, 0),
                 (1.32 + late, .10), (1.6, 0)),
            keys(t, (0, 0), (.16, -.2), (.45, -1.5), (.62, -.2), (h, 0), (1.05, 0), (1.3, -.6),
                 (1.6, 0))]
    up = keys(t, (0, 0), (.48, 1), (h, .30), (1.0, .2), (1.6, 0))
    home = keys(t, (0, 0), (.50, 0), (h, 1), (.96, .85), (1.6, 0))
    p.waist += -.20 * up - .22 * home
    p.torso += .14 * up - .20 * home
    p.torso_yaw += -.30 * up + .34 * home
    p.helm += -.12 * up + .24 * home
    p.rise = .05 * up
    p.hand[0] += .02 * up
    p.hand[1] += -.18 * up + .30 * home
    p.hand[2] += .34 * up
    p.aim += -.30 * up + .72 * home
    p.shield[1] += .10 * up
    p.pennon += .3 * home
    p.cloak += .20 * home - .10 * up
    return p


def lying(p, t, start, end, over=1.40):
    """Rolls onto the right side, with the legs going slack and the lance let go."""
    p.roll = keys(t, (start, 0), (end, over + .03), (end + .13, over - .05), (end + .28, over))
    gone = keys(t, (start, 0), (end, 1), (end + .3, 1))
    p.hips[0] -= .13 * gone  # On top of the rider's leg.
    p.neck_yaw += keys(t, (start, 0), (end, .10), (end + .10, -.12), (end + .30, -.04))
    p.head_yaw += keys(t, (start, 0), (end + .1, -.14), (end + .35, -.06))
    # The rider lands on a shoulder.
    p.torso_roll += keys(t, (start, 0), (end - .1, -.30), (end + .06, .12), (end + .3, .06))
    p.helm_yaw += .35 * gone
    p.helm += keys(t, (start, 0), (end, .25), (end + .2, -.15), (end + .4, -.10))
    p.hand[0] -= .34 * gone
    p.hand[1] += .20 * gone
    p.hand[2] += .02 * gone
    p.aside += .05 * gone
    p.shield[1] += .10 * gone
    p.shield[2] -= .10 * gone
    p.pennon += .2 * gone
    p.cloak_side += keys(t, (start, 0), (end, .10), (end + .3, 0))


def die(t):  # 2.2 seconds: a last cry, the forelegs give way, and over.
    p = idle(0)
    p.hips = [0, keys(t, (0, 0), (.25, -.08), (.75, .10), (2.2, .12)),
              keys(t, (0, -.02), (.25, .0), (.50, -.10), (.80, -.34), (1.25, -.36), (2.2, -.36))]
    p.pitch = keys(t, (0, 0), (.25, .12), (.72, -.36), (.95, -.22), (1.30, -.02), (2.2, 0))
    p.bend = keys(t, (0, 0), (.25, .10), (.70, -.08), (1.3, .04), (2.2, .02))
    p.neck = keys(t, (0, -.04), (.28, .24), (.72, .10), (.92, -.36), (1.35, -.30), (2.2, -.36))
    p.crest = keys(t, (0, 0), (.28, .12), (.85, -.16), (2.2, -.10))
    p.head = keys(t, (0, 0), (.28, .40), (.72, .10), (1.0, -.06), (2.2, .16))
    p.tail = keys(t, (0, 0), (.8, -.5), (2.2, -.15))
    for leg, x, late in [("FR", .05, 0), ("FL", -.05, .09)]:
        p.feet[leg] = [keys(t, (0, x), (.30 + late, x), (.70 + late, -.22), (1.15, -.10), (1.55, .22),
                            (2.2, .26)),
                       keys(t, (0, 0), (.30 + late, 0), (.70 + late, .05), (1.15, .14), (1.55, .06),
                            (2.2, .05)),
                       keys(t, (0, 0), (.30 + late, 0), (.70 + late, -1.5), (1.4, -.7), (2.2, -.6))]
    for leg, x, late in [("HR", -.04, 0), ("HL", .10, .07)]:
        p.feet[leg] = [keys(t, (0, x), (.70, x), (1.20 + late, .22), (1.60 + late, -.12), (2.2, -.08)),
                       keys(t, (0, 0), (.80, 0), (1.20 + late, .22), (1.60 + late, .08), (2.2, .08)),
                       keys(t, (0, 0), (.80, 0), (1.25, -.7), (2.2, -.5))]
    p.waist = keys(t, (0, 0), (.22, .16), (.72, -.22), (1.1, -.10), (2.2, -.06))
    p.torso = keys(t, (0, 0), (.20, .18), (.72, -.30), (1.1, -.12), (2.2, -.16))
    p.helm = keys(t, (0, 0), (.18, .30), (.72, -.30), (1.2, .05), (2.2, -.05))
    p.aim = keys(t, (0, UPRIGHT), (.30, -.10), (.80, .75), (1.35, 1.25), (2.2, 1.30))
    p.pennon = keys(t, (0, .42), (.8, .1), (1.4, .5), (2.2, .4))
    p.cloak = keys(t, (0, 0), (.3, -.05), (.75, .30), (1.3, .0), (2.2, 0))
    lying(p, t, .72, 1.28)
    return p


def tumble(t):  # 1.9 seconds: brought down at a gallop, ploughing the ground.
    p = gallop(.36)
    start = {leg: list(f) for leg, f in p.feet.items()}
    to = lambda now, *rest: keys(t, (0, now), *rest)
    p.root[1] = keys(t, (0, 0), (.30, 1.35), (.70, 2.45), (1.20, 2.95), (1.9, 3.0))
    p.hips = [0, to(p.hips[1], (.4, .05), (1.9, .05)),
              to(p.hips[2], (.24, -.10), (.46, -.32), (.80, -.35), (1.9, -.36))]
    p.pitch = to(p.pitch, (.26, -.46), (.44, -.40), (.80, -.04), (1.9, 0))
    p.bend = to(p.bend, (.26, -.12), (.8, .06), (1.9, .02))
    p.neck = to(p.neck, (.24, .14), (.42, .02), (.72, -.42), (1.9, -.36))
    p.crest = to(p.crest, (.30, .08), (.8, -.16), (1.9, -.10))
    p.head = to(p.head, (.24, .40), (.70, .05), (1.9, .16))
    p.tail = to(p.tail, (.4, -.9), (1.0, .0), (1.9, -.15))
    for leg, late in [("FR", 0), ("FL", .05), ("HR", .02), ("HL", .08)]:
        y, z, toe = start[leg]
        if leg[0] == "F":
            p.feet[leg] = [to(y, (.26 + late, -.34), (.7, -.30), (1.15, .24), (1.9, .26)),
                           to(z, (.26 + late, .05), (.7, .16), (1.15, .10), (1.9, .05)),
                           to(toe, (.26, -1.5), (1.1, -.7), (1.9, -.6))]
        else:
            p.feet[leg] = [to(y, (.30 + late, -.30), (.75 + late, .28), (1.2, -.14), (1.9, -.08)),
                           to(z, (.30 + late, .42), (.75 + late, .30), (1.2, .08), (1.9, .08)),
                           to(toe, (.3, -.9), (1.9, -.5))]
    p.twist = keys(t, (0, 0), (.45, -.10), (1.0, .02), (1.9, 0))
    p.rise = to(p.rise, (.30, .16), (.70, .02), (1.9, 0))
    p.waist = to(p.waist, (.30, -.55), (.80, -.20), (1.9, -.08))
    p.torso = to(p.torso, (.30, -.40), (.80, -.10), (1.9, -.16))
    p.helm = to(p.helm, (.30, -.25), (.8, .1), (1.9, -.05))
    p.aim = to(p.aim, (.30, 1.72), (.70, 1.40), (1.9, 1.35))
    p.pennon = to(p.pennon, (.5, 1.1), (1.2, .4), (1.9, .4))
    p.cloak = to(p.cloak, (.34, .45), (.85, .0), (1.9, 0))
    p.calves = to(p.calves, (.4, -.3), (1.0, 0), (1.9, 0))
    lying(p, t, .30, .86)
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "idle": (idle, 4.0),
    "paw": (paw, 3.2),
    "ready": (ready, 2.0),
    "walk": (walk, 1.0),
    "gallop": (gallop, 1.0),
    "rear": (rear, 1.6),
    "stab": (lambda t: thrust(t, True), 1.2),
    "thrust": (lambda t: thrust(t, False), 1.2),
    "die": (die, 2.2),
    "tumble": (tumble, 1.9),
}


def animate(rig):
    bones.animate(rig, CLIPS, matrices)
