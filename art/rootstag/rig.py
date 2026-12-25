"""The Rootstag's skeleton and animations, for any level of detail.

`attach` binds meshes to the skeleton by where their points are, so it works on the
high-detail model as well as on the game's. `animate` makes one action per clip.

The stag looks along +Y. A positive pitch lifts the nose, or swings a leg forward.
"""

import bpy
import numpy as np
from mathutils import Matrix, Vector

FPS = 30
# Metres covered in a cycle. The game plays these clips by distance, so that hooves
# don't slide: see STRIDE and WALK in crates/game/src/stag.rs.
GALLOP, WALK = 5.2, 1.3

SKULL_AT, SKULL_SIZE, SKULL_PITCH = np.array([0, 1.36, 2.03]), 1.30, np.radians(-38)
# How far each leg stands from its place in the high-detail model.
SHIFT = {"FR": .16, "FL": -.10, "HR": -.08, "HL": .18}
SIDE = {"FR": 1, "FL": -1, "HR": 1, "HL": -1}
FETLOCK = .18


def leg_points(leg):
    s, x = SHIFT[leg], SIDE[leg]
    if leg[0] == "F":
        return [(x * .27, .56, 1.36), (x * .27, .38, 1.03), (x * .245, .47 + .6 * s, .60),
                (x * .24, .42 + s, FETLOCK), (x * .24, .50 + s, 0)]
    return [(x * .22, -.62, 1.36), (x * .245, -.40, 1.00), (x * .215, -.93 + .6 * s, .66),
            (x * .215, -.82 + s, FETLOCK), (x * .215, -.73 + s, 0)]


# Name: parent, head, tail.
BONES = {
    "root": (None, (0, 0, 0), (0, .3, 0)),
    "hips": ("root", (0, -.62, 1.38), (0, -.1, 1.40)),
    "chest": ("hips", (0, -.05, 1.40), (0, .65, 1.48)),
    "neck": ("chest", (0, .66, 1.50), (0, .95, 1.78)),
    "crest": ("neck", (0, .95, 1.78), (0, 1.17, 2.12)),
    "head": ("crest", (0, 1.17, 2.12), (0, 1.62, 1.80)),
    "jaw": ("head", (0, 1.243, 2.094), (0, 1.55, 1.74)),
    "mane": ("neck", (0, .92, 1.66), (0, .94, 1.36)),
    "mane_tip": ("mane", (0, .94, 1.36), (0, .92, 1.00)),
    "tail": ("hips", (0, -1.0, 1.30), (0, -1.06, .95)),
}
for leg in SHIFT:
    p = leg_points(leg)
    names = [f"{leg}_{n}" for n in ("upper", "mid", "shank", "hoof")]
    for i, name in enumerate(names):
        BONES[name] = (names[i - 1] if i else "chest" if leg[0] == "F" else "hips", p[i], p[i + 1])


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# --- Weights ---------------------------------------------------------------

def pieces(count, tris):
    """Numbers the connected pieces, from 0."""
    label = np.arange(count)
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]]])
    while True:
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        new = label.copy()
        np.minimum.at(new, label[edges[:, 0]], low)
        np.minimum.at(new, label[edges[:, 1]], low)
        while (new[new] != new).any():
            new = new[new]
        new = new[label]
        if (new == label).all():
            return np.unique(label, return_inverse=True)[1]
        label = new


def weights(v, t, part):
    """How much each point follows each bone. `part` has the name of its object."""
    label = pieces(len(v), t)
    count = np.bincount(label)
    middle = np.stack([np.bincount(label, v[:, i]) / count for i in range(3)], 1)[label]
    low = np.full(len(count), np.inf)
    np.minimum.at(low, label, v[:, 2])
    high = np.full(len(count), -np.inf)
    np.maximum.at(high, label, v[:, 2])
    small = (high - low)[label] < .6
    is_in = lambda *names: np.isin(part, names)
    # Stiff things move in one piece: blades, teeth, ribs. Not the bones of the legs.
    stiff = is_in("Iron", "Bronze", "Ember", "Fungus") | (
        is_in("Bones", "Core") & small & (low[label] > .95))
    p = np.where(stiff[:, None], middle, v)
    x, y, z = p.T
    w = {name: np.zeros(len(v)) for name in BONES}
    w["hips"][:] = 1

    def split(parent, child, share):
        w[child] += w[parent] * share
        w[parent] *= 1 - share

    split("hips", "chest", ease((y + .30) / .55))
    split("hips", "tail", is_in("Lichen") * ease((-.92 - y) / .12) * ease((1.40 - z) / .2))
    for leg, side in SIDE.items():
        front = leg[0] == "F"
        limb = is_in("Roots", "Bones", "Hooves", "Core") & ~(stiff & (z > 1.0))
        mine = limb * ease((x * side - .06) / .10)
        mine = mine * (ease((y - .10) / .16) if front else ease((-.16 - y) / .16))
        # Below the belly, everything on this side belongs to the leg.
        mine = np.where(limb & (z < .95) & (x * side > .02) & ((y > 0) == front), 1.0, mine)
        body = "chest" if front else "hips"
        split(body, f"{leg}_upper", mine * ease((1.56 - z) / .38))
        split(f"{leg}_upper", f"{leg}_mid", mine * ease(((1.13 if front else 1.10) - z) / .20))
        split(f"{leg}_mid", f"{leg}_shank", mine * ease(((.68 if front else .74) - z) / .16))
        hoof = np.maximum(ease((.23 - z) / .07), is_in("Hooves"))
        split(f"{leg}_shank", f"{leg}_hoof", mine * hoof)

    # Along the neck, 0 at the shoulders and 1 at the skull.
    up = ((y - .66) * .51 + (z - 1.50) * .62) / (.51**2 + .62**2)
    split("chest", "neck", ease((up + .22) / .42) * ease((y - .45) / .30))
    split("neck", "crest", ease((up - .30) / .40))
    # Everything of the skull is stiff.
    q = (v - SKULL_AT) / SKULL_SIZE
    c, s = np.cos(-SKULL_PITCH), np.sin(-SKULL_PITCH)
    q = np.stack([q[:, 0], q[:, 1] * c - q[:, 2] * s, q[:, 1] * s + q[:, 2] * c], 1)
    of_piece = np.stack([np.bincount(label, q[:, i]) / count for i in range(3)], 1)[label]
    near = lambda a: (np.abs(a[:, 0]) < .16) & (a[:, 1] > -.26) & (a[:, 1] < .46) & (
        a[:, 2] > -.2) & (a[:, 2] < .22)
    skull = is_in("Antlers") | (is_in("Bones", "Ember") & near(of_piece))
    on_head = np.where(skull, 1.0, ease((up - .80) / .25) * (q[:, 1] > -.34) * (z > 1.8))
    hair = is_in("Lichen")
    on_head = np.where(hair, (y > 1.25) * 1.0, on_head)
    on_head = np.where(hair & (z > 2.3), 1.0, on_head)
    for name in BONES:
        if name != "head":
            split(name, "head", on_head)
    split("head", "jaw", (skull & is_in("Bones") & (of_piece[:, 2] < -.090)) * 1.0)
    # The mane hangs from the neck.
    hangs = hair & (y > .4) & (z < 1.95)
    for name in ("chest", "neck", "crest", "head"):
        split(name, "mane", hangs * ease((1.72 - z) / .35))
    split("mane", "mane_tip", ease((1.45 - z) / .40))
    return w


def attach(rig, ob, part):
    """Binds a mesh. `part` is the name of its high-detail object, for each point."""
    mesh = ob.data
    v = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", v)
    mesh.calc_loop_triangles()
    t = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", t)
    w = weights(v.reshape(-1, 3).astype(float), t.reshape(-1, 3), np.asarray(part))
    steps = 64  # Points with the same weight are added together, which is quick.
    for name, share in w.items():
        group = ob.vertex_groups.new(name=name)
        level = np.round(share * steps).astype(int)
        for n in np.unique(level[level > 0]):
            group.add(np.flatnonzero(level == n).tolist(), n / steps, "REPLACE")
    ob.parent = rig
    m = ob.modifiers.new("Rig", "ARMATURE")
    m.object = rig


def make_rig():
    data = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, head, tail) in BONES.items():
        b = data.edit_bones.new(name)
        b.head, b.tail, b.roll = head, tail, 0
        if parent:
            b.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in rig.pose.bones:
        b.rotation_mode = "QUATERNION"
    return rig


# --- Posing ----------------------------------------------------------------

def keys(t, *points):
    """A smooth curve through (time, value) points."""
    at = np.array([p[0] for p in points], float)
    to = np.array([p[1] for p in points], float)
    slope = np.gradient(to, at) if len(at) > 1 else np.zeros(1)
    for i in range(len(at)):  # Rest at the ends and at turning points: no overshoot.
        if i in (0, len(at) - 1) or (to[i] - to[i - 1]) * (to[i + 1] - to[i]) <= 0:
            slope[i] = 0
    t = np.clip(t, at[0], at[-1])
    i = int(np.clip(np.searchsorted(at, t, "right") - 1, 0, len(at) - 2))
    h = at[i + 1] - at[i]
    s = (t - at[i]) / h
    return float((2*s**3 - 3*s**2 + 1) * to[i] + (s**3 - 2*s**2 + s) * h * slope[i]
                 + (3*s**2 - 2*s**3) * to[i + 1] + (s**3 - s**2) * h * slope[i + 1])


HOME = {"FR": .44, "FL": .44, "HR": -.78, "HL": -.78}


class Pose:
    """What the body does at one moment. Angles in radians, distances in metres."""

    def __init__(self):
        self.root = [0.0, 0.0, 0.0]
        self.roll = 0.0  # Of the whole animal, over its right side.
        self.hips = [0.0, 0.0, 0.0]
        self.pitch = self.lean = self.twist = 0.0
        self.bend = self.bow = 0.0  # Of the back: up and down, and sideways.
        self.neck = self.crest = self.head = 0.0  # Pitch,
        self.neck_yaw = self.head_yaw = self.head_roll = 0.0
        self.jaw = self.mane = self.mane_side = self.tail = self.tail_side = 0.0
        # Of each leg: how far forward of its home, height, and pitch of the hoof.
        self.feet = {leg: [0.0, 0.0, 0.0] for leg in HOME}


def about(head, pitch=0.0, yaw=0.0, roll=0.0):
    """Turns about a point, around the sideways, upright and lengthwise axes."""
    turn = (Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "X")
            @ Matrix.Rotation(roll, 4, "Y"))
    return Matrix.Translation(head) @ turn @ Matrix.Translation(-Vector(head))


def angle(a, b):
    return np.arctan2(b[1] - a[1], b[0] - a[0])


def solve_leg(leg, socket, pitch, target):
    """World pitches of the upper, middle and shank bones that put the fetlock there."""
    rest = [np.array(p[1:]) for p in leg_points(leg)[:4]]
    l = [np.linalg.norm(b - a) for a, b in zip(rest, rest[1:])]
    r = [angle(a, b) for a, b in zip(rest, rest[1:])]
    front = leg[0] == "F"
    swing = np.arctan2(target[0] - socket[0], socket[1] - target[1])
    rest_swing = np.arctan2(rest[3][0] - rest[0][0], rest[0][1] - rest[3][1])
    wish = pitch * .5 + (swing - rest_swing) * (.55 if front else .60)
    tries = wish + np.linspace(-1.3, 1.3, 105)
    mid = np.array(socket) + l[0] * np.stack([np.cos(r[0] + tries), np.sin(r[0] + tries)], 1)
    far = np.linalg.norm(np.array(target) - mid, axis=1)
    longest, shortest = (l[1] + l[2]) * .992, abs(l[1] - l[2]) * 1.05 + .12
    miss = np.maximum(far - longest, 0) + np.maximum(shortest - far, 0)
    best = int(np.argmin(miss * 60 + (tries - wish) ** 2))
    mid, d = mid[best], np.clip(far[best], shortest, longest)
    along = angle(mid, target)
    inside = np.arccos(np.clip((l[1]**2 + d**2 - l[2]**2) / (2 * l[1] * d), -1, 1))
    # The knee of a front leg points forward, and the hock of a hind leg back.
    first = along + inside if front else along - inside
    knee = mid + l[1] * np.array([np.cos(first), np.sin(first)])
    second = angle(knee, target)
    return tries[best], first - r[1], second - r[2]


def matrices(pose):
    """Where each bone is, as a move from its rest position."""
    head = {name: Vector(b[1]) for name, b in BONES.items()}
    m = {}
    pivot = Vector((.30, 0, 0))
    m["root"] = (Matrix.Translation(pose.root) @ Matrix.Translation(pivot)
                 @ Matrix.Rotation(pose.roll, 4, "Y") @ Matrix.Translation(-pivot))
    # Legs are solved upright, and then roll with the root.
    b = {"hips": Matrix.Translation(pose.hips) @ about(head["hips"], pose.pitch, pose.twist,
                                                        pose.lean)}
    b["chest"] = b["hips"] @ about(head["chest"], pose.bend, pose.bow)
    b["neck"] = b["chest"] @ about(head["neck"], pose.neck, pose.neck_yaw)
    b["crest"] = b["neck"] @ about(head["crest"], pose.crest, pose.neck_yaw * .6)
    b["head"] = b["crest"] @ about(head["head"], pose.head, pose.head_yaw, pose.head_roll)
    b["jaw"] = b["head"] @ about(head["jaw"], -pose.jaw)
    b["mane"] = b["neck"] @ about(head["mane"], pose.mane, 0, pose.mane_side)
    b["mane_tip"] = b["mane"] @ about(head["mane_tip"], pose.mane * .7, 0, pose.mane_side)
    b["tail"] = b["hips"] @ about(head["tail"], pose.tail, 0, pose.tail_side)
    for leg, (forward, height, toe) in pose.feet.items():
        body = "chest" if leg[0] == "F" else "hips"
        names = [f"{leg}_{n}" for n in ("upper", "mid", "shank", "hoof")]
        at = b[body] @ head[names[0]]
        pitch = pose.pitch + (pose.bend if leg[0] == "F" else 0)
        turns = [*solve_leg(leg, (at.y, at.z), pitch,
                            (HOME[leg] + forward, FETLOCK + height)), toe]
        for i, (name, turn) in enumerate(zip(names, turns)):
            b[name] = (Matrix.Translation(at) @ Matrix.Rotation(turn, 4, "X")
                       @ Matrix.Translation(-head[name]))
            if i < 3:
                at = b[name] @ head[names[i + 1]]
    for name, matrix in b.items():
        m[name] = m["root"] @ matrix
    return m


def put(rig, pose, frame):
    moved = matrices(pose)
    for b in rig.pose.bones:
        rest = b.bone.matrix_local
        here = moved[b.name] @ rest
        if b.parent:
            up = b.parent.bone.matrix_local
            basis = (up.inverted() @ rest).inverted() @ (moved[b.parent.name] @ up).inverted() @ here
        else:
            basis = rest.inverted() @ here
        b.location, turn, _ = basis.decompose()
        if frame is not None and frame > 0 and turn.dot(b.rotation_quaternion) < 0:
            turn.negate()  # The short way round from the frame before.
        b.rotation_quaternion = turn
        if frame is not None:
            b.keyframe_insert("location", frame=frame)
            b.keyframe_insert("rotation_quaternion", frame=frame)


# --- Clips -----------------------------------------------------------------

def wave(t, phase=0.0):
    return np.sin(TAU * (t + phase))


TAU = 2 * np.pi


def step(p, phase, down, stride, lift):
    """A hoof in a cycle: on the ground it moves back as fast as the body goes forward."""
    q = (p - phase) % 1.0
    reach = stride * down
    if q < down:
        s = q / down
        roll = max(s - .75, 0) / .25  # The heel leaves first.
        return [reach * (.5 - s), .035 * roll, -.45 * roll]
    s = (q - down) / (1 - down)
    forward = reach * (ease(s * 1.04) - .5)
    up = lift * np.sin(np.pi * s ** .80) ** 1.2 + .035 * (1 - ease(s * 4))
    return [forward, up, -.45 * (1 - ease(s * 5)) - 1.15 * np.sin(np.pi * s ** .75) + .12 * s * s]


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    breath = wave(u * 2)
    p.hips = [.012 * wave(u), 0, -.02 + .008 * breath]
    p.lean = .012 * wave(u)
    p.bend = .016 * breath
    p.neck = -.05 + .035 * wave(u, .1) + .015 * breath
    p.crest, p.head = -.02 + .02 * wave(u * 2, .3), -.03 + .035 * wave(u, .35)
    p.neck_yaw, p.head_yaw = .07 * wave(u, .6), .05 * wave(u, .45)
    p.head_roll = .03 * wave(u, .2)
    p.jaw = .05 + .04 * breath
    p.mane, p.mane_side = .04 * wave(u * 2, .4), .05 * wave(u, .5)
    p.tail_side, p.tail = .16 * wave(u * 2, .1), .05 * wave(u)
    p.feet = {"FR": [.07, 0, 0], "FL": [-.06, 0, 0], "HR": [-.05, 0, 0], "HL": [.09, 0, 0]}
    return p


def paw(t):  # 3.2 seconds. Starts and ends as the idle does.
    p = idle(0 if t in (0, 3.2) else t * 4 / 3.2)
    on = keys(t, (0, 0), (.5, 1), (2.5, 1), (3.2, 0))
    p.neck += -.42 * on
    p.crest += -.20 * on
    p.head += -.10 * on
    p.hips[1] -= .06 * on
    p.bend -= .05 * on
    scrape = np.clip((t - .55) / .72, 0, 2.5)
    if scrape < 2.5 and t > .55:
        s = scrape % 1.0
        away = keys(t, (.55, 0), (.75, 1), (2.15, 1), (2.35, 0))
        p.feet["FR"] = [.07 + away * keys(s, (0, -.05), (.35, .36), (.55, .34), (1, -.05)),
                        away * keys(s, (0, .05), (.25, .30), (.5, .02), (.85, .0), (1, .05)),
                        away * keys(s, (0, -.5), (.25, -1.0), (.5, .05), (1, -.5))]
    shake = keys(t, (1.9, 0), (2.15, 1), (2.6, 1), (2.95, 0))
    p.head_roll += .22 * shake * np.sin(t * 21)
    p.head_yaw += .12 * shake * np.sin(t * 21 + 1)
    p.mane_side += .20 * shake * np.sin(t * 21 - 1)
    p.jaw += keys(t, (.3, 0), (.5, .22), (.9, .05), (1.9, .05), (2.1, .28), (2.7, 0))
    return p


def walk(u):
    p = Pose()
    p.hips = [.022 * wave(u, .1), 0, -.075 + .014 * wave(u * 2, .2)]
    p.lean, p.twist = .028 * wave(u, .1), .035 * wave(u, .3)
    p.bow, p.bend = -.05 * wave(u, .3), .012 * wave(u * 2)
    p.neck, p.head = -.12 + .045 * wave(u * 2, .1), -.02 - .035 * wave(u * 2, .05)
    p.neck_yaw = .03 * wave(u, .4)
    p.jaw = .05
    p.mane, p.mane_side = -.10 + .05 * wave(u * 2, .4), .08 * wave(u, .4)
    p.tail, p.tail_side = -.08, .14 * wave(u, .2)
    for leg, phase in [("HL", 0), ("FL", .25), ("HR", .5), ("FR", .75)]:
        p.feet[leg] = step(u, phase, .62, WALK, .15)
    return p


def gallop(u):
    p = Pose()
    # Hind legs, forelegs, then all four in the air, gathered under the body.
    flight = .84
    p.hips = [0, .03 * wave(u, .3), -.095 + .085 * np.cos(TAU * (u - flight))]
    p.pitch = .13 * np.cos(TAU * (u - .16))
    p.bend = .15 * np.cos(TAU * (u - .40)) - .03
    p.twist, p.bow = .02 * wave(u, .2), -.03 * wave(u, .2)
    p.neck = -.44 - .15 * np.cos(TAU * (u - .22))
    p.crest = -.12 - .05 * np.cos(TAU * (u - .30))
    p.head = .42 + .06 * np.cos(TAU * (u - .32))
    p.jaw = .16 + .08 * wave(u)
    p.mane, p.mane_side = -.50 + .12 * np.cos(TAU * (u - .1)), .06 * wave(u, .2)
    p.tail, p.tail_side = -.75 + .22 * wave(u, .1), .10 * wave(u, .3)
    for leg, phase, lift in [("HL", .0, .34), ("HR", .09, .34), ("FL", .38, .46),
                             ("FR", .49, .46)]:
        p.feet[leg] = step(u, phase, .19, GALLOP, lift)
        p.feet[leg][0] += .10 if leg[0] == "F" else .16
    return p


REAR_HIT, GORE_HIT = .72, .44  # When the blow lands.


def rear(t):  # 1.6 seconds: up on the hind legs, then down with everything.
    p, h = idle(0), REAR_HIT
    p.hips = [0, keys(t, (0, 0), (.20, -.10), (.50, -.12), (h, .26), (.95, .24), (1.6, 0)),
              keys(t, (0, -.02), (.20, -.16), (.50, -.05), (h, -.17), (.90, -.12), (1.6, -.02))]
    p.pitch = keys(t, (0, 0), (.18, -.10), (.50, .74), (h, -.13), (.88, -.10), (1.6, 0))
    p.bend = keys(t, (0, 0), (.18, -.10), (.46, .22), (h, -.16), (.95, -.05), (1.6, 0))
    p.neck = keys(t, (0, -.05), (.20, -.10), (.50, .10), (h, -.62), (.84, -.54), (1.02, -.30),
                  (1.6, -.05))
    p.crest = keys(t, (0, -.02), (.48, -.12), (h, -.30), (.86, -.22), (1.6, -.02))
    p.head = keys(t, (0, -.03), (.25, .25), (.52, -.45), (h, -.55), (.90, -.20), (1.6, -.03))
    p.jaw = keys(t, (0, .05), (.22, .12), (.42, .62), (.60, .55), (h, .10), (1.0, .22), (1.6, .05))
    p.head_roll = keys(t, (0, 0), (.45, .10), (h, -.05), (1.6, 0))
    p.mane = keys(t, (0, 0), (.30, -.40), (.56, .25), (h, .60), (.95, -.25), (1.25, .10), (1.6, 0))
    p.tail = keys(t, (0, 0), (.5, -.6), (h, .1), (.95, -.35), (1.6, 0))
    for leg, x, up, late in [("FR", .07, 1.16, 0), ("FL", -.06, .92, .05)]:
        p.feet[leg] = [
            keys(t, (0, x), (.16, x), (.48 + late, .10), (.60 + late, .52), (h, .46), (1.05, .42),
                 (1.6, x)),
            keys(t, (0, 0), (.16, 0), (.48 + late, up), (.60 + late, up * .72), (h, 0), (1.05, 0),
                 (1.32 + late, .10), (1.6, 0)),
            keys(t, (0, 0), (.16, -.2), (.45, -1.5), (.62, -.2), (h, 0), (1.05, 0), (1.3, -.6),
                 (1.6, 0))]
    return p


def gore(t, side):  # 1.3 seconds: under, and a hook up to one side.
    p, h = idle(0), GORE_HIT
    p.hips = [0, keys(t, (0, 0), (.20, -.16), (h, .30), (.60, .28), (1.3, 0)),
              keys(t, (0, -.02), (.22, -.15), (h, -.06), (.62, -.05), (1.3, -.02))]
    p.pitch = keys(t, (0, 0), (.22, -.10), (h + .04, .10), (.75, .03), (1.3, 0))
    p.bend = keys(t, (0, 0), (.22, -.12), (h + .04, .12), (1.3, 0))
    p.neck = keys(t, (0, -.05), (.24, -.74), (.34, -.62), (h + .08, .16), (.72, .04), (1.3, -.05))
    p.crest = keys(t, (0, -.02), (.24, -.30), (h + .06, .12), (1.3, -.02))
    p.head = keys(t, (0, -.03), (.24, -.52), (h, -.10), (.56, .26), (.85, .05), (1.3, -.03))
    p.neck_yaw = side * keys(t, (0, 0), (.24, -.22), (h + .06, .30), (.80, .16), (1.3, 0))
    p.head_yaw = side * keys(t, (0, 0), (.24, -.20), (h + .06, .28), (1.3, 0))
    p.head_roll = side * keys(t, (0, 0), (.24, -.20), (h + .08, .42), (.85, .12), (1.3, 0))
    p.bow = side * keys(t, (0, 0), (.24, -.08), (h + .05, .12), (1.3, 0))
    p.jaw = keys(t, (0, .05), (.24, .10), (h + .06, .42), (.85, .12), (1.3, .05))
    p.mane = keys(t, (0, 0), (.26, .45), (h + .05, -.45), (.80, .20), (1.3, 0))
    p.mane_side = side * keys(t, (0, 0), (.26, .15), (h + .08, -.35), (.85, .10), (1.3, 0))
    p.tail = keys(t, (0, 0), (h, -.5), (1.3, 0))
    lead, other = ("FR", "FL") if side > 0 else ("FL", "FR")
    a, b = p.feet[lead][0], p.feet[other][0]
    p.feet[lead] = [keys(t, (0, a), (.20, a), (h - .04, .46), (.80, .46), (1.12, a), (1.3, a)),
                    keys(t, (0, 0), (.20, 0), (.31, .16), (h - .04, 0), (.80, 0), (.96, .10),
                         (1.12, 0), (1.3, 0)),
                    keys(t, (0, 0), (.20, 0), (.30, -.8), (h - .04, 0), (.80, 0), (.95, -.6),
                         (1.12, 0), (1.3, 0))]
    p.feet[other] = [b, 0, 0]
    return p


def lying(p, t, start, end, over=1.47):
    """Rolls onto the right side, with the legs going slack."""
    p.roll = keys(t, (start, 0), (end, over + .03), (end + .13, over - .05), (end + .28, over))
    # The antlers keep the head from lying flat.
    p.neck_yaw += keys(t, (start, 0), (end, .10), (end + .10, .24), (end + .30, .16))
    p.head_roll += keys(t, (start, 0), (end, -.35), (end + .30, -.62))
    p.head_yaw += keys(t, (start, 0), (end + .1, .22), (end + .35, .12))
    p.mane_side += keys(t, (start, 0), (end, -.5), (end + .3, -.2))


def die(t):  # 2.2 seconds: a last cry, the forelegs give way, and over.
    p = idle(0)
    p.hips = [0, keys(t, (0, 0), (.25, -.08), (.75, .10), (2.2, .12)),
              keys(t, (0, -.02), (.25, .0), (.50, -.10), (.80, -.36), (1.25, -.40), (2.2, -.40))]
    p.pitch = keys(t, (0, 0), (.25, .12), (.72, -.40), (.95, -.24), (1.30, -.02), (2.2, 0))
    p.bend = keys(t, (0, 0), (.25, .12), (.70, -.10), (1.3, .04), (2.2, .02))
    p.neck = keys(t, (0, -.05), (.28, .30), (.72, .12), (.92, -.40), (1.35, -.30), (2.2, -.34))
    p.crest = keys(t, (0, 0), (.28, .16), (.85, -.20), (2.2, -.12))
    p.head = keys(t, (0, 0), (.28, .42), (.72, .10), (1.0, -.10), (2.2, .10))
    p.jaw = keys(t, (0, .05), (.26, .65), (.60, .50), (1.0, .15), (1.45, .34), (2.2, .30))
    p.mane = keys(t, (0, 0), (.30, -.35), (.80, .35), (1.2, -.1), (2.2, 0))
    p.tail = keys(t, (0, 0), (.8, -.5), (2.2, -.15))
    for leg, x, late in [("FR", .07, 0), ("FL", -.06, .09)]:
        p.feet[leg] = [keys(t, (0, x), (.30 + late, x), (.70 + late, -.22), (1.15, -.10), (1.55, .22),
                            (2.2, .26)),
                       keys(t, (0, 0), (.30 + late, 0), (.70 + late, .05), (1.15, .14), (1.55, .06),
                            (2.2, .05)),
                       keys(t, (0, 0), (.30 + late, 0), (.70 + late, -1.5), (1.4, -.7), (2.2, -.6))]
    for leg, x, late in [("HR", -.05, 0), ("HL", .09, .07)]:
        p.feet[leg] = [keys(t, (0, x), (.70, x), (1.20 + late, .22), (1.60 + late, -.12), (2.2, -.08)),
                       keys(t, (0, 0), (.80, 0), (1.20 + late, .22), (1.60 + late, .08), (2.2, .08)),
                       keys(t, (0, 0), (.80, 0), (1.25, -.7), (2.2, -.5))]
    lying(p, t, .72, 1.28)
    return p


def tumble(t):  # 1.9 seconds: brought down at a gallop, ploughing the ground.
    p = gallop(.36)
    start = {leg: list(f) for leg, f in p.feet.items()}
    to = lambda now, *rest: keys(t, (0, now), *rest)
    p.root[1] = keys(t, (0, 0), (.30, 1.35), (.70, 2.45), (1.20, 2.95), (1.9, 3.0))
    p.hips = [0, to(p.hips[1], (.4, .05), (1.9, .05)),
              to(p.hips[2], (.24, -.10), (.46, -.34), (.80, -.38), (1.9, -.40))]
    p.pitch = to(p.pitch, (.26, -.50), (.44, -.42), (.80, -.04), (1.9, 0))
    p.bend = to(p.bend, (.26, -.16), (.8, .08), (1.9, .02))
    p.neck = to(p.neck, (.24, .16), (.42, .02), (.72, -.45), (1.9, -.34))
    p.crest = to(p.crest, (.30, .10), (.8, -.2), (1.9, -.12))
    p.head = to(p.head, (.24, .40), (.70, .0), (1.9, .10))
    p.jaw = to(p.jaw, (.16, .60), (.6, .2), (1.0, .38), (1.9, .30))
    p.mane = to(p.mane, (.36, .55), (.9, -.2), (1.9, 0))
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
    lying(p, t, .30, .86)
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "idle": (idle, 4.0),
    "paw": (paw, 3.2),
    "walk": (walk, 1.0),
    "gallop": (gallop, 1.0),
    "rear": (rear, 1.6),
    "gore_left": (lambda t: gore(t, -1), 1.3),
    "gore_right": (lambda t: gore(t, 1), 1.3),
    "die": (die, 2.2),
    "tumble": (tumble, 1.9),
}


def animate(rig):
    bpy.context.scene.render.fps = FPS
    rig.animation_data_create()
    for name, (pose, seconds) in CLIPS.items():
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        rig.animation_data.action = action
        for frame in range(round(seconds * FPS) + 1):
            put(rig, pose(frame / FPS), frame)
