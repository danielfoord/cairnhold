"""The Marshal's skeleton: MPFB's `game_engine` one, with bones for cloak, tabard and horn. Poses are
given as turns of each bone from its rest, in the world, and hands and feet are put where they should be."""

import bpy
import numpy as np
from mathutils import Matrix

from kit import unit
from tools import mine, points, ramp

UP = np.array([0., 0, 1])
LANES = {"l": -.62, "m": 0., "r": .62}  # Where the three chains of the cloak are, from side to side.
LEVELS = .10, .42, .72  # And where each bone of a chain has its weight, from the top to the hem.
FINGERS = "index", "middle", "ring", "pinky"


def palm(bones, side):
    """The middle of what a hand grips, and how that lies: the edge points where the fingers do, and the
    blade to the side of the thumb. Then the way out of the back of the hand."""
    hand, mid = bones["hand_" + side][1], bones["middle_01_" + side][1]
    index, pinky = bones["index_01_" + side][1], bones["pinky_01_" + side][1]
    along = unit(mid - hand)
    way = unit(index - pinky)
    way = unit(way - along * (way @ along))
    flat = np.cross(along, way)
    flat = flat * np.sign(flat @ [.62 if side == "r" else -.62, 0, .80])
    return hand + (mid - hand) * .86 - flat * .0330, np.stack([along, np.cross(way, along), way], 1), flat


def extra(bones, cloak):
    """Adds the bones that a body doesn't have."""
    p = points(cloak.data)
    read = lambda name: np.array([a.value for a in cloak.data.attributes[name].data])
    fall, aside = read("fall"), read("aside")
    at = lambda v, u: p[((fall - v) ** 2 + (aside - u) ** 2).argmin()]
    for lane, u in LANES.items():
        above = "spine_03"
        for i, (v0, v1) in enumerate(((.05, .30), (.30, .60), (.60, 1.))):
            name = f"cloak_{lane}_{i + 1}"
            bones[name] = (above, at(v0, u), at(v1, u))
            above = name
    pelvis = bones["pelvis"][1]
    for lane, y in (("f", .17), ("b", -.17)):
        top = np.array([0, pelvis[1] + y, pelvis[2] + .06])
        bones[f"tabard_{lane}_1"] = ("pelvis", top, top - UP * .25)
        bones[f"tabard_{lane}_2"] = (f"tabard_{lane}_1", top - UP * .25, top - UP * .50)
    bones["horn"] = ("spine_03", np.array([0, -.16, 1.42]), np.array([0, -.30, 1.42]))
    return bones


def _group(ob, weights):
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    for name, w in weights.items():
        g = ob.vertex_groups.new(name=name)
        for i in np.flatnonzero(w > .004):
            g.add([int(i)], float(w[i]), "REPLACE")


def hang(high):
    """How cloak, tabard and mail go with their bones."""
    read = lambda ob, name: np.array([a.value for a in ob.data.attributes[name].data])
    ob = bpy.data.objects["Marshal_Cloak"]
    fall, aside = read(ob, "fall"), read(ob, "aside")
    down = np.stack([1 - ramp(fall, .02, LEVELS[0]), ramp(fall, .02, LEVELS[0]) * (1 - ramp(fall, *LEVELS[:2])), ramp(fall, *LEVELS[:2]) * (1 - ramp(fall, *LEVELS[1:])), ramp(fall, *LEVELS[1:])])
    u = np.clip(aside / .62, -1, 1)
    across = {"l": np.clip(-u, 0, 1), "m": 1 - np.abs(u), "r": np.clip(u, 0, 1)}
    _group(ob, {"spine_03": down[0], **{f"cloak_{k}_{i + 1}": down[i + 1] * w for k, w in across.items() for i in range(3)}})
    for name, lane in (("Front", "f"), ("Back", "b")):
        ob = bpy.data.objects["Marshal_Tabard_" + name]
        fall = read(ob, "fall")
        low = ramp(fall, .30, .70)
        top = 1 - ramp(fall, 0, .12)
        _group(ob, {"pelvis": top, f"tabard_{lane}_1": (1 - top) * (1 - low), f"tabard_{lane}_2": low * (1 - top)})
    ob = bpy.data.objects["Marshal_Mail_Skirt"]
    fall, x = read(ob, "fall"), points(ob.data)[:, 0]
    legs = .62 * ramp(fall, .10, 1.)
    right = ramp(x, -.21, .21)
    _group(ob, {"pelvis": 1 - legs, "thigh_r": legs * right, "thigh_l": legs * (1 - right)})


def make(bones, name="Marshal_Rig"):
    data = mine(bpy.data.armatures.new(name))
    rig = mine(bpy.data.objects.new(name, data))
    bpy.data.collections["RIG"].objects.link(rig)
    with bpy.context.temp_override(object=rig, active_object=rig, selected_objects=[rig]):
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for name, (parent, head, tail) in bones.items():
            b = data.edit_bones.new(name)
            b.head, b.tail, b.roll = head, tail, 0
        for name, (parent, *_) in bones.items():
            if parent:
                data.edit_bones[name].parent = data.edit_bones[parent]
        bpy.ops.object.mode_set(mode="OBJECT")
    for b in rig.pose.bones:
        b.rotation_mode = "QUATERNION"
    data.display_type, rig.show_in_front = "STICK", True
    return rig


def attach(rig, objects):
    """Live Armature modifiers, before those that add detail. Hair goes with the bone of the head."""
    for ob in objects:
        ob.parent = rig
        if ob.type == "MESH":
            m = ob.modifiers.new("Armature", "ARMATURE")
            m.object = rig
            ob.modifiers.move(len(ob.modifiers) - 1, 0)
        else:
            head = rig.data.bones["head"]
            ob.parent_type, ob.parent_bone = "BONE", "head"
            ob.matrix_parent_inverse = (head.matrix_local @ Matrix.Translation((0, head.length, 0))).inverted()


# --- Poses -----------------------------------------------------------------------------------

def spin(axis, degrees):
    x, y, z = unit(np.asarray(axis, float))
    a = np.radians(degrees)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def tilt(pitch=0., yaw=0., roll=0.):
    """In degrees. Positive: leans back, turns to his left, and leans to his right."""
    return spin([0, 0, 1], yaw) @ spin([1, 0, 0], pitch) @ spin([0, 1, 0], roll)


class Stance:
    """One pose. Bones that nothing is said about go with the one they hang on."""

    def __init__(self, bones):
        self.b = bones
        self.turn, self.place, self.shift = {}, {}, np.zeros(3)

    def rot(self, name):
        if name in self.turn:
            return self.turn[name]
        up = self.b[name][0]
        return self.rot(up) if up else np.eye(3)

    def head(self, name):
        up = self.b[name][0]
        own = self.b[name][1]
        if name in self.place:
            return self.place[name]
        if name == "pelvis":
            return own + self.shift
        return self.head(up) + self.rot(up) @ (own - self.b[up][1]) if up else own

    def bend(self, name, pitch=0., yaw=0., roll=0., axis=None):
        """A turn in addition to that of the bone above."""
        more = spin(axis, pitch) if axis is not None else tilt(pitch, yaw, roll)
        self.turn[name] = self.rot(self.b[name][0]) @ more if self.b[name][0] else more

    def _limb(self, upper, lower, end, target, pole):
        """Turns two bones so that the next one starts at the target. The joint goes towards `pole`."""
        a0, b0, c0 = (self.b[n][1] for n in (upper, lower, end))
        la, lb = np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0)
        s = self.head(upper)
        d = target - s
        far = np.clip(np.linalg.norm(d), abs(la - lb) * 1.05 + .02, (la + lb) * .9985)
        d = unit(d)
        side = unit(pole - d * (np.asarray(pole) @ d))
        p = (la ** 2 - lb ** 2 + far ** 2) / (2 * far)
        h = np.sqrt(max(la ** 2 - p ** 2, 0))
        u, f = unit(d * p + side * h), unit(d * (far - p) - side * h)
        hinge = unit(np.cross(side, d))
        u0, f0 = unit(b0 - a0), unit(c0 - b0)
        hinge0 = unit(np.cross(u0, f0))
        frame = lambda x, z: np.stack([x, np.cross(z, x), z], 1)
        self.turn[upper] = frame(u, hinge) @ frame(u0, hinge0).T
        self.turn[lower] = frame(f, hinge) @ frame(f0, hinge0).T

    def arm(self, side, target, pole):
        self._limb("upperarm_" + side, "lowerarm_" + side, "hand_" + side, np.asarray(target, float), np.asarray(pole, float))

    def leg(self, side, ankle, pole=(0, 1, 0), foot=None):
        self._limb("thigh_" + side, "calf_" + side, "foot_" + side, np.asarray(ankle, float), np.asarray(pole, float))
        self.turn["foot_" + side] = np.eye(3) if foot is None else foot

    def hold(self, side, grip, blade, edge, pole):
        """Puts a hand round something: where its middle is, where the blade points, and the edge."""
        at, rest, _ = palm(self.b, side)
        blade = unit(np.asarray(blade, float))
        edge = unit(np.asarray(edge, float) - blade * (np.asarray(edge, float) @ blade))
        turn = np.stack([edge, np.cross(blade, edge), blade], 1) @ rest.T
        self.arm(side, np.asarray(grip, float) - turn @ (at - self.b["hand_" + side][1]), pole)
        self.turn["hand_" + side] = turn
        self.fist(side)

    def fist(self, side, much=1.):
        _, rest, flat = palm(self.b, side)
        along = rest[:, 0]
        axis = np.cross(along, -flat)
        for i, name in enumerate(FINGERS):
            for k, a in enumerate((58 + 3 * i, 82, 42)):
                self.bend(f"{name}_0{k + 1}_{side}", a * much, axis=axis)
        for k, (a, c) in enumerate(((34, 12), (22, 20), (10, 30))):
            n = f"thumb_0{k + 1}_{side}"
            self.turn[n] = self.rot(self.b[n][0]) @ spin(along, -a * much * (1 if side == "r" else -1)) @ spin(axis, c * much)

    def foot(self, side, x, y, lift=0., yaw=0., pitch=0., pole=None):
        """Puts a foot down: where its ankle would be if it were flat, how high, and where the toes point.
        With a negative pitch he stands on the ball of it, and with a positive one on the heel."""
        flat = tilt(0, yaw)
        ankle, ball = self.b["foot_" + side][1], self.b["ball_" + side][1]
        at = np.array([x, y, ankle[2] + lift])
        turn = flat @ spin([1, 0, 0], pitch)
        if pitch < 0:
            at = at + flat @ (ball - ankle) - turn @ (ball - ankle)
        else:
            heel = np.array([0, -.05, -ankle[2]])
            at = at + flat @ heel - turn @ heel
        self.leg(side, at, flat @ [0, 1., 0] if pole is None else pole, turn)
        if pitch < 0 and lift < .03:
            self.turn["ball_" + side] = flat @ spin([1, 0, 0], pitch * .15)

    def moved(self):
        """For each bone, the move from its rest position, as a matrix."""
        out = {}
        for name, (_, head, _) in self.b.items():
            r, t = self.rot(name), self.head(name)
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = r, t - r @ head
            out[name] = Matrix(m.tolist())
        return out


def mixed(a, b, share):
    """A turn between two others."""
    a, b = (Matrix(x.tolist()).to_quaternion() for x in (a, b))
    return np.array(a.slerp(b, float(np.clip(share, 0, 1))).to_matrix())


FLOOR = .07  # How near the ground cloth gets.


def laid(own, rise, ahead, roll=0.):
    """Turns a piece of the cloak so that it ends higher or lower by so much, towards `ahead`, with its
    outside up."""
    long = np.linalg.norm(own)
    rise = np.clip(rise / long, -.995, .995)
    way = ahead * np.sqrt(1 - rise ** 2) + [0, 0, rise]
    right = np.cross([0, 0, 1.], ahead)
    frame = lambda x, z: np.stack([x, np.cross(z, x), z], 1)
    return spin(way, roll) @ frame(right, way) @ frame(np.array([1., 0, 0]), unit(own * [0, 1, 1])).T


def drape(s, back=0., sway=0., wave=0., lie=0.):
    """Cloak and tabard hang straight down however he leans, and swing by some degrees. `lie` is 1 when
    he's on the ground, and they lie on him."""
    turn = lambda name: -np.degrees(np.arctan2(*(s.rot(name) @ [0, 1, 0])[:2])) * (1 - lie)
    yaw, hips = turn("spine_03"), turn("pelvis")
    ahead = lambda name, k: (s.head(f"{name}_{k}") - s.head("pelvis") - s.b[f"{name}_{k}"][1] + s.b["pelvis"][1]) @ s.rot("pelvis")[:, 1]
    behind = {k: max(-ahead("foot", k), -ahead("calf", k) * 1.6, 0) for k in "lr"}
    behind["m"] = max(behind.values()) * .6  # How far back a leg is: it pushes the cloak.
    flat = lambda way: unit(np.array([way[0], way[1], 0]))
    for lane, u in LANES.items():
        for i in range(3):
            name = f"cloak_{lane}_{i + 1}"
            hang = tilt(-back * (.6 + .4 * i) - 62 * min(behind[lane], .7) - wave * np.sin(1.9 * i + 2.2 * u), yaw, sway * (.5 + .5 * i))
            own, top = s.b[name][2] - s.b[name][1], s.head(name)[2]
            s.turn[name] = hang if top + (hang @ own)[2] > FLOOR else laid(own, FLOOR - top, flat(hang @ [0, -1, 0]))
            if lie > 0:  # Over his back and legs, and down beside them.
                end = ((.48, .45, .31) if lane == "m" else (.45, .36, .19))[i]
                on_him = laid(own, end - top, flat(s.rot("spine_03") @ [u * .55, 0, -1]), {"l": -12, "m": 0, "r": 12}[lane])
                s.turn[name] = mixed(s.turn[name], on_him, lie)
    swing = []  # How far each thigh swings forward: it pushes the tabard.
    for side in "lr":
        way = s.head("calf_" + side) - s.head("thigh_" + side)
        swing.append(np.degrees(np.arctan2(way @ s.rot("pelvis") @ [0, 1, 0], -way @ s.rot("pelvis") @ [0, 0, 1])))
    for lane, much in (("f", max(*swing, 0)), ("b", min(*swing, 0) * .5)):
        for i, share in enumerate((.85, .55)):
            s.turn[f"tabard_{lane}_{i + 1}"] = mixed(tilt(much * share - back * .4, hips, sway * .6), s.rot("pelvis"), lie)


def put(rig, stance):
    """Sets every bone of an armature to a pose."""
    moved = stance.moved() if stance else {b.name: Matrix() for b in rig.pose.bones}
    for b in rig.pose.bones:
        rest = b.bone.matrix_local
        if b.parent:
            up = b.parent.bone.matrix_local
            b.matrix_basis = (up.inverted() @ rest).inverted() @ (moved[b.parent.name] @ up).inverted() @ moved[b.name] @ rest
        else:
            b.matrix_basis = rest.inverted() @ moved[b.name] @ rest
