"""Skeletons for four-legged animals: binding meshes to them, and posing them.

Animals look along +Y. A positive pitch lifts the nose, or swings a leg forward.
"""

import bpy
import numpy as np
from mathutils import Matrix, Vector

FPS = 30
TAU = 2 * np.pi


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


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


def attach(rig, ob, part, weights):
    """Binds a mesh. `part` is the name of its high-detail object, for each point.
    `weights` tells how much each point follows each bone."""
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


def make_rig(bones):
    """`bones` has the parent, head and tail of each, by name."""
    data = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (parent, head, tail) in bones.items():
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


def about(head, pitch=0.0, yaw=0.0, roll=0.0):
    """Turns about a point, around the sideways, upright and lengthwise axes."""
    turn = (Matrix.Rotation(yaw, 4, "Z") @ Matrix.Rotation(pitch, 4, "X")
            @ Matrix.Rotation(roll, 4, "Y"))
    return Matrix.Translation(head) @ turn @ Matrix.Translation(-Vector(head))


def angle(a, b):
    return np.arctan2(b[1] - a[1], b[0] - a[0])


def solve_leg(points, front, socket, pitch, target):
    """World pitches of the upper, middle and shank bones that put the fetlock there.
    `points` are the joints at rest."""
    rest = [np.array(p[1:]) for p in points[:4]]
    l = [np.linalg.norm(b - a) for a, b in zip(rest, rest[1:])]
    r = [angle(a, b) for a, b in zip(rest, rest[1:])]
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


def put(rig, moved, frame):
    """Sets every bone. `moved` has where each is, as a move from its rest position."""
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


def wave(t, phase=0.0):
    return np.sin(TAU * (t + phase))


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


def animate(rig, clips, matrices):
    """Makes an action of each clip: a pose at a time, and seconds."""
    bpy.context.scene.render.fps = FPS
    rig.animation_data_create()
    for name, (pose, seconds) in clips.items():
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        rig.animation_data.action = action
        for frame in range(round(seconds * FPS) + 1):
            put(rig, matrices(pose(frame / FPS)), frame)


def curve(t, *points):
    """A smooth way through (time, vector) points."""
    return np.array([keys(t, *((when, p[i]) for when, p in points)) for i in range(len(points[0][1]))])


def gait(u, stride, down, front, lift, heel, toe):
    """One foot in a cycle that starts when it lands: how far ahead, how high, and its pitch. It is on the
    ground for a share `down` of the cycle, and goes back then as fast as he goes forward."""
    u = u % 1
    if u < down:
        k = u / down
        return front - stride * u, 0., keys(k, (0, toe), (.18, 0), (.55, 0), (1, -heel))
    k = (u - down) / (1 - down)
    back = front - stride * down
    y = back + (front - back) * keys(k, (0, 0), (.12, -.01), (.80, 1.03), (1, 1))
    return y, lift * np.sin(np.pi * np.clip(k, 0, 1)) ** 1.2, keys(k, (0, -heel), (.25, -heel * 1.25), (.72, toe * .8), (1, toe))
