"""Derives the game's Mossbound from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb [WORK_FOLDER]

A work folder gets a .blend of the result, the shapes and the raw bakes. Those take
minutes, so while they are there they are used again: delete *.npz after changing the
high-detail model or the shapes.

Each part is made and baked in the place where its look stands, and then put on the
skeleton's rest pose, which is that of the first look. Limbs, trunk and weapons are the
same for all looks, and so is their place in the textures. The file holds a near and a
far mesh for each look and set of gear, on one skeleton with its animations: see rig.py.
"""

import heapq
import json
import os
import struct
import sys
import time

import bpy
import numpy as np
import openvdb
from mathutils import Matrix

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig as rigging  # noqa: E402
from bake import apply, arrays, object_of, output, saved, setup_cycles  # noqa: E402
from bones import TAU, pieces  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
SIZE, FAR_SIZE = 2048, 512
scene = bpy.context.scene
begun = time.time()
LOOKS = [c.name for c in scene.collection.children]
FIRST = LOOKS[0]


def limb(name, side, near, far, fine=1.):
    """A bone with the roots along it and the moss on them."""
    whole = name + side
    return (whole, [(f"{whole} {name}Roots{side}", .0020), (f"Moss{whole}", .0060)], .0050, near, far, fine, .004, .012, "")


# For each part: its joint, what it is made of and how much thicker to make that so that
# gaps close up, the voxel size to fuse it with, triangles near and far, how fine its
# texture is, how much thicker it is in the game near and far, and what else is baked onto it.
SHARED = {
    **{f"{name}{side}": limb(name, side, near, far) for side in ("Right", "Left")
       for name, near, far in (("Thigh", 84, 20), ("Shin", 84, 20), ("UpperArm", 76, 18), ("Forearm", 72, 18))},
    **{f"Foot{side}": (f"Foot{side}", [(f"Foot{side} FootRoots{side}", .0015), (f"MossFoot{side}", .0060)], .0045, 92, 22, 1., .002, .006, f"DirtFoot{side}")
       for side in ("Right", "Left")},
    "HandRight": ("HandRight", [("HandRight HandRootsRight", .0010)], .0035, 120, 18, 1.2, .002, .006, ""),
    "HandLeft": ("HandLeft", [("HandLeft HandRootsLeft", .0010)], .0032, 180, 40, 1.2, .002, .006, ""),
    "Pelvis": ("Hips", [("Pelvis HipRoots Belt", .0030)], .0060, 130, 26, 1., .0, .004, ""),
    "Belly": ("Hips", [("Belly", .0030)], .0060, 64, 18, .9, .0, .006, ""),
    "Torso": ("Chest", [("Ribcage Spine Collar", .0080), ("GraveEarth", .002)], .0060, 250, 60, 1., .0, .004, "ChestRoots Beads BeadString Pin"),
    "Neck": ("Chest", [("Neck", .0060)], .0060, 48, 10, .8, .0, .002, "Spine"),
    "Handle": ("Weapon", [("Handle HandleCord", .0010)], .0040, 56, 12, 1., .002, .006, ""),
    "Cleaver": ("Weapon", [("Cleaver CleaverCord CleaverRoots", .0012)], .0040, 100, 26, 1.1, .001, .004, ""),
    "Flint": ("Weapon", [("FlintJaw FlintCord FlintRoots FlintPitch", .0012)], .0040, 110, 40, 1.1, .001, .005, ""),
    "FlintBlades": ("Weapon", [("FlintBlades", .0)], 0, 96, 46, 1.3, .0, .010, ""),
    "BarkChest": ("Chest", [("BarkChest", .0010)], .0060, 110, 28, .9, .0, .004, "BarkCordsChest"),
    **{f"BarkShoulder{side}": ("Chest", [(f"BarkShoulder{side}", .0010)], .0070, 150, 44, .9, .0, .004, "BarkCordsChest") for side in ("Right", "Left")},
    **{f"BarkShin{side}": (f"Shin{side}", [(f"BarkShin{side} BarkCordsShin{side}", .0010)], .0060, 60, 16, .9, .006, .016, "") for side in ("Right", "Left")},
}
# The same for what each look has of its own.
OWN = {
    "Skull": ("Head", [("Skull Jaw HeadRoots ChinCloth", .0012)], .0042, 460, 140, 1.7, .0, .006, "Ember HeadMoss"),
    "HeadMoss": ("Head", [("HeadMoss", .0060)], .0080, 110, 30, 1., .0, .004, "MossFruit HeadTresses"),
    "Antlers": ("Head", "strands", 0, 0, 0, 1., .002, .010, ""),
    "Mantle": ("Chest", [("Mantle", .0070)], .0120, 420, 170, .85, .0, .0, "MantleFruit Flowers"),
    "Tresses": ("Chest", "blades", 0, 0, 0, .8, .0, .0, "Mantle"),
    "Shroud": ("Hips", "cloth", 0, 150, 52, .8, .0, .0, ""),
}
GEAR = {"": ("Handle", "Cleaver"), "Weapon": ("Handle", "Flint", "FlintBlades"),
        "Armour": ("Handle", "Cleaver", "BarkChest", "BarkShoulderRight", "BarkShoulderLeft", "BarkShinRight", "BarkShinLeft"),
        "Both": ("Handle", "Flint", "FlintBlades", "BarkChest", "BarkShoulderRight", "BarkShoulderLeft", "BarkShinRight", "BarkShinLeft")}
WORN = {name for some in GEAR.values() for name in some}
FAT = {"HandLeft": .0090, "Torso": .0120, "Cleaver": .0030}  # How much thicker the far ones are, if not 5 mm.
TUFTS = 80, 34  # Of moss that stand up from the mantle, near and far, and how high.
TALL = .036, .055
MOSSY, BONY = ("BrightMoss", "Tresses", "MossFruit"), ("PaleBone", "Antler")


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


for group in bpy.data.collections:  # Or places in hidden ones aren't worked out.
    group.hide_viewport = group.hide_render = False
bpy.context.view_layer.update()
high = {ob.name: ob for ob in scene.objects if ob.type == "MESH"}
STOOD = {look: {j: np.array(bpy.data.objects[f"{look}.Joint.{j}"].matrix_world) for j in rigging.JOINTS + ("Jaw",)} for look in LOOKS}


def every():
    """Each part: its key, what it is, and the look it is taken from."""
    for name, what in SHARED.items():
        yield name, what, FIRST
    for look in LOOKS:
        for name, what in OWN.items():
            yield f"{look}.{name}", what, look


KEYS = [key for key, _, _ in every()]


def go(m, p):
    return p @ m[:3, :3].T + m[:3, 3]


def sources(names, look):
    return [high[f"{look}.{n}"] for n in names.split() if f"{look}.{n}" in high]


# --- Shapes ----------------------------------------------------------------

def joined(some):
    """One mesh of several: points and triangles."""
    starts = np.cumsum([0] + [len(v) for v, _ in some])
    return np.vstack([v for v, _ in some]), np.vstack([t + at for (_, t), at in zip(some, starts)])


def used(v, t):
    kept, t = np.unique(t, return_inverse=True)
    return v[kept], t.reshape(-1, 3)


def seen_from(joint, obs, look):
    """Meshes in the frame of a joint."""
    to = np.linalg.inv(STOOD[look][joint])
    return joined([(go(to @ np.array(ob.matrix_world), v.astype(float)), t) for ob in obs for v, t in [arrays(ob.data)]])


def fuse(v, t, voxel, grow):
    """One skin around everything, without what is shut inside."""
    grid = openvdb.FloatGrid.createLevelSetFromPolygons(
        (v / voxel).astype(np.float32), triangles=t.astype(np.uint32),
        transform=openvdb.createLinearTransform(1.0), halfWidth=grow / voxel + 2)
    points, quads = grid.convertToQuads(grow / voxel)
    quads = quads[:, ::-1].astype(np.int64)
    points, t = points * voxel, np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    volume = np.einsum("ij,ij->i", points[t[:, 0]], np.cross(points[t[:, 1]], points[t[:, 2]]))
    if volume.sum() < 0:
        t, volume = t[:, ::-1], -volume
    label = pieces(len(points), t)[t[:, 0]]
    volume = np.bincount(label, volume)
    return used(points, t[volume[label] > max(1e-7, .004 * volume.max())])


def fewer(v, t, budget):
    ob = object_of("Some", v, t)
    apply(ob, "DECIMATE", ratio=min(1, budget / len(t)), use_collapse_triangulate=True)
    made = arrays(ob.data)
    bpy.data.objects.remove(ob)
    return made[0].astype(float), made[1]


def pieces_of(v, t):
    """Each connected piece: its points, in order."""
    label = pieces(len(v), t)
    order = np.argsort(label, kind="stable")
    return np.split(order, np.cumsum(np.bincount(label))[:-1])


def strands(ob, least):
    """The line and the thickness of each strand, as it was made: in rings of points."""
    mesh = ob.data
    v, t = arrays(mesh)
    at = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", at)
    begin, total = np.empty(len(mesh.polygons), np.int32), np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", begin)
    mesh.polygons.foreach_get("loop_total", total)
    label = pieces(len(v), t)
    for some in pieces_of(v, t):
        face = begin[np.flatnonzero((label[at[begin]] == label[some[0]]) & (total == 4))[0]]
        sides = at[face + 3] - at[face]
        ring = v[some[: len(some) - 2]].reshape(-1, sides, 3).astype(float)
        line = ring.mean(1)
        r = np.linalg.norm(ring - line[:, None], axis=2).mean(1)
        if r.max() > least:
            yield line, r


def tube(line, r, sides, n):
    """A strand with few sides, as thick as the round one. It ends in a point, or broken off."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0, s[-1], n)
    line, r = np.stack([np.interp(at, s, c) for c in line.T], 1), np.interp(at, s, r)
    way = unit(np.gradient(line, axis=0))
    a = unit(np.cross(way, np.eye(3)[np.argmin(np.abs(way.mean(0)))]))
    b = np.cross(way, a)
    th = np.arange(sides) * TAU / sides
    r = r * np.sqrt(TAU / (sides * np.sin(TAU / sides)))
    ring = line[:, None] + (a[:, None] * np.cos(th)[:, None] + b[:, None] * np.sin(th)[:, None]) * r[:, None, None]
    j = np.arange(sides)
    k = (j + 1) % sides
    v = np.vstack([ring[:-1].reshape(-1, 3), line[-1:]])
    t = [np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k], 1) for i in range(n - 2)]
    t += [np.stack([i * sides + j, (i + 1) * sides + k, (i + 1) * sides + j], 1) for i in range(n - 2)]
    t.append(np.stack([(n - 2) * sides + j, (n - 2) * sides + k, np.full(sides, len(v) - 1)], 1))
    return v, np.vstack(t)


def antlers(look, far):
    every_ = sorted(strands(high[f"{look}.Antlers"], .006), key=lambda s: -np.linalg.norm(np.diff(s[0], axis=0), axis=1).sum() * s[1].mean())
    beams = [s for s in every_ if s[1].max() > .0145]
    tines = [s for s in every_ if s[1].max() <= .0145]
    say(look, len(beams), "beams", len(tines), "tines")
    return joined([tube(*s, 3 if far else 5, 5 if far else 8) for s in beams] + [tube(*s, 3, 2 if far else 3) for s in tines])


def blades(look, far):
    """The strands that hang from the mantle, gathered into a few that end in points."""
    v, t = arrays(high[f"{look}.MantleTresses"].data)
    m = STOOD[look]["Chest"]
    v = go(m, v.astype(float))
    tops, ends = [], []
    for some in pieces_of(v, t):
        p = v[some]
        tops.append(p[np.argmax(p[:, 2])]), ends.append(p[np.argmin(p[:, 2])])
    tops, ends = np.array(tops), np.array(ends)
    long = tops[:, 2] - ends[:, 2]
    keep = long > np.quantile(long, .35)
    tops, ends, long = tops[keep], ends[keep], long[keep]
    made, left = [], np.ones(len(tops), bool)
    for _ in range(9 if far else 22):
        if not left.any():
            break
        i = np.flatnonzero(left)[np.argmax(long[left])]
        near_ = left & (np.linalg.norm(tops - tops[i], axis=1) < (.085 if far else .055))
        left &= ~near_
        top, end = tops[near_].mean(0), ends[near_].mean(0) * .5 + ends[i] * .5
        side = unit(np.cross(end - top, unit((top - m[:3, 3]) * [1, 1, 0])))
        wide = side * (.036 if far else .022)
        top = top + [0, 0, .02]
        middle = top + (end - top) * .35
        made.append(np.array([top, middle - wide, end, middle + wide]))
    made = np.array(made)
    return go(np.linalg.inv(m), made.reshape(-1, 3)), (np.arange(len(made))[:, None, None] * 4 + [[0, 1, 2], [0, 2, 3]]).reshape(-1, 3)


def cloth(look, far):
    """The outer face of the shroud, without its threads."""
    v, t = arrays(high[f"{look}.Shroud"].data)
    outer = np.zeros(len(v), bool)
    outer[max(pieces_of(v, t), key=len)] = True  # Its two faces are apart, and as large as each other.
    v, t = used(v.astype(float), t[outer[t].all(1)])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    if np.einsum("ij,ij->", np.cross(b - a, c - a), a * [1, 1, 0]) < 0:
        t = t[:, ::-1]
    return fewer(v, t, OWN["Shroud"][4 if far else 3])


def shape(key, what, look, near):
    """One part, in the frame of its joint. The far one is made from the near one."""
    joint, how, voxel, budget, far_budget = what[:5]
    if isinstance(how, str):
        return {"strands": antlers, "blades": blades, "cloth": cloth}[how](look, near is not None)
    if near is not None:  # Thicker, and without the holes that would keep it from getting simpler.
        return fewer(*(fuse(*near, .0090, FAT.get(key, .0050)) if voxel else near), far_budget)
    if not voxel:
        return fewer(*seen_from(joint, sources(how[0][0], look), look), budget)
    some = [fuse(*seen_from(joint, sources(names, look), look), voxel, grow) for names, grow in how if sources(names, look)]
    return fewer(*(fuse(*joined(some), voxel, .0005) if len(some) > 1 else some[0]), budget)


def charts(v, t, steep=1.35):
    """Which patch of the surface each triangle is in: the fewest that don't bend away more than so far,
    in radians. Blender's own way cuts a coarse mesh into crumbs."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cross = np.cross(b - a, c - a)
    normal, area = unit(cross), np.linalg.norm(cross, axis=1) + 1e-9
    group = {i: [i] for i in range(len(t))}
    whole = {i: normal[i] * area[i] for i in group}
    size, rim = dict(enumerate(area)), {}
    edges, beside = {}, {i: {} for i in group}
    for i, corners in enumerate(t):
        rim[i] = 0
        for p, q in zip(corners, np.roll(corners, -1)):
            long = np.linalg.norm(v[p] - v[q])
            rim[i] += long
            j = edges.setdefault((min(p, q), max(p, q)), i)
            if j != i:
                beside[i][j] = beside[j][i] = beside[i].get(j, 0) + long

    def cost(i, j):
        """How far a patch of these two would bend, and how ragged it would be."""
        ahead = whole[i] + whole[j]
        far = np.arccos(np.clip((normal[group[i] + group[j]] @ unit(ahead)).min(), -1, 1))
        around = rim[i] + rim[j] - 2 * beside[i][j]
        return far + .035 * around ** 2 / (size[i] + size[j]) if far < steep else None

    heap = [(c_, i, j, 0, 0) for i in beside for j in beside[i] if i < j for c_ in [cost(i, j)] if c_ is not None]
    heapq.heapify(heap)
    age = dict.fromkeys(group, 0)
    while heap:
        _, i, j, m, n = heapq.heappop(heap)
        if i not in group or j not in group or age[i] != m or age[j] != n:
            continue
        rim[i] += rim[j] - 2 * beside[i][j]
        group[i] += group.pop(j)
        whole[i], size[i], age[i] = whole[i] + whole.pop(j), size[i] + size.pop(j), m + 1
        for k, long in beside.pop(j).items():
            del beside[k][j]
            if k != i:
                beside[i][k] = beside[k][i] = beside[i].get(k, 0) + long
        for k in beside[i]:
            much = cost(i, k)
            if much is not None:
                heapq.heappush(heap, (much, i, k, age[i], age[k]))
    label = np.empty(len(t), int)
    for n, some in enumerate(group.values()):
        label[some] = n
    return label


def unwrap(v, t, tag):
    """A place in the texture for each corner."""
    ob = object_of("Unwrap", v, t)
    label = charts(v, t)
    say(label.max() + 1, "patches")
    seams = {}
    for i, corners in enumerate(t):
        for p, q in zip(corners, np.roll(corners, -1)):
            seams.setdefault((min(p, q), max(p, q)), set()).add(label[i])
    for edge in ob.data.edges:
        edge.use_seam = len(seams[tuple(sorted(edge.vertices))]) > 1
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=0)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    fine = np.array([what[5] for _, what, _ in every()])[tag[t[:, 0]]]
    uv = np.empty(len(t) * 6, np.float32)
    layer = ob.data.uv_layers[0].uv
    layer.foreach_get("vector", uv)
    layer.foreach_set("vector", (uv.reshape(-1, 6) * fine[:, None]).ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=.0021 if len(t) > 5000 else .0025, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.data.uv_layers[0].uv.foreach_get("vector", uv)
    bpy.data.objects.remove(ob)
    return uv.reshape(-1, 3, 2)


def shapes(near=None):
    """Points, triangles, a part's number for each point, and texture places."""
    made = []
    for i, (key, what, look) in enumerate(every()):
        mine = None
        if near is not None:
            mine = used(near["v"], near["t"][near["tag"][near["t"][:, 0]] == i])
        made.append(shape(key, what, look, mine))
        say("near" if near is None else "far", key, len(made[-1][1]))
    v, t = joined(made)
    tag = np.repeat(np.arange(len(made)), [len(v) for v, _ in made])
    # Apart from each other while they are unwrapped, so that no two are taken for one.
    return {"v": v, "t": t, "tag": tag, "uv": unwrap(v + np.stack([tag * 2., tag * 0, tag * 0], 1), t, tag)}


def part_of(s, key):
    """The points, triangles and texture places of one part."""
    mine = s["tag"][s["t"][:, 0]] == KEYS.index(key)
    v, t = used(s["v"], s["t"][mine])
    return v, t, s["uv"][mine]


def normals_of(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    face = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for corner in t.T:
        np.add.at(n, corner, unit(face) * np.sqrt(np.linalg.norm(face, axis=1, keepdims=True)))
    return unit(n)


def edged(v, t, name):
    """Points, normals and triangles, with sharp edges for what is thin and hard: a blade that is
    shaded as if it were round has dark blots."""
    if not name.startswith(("Cleaver", "Flint", "Bark")):
        return v, normals_of(v, t), t
    face = unit(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]))
    group = list(range(len(t) * 3))  # Corners that share a normal.

    def first(i):
        while group[i] != i:
            i = group[i]
        return i

    edges = {}
    for i, corners in enumerate(t):
        for k in range(3):
            one, two = (corners[k], i * 3 + k), (corners[(k + 1) % 3], i * 3 + (k + 1) % 3)
            edges.setdefault((min(one[0], two[0]), max(one[0], two[0])), []).append((i, dict((one, two))))
    for beside in edges.values():
        for j, (a, mine) in enumerate(beside):
            for b, other in beside[:j]:
                if face[a] @ face[b] > .55:
                    for point in mine:
                        group[first(mine[point])] = first(other[point])
    kept, corner = np.unique([first(i) for i in range(len(group))], return_inverse=True)
    v, t = v[t.ravel()[kept]], corner.reshape(-1, 3)
    return v, normals_of(v, t), t


# --- Textures --------------------------------------------------------------

def show(what):
    """Makes the high-detail materials glow with what is to be baked."""
    for m in {ob.data.materials[0] for ob in high.values()}:
        m.cycles.emission_sampling = "NONE"  # Or each triangle counts as a lamp.
        tree = m.node_tree
        shader = tree.nodes["Principled BSDF"]

        def feed(name, to):
            socket = shader.inputs[name]
            if socket.links:
                tree.links.new(socket.links[0].from_socket, to)
            elif to.type == "RGBA" or not hasattr(socket.default_value, "__len__"):
                to.default_value = socket.default_value

        glow = tree.nodes.new("ShaderNodeEmission")
        if what == "color":
            feed("Base Color", glow.inputs["Color"])
        elif what == "fire":
            feed("Emission Color", glow.inputs["Color"])
            feed("Emission Strength", glow.inputs["Strength"])
        else:  # Roughness in red, in green whether it is moss or bone, and in blue that there is something.
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            both.inputs["Green"].default_value = 1. if m.name.startswith(MOSSY) else .5 if m.name.startswith(BONY) else 0.
            both.inputs["Blue"].default_value = 1
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def bake(low, from_, reach, kind):
    for ob in [*from_, low]:
        ob.hide_render = False
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [*from_, low]:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.bake(type=kind, use_clear=False, margin=0, use_selected_to_active=bool(from_),
                        cage_extrusion=reach, max_ray_distance=reach * 2.6, normal_space="TANGENT")
    for ob in from_:
        ob.hide_render = True


def images_of(m, looks, size):
    """The pictures that some steps bake onto a material. Each step is told to begin by `looks`."""
    target = m.node_tree.nodes.new("ShaderNodeTexImage")
    m.node_tree.nodes.active = target
    images = {}
    for look, work in looks.items():
        image = bpy.data.images.new(look, size, size, float_buffer=True, alpha=True)
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.zeros(size * size * 4, np.float32))
        target.image = image
        work()
        pixels = np.empty(size * size * 4, np.float32)
        image.pixels.foreach_get(pixels)
        images[look] = pixels.reshape(-1, 4)[:, :3]
        bpy.data.images.remove(image)
        say("baked", m.name, look)
    m.node_tree.nodes.remove(target)
    return images


def filled(pixels, known, size):
    """Spreads what is known over the rest, from near to far."""
    known = known.reshape(size, size, 1).astype(np.float32)
    levels = [(pixels.reshape(size, size, -1) * known, known)]
    while len(levels[-1][0]) > 1:
        half = len(levels[-1][0]) // 2
        color, weight = (x.reshape(half, 2, half, 2, -1).sum((1, 3)) for x in levels[-1])
        levels.append((color / np.maximum(weight, 1), np.minimum(weight, 1)))
    out = levels[-1][0]
    for color, weight in levels[-2::-1]:
        out = color + out.repeat(2, 0).repeat(2, 1) * (1 - weight)
    return out.reshape(size * size, -1)


def placed(name, v, t, uv, m):
    v, n, t = edged(v, t, name.removeprefix("Low"))
    ob = object_of(name, v, t)
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.astype(np.float32).ravel())
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set_from_vertices(n)
    ob.data.materials.append(m)
    ob.hide_render = True
    return ob


def parts_of(s, m):
    """Each part by itself where its look stands, to bake onto."""
    parts = {}
    for key, what, look in every():
        v, t, uv = part_of(s, key)
        if len(t):
            parts[key] = placed("Low" + key, go(STOOD[look][what[0]], v), t, uv, m)
    return parts


def bake_near(m):
    for ob in high.values():
        ob.hide_render = True
        for n in ob.data.materials[0].node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION":
                n.only_local = True  # The low mesh isn't there to cast shade.
    parts = parts_of(near_shapes, m)

    def each(kind):
        if kind != "normal":
            show(kind)
        for key, what, look in every():
            how, more = what[1], what[8]
            names = {"strands": "Antlers", "blades": "MantleTresses", "cloth": "Shroud"}[how] if isinstance(how, str) else " ".join(n for n, _ in how)
            reach = .012 if "Flint" in key or "Cleaver" in key or how == "cloth" else .022 if what[0].startswith("Hand") else .030
            bake(parts[key], sources(names + " " + more, look), reach, "NORMAL" if kind == "normal" else "EMIT")
            parts[key].hide_render = True

    def elsewhere(key, look):
        """A shared part, where another look has it."""
        parts[key].matrix_world = Matrix((STOOD[look][SHARED[key][0]] @ np.linalg.inv(STOOD[FIRST][SHARED[key][0]])).tolist())
        return parts[key]

    def shade():
        """How open each place is, among all the parts of its look."""
        tree = m.node_tree
        glow, open_ = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeAmbientOcclusion")
        open_.samples = 24
        tree.links.new(open_.outputs["Color"], glow.inputs[0])
        tree.links.new(glow.outputs[0], output(tree))
        plain = {key for key in SHARED if key not in WORN or key in GEAR[""]}
        everything = {key for key in SHARED if key not in WORN or key in GEAR["Both"]}
        for look, shared, mine in [(FIRST, everything, everything - plain), *((look, plain, plain if look == FIRST else set()) for look in LOOKS)]:
            own = {key for key in parts if key.startswith(look + ".")}
            here = {key: parts[key] if key in own or look == FIRST else elsewhere(key, look) for key in own | shared if key in parts}
            for low in here.values():
                low.hide_render = False
            for key in mine if shared is everything else mine | own:
                if key in parts:
                    open_.inputs["Distance"].default_value = .10 if "Tresses" in key else .30
                    bake(here[key], [], 0, "EMIT")
                    here[key].hide_render = False
            for low in here.values():
                low.hide_render = True
        tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
        tree.nodes.remove(glow), tree.nodes.remove(open_)

    images = images_of(m, {kind: lambda kind=kind: each(kind) for kind in ("normal", "color", "extra", "fire")} | {"open": shade}, SIZE)
    for low in parts.values():
        bpy.data.objects.remove(low)
    bare = np.abs(images["normal"]).sum(1) < .1
    images["normal"][bare] = .5, .5, 1
    known = images["extra"][:, 2] > .5
    return {kind: x if kind == "normal" else filled(x, known if kind != "open" else x.sum(1) > 0, SIZE) for kind, x in images.items()}


def bake_far(m):
    """The far ones take their look from the near ones, which is much quicker."""
    parts, from_, tree = parts_of(far_shapes, m), parts_of(near_shapes, near_look), near_look.node_tree
    glow, picture = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeTexImage")
    tree.links.new(picture.outputs[0], glow.inputs[0])

    def each(kind):
        picture.image = bpy.data.images.new("Near", SIZE, SIZE, float_buffer=True)
        picture.image.colorspace_settings.name = "Non-Color"
        picture.image.pixels.foreach_set(np.c_[near_images[kind], np.ones(SIZE * SIZE)].astype(np.float32).ravel())
        tree.links.new(glow.outputs[0], output(tree))
        for key, low in parts.items():
            bake(low, [from_[key]], .05, "EMIT")
            low.hide_render = True

    images = images_of(m, {kind: lambda kind=kind: each(kind) for kind in ("color", "extra", "fire", "open")}, FAR_SIZE)
    tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
    tree.nodes.remove(glow), tree.nodes.remove(picture)
    for low in [*parts.values(), *from_.values()]:
        bpy.data.objects.remove(low)
    known = images["extra"][:, 2] > .5
    return {kind: filled(x, known, FAR_SIZE) for kind, x in images.items()}


def cached(name, make):
    kept = os.path.join(WORK, name + ".npz") if WORK else None
    if kept and os.path.exists(kept):
        return dict(np.load(kept))
    made = make()
    if kept:
        np.savez_compressed(kept, **{k: x.astype(np.float16) if x.dtype == np.float32 and x.size > 1e5 else x for k, x in made.items()})
    return made


def material_of(name):
    m = bpy.data.materials.new("Mossbound" + name)
    m.use_nodes = m.use_fake_user = True
    return m


def finish(m, images, size):
    tree, far = m.node_tree, "normal" not in images
    shader = tree.nodes["Principled BSDF"]
    images = {kind: x.astype(np.float32) for kind, x in images.items()}
    kind = images["extra"][:, 1:2]
    mossy, bony = np.clip(kind * 2 - 1, 0, 1), 1 - np.clip(np.abs(kind * 2 - 1), 0, 1)
    rough = np.zeros((size * size, 3))
    rough[:, 1] = np.clip(.3 + .7 * images["extra"][:, 0], 0, 1)  # glTF keeps it in green.
    color = np.clip(images["color"], 0, 1)
    light = color @ [.21, .72, .07]
    color = np.maximum(light[:, None] + (color - light[:, None]) * 1.15, 0)
    color *= .45 + .55 * images["open"][:, :1]  # Shade between its parts, which the game doesn't have.
    color *= 1 + mossy * (np.array([.61, .61, 1.55]) - 1)  # So does moss between its own leaves.
    if far:  # On grass, from the game's camera, it would vanish.
        color = color * (1 + mossy * (np.array([1.88, 1.68, 1.0]) - 1)) * (1 + bony * (np.array([1.40, 1.36, 1.26]) - 1))
    color = np.clip(color, 0, .92)

    def texture(name, pixels, srgb, half=False):
        n = tree.nodes.new("ShaderNodeTexImage")
        if half:  # Roughness doesn't need the detail.
            pixels = pixels.reshape(size // 2, 2, size // 2, 2, -1).mean((1, 3))
            pixels = pixels.reshape(-1, pixels.shape[-1])
        n.image = saved(f"{m.name}_{name}", pixels, srgb, size // 2 if half else size)
        return n.outputs[0]

    tree.links.new(texture("color", color, True), shader.inputs["Base Color"])
    tree.links.new(texture("fire", np.clip(images["fire"] / 3.4 * (1.6 if far else 1), 0, 1), True), shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = rigging.FIRE
    tree.nodes.active = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", rough, False, True), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    if far:
        return
    bend = tree.nodes.new("ShaderNodeNormalMap")
    normal = images["normal"] * 2 - 1
    normal[normal[:, 2] < 0] *= -1  # Blades of moss were seen from behind.
    normal[:, 2] = np.maximum(normal[:, 2], .3)
    normal[:, :2] *= 1 - .45 * mossy  # Or each leaf would glitter.
    tree.links.new(texture("normal", unit(normal) * .5 + .5, False), bend.inputs["Color"])
    tree.links.new(bend.outputs[0], shader.inputs["Normal"])


# --- The file --------------------------------------------------------------

def tufts(v, n, t, uv, far, seed):
    """Moss that stands up from the mantle: a triangle each, with the texture of where it grows."""
    rng = np.random.default_rng(seed)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    face = np.cross(b - a, c - a)
    area = np.linalg.norm(face, axis=1)
    pick = rng.choice(len(t), TUFTS[far], p=area / area.sum())
    share = rng.dirichlet((2, 2, 2), len(pick))
    foot = np.einsum("ij,ijk->ik", share, v[t[pick]])
    place = np.einsum("ij,ijk->ik", share, uv[pick])
    up = unit(np.einsum("ij,ijk->ik", share, n[t[pick]]))
    # They lie over each other like thatch, so that they are seen from outside, and point down and any way.
    way = rng.normal(size=up.shape) + [0, -.5, -.4]
    way = unit(way - up * (way * up).sum(1, keepdims=True))
    side = np.cross(up, way)
    tall = TALL[far] * rng.uniform(.6, 1.3, len(pick))[:, None]
    wide = side * tall * .42
    points = np.stack([foot + wide - up * .006, foot - wide - up * .006, foot + unit(way + up * .75) * tall], 1)
    own = place[:, None] + (uv[pick] - place[:, None]) * .5
    return points.reshape(-1, 3), np.repeat(up, 3, 0), np.arange(len(pick) * 3).reshape(-1, 3), own


def whole(look, gear, s, far):
    """One mesh for the game: points, normals, triangles, texture places, and the part of each point."""
    got = []
    for i, (key, what, own) in enumerate(every()):
        if own != look and key not in SHARED or key in WORN and key not in GEAR[gear]:
            continue
        v, t, uv = part_of(s, key)
        if not len(t):
            continue
        name = key.split(".")[-1]
        v = v + normals_of(v, t) * what[7 if far else 6]
        if name.startswith(("Thigh", "Shin", "UpperArm", "Forearm")):  # So that they still meet where they bend.
            middle = (v[:, 2].min() + v[:, 2].max()) / 2
            v[:, 2] = middle + (v[:, 2] - middle) * (1.09 if far else 1.02)
        v, n, t = edged(v, t, name)
        m = rigging.rest_of(what[0], look)
        v = go(m, rigging.told_apart(look, name, v, far))
        n = n @ m[:3, :3].T
        got.append((v, n, t, uv, name))
        if name == "Mantle":
            got.append((*tufts(v, n, t, uv, far, i), name))
    v, t = joined([(v, t) for v, _, t, _, _ in got])
    return v, np.vstack([g[1] for g in got]), t, np.concatenate([g[3] for g in got]), np.repeat([g[4] for g in got], [len(g[0]) for g in got])


def mesh_of(name, look, gear, s, far, m):
    v, n, t, uv, part = whole(look, gear, s, far)
    ob = object_of(name, v, t)
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.astype(np.float32).ravel())
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set_from_vertices(n)
    ob.data.materials.append(m)
    ob.data.validate()  # Making it coarser can leave the same triangle twice.
    say(name, f"{len(t):,} triangles")
    return ob, part


def only_show(path, names):
    """Takes meshes out of the scene, but leaves them in the file for the game to swap in."""
    data = open(path, "rb").read()
    size = struct.unpack("<I", data[12:16])[0]
    file, rest = json.loads(data[20:20 + size]), data[20 + size:]
    hidden = {i for i, node in enumerate(file["nodes"]) if "mesh" in node and node["name"] not in names}
    for node in [*file["nodes"], *file["scenes"]]:
        for key in ("children", "nodes"):
            if key in node:
                node[key] = [i for i in node[key] if i not in hidden]
    text = json.dumps(file, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(data[:8] + struct.pack("<I", 20 + len(text) + len(rest)))
        f.write(struct.pack("<I", len(text)) + data[16:20] + text + rest)


if __name__ == "__main__":
    setup_cycles()
    scene.cycles.use_light_tree = False
    near_shapes = cached("shapesNear", shapes)
    far_shapes = cached("shapesFar", lambda: shapes(near_shapes))
    near_look, far_look = material_of("Near"), material_of("Far")
    near_images = cached("bakesNear", lambda: bake_near(near_look))
    for ob in list(scene.objects):  # From memory only: this file is never saved.
        bpy.data.objects.remove(ob)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    far_images = cached("bakesFar", lambda: bake_far(far_look))
    finish(near_look, near_images, SIZE)
    finish(far_look, far_images, FAR_SIZE)
    rig = rigging.make_rig()
    shown = [rig]
    for look in LOOKS:
        for far, (word, s, m) in enumerate((("Near", near_shapes, near_look), ("Far", far_shapes, far_look))):
            for gear in GEAR:
                ob, part = mesh_of(look + word + gear, look, gear, s, far, m)
                rigging.attach(rig, ob, part)
                shown.append(ob)
    rigging.animate(rig)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in shown:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                              export_tangents=False, export_image_format="JPEG", export_image_quality=80,
                              export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True)
    only_show(OUT, [FIRST + "Near", FIRST + "Far"])
    say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
    if WORK:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
