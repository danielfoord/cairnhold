"""Derives the game's Fordwright from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb [WORK_FOLDER [TEXTURE_SIZE]]

A work folder gets a .blend of the result, the shapes and the raw bakes. Those take
minutes, so while they are there they are used again: delete *.npz after changing the
high-detail model or the shapes. A small texture is quick, for a first look. A size of 0
bakes nothing, which is enough to pose with.

Clothes, skin and tools are high-detail meshes, fused and with fewer triangles. The hat,
the feather, the planks and the mallet are made anew from measurements of the high-detail
ones, so that they have clean edges. The textures are baked from its materials, each shape
only from what it was made of. The file holds a near and a far mesh on one skeleton, with
its animations: see rig.py.
"""

import os
import sys
import time

import bpy
import numpy as np
import openvdb
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig as rigging  # noqa: E402
from bake import apply, arrays, object_of, output, saved, setup_cycles  # noqa: E402
from bones import TAU, pieces  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
SIZE = int(args[2]) if len(args) > 2 else 2048
FAR_SIZE = SIZE // 4
scene = bpy.context.scene
begun = time.time()

# For each fused shape: what it is made of, the voxel size to fuse it with (0 for cloth, of
# which it keeps the outside), how much thicker to make it, so that hairs and gaps close up,
# triangles near and far, how fine its texture is, how far around it the high-detail surface
# may be, and what else is baked onto it.
FUSED = {
    "Head": ("Head Hair", .0045, .0015, 1200, 210, 1.5, .012, "Eyes Lashes"),
    "Torso": ("Tunic Collar Straps StrapBrass Belt Buckle", .0070, .0020, 1400, 280, 1.15, .014,
              "Embroidery ApronThread Shavings Rope"),
    "Skirt": ("Skirt", 0, 0, 600, 150, .9, .020, "Embroidery"),
    "Apron": ("Apron", 0, 0, 260, 56, 1., .012, "ApronThread"),
    "SleeveRight": ("SleeveRight", 0, 0, 440, 84, 1., .014, "Embroidery"),
    "SleeveLeft": ("SleeveLeft", 0, 0, 440, 84, 1., .014, "Embroidery"),
    "ArmRight": ("ArmRight", .0040, .0, 680, 110, 1.15, .006, ""),
    "ArmLeft": ("ArmLeft", .0040, .0, 680, 110, 1.15, .006, ""),
    "TrouserRight": ("TrouserRight", 0, 0, 420, 90, .75, .018, ""),
    "TrouserLeft": ("TrouserLeft", 0, 0, 420, 90, .75, .018, ""),
    "BootRight": ("BootRight SoleRight BootBrassRight", .0060, .0020, 420, 90, .9, .014, "Shavings"),
    "BootLeft": ("BootLeft SoleLeft BootBrassLeft", .0060, .0020, 420, 90, .9, .014, "Shavings"),
    "Frame": ("PackFrame", .0050, .0015, 200, 36, .6, .008, "Rope"),
    "Rope": ("Rope", .0060, .0045, 860, 130, 1., .010, ""),
    "Tools": ("ToolWood ToolIron ToolLeather ToolBrass", .0040, .0015, 700, 120, 1.1, .008, "ToolCord"),
}
# The others: how fine, how far around, and what is baked onto them.
MADE = {
    "Hat": (1.5, .016, "Hat HatUnder HatBand Shavings"), "Feather": (1.3, .010, "Feather"),
    "Planks": (1.2, .012, "Planks"), "Mallet": (1.6, .010, "Mallet MalletIron"),
    "Shaft": (1.2, .010, "MalletShaft MalletCord MalletIron"), "Shirt": (.6, .010, "Shirt"),
}
NAMES = [*FUSED, *MADE]
# What else hides parts of a shape. What moves away from it doesn't count.
HIDES = {
    "Head": "Hat Torso", "Torso": "Head SleeveRight SleeveLeft TrouserRight TrouserLeft Skirt",
    "Skirt": None, "Apron": None, "Frame": "Rope Planks", "Rope": None, "Tools": "Torso",
    **{part + side: beside.replace("*", side) for side in ("Right", "Left") for part, beside in
       (("Sleeve", "Arm*"), ("Arm", "Sleeve* Shaft"), ("Trouser", "Boot*"), ("Boot", "Trouser*"))},
}
high = {ob.name: ob for ob in scene.objects if ob.type == "MESH"}


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --- Fewer triangles -------------------------------------------------------

def joined(some):
    count = np.cumsum([0] + [len(v) for v, _ in some])
    return np.vstack([v for v, _ in some]), np.vstack([t + n for (_, t), n in zip(some, count)])


def used(v, t):
    """Without the points that no triangle has, and triangles without a face of their own."""
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])]
    t = t[np.sort(np.unique(np.sort(t, 1), axis=0, return_index=True)[1])]
    kept, t = np.unique(t, return_inverse=True)
    return v[kept], t.reshape(-1, 3)


def source(name):
    """A high-detail mesh, without what only belongs in the texture."""
    v, t = arrays(high[name].data)
    if name == "Hair":  # Brows, stubble and sideburns lie flat on the face.
        label = pieces(len(v), t)
        count = np.bincount(label)
        y, z = (np.bincount(label, v[:, i]) / count for i in (1, 2))
        v, t = used(v, t[((y < .035) & (z > 1.57) | (y < -.075))[label[t[:, 0]]]])
    if name == "Rope":  # Loose ends are too thin.
        label = pieces(len(v), t)
        size = [np.full(label.max() + 1, -9.) for _ in range(4)]
        for i, way in enumerate((v[:, 0], -v[:, 0], v[:, 2], -v[:, 2])):
            np.maximum.at(size[i], label, way)
        v, t = used(v, t[~((size[2] + size[3] > .07) & (size[0] + size[1] < .07))[label[t[:, 0]]]])
    return v, t


def outside(v, t, name):
    """Cloth is an outside and then an inside, sewn together. Keeps the outside."""
    label = pieces(len(v), t)
    count = np.bincount(label)
    side = "R" if name.endswith("Right") else "L"
    if name.startswith("Sleeve"):  # What it goes around.
        line = [rigging.SHOULDER[side], rigging.ELBOW[side], rigging.WRIST[side]]
    elif name.startswith("Trouser"):
        line = [rigging.HIP[side], rigging.KNEE[side], rigging.ANKLE[side]]
    else:
        line = [np.array([.02, 0, z]) for z in (0, .8, 2)]
    line = np.concatenate([a + (b - a) * np.linspace(0, 1, 40)[:, None] for a, b in zip(line, line[1:])])
    made = []
    for i in np.flatnonzero(count > count.max() * .3):
        first = np.argmax(label == i)
        front = (label == i) & (np.arange(len(v)) - first < count[i] / 2)
        p, q = used(v, t[front[t].all(1)])
        a, b, c = p[q[:, 0]], p[q[:, 1]], p[q[:, 2]]
        middle = np.empty_like(a)
        for k in range(0, len(a), 4096):
            some = a[k : k + 4096]
            middle[k : k + 4096] = line[np.linalg.norm(some[:, None] - line, axis=2).argmin(1)]
        made.append((p, q if np.einsum("ij,ij->", np.cross(b - a, c - a), a - middle) > 0 else q[:, ::-1]))
    return joined(made)


def fuse(v, t, voxel, grow):
    """One skin around everything, without what is shut inside."""
    grid = openvdb.FloatGrid.createLevelSetFromPolygons(
        (v / voxel).astype(np.float32), triangles=t.astype(np.uint32),
        transform=openvdb.createLinearTransform(1.0), halfWidth=abs(grow) / voxel + 2)
    points, quads = grid.convertToQuads(grow / voxel)
    quads = quads[:, ::-1].astype(np.int64)
    points, t = points * voxel, np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    a, b, c = points[t[:, 0]], points[t[:, 1]], points[t[:, 2]]
    volume = np.einsum("ij,ij->i", a, np.cross(b, c))
    if volume.sum() < 0:
        t, volume = t[:, ::-1], -volume
    label = pieces(len(points), t)[t[:, 0]]
    return used(points.astype(np.float32), t[np.bincount(label, volume)[label] > 1e-6])


def fewer(v, t, budget):
    ob = object_of("Some", v, t)
    apply(ob, "DECIMATE", ratio=min(1, budget / len(t)), use_collapse_triangulate=True)
    made = arrays(ob.data)
    bpy.data.objects.remove(ob)
    return used(*made)


def ways(count):
    """Evenly spread directions."""
    i = np.arange(count) + .5
    up, turn = 1 - 2 * i / count, np.pi * (1 + 5 ** .5) * i
    out = np.sqrt(1 - up * up)
    return [Vector(w) for w in np.stack([out * np.cos(turn), out * np.sin(turn), up], 1)]


def visible(v, t, tree):
    """The triangles that can be seen from somewhere."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    normal, seen, around = unit(np.cross(b - a, c - a)), np.zeros(len(t), bool), ways(60)
    for i, (at, n) in enumerate(zip((a + b + c) / 3, normal)):
        at, n = Vector(at), Vector(n)
        start = at + n * .003
        seen[i] = any(tree.ray_cast(start, way, .7)[0] is None for way in around if way.dot(n) > .1)
    return seen


# --- Shapes that are made anew ---------------------------------------------

def corners(rings, closed=True):
    """Triangles between rings that have as many points each."""
    n, t = len(rings[0]), []
    for i in range(len(rings) - 1):
        for j in range(n if closed else n - 1):
            a, b = i * n + j, i * n + (j + 1) % n
            t += [(a, b, b + n), (a, b + n, a + n)]
    return np.vstack(rings), np.array(t)


def out(v, t):
    """Turns a closed shape's triangles so that they face out."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return v, t if np.einsum("ij,ij->", a - v.mean(0), np.cross(b - a, c - a)) > 0 else t[:, ::-1]


def turned(way, start, profile, sides, round_=(1, 1)):
    """A shape on a lathe: (along, radius) from one end to the other."""
    x = unit(np.cross(way, [0, 0, 1.]))
    y = np.cross(way, x)
    a = np.arange(sides) / sides * TAU
    circle = x * np.cos(a)[:, None] + y * np.sin(a)[:, None]
    return out(*corners([start + way * s + circle * max(r, .0004) for s, r in profile]))


def hat(columns, rows):
    """The surface under the plaits, on which they lie. Its edge is folded, so that it's thick."""
    v, _ = arrays(high["HatUnder"].data)
    grid = v[: len(v) // 2].reshape(120, 220, 3).astype(float)
    normal = unit(np.cross(np.roll(grid, -1, 1) - np.roll(grid, 1, 1), np.gradient(grid, axis=0)))
    grid += normal * np.sign(normal[60:, :, 2].mean()) * .0016
    grid[-1] += unit(grid[-1] - grid[-4]) * .005
    # The rows that keep the shape of its middle line best.
    line = np.stack([np.linalg.norm(grid - grid[:1].mean(1, keepdims=True), axis=2).mean(1), grid[:, :, 2].mean(1)], 1)
    keep = [0, 119]
    while len(keep) < rows:
        rough = np.stack([np.interp(np.arange(120), keep, line[keep, i]) for i in (0, 1)], 1)
        keep = sorted([*keep, int(np.argmax(np.linalg.norm(line - rough, axis=1)))])
    turn = np.round(np.arange(columns) * 220 / columns).astype(int)
    rings = [grid[i][turn] for i in keep]
    inward = unit(rings[-2] - rings[-1])
    v, t = corners([*rings, rings[-1] + inward * .010 - [0, 0, .0055]])
    v = np.vstack([v, grid[0].mean(0)])
    t = np.vstack([t, [(len(v) - 1, (i + 1) % columns, i) for i in range(columns)]])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    top = np.cross(b - a, c - a)[-columns:, 2].sum() > 0
    first = np.cross(b - a, c - a)[2 * columns * (rows - 2) : 2 * columns * (rows - 1), 2].sum() > 0
    t[:-columns] = t[:-columns] if first else t[:-columns][:, ::-1]
    t[-columns:] = t[-columns:] if top else t[-columns:][:, ::-1]
    return v, t


def feather(steps):
    """A strip along the quill, bent in the middle."""
    v, t = arrays(high["Feather"].data)
    quill = v[pieces(len(v), t) == 0]
    middle = quill.mean(0)
    way = np.linalg.svd(quill - middle, full_matrices=False)[2][0]
    s, at = (quill - middle) @ way, (v - middle) @ way
    stops = np.linspace(s.min(), s.max(), steps + 1)
    rings = []
    for stop in stops:
        c = quill[np.abs(s - stop) < .008].mean(0)
        near = v[np.abs(at - stop) < .010] - c
        flat = near - np.outer(near @ way, way)
        side = np.linalg.svd(flat, full_matrices=False)[2][0]
        side = side * np.sign(side[2])
        wide = np.percentile(flat @ side, [3, 97])
        rings.append(np.array([c + side * wide[0], c, c + side * wide[1]]))
    return corners(rings, closed=False)


def planks(steps):
    """Each board is a box, bent as it's warped."""
    v, t = arrays(high["Planks"].data)
    label, made = pieces(len(v), t), []
    for i in range(label.max() + 1):
        q = v[label == i].astype(float)
        c = q.mean(0)
        axes = np.linalg.svd((q - c)[::7], full_matrices=False)[2]
        q = (q - c) @ axes.T
        ends, rings = np.percentile(q[:, 0], [0, 100]) + [.003, -.003], []
        for s in np.linspace(*ends, steps + 1):
            here = q[np.abs(q[:, 0] - s) < .03]
            (u0, w0), (u1, w1) = np.percentile(here[:, 1:], [2, 98], axis=0)
            rings.append(c + np.array([(s, u0, w0), (s, u1, w0), (s, u1, w1), (s, u0, w1)]) @ axes)
        b, bt = corners(rings)
        n = len(b)
        made.append(out(b, np.vstack([bt, [(0, 2, 1), (0, 3, 2), (n - 4, n - 3, n - 2), (n - 4, n - 2, n - 1)]])))
    return joined(made)


def mallet(far):
    way, half = rigging.FACE, rigging.HALF
    hoop = [(.093, .0855), (.094, .0905), (.122, .0905), (.123, .0835)]
    side = [(half - .001, 0), (half - .004, .055), (half - .012, .077), *([] if far else hoop[::-1])]
    profile = [(-s, r) for s, r in side] + [(0, .0885)] + side[::-1]
    return turned(way, rigging.BIG, profile, 7 if far else 20)


def shaft(far):
    r = rigging.F.WOOD + .0004
    profile = [(-.190, 0), (-.188, .015), (-.165, .0245), (-.130, r), (.1455, r), (.147, r + .004), (.288, r + .004), (.2895, r),
               (.559, r), (.561, r + .004), (.599, r + .004), (.601, r), (.86, r + .001), (1.060, .0205), (1.066, 0)]
    if far:
        profile = [(-.188, .0), (-.165, .024), (.30, r), (1.062, .0205)]
    return turned(rigging.SHAFT, rigging.GRIP["R"], profile, 4 if far else 8)


def shirt():
    """What shows through the arms of the tunic when the shoulders move. The high-detail one has
    nothing there."""
    tunic = joined([source("Tunic")])
    v, t = fuse(*fuse(*tunic, .012, .150), .012, -.166)  # Closes the holes, and goes inside.
    middle = v[t].mean(1)
    t = t[(np.abs(middle[:, 0]) > .085) & (middle[:, 2] > 1.17) & (middle[:, 2] < 1.46)]
    return fewer(*used(v, t), 110)


def anew(far):
    return {"Hat": hat(16, 6) if far else hat(44, 10), "Feather": feather(2 if far else 7),
            "Planks": planks(1 if far else 3), "Mallet": mallet(far), "Shaft": shaft(far),
            "Shirt": shirt()}


# --- All shapes ------------------------------------------------------------

def unwrap(v, t, tag, margin):
    """A place in the texture for each corner."""
    ob = object_of("Unwrap", v, t)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.25, island_margin=0, area_weight=.3, scale_to_bounds=False)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    fine = np.array([FUSED[n][5] if n in FUSED else MADE[n][0] for n in NAMES])[tag[t[:, 0]]]
    uv = np.empty(len(t) * 6, np.float32)
    layer = ob.data.uv_layers[0].uv
    layer.foreach_get("vector", uv)
    layer.foreach_set("vector", (uv.reshape(-1, 6) * fine[:, None]).ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.data.uv_layers[0].uv.foreach_get("vector", uv)
    bpy.data.objects.remove(ob)
    return uv.reshape(-1, 3, 2)


def shapes(near=None):
    """Points, triangles, the number of a shape for each point, and places in the texture."""
    made = anew(near is not None)
    if near is not None:
        made["Shirt"] = fewer(*made["Shirt"], 24)
    if near is None:
        rough = dict(made)
        for name, (parts, voxel, grow, budget, *_) in FUSED.items():
            v, t = joined([source(n) for n in parts.split()])
            rough[name] = fewer(*(fuse(v, t, voxel, grow) if voxel else outside(v, t, name)), budget * 4)
        say("rough shapes")
        for name, (*_, budget, _, _, _, _) in FUSED.items():
            v, t = rough[name]
            if HIDES[name] is not None:
                others = joined([rough[n] for n in [name, *HIDES[name].split()]])
                t = t[visible(v, t, BVHTree.FromPolygons(others[0].tolist(), others[1].tolist()))]
            if name == "Skirt":  # Under the apron it would only come through.
                apron, middle = BVHTree.FromPolygons(*(x.tolist() for x in rough["Apron"])), v[t].mean(1)
                beside = [Vector((x, 0, z)) for x, z in ((0, 0), (.04, 0), (-.04, 0), (0, .04), (0, -.05))]
                t = t[[any(apron.ray_cast(Vector(p) + b - Vector((0, .02, 0)), Vector((0, 1, 0)), .10)[0] is None for b in beside)
                       for p in middle]]
            made[name] = fewer(*used(v, t), budget)
            if name.startswith("Sleeve"):  # Its top is further in, under the shoulder of the tunic.
                shoulder, elbow = (at[name[6]] for at in (rigging.SHOULDER, rigging.ELBOW))
                off = made[name][0] - shoulder
                made[name][0][:] -= (off * .16 * np.clip((.035 - off @ unit(elbow - shoulder)) / .05, 0, 1)[:, None]).astype(np.float32)
            if name.startswith("Trouser"):  # Slimmer under the skirt, so that it stays there.
                hip, knee = (at[name[7]] for at in (rigging.HIP, rigging.KNEE))
                off = made[name][0] - hip
                off = off - np.outer(off @ unit(knee - hip), unit(knee - hip))
                made[name][0][:] -= (off * (.16 * np.clip((made[name][0][:, 2:] - .63) / .08, 0, 1))).astype(np.float32)
            say(f"  {name}: {len(t)} of {len(rough[name][1])} seen, {len(made[name][1])} kept")
    else:
        for name in FUSED:
            mine = near["tag"][near["t"][:, 0]] == NAMES.index(name)
            v, t = used(near["v"], near["t"][mine])
            if name == "Rope":
                v, t = fuse(v, t, .012, .003)
            made[name] = fewer(v, t, FUSED[name][4])
    v, t = made["Apron"]  # Coarser cloth would cut into what is under it.
    made["Apron"] = v + np.array([0, .007 if near is None else .014, 0], np.float32), t
    v, t = joined([made[n] for n in NAMES])
    tag = np.concatenate([np.full(len(made[n][0]), i) for i, n in enumerate(NAMES)])
    say("far" if near else "near", f"{len(t):,} triangles:", ", ".join(f"{n} {len(made[n][1])}" for n in NAMES))
    return {"v": v, "t": t, "tag": tag, "uv": unwrap(v, t, tag, .004 if near else .0016)}


def whole(name, s, only=None):
    """The mesh for the game, or one shape of it."""
    v, t, uv = s["v"], s["t"], s["uv"]
    if only is not None:
        mine = s["tag"][t[:, 0]] == only
        (v, t), uv = used(v, t[mine]), uv[mine]
    ob = object_of(name, v, t)
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.astype(np.float32).ravel())
    ob.data.shade_smooth()
    # Sawn wood and the mallet have edges. Cloth and skin don't.
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    flat = unit(np.cross(b - a, c - a).astype(float))
    label = s["tag"][s["t"][:, 0]] if only is None else np.full(len(t), only)
    hard = np.isin(label, [NAMES.index(n) for n in ("Planks", "Mallet", "Hat")])
    normal = np.empty(len(t) * 9, np.float32)
    ob.data.corner_normals.foreach_get("vector", normal)
    normal = normal.reshape(-1, 3, 3)
    faces = {}
    for i in np.flatnonzero(hard):
        for p in t[i]:
            faces.setdefault(p, []).append(i)
    big = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    for i in np.flatnonzero(hard):
        limit = {"Planks": .8, "Hat": .7}.get(NAMES[label[i]], .5)
        for k, p in enumerate(t[i]):
            near = [j for j in faces[p] if flat[j] @ flat[i] > limit]
            normal[i, k] = unit((flat[near] * big[near, None]).sum(0))
    ob.data.normals_split_custom_set(normal.reshape(-1, 3))
    return ob


# --- Textures --------------------------------------------------------------

def show(what):
    """Makes the high-detail materials glow with what is to be baked.

    "color" is the base colour. "extra" has roughness in red, metal in green, and in blue
    whether there is anything here: 1, or a half for what is made of hairs.
    """
    for m in {ob.data.materials[0] for ob in high.values()}:
        m.cycles.emission_sampling = "NONE"  # Or each triangle counts as a lamp.
        tree = m.node_tree
        shader = tree.nodes["Principled BSDF"]

        def feed(name, to):
            socket = shader.inputs[name]
            if socket.links:
                tree.links.new(socket.links[0].from_socket, to)
            else:
                to.default_value = socket.default_value

        glow = tree.nodes.new("ShaderNodeEmission")
        if what == "color":
            feed("Base Color", glow.inputs["Color"])
        else:
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            feed("Metallic", both.inputs["Green"])
            both.inputs["Blue"].default_value = .5 if m.name in ("Hair", "Feather") else 1
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def bake(low, sources, reach, kind):
    for ob in [*sources, low]:
        ob.hide_render = False
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [*sources, low]:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.bake(type=kind, use_clear=False, margin=0, use_selected_to_active=bool(sources),
                        cage_extrusion=reach, max_ray_distance=reach * 2.4, normal_space="TANGENT")
    for ob in sources:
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
    result = levels[-1][0]
    for color, weight in levels[-2::-1]:
        result = color + result.repeat(2, 0).repeat(2, 1) * (1 - weight)
    return result.reshape(size * size, -1)


def parts_of(s, m):
    """Each shape by itself, to bake onto."""
    parts = {}
    for i, name in enumerate(NAMES):
        ob = parts[name] = whole("Low" + name, s, i)
        ob.data.materials.append(m)
        ob.hide_render = True
    return parts


def bake_near(m):
    shirt_ = high["Shirt"] = whole("Shirt", near_shapes, NAMES.index("Shirt"))
    shirt_.data.materials.append(high["SleeveLeft"].data.materials[0])
    for ob in high.values():
        ob.hide_render = True
        for n in ob.data.materials[0].node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION":
                n.only_local = True  # The low mesh isn't there to cast shade.
        v, t = arrays(ob.data)  # Shading that looks for hollows needs to know which side is out.
        if np.einsum("ij,ij->", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])) < 0:
            ob.data.flip_normals()
            say("turned", ob.name)
    parts = parts_of(near_shapes, m)

    def each(look):
        if look != "normal":
            show(look)
        for name, low in parts.items():
            looks = " ".join(FUSED[name][::7]) if name in FUSED else MADE[name][2]
            reach = FUSED[name][6] if name in FUSED else MADE[name][1]
            bake(low, [high[n] for n in looks.split()], reach, "NORMAL" if look == "normal" else "EMIT")
            low.hide_render = True

    def shade():
        """How open each place is, among all the shapes."""
        tree = m.node_tree
        glow, open_ = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeAmbientOcclusion")
        open_.samples, open_.inputs["Distance"].default_value = 24, .30
        tree.links.new(open_.outputs["Color"], glow.inputs[0])
        tree.links.new(glow.outputs[0], output(tree))
        for low in parts.values():
            low.hide_render = False
        for low in parts.values():
            bake(low, [], 0, "EMIT")
        tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
        tree.nodes.remove(glow), tree.nodes.remove(open_)

    images = images_of(m, {look: lambda look=look: each(look) for look in ("normal", "color", "extra")}
                       | {"open": shade}, SIZE)
    for low in parts.values():
        bpy.data.objects.remove(low)
    known = images["extra"][:, 2] > .25
    images["normal"][~known] = .5, .5, 1
    return {look: x if look == "normal" else filled(x, known if look != "open" else x.sum(1) > 0, SIZE)
            for look, x in images.items()}


def bake_far(m):
    """The far one takes its look from the near one, which is much quicker."""
    parts, tree = parts_of(far_shapes, m), near_look.node_tree
    sources = parts_of(near_shapes, near_look)
    glow, picture = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeTexImage")
    tree.links.new(picture.outputs[0], glow.inputs[0])

    def each(look):
        picture.image = bpy.data.images.new("Near", SIZE, SIZE, float_buffer=True)
        picture.image.colorspace_settings.name = "Non-Color"
        picture.image.pixels.foreach_set(np.c_[near_images[look], np.ones(SIZE * SIZE)].astype(np.float32).ravel())
        tree.links.new(glow.outputs[0], output(tree))
        for name, low in parts.items():
            bake(low, [sources[name]], .04, "EMIT")
            low.hide_render = True

    images = images_of(m, {look: lambda look=look: each(look) for look in ("color", "extra", "open")}, FAR_SIZE)
    tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
    tree.nodes.remove(glow), tree.nodes.remove(picture)
    for low in [*parts.values(), *sources.values()]:
        bpy.data.objects.remove(low)
    known = images["extra"][:, 2] > .25
    return {look: filled(x, known, FAR_SIZE) for look, x in images.items()}


def cached(name, make):
    kept = os.path.join(WORK, name + ".npz") if WORK else None
    if kept and os.path.exists(kept):
        return dict(np.load(kept))
    made = make()
    if kept:
        np.savez_compressed(kept, **made)
    return made


def material_of(name):
    m = bpy.data.materials.new("Fordwright" + name)
    m.use_nodes = True
    return m


def finish(m, images, size):
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    hairs = np.clip(2 - 2 * images["extra"][:, 2:3], 0, 1)
    rough = np.zeros_like(images["extra"])
    rough[:, 1] = np.clip(images["extra"][:, 0], .28, 1)  # glTF keeps it in green,
    rough[:, 1] = np.maximum(rough[:, 1], .72 * hairs[:, 0])  # Single hairs would glitter from afar.
    rough[:, 2] = np.clip(images["extra"][:, 1], 0, 1)  # and metal in blue.
    color = np.clip(images["color"], 0, 1)
    light = color @ [.21, .72, .07]
    color = np.maximum(light[:, None] + (color - light[:, None]) * 1.12, 0)
    color *= .50 + .50 * images["open"][:, :1]  # Shade between its parts, which the game doesn't have.

    def texture(name, pixels, srgb, half=False):
        n = tree.nodes.new("ShaderNodeTexImage")
        if half:  # Roughness doesn't need the detail.
            pixels = pixels.reshape(size // 2, 2, size // 2, 2, -1).mean((1, 3))
            pixels = pixels.reshape(-1, pixels.shape[-1])
        n.image = saved(f"{m.name}_{name}", pixels, srgb, size // 2 if half else size)
        return n.outputs[0]

    tree.links.new(texture("color", color, True), shader.inputs["Base Color"])
    tree.nodes.active = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", rough, False, True), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])
    if "normal" not in images:
        return
    bend = tree.nodes.new("ShaderNodeNormalMap")
    normal = images["normal"] * 2 - 1
    normal[normal[:, 2] < 0] *= -1  # Straws and barbs that were seen from behind.
    normal[:, 2] = np.maximum(normal[:, 2], .25)
    normal = unit(normal * (1 - hairs * .65) + np.array([0, 0, 1]) * hairs * .65)
    tree.links.new(texture("normal", normal * .5 + .5, False), bend.inputs["Color"])
    tree.links.new(bend.outputs[0], shader.inputs["Normal"])


# --- The file --------------------------------------------------------------

setup_cycles()
near_shapes = cached("shapesNear", shapes)
far_shapes = cached("shapesFar", lambda: shapes(near_shapes))
near_look, far_look = material_of("Near"), material_of("Far")
if SIZE:
    near_images = cached(f"bakesNear{SIZE}", lambda: bake_near(near_look))
for ob in high.values():
    bpy.data.meshes.remove(ob.data)  # From memory only: this file is never saved.
if SIZE:
    far_images = cached(f"bakesFar{SIZE}", lambda: bake_far(far_look))
    finish(near_look, near_images, SIZE)
    finish(far_look, far_images, FAR_SIZE)
rig = rigging.make_rig()
made = []
for name, s, look in ("Near", near_shapes, near_look), ("Far", far_shapes, far_look):
    made.append(whole(name, s))
    made[-1].data.materials.append(look)
    rigging.attach(rig, made[-1], np.array(NAMES)[s["tag"]])
bpy.ops.object.select_all(action="DESELECT")
for ob in [rig, *made]:
    ob.select_set(True)
rigging.animate(rig)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                          export_tangents=False, export_image_format="JPEG", export_image_quality=88,
                          export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True)
say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
if WORK:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
