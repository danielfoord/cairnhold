"""Derives the game's Marshal from the source model, which stays as it is. Run it with Blender 5.3:

    blender -b SOURCE.blend -P art/marshal/export.py -- OUT.glb [WORK_FOLDER [TEXTURE_SIZE]]

A work folder gets the textures, a report and a .blend of the result. It also keeps the raw bakes, which
take minutes: delete *.npz after a change to the source model. A size of 0 bakes nothing, which is enough
to pose with.

GAME_LOW gets a near mesh of at most 16,000 triangles and a far one of less than half. What was made as a
grid of quads is taken from its finest level at fewer rows and columns, so that near and far have the same
places in the texture. Limbs share theirs from left to right. Normals, colours, how open and how thick each
place is are baked from high to low, for each part only from what it was made of, with a cage around it.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.kdtree import KDTree  # noqa: E402

import rig as rigging  # noqa: E402
import skeleton  # noqa: E402
from bake import output, saved, setup_cycles  # noqa: E402
from kit import say, unit  # noqa: E402
from plates import tube  # noqa: E402
from tools import mine, normals, points, ramp, uv_of_points  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
OUT, WORK = args[0], args[1] if len(args) > 1 else None
SIZE = int(args[2]) if len(args) > 2 else 2048
LAID = SIZE or 1024  # Places are laid out even if nothing is baked.
GAP = 7  # Pixels between two parts in the texture.
MOST = 16000
MIRROR = np.array([-1., 1, 1])
N = "Marshal_"

# What is a grid: columns and rows near and far, how much room it gets in the texture, and how far
# out the cage is. The first name that fits counts.
GRIDS = {
    "Breastplate": ((13, 11), (7, 5), 1.3, .022), "Backplate": ((9, 7), (5, 4), .8, .012), "Fauld_": ((13, 3), (9, 2), 1., .012),
    "Gorget_": ((13, 3), (7, 2), 1., .010), "Pauldron_Lame_": ((9, 3), (5, 2), 1., .009), "Pauldron": ((11, 9), (7, 5), 1.1, .012),
    "Rerebrace": ((9, 4), (7, 2), .9, .008), "Couter_Fan": ((9, 4), (5, 2), 1., .008), "Couter": ((9, 8), (5, 4), 1., .012),
    "Vambrace": ((11, 6), (7, 3), 1.1, .010), "Gauntlet_Cuff": ((11, 4), (7, 2), 1., .010), "Cuisse": ((11, 8), (7, 4), 1., .010),
    "Tasset": ((7, 7), (5, 3), 1., .010), "Poleyn_Upper": ((9, 3), (5, 2), 1., .008), "Poleyn_Lower": ((9, 3), (5, 2), 1., .008),
    "Poleyn_Fan": ((9, 4), (5, 2), 1., .008), "Poleyn": ((9, 8), (5, 4), 1., .012), "Greave": ((11, 8), (7, 4), 1., .010),
    "Sabaton_Heel": ((9, 3), (5, 2), .8, .008), "Sabaton_6": ((9, 5), (5, 3), .9, .008), "Sabaton_": ((9, 3), (5, 2), .9, .007),
    "Helm_Bowl": ((15, 13), (9, 7), 1.5, .012), "Helm_Beak": ((5, 7), (3, 4), 1.6, .010), "Helm_Cheek": ((7, 9), (4, 4), 1.5, .010),
    "Helm_Tail_": ((13, 3), (7, 2), 1.1, .010), "Cloak": ((25, 15), (11, 6), .62, .030), "Tabard_": ((7, 9), (3, 4), .95, .014),
    "Mail_Skirt": ((25, 6), (13, 3), .75, .012), "Mantle_Lining": ((27, 7), (19, 5), .85, .045),
}
ALSO = {  # What else there is to see on a part.
    "Breastplate": ["Breastplate_Trim", "Baldric", "Fittings", "Mantle_Clasps"], "Mantle_Lining": ["Mantle"],
    "Fauld_1": ["Fauld_1_Trim", "Baldric", "Fittings"], "Helm_Bowl": ["Helm_Bowl_Trim"],
}
BOWL = np.array([0, .08, .17, .26, .34, .41, .465, .5])  # Columns of the bowl, closer together at the comb.

rig = bpy.data.objects[N + "Rig"]
skeleton.put(rig, None)
high = {ob.name: ob for ob in bpy.data.collections["SOURCE_HIGH"].objects}
low_home = bpy.data.collections["GAME_LOW"]
for ob in list(low_home.objects):  # From an earlier run.
    bpy.data.objects.remove(ob)
bpy.context.view_layer.update()


# --- Shapes ------------------------------------------------------------------------------------

ISLANDS = {}  # How much room each has in the texture, in metres on him.


class Piece:
    """Some triangles of one island. `uv` has a place from 0 to 1 in the island for each corner."""

    def __init__(self, name, v, t, uv, sources, reach=.01, pair=False, island=None, bake=True, ties=None):
        self.name, self.v, self.t, self.uv = name, np.asarray(v, float), np.asarray(t, int), np.asarray(uv, float)
        self.sources, self.reach, self.pair, self.bake = sources, reach, pair, bake
        self.island, self.ties = island or name, ties or sources[:1]


def finest(name, drop=("SOLIDIFY", "ARMATURE")):
    """A copy of an object at its finest level, without some of its modifiers."""
    ob = high[name].copy()
    low_home.objects.link(ob)
    for m in list(ob.modifiers):
        if m.type in drop:
            ob.modifiers.remove(m)
        elif m.type == "MULTIRES":
            m.levels = m.total_levels
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    return mesh


def faces_of(rows, columns, loop=False):
    i, j = np.arange(rows - 1)[:, None] * columns, np.arange(columns if loop else columns - 1)[None]
    k = (j + 1) % columns
    q = np.stack([i + j, i + k, i + columns + k, i + columns + j], -1).reshape(-1, 4)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def strip_uv(rows, columns, us=None, vs=None, loop=False):
    """Places for the corners of `faces_of`. A loop goes on to 1 after its last column."""
    n = columns + loop
    us = np.linspace(0, 1, n) if us is None else us
    vs = np.linspace(0, 1, rows) if vs is None else vs
    i, j = np.arange(rows - 1)[:, None] * 1, np.arange(n - 1)[None]
    at = lambda a, b: np.stack(np.broadcast_arrays(np.asarray(us)[b], np.asarray(vs)[a]), -1).reshape(-1, 2)
    q = np.stack([at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)], 1)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def facing(v, t, uv, way):
    """Turns triangles so that they look where the points do."""
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    if (n * way[t].mean(1)).sum() < 0:
        return t[:, ::-1], uv[:, ::-1]
    return t, uv


def grids(far):
    out = []
    for name, ob in high.items():
        short = name[len(N):]
        key = next((k for k in GRIDS if short.startswith(k)), None)
        if "grid" not in ob or key is None or short.endswith("_L"):
            continue
        near_size, far_size, room, reach = GRIDS[key]
        columns, rows = far_size if far else near_size
        mesh = FINE.setdefault(name, finest(name))
        p, n, uv = points(mesh), normals(mesh), uv_of_points(mesh)
        base = ob["grid"]
        level = next(m.total_levels for m in ob.modifiers if m.type == "MULTIRES")
        R, C = ((k - 1) * 2 ** level + 1 for k in base)
        assert len(p) == R * C, name
        size = np.ptp(uv, axis=0)
        cell = np.round((uv - uv.min(0)) / size * [C - 1, R - 1]).astype(int)
        order = np.argsort(cell[:, 1] * C + cell[:, 0])
        p, n = p[order].reshape(R, C, 3), n[order].reshape(R, C, 3)
        us, vs = np.linspace(0, 1, columns), np.linspace(0, 1, rows)
        if key == "Helm_Bowl":
            us = np.r_[BOWL, 1 - BOWL[-2::-1]]
            us = us[[0, 2, 4, 6, 7, 8, 10, 12, 14]] if far else us
        ui, vi = np.round(us * (C - 1)).astype(int), np.round(vs * (R - 1)).astype(int)
        v, way = p[np.ix_(vi, ui)].reshape(-1, 3), n[np.ix_(vi, ui)].reshape(-1, 3)
        if key == "Mantle_Lining":  # Just below the feathers.
            v = v + way * .007
        t, at = facing(v, faces_of(rows, columns), strip_uv(rows, columns, us, vs), way)
        side = short.endswith("_R")
        plain = short[:-2] if side else short
        ISLANDS[plain] = tuple(size * ob["metres"] * room)
        others = [x + "_R" if side else x for x in ALSO.get(plain, [plain + "_Trim"])]
        out.append(Piece(plain, v, t, at, [name] + [N + x for x in others if N + x in high], reach, side))
    return out


FINE = {}


def solid_tree(names):
    v, f, count = [], [], 0
    for name in names:
        p = points(high[name].data)
        v.append(p)
        f += [[i + count for i in q.vertices] for q in high[name].data.polygons]
        count += len(p)
    return BVHTree.FromPolygons(np.concatenate(v).tolist(), f)


def seen(v, t, trees, least, far=1.3, count=70):
    """Which triangles can be seen from somewhere, past everything in `trees`."""
    i = np.arange(count) + .5
    up, turn = 1 - 2 * i / count, np.pi * (1 + 5 ** .5) * i
    ways = np.stack([np.sqrt(1 - up * up) * np.cos(turn), np.sqrt(1 - up * up) * np.sin(turn), up], 1)
    c = v[t].mean(1)
    n = unit(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]))
    good = np.zeros(len(t), bool)
    for k in range(len(t)):
        open_ = ways[ways @ n[k] > .12]
        free = np.mean([all(tree.ray_cast(Vector(c[k] + n[k] * .003), Vector(w), far)[0] is None for tree in trees) for w in open_])
        good[k] = free > least
    return np.isin(t, t[good]).any(1)  # And those around them, or there would be gaps when he moves.


def fewer(v, t, uv, budget):
    """Merges points until so many triangles are left. Places in the texture stay where they are."""
    mesh = bpy.data.meshes.new("Fewer")
    mesh.from_pydata(v.tolist(), [], t.tolist())
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.astype(np.float32).ravel())
    ob = bpy.data.objects.new("Fewer", mesh)
    low_home.objects.link(ob)
    if budget < len(t):
        m = ob.modifiers.new("Decimate", "DECIMATE")
        m.ratio, m.use_collapse_triangulate = budget / len(t), True
    bpy.context.view_layer.update()
    made = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    bpy.data.objects.remove(ob)
    made.calc_loop_triangles()
    loops = np.array([x.loops[:] for x in made.loop_triangles])
    at = np.empty(len(made.loops) * 2, np.float32)
    made.uv_layers[0].uv.foreach_get("vector", at)
    corner = np.empty(len(made.loops), np.int32)
    made.loops.foreach_get("vertex_index", corner)
    out = points(made), corner[loops], at.reshape(-1, 2)[loops].astype(float)
    bpy.data.meshes.remove(made)
    return out


def skin_of(name, good):
    """The base quads of something with MPFB's own shape, at their places on the finest level, as triangles."""
    base = high[name].data
    p = points(finest(name))[:len(base.vertices)]
    assert np.linalg.norm(p - points(base), axis=1).max() < .025, name
    base.calc_loop_triangles()
    loops = np.array([x.loops[:] for x in base.loop_triangles])
    corner = np.empty(len(base.loops), np.int32)
    base.loops.foreach_get("vertex_index", corner)
    at = np.empty(len(base.loops) * 2, np.float32)
    base.uv_layers[0].uv.foreach_get("vector", at)
    t, uv = corner[loops], at.reshape(-1, 2)[loops].astype(float)
    keep = good(p[t].mean(1))
    return p, t[keep], uv[keep]


def closer(uv):
    """Moves the separate scraps of a texture, in metres, together. What can't be seen left holes between them."""
    cell, corners = .004, np.unique(np.round(uv.reshape(-1, 2), 6), axis=0, return_inverse=True)[1].reshape(-1, 3)
    scrap = np.arange(corners.max() + 1)
    while True:  # Each corner takes the lowest number of those it is joined to.
        least, after = scrap[corners].min(1), scrap.copy()
        for k in range(3):
            np.minimum.at(after, corners[:, k], least)
        if (after == scrap).all():
            break
        scrap = after
    scrap, shapes_ = scrap[corners[:, 0]], []
    for k in np.unique(scrap):
        at = uv[scrap == k]
        low = at.reshape(-1, 2).min(0)
        i, j = (np.floor((f(1) - low) / cell).astype(int) for f in (at.min, at.max))
        mask = np.zeros(j.max(0) + 4, bool)
        for (x, y), (x2, y2) in zip(i, j):
            mask[x:x2 + 4, y:y2 + 4] = True  # With room around it.
        shapes_.append((k, low, mask))
    shapes_.sort(key=lambda x: -x[2].sum())
    best = None
    widest = max(x[2].shape[0] for x in shapes_)
    for wide in range(widest, widest * 2, 4):
        used, places, top = np.zeros((wide, 2000), bool), {}, 0
        for k, low, mask in shapes_:
            w, h = mask.shape
            x, y = next((x, y) for y in range(2000 - h) for x in range(wide - w + 1) if not (used[x:x + w, y:y + h] & mask).any())
            used[x:x + w, y:y + h] |= mask
            places[k], top = np.array([x, y]) * cell - low, max(top, y + h)
        if best is None or wide * top < best[0]:
            best = wide * top, places
    return uv + np.array([best[1][k] for k in scrap])[:, None]


def island(name, v, t, uv, room):
    """Gives it a place in the texture that is as large as it is on him, and returns the corners in that."""
    edge = lambda a: np.linalg.norm(a[:, 1] - a[:, 0], axis=1).sum()
    uv = closer(uv * edge(v[t]) / edge(uv))
    low, size = uv.reshape(-1, 2).min(0), np.ptp(uv.reshape(-1, 2), axis=0)
    ISLANDS[name] = tuple(size * room)
    return (uv - low) / size


def only_used(v, t):
    used, t = np.unique(t, return_inverse=True)
    return v[used], t.reshape(-1, 3)


def bodies():
    """Head, hands and what shows of the clothes, as (near, far) pieces."""
    plates = [n for n, ob in high.items() if ob.get("kind") == "plate"]
    out = []
    # Clothes, where the plates leave something to see. Only the right half: the left one is the same.
    v, t, uv = skin_of(N + "Mail", lambda c: c[:, 0] > 0)
    own = BVHTree.FromPolygons(v.tolist(), t.tolist())
    good = seen(v, t, [solid_tree([n for n in plates if "Helm" not in n]), own], .05)
    armpit = np.array(next(ob for ob in bpy.data.objects if ob.type == "ARMATURE").data.bones["upperarm_r"].head_local) + [0, 0, -.05]
    good |= np.linalg.norm(v[t].mean(1) - armpit, axis=1) < .13  # It shows when he raises his arm.
    t, uv = t[good], uv[good]
    uv = island("Mail", v, t, uv, .62)
    some = [fewer(*only_used(v, t), uv, k) for k in (900, 220)]
    out.append([Piece("Mail", *x, [N + "Mail"], .012, True) for x in some])
    # A hand in its gauntlet.
    v, t, uv = skin_of(N + "Gloves", lambda c: c[:, 0] > 0)
    tree = solid_tree([n for n in plates if n.startswith((N + "Gauntlet_Hand", *(N + "Gauntlet_" + f for f in ("Index", "Middle", "Ring", "Pinky", "Thumb")))) and n.endswith("_R")])
    good = seen(v, t, [solid_tree([N + "Gauntlet_Cuff_R", N + "Vambrace_R"])], .05)
    t, uv = t[good], uv[good]
    uv = island("Hand", v, t, uv, 1.)
    v, t = only_used(v, t)
    some = []
    for budget in (680, 150):
        q, f, at = fewer(v, t, uv, budget)
        n = corner_normals(q, f)
        for i in range(len(q)):  # Out to the plates.
            hit = tree.ray_cast(Vector(q[i]), Vector(n[i]), .014)
            if hit[0] is not None:
                q[i] = np.array(hit[0]) + n[i] * .0008
        some.append((q, f, at))
    sources = [N + "Gloves"] + [n for n in high if n.startswith((N + "Gauntlet_")) and "Cuff" not in n and "_R" in n]
    out.append([Piece("Hand", *x, sources, .010, True) for x in some])
    # His head, where the helm leaves something to see, with the beard as part of its shape.
    v, t, uv = skin_of(N + "Head", lambda c: c[:, 0] < 9)
    hairy = np.array([a.value for a in high[N + "Head"].data.attributes["stubble"].data]) if "stubble" in high[N + "Head"].data.attributes else np.zeros(len(v))
    helm = solid_tree([n for n in plates if "Helm" in n or "Gorget" in n])
    good = seen(v, t, [helm, BVHTree.FromPolygons(v.tolist(), t.tolist())], .02, .35)
    n = corner_normals(v, t)
    down = ramp(-v[:, 2], -v[hairy > .5][:, 2].max(), -v[hairy > .5][:, 2].min()) if (hairy > .5).any() else 0
    v = v + n * (hairy * (.0035 + .0075 * down))[:, None]
    t, uv = t[good], uv[good]
    uv = island("Head", v, t, uv, 2.3)
    some = [fewer(*only_used(v, t), uv, k) for k in (1500, 260)]
    out.append([Piece("Head", *x, [N + "Head", "Ribbons"], .016) for x in some])
    # Eyes: the front of a ball.
    near, far = [], []
    ball = points(high[N + "Eyes"].data)
    right = ball[ball[:, 0] > 0]
    c = (right.max(0) + right.min(0)) / 2
    r = np.ptp(right[:, 2]) / 2
    ISLANDS["Eye"] = (r * 2 * 2.6,) * 2
    for sides, rings, home in ((12, 4, near), (6, 2, far)):
        a, b = np.meshgrid(np.arange(sides) / sides * 2 * np.pi, np.radians(np.linspace(4, 76, rings)))
        way = np.stack([np.sin(b) * np.cos(a), np.cos(b), np.sin(b) * np.sin(a)], -1).reshape(-1, 3)
        q = np.concatenate([c + way * r, [c + [0, r, 0]]])
        f = np.concatenate([faces_of(rings, sides, True), [[len(q) - 1, (i + 1) % sides, i] for i in range(sides)]])
        flat = np.concatenate([way[:, [0, 2]], [[0, 0]]]) * .5 + .5
        f, at = facing(q, f, flat[f], np.concatenate([way, [[0, 1, 0]]]))
        home.append(Piece("Eye", q, f, at, [N + "Eyes"], .003, True))
    out.append([near[0], far[0]])
    return out


def corner_normals(v, t):
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    return unit(out)


def ribbons():
    """Beard and brows as thin flat blades, because only meshes can be baked from."""
    v, f, tone, count = [], [], [], 0
    for name, every, wide in (("Beard", 1, .00042), ("Brows", 1, .00016)):
        data = bpy.data.objects[N + name].data
        p = np.empty(len(data.points) * 3, np.float32)
        data.points.foreach_get("position", p)
        each = data.curves[0].points_length
        line = p.reshape(-1, each, 3).astype(float)[::every, :: 2]
        k = line.shape[1]
        middle = np.array([0, 0.03, line[..., 2].mean()])
        out = unit(line - middle)
        side = unit(np.cross(np.gradient(line, axis=1), out)) * (wide * np.linspace(1, .25, k))[None, :, None]
        q = np.stack([line - side, line + side], 2).reshape(-1, 3)
        i = (np.arange(len(line))[:, None] * k * 2 + np.arange(k - 1)[None] * 2).ravel() + count
        f.append(np.stack([i, i + 1, i + 3, i + 2], 1))
        v.append(q)
        tone.append(np.repeat(np.random.default_rng(5).random(len(line)), k * 2))
        count += len(q)
    v, f = np.concatenate(v), np.concatenate(f)
    mesh = mine(bpy.data.meshes.new("Ribbons"))
    mesh.from_pydata(v.tolist(), [], f.tolist())
    mesh.attributes.new("tone", "FLOAT", "POINT").data.foreach_set("value", np.concatenate(tone).astype(np.float32))
    ob = mine(bpy.data.objects.new("Ribbons", mesh))
    low_home.objects.link(ob)
    m = mine(bpy.data.materials.new("Ribbons"))
    m.use_nodes = True
    tree = m.node_tree
    at, colors = tree.nodes.new("ShaderNodeAttribute"), tree.nodes.new("ShaderNodeValToRGB")
    at.attribute_name = "tone"
    colors.color_ramp.elements[0].color, colors.color_ramp.elements[1].color = (.022, .012, .007, 1), (.085, .048, .028, 1)
    grey = colors.color_ramp.elements.new(.95)
    grey.color = .085, .048, .028, 1
    colors.color_ramp.elements[2].color = .26, .22, .19, 1
    tree.links.new(at.outputs["Fac"], colors.inputs[0])
    tree.links.new(colors.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
    tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .55
    mesh.materials.append(m)
    high["Ribbons"] = ob


CLASSES = {}  # A feather of each sort, by island, and which object and which of its feathers that is.


def feathers(far):
    """Each feather as a few triangles. They share the places of some that were picked out."""
    out = []
    sorts = (("Mantle", ["Mantle"], 9, 1.9), ("Wing", ["Helm_Wing_R", "Helm_Wing_L"], 8, 1.6), ("Plume", ["Helm_Plumes_R", "Helm_Plumes_L"], 1, 1.4))
    for kind, names, count, room in sorts:
        every = []
        for name in names:
            ob = high[N + name]
            rows, columns = ob["grid"]
            p = points(ob.data).reshape(-1, rows, columns, 3)
            tone = np.array([a.value for a in ob.data.attributes["tone"].data]).reshape(len(p), -1)[:, 0]
            long = np.linalg.norm(p[:, -1, columns // 2] - p[:, 0, columns // 2], axis=1)
            every += [(N + name, i, p[i], tone[i], long[i]) for i in range(len(p))]
        sign = np.array([x[3] + (x[4] * 6 if kind == "Wing" else 0) for x in every])
        rank = np.argsort(np.argsort(sign)) * count // len(sign)
        for k in range(count):
            i = np.flatnonzero(rank == k)
            i = i[np.argsort(sign[i])[len(i) // 2]]
            CLASSES.setdefault(f"{kind}{k}", every[i][:2])
        # Far away, the lining has the picture of the mantle, and only its hem needs feathers.
        low = np.array([x[2][-1, :, 2].mean() for x in every])
        for j, (name, i, p, tone, long) in enumerate(every):
            if far and kind == "Mantle" and (tone < .42 or j % 2):
                continue
            if far and kind == "Wing" and long < .22:
                continue
            rows, columns = p.shape[:2]
            mid = p[:, columns // 2]
            half = np.linalg.norm(p[:, -1] - p[:, 0], axis=1) / 2
            widest = half.max() * 1.04
            shares = (0, .45, 1.) if far else (0, .34, .80, 1.) if kind != "Plume" else (0, .25, .5, .75, 1.)
            at = np.array(shares) * (rows - 1)
            line = np.stack([np.interp(at, np.arange(rows), mid[:, a]) for a in range(3)], 1)
            side = unit(np.stack([np.interp(at, np.arange(rows), (p[:, -1] - p[:, 0])[:, a]) for a in range(3)], 1))
            w = np.interp(at, np.arange(rows), half) * 1.04
            w[1:-1] = np.maximum(w[1:-1], widest * .93)
            w[-1] = widest * .24
            big = 1.25 if far else 1.
            v = np.stack([line - side * w[:, None] * big, line + side * w[:, None] * big], 1).reshape(-1, 3)
            us = np.stack([.5 - .5 * w / widest, .5 + .5 * w / widest], 1)
            q = faces_of(len(at), 2)
            place = np.stack([us.ravel(), np.repeat(shares, 2)], 1)
            key = f"{kind}{rank[j]}"
            way = np.repeat(unit(np.cross(np.gradient(line, axis=0), side)), 2, 0)
            t, uv = facing(v, q, place[q], way if kind != "Mantle" else way * np.sign((way * (v - v.mean(0) * [0, 1, 0] - [0, 0, 1.2])).sum()))
            bake = CLASSES[key] == (name, i) and not far
            out.append(Piece(f"{kind}_{name}_{i}", v, t, uv, ["Feather_" + key], .012, island=key, bake=bake, ties=[name]))
            if bake:
                ISLANDS[key] = (widest * 2 * room, long * room)
                one_feather("Feather_" + key, high[name], i, rows * columns)
    return out


def one_feather(name, ob, i, each):
    """One of an object's feathers by itself, with the same material."""
    source = ob.data
    first = i * each
    f = [[k - first for k in q.vertices] for q in source.polygons if first <= q.vertices[0] < first + each]
    mesh = mine(bpy.data.meshes.new(name))
    mesh.from_pydata(points(source)[first:first + each].tolist(), [], f)
    for key, kind, field in (("barb", "FLOAT_VECTOR", "vector"), ("rest", "FLOAT_VECTOR", "vector"), ("tone", "FLOAT", "value")):
        wide = 3 if field == "vector" else 1
        a = np.empty(len(source.vertices) * wide, np.float32)
        source.attributes[key].data.foreach_get(field, a)
        mesh.attributes.new(key, kind, "POINT").data.foreach_set(field, a.reshape(-1, wide)[first:first + each].ravel())
    mesh.shade_smooth()
    mesh.materials.append(source.materials[0])
    new = mine(bpy.data.objects.new(name, mesh))
    low_home.objects.link(new)
    m = new.modifiers.new("Subdivision", "SUBSURF")
    m.levels = m.render_levels = 2
    high[name] = new


def parts(name):
    """The things that one object was put together from, as grids of points."""
    p, first, shapes = points(high[N + name].data), 0, list(high[N + name]["shapes"])
    for rows, columns in zip(shapes[::2], shapes[1::2]):
        yield p[first:first + rows * columns].reshape(rows, columns, 3)
        first += rows * columns


def pipe(name, p, rows, columns, sources, room, reach, out, closed=True, size=None, inside=False):
    """Some rows and columns of a pipe."""
    rows, columns = np.asarray(rows), np.asarray(columns)
    v = p[np.ix_(rows, columns)].reshape(-1, 3)
    n = len(columns)
    vs = rows / max(rows.max(), 1) if size is None else size
    t, uv = faces_of(len(rows), n, closed), strip_uv(len(rows), n, np.append(columns, p.shape[1]) / p.shape[1] if closed else None, vs, closed)
    way = v - np.repeat(p[rows].mean(1), n, 0)
    t, uv = facing(v, t, uv, -way if inside else way)
    if name not in ISLANDS:
        girth = np.linalg.norm(np.diff(p[rows], axis=1), axis=2).sum(1).max()
        ISLANDS[name] = girth * room, np.linalg.norm(np.diff(p[rows].mean(1), axis=0), axis=1).sum() * room
    out.append(Piece(name, v, t, uv, [N + s for s in sources], reach))
    return out[-1]


def disc(name, c, n, size, high_, sides, sources, out, pair=False, room=1.4):
    n = unit(np.asarray(n, float))
    x = unit(np.cross(n, [0, 0, 1.]))
    y = np.cross(n, x)
    a = np.arange(sides) / sides * 2 * np.pi
    ring = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y
    v = np.concatenate([c + ring * size, c + ring * size * .62 + n * high_ * .75, [c + n * high_]])
    flat = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1), np.stack([np.cos(a), np.sin(a)], 1) * .62, [[0, 0]]]) * .5 + .5
    t = np.concatenate([faces_of(2, sides, True), [[sides + i, sides + (i + 1) % sides, 2 * sides] for i in range(sides)]])
    t, uv = facing(v, t, flat[t], np.broadcast_to(n, v.shape) + np.concatenate([ring, ring, [n]]) * .2)
    ISLANDS[name] = (size * 2 * room,) * 2
    out.append(Piece(name, v, t, uv, [N + s for s in sources], .012, pair))


def things(far):
    """What he carries, and what is round."""
    out = []
    pick = lambda n, k: np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))
    turn = lambda n, k: np.arange(k) * n // k
    # The horn: outside, and a part of the inside.
    rows, sides = high[N + "Horn"]["grid"]
    p = points(high[N + "Horn"].data).reshape(rows, sides, 3)
    pipe("Horn", p[:41], pick(41, 7 if far else 15), turn(sides, 5 if far else 10), ["Horn", "Horn_Bands"], 1., .010, out)
    pipe("HornMouth", p[41:], [0, 4] if far else [0, 3, 8], turn(sides, 5 if far else 10), ["Horn", "Horn_Bands"], .5, .006, out, inside=True)
    # The sword.
    rows, sides = high[N + "Sword_Blade"]["grid"]
    p = points(high[N + "Sword_Blade"].data).reshape(rows, sides, 3)
    pipe("Blade", p, [0, 14, 18] if far else [0, 7, 14, 16, 18], [0, 3, 6, 9], ["Sword_Blade"], 1.3, .006, out)
    hilt = list(parts("Sword_Hilt"))
    for k, first in enumerate((0, 4)):
        q = hilt[first]
        pipe("Guard", q, pick(len(q), 4 if far else 8), turn(q.shape[1], 3 if far else 5), ["Sword_Hilt"], 1.3, .008, out)
        out[-1].bake = k == 0
        if not far:
            for curl in hilt[first + 1:first + 4]:
                pipe("Curl", curl, [1, 4, 7], turn(curl.shape[1], 3), ["Sword_Hilt"], 1.3, .003, out)
                out[-1].bake = k == 0 and curl is hilt[first + 2]
    q = next(parts("Sword_Grip"))
    pipe("Grip", q, [0, 45] if far else [0, 15, 30, 45], turn(q.shape[1], 4 if far else 6), ["Sword_Grip"], 1.3, .004, out)
    q = next(parts("Sword_Stone"))
    c = q.reshape(-1, 3).mean(0)
    pipe("Pommel", c + (q - c) * 1.12, pick(len(q), 3 if far else 5), turn(q.shape[1], 4 if far else 8), ["Sword_Stone", "Sword_Hilt"], 1.3, .006, out)
    # Belts: the outside of each, as a band.
    for name in ("Belt", "Belt_Low"):
        q = np.swapaxes(next(parts(name)), 0, 1)[[1, 3]]
        pipe(name, q, [0, 1], turn(q.shape[1], 12 if far else 24), [name, "Fittings"], 1.1, .010, out)
    if not far:
        for k, q in enumerate(list(parts("Pouches"))[::2]):
            pipe(f"Pouch{k}", q, [0, 3, 6, 8], turn(q.shape[1], 8), ["Pouches", "Fittings"], 1.1, .014, out)
            v = out[-1].v[-8:]  # Its bottom.
            c = v.mean(0)
            own = np.concatenate([v, [c]])
            out.append(Piece(f"PouchEnd{k}", own, [[(i + 1) % 8, i, 8] for i in range(8)], np.full((8, 3, 2), .5) + np.random.default_rng(1).random((8, 3, 2)) * .01, [N + "Pouches"], .004, island=f"Pouch{k}", bake=False))
    # Round things.
    sides = 7 if far else 14
    clasps = list(parts("Mantle_Clasps"))
    for k, first in enumerate((0, 14)):
        q = clasps[first]
        c, top = q[1].mean(0), q[-1].mean(0)
        disc("Clasp", c, top - c, .0305, .016, sides, ["Mantle_Clasps"], out)
        out[-1].bake = k == 0
    q = next(parts("Fittings"))
    c, top = q[1].mean(0), q[-1].mean(0)
    disc("Buckle", c, top - c, .0405, .016, sides, ["Fittings", "Belt"], out)
    q = next(parts("Helm_Bosses"))
    c, top = q[1].mean(0), q[-1].mean(0)
    disc("Boss", c, top - c, .0335, .024, sides, ["Helm_Bosses"], out, pair=True)
    return out


def shapes():
    near, far = grids(False), grids(True)
    ribbons()
    for a, b in bodies():
        near.append(a), far.append(b)
    for some, is_far in ((near, False), (far, True)):
        some += feathers(is_far) + things(is_far)
        count = sum(len(p.t) * (1 + p.pair) for p in some)
        say("far" if is_far else "near", count, "triangles in", len(some), "parts")
    return near, far


# --- The texture -------------------------------------------------------------------------------

def packed(size):
    """Where each island is, in pixels: left, bottom, width, height. All of them are as large as fits."""
    bad = {k: x for k, x in ISLANDS.items() if not all(np.isfinite(x)) or min(x) <= 0}
    assert not bad, f"no size: {bad}"
    def attempt(scale):
        n, places = 512, {}
        used = np.zeros((n, n), np.int32)
        step = size / n
        for name, (w, h) in sorted(ISLANDS.items(), key=lambda x: -max(x[1]) ** 1.5 * min(x[1])):
            turned = w > h  # They all stand upright.
            a, b = (h, w) if not turned else (w, h)
            tall, wide = max(a * scale, 6), max(b * scale, 6)
            i, j = int(np.ceil((tall + GAP) / step)), int(np.ceil((wide + GAP) / step))
            if i > n or j > n:
                return None
            c = np.pad(used.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            free = c[i:, j:] - c[:-i, j:] - c[i:, :-j] + c[:-i, :-j] == 0
            y, x = np.unravel_index(np.argmax(free), free.shape)
            if not free[y, x]:
                return None
            used[y:y + i, x:x + j] = 1
            places[name] = x * step + GAP / 2, y * step + GAP / 2, wide, tall, turned
        return places

    low, high_, best = 50., 3000., None
    for _ in range(13):
        mid = (low + high_) / 2
        found = attempt(mid)
        low, high_, best = (mid, high_, found) if found else (low, mid, best)
    say(f"{low / 1000 * size / size:.2f} pixels to a millimetre, {sum(p[2] * p[3] for p in best.values()) / size ** 2:.0%} full")
    return best


def placed(piece, places, size):
    x, y, w, h, turned = places[piece.island]
    uv = piece.uv[..., ::-1] if turned else piece.uv
    return (np.array([x, y]) + uv * [w, h]) / size


def mesh_of(title, some, places, size, material):
    """One mesh of some parts, with the left ones too. Returns which part each point is of."""
    v, t, uv, n, of, left, count = [], [], [], [], [], [], 0
    for k, p in enumerate(some):
        at = placed(p, places, size)
        q, f = p.v, p.t
        both_v, both_f = q, f
        if p.pair:
            both_v, both_f = np.concatenate([q, q * MIRROR]), np.concatenate([f, f[:, ::-1] + len(q)])
        # Points at the same place share a normal, across the middle too.
        where, same = np.unique(np.round(both_v, 4), axis=0, return_inverse=True)
        same = same.ravel()
        way = corner_normals(where, same[both_f])[same]
        v.append(both_v), t.append(both_f + count), n.append(way)
        uv += [at, at[:, ::-1]] if p.pair else [at]
        of += [k] * len(both_v)
        left += [False] * len(q) + [True] * (len(both_v) - len(q))
        count += len(both_v)
    mesh = mine(bpy.data.meshes.new(title))
    v, t, n = np.concatenate(v), np.concatenate(t), np.concatenate(n)
    mesh.from_pydata(v.tolist(), [], t.tolist())
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.concatenate(uv).astype(np.float32).ravel())
    mesh.shade_smooth()
    mesh.normals_split_custom_set_from_vertices(n.tolist())
    mesh.materials.append(material)
    ob = mine(bpy.data.objects.new(title, mesh))
    low_home.objects.link(ob)
    return ob, np.array(of), np.array(left)


def show(look):
    """Makes the materials of the source glow with what is to be baked. "extra" has roughness in red,
    metal in green, and in blue that there is something."""
    for m in {slot.material for ob in high.values() for slot in ob.material_slots}:
        m.cycles.emission_sampling = "NONE"
        tree = m.node_tree
        shader = next(x for x in tree.nodes if x.type == "BSDF_PRINCIPLED")

        def feed(name, to):
            socket = shader.inputs[name]
            if socket.links:
                tree.links.new(socket.links[0].from_socket, to)
            elif to.type == "RGBA" or not hasattr(socket.default_value, "__len__"):
                to.default_value = socket.default_value

        glow = tree.nodes.new("ShaderNodeEmission")
        if look == "color":
            feed("Base Color", glow.inputs["Color"])
        elif look == "extra":
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            feed("Metallic", both.inputs["Green"])
            both.inputs["Blue"].default_value = 1
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        else:  # How open it is, or how thin: what is left of the light from behind.
            ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
            ao.samples, ao.inside, ao.only_local = 12, look == "thickness", look == "thickness"
            ao.inputs["Distance"].default_value = .03 if look == "thickness" else .22
            tree.links.new(ao.outputs["AO"], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def settled(names):
    """Plain copies of sources at their finest level, so that it's worked out once, and not for each bake."""
    for name in names:
        ob = high[name]
        for m in list(ob.modifiers):
            if m.type == "ARMATURE":
                ob.modifiers.remove(m)
            elif m.type == "MULTIRES":
                m.levels = m.total_levels
            elif m.type == "SUBSURF":
                m.levels = m.render_levels
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    plain = {}
    for name in names:
        mesh = mine(bpy.data.meshes.new_from_object(high[name].evaluated_get(graph), preserve_all_data_layers=True, depsgraph=graph))
        plain[name] = mine(bpy.data.objects.new("Plain_" + name, mesh))
    for name, ob in plain.items():
        low_home.objects.link(ob)
    return plain


def baked(near, places):
    m = mine(bpy.data.materials.new("Baked"))
    m.use_nodes = True
    target = m.node_tree.nodes.new("ShaderNodeTexImage")
    m.node_tree.nodes.active = target
    for ob in bpy.data.objects:
        ob.hide_render = True
    for ob in high.values():
        for slot in ob.material_slots:
            for n in slot.material.node_tree.nodes:
                if n.type == "AMBIENT_OCCLUSION":
                    n.only_local = True
    todo = [p for p in near if p.bake]
    plain = settled(sorted({n for p in todo for n in p.sources}))
    for ob in [*bpy.data.objects]:
        ob.hide_render = True
        if ob not in plain.values():
            ob.hide_viewport = True
    say("sources:", sum(len(ob.data.polygons) for ob in plain.values()), "faces at the finest level")
    lows, cages, others = [], [], []
    for p in todo:
        alone = Piece(p.name, p.v, p.t, p.uv, p.sources, island=p.island)
        low = mesh_of("Low_" + p.name, [alone], places, SIZE, m)[0]
        cage = mine(bpy.data.objects.new("Cage_" + p.name, low.data.copy()))
        low_home.objects.link(cage)
        where, same = np.unique(np.round(p.v, 5), axis=0, return_inverse=True)
        out = corner_normals(where, same.ravel()[p.t])[same.ravel()]
        cage.data.vertices.foreach_set("co", (p.v + out * p.reach).astype(np.float32).ravel())
        low.hide_render = cage.hide_render = True
        lows.append(low), cages.append(cage)
    # What casts shade: everything but what it's a part of, and what moves about.
    shade = {}
    for p in near:
        if not p.name.startswith(("Blade", "Guard", "Curl", "Grip", "Pommel")):
            shade.setdefault(p.island if not p.island[-1].isdigit() else p.name.split("_")[0], []).append(p)
    shades = {k: mesh_of("Shade_" + k, some, places, SIZE, m)[0] for k, some in shade.items()}
    for ob in shades.values():
        ob.hide_render = True
    images = {}
    for look in ("normal", "color", "extra", "open", "thickness"):
        image = bpy.data.images.new(look, SIZE, SIZE, float_buffer=True, alpha=True)
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.zeros(SIZE * SIZE * 4, np.float32))
        target.image = image
        if look != "normal":
            show(look)
        for p, low, cage in zip(todo, lows, cages):
            sources = [plain[n] for n in p.sources]
            around = [ob for k, ob in shades.items() if look == "open" and k != p.island and not p.island.startswith(("Mantle", "Wing", "Plume"))]
            for ob in [*sources, *around, low]:
                ob.hide_render = False
            bpy.ops.object.select_all(action="DESELECT")
            for ob in [*sources, low]:
                ob.hide_viewport = False
                ob.select_set(True)
            bpy.context.view_layer.objects.active = low
            bpy.ops.object.bake(type="NORMAL" if look == "normal" else "EMIT", use_clear=False, margin=0, use_selected_to_active=True,
                                use_cage=True, cage_object=cage.name, max_ray_distance=p.reach * 2.6, normal_space="TANGENT")
            for ob in [*sources, *around, low]:
                ob.hide_render = True
        pixels = np.empty(SIZE * SIZE * 4, np.float32)
        image.pixels.foreach_get(pixels)
        images[look] = pixels.reshape(SIZE, SIZE, 4)[..., :3].astype(np.float16)
        bpy.data.images.remove(image)
        say("baked", look)
    for ob in [*lows, *cages, *shades.values(), *plain.values()]:
        bpy.data.objects.remove(ob)
    return images


def filled(pixels, known):
    """Spreads what is known over the rest, from near to far."""
    size = len(pixels)
    known = known.reshape(size, size, 1).astype(np.float32)
    levels = [(pixels * known, known)]
    while len(levels[-1][0]) > 1:
        half = len(levels[-1][0]) // 2
        color, weight = (x.reshape(half, 2, half, 2, -1).sum((1, 3)) for x in levels[-1])
        levels.append((color / np.maximum(weight, 1), np.minimum(weight, 1)))
    result = levels[-1][0]
    for color, weight in levels[-2::-1]:
        result = color + result.repeat(2, 0).repeat(2, 1) * (1 - weight)
    return result


def finished(images, places):
    """The textures of the game: colour, normal, and open, rough and metal in red, green and blue."""
    images = {k: x.astype(np.float32) for k, x in images.items()}
    known = images["extra"][..., 2] > .5
    color, extra = filled(images["color"], known), filled(images["extra"], known)
    open_ = filled(images["open"], known)[..., :1]
    normal = images["normal"] * 2 - 1
    normal[normal[..., 2] < 0] *= -1  # Feathers that were seen from behind.
    normal[..., 2] = np.maximum(normal[..., 2], .30)
    normal = unit(np.where(known[..., None], normal, [0, 0, 1]))
    for name, (x, y, w, h, turned) in places.items():
        a = slice(max(int(y) - 3, 0), int(y + h) + 4), slice(max(int(x) - 3, 0), int(x + w) + 4)
        if name.startswith("Mantle") and name[-1].isdigit():  # Each feather lies under the one above.
            rows, columns = open_[a].shape[:2]
            along = np.linspace(0, 1, columns)[None, :, None] if turned else np.linspace(0, 1, rows)[:, None, None]
            open_[a] = np.minimum(open_[a], .34 + .66 * ramp(along, .15, .75))
        if name.startswith(("Cloak", "Tabard")):  # Folds move, and the sun darkens them too.
            open_[a] = .60 + .40 * open_[a]
        if name == "Head":  # Under the brim there would be too little light to see his face.
            color[a] *= 1.22
            open_[a] = .30 + .70 * open_[a]
    light = color @ np.array([.21, .72, .07], np.float32)
    color = np.maximum(light[..., None] + (color - light[..., None]) * 1.10, 0) * (.70 + .30 * open_)
    metal = np.clip(extra[..., 1:2], 0, 1)
    orm = np.concatenate([np.clip(open_, 0, 1), np.clip(extra[..., :1], .16, 1), metal], -1)
    thick = filled(1 - images["thickness"], known)[..., :1].repeat(3, -1)

    def smaller(x, by):
        n = len(x) // by
        return x.reshape(n, by, n, by, -1).mean((1, 3))

    return {"Near": {"color": color, "orm": orm, "normal": normal * .5 + .5, "thickness": thick},
            "Far": {"color": smaller(color, 4), "orm": smaller(orm, 4)}}


def material(name, looks):
    m = mine(bpy.data.materials.new("Marshal" + name))
    m.use_nodes = True
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    if not looks:
        return m

    def texture(what, srgb):
        n = tree.nodes.new("ShaderNodeTexImage")
        n.image = saved(f"{m.name}_{what}", looks[what].reshape(-1, 3), srgb, len(looks[what]))
        if WORK:
            os.replace(n.image.filepath_raw, os.path.join(WORK, f"{m.name}_{what}.png"))
            n.image.filepath_raw = os.path.join(WORK, f"{m.name}_{what}.png")
        return n

    color = texture("color", True)
    tree.nodes.active = color
    tree.links.new(color.outputs[0], shader.inputs["Base Color"])
    split, orm = tree.nodes.new("ShaderNodeSeparateColor"), texture("orm", False)
    tree.links.new(orm.outputs[0], split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])
    group = bpy.data.node_groups.get("glTF Material Output")  # Where the exporter looks for occlusion.
    if not group:
        group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    own = tree.nodes.new("ShaderNodeGroup")
    own.node_tree = group
    tree.links.new(split.outputs["Red"], own.inputs["Occlusion"])
    if "normal" in looks:
        bend = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(texture("normal", False).outputs[0], bend.inputs["Color"])
        tree.links.new(bend.outputs[0], shader.inputs["Normal"])
    if "thickness" in looks and WORK:  # The game has no use for it yet, so it isn't in the file.
        image = saved("MarshalNear_thickness", looks["thickness"].reshape(-1, 3), False, SIZE)
        os.replace(image.filepath_raw, os.path.join(WORK, "MarshalNear_thickness.png"))
        bpy.data.images.remove(image)
    return m


# --- Binding, and the report -------------------------------------------------------------------

def weights(ob, some, of, left):
    """Each point takes the weights of the nearest ones on what it was made from: at most four bones."""
    p = points(ob.data)
    names = [b.name for b in rig.data.bones]
    total = np.zeros((len(p), len(names)))
    trees = {}
    for k, piece in enumerate(some):
        mine_ = np.flatnonzero(of == k)
        key = tuple(piece.ties)
        if key not in trees:
            at, w = [], []
            for name in piece.ties:
                source = high[name]
                q = points(source.data)
                own = np.zeros((len(q), len(names)))
                index = {g.index: names.index(g.name) for g in source.vertex_groups}
                for i, v in enumerate(source.data.vertices):
                    for g in v.groups:
                        own[i, index[g.group]] = g.weight
                at.append(q), w.append(own)
            at, w = np.concatenate(at), np.concatenate(w)
            tree = KDTree(len(at))
            for i, q in enumerate(at):
                tree.insert(q, i)
            tree.balance()
            trees[key] = tree, w
        tree, w = trees[key]
        for i in mine_:
            q = p[i] * (MIRROR if left[i] else 1)
            for _, j, d in tree.find_n(Vector(q), 4):
                total[i] += w[j] / (d + .002) ** 2
    swap = [names.index(n[:-2] + {"_l": "_r", "_r": "_l"}[n[-2:]]) if n[-2:] in ("_l", "_r") else k for k, n in enumerate(names)]
    total[left] = total[left][:, swap]
    total[total < np.sort(total, 1)[:, -4:-3]] = 0
    total /= np.maximum(total.sum(1, keepdims=True), 1e-12)
    total[total < .01] = 0
    total /= np.maximum(total.sum(1, keepdims=True), 1e-12)
    for k, name in enumerate(names):
        level = np.round(total[:, k] * 128).astype(int)
        if level.any():
            group = ob.vertex_groups.new(name=name)
            for x in np.unique(level[level > 0]):
                group.add(np.flatnonzero(level == x).tolist(), x / 128, "REPLACE")


def report(obs):
    """Triangles, edges that aren't between two faces, and points without weights, for each mesh."""
    lines = []
    graph = bpy.context.evaluated_depsgraph_get()
    for ob in obs:
        mesh = ob.data
        live = ob.evaluated_get(graph).to_mesh()
        live.calc_loop_triangles()
        edges = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("edge_index", edges)
        uses = np.bincount(edges, minlength=len(mesh.edges))
        sums = [sum(g.weight for g in v.groups) for v in mesh.vertices]
        bones = [sum(g.weight > 0 for g in v.groups) for v in mesh.vertices]
        lines.append({"mesh": ob.name, "triangles": len(live.loop_triangles), "open edges": int((uses == 1).sum()),
                      "edges of over two faces": int((uses > 2).sum()), "loose edges": int((uses == 0).sum()),
                      "unweighted points": int(sum(s < 1e-4 for s in sums)), "most bones on a point": max(bones, default=0)})
        ob.evaluated_get(graph).to_mesh_clear()
    return lines


def cached(name, make):
    kept = os.path.join(WORK, name + ".npz") if WORK else None
    if kept and os.path.exists(kept):
        return dict(np.load(kept))
    made = make()
    if kept:
        np.savez_compressed(kept, **made)
    return made


def main():
    if WORK:
        os.makedirs(WORK, exist_ok=True)
    source = report([high[n] for n in sorted(high)])
    near, far = shapes()
    places = packed(LAID)
    looks = {}
    if SIZE:
        setup_cycles()
        bpy.context.scene.cycles.device = "CPU"  # A graphics card would need new shaders for each bake.
        bpy.context.scene.cycles.use_light_tree = False
        looks = finished(cached(f"bakes{SIZE}", lambda: baked(near, places)), places)
        say("textures")
    made = []
    for name, some in (("Near", near), ("Far", far)):
        ob, of, left = mesh_of(name, some, places, LAID, material(name, looks.get(name)))
        weights(ob, some, of, left)
        made.append(ob)
    for ob in list(bpy.data.objects):  # From memory only: the source file is never saved.
        if ob not in made and ob != rig:
            bpy.data.objects.remove(ob)
    for ob in made:
        ob.hide_render = False
        ob.parent = rig
        ob.modifiers.new("Armature", "ARMATURE").object = rig
    rig.hide_viewport = rig.hide_render = False
    found = report(made)
    for line in found:
        say(", ".join(f"{k}: {v}" for k, v in line.items()))
    say("source:", sum(x["triangles"] for x in source), "triangles shown in the viewport,", sum(x["edges of over two faces"] for x in source), "edges of over two faces,",
        sum(x["unweighted points"] for x in source), "unweighted points")
    assert found[0]["triangles"] <= MOST and found[1]["triangles"] * 2 < found[0]["triangles"]
    assert all(x["unweighted points"] == 0 and x["most bones on a point"] <= 4 for x in found)
    if WORK:
        with open(os.path.join(WORK, "report.json"), "w") as f:
            json.dump({"game": found, "source": source}, f, indent=1)
    rig.name = "Rig"
    rigging.animate(rig)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [rig, *made]:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True, export_tangents=False, export_image_format="JPEG",
                              export_image_quality=90, export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True,
                              export_influence_nb=4, export_all_influences=False)
    say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
    if WORK:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "game.blend"), copy=True)


main()
