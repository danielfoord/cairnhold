"""What exporting a source model to the game takes, whoever it is: few triangles that keep their places in
the texture, room for each part in that, bakes from high to low with a cage, weights and a report.

Call `begin` first. It reads the open file, where the parts of the source model have names that start alike.
"""

import json
import os
import struct
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

import skeleton
from bake import encoded, few_colors, output, saved
from kit import say, unit
from tools import mine, points

GAP = 7  # Pixels between two parts in the texture.
HOLE = .4  # Where a colour is more see-through than this, there is nothing. The game has it too.
MIRROR = np.array([-1., 1, 1])
ISLANDS = {}  # How much room each has in the texture, in metres on him.
N, SIZE, LAID, WORK = "", 0, 1024, None
high, low_home, rig = {}, None, None


def begin(prefix, size, work):
    """Returns the source objects by name, the collection for the game's model, and the skeleton at rest."""
    global N, SIZE, LAID, WORK, high, low_home, rig
    N, SIZE, WORK = prefix, size, work
    LAID = size or 1024  # Places are laid out even if nothing is baked.
    rig = bpy.data.objects[N + "Rig"]
    skeleton.put(rig, None)
    high = {ob.name: ob for ob in bpy.data.collections["SOURCE_HIGH"].objects}
    low_home = bpy.data.collections["GAME_LOW"]
    for ob in list(low_home.objects):  # From an earlier run.
        bpy.data.objects.remove(ob)
    bpy.context.view_layer.update()
    return high, low_home, rig


# --- Shapes --------------------------------------------------------------------------------------

class Piece:
    """Some triangles of one island. `uv` has a place from 0 to 1 in the island for each corner."""

    def __init__(self, name, v, t, uv, sources, reach=.01, pair=False, island=None, bake=True, ties=None, way=None, deep=None):
        self.name, self.v, self.t, self.uv = name, np.asarray(v, float), np.asarray(t, int), np.asarray(uv, float)
        self.sources, self.reach, self.pair, self.bake = sources, reach, pair, bake
        self.island, self.ties = island or name, ties or sources[:1]
        self.way = way  # Where its points look, if not as its triangles do.
        self.deep = deep or reach * 2.6  # How far in, from `reach` above it, something can be seen.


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


def skin_of(name, good, most=.025):
    """The base quads of something with MPFB's own shape, at their places on the finest level, as triangles."""
    base = high[name].data
    p = points(finest(name))[:len(base.vertices)]
    assert np.linalg.norm(p - points(base), axis=1).max() < most, name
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


def corner_normals(v, t):
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, t[:, k], n)
    return unit(out)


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


# --- The texture ---------------------------------------------------------------------------------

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
        way = corner_normals(where, same[both_f])[same] if p.way is None else p.way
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
        elif look == "fire":
            feed("Emission Color", glow.inputs["Color"])
            feed("Emission Strength", glow.inputs["Strength"])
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


def baked(near, places, moves=(), apart=(), looks=("normal", "color", "extra", "open", "thickness")):
    """Pictures of the near parts. Names that start as in `moves` cast no shade on others, and islands that
    do as in `apart` get none."""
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
    lows, cages = [], []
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
        if not p.name.startswith(tuple(moves)):
            shade.setdefault(p.island if not p.island[-1].isdigit() else p.name.split("_")[0], []).append(p)
    shades = {k: mesh_of("Shade_" + k, some, places, SIZE, m)[0] for k, some in shade.items()}
    for ob in shades.values():
        ob.hide_render = True
    images = {}
    for look in looks:
        image = bpy.data.images.new(look, SIZE, SIZE, float_buffer=True, alpha=True)
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.zeros(SIZE * SIZE * 4, np.float32))
        target.image = image
        if look != "normal":
            show(look)
        for p, low, cage in zip(todo, lows, cages):
            sources = [plain[n] for n in p.sources]
            around = [ob for k, ob in shades.items() if look == "open" and k != p.island and not p.island.startswith(tuple(apart))]
            for ob in [*sources, *around, low]:
                ob.hide_render = False
            bpy.ops.object.select_all(action="DESELECT")
            for ob in [*sources, low]:
                ob.hide_viewport = False
                ob.select_set(True)
            bpy.context.view_layer.objects.active = low
            bpy.ops.object.bake(type="NORMAL" if look == "normal" else "EMIT", use_clear=False, margin=0, use_selected_to_active=True,
                                use_cage=True, cage_object=cage.name, max_ray_distance=p.deep, normal_space="TANGENT")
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


def material(name, looks, fire=1.):
    """The game's material, from finished textures. `fire` is how bright what burns is, times its texture."""
    m = mine(bpy.data.materials.new(N[:-1] + name))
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
        if "alpha" in looks:  # Which has to be a PNG. The exporter takes others as they are.
            path = n.image.filepath_raw[:-3] + "jpg"
            n.image.file_format = "JPEG"
            n.image.save(filepath=path, quality=90)
            bpy.data.images.remove(n.image)
            n.image = bpy.data.images.load(path)
            n.image.name, n.image.colorspace_settings.name = f"{m.name}_{what}", "sRGB" if srgb else "Non-Color"
        return n

    if "alpha" in looks:
        color = tree.nodes.new("ShaderNodeTexImage")
        path = os.path.join(WORK or tempfile.mkdtemp(), f"{m.name}_color.png")
        with open(path, "wb") as f:
            f.write(few_colors(np.concatenate([encoded(np.clip(looks["color"], 0, 1)), looks["alpha"]], -1)[::-1], 12, 5))
        color.image = bpy.data.images.load(path)
        color.image.name = f"{m.name}_color"
        whether = tree.nodes.new("ShaderNodeMath")
        whether.operation = "GREATER_THAN"
        whether.inputs[1].default_value = HOLE
        tree.links.new(color.outputs["Alpha"], whether.inputs[0])
        tree.links.new(whether.outputs[0], shader.inputs["Alpha"])
    else:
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
    if "fire" in looks:
        tree.links.new(texture("fire", True).outputs[0], shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value = fire
    if "thickness" in looks and WORK:  # The game has no use for it yet, so it isn't in the file.
        image = saved(f"{m.name}_thickness", looks["thickness"].reshape(-1, 3), False, SIZE)
        os.replace(image.filepath_raw, os.path.join(WORK, f"{m.name}_thickness.png"))
        bpy.data.images.remove(image)
    return m


# --- Binding, and the report ---------------------------------------------------------------------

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
