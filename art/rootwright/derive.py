"""Derives the game's Rootwright from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb [WORK_FOLDER]

A work folder gets a .blend of the result, the shapes and the raw bakes. Those take
minutes, so while they are there they are used again: delete *.npz after changing the
high-detail model or the shapes.

Most shapes are high-detail meshes, fused and with fewer triangles. Strands, leaves,
ferns and lichen are made anew from the lines of the high-detail ones. The textures are
baked from its materials, each shape only from what it was made of. The file holds a
near and a far mesh on one skeleton, with its animations: see rig.py.
"""

import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rig as rigging  # noqa: E402
from bake import apply, arrays, keep_pieces, object_of, output, saved, setup_cycles  # noqa: E402
from bones import TAU, ease, pieces  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
SIZE, FAR_SIZE = 2048, 512
scene = bpy.context.scene
begun = time.time()

# For each fused shape: what it is made of, the voxel size to fuse it with (0 keeps its
# pieces), the thinnest strand to keep, triangles near and far, how fine its texture is,
# and what else is baked onto it.
FUSED = {
    "Body": ("Body MossBody Straps", .018, .0065, 1300, 320, 1.,
             "LichenBody BodyFungus Beetles Snails Needles"),
    "Head": ("Head Lids Eyes HeadFungus", .009, .0060, 1050, 210, 1.7, "Dark MossHead Beetles"),
    "Fungus": ("BodyFungus", 0, 0, 100, 0, 1., ""),
    "ArmRight": ("ArmRight", .014, .0070, 360, 76, 1., "MossArmRight LichenArmRight"),
    "ArmLeft": ("ArmLeft", .014, .0070, 360, 76, 1., "MossArmLeft LichenArmLeft"),
    "HandRight": ("HandRight", .009, .0060, 480, 60, 1.2, "SoilRight"),
    "HandLeft": ("HandLeft", .009, .0060, 640, 96, 1.2, "SoilLeft"),
    "ClawsRight": ("ClawsRight", 0, 0, 150, 30, 1.2, "SoilRight"),
    "ClawsLeft": ("ClawsLeft", 0, 0, 230, 40, 1.2, "SoilLeft"),
    "LegRight": ("LegRight", .014, .0070, 320, 64, .9, "MossLegs"),
    "LegLeft": ("LegLeft", .014, .0070, 320, 64, .9, "MossLegs"),
    "FootRight": ("FootRight", .011, .0060, 420, 84, .9, "MossLegs"),
    "FootLeft": ("FootLeft", .011, .0060, 420, 84, .9, "MossLegs"),
    "Haft": ("Haft", .010, .0060, 130, 18, 1., "HaftCord"),
    "Stone": ("Stone StoneRoots", .012, .0060, 520, 96, 1.1, "HaftCord Snails"),
    "Balls": ("RootBalls", .020, 0, 210, 44, .9, "Saplings MossLoad"),
    "Rope": ("LoadRope", .013, .0060, 200, 0, .9, ""),
    "Pouch": ("Pouch Nuts NutCaps", .010, .0040, 170, 26, 1.3, ""),
    "Coil": ("Coil", .010, .0030, 110, 0, 1.2, ""),
}
# The others: how fine their texture is, and what is baked onto them.
MADE = {
    "Poles": (.45, "Saplings Branches Cuts MossLoad"),
    "Feelers": (1., "Feelers"),
    "Sprout": (1.2, "HeadSeedling"),
    "Ferns": (.8, "Ferns"),
    "LichenBody": (.7, "LichenBody"), "LichenLoad": (.7, "LichenLoad"),
    "LichenArmLeft": (.7, "LichenArmLeft"), "LichenArmRight": (.7, "LichenArmRight"),
    "Leaves": (1.2, "LoadLeaves"),
}
NAMES = [*FUSED, *MADE]
# How far from it the high-detail surface may be. Others have more.
REACH = {"Leaves": .014, "Sprout": .014, "Feelers": .012, "Poles": .020, "Ferns": .03}
# Leaves near and far. The fewer there are, the larger each is.
LEAVES = 1500, 480
TILES = 42, 24  # Leaves that have a texture of their own. The others borrow one.
high = {ob.name: ob for ob in scene.objects if ob.type == "MESH"}


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --- Shapes ----------------------------------------------------------------

def joined(some):
    """One mesh of several: points and triangles."""
    starts = np.cumsum([0] + [len(v) for v, _ in some])
    return np.vstack([v for v, _ in some]), np.vstack([t + at for (_, t), at in zip(some, starts)])


def fuse(name):
    sources, voxel, thinnest, budget = FUSED[name][:4]
    v, t = joined([keep_pieces(*arrays(high[source].data), lambda thick, area: thick >= thinnest)
                   for source in sources.split()])
    ob = object_of(name, v, t)
    if voxel:
        apply(ob, "REMESH", mode="VOXEL", voxel_size=voxel)
        v, t = keep_pieces(*arrays(ob.data), lambda thick, area: area > .1 * area.max())
        bpy.data.objects.remove(ob)
        ob = object_of(name, v, t)
    return fewer(ob, budget)


def fewer(ob, budget):
    apply(ob, "DECIMATE", ratio=min(1, budget / len(arrays(ob.data)[1])), use_collapse_triangulate=True)
    made = arrays(ob.data)
    bpy.data.objects.remove(ob)
    return made


def strands(name):
    """The line and the thickness of each strand, as it was made: in rings of points."""
    mesh = high[name].data
    v, t = arrays(mesh)
    label = pieces(len(v), t)
    first, count = np.unique(label, return_index=True, return_counts=True)[1:]
    at = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", at)
    begin = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", begin)
    face = begin[np.unique(label[at[begin]], return_index=True)[1]]
    for start, n, sides in zip(first, count, at[face + 3] - at[face]):
        ring = v[start : start + n - 2].reshape(-1, sides, 3).astype(float)
        line = ring.mean(1)
        yield line, np.linalg.norm(ring - line[:, None], axis=2).mean(1)


def along(line, *others, n):
    """The line and what goes with it, at n even steps."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0, s[-1], n)
    return [np.stack([np.interp(at, s, c) for c in np.atleast_2d(x.T)], 1) for x in (line, *others)]


def tube(line, r, sides, n, pointed=True):
    """A strand with few sides, as thick as the round one. It ends in a point or a cap."""
    line, r = along(line, r, n=n)
    way = unit(np.gradient(line, axis=0))
    a = unit(np.cross(way, np.eye(3)[np.argmin(np.abs(way.mean(0)))]))
    b = np.cross(way, a)
    th = np.arange(sides) * TAU / sides
    r = r * np.sqrt(TAU / (sides * np.sin(TAU / sides)))
    ring = line[:, None] + (a[:, None] * np.cos(th)[:, None] + b[:, None] * np.sin(th)[:, None]) * r[:, None]
    j = np.arange(sides)
    k = (j + 1) % sides
    last = n - 1 if pointed else n
    v = np.vstack([ring[:last].reshape(-1, 3), line[-1:], line[:1]])
    end, begin = last * sides, last * sides + 1
    t = [np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k], 1) for i in range(last - 1)]
    t += [np.stack([i * sides + j, (i + 1) * sides + k, (i + 1) * sides + j], 1) for i in range(last - 1)]
    t.append(np.stack([(last - 1) * sides + j, (last - 1) * sides + k, np.full(sides, end)], 1))
    if not pointed:
        t.append(np.stack([k, j, np.full(sides, begin)], 1))
    return v, np.vstack(t)


def size_of(strand):
    line, r = strand
    return np.linalg.norm(np.diff(line, axis=0), axis=1).sum() * r.mean()


def poles(far):
    """The load: its stems, and the largest of their branches."""
    every = sorted([*strands("Saplings"), *strands("Branches")], key=size_of, reverse=True)
    stems = [s for s in every if s[1].max() > .0145 and np.linalg.norm(s[0][-1] - s[0][0]) > .9]
    twigs = [s for s in every if not any(s is stem for stem in stems) and s[0][:, 0].min() < -.2]
    if far:
        middle = np.mean([along(line, n=4)[0] for line, _ in stems], 0)
        return joined([tube(middle, np.full(4, .150), 6, 3, False)]
                      + [tube(*s, 3, 2) for s in stems[:5] + twigs[:14]])
    say(len(stems), "stems")
    return joined([tube(*s, 5, 5, False) for s in stems] + [tube(*s, 3, 3) for s in twigs[:46]])


def feelers():
    return joined([tube(*s, 3, 5) for s in sorted(strands("Feelers"), key=size_of, reverse=True)[:8]])


def leaves_of(name):
    """Each leaf as two triangles folded at the rib: its foot, left, tip and right. And its tone."""
    mesh = high[name].data
    v = arrays(mesh)[0].reshape(-1, 45, 3).astype(float)
    k = np.empty(len(mesh.vertices), np.float32)
    mesh.attributes["k"].data.foreach_get("value", k)
    return v[:, [2, 15, 42, 19]], k[::45]


def flat(leaves):
    return leaves.reshape(-1, 3), (np.arange(len(leaves))[:, None, None] * 4 + [[0, 3, 2], [0, 2, 1]]).reshape(-1, 3)


def ferns():
    """Each frond as four triangles. It was made as a stem of six-sided rings, and 48 leaflets."""
    v, t = arrays(high["Ferns"].data)
    first, count = np.unique(pieces(len(v), t), return_index=True, return_counts=True)[1:]
    made = []
    for start, n in zip(first[count != 45], count[count != 45]):
        stem = v[start : start + n - 2].reshape(-1, 6, 3).mean(1)
        foot, middle, tip = along(stem, n=5)[0][[0, 2, 4]]
        tips = v[start + n : start + n + 48 * 45].reshape(2, 24, 45, 3)[:, 8, 42]
        left, right = middle + (tips - middle) * .8
        made.append((np.array([foot, left, middle, right, tip]), np.array([[0, 2, 1], [0, 3, 2], [1, 2, 4], [2, 3, 4]])))
    return joined(made)


def lichen(name, count):
    """The longest tufts, each as a blade that hangs."""
    every = list(strands(name))
    tufts = []
    for i in range(0, len(every), 9):
        top = np.mean([line[0] for line, _ in every[i : i + 9]], 0)
        ends = np.array([line[-1] for line, _ in every[i : i + 9]])
        end = ends.mean(0) + (ends[np.argmin(ends[:, 2])] - ends.mean(0)) * .6
        side = unit(np.cross(end - top, unit(top * [1, 1, 0])))  # Seen from outside.
        wide = side * np.clip(np.abs((ends - ends.mean(0)) @ side).max() * .5, .008, .016)
        middle = top + (end - top) * .25
        tufts.append((np.linalg.norm(end - top), np.array([top, middle - wide, end, middle + wide])))
    tufts.sort(key=lambda tuft: -tuft[0])
    return flat(np.array([leaf for _, leaf in tufts[:count]]))


CROWN = np.array([[-.55, -.36, 1.90], [-1.30, -.42, 2.12]])  # The line through its middle.


def outwards(p):
    way = CROWN[1] - CROWN[0]
    h = np.clip((p - CROWN[0]) @ way / (way @ way), 0, 1)
    return unit(p - CROWN[0] - h[:, None] * way + [0, 0, .06])


def crown(far):
    """Its leaves, turned outwards, and for each which one lends it a texture."""
    leaves, tone = leaves_of("LoadLeaves")
    some = np.random.default_rng(3).permutation(len(leaves))[: LEAVES[far]]
    crowded = np.array([(np.linalg.norm(leaves[:, 0] - p, axis=1) < .13).sum() for p in leaves[:, 0]])
    leaves, tone, crowded = leaves[some], tone[some], crowded[some]
    normal = np.cross(leaves[:, 3] - leaves[:, 0], leaves[:, 2] - leaves[:, 0])
    inward = (normal * outwards(leaves[:, 0])).sum(1) < 0
    leaves[inward] = leaves[inward][:, [0, 3, 2, 1]]
    # Alike in how crowded they stand, which makes them dark, and in tone.
    tile = np.empty(len(leaves), int)
    lenders = []
    for shade in np.array_split(np.argsort(crowded, kind="stable"), 3):
        for alike in np.array_split(shade[np.argsort(tone[shade], kind="stable")], TILES[far] // 3):
            tile[alike] = len(lenders)
            lenders.append(alike[len(alike) // 2])
    return leaves, tile, np.array(lenders)


def grown(leaves, far):
    """As large as it takes for the few to cover as much as all of them."""
    share = LEAVES[far] / (len(high["LoadLeaves"].data.vertices) / 45)
    return leaves[:, :1] + (leaves - leaves[:, :1]) * share ** -.5


def unwrap(v, t, tag):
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
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=.0016 if len(t) > 4000 else .004,
                            shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    ob.data.uv_layers[0].uv.foreach_get("vector", uv)
    bpy.data.objects.remove(ob)
    return uv.reshape(-1, 3, 2)


def shapes(far, near=None):
    """Points, triangles, a shape's number for each point, and texture places. First come all
    shapes, with only those leaves that have a texture of their own, and then all the leaves."""
    made = {}
    for name in FUSED:
        if not far:
            made[name] = fuse(name)
        elif FUSED[name][4]:
            mine = near["tag"] == NAMES.index(name)
            t = near["t"][mine[near["t"][:, 0]]]
            used, t = np.unique(t, return_inverse=True)
            made[name] = fewer(object_of(name, near["v"][used], t.reshape(-1, 3)), FUSED[name][4])
        if name in made:
            say("far" if far else "near", name, len(made[name][1]))
    made["Poles"] = poles(far)
    if not far:
        made["Feelers"] = feelers()
        made["Sprout"] = flat(leaves_of("HeadSeedling")[0])
        made["Ferns"] = ferns()
        for name, count in ("LichenBody", 14), ("LichenLoad", 18), ("LichenArmLeft", 10), ("LichenArmRight", 10):
            made[name] = lichen(name, count)
    leaves, tile, lenders = crown(far)
    made["Leaves"] = flat(leaves[lenders])
    v, t = joined([made[n] for n in NAMES if n in made])
    tag = np.concatenate([np.full(len(made[n][0]), NAMES.index(n)) for n in NAMES if n in made])
    uv = unwrap(v, t, tag)
    say("far" if far else "near", f"{len(t) - 2 * len(lenders) + 2 * len(leaves):,} triangles")
    leaf_uv = uv[tag[t[:, 0]] == NAMES.index("Leaves")].reshape(-1, 2, 3, 2)[tile]
    return {"v": v, "t": t, "tag": tag, "uv": uv, "leaves": grown(leaves, far), "leaf_uv": leaf_uv.reshape(-1, 3, 2)}


def whole(name, s):
    """The mesh for the game, from the shapes."""
    own = s["tag"][s["t"][:, 0]] != NAMES.index("Leaves")
    used, t = np.unique(s["t"][own], return_inverse=True)
    lv, lt = flat(s["leaves"])
    v = np.vstack([s["v"][used], lv])
    ob = object_of(name, v, np.vstack([t.reshape(-1, 3), lt + len(used)]))
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set(
        "vector", np.concatenate([s["uv"][own], s["leaf_uv"]]).astype(np.float32).ravel())
    ob.data.shade_smooth()
    # Leaves are lit as parts of one round crown, not each by itself, which would look like noise.
    normal = np.empty(len(v) * 3, np.float32)
    ob.data.vertex_normals.foreach_get("vector", normal)
    normal = normal.reshape(-1, 3)
    normal[len(used) :] = unit(normal[len(used) :] * .55 + np.repeat(outwards(s["leaves"].mean(1)), 4, 0))
    ob.data.normals_split_custom_set_from_vertices(normal)
    return ob, np.array(NAMES)[np.r_[s["tag"][used], np.full(len(lv), NAMES.index("Leaves"))]]


# --- Textures --------------------------------------------------------------

def show(what):
    """Makes the high-detail materials glow with what is to be baked."""
    for ob in high.values():
        tree = ob.data.materials[0].node_tree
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
        else:  # Roughness in red, and in blue whether there is anything here.
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            both.inputs["Blue"].default_value = 1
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
                        cage_extrusion=reach, max_ray_distance=reach * 2.6, normal_space="TANGENT")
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
    out = levels[-1][0]
    for color, weight in levels[-2::-1]:
        out = color + out.repeat(2, 0).repeat(2, 1) * (1 - weight)
    return out.reshape(size * size, -1)


def parts_of(s, m):
    """Each shape by itself, to bake onto."""
    parts = {}
    for i, name in enumerate(NAMES):
        mine = s["tag"][s["t"][:, 0]] == i
        if mine.any():
            used, t = np.unique(s["t"][mine], return_inverse=True)
            ob = parts[name] = object_of("Low" + name, s["v"][used], t.reshape(-1, 3))
            ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", s["uv"][mine].ravel())
            ob.data.shade_smooth()
            ob.data.materials.append(m)
            ob.hide_render = True
    return parts


def bake_near(m):
    for ob in high.values():
        ob.hide_render = True
        for n in ob.data.materials[0].node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION":
                n.only_local = True  # The low mesh isn't there to cast shade.
    parts = parts_of(near_shapes, m)

    def each(look):
        if look != "normal":
            show(look)
        for name, low in parts.items():
            if look == "normal" and name in ("Leaves", "Sprout"):
                continue  # Those who borrow the texture face other ways.
            sources = " ".join(FUSED[name][::6]) if name in FUSED else MADE[name][1]
            bake(low, [high[n] for n in sources.split()], REACH.get(name, .035), "NORMAL" if look == "normal" else "EMIT")
            low.hide_render = True

    def shade():
        """How open each place is, among all the parts and half of the leaves."""
        others = object_of("Others", *flat(near_shapes["leaves"][::2]))
        tree = m.node_tree
        glow, open_ = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeAmbientOcclusion")
        open_.samples = 24
        tree.links.new(open_.outputs["Color"], glow.inputs[0])
        tree.links.new(glow.outputs[0], output(tree))
        for low in parts.values():
            low.hide_render = False
        for name, low in parts.items():  # Less for what is thin: light comes through that.
            open_.inputs["Distance"].default_value = .12 if name in ("Leaves", "Ferns", "Sprout") else .45
            bake(low, [], 0, "EMIT")
        tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
        tree.nodes.remove(glow), tree.nodes.remove(open_)
        bpy.data.objects.remove(others)

    images = images_of(m, {look: lambda look=look: each(look) for look in ("normal", "color", "extra", "fire")}
                       | {"open": shade}, SIZE)
    for low in parts.values():
        bpy.data.objects.remove(low)
    bare = np.abs(images["normal"]).sum(1) < .1
    images["normal"][bare] = .5, .5, 1
    known = images["extra"][:, 2] > .5
    return {look: x if look == "normal" else filled(x, known if look != "open" else x.sum(1) > 0, SIZE)
            for look, x in images.items()}


def bake_far(m):
    """The far one takes its look from the near one, which is much quicker."""
    parts, tree = parts_of(far_shapes, m), near_look.node_tree
    glow, picture = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeTexImage")
    tree.links.new(picture.outputs[0], glow.inputs[0])

    def each(look):
        picture.image = bpy.data.images.new("Near", SIZE, SIZE, float_buffer=True)
        picture.image.colorspace_settings.name = "Non-Color"
        picture.image.pixels.foreach_set(np.c_[near_images[look], np.ones(SIZE * SIZE)].astype(np.float32).ravel())
        tree.links.new(glow.outputs[0], output(tree))
        for low in parts.values():
            bake(low, [near], .07, "EMIT")
            low.hide_render = True

    images = images_of(m, {look: lambda look=look: each(look) for look in ("color", "extra", "fire", "open")}, FAR_SIZE)
    tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
    tree.nodes.remove(glow), tree.nodes.remove(picture)
    for low in parts.values():
        bpy.data.objects.remove(low)
    known = images["extra"][:, 2] > .5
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
    m = bpy.data.materials.new("Rootwright" + name)
    m.use_nodes = True
    return m


def finish(m, images, size):
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    rough = np.zeros((size * size, 3))
    # Flat leaves would flash as one. glTF keeps roughness in green.
    rough[:, 1] = np.clip(.3 + .7 * images["extra"][:, 0], 0, 1)
    # Daylight washes bark out to grey. Darken what is dark, and leave leaves and horn bright.
    color = np.clip(images["color"], 0, 1)
    light = color @ [.21, .72, .07]
    color = np.maximum(light[:, None] + (color - light[:, None]) * 1.25, 0)
    color *= (.62 + .43 * ease((light - .06) / .20))[:, None]
    color *= .42 + .58 * images["open"][:, :1]  # Shade between its parts, which the game doesn't have.

    def texture(name, pixels, srgb, half=False):
        n = tree.nodes.new("ShaderNodeTexImage")
        if half:  # Roughness doesn't need the detail.
            pixels = pixels.reshape(size // 2, 2, size // 2, 2, -1).mean((1, 3))
            pixels = pixels.reshape(-1, pixels.shape[-1])
        n.image = saved(f"{m.name}_{name}", pixels, srgb, size // 2 if half else size)
        return n.outputs[0]

    tree.links.new(texture("color", color, True), shader.inputs["Base Color"])
    tree.links.new(texture("fire", np.clip(images["fire"], 0, 1), True), shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 3
    tree.nodes.active = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", rough, False, True), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    if "normal" not in images:
        return
    bend = tree.nodes.new("ShaderNodeNormalMap")
    normal = images["normal"] * 2 - 1
    normal[normal[:, 2] < 0] *= -1  # Blades of moss, and shelves, were seen from behind.
    normal[:, 2] = np.maximum(normal[:, 2], .3)
    tree.links.new(texture("normal", unit(normal) * .5 + .5, False), bend.inputs["Color"])
    tree.links.new(bend.outputs[0], shader.inputs["Normal"])


setup_cycles()
near_shapes = cached("shapesNear", lambda: shapes(0))
far_shapes = cached("shapesFar", lambda: shapes(1, near_shapes))
near_look, far_look = material_of("Near"), material_of("Far")
near_images = cached("bakesNear", lambda: bake_near(near_look))
for ob in high.values():
    bpy.data.meshes.remove(ob.data)  # From memory only: this file is never saved.
near, near_parts = whole("Near", near_shapes)
far, far_parts = whole("Far", far_shapes)
near.data.materials.append(near_look), far.data.materials.append(far_look)
far.hide_render = True
far_images = cached("bakesFar", lambda: bake_far(far_look))
finish(near_look, near_images, SIZE)
finish(far_look, far_images, FAR_SIZE)
rig = rigging.make_rig()
for low, parts in (near, near_parts), (far, far_parts):
    rigging.attach(rig, low, parts)
    low.hide_render = False
bpy.ops.object.select_all(action="DESELECT")
for ob in rig, near, far:
    ob.select_set(True)
rigging.animate(rig)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                          export_tangents=False, export_image_format="JPEG", export_image_quality=88,
                          export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True)
say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
if WORK:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
