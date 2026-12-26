"""Derives the game's Fordlance from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb [WORK_FOLDER]

A work folder gets a .blend of the result and the raw bakes. Baking takes minutes,
so while the bakes are there they are used again: delete bakes*.npz after changing
the high-detail model or the shapes.

The file holds a near and a far mesh on one skeleton, with its animations: see rig.py.
Each comes in four versions, with and without what the upgrades add.
"""

import json
import os
import struct
import sys
import time

import bmesh
import bpy
import numpy as np
import openvdb
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig as rigging  # noqa: E402
from bake import apply, arrays, object_of, output, saved, setup_cycles  # noqa: E402
from bones import pieces  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
SIZE = 2048
scene = bpy.context.scene

# For each part of the game's model: the high-detail objects its look comes from, those
# its shape comes from, how to make it, and triangles near and far. Fused ones have a
# voxel size, and how much thicker to make them, so that hairs and gaps close up.
PARTS = {
    "Horse": (["Coat", "Eyes", "Bridle"], ["Coat"], (.006, .0), 1500, 440),
    "Hooves": (["Hooves"], ["Hooves"], "as is", 120, 40),
    "Fetlocks": (["Fetlocks"], ["Fetlocks"], (.010, .006), 480, 130),
    "Mane": (["Mane"], ["Mane"], (.012, .008), 520, 130),
    "Tail": (["Tail"], ["Tail"], (.012, .008), 170, 50),
    "Face": (["FacePlate", "FaceBrass"], ["FacePlate", "FaceBrass"], (.006, .002), 400, 90),
    "Crest": (["Crest"], ["Crest"], (.007, .005), 130, 36),
    "Cloth": (["Cloth"], ["Cloth"], "one side", 1150, 340),
    "Saddle": (["Saddle", "SaddleBrass"], ["Saddle", "SaddleBrass"], (.010, .002), 320, 70),
    "Reins": (["Reins"], ["Reins"], (.010, .006), 90, 0),
    "Rider": (["Plate", "Brass", "Mail", "Dark", "Straps"],) * 2 + ((.0075, .004), 2700, 640),
    "Plumes": (["Plumes"], ["Plumes"], (.007, .005), 230, 60),
    "Cloak": (["Cloak"], ["Cloak"], "one side", 280, 90),
    "Shield": (["Shield", "ShieldBrass"], ["Shield"], "as is", 200, 56),
    "Lance": (["Lance", "Grip", "Guard", "LanceBrass"], ["Lance", "Guard"], "as is", 230, 70),
    "Pennon": (["Pennon"], ["Pennon"], "one side", 110, 40),
    "Blade": (["Blade"], ["Blade"], "as is", 40, 16),
    "RiverBlade": (["RiverBlade"], ["RiverBlade"], "as is", 72, 28),
    "Barding": (["Barding", "BardingTrim"],) * 2 + ((.010, .002), 700, 170),
}
NAMES = list(PARTS)
# What each version of a mesh leaves out.
VERSIONS = {"": ("RiverBlade", "Barding"), "Weapon": ("Blade", "Barding"),
            "Armour": ("RiverBlade",), "Both": ("Blade",)}
begun = time.time()


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


high = {ob.name: ob for ob in scene.objects if ob.type == "MESH"}


# --- Fewer triangles -------------------------------------------------------

def merged(names):
    vs, ts, count = [], [], 0
    for name in names:
        v, t = arrays(high[name].data)
        vs.append(v)
        ts.append(t + count)
        count += len(v)
    return np.vstack(vs), np.vstack(ts)


def used(v, t):
    kept, t = np.unique(t, return_inverse=True)
    return v[kept], t.reshape(-1, 3)


def one_side(v, t):
    """Cloth is a front and then a back, sewn together. Keeps the front."""
    label = pieces(len(v), t)
    count = np.bincount(label)
    first = np.full(len(count), len(v))
    np.minimum.at(first, label, np.arange(len(v)))
    front = np.arange(len(v)) - first[label] < count[label] / 2
    v, t = used(v, t[front[t].all(1)])
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    away = (a - [0, 0, 1.2]) * [1, .3, 1]  # From the middle of the horse.
    return v, t if np.einsum("ij,ij->", np.cross(b - a, c - a), away) > 0 else t[:, ::-1]


def fuse(v, t, voxel, grow):
    """One skin around everything, without what is shut inside."""
    grid = openvdb.FloatGrid.createLevelSetFromPolygons(
        (v / voxel).astype(np.float32), triangles=t.astype(np.uint32),
        transform=openvdb.createLinearTransform(1.0), halfWidth=grow / voxel + 2)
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
    return made


def ways(count):
    """Evenly spread directions."""
    i = np.arange(count) + .5
    up, turn = 1 - 2 * i / count, np.pi * (1 + 5 ** .5) * i
    out = np.sqrt(1 - up * up)
    return [Vector(w) for w in np.stack([out * np.cos(turn), out * np.sin(turn), up], 1)]


def visible(v, t, tree):
    """The triangles that can be seen from somewhere."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    seen = np.zeros(len(t), bool)
    around = ways(60)
    for i, (at, n) in enumerate(zip((a + b + c) / 3, normal)):
        at, n = Vector(at), Vector(n)
        start = at + n * .004
        seen[i] = any(tree.ray_cast(start, way, .6)[0] is None for way in around if way.dot(n) > .1)
    return seen


def near_shapes():
    rough = {}
    for name, (_, sources, how, budget, _) in PARTS.items():
        v, t = merged(sources)
        if how == "one side":
            v, t = one_side(v, t)
        elif how != "as is":
            v, t = fuse(v, t, *how)
        rough[name] = fewer(v, t, budget * 4)
    say("rough shapes")
    solid = [name for name in PARTS if name not in ("RiverBlade", "Barding")]
    shapes = {}

    def tree_of(names):
        at = np.cumsum([0] + [len(rough[n][0]) for n in names])
        return BVHTree.FromPolygons(np.vstack([rough[n][0] for n in names]).tolist(),
                                    np.vstack([rough[n][1] + s for n, s in zip(names, at)]).tolist())

    everything = tree_of(solid)
    with_barding = tree_of(solid + ["Barding"])
    for name, (_, _, how, budget, _) in PARTS.items():
        v, t = rough[name]
        if how != "one side" and "Blade" not in name:
            t = t[visible(v, t, with_barding if name == "Barding" else everything)]
        shapes[name] = fewer(*used(v, t), budget)
        say(f"  near {name}: {len(t)} of {len(rough[name][1])} seen, {len(shapes[name][1])} kept")
    return shapes


def join(name, shapes):
    """One mesh, and which part each vertex came from."""
    vs, ts, tags, count = [], [], [], 0
    for tag, part in enumerate(NAMES):
        if part in shapes:
            v, t = shapes[part]
            vs.append(v)
            ts.append(t + count)
            tags.append(np.full(len(v), tag))
            count += len(v)
    ob = object_of(name, np.vstack(vs), np.vstack(ts))
    ob.data.attributes.new("part", "INT", "POINT").data.foreach_set(
        "value", np.concatenate(tags).astype(np.int32))
    ob.data.validate()
    ob.data.shade_smooth()
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.3, island_margin=0.0015, area_weight=0.3)
    bpy.ops.object.mode_set(mode="OBJECT")
    say(name, len(ob.data.polygons), "triangles")
    return ob


def parts_of(ob):
    part = np.empty(len(ob.data.vertices), np.int32)
    ob.data.attributes["part"].data.foreach_get("value", part)
    return part


# --- Textures --------------------------------------------------------------

def apart(ob, way):
    """Moves the parts away from each other, so that each only sees its own source."""
    v, _ = arrays(ob.data)
    tag = parts_of(ob)
    v = v + way * np.stack([tag % 5 * 6, tag // 5 * 6, tag * 0], 1)
    ob.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
    ob.data.update()


def show(what):
    """Makes the high-detail materials glow with what is to be baked.

    "color" is the base colour. "extra" has roughness in red, metal in green, and in blue
    what is made of hairs.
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
            both.inputs["Blue"].default_value = m.name in ("Hair", "Feathers")
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def bake(sources, low, size, reach, looks):
    """Images of the sources on the low mesh. `looks` has what to do before each."""
    kept = os.path.join(WORK, f"bakes{low.name}.npz") if WORK else None
    m = bpy.data.materials.new("Fordlance" + low.name)
    m.use_nodes = True
    low.data.materials.append(m)
    if kept and os.path.exists(kept):
        return m, dict(np.load(kept))
    target = m.node_tree.nodes.new("ShaderNodeTexImage")
    m.node_tree.nodes.active = target
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [*sources, low]:
        ob.hide_set(False)
        ob.hide_render = False
        ob.select_set(True)
    bpy.context.view_layer.objects.active = low
    images = {}
    for name, prepare in looks.items():
        image = bpy.data.images.new(f"{low.name}_{name}", size, size, float_buffer=True)
        image.colorspace_settings.name = "Non-Color"
        target.image = image
        prepare()
        bpy.ops.object.bake(type="NORMAL" if name == "normal" else "EMIT",
                            use_selected_to_active=True, cage_extrusion=reach,
                            max_ray_distance=reach * 2.6, margin=8, normal_space="TANGENT")
        pixels = np.empty(size * size * 4, np.float32)
        image.pixels.foreach_get(pixels)
        images[name] = pixels.reshape(-1, 4)
        bpy.data.images.remove(image)
        say("baked", low.name, name)
    m.node_tree.nodes.remove(target)
    if kept:
        np.savez_compressed(kept, **images)
    return m, images


def finish(m, images, size):
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    rough = np.zeros_like(images["extra"])
    rough[:, 1] = np.clip(images["extra"][:, 0], .28, 1)  # glTF keeps it in green,
    rough[:, 2] = np.clip(images["extra"][:, 1], 0, 1)  # and metal in blue.
    # Single hairs would glitter from afar.
    hairs = np.clip(images["extra"][:, 2:3], 0, 1)
    rough[:, 1] = np.maximum(rough[:, 1], .72 * hairs[:, 0])
    if "normal" in images:
        flat = images["normal"][:, :3] * (1 - hairs * .65) + np.array([.5, .5, 1]) * hairs * .65
        images["normal"] = np.c_[flat, images["normal"][:, 3:]]
    color = np.clip(images["color"][:, :3], 0, 1)
    light = color @ [.21, .72, .07]
    color = light[:, None] + (color - light[:, None]) * 1.12
    # Without anything to reflect, pale steel would look like plaster.
    color *= 1 - .45 * np.clip(images["extra"][:, 1:2], 0, 1)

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
    tree.links.new(texture("normal", images["normal"], False), bend.inputs["Color"])
    tree.links.new(bend.outputs[0], shader.inputs["Normal"])


# --- The file --------------------------------------------------------------

def version(ob, name, without):
    """A copy without some of its parts."""
    copy = ob.copy()
    copy.data = ob.data.copy()
    copy.name = copy.data.name = name
    scene.collection.objects.link(copy)
    gone = np.isin(parts_of(copy), [NAMES.index(part) for part in without])
    mesh = bmesh.new()
    mesh.from_mesh(copy.data)
    mesh.verts.ensure_lookup_table()
    bmesh.ops.delete(mesh, geom=[mesh.verts[i] for i in np.flatnonzero(gone)], context="VERTS")
    mesh.to_mesh(copy.data)
    mesh.free()
    return copy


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


setup_cycles()
scene.cycles.use_light_tree = False
near_parts = near_shapes()
near = join("Near", near_parts)
far = join("Far", {name: fewer(*near_parts[name], PARTS[name][4]) for name in PARTS if PARTS[name][4]})
far.hide_render = True
for m in {ob.data.materials[0] for ob in high.values()}:
    for n in m.node_tree.nodes:
        if n.type == "AMBIENT_OCCLUSION":
            n.only_local = True  # The low mesh isn't there to cast shade.
for ob in high.values():  # Shading that looks for hollows needs to know which side is out.
    v, t = arrays(ob.data)
    if np.einsum("ij,ij->", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])) < 0:
        ob.data.flip_normals()
        say("turned", ob.name)
for tag, (looks, *_) in enumerate(PARTS.values()):
    for name in looks:
        high[name].location = (tag % 5 * 6, tag // 5 * 6, 0)
apart(near, 1)
material, images = bake(list(high.values()), near, SIZE, .030, {
    "normal": lambda: None, "color": lambda: show("color"), "extra": lambda: show("extra")})
for ob in high.values():
    bpy.data.meshes.remove(ob.data)  # From memory only: this file is never saved.
bpy.ops.outliner.orphans_purge(do_recursive=True)

# The far one takes its look from the near one, which is much quicker.
tree = material.node_tree
glow, picture = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeTexImage")
tree.links.new(picture.outputs[0], glow.inputs[0])


def show_near(name):
    picture.image = bpy.data.images.new("Near", SIZE, SIZE, float_buffer=True)
    picture.image.colorspace_settings.name = "Non-Color"
    picture.image.pixels.foreach_set(images[name].ravel())
    tree.links.new(glow.outputs[0], output(tree))


apart(far, 1)
far_material, far_images = bake([near], far, SIZE // 4, .06, {
    name: lambda name=name: show_near(name) for name in ("color", "extra")})
apart(near, -1), apart(far, -1)
tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
tree.nodes.remove(glow), tree.nodes.remove(picture)
finish(material, images, SIZE)
finish(far_material, far_images, SIZE // 4)
rig = rigging.make_rig()
shown = []
for whole in (near, far):
    rigging.attach(rig, whole, np.array(NAMES)[parts_of(whole)])
    name = whole.name
    whole.name = whole.data.name = name + "Whole"
    shown += [version(whole, name + kind, without) for kind, without in VERSIONS.items()]
    bpy.data.objects.remove(whole)
rigging.animate(rig)
bpy.ops.object.select_all(action="DESELECT")
for ob in [rig, *shown]:
    ob.hide_render = False
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                          export_tangents=False, export_image_format="JPEG",
                          export_image_quality=88, export_animations=True,
                          export_animation_mode="ACTIONS", export_optimize_animation_size=True)
only_show(OUT, ["Near", "Far"])
say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
if WORK:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
