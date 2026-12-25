"""Derives the game's Rootstag from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb [WORK_FOLDER]

A work folder gets a .blend of the result and the raw bakes. Baking takes minutes,
so while the bakes are there they are used again: delete bakes*.npz after changing
the high-detail model or the shapes.

The shapes are the high-detail meshes with fewer triangles, and the textures are
baked from its materials. The file holds a standing mesh and ten of a gallop, each
near (N) and far (F): N_stand, N_0 ... N_9, F_stand, F_0 ... F_9.
"""

import os
import sys
import tempfile
import time

import bpy
import numpy as np

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
FRAMES = 10
SIZE = 2048
scene = bpy.context.scene

# For each high-detail object: voxel size to fuse it (0 keeps its pieces), the
# thinnest piece to keep, and triangles near and far.
PARTS = {
    "Roots": (0.020, 0.0075, 2700, 700),
    "Bones": (0, 0.0062, 1500, 300),
    "Antlers": (0, 0.0100, 620, 220),
    "Lichen": (0.026, 0, 460, 130),
    "Hooves": (0, 0.0150, 160, 48),
    "Iron": (0, 0, 60, 24),
    "Bronze": (0, 0.0085, 240, 0),
    "Core": (0, 0, 420, 90),
    "Ember": (0, 0.0300, 120, 40),
}
begun = time.time()


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


# Triangles kept for the lower legs far away, which would vanish otherwise.
SHINS = {"Roots": 300, "Bones": 200}
high = {ob.name: ob for ob in scene.objects if ob.type == "MESH"}


# --- Fewer triangles -------------------------------------------------------

def arrays(mesh):
    v = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", v)
    mesh.calc_loop_triangles()
    t = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", t)
    return v.reshape(-1, 3), t.reshape(-1, 3)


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


def object_of(name, v, t):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v, [], t)
    ob = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(ob)
    return ob


def apply(ob, kind, **settings):
    m = ob.modifiers.new(kind, kind)
    for key, value in settings.items():
        setattr(m, key, value)
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier=m.name)


def keep_pieces(v, t, good):
    """The pieces whose measurements pass `good(thickness, area)`."""
    label = pieces(len(v), t)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cross = np.cross(b - a, c - a)
    of = label[t[:, 0]]
    area = np.bincount(of, np.linalg.norm(cross, axis=1) / 2)
    middle = np.stack([np.bincount(label, v[:, i]) for i in range(3)], 1)
    middle /= np.bincount(label)[:, None]
    volume = np.bincount(of, np.einsum("ij,ij->i", a - middle[of], cross) / 6)
    t = np.where(volume[of, None] < 0, t[:, ::-1], t)  # Outside out.
    volume = np.abs(volume)
    t = t[good(2 * volume / np.maximum(area, 1e-9), area)[of]]
    used, t = np.unique(t, return_inverse=True)
    return v[used], t.reshape(-1, 3)


near_parts = {}


def shrink(name, far):
    voxel, thinnest, *budgets = PARTS[name]
    budget = budgets[far]
    if not budget:
        return None
    if far:  # From the near one, whose thin legs are already whole.
        v, t = near_parts[name]
        shins = v[t].mean(1)[:, 2] < 0.85
        shin_budget = SHINS.get(name, 0)
        pieces_made = []
        for chosen, triangles in ([(shins, shin_budget), (~shins, budget)] if shin_budget
                                  else [(shins | True, budget)]):
            used, some = np.unique(t[chosen], return_inverse=True)
            ob = object_of(name + "Far", v[used], some.reshape(-1, 3))
            apply(ob, "DECIMATE", ratio=min(1, triangles / chosen.sum()),
                  use_collapse_triangulate=True)
            pieces_made.append(arrays(ob.data))
            bpy.data.objects.remove(ob)
        starts = np.cumsum([0] + [len(p[0]) for p in pieces_made])
        made = (np.vstack([p[0] for p in pieces_made]),
                np.vstack([p[1] + at for p, at in zip(pieces_made, starts)]))
        say("  far", name, len(made[1]))
        return made
    v, t = arrays(high[name].data)
    v, t = keep_pieces(v, t, lambda thick, area: thick >= thinnest)
    ob = object_of(name + "Low", v, t)
    apply(ob, "WELD", merge_threshold=0.0002)
    if voxel:
        apply(ob, "REMESH", mode="VOXEL", voxel_size=voxel)
        v, t = arrays(ob.data)
        v, t = keep_pieces(v, t, lambda thick, area: area > (0.05 if name == "Roots" else 0.10))
        bpy.data.objects.remove(ob)
        ob = object_of(name + "Low", v, t)
    apply(ob, "DECIMATE", ratio=min(1, budget / len(t)), use_collapse_triangulate=True)
    v, t = arrays(ob.data)
    bpy.data.objects.remove(ob)
    say("  near", name, len(t))
    near_parts[name] = v, t
    return v, t


def join(far):
    """One mesh, and which part each vertex came from."""
    vs, ts, tags, count = [], [], [], 0
    for tag, name in enumerate(PARTS):
        made = shrink(name, far)
        if made:
            vs.append(made[0])
            ts.append(made[1] + count)
            tags.append(np.full(len(made[0]), tag))
            count += len(made[0])
    ob = object_of("Far" if far else "Near", np.vstack(vs), np.vstack(ts))
    ob.data.attributes.new("part", "INT", "POINT").data.foreach_set(
        "value", np.concatenate(tags).astype(np.int32))
    ob.data.validate()
    ob.data.shade_smooth()
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.4, island_margin=0.0015, area_weight=0.3)
    bpy.ops.object.mode_set(mode="OBJECT")
    say(ob.name, len(ob.data.polygons), "triangles")
    return ob


# --- Textures --------------------------------------------------------------

def setup_cycles():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 6


def output(tree):
    return next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]


def show(what):
    """Makes the high-detail materials glow with what is to be baked.

    "color" is the base colour. "extra" has roughness in red and fire in green.
    """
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
        else:
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            feed("Emission Strength", both.inputs["Green"])
            scale = tree.nodes.new("ShaderNodeMath")  # Strengths go up to about 14.
            scale.operation = "DIVIDE"
            scale.inputs[1].default_value = 14
            if both.inputs["Green"].links:
                tree.links.new(both.inputs["Green"].links[0].from_socket, scale.inputs[0])
            else:
                scale.inputs[0].default_value = 0
            tree.links.new(scale.outputs[0], both.inputs["Green"])
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def bake(sources, low, size, reach, looks):
    """Images of the sources on the low mesh. `looks` has what to do before each."""
    kept = os.path.join(WORK, f"bakes{low.name}.npz") if WORK else None
    m = bpy.data.materials.new("Rootstag" + low.name)
    m.use_nodes = True
    low.data.materials.append(m)
    if kept and os.path.exists(kept):
        return m, dict(np.load(kept))
    target = m.node_tree.nodes.new("ShaderNodeTexImage")
    m.node_tree.nodes.active = target
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [*sources, low]:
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


def saved(name, pixels, srgb, size):
    """An 8-bit image file from linear pixels."""
    rgb = np.clip(pixels[:, :3], 0, 1)
    if srgb:
        rgb = np.where(rgb < .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    image = bpy.data.images.new(name, size, size)
    image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    image.pixels.foreach_set(np.c_[rgb, np.ones(len(rgb))].astype(np.float32).ravel())
    image.filepath_raw = os.path.join(tempfile.mkdtemp(), name + ".png")
    image.file_format = "PNG"
    image.save()
    return image


def finish(m, images, size):
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    heat = np.clip(images["extra"][:, 1:2], 0, 1) * 14
    fire = (1 - np.exp(-heat * .6)) * [1, .115, .002]
    rough = np.zeros_like(images["extra"])
    rough[:, 1] = np.clip(images["extra"][:, 0], .35, 1)  # glTF keeps it in green.
    # In daylight, bark would wash out to grey. Darken it, and leave the bones pale.
    color = np.clip(images["color"][:, :3], 0, 1)
    light = color @ [.21, .72, .07]
    color = light[:, None] + (color - light[:, None]) * 1.35
    color *= (.50 + .55 * ease((light - .10) / .30))[:, None]

    def texture(name, pixels, srgb, half=False):
        n = tree.nodes.new("ShaderNodeTexImage")
        if half:  # Roughness doesn't need the detail.
            pixels = pixels.reshape(size // 2, 2, size // 2, 2, -1).mean((1, 3))
            pixels = pixels.reshape(-1, pixels.shape[-1])
        n.image = saved(f"{m.name}_{name}", pixels, srgb, size // 2 if half else size)
        return n.outputs[0]

    tree.links.new(texture("color", color, True), shader.inputs["Base Color"])
    tree.links.new(texture("fire", fire, True), shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 3
    tree.nodes.active = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", rough, False, True), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    if "normal" not in images:
        return
    bend = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(texture("normal", images["normal"], False), bend.inputs["Color"])
    tree.links.new(bend.outputs[0], shader.inputs["Normal"])


# --- Gallop ----------------------------------------------------------------

def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def turned(p, pivot, angle):
    """Points turned about a sideways axis. A positive angle swings what hangs down forward."""
    y, z = p[:, 1] - pivot[0], p[:, 2] - pivot[1]
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([p[:, 0], pivot[0] + y * c - z * s, pivot[1] + y * s + z * c], 1)


def gallop(rest, part, phase):
    """The points at a moment of the stride, in step with the other riders' legs."""
    p = rest.copy()
    names = list(PARTS)
    limb = np.isin(part, [names.index(n) for n in ("Roots", "Bones", "Hooves", "Core")])
    x, y, z = rest.T
    # Side, front or hind, when it lands, and how far forward it stands at rest.
    for side, front, offset, shift in [(1, True, 0.0, .16), (-1, True, .7, -.10),
                                       (1, False, 2.9, -.08), (-1, False, 3.6, .18)]:
        angle = phase + offset
        swing = np.sin(angle) * (.62 if front else .58) - np.arctan(shift / 1.2)
        fold = max(np.cos(angle), 0.0)
        near = (y > .05) if front else (y < -.18)
        mine = limb & (x * side > .04) & near
        top = 1.42 if front else 1.40
        hip = ((.50, 1.36) if front else (-.60, 1.38))
        w = mine * ease((top - z) / .42)
        if front:  # Lowest joint first, so that each turns with those above it.
            knee = (.44 + shift * .6, .60)
            p = turned(p, knee, -1.35 * fold * mine * ease((.70 - z) / .18))
        else:
            hock, stifle = (-.93 + shift * .6, .66), (-.42, 1.02)
            p = turned(p, hock, .95 * fold * mine * ease((.74 - z) / .16))
            p = turned(p, stifle, -.95 * fold * mine * ease((1.10 - z) / .22))
        p = turned(p, hip, (swing + .35 * fold) * w)
    # Head down to charge, nodding with the stride.
    neck = ease((rest[:, 1] - .62) / .50) * ease((rest[:, 2] - 1.05) / .5 + .3)
    p = turned(p, (.70, 1.55), (-.30 + .06 * np.sin(phase + 1.2)) * neck)
    # The mane and tail stream back.
    hair = part == names.index("Lichen")
    low = np.clip((1.75 - rest[:, 2]) / .9, 0, 1) ** 1.3 * (hair & (rest[:, 1] > .4))
    p[:, 1] -= low * (.26 + .06 * np.sin(phase * 2))
    p = turned(p, (0, 1.3), np.full(len(p), np.cos(phase) * .07))
    p[:, 2] += np.sin(phase + .8) * .07
    # Never through the ground.
    p[:, 2] -= min(p[:, 2].min(), 0)
    return p


def poses(low, prefix):
    v, _ = arrays(low.data)
    part = np.empty(len(v), np.int32)
    low.data.attributes["part"].data.foreach_get("value", part)
    low.data.attributes.remove(low.data.attributes["part"])
    low.hide_render = True
    made = []
    for i in [None, *range(FRAMES)]:
        ob = low.copy()
        ob.data = low.data.copy()
        ob.name = ob.data.name = f"{prefix}_{'stand' if i is None else i}"
        scene.collection.objects.link(ob)
        p = v.copy() if i is None else gallop(v.astype(float), part, i / FRAMES * 2 * np.pi)
        p[:, 2] -= p[:, 2].min() if i is None else 0
        ob.data.vertices.foreach_set("co", p.astype(np.float32).ravel())
        ob.data.update()
        made.append(ob)
    return made


setup_cycles()
near, far = join(0), join(1)
far.hide_render = True
for ob in high.values():
    for n in ob.data.materials[0].node_tree.nodes:
        if n.type == "AMBIENT_OCCLUSION":
            n.only_local = True  # The low mesh isn't there to cast shade.
material, images = bake(list(high.values()), near, SIZE, .035, {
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


far_material, far_images = bake([near], far, SIZE // 4, .07, {
    name: lambda name=name: show_near(name) for name in ("color", "extra")})
tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
tree.nodes.remove(glow), tree.nodes.remove(picture)
finish(material, images, SIZE)
finish(far_material, far_images, SIZE // 4)
made = poses(near, "N") + poses(far, "F")
bpy.ops.object.select_all(action="DESELECT")
for ob in made:
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                          export_tangents=False, export_image_format="JPEG", export_image_quality=88,
                          export_animations=False)
say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
if WORK:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
