"""Derives the game's Weirbow from the high-detail one, which stays as it is.

Run: blender -b REST.blend -P derive.py -- OUT.glb [WORK_FOLDER [TEXTURE_SIZE]]

REST.blend is the high-detail one with its arms halfway up, which build.py makes with `--rest`.
A work folder gets a .blend of the result, the shapes and the raw bakes. Those take minutes,
so while they are there they are used again: delete *.npz after changing the high-detail model
or the shapes. A small texture is quick, for a first look. A size of 0 bakes nothing, which is
enough to pose with.

The method is the Bridgeward's and the Reedguard's. The shapes are in lowpoly.py. Their textures
are baked from the high-detail materials, each only from what it was made of. The far texture is
the near one made smaller, with what must be seen from far away drawn bolder. The file holds all
four looks, each plain and with one or both upgrades, near and far, on one skeleton with its
animations: see rig.py. Its scene shows only the first look.
"""

import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path[:0] = [HERE, ART]  # Its own modules come first: some have the same names as the others'.
sys.path += [os.path.join(ART, other) for other in ("reedguard", "bridgeward", "fordwright")]
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

import lowpoly  # noqa: E402
import rig as rigging  # noqa: E402
from bake import arrays, object_of, output, saved, setup_cycles  # noqa: E402
from bones import ease  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
SIZE = int(args[2]) if len(args) > 2 else 2048
SHRINK = 4  # How much smaller the far texture is.
GAP = 10  # Pixels between places in the near texture. Around what glows there are more, or its light would run into others.
FIERY = "Pot", "PotCoals", "FireTip", "Flame"
VERSIONS = {"": (False, False), "Weapon": (True, False), "Armour": (False, True), "Both": (True, True)}
scene = bpy.context.scene
begun = time.time()
for layer in bpy.context.view_layer.layer_collection.children:
    layer.exclude = False
bpy.context.view_layer.update()  # Or what was left out has no place yet.
high = {ob.name: ob for ob in bpy.data.objects if ob.type == "MESH"}


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --- Shapes ------------------------------------------------------------------

def packed():
    """Where each place in the texture is, in pixels of 2048. Each goes as high up as it can, tall ones first."""
    n, places = 1024, {}  # In steps of two pixels.
    used = np.zeros((n, n), np.int32)
    for name, (w, h) in sorted(lowpoly.ISLANDS.items(), key=lambda x: -x[1][1] ** 2.5 * x[1][0]):
        gap = GAP + 40 * (name in FIERY)
        a, b = -(-(h + gap) // 2), -(-(w + gap) // 2)
        c = np.pad(used.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        free = c[a:, b:] - c[:-a, b:] - c[a:, :-b] + c[:-a, :-b] == 0
        y, x = np.unravel_index(np.argmax(free), free.shape)
        if not free[y, x]:
            raise SystemExit(f"no room in the texture for {name}")
        used[y : y + a, x : x + b] = 1
        places[name] = int(x) * 2 + gap // 2, int(y) * 2 + gap // 2, w, h
    say(f"the texture is {sum(w * h for w, h in lowpoly.ISLANDS.values()) / 2048 ** 2:.0%} full")
    return places


PLACES = packed()


def welded(some, name):
    """Points, triangles, places in the texture and their names, the normal at each corner, and which are to be baked."""
    q = np.vstack([t for t, _, _ in some])
    uv = np.vstack([t[..., 3:] * np.array(PLACES[i][2:]) + PLACES[i][:2] for t, i, _ in some]) / 2048
    uv[..., 1] = 1 - uv[..., 1]
    baked = np.concatenate([np.full(len(t), b and i not in lowpoly.PAINTED) for t, i, b in some])
    island = np.concatenate([np.full(len(t), i) for t, i, _ in some])
    v, t = np.unique(np.round(q[..., :3].reshape(-1, 3), 5), axis=0, return_inverse=True)
    t = t.reshape(-1, 3)
    ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])
    t, uv, baked, island = t[ok], uv[ok], baked[ok], island[ok]
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    flat = np.cross(b - a, c - a)
    way, limit = unit(flat), next((x for n, x in sorted(lowpoly.HARD.items(), key=lambda x: -len(x[0])) if name.startswith(n)), -.5)
    faces = [[] for _ in v]
    for i, tri in enumerate(t):
        for p in tri:
            faces[p].append(i)
    normal = np.empty((len(t), 3, 3))
    for i, tri in enumerate(t):
        for k, p in enumerate(tri):
            near = [j for j in faces[p] if way[j] @ way[i] > limit]
            normal[i, k] = unit(flat[near].sum(0))
    return {"v": v, "t": t, "uv": uv, "n": normal, "baked": baked, "island": island}


def shapes(far):
    made = {name: welded(some, name) for name, some in lowpoly.build(high, far).items()}
    say("far" if far else "near", ", ".join(f"{n} {len(s['t'])}" for n, s in made.items()))
    return {f"{n}/{key}": x for n, s in made.items() for key, x in s.items()}


def by_name(flat):
    made = {}
    for key, x in flat.items():
        name, what = key.split("/")
        made.setdefault(name, {})[what] = x
    return made


def mesh_of(title, parts, m, only=None):
    """One mesh of some shapes. `parts` has the shapes by name, and `only` says which of the triangles."""
    v, t, uv, n, tag, count = [], [], [], [], [], 0
    for name, s in parts.items():
        some = s["t"] if only is None else s["t"][only[name]]
        kept, some = np.unique(some, return_inverse=True)
        v.append(s["v"][kept]), t.append(some.reshape(-1, 3) + count)
        uv.append(s["uv"] if only is None else s["uv"][only[name]]), n.append(s["n"] if only is None else s["n"][only[name]])
        tag += [name] * len(kept)
        count += len(kept)
    ob = object_of(title, np.vstack(v), np.vstack(t))
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.vstack(uv).astype(np.float32).ravel())
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set(np.vstack(n).reshape(-1, 3))
    ob.data.materials.append(m)
    return ob, tag


def shown_under(some, covers, may):
    """Which triangles can still be seen under the armour. `may` has the shapes of which some can be left out."""
    tree = {name: BVHTree.FromPolygons(some[name]["v"].tolist(), some[name]["t"].tolist()) for name in covers}
    i = np.arange(90) + .5
    up, turn = 1 - 2 * i / 90, np.pi * (1 + 5 ** .5) * i
    ways = np.stack([np.sqrt(1 - up * up) * np.cos(turn), np.sqrt(1 - up * up) * np.sin(turn), up], 1)
    only = {}
    for name in may:
        s = some[name]
        only[name] = np.ones(len(s["t"]), bool)
        for k, corners in enumerate(s["v"][s["t"]]):
            n = unit(np.cross(corners[1] - corners[0], corners[2] - corners[0]))
            free = 0
            for spot in (corners.mean(0), *(corners * .7 + corners.mean(0) * .3)):
                open_ = ways[ways @ n > .15]
                free = max(free, np.mean([all(t.ray_cast(Vector(spot + n * .001), Vector(w), .35)[0] is None for t in tree.values()) for w in open_]))
            only[name][k] = free > .25
    return only


# --- Textures ----------------------------------------------------------------

def show(what):
    """Makes the high-detail materials glow with what is to be baked.

    "color" is the base colour. "extra" has roughness in red, metal in green, and in blue
    whether there is anything here: 1, or a half for what is made of hairs. "fire" is what glows.
    """
    for m in {slot.material for ob in high.values() for slot in ob.material_slots}:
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
        elif what == "fire":
            feed("Emission Color", glow.inputs["Color"])
            feed("Emission Strength", glow.inputs["Strength"])
        else:
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            feed("Metallic", both.inputs["Green"])
            both.inputs["Blue"].default_value = .5 if m.name.startswith("Hair") else 1
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def bake(low, sources, reach, kind):
    for ob in [*sources, low]:
        ob.hide_render = False
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [*sources, low]:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.bake(type=kind, use_clear=False, margin=0, use_selected_to_active=bool(sources), cage_extrusion=reach,
                        max_ray_distance=reach * 2.5, normal_space="TANGENT")
    for ob in [*sources, low]:
        ob.hide_render = True


ALONE = "Bow", "Arrow", "FireTip", "Pot"  # These move away from all others.


def baked(m):
    """Pictures of all shapes, as arrays by what they show."""
    for ob in high.values():
        ob.hide_render = True
        for n in ob.material_slots[0].material.node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION":
                n.only_local = True  # The low mesh isn't there to cast shade.
    for mesh in {ob.data for ob in high.values()}:  # Shading that looks for hollows needs to know which side is out.
        v, t = arrays(mesh)
        v = v - v.mean(0)
        if np.einsum("ij,ij->", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]])) < 0:
            mesh.flip_normals()
    lows = {}
    for island in lowpoly.ISLANDS:
        some = {name: s["baked"] & (s["island"] == island) for name, s in near.items()}
        some = {name: x for name, x in some.items() if x.any()}
        if some:
            lows[island] = mesh_of("Low" + island, {name: near[name] for name in some}, m, some)[0]
            lows[island].hide_render = True
    say("nothing bakes", [i for i in lowpoly.ISLANDS if i not in lows and i not in lowpoly.PAINTED])
    tree = m.node_tree

    def each(look):
        if look != "normal":
            show(look)
        for name, low in lows.items():
            if look == "fire" and name not in FIERY:
                continue
            sources, reach = next(lowpoly.SOURCES[n] for n in sorted(lowpoly.SOURCES, key=len)[::-1] if name.startswith(n))
            bake(low, [high[lowpoly.full(n)] for n in sources.split()], reach, "NORMAL" if look == "normal" else "EMIT")

    def shade():
        """How open each place is, among what stays beside it when they move."""
        glow, open_ = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeAmbientOcclusion")
        open_.samples, open_.inputs["Distance"].default_value = 32, .25
        tree.links.new(open_.outputs["Color"], glow.inputs[0])
        tree.links.new(glow.outputs[0], output(tree))
        of = {n: next(k for k, s in near.items() if (s["island"] == n).any()) for n in lows}
        for name, low in lows.items():
            if name.startswith(ALONE):
                own = []
            elif name.startswith("HandLeft"):
                own = ["Bracer", "SleeveLeft"]
            else:
                own = [n for n in lows if of[n] in lowpoly.SHARED and not n.startswith(ALONE) and not (n.startswith("Bill") and name.startswith("Head"))]
                own += [n for n in lows for some in (lowpoly.PLATE, lowpoly.CAPE) if of[n] in some and of[name] in some]
                own += [n for n in lows if name[-1] in "ABCD" and n.startswith("Head") and n[-1] == name[-1]] if name.startswith("Hand") else []
            for n in own:
                lows[n].hide_render = False
            bake(low, [], 0, "EMIT")
            for n in own:
                lows[n].hide_render = True
        tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
        tree.nodes.remove(glow), tree.nodes.remove(open_)

    target, images = tree.nodes.new("ShaderNodeTexImage"), {}
    tree.nodes.active = target
    for look in ("normal", "color", "extra", "fire", "open"):
        image = bpy.data.images.new(look, SIZE, SIZE, float_buffer=True, alpha=True)
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.zeros(SIZE * SIZE * 4, np.float32))
        target.image = image
        shade() if look == "open" else each(look)
        pixels = np.empty(SIZE * SIZE * 4, np.float32)
        image.pixels.foreach_get(pixels)
        images[look] = pixels.reshape(-1, 4)[:, :3].astype(np.float16)
        bpy.data.images.remove(image)
        say("baked", look)
    tree.nodes.remove(target)
    for low in lows.values():
        bpy.data.objects.remove(low)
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


def place(name, more=0):
    """The rows and columns of a place in the texture. Its first row is at the top."""
    x, y, w, h = (int(round(k * SIZE / 2048)) for k in PLACES[name])
    return slice(max(y - more, 0), y + h + more), slice(max(x - more, 0), x + w + more)


def across(name):
    """From 0 to 1 over a place, to the right and down."""
    rows, columns = place(name)
    h, w = rows.stop - rows.start, columns.stop - columns.start
    return np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)


IVORY, GOLD, TEAL, SLATE = np.array([.68, .61, .47]), np.array([.66, .43, .14]), np.array([.010, .185, .165]), np.array([.16, .20, .27])


def painted(color, rough, open_, fire):
    """What isn't baked: feathers in the quiver, the string and the flames."""
    for name in lowpoly.PAINTED:
        a = place(name, 4)
        open_[a], fire[a], rough[a] = 1, 0, (0, .8, 0)
        u, v = across(name)
        here = place(name)
        side = np.abs(u - .5) * 2
        if name.startswith("Vane"):
            barbs = np.sin((v * 34 + side * 5) * np.pi) * .06 + np.sin((v * 11 + side * 2.2) * np.pi) * .05
            base, tip = (IVORY, TEAL) if name == "VaneIvory" else (TEAL, IVORY)
            c = np.where((v < .16)[..., None], tip, base) * (1 + barbs)[..., None]
            c = np.where((np.abs(v - .185) < .022)[..., None], GOLD * .8, c)
            c = np.where((side < .13)[..., None], IVORY * .75, c) * (1 - .28 * side ** 3)[..., None]
            color[a] = c.mean((0, 1))
            color[here] = c
        elif name == "String":
            color[a] = .62, .56, .43
        else:  # Yellow at the root, and red at the tips.
            at = [0, .25, .55, .85, 1]
            heat = v * (1 - .25 * side ** 2)  # The tip is at the top.
            red, green, blue = (np.interp(heat, at, x) for x in ([.45, .90, 1, 1, 1], [.020, .10, .22, .36, .44], [.0, .003, .012, .035, .06]))
            fire[a] = 1, .3, .03
            fire[here] = np.stack([red, green, blue], -1)
            color[a] = .10, .03, .01


def bolder(color):
    """What must be seen from far away."""
    # The limbs are ivory, with teal bands.
    u, v = across("BowLimb")
    c = color[place("BowLimb")]
    teal = c[..., 1] > c[..., 0] * 1.35
    c[:] = np.where(teal[..., None], TEAL * 1.5, c * 1.25)
    # The feathers go from white to slate.
    c = color[place("Cape")]
    light = c @ np.array([.21, .72, .07])
    c[:] = c + (light[..., None] > .30) * (np.array([.80, .78, .72]) - c) * .35 + (light[..., None] <= .30) * (SLATE * 1.2 - c) * .30
    for name, much in (("SkirtIvory", 1.10), ("SkirtTeal", 1.18), ("Coat", 1.15), ("Creel", 1.12), ("Hood", 1.18), ("Bill", 1.1), ("VaneIvory", 1.2), ("VaneTeal", 1.3), ("ArrowShaft", 1.3)):
        color[place(name)] *= much


def finished(images):
    """Colours, roughness, normals and what glows, for the game, near and far."""
    images = {look: x.reshape(SIZE, SIZE, 3)[::-1].astype(np.float32) for look, x in images.items()}  # The first row at the top.
    known = images["extra"][..., 2] > .25
    normal = images["normal"] * 2 - 1
    normal[normal[..., 2] < 0] *= -1
    normal[..., 2] = np.maximum(normal[..., 2], .25)
    hairs = filled(np.clip(2 - 2 * images["extra"][..., 2:3], 0, 1), known)
    normal = unit(np.where(known[..., None], normal, [0, 0, 1]) * (1 - hairs * .65) + np.array([0, 0, 1]) * hairs * .65)
    for name in "SkirtIvory", "SkirtTeal":  # In a low sun, their pleats would be stripes.
        a = place(name, 4)
        normal[a] = unit(normal[a] * [.42, .42, 1])
    extra, color = filled(images["extra"], known), filled(images["color"], known)
    open_ = filled(images["open"], images["open"].sum(2) > 0)[..., :1]
    rough = np.stack([0 * extra[..., 0], np.maximum(np.clip(extra[..., 0], .30, 1), .72 * hairs[..., 0]), np.clip(extra[..., 1], 0, 1)], -1)
    fire = np.maximum(images["fire"], 0)
    fire = fire / max(np.percentile(fire[fire.max(-1) > 0], 97), 1e-6) if fire.max() > 0 else fire
    fire = fire / np.maximum(fire.max(-1, keepdims=True), 1)  # Or the brightest of it would turn white.
    # A bundle that burns is black, and glows in its cracks.
    a = place("FireTip", 4)
    glow = fire[a].max(-1, keepdims=True)
    fire[a] = np.array([.30, .030, .001]) + np.array([.70, .25, .02]) * ease((.34 - glow) / .30)
    color[a] = np.minimum(color[a], .05)
    painted(color, rough, open_, fire)
    # A little more light under the bill.
    for x in "ABCD":
        color[place("Head" + x, 4)] *= 1.25
    # Plates don't take on the colour of the grass.
    for name in lowpoly.ISLANDS:
        if name.startswith(("Cuirass", "Shell", "Lame", "Shin", "Knee", "Cap")) and not name.startswith("Cape") and "Strap" not in name:
            a = place(name, 4)
            color[a] = color[a] * (1 - .20 * rough[a][..., 2:3])
            rough[a] = rough[a] * [0, 1, .80] + [0, .08, 0]
    light = color @ np.array([.21, .72, .07], np.float32)
    color = np.maximum(light[..., None] + (color - light[..., None]) * 1.08, 0) * (.50 + .50 * open_)
    far_color = color.copy()
    bolder(far_color)

    def smaller(x, by):
        n = len(x) // by
        return x.reshape(n, by, n, by, -1).mean((1, 3))

    return {"Near": {"color": color, "rough": smaller(rough, 2), "normal": normal * .5 + .5, "fire": smaller(fire, 2)},
            "Far": {"color": smaller(far_color, SHRINK), "rough": smaller(rough, SHRINK * 2), "fire": smaller(fire, SHRINK * 2)}}


def material(name, images):
    m = bpy.data.materials.new("Weirbow" + name)
    m.use_nodes = True
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]

    def texture(what, srgb):
        n = tree.nodes.new("ShaderNodeTexImage")
        pixels = images[what][::-1]
        n.image = saved(f"{m.name}_{what}", pixels.reshape(-1, 3), srgb, len(pixels))
        return n.outputs[0]

    if not images:
        return m
    tree.links.new(texture("color", True), shader.inputs["Base Color"])
    tree.nodes.active = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", False), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])
    tree.links.new(texture("fire", True), shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = rigging.FIRE
    if "normal" in images:
        bend = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(texture("normal", False), bend.inputs["Color"])
        tree.links.new(bend.outputs[0], shader.inputs["Normal"])
    return m


# --- The file ----------------------------------------------------------------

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


setup_cycles()
scene.cycles.use_light_tree = False
near, far = (by_name(cached("shapes" + name, lambda: shapes(name == "Far"))) for name in ("Near", "Far"))
seen = cached("seen", lambda: shown_under(near, ("Cuirass", "Cap"), ("Coat", "Hood")))
looks = {}
if SIZE:
    looks = finished(cached(f"bakes{SIZE}", lambda: baked(bpy.data.materials.new("Baked"))))
for ob in high.values():
    bpy.data.objects.remove(ob)  # From memory only: this file is never saved.
bpy.ops.outliner.orphans_purge(do_recursive=True)
skeleton = rigging.make_rig()
made = []
for look in lowpoly.LOOKS:
    for name, parts in ("Near", near), ("Far", far):
        m = bpy.data.materials.get("Weirbow" + name) or material(name, looks.get(name))
        for kind, (pitch, plate) in VERSIONS.items():
            some = {n: parts[n] for n in lowpoly.worn(look, pitch, plate) if n in parts}
            only = {n: seen[n] if plate and name == "Near" and n in seen else np.ones(len(s["t"]), bool) for n, s in some.items()}
            ob, tag = mesh_of(look + name + kind, {n: s for n, s in some.items() if only[n].any()}, m, only)
            rigging.attach(skeleton, ob, tag)
            made.append(ob)
            say(ob.name, len(ob.data.polygons), "triangles")
rigging.animate(skeleton)
bpy.ops.object.select_all(action="DESELECT")
for ob in [skeleton, *made]:
    ob.select_set(True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True, export_tangents=False, export_image_format="JPEG",
                          export_image_quality=88, export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True)
only_show(OUT, [list(lowpoly.LOOKS)[0] + name for name in ("Near", "Far")])
say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
if WORK:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
