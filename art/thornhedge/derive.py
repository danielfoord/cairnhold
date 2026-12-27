"""Derives the game's Thornhedge from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb FOLDER

The folder gets the raw bakes, which take minutes. While they are there they are used again: delete *.npz after changing
the high-detail model or the shapes. A run stops after some of them and asks to be run again, so that others get their
turn at the graphics chip. The folder also gets `gate.blend`, with the first look in the stance of the high-detail model.

`lowpoly.py` builds the shapes, by hand and from few parts. What follows a line of the high-detail model is painted from
that, and what is simpler than it, from a twin with bark: see `twin.py`. Thorns, and boughs that hang from the hips, share
the place of one of a kind in the texture. All looks share one texture. The far one is smaller, with bolder flowers.

Blossom is on cards that are cut out by the alpha of the colour texture, where it is below `CUT`.
"""

import functools
import json
import os
import struct
import sys
import time
import zlib

import bpy
import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "mossbound")]
import lowpoly  # noqa: E402
import rig as rigging  # noqa: E402
import twin  # noqa: E402
from bake import arrays, object_of, output, saved, setup_cycles  # noqa: E402
from bones import pieces  # noqa: E402
from looks import LOOKS  # noqa: E402
from stance import stance  # noqa: E402

OUT, WORK = sys.argv[sys.argv.index("--") + 1 :]
FIRST = "Gate"  # The look that shared parts are painted in, and that the scene shows.
SIZE, GUTTER = 2048, 5
SHIFT = 200  # After so many seconds it doesn't begin another bake.
CUT = .4
scene = bpy.context.scene
begun = time.time()
# What is painted from the high-detail model itself. Everything else has a twin.
SOURCES = {"Point": "HardenedPoint HardenedCord", "Stake": "Stake StakeCord", "Flint": "Flint", "FlintBinding": "FlintCord FlintPitch FlintSplit", "Bough": "Bough", "Bars": "Bars Head", "BoneBars": "BoneBars",
           "Relics": "Bones", "Antler": "Antler", "Nest": "NestTwigs", "Eggs": "Eggs", "BarkWall": "BarkWall", "BarkBreast": "BarkBreast"}
MORE = {}  # And this on top of the twin.
REACH = {"Embers": .030, "Hips": .025, "Trunk": .030, "Bars": .016, "ProtoThorn": .008, "Flint": .030, "FlintBinding": .035, "Relics": .030,
         "Nest": .030, "BarkWall": .055, "BarkBreast": .055}
for _side in ("Right", "Left"):
    SOURCES |= {f"Hand{_side}": f"Hand{_side}", f"Foot{_side}": f"Foot{_side} MossFoot{_side}", f"BarkShoulder{_side}": f"BarkShoulder{_side}", f"BarkHip{_side}": f"BarkHip{_side}",
                f"BarkForearm{_side}": f"BarkForearm{_side}", f"BarkShin{_side}": f"BarkShin{_side}"}
    MORE[f"Shin{_side}"] = f"MossShin{_side}"
    REACH |= {f"Bark{part}{_side}": .050 for part in ("Shoulder", "Hip", "Forearm", "Shin")}
KINDS = {"bark": ("ThornhedgeIronbark",), "flint": ("DarkFlint",), "bloom": ("Blossom",), "pale": ("PaleBone", "Antler", "DeadBough", "CutWood"), "thorn": ("Thorn",), "wood": ("Blackthorn",)}


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


for group in bpy.data.collections:  # Or places in hidden ones aren't worked out.
    group.hide_viewport = group.hide_render = False
bpy.context.view_layer.update()
high = {ob.name: ob for ob in scene.objects if ob.type == "MESH" and ob.name.split(".")[0] in LOOKS}
STOOD = {name: stance(**look["pose"]) for name, look in LOOKS.items()}


# --- Reading the high-detail model ------------------------------------------

def strands(look, name):
    """The line and the thickness of each strand of an object, the largest first. They were made in rings of points."""
    name = f"{look}.{name}"
    return read(high[name].data.name) if name in high else []


@functools.cache
def read(name):
    mesh, made = bpy.data.meshes[name], []
    v, t = arrays(mesh)
    v = v.astype(float)
    corner = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corner)
    begin, total = np.empty(len(mesh.polygons), np.int32), np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", begin)
    mesh.polygons.foreach_get("loop_total", total)
    label = pieces(len(v), t)
    faces = np.bincount(label[corner[begin]])
    begin = begin[total == 4]
    piece, face = np.unique(label[corner[begin]], return_index=True)
    order, starts = np.argsort(label, kind="stable"), np.r_[0, np.cumsum(np.bincount(label))]
    for i, one in zip(piece, begin[face]):
        some = order[starts[i]:starts[i + 1]]
        sides = corner[one + 3] - corner[one]
        rings = (len(some) - 2) // max(sides, 1)
        if not 3 < sides < 60 or (len(some) - 2) % sides or faces[i] != (rings + 1) * sides:
            continue
        ring = v[some[:-2]].reshape(rings, sides, 3)
        line = ring.mean(1)
        made.append((line, np.linalg.norm(ring - line[:, None], axis=2).mean(1)))
    return sorted(made, key=lambda s: -lowpoly.along(s[0])[-1] * s[1].mean() ** .5)


def flowers(look, name):
    name = f"{look}.{name}"
    return arrays(high[name].data)[0][::37].astype(float) if name in high else np.zeros((0, 3))


# --- Places in the texture --------------------------------------------------

def packed(islands):
    """Puts the islands on shelves, as large as they can be. Gives back where each is: left, bottom, width, height."""
    names = sorted(islands, key=lambda n: -max(islands[n]))
    sizes = np.array([(min(islands[n]), max(islands[n])) for n in names])  # All stand upright.

    def shelves(scale):
        x = y = GUTTER
        tall, places = 0, {}
        for name, (w, h) in zip(names, np.ceil(sizes * scale)):
            if h + 2 * GUTTER > SIZE or w + 2 * GUTTER > SIZE:
                return None
            if x + w + GUTTER > SIZE:
                x, y, tall = GUTTER, y + tall + GUTTER, 0
            if y + h + GUTTER > SIZE:
                return None
            places[name] = x, y, w, h
            x, tall = x + w + GUTTER, max(tall, h)
        return places

    low, high_ = 10., 4000.
    for _ in range(40):
        middle = (low + high_) / 2
        low, high_ = (middle, high_) if shelves(middle) else (low, middle)
    say(len(names), "places,", round(low), "pixels to a metre")
    return shelves(low)


def placed(uv, names, places, islands):
    """From places in an island to places in the texture, for each point."""
    out = np.empty_like(uv)
    for name in np.unique(names):
        on, (x, y, w, h), (wide, tall) = names == name, places[name], islands[name]
        q = uv[on] if wide <= tall else uv[on][:, ::-1]
        out[on] = (np.array([x, y]) + .5 + q * [w - 1, h - 1]) / SIZE
    return out


def part_of(look, part, wanted=lambda island: True, **how):
    """Points, normals, triangles and texture places of a part, or of some of it."""
    s = shapes[look]
    built = s.built(part, **how)
    if built is None:
        return None
    v, n, uv, t, island = built
    of = np.empty(len(v), object)
    of[t] = island[:, None]
    uv = placed(uv, of.astype(str), PLACES, ISLANDS)
    t = t[[wanted(i) for i in island]]
    return (v, n, t, uv) if len(t) else None


def mesh_of(name, v, n, t, uv, m):
    ob = object_of(name, v, t)
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv[t].astype(np.float32).ravel())
    ob.data.shade_smooth()
    ob.data.normals_split_custom_set_from_vertices(n)
    ob.data.materials.append(m)
    ob.hide_render = True
    return ob


# --- Textures ---------------------------------------------------------------

def glows(ob):
    """Lights the hollow of the head from inside. Only what the embers shine on."""
    m = ob.data.materials[0].copy()
    m.name = "Hollow"
    ob.data.materials[0] = m
    tree = m.node_tree

    def node(kind, *feeds, **settings):
        n = tree.nodes.new("ShaderNode" + kind)
        for key, value in settings.items():
            setattr(n, key, value)
        for socket, value in zip(n.inputs, feeds):
            if hasattr(value, "links"):
                tree.links.new(value, socket)
            else:
                socket.default_value = value
        return n

    place, facing = node("TexCoord").outputs["Object"], node("NewGeometry").outputs["Normal"]
    facing = node("VectorTransform", facing, vector_type="NORMAL", convert_from="WORLD", convert_to="OBJECT").outputs[0]
    total = None
    for s in LOOKS[FIRST]["eyes"]:
        to = node("VectorMath", tuple(lowpoly.ember(s) - [0, .02, 0]), place, operation="SUBTRACT").outputs[0]
        far = node("VectorMath", to, operation="LENGTH").outputs["Value"]
        toward = node("VectorMath", node("VectorMath", to, operation="NORMALIZE").outputs[0], facing, operation="DOT_PRODUCT").outputs["Value"]
        near = node("MapRange", far, .03, .17, 1., 0.).outputs[0]
        much = node("Math", node("Math", near, 2., operation="POWER").outputs[0], node("Math", toward, 0., operation="MAXIMUM").outputs[0], operation="MULTIPLY").outputs[0]
        total = much if total is None else node("Math", total, much, operation="ADD").outputs[0]
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Emission Color"].default_value = 1, .20, .015, 1
    tree.links.new(node("Math", total, .17, operation="MULTIPLY").outputs[0], shader.inputs["Emission Strength"])


def show(what, others):
    """Makes the high-detail materials glow with what is to be baked."""
    for m in {ob.data.materials[0] for ob in [*high.values(), *others]}:
        m.cycles.emission_sampling = "NONE"  # Or each triangle counts as a lamp.
        tree = m.node_tree
        shader = tree.nodes["Principled BSDF"]
        glow = tree.nodes.new("ShaderNodeEmission")

        def feed(name, to):
            socket = shader.inputs[name]
            if socket.links:
                tree.links.new(socket.links[0].from_socket, to)
            elif to.type == "RGBA" or not hasattr(socket.default_value, "__len__"):
                to.default_value = socket.default_value

        if what == "color":
            feed("Base Color", glow.inputs["Color"])
        elif what == "height":
            place, split = tree.nodes.new("ShaderNodeNewGeometry"), tree.nodes.new("ShaderNodeSeparateXYZ")
            tree.links.new(place.outputs["Position"], split.inputs[0])
            tree.links.new(split.outputs["Z"], glow.inputs["Strength"])
        elif what == "fire":
            feed("Emission Color", glow.inputs["Color"])
            feed("Emission Strength", glow.inputs["Strength"])
        else:  # "extra": roughness, and that there is something. Or which of three kinds it is.
            both = tree.nodes.new("ShaderNodeCombineColor")
            if what == "extra":
                feed("Roughness", both.inputs["Red"])
                both.inputs["Blue"].default_value = 1
            else:
                for kind, socket in zip(what.split(), both.inputs):
                    socket.default_value = float(m.name.split(".")[0] in KINDS[kind] or kind == "wood" and "Hollow" in m.name)
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


SORTED = [" ".join(list(KINDS)[i:i + 3]) for i in (0, 3)]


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


def paint(m, kinds):
    """Bakes everything, each part from what it stands for, and saves each picture."""
    parts, twins = {}, {}  # By look and part.
    for look, s in shapes.items():
        for part in s.sheets:
            if look != FIRST and not own(part):
                continue
            proto = part.startswith(lowpoly.PROTO)
            some = part_of(look, part, lambda i, proto=proto: proto or i not in lowpoly.SHARED)
            if some:
                parts[look, part] = ob = mesh_of(f"Low{look}{part}", *some, m)
                ob.matrix_world = Matrix(STOOD[look][lowpoly.joint_of(part)].tolist())
        for part, made in twin.twins(s, lambda part, look=look: look == FIRST or own(part)).items():
            twins[look, part] = [piece.build(bpy.data.materials[material]) for piece, material in made]
            for ob in twins[look, part]:
                ob.matrix_world = Matrix(STOOD[look][lowpoly.joint_of(part)].tolist())
    glows(twins[FIRST, "Head"][0])
    others = [ob for some in twins.values() for ob in some]
    for ob in [*high.values(), *others]:
        ob.hide_render = True
        for n in ob.data.materials[0].node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION":
                n.only_local = True  # The low mesh isn't there to cast shade.
    say("twins")

    def sources(look, part):
        real = [high[f"{look}.{n}"] for n in (SOURCES.get(part, "") + " " + MORE.get(part, "")).split() if f"{look}.{n}" in high]
        return real if part in SOURCES else twins[look, part] + real

    def each(kind):
        if kind != "normal":
            show(kind, others)
        for (look, part), low in parts.items():
            bake(low, sources(look, part), REACH.get(part, .018), "NORMAL" if kind == "normal" else "EMIT")
            low.hide_render = True

    def shade():
        """How open each place is, among all that its look has."""
        tree = m.node_tree
        glow, open_ = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeAmbientOcclusion")
        open_.samples = 32
        open_.inputs["Distance"].default_value = .30
        tree.links.new(open_.outputs["Color"], glow.inputs[0])
        tree.links.new(glow.outputs[0], output(tree))
        body = {part: ob for (look, part), ob in parts.items() if look == FIRST and not own(part) and not part.startswith(lowpoly.PROTO) and part not in lowpoly.WORN - lowpoly.GEAR[""]}
        for look in LOOKS:
            for part, ob in body.items():
                ob.matrix_world = Matrix(STOOD[look][lowpoly.joint_of(part)].tolist())
            mine = {part: ob for (of, part), ob in parts.items() if of == look and own(part)}
            seen = [*body.values(), *mine.values()]
            for ob in seen:
                ob.hide_render = False
            for ob in seen if look == FIRST else mine.values():
                bake(ob, [], 0, "EMIT")
            if look == FIRST:  # Bark lies on all of that.
                bark = [parts[look, part] for part in lowpoly.BARK]
                for ob in bark:
                    ob.hide_render = False
                for ob in bark:
                    bake(ob, [], 0, "EMIT")
                for ob in bark:
                    ob.hide_render = True
            for ob in seen:
                ob.hide_render = True
        tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
        tree.nodes.remove(glow), tree.nodes.remove(open_)

    bpy.context.view_layer.update()
    for kind in kinds:
        if time.time() - begun > SHIFT:
            say("run again: more to bake")
            sys.exit()
        images = images_of(m, {kind: shade if kind == "open" else lambda: each(kind)}, SIZE)
        np.savez_compressed(kept(kind), images[kind].astype(np.float16))


def paint_cards(m, bold):
    """Bakes the sprays of blossom, four in a picture, from right above."""
    flat, from_ = [], []
    for i in range(len(lowpoly.CARDS)):
        x, y, u, v = i, 0, i % 2 / 2, i // 2 / 2
        corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
        ob = mesh_of(f"Card{i}", np.c_[corners * CARD / 2, 0 * corners[:, 0]], np.tile([0., 0, 1], (4, 1)), np.array([(0, 1, 2), (0, 2, 3)]), (corners * .5 + .5) / 2 + [u, v], m)
        made = [part.build(bpy.data.materials[material]) for part, material in zip(twin.spray(i, bold), ("Blossom", "Blackthorn"))]
        for one in [ob, *made]:
            one.location = x, y, 1
            one.hide_render = True
        flat.append(ob), from_.append(made)
    bpy.context.view_layer.update()

    def each(kind):
        if kind != "normal":
            show(kind, [ob for made in from_ for ob in made])
        for ob, made in zip(flat, from_):
            bake(ob, made, .12, "NORMAL" if kind == "normal" else "EMIT")
            ob.hide_render = True

    images = images_of(m, {kind: lambda kind=kind: each(kind) for kind in ("normal", "color", "extra", "height")}, SIZE)
    np.savez_compressed(kept("bold cards" if bold else "cards"), **{kind: x.astype(np.float16) for kind, x in images.items()})


def shrunk(x, w, h):
    """A picture made much smaller."""
    a, b = (np.linspace(0, n, k + 1).astype(int) for n, k in zip(x.shape, (h, w)))
    total = np.add.reduceat(np.add.reduceat(x.astype(float), a[:-1], 0), b[:-1], 1)
    return total / (np.diff(a)[:, None, None] * np.diff(b)[None, :, None])


CARD = .33  # How wide and high a card is, in metres.
SHADE = np.array([.15, .12, .15])  # What is left of the light between flowers.


def shade_of(height, seen):
    """How much what is around each place stands above it. Without this, all flowers would run into one white patch."""
    height, total = np.where(seen, height, 0), np.zeros_like(height)
    for r in (.004, .008, .014):
        for a in np.arange(12) * np.pi / 6 + r * 99:
            off = [int(round(x * r / CARD * SIZE / 2)) for x in (np.sin(a), np.cos(a))]
            total += np.clip((np.roll(height, off, (0, 1)) - height - r * .35) / .012, 0, 1)
    return total / 36


def cards(far):
    """For each card its place in the texture, colour, alpha, roughness and normals."""
    x = {kind: x.astype(np.float32) for kind, x in np.load(kept("bold cards" if far else "cards")).items()}
    seen = x["extra"][:, 2:] > .5
    petal = seen & (x["color"].min(1, keepdims=True) > .30)
    around = filled(x["color"], petal, SIZE)  # What is cut away has the colour of petals, or edges would get dark.
    normal = x["normal"] * 2 - 1
    normal = np.where(normal[:, 2:] < 0, -normal, normal)
    light = np.clip(1 - shade_of(x["height"][:, 0].reshape(SIZE, SIZE), seen.reshape(SIZE, SIZE)) / .45, 0, 1).reshape(-1, 1) ** 1.4
    color = np.where(seen, x["color"] * (SHADE + (1 - SHADE) * light), around)
    normal = normal * seen + [0, 0, .02]
    half = SIZE // 2
    for i, name in enumerate(lowpoly.CARDS):
        left, low, w, h = PLACES[name]
        left, low, right, high_ = (int(round(k / (1 + far))) for k in (left, low, left + w, low + h))
        cut = lambda y: y.reshape(SIZE, SIZE, -1)[i // 2 * half:(i // 2 + 1) * half, i % 2 * half:(i % 2 + 1) * half]
        size = right - left, high_ - low
        much = cut(seen.astype(np.float32))
        alpha, weight = shrunk(much, *size), shrunk(much + .01, *size)
        yield (slice(low, high_), slice(left, right)), shrunk(cut(color) * (much + .01), *size) / weight, np.clip(alpha * (1.5 if far else 1.2), 0, 1), shrunk(cut(x["extra"][:, :1]) * much, *size) / weight, unit(shrunk(cut(normal), *size))


# How much brighter each kind is. On grass, from the game's camera, a hedge would be a black hole with some white in it.
# The first is for near, the second for far.
BRIGHTER = {"bark": ((2.6, 1.75, 1.15), (3.6, 2.3, 1.4)), "flint": ((1.7, 1.7, 1.7), (2.3, 2.3, 2.25)), "bloom": ((1., 1., 1.), (1.12, 1.12, 1.12)), "pale": ((1.1, 1.08, 1.05), (1.25, 1.2, 1.12)),
            "thorn": ((1.1, 1.08, 1.05), (1.25, 1.18, 1.08)), "wood": ((1.25, 1.18, 1.25), (1.45, 1.32, 1.42))}


def smaller(pixels, size, by):
    """Pictures with fewer pixels."""
    if by == 1:
        return pixels
    return pixels.reshape(size // by, by, size // by, by, -1).mean((1, 3)).reshape((size // by) ** 2, -1)


def within(x, known):
    """Fills what the bake missed from the same place in the texture. Its neighbour can be something else: the edge of a
    bone beside the embers would glow."""
    x, known = x.reshape(SIZE, SIZE, -1).copy(), known.reshape(SIZE, SIZE).copy()
    for left, low, w, h in PLACES.values():
        here = slice(int(low), int(np.ceil(low + h))), slice(int(left), int(np.ceil(left + w)))
        for turned in (False, True):
            a, k = (y[here].swapaxes(0, 1) if turned else y[here] for y in (x, known))  # Views, so this writes to x and known.
            n = np.arange(len(k))[:, None]
            before = np.maximum.accumulate(np.where(k, n, -9999), 0)
            after = np.minimum.accumulate(np.where(k, n, 9999)[::-1], 0)[::-1]
            nearest = np.where(n - before <= after - n, before, after)
            some = ~k & (nearest >= 0) & (nearest < len(k))
            a[some] = a[np.clip(nearest, 0, len(k) - 1), np.arange(k.shape[1])[None]][some]
            k[some] = True
    return x.reshape(SIZE * SIZE, -1), known.ravel()


def finish(m, far):
    """Makes the game's textures from the bakes."""
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    size = SIZE // (1 + far)
    images = {kind: np.load(kept(kind))["arr_0"].astype(np.float32) for kind in BAKES}
    known = images["extra"][:, 2] > .5
    bare = np.abs(images["normal"]).sum(1) < .1
    dark = images["open"].sum(1) == 0
    images["open"][dark] = 1
    images = {kind: x if kind == "open" else filled(*within(x, ~bare if kind == "normal" else known), SIZE) for kind, x in images.items()}
    images = {kind: smaller(x, SIZE, 1 + far) for kind, x in images.items()}
    kinds = dict(zip(KINDS, np.clip(np.concatenate([images[some] for some in SORTED], 1), 0, 1).T[..., None]))
    rough = np.zeros((size * size, 3))
    rough[:, 1] = np.clip(.3 + .7 * images["extra"][:, 0], 0, 1)  # glTF keeps it in green.
    color = np.clip(images["color"], 0, 1)
    light = color @ [.21, .72, .07]
    color = np.maximum(light[:, None] + (color - light[:, None]) * (1.15 + .10 * far), 0)
    color *= .40 + .60 * images["open"][:, :1]  # Shade between its parts, which the game doesn't have.
    for kind, much in BRIGHTER.items():
        color *= 1 + kinds[kind] * (np.array(much[far]) - 1)
    color, alpha = np.clip(color, 0, .92), np.ones((size * size, 1))
    fire = np.maximum(images["fire"] / 3.4 * 1.3, 0)
    fire /= np.maximum(fire.max(1, keepdims=True), 1)  # Or the brightest of it would turn white.
    normal = images["normal"] * 2 - 1
    normal[normal[:, 2] < 0] *= -1
    normal[:, 2] = np.maximum(normal[:, 2], .25)
    square = lambda x: x.reshape(size, size, -1)
    for place, petals, much, dull, bend in cards(far):
        square(color)[place] = np.clip(petals * BRIGHTER["bloom"][far], 0, .92)
        square(alpha)[place], square(fire)[place] = much, 0
        square(rough)[place] = [0, 1, 0] * np.clip(.3 + .7 * dull, 0, 1)
        square(normal)[place] = bend * [.65, .65, 1]  # Or each petal would glitter.

    def texture(name, pixels, srgb, by=1):
        n = tree.nodes.new("ShaderNodeTexImage")
        n.image = saved(f"{m.name}_{name}", smaller(pixels, size, by), srgb, size // by)
        n.image.pack()
        return n.outputs[0]

    CUT_OUT[f"{m.name}_color"] = few_colors(np.c_[encoded(color), alpha].reshape(size, size, 4)[::-1])
    n = tree.nodes.new("ShaderNodeTexImage")
    path = os.path.join(WORK, f"{m.name}_color.png")
    open(path, "wb").write(CUT_OUT[f"{m.name}_color"])
    n.image = bpy.data.images.load(path)
    n.image.name = f"{m.name}_color"
    n.image.pack()
    tree.links.new(n.outputs["Color"], shader.inputs["Base Color"])
    whether = tree.nodes.new("ShaderNodeMath")
    whether.operation = "GREATER_THAN"
    whether.inputs[1].default_value = CUT
    tree.links.new(n.outputs["Alpha"], whether.inputs[0])
    tree.links.new(whether.outputs[0], shader.inputs["Alpha"])
    tree.links.new(texture("fire", fire, True, 2), shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = rigging.FIRE
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", rough, False, 2), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    if not far:
        bend = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(texture("normal", unit(normal) * .5 + .5, False), bend.inputs["Color"])
        tree.links.new(bend.outputs[0], shader.inputs["Normal"])


def encoded(x):
    return np.where(x < .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


CUT_OUT = {}  # The colour textures, as files.


def few_colors(x):
    """A PNG file with 256 colours, some of which let light through. With all of them it would be three times as large."""
    clear = x[..., 3] < .97
    rng = np.random.default_rng(1)

    def nearest(p, to):
        return ((p[:, None] - to) ** 2).sum(-1).argmin(1)

    def chosen(p, count):
        """The colours that stand for all of these."""
        p = p[rng.integers(len(p), size=24000)]
        to = p[rng.choice(len(p), count, False)]
        for _ in range(14):
            of = nearest(p, to)
            much = np.bincount(of, minlength=count)[:, None]
            total = np.stack([np.bincount(of, p[:, i], count) for i in range(3)], 1)
            to = np.where(much > 0, total / np.maximum(much, 1), p[rng.integers(len(p), size=count)])
        return to

    steps = np.arange(10) / 10 + .02
    solid, thin = chosen(x[~clear][:, :3], 216), chosen(x[clear][:, :3], 4)
    index = np.empty(clear.shape, np.uint8)
    rough, back = np.unique(np.round(x[~clear][:, :3] * 63).astype(int) @ [4096, 64, 1], return_inverse=True)
    of = np.concatenate([nearest(np.stack([p // 4096, p // 64 % 64, p % 64], 1) / 63, solid) for p in np.array_split(rough, len(rough) // 20000 + 1)])
    index[~clear] = of[back.ravel()]
    index[clear] = 216 + 4 * np.abs(x[clear][:, 3:] - steps).argmin(1) + nearest(x[clear][:, :3], thin)
    colors = np.vstack([solid, np.tile(thin, (10, 1))])
    alpha = np.r_[np.ones(216), np.repeat(steps - .02, 4)]
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = np.c_[np.zeros(len(index), np.uint8), index].tobytes()
    eight = lambda y: np.clip(np.round(y * 255), 0, 255).astype(np.uint8).tobytes()
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", index.shape[1], index.shape[0], 8, 3, 0, 0, 0)) + chunk(b"PLTE", eight(colors)) + chunk(b"tRNS", eight(alpha)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


# --- The file ----------------------------------------------------------------

def whole(look, gear, far, frames, moving=True):
    """One mesh for the game: points, normals, triangles, texture places, and what each point moves with."""
    got, count = [], 0
    for part in shapes[look].sheets:
        if part.startswith(lowpoly.PROTO) or part in lowpoly.WORN and part not in lowpoly.GEAR[gear]:
            continue
        some = part_of(look, part, away=far, armour=gear in ("Armour", "Both"))
        if some is None:
            continue
        v, n, t, uv = some
        if part.startswith("Foot"):  # Flat on the ground.
            v = np.c_[v[:, :2], np.maximum(v[:, 2], -rigging.ANKLE)]
        joint = lowpoly.joint_of(part)
        m = frames(joint)
        moves = {"BackThorns": "Crown", "Blossom": "Crown", "Fringe": "Fringe"}.get(part, joint)
        got.append((v @ m[:3, :3].T + m[:3, 3], n @ m[:3, :3].T, t + count, uv, np.repeat(moves, len(v)).astype(object)))
        count += len(v)
    return [np.concatenate(x) for x in zip(*got)]


def leaner(path, names):
    """Rewrites the file. Meshes of the same shape with other gear share their points, which are kept in fewer bytes, and
    those not in `names` leave the scene, but stay in the file for the game to swap in."""
    data = open(path, "rb").read()
    size = struct.unpack("<I", data[12:16])[0]
    file, rest = json.loads(data[20:20 + size]), data[28 + size:]
    kinds = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
    wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    views, accessors, blob = [], [], bytearray()

    def view(raw, **more):
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw), **more})
        blob.extend(raw)
        return len(views) - 1

    def read_(i):
        a = file["accessors"][i]
        b = file["bufferViews"][a["bufferView"]]
        start = b.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(rest, kinds[a["componentType"]], a["count"] * wide[a["type"]], start).reshape(a["count"], -1)

    def write(x, component, type_, target=None, **more):
        x = np.ascontiguousarray(x, kinds[component])
        accessors.append({"bufferView": view(x.tobytes(), **({"target": target} if target else {})), "componentType": component, "count": len(x), "type": type_, **more})
        return len(accessors) - 1

    @functools.cache
    def moved(i):
        a = file["accessors"][i]
        x = read_(i)
        return write(x, a["componentType"], a["type"], **{k: a[k] for k in ("min", "max", "normalized") if k in a})

    alike = {}
    for mesh in file["meshes"]:
        alike.setdefault(mesh["name"].replace("Armour", "").replace("Weapon", "").replace("Both", ""), []).append(mesh["primitives"][0])
    for prims in alike.values():
        rows, lists, count = [], [], 0
        for p in prims:
            a = p["attributes"]
            weight = np.round(read_(a["WEIGHTS_0"]) * 255).astype(int)
            weight[np.arange(len(weight)), weight.argmax(1)] += 255 - weight.sum(1)
            place = np.round(np.clip(read_(a["TEXCOORD_0"]), 0, 1) * 65535)
            joints = np.where(weight > 0, read_(a["JOINTS_0"]), 0)
            rows.append(np.hstack([x.astype(k).view("u1").reshape(len(x), -1) for x, k in ((np.ascontiguousarray(read_(a["POSITION"])), "<f4"), (np.ascontiguousarray(read_(a["NORMAL"])), "<f4"), (place, "<u2"), (joints, "u1"), (weight, "u1"))]))
            lists.append(read_(p["indices"]).ravel().astype(int) + count)
            count += len(rows[-1])
        rows = np.vstack(rows)
        _, first, same = np.unique(rows.view([("", "u1", rows.shape[1])]).ravel(), return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty(len(order), int)
        rank[order] = np.arange(len(order))
        rows, to = np.ascontiguousarray(rows[first[order]]), rank[same.ravel()]
        assert len(rows) < 65536
        cut = lambda a, b, kind: np.ascontiguousarray(rows[:, a:b]).view(kind)
        v = cut(0, 12, "<f4")
        attributes = {"POSITION": write(v, 5126, "VEC3", 34962, min=v.min(0).tolist(), max=v.max(0).tolist()), "NORMAL": write(cut(12, 24, "<f4"), 5126, "VEC3", 34962),
                      "TEXCOORD_0": write(cut(24, 28, "<u2"), 5123, "VEC2", 34962, normalized=True), "JOINTS_0": write(cut(28, 32, "u1"), 5121, "VEC4", 34962), "WEIGHTS_0": write(cut(32, 36, "u1"), 5121, "VEC4", 34962, normalized=True)}
        for p, some in zip(prims, lists):
            p["attributes"], p["indices"] = attributes, write(to[some], 5123, "SCALAR", 34963)
    for skin in file["skins"]:
        skin["inverseBindMatrices"] = moved(skin["inverseBindMatrices"])
    for clip in file["animations"]:
        for sampler in clip["samplers"]:
            sampler["input"], sampler["output"] = moved(sampler["input"]), moved(sampler["output"])
    for image in file["images"]:
        b = file["bufferViews"][image["bufferView"]]
        raw = rest[b.get("byteOffset", 0):b.get("byteOffset", 0) + b["byteLength"]]
        if image["name"] in CUT_OUT:
            raw, image["mimeType"] = CUT_OUT[image["name"]], "image/png"
        image["bufferView"] = view(raw)
    for m in file["materials"]:
        m["alphaMode"], m["alphaCutoff"] = "MASK", CUT
    blob.extend(b"\0" * (-len(blob) % 4))
    file["accessors"], file["bufferViews"], file["buffers"] = accessors, views, [{"byteLength": len(blob)}]
    hidden = {i for i, node in enumerate(file["nodes"]) if "mesh" in node and node["name"] not in names}
    for node in [*file["nodes"], *file["scenes"]]:
        for key in ("children", "nodes"):
            if key in node:
                node[key] = [i for i in node[key] if i not in hidden]
    text = json.dumps(file, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(data[:8] + struct.pack("<I", 28 + len(text) + len(blob)))
        f.write(struct.pack("<I", len(text)) + data[16:20] + text + struct.pack("<I", len(blob)) + b"BIN\0" + blob)


def kept(kind):
    return os.path.join(WORK, f"bake {kind}.npz")


def own(part):
    """Whether each look has its own of it in the texture."""
    return part in lowpoly.OWN or part == "Embers"


BAKES = ["normal", "color", "extra", *SORTED, "fire", "open"]

if __name__ == "__main__":
    setup_cycles()
    scene.cycles.use_light_tree = False
    shapes = {name: lowpoly.whole(lowpoly.Shapes(functools.partial(strands, name), functools.partial(flowers, name), name, look)) for name, look in LOOKS.items()}
    say("shapes")
    ISLANDS = {}
    for s in shapes.values():
        ISLANDS |= s.islands
    PLACES = packed(ISLANDS)
    looks = {}
    for word in ("Near", "Far"):
        looks[word] = bpy.data.materials.new("Thornhedge" + word)
        looks[word].use_nodes = looks[word].use_fake_user = True
    missing = [kind for kind in BAKES if not os.path.exists(kept(kind))]
    if missing:
        paint(looks["Near"], missing)
    for bold in (False, True):
        if not os.path.exists(kept("bold cards" if bold else "cards")):
            paint_cards(looks["Near"], bold)
    if time.time() - begun > SHIFT:
        say("run again: to put it together")
        sys.exit()
    for ob in list(scene.objects):  # From memory only: that file is never saved.
        bpy.data.objects.remove(ob)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    finish(looks["Near"], 0)
    finish(looks["Far"], 1)
    say("textures")
    v, n, t, uv, _ = whole(FIRST, "", False, STOOD[FIRST].get)
    ob = mesh_of(FIRST + "Painted", v, n, t, uv, looks["Near"])
    ob.hide_render = False
    bpy.data.libraries.write(os.path.join(WORK, "gate.blend"), {ob}, compress=True)
    bpy.data.objects.remove(ob)
    rig = rigging.make_rig()
    shown = [rig]
    for look in LOOKS:
        for far, word in enumerate(("Near", "Far")):
            for gear in lowpoly.GEAR:
                v, n, t, uv, moves = whole(look, gear, bool(far), functools.partial(rigging.rest_of, look=look))
                ob = mesh_of(look + word + gear, v, n, t, uv, looks[word])
                ob.hide_render = False
                rigging.attach(rig, ob, moves)
                shown.append(ob)
                say(ob.name, f"{len(t):,} triangles, {len(v):,} points")
    rigging.animate(rig)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in shown:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                              export_tangents=False, export_image_format="JPEG", export_image_quality=82,
                              export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True)
    leaner(OUT, [FIRST + "Near", FIRST + "Far"])
    say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True, compress=True)
    say("done")
