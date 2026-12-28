"""Renders pictures of the Weirbow.

Run: blender -b weirbow.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...

A view may say who is seen: `face:B`, or `hero:C+plate+pitch`; `Z` is the one at full draw. With the
environment variable BESIDE set to the .blend files of the Reedguard and the Bridgeward, with a colon
between them, those stand beside them in `game` and `game_one`.

The light and the ground are those of the Reedguard's pictures.
"""

import os
import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene
HAVE = [c for c in "ABCD" if "Look " + c in bpy.data.collections] or ["A"]


def soldier(x=0., y=0., turn=0., look="A", plate=False, pitch=False, scale=1.):
    """Where one stands. `turn` is in degrees, to their left."""
    name = "Drawn" if look == "Z" else "Look " + (look if look in HAVE else HAVE["ABCD".index(look) % len(HAVE)])
    return x, y, turn, scale, [name, name + (" Ford Plate" if plate else " Cape"), name + (" Pitch Arrows" if pitch else " Arrows")]


ONE, DRAWN = [soldier()], [soldier(look="Z")]
SIZE = dict(A=1., B=.945, C=.965, D=.99)
ROW = [soldier(x, y, turn, look, scale=SIZE[look]) for x, y, turn, look in ((-1.75, 0, 6, "D"), (-.62, .10, 2, "C"), (.55, 0, -2, "B"), (1.75, .05, 24, "A"))]
# Plate and fire, fire by itself, and plate by itself.
UPGRADES = [soldier(1.35, 0, 24, "A", True, True), soldier(0, .1, 0, "B", False, True, SIZE["B"]), soldier(-1.35, 0, 4, "D", True, False, SIZE["D"])]


def troop(x, y, plate=False, pitch=False, drawn=False):
    return [soldier(x + (i - 2) * 2, y - j * 2, 0, "Z" if drawn else "ABCD"[(i * 3 + j * 2 + i * j) % 4], plate, pitch, 1 + .02 * ((i * 5 + j * 3) % 4 - 1.5)) for j in range(3) for i in range(5)]


TROOP = troop(-11.4, 0) + troop(0, 0, pitch=True) + troop(11.4, 0, True, True) + troop(0, -9.5, drawn=True)
BESIDE = [soldier(-.8, 0, 0, "A"), soldier(.7, 0, 0, "B", True, True), soldier(2.2, 0, 0, "D"), soldier(-2.4, 0, 0, "Z")]

for path in filter(None, os.environ.get("BESIDE", "").split(":")):
    other = os.path.basename(path).split("-")[0].split(".")[0]
    with bpy.data.libraries.load(path, link=True) as (there, here):
        here.collections = [n for n in there.collections if n in ("Common", "Sword", "Plain Head", "Cape") or n.startswith("Look")]
    for c in here.collections:
        mine = bpy.data.collections.new(f"{other} {c.name}")
        for ob in c.objects:
            mine.objects.link(ob)
    also = [["Common", "Look " + n] + (["Sword"] if other == "bridgeward" else ["Plain Head", "Cape"]) for n in "ABCD"]
    at = -4.0 if other == "bridgeward" else 3.8
    BESIDE += [(at, 0, 0, 1., [f"{other} {n}" for n in also[0]])]
    TROOP += [((i - 2) * 1.8 + (-11.4 if other == "bridgeward" else 11.4), -9.5 - j * 1.8, 0, 1., [f"{other} {n}" for n in also[(i + j) % 4]]) for j in range(3) for i in range(5)]

# Where the camera is, what it looks at, focal length, width to height, and who is there.
VIEWS = {
    "hero": ((4.3, 7.4, 1.50), (-.16, .18, 1.03), 105, .80, ONE),
    "front": ((0, 8.6, 1.35), (-.02, .05, 1.03), 134, .62, ONE),
    "back": ((1.9, -8.2, 1.9), (.0, 0, 1.03), 134, .62, ONE),
    "side": ((8.5, .5, 1.45), (0, .15, 1.03), 134, .62, ONE),
    "left": ((-8.5, .5, 1.45), (0, .15, 1.03), 134, .62, ONE),
    "drawn": ((7.3, 4.6, 1.45), (.0, .20, 1.17), 116, .78, DRAWN),
    "drawn_front": ((1.6, 8.4, 1.5), (.0, .20, 1.17), 116, .70, DRAWN),
    "drawn_back": ((-5.6, -6.4, 1.9), (.0, .20, 1.17), 116, .78, DRAWN),
    "drawn_near": ((4.6, 3.6, 1.62), (.02, .16, 1.42), 116, 1.25, DRAWN),
    "elbow": ((2.3, -.9, 1.85), (.07, -.27, 1.53), 95, 1.1, DRAWN),
    "elbow_back": ((.9, -2.6, 1.75), (.07, -.27, 1.51), 95, 1.1, DRAWN),
    "body": ((2.4, 5.2, 1.45), (-.02, .10, 1.16), 85, .80, ONE),
    "body_front": ((0, 5.6, 1.3), (-.02, .05, 1.16), 85, .80, ONE),
    "body_back": ((1.5, -5.3, 1.75), (.0, 0, 1.16), 85, .80, ONE),
    "body_side": ((5.5, .2, 1.25), (0, .10, 1.16), 85, .80, ONE),
    "face": ((.62, 1.58, 1.62), (.004, .040, 1.670), 88, .9, ONE),
    "face_front": ((.02, 1.70, 1.62), (.004, .050, 1.670), 88, .9, ONE),
    "face_side": ((1.62, .30, 1.66), (.004, .060, 1.670), 88, .9, ONE),
    "face_drawn": ((1.05, 1.25, 1.62), (.05, .06, 1.62), 80, 1.0, DRAWN),
    "top": ((.9, 1.5, 2.9), (0, -.02, 1.56), 80, 1.1, ONE),
    "hands": ((.55, 1.75, 1.42), (-.215, .30, 1.13), 88, 1.2, ONE),
    "hand_bow": ((-1.35, 1.25, 1.35), (-.285, .43, 1.09), 95, 1.2, ONE),
    "hand_string": ((.85, 1.10, 1.45), (-.16, .22, 1.17), 95, 1.2, ONE),
    "feet": ((1.0, 2.15, .66), (.0, .04, .24), 74, 1.35, ONE),
    "feet_back": ((-1.1, -1.95, .66), (.0, .04, .24), 74, 1.35, ONE),
    "toe": ((.35, 1.35, .55), (-.10, .17, .06), 120, 1.3, ONE),
    "fire": ((.75, 2.35, 1.35), (-.43, .94, 1.07), 100, 1.1, ONE),
    "pot": ((1.6, .15, 1.15), (.20, -.10, .95), 80, 1.1, ONE),
    "shell": ((-1.9, 2.0, 1.75), (-.17, .06, 1.42), 95, 1.1, ONE),
    "shell_side": ((-2.7, -.6, 1.75), (-.17, .06, 1.42), 95, 1.1, ONE),
    "bow_top": ((.55, 1.75, 2.0), (-.15, .47, 1.88), 110, 1., ONE),
    "quiver": ((1.1, -2.3, 2.0), (.05, -.20, 1.40), 80, .95, ONE),
    "rear": ((.55, -2.3, 1.15), (.02, -.10, .86), 80, 1., ONE),
    "belt": ((.75, 1.85, 1.20), (.02, .05, .98), 80, 1.1, ONE),
    "upgraded": ((.6, 9.4, 1.65), (.0, .10, 1.03), 72, 1.38, UPGRADES),
    "variants": ((.5, 10.2, 1.6), (.0, .05, 1.03), 72, 1.62, ROW),
    "faces": ((.5, 7.4, 1.60), (0, .05, 1.63), 85, 2.7, [(*soldier((i - 1.5) * .72, 0, 0, c)[:3], SIZE[c], soldier(look=c)[4]) for i, c in enumerate("DCBA")]),
    "game": ((0.0, 22.5, 20.4), (0, -5.6, .3), 32, 1.78, TROOP),
    "game_one": ((.0, 15.6, 13.0), (-.1, 0, 1.05), 62, 1.9, BESIDE),
}


def light(at, to, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((2.0, 3.2, 2.8), (0, 0, 1.1), 230, 1.7, (1.0, .91, .80))
light((-2.6, -1.9, 2.6), (0, 0, 1.2), 230, .9, (.70, .84, 1.0))
light((2.4, -2.4, 2.4), (0, 0, 1.2), 150, .9, (.76, .88, 1.0))
light((-3.0, 2.8, 1.3), (0, 0, .9), 90, 2.2, (.76, .87, 1.0))

world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True


def backdrop(tree):
    """A soft glow behind it, the same on the sky and the far ground."""
    where = tree.nodes.new("ShaderNodeTexCoord")
    far = tree.nodes.new("ShaderNodeVectorMath")
    far.operation = "DISTANCE"
    far.inputs[1].default_value = (.5, .56, 0)
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].color = (.046, .060, .054, 1)
    ramp.color_ramp.elements[1].color = (.0045, .006, .005, 1)
    ramp.color_ramp.elements[1].position = .72
    tree.links.new(where.outputs["Window"], far.inputs[0])
    tree.links.new(far.outputs["Value"], ramp.inputs[0])
    return ramp.outputs[0]


wt = world.node_tree
wt.links.new(backdrop(wt), wt.nodes["Background"].inputs[0])
bpy.ops.mesh.primitive_plane_add(size=80)
ground = bpy.context.object
for c in ground.users_collection:
    c.objects.unlink(ground)
scene.collection.objects.link(ground)


def dark_ground():
    """Wet stone that fades into the backdrop, so there's no horizon."""
    m = bpy.data.materials.new("Ground")
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes["Principled BSDF"]
    n = t.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 90, 9
    ramp = t.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (.006, .007, .007, 1)
    ramp.color_ramp.elements[1].color = (.034, .036, .034, 1)
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .010
    t.links.new(n.outputs[0], ramp.inputs[0])
    t.links.new(ramp.outputs[0], p.inputs["Base Color"])
    t.links.new(n.outputs[0], bump.inputs["Height"])
    t.links.new(bump.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = .72
    place = t.nodes.new("ShaderNodeNewGeometry")
    reach = t.nodes.new("ShaderNodeVectorMath")
    reach.operation = "LENGTH"
    fade = t.nodes.new("ShaderNodeMapRange")
    fade.interpolation_type = "SMOOTHSTEP"
    fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = 1.6, 4.2
    glow, both = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeMixShader")
    t.links.new(place.outputs["Position"], reach.inputs[0])
    t.links.new(reach.outputs["Value"], fade.inputs[0])
    t.links.new(backdrop(t), glow.inputs[0])
    t.links.new(fade.outputs[0], both.inputs[0])
    t.links.new(p.outputs[0], both.inputs[1])
    t.links.new(glow.outputs[0], both.inputs[2])
    t.links.new(both.outputs[0], t.nodes["Material Output"].inputs[0])
    return m


ground.data.materials.append(dark_ground())


def daylight():
    """Sun on short grass, as in the game."""
    for ob in [o for o in scene.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(ob)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.angle, sun.data.color = 3.6, .012, (1., .94, .84)
    sun.rotation_euler = Vector((-.55, -.50, -1.)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)
    sky = wt.nodes["Background"]
    for link in list(sky.inputs[0].links):
        wt.links.remove(link)
    sky.inputs[0].default_value, sky.inputs[1].default_value = (.42, .60, .90, 1), .75
    m = bpy.data.materials.new("Grass")
    m.use_nodes = True
    t = m.node_tree
    p = t.nodes["Principled BSDF"]
    where = t.nodes.new("ShaderNodeNewGeometry").outputs["Position"]

    def spots(scale, low, high, a, b):
        n = t.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, 8
        ramp = t.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = low, high
        ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*a, 1), (*b, 1)
        t.links.new(where, n.inputs["Vector"])
        t.links.new(n.outputs[0], ramp.inputs[0])
        return n.outputs[0], ramp.outputs[0]

    blades, tone = spots(26, .35, .68, (.030, .062, .012), (.120, .185, .042))
    _, dry = spots(1.1, .42, .66, (1., 1., 1.), (1.45, 1.12, .95))
    both = t.nodes.new("ShaderNodeVectorMath")
    both.operation = "MULTIPLY"
    bump = t.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = .05
    t.links.new(tone, both.inputs[0])
    t.links.new(dry, both.inputs[1])
    t.links.new(both.outputs[0], p.inputs["Base Color"])
    t.links.new(blades, bump.inputs["Height"])
    t.links.new(bump.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = .95
    ground.data.materials[0] = m


prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = int(samples)
scene.cycles.use_denoising = True
scene.cycles.sample_clamp_indirect = 6
scene.cycles.max_bounces = 6
scene.cycles.transparent_max_bounces = 24
scene.view_settings.look = "AgX - Medium High Contrast"
scene.view_settings.exposure = .45
scene.render.image_settings.file_format = "PNG"
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
scene.camera = camera

# The parts themselves stay out of the picture: what is seen are copies of the collections.
for layer in bpy.context.view_layer.layer_collection.children:
    layer.exclude = True
standing = []


def place(soldiers):
    while standing:
        bpy.data.objects.remove(standing.pop())
    for x, y, turn, scale, parts in soldiers:
        for name in parts:
            if name in bpy.data.collections:
                ob = bpy.data.objects.new(name, None)
                ob.instance_type, ob.instance_collection = "COLLECTION", bpy.data.collections[name]
                ob.location, ob.rotation_euler, ob.scale = (x, y, 0), (0, 0, turn * 3.14159265 / 180), (scale,) * 3
                scene.collection.objects.link(ob)
                standing.append(ob)


day = {"game", "game_one"}
for view in sorted(views, key=lambda v: v.split(":")[0] in day):  # It changes the light, so it's last.
    name, _, whom = view.partition(":")
    if name in day and ground.data.materials[0].name != "Grass":
        daylight()
    at, to, lens, aspect, who = VIEWS[name]
    if whom:
        look, *more = whom.split("+")
        who = [(*who[0][:4], soldier(look=look, plate="plate" in more, pitch="pitch" in more)[4])]
    place(who)
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(int(width) / aspect)
    scene.render.filepath = f"{out}/{view.replace(':', '_')}.png"
    bpy.ops.render.render(write_still=True)
