"""Renders pictures of the Reedguard.

Run: blender -b reedguard.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...

A view may say who is seen: `face:B`, or `hero:C+river+plate`. With the environment variable
BESIDE set to the Bridgeward's .blend file, some of them stand beside them in `game`.

The model is in collections. A soldier is "Common", one "Look", "Plain Head" or "River Steel",
and "Cape" or "Ford Plate". The light and the ground are those of the Bridgeward's pictures.
"""

import os
import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene
LOOKS = sorted(c.name for c in bpy.data.collections if c.name.startswith("Look")) or ["None"]


def soldier(x=0., y=0., turn=0., look=0, river=False, plate=False, scale=1.):
    """Where one stands. `turn` is in degrees, to their left."""
    parts = ["Common", LOOKS[look % len(LOOKS)], "River Steel" if river else "Plain Head", "Ford Plate" if plate else "Cape"]
    return x, y, turn, scale, parts


def bridgeward(x, y, look=0):
    names = ["Common", "Look " + "ABCD"[look % 4], "Sword"]
    return x, y, 0, 1., ["Bridgeward " + n for n in names]


ONE = [soldier()]
ROW = [soldier(-1.62, .0, 4, 0), soldier(-.54, .10, 0, 1, scale=.965), soldier(.56, .0, -3, 2), soldier(1.66, .12, -6, 3, scale=1.015)]
# Steel by itself, plate by itself, and both.
UPGRADES = [soldier(1.15, 0, -4, 0, river=True), soldier(0, .1, 0, 1, plate=True, scale=.965), soldier(-1.15, 0, 4, 2, river=True, plate=True)]
SHIELDS = [soldier(.40, 0, -54), (-.50, 0, 128, 1., ["Held"])]  # The front, and only the arm that holds it.
TROOP = [soldier((i - 2) * 1.35 + dx, -j * 1.5, 0, i * 2 + j * 3 + up, river=up, plate=up, scale=1 + .02 * ((i * 5 + j * 3) % 4 - 1.5))
         for dx, up in ((-4.6, False), (4.6, True)) for j in range(3) for i in range(5)]
BESIDE = [soldier(-1.0, 0, 0, 0), soldier(.55, 0, 0, 1, river=True, plate=True), soldier(2.1, 0, 0, 2)]

if os.environ.get("BESIDE"):
    with bpy.data.libraries.load(os.environ["BESIDE"], link=True) as (there, here):
        here.collections = [n for n in there.collections if n in ("Common", "Sword") or n.startswith("Look")]
    for c in here.collections:
        mine = bpy.data.collections.new("Bridgeward " + c.name)
        for ob in c.objects:
            mine.objects.link(ob)
    BESIDE += [bridgeward(-2.6, 0, 0), bridgeward(3.6, 0, 2)]
    TROOP += [bridgeward((i - 2) * 1.35, -6.4 - j * 1.5, i * 2 + j * 3) for j in range(2) for i in range(5)]

held = bpy.data.collections.new("Held")
for ob in {o for name in ("Common", LOOKS[0], "Cape") if name in bpy.data.collections for o in bpy.data.collections[name].objects}:
    if ob.name.startswith("Shield") and "Scales" not in ob.name or ob.name in ("SleeveLeft", "BracerLeft", "BracerLaceLeft", "BracerBrassLeft", "HandLeftA"):
        held.objects.link(ob)

HAND, GRIP = (.43, .27, 1.36), (-.18, .33, 1.16)
# Where the camera is, what it looks at, focal length, width to height, and who is there.
VIEWS = {
    "hero": ((-4.1, 7.55, 1.50), (.02, .10, 1.80), 78, .60, ONE),
    "front": ((0, 8.6, 1.35), (.02, .05, 1.80), 78, .60, ONE),
    "back": ((1.9, -8.2, 1.9), (.0, 0, 1.80), 78, .60, ONE),
    "side": ((8.5, .5, 1.45), (0, .15, 1.80), 78, .60, ONE),
    "left": ((-8.5, .5, 1.45), (0, .15, 1.80), 78, .60, ONE),
    "body": ((-.60, 5.6, 1.35), (.05, .10, .985), 85, .74, ONE),
    "body_front": ((0, 5.6, 1.2), (.04, .05, .985), 85, .74, ONE),
    "body_back": ((1.5, -5.3, 1.75), (.0, 0, .985), 85, .74, ONE),
    "body_side": ((5.5, .2, 1.25), (0, .10, .985), 85, .74, ONE),
    "body_left": ((-5.5, .3, 1.25), (0, .10, .985), 85, .74, ONE),
    "bust": ((-.30, 2.6, 1.62), (.03, .04, 1.56), 80, .9, ONE),
    "face": ((-.52, 1.58, 1.665), (-.012, .040, 1.690), 100, .9, ONE),
    "face_front": ((.02, 1.70, 1.665), (-.012, .040, 1.690), 100, .9, ONE),
    "face_side": ((1.62, .30, 1.68), (-.012, .020, 1.690), 100, .9, ONE),
    "hat": ((-.75, 1.35, 2.35), (-.012, .0, 1.745), 80, 1.1, ONE),
    "hands": ((.10, 1.65, 1.50), (.37, .22, 1.36), 90, 1.2, ONE),
    "hand_out": ((1.65, .85, 1.55), HAND, 90, 1.2, ONE),
    "hand_left": ((-.02, 1.75, 1.30), GRIP, 90, 1.2, ONE),
    "head_pike": ((-.4, 4.0, 2.9), (.43, .22, 3.27), 85, .62, ONE),
    "shield": ((0, 5.2, 1.35), (-.02, 0, 1.02), 80, 1.35, SHIELDS),
    "shield_back": ((-.62, 2.3, 1.45), (-.50, 0, 1.24), 80, 1.2, SHIELDS),
    "feet": ((.55, 2.15, .66), (.03, .04, .22), 80, 1.35, ONE),
    "feet_back": ((-1.1, -1.85, .66), (.03, .04, .22), 80, 1.35, ONE),
    "belt": ((.55, 1.95, 1.20), (.06, .05, .98), 80, 1.1, ONE),
    "upgraded": ((.05, 9.4, 1.55), (.13, .10, 1.86), 62, 1.10, UPGRADES),
    "plate": ((-.60, 5.6, 1.35), (.05, .10, .985), 85, .74, [soldier(river=True, plate=True)]),
    "variants": ((.10, 10.2, 1.55), (.10, .05, 1.84), 62, 1.38, ROW),
    "faces": ((0, 7.4, 1.66), (0, .05, 1.66), 85, 2.9, [soldier((i - 1.5) * .66, 0, 0, i) for i in (3, 2, 1, 0)]),
    "game": ((4.0, 19.5, 17.0), (0, -2.3, .6), 54, 1.6, TROOP),
    "game_one": ((1.0, 15.6, 13.4), (.5, 0, 1.3), 60, 1.6, BESIDE),
}


def light(at, to, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((2.0, 3.2, 2.8), (0, 0, 1.1), 230, 1.7, (1.0, .91, .80))
light((-2.6, -1.9, 2.6), (0, 0, 1.2), 230, .9, (.66, .82, 1.0))
light((2.4, -2.4, 2.4), (0, 0, 1.2), 150, .9, (.72, .86, 1.0))
light((-3.0, 2.8, 1.3), (0, 0, .9), 90, 2.2, (.68, .82, 1.0))
light((-1.2, 3.6, 4.4), (.4, .2, 3.1), 70, 1.2, (.90, .95, 1.0))  # On the pike's head.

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
        who = [(*who[0][:4], soldier(look="ABCDEFGH".index(look), river="river" in more, plate="plate" in more)[4])]
    place(who)
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(int(width) / aspect)
    scene.render.filepath = f"{out}/{view.replace(':', '_')}.png"
    bpy.ops.render.render(write_still=True)
