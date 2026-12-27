"""Renders pictures of the Mossbound.

Run: blender -b mossbound.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...

A view can name a look and its upgrades: `side:Veiled+FlintEdges+Ironbark`. The looks are in looks.py.
"""

import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene
LOOKS = [c.name for c in scene.collection.children]

# Where the camera is, what it looks at, focal length, width to height, and which joint that is seen from.
VIEWS = {
    "hero": ((-1.40, 5.05, 1.35), (.12, .10, .82), 92, .95),
    "front": ((.9, 5.5, 1.2), (.05, .10, .80), 92, .92),
    "back": ((-1.7, -4.9, 2.0), (.05, .06, .82), 86, .92),
    "side": ((5.4, .25, 1.15), (0, .14, .82), 86, .92),
    "left": ((-5.4, .85, 1.15), (0, .14, .82), 86, .92),
    "skull": ((-.54, 1.73, .16), (.0, .05, .140), 100, 1.0, "Head"),
    "hands": ((.44, 2.05, .25), (.135, .10, -.165), 78, 1.2, "HandRight"),
    "reach": ((-1.00, 1.45, .28), (.01, .05, -.085), 95, 1.0, "HandLeft"),
    "feet": ((-.62, 1.45, .50), (.015, .04, .105), 66, 1.9),
    "chest": ((-.55, 2.6, 1.0), (0, .10, 1.05), 100, 1.0),
    "bark": ((-.9, 3.0, 1.75), (.02, .02, 1.16), 88, 1.2),
    "flint": ((.0, 2.5, .53), (.29, .20, -.25), 84, 1.2, "HandRight"),
    "upgraded": ((-1.40, 5.05, 1.35), (.12, .10, .82), 92, .95),
    "variants": ((-1.2, 12.8, 2.0), (.16, .06, .80), 84, 2.6),
    # As the game shows them, about 60 pixels high on a screen 1080 pixels high.
    "game": ((9.6, 21.5, 19.0), (0, 0, .75), 58.9, 2.0),
}
GEAR = {"upgraded": ("FlintEdges", "Ironbark"), "bark": ("Ironbark",), "flint": ("FlintEdges",)}

for c in bpy.data.collections:
    c.hide_viewport = False


def worn(kind, gear):
    return kind in gear or kind == "BaseWeapon" and "FlintEdges" not in gear


def show(look, *gear):
    """Shows one look with its upgrades, and hides the others."""
    for name in LOOKS:
        c = bpy.data.collections[name]
        c.hide_render = name != look
        for kind in ("BaseWeapon", "FlintEdges", "Ironbark"):
            bpy.data.collections[f"{name}.{kind}"].hide_render = not worn(kind, gear)


copies = []


def copy(look, gear, x, y, turn=0.):
    """One more of a look, somewhere else. It shares its meshes, and lasts for one picture."""
    new = {}
    for kind in ("", "BaseWeapon", "FlintEdges", "Ironbark"):
        if kind and not worn(kind, gear):
            continue
        for ob in bpy.data.collections[f"{look}.{kind}" if kind else look].objects:
            new[ob] = ob.copy()
            scene.collection.objects.link(new[ob])
            copies.append(new[ob])
    for ob, other in new.items():
        if ob.parent:
            other.parent = new[ob.parent]
    top = new[bpy.data.objects[look]]
    top.location, top.rotation_euler = (x, y, 0), (0, 0, turn)


def light(at, to, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((2.6, 3.6, 3.5), (0, 0, 1.0), 430, 1.4, (1.0, .91, .80))
light((-3.2, -2.5, 3.2), (0, 0, 1.2), 330, 1.2, (.62, .80, 1.0))
light((3.0, -3.0, 2.8), (0, 0, 1.2), 230, 1.2, (.68, .84, 1.0))
light((-3.5, 3.5, 1.6), (0, 0, .8), 95, 2.6, (.70, .82, 1.0))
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
# Bare, damp earth that fades into the backdrop, so there's no horizon.
bpy.ops.mesh.primitive_plane_add(size=60)
ground = bpy.context.object
m = bpy.data.materials.new("Ground")
m.use_nodes = True
t = m.node_tree
p = t.nodes["Principled BSDF"]
n = t.nodes.new("ShaderNodeTexNoise")
n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 90, 9
ramp = t.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (.005, .005, .004, 1)
ramp.color_ramp.elements[1].color = (.036, .033, .025, 1)
bump = t.nodes.new("ShaderNodeBump")
bump.inputs["Distance"].default_value = .05
t.links.new(n.outputs[0], ramp.inputs[0])
t.links.new(ramp.outputs[0], p.inputs["Base Color"])
t.links.new(n.outputs[0], bump.inputs["Height"])
t.links.new(bump.outputs[0], p.inputs["Normal"])
p.inputs["Roughness"].default_value = .85
where = t.nodes.new("ShaderNodeNewGeometry")
reach = t.nodes.new("ShaderNodeVectorMath")
reach.operation = "LENGTH"
fade = t.nodes.new("ShaderNodeMapRange")
fade.interpolation_type = "SMOOTHSTEP"
glow, both = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeMixShader")
t.links.new(where.outputs["Position"], reach.inputs[0])
t.links.new(reach.outputs["Value"], fade.inputs[0])
t.links.new(backdrop(t), glow.inputs[0])
t.links.new(fade.outputs[0], both.inputs[0])
t.links.new(p.outputs[0], both.inputs[1])
t.links.new(glow.outputs[0], both.inputs[2])
t.links.new(both.outputs[0], t.nodes["Material Output"].inputs[0])
ground.data.materials.append(m)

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


def daylight():
    """Grass and sun, as in the game."""
    for link in list(wt.nodes["Background"].inputs[0].links):
        wt.links.remove(link)
    wt.nodes["Background"].inputs[0].default_value = (.55, .70, .95, 1)
    wt.nodes["Background"].inputs[1].default_value = .8
    for link in list(both.inputs[0].links):
        t.links.remove(link)
    both.inputs[0].default_value = 0
    n.inputs["Scale"].default_value = 3
    ramp.color_ramp.elements[0].color = (.060, .085, .014, 1)
    ramp.color_ramp.elements[1].color = (.190, .190, .045, 1)
    for ob in [ob for ob in scene.objects if ob.type == "LIGHT"]:
        bpy.data.objects.remove(ob)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.color, sun.data.angle = 4.5, (1., .90, .74), .02
    sun.rotation_euler = (.78, 0, 1.79)
    scene.collection.objects.link(sun)


camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
scene.camera = camera
for view in views or [v for v in VIEWS if v not in ("front", "left", "reach", "chest", "bark", "flint")]:  # "game" comes last: it changes the light.
    name, _, who = view.partition(":")
    look, *gear = who.split("+") if who else (LOOKS[0],)
    show(look or LOOKS[0], *(gear or GEAR.get(name, ())))
    fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = (3.0, 6.5) if name == "variants" else (1.4, 4.2)
    if name == "variants":
        show(None)
        for i, one in enumerate(LOOKS):
            copy(one, gear, (i - (len(LOOKS) - 1) / 2) * -1.30, 0)
    if name == "game":  # Half a battalion as it is trained, and half with both upgrades.
        daylight()
        show(None)
        for i in range(20):
            x, y = (i % 5 - 2) * 1.35 + (3.9 if i < 10 else -3.9), (i // 5 % 2 - .5) * -1.9
            copy(LOOKS[(i * 3 + i // 5) % len(LOOKS)], ("FlintEdges", "Ironbark") if i >= 10 else (), x + .25 * ((i * 7) % 5 - 2) / 2, y + .30 * ((i * 3) % 5 - 2) / 2, ((i * 11) % 7 - 3) * .09)
    at, to, lens, aspect, *joint = VIEWS[name]
    if joint:
        scene.view_layers[0].update()
        where = bpy.data.objects[f"{look or LOOKS[0]}.Joint.{joint[0]}"].matrix_world.translation
        at, to = where + Vector(at), where + Vector(to)
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    wide = 800 if name == "game" else int(width)
    scene.render.resolution_x = wide
    scene.render.resolution_y = int(wide / aspect)
    scene.render.filepath = f"{out}/{view.replace(':', '_').replace('+', '_')}.png"
    bpy.ops.render.render(write_still=True)
    for ob in copies:
        bpy.data.objects.remove(ob)
    copies.clear()
