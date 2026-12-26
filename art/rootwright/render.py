"""Renders pictures of the Rootwright.

Run: blender -b rootwright.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...
"""

import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene

# Where the camera is, what it looks at, focal length, width to height.
VIEWS = {
    "hero": ((2.5, 6.0, 1.45), (-.16, .0, 1.16), 68, 1.0),
    "front": ((0, 8.0, 1.25), (-.14, 0, 1.16), 82, 1.0),
    "back": ((-2.6, -6.2, 2.3), (-.16, -.05, 1.18), 68, 1.0),
    "side": ((-7.8, .9, 1.3), (0, .05, 1.16), 82, 1.0),
    "face": ((.42, 2.55, 1.18), (0, .60, 1.03), 92, 1.15),
    "maul": ((1.75, 3.0, 1.45), (.97, .42, 1.17), 74, .82),
    "claws": ((-1.55, 2.45, .80), (-.80, .42, .36), 80, 1.1),
    "load": ((-2.4, -3.2, 2.9), (-.42, -.30, 1.86), 66, 1.4),
    "feet": ((1.0, 2.7, .75), (0, .10, .27), 70, 1.5),
    "gear": ((.55, 2.7, 1.15), (.0, .35, .60), 82, 1.4),
    # As the game shows it from 45 metres, on a screen 1080 pixels high.
    "game": ((14, 31, 30.5), (0, 0, 1.0), 98.2, 1.5),
}


def light(at, to, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((3.0, 4.2, 4.0), (0, 0, 1.1), 640, 1.6, (1.0, .91, .80))
light((-3.6, -2.8, 3.6), (0, 0, 1.4), 420, 1.3, (.62, .80, 1.0))
light((3.4, -3.4, 3.2), (0, 0, 1.4), 300, 1.3, (.68, .84, 1.0))
light((-4.0, 4.0, 1.7), (0, 0, .9), 130, 3.0, (.70, .82, 1.0))
data = bpy.data.lights.new("Fire", "POINT")
data.energy, data.color, data.shadow_soft_size = .8, (1.0, .27, .04), .03
ob = bpy.data.objects.new("Fire", data)
ob.location = (0, .46, .865)
scene.collection.objects.link(ob)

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
place = t.nodes.new("ShaderNodeNewGeometry")
reach = t.nodes.new("ShaderNodeVectorMath")
reach.operation = "LENGTH"
fade = t.nodes.new("ShaderNodeMapRange")
fade.interpolation_type = "SMOOTHSTEP"
fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = 1.6, 5.0
glow, both = t.nodes.new("ShaderNodeEmission"), t.nodes.new("ShaderNodeMixShader")
t.links.new(place.outputs["Position"], reach.inputs[0])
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
    wt.nodes["Background"].inputs[0].links and wt.links.remove(wt.nodes["Background"].inputs[0].links[0])
    wt.nodes["Background"].inputs[0].default_value = (.55, .70, .95, 1)
    wt.nodes["Background"].inputs[1].default_value = .8
    t.links.remove(fade.outputs[0].links[0])
    both.inputs[0].default_value = 0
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
for name in views or VIEWS:  # "game" comes last: it changes the light.
    if name == "game":
        daylight()
    at, to, lens, aspect = VIEWS[name]
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    wide = 480 if name == "game" else int(width)
    scene.render.resolution_x = wide
    scene.render.resolution_y = int(wide / aspect)
    scene.render.filepath = f"{out}/{name}.png"
    bpy.ops.render.render(write_still=True)
