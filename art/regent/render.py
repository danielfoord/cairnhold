"""Renders pictures of the Antler Regent.

Run: blender -b regent.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...
"""

import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene

# Where the camera is, what it looks at, focal length, width to height.
VIEWS = {
    "hero": ((3.7, 9.8, 1.55), (0, .05, 2.19), 78, .72),
    "back": ((-4.6, -9.4, 2.6), (0, 0, 2.19), 78, .72),
    "side": ((10.6, .6, 1.8), (0, 0, 2.19), 78, .72),
    "bust": ((1.4, 4.6, 2.75), (0, .1, 3.02), 58, .85),
    "mask": ((.62, 2.05, 2.90), (.0, .20, 2.87), 85, .9),
    "heart": ((.75, 2.1, 2.05), (0, .05, 2.02), 75, 1.1),
    "grip": ((1.75, 2.35, 2.05), (.53, .36, 1.78), 100, 1.1),
    "hand": ((-1.0, 2.9, 2.75), (-.72, .52, 2.02), 95, 1.1),
    "hem": ((1.5, 3.2, 1.0), (0, .12, .36), 55, 1.4),
    "game": ((5.4, 10.5, 10.5), (0, 0, 1.7), 75, 1.0),
}


def light(at, to, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((4.0, 5.0, 5.4), (0, 0, 2.2), 900, 2.2, (1.0, .91, .80))
light((-4.6, -3.4, 5.0), (0, 0, 2.4), 950, 1.7, (.62, .80, 1.0))
light((4.2, -4.4, 4.6), (0, 0, 2.4), 700, 1.7, (.68, .84, 1.0))
light((-5.0, 5.0, 2.2), (0, 0, 1.6), 190, 4.0, (.62, .78, 1.0))
for at, power in [((0, .10, 1.96), 6), ((.56, .40, 2.60), 9), ((0, .24, 2.87), 1.2)]:
    data = bpy.data.lights.new("Fire", "POINT")
    data.energy, data.color, data.shadow_soft_size = power, (1.0, .27, .04), .07
    ob = bpy.data.objects.new("Fire", data)
    ob.location = at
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
fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = 1.3, 4.5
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
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
scene.camera = camera
for name in views or VIEWS:
    at, to, lens, aspect = VIEWS[name]
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(int(width) / aspect)
    scene.render.filepath = f"{out}/{name}.png"
    bpy.ops.render.render(write_still=True)
