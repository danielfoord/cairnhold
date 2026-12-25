"""Renders pictures of the Rootstag.

Run: blender -b rootstag.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...
"""

import math
import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene

# Where the camera is, what it looks at, focal length, width to height.
VIEWS = {
    "hero": ((3.9, 5.9, 0.95), (0.05, 0.25, 1.72), 47, 0.92),
    "side": ((8.2, 0.2, 1.5), (0, 0.2, 1.72), 58, 1.0),
    "front": ((0.0, 8.0, 1.3), (0, 0, 1.72), 58, 0.9),
    "back": ((-4.8, -5.4, 2.6), (0, 0.15, 1.65), 50, 0.95),
    "head": ((1.75, 3.35, 1.95), (0.02, 1.38, 2.03), 62, 1.15),
    "heart": ((2.6, 0.35, 1.45), (0, 0.02, 1.40), 50, 1.3),
    "game": ((5.5, 9.0, 11.0), (0, 0, 1.4), 60, 1.3),
}


def light(name, at, to, power, size, color):
    data = bpy.data.lights.new(name, "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new(name, data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light("Key", (4.5, 4.5, 5.0), (0, 0.3, 1.5), 520, 2.5, (1.0, 0.90, 0.78))
light("Rim left", (-4.5, -3.0, 4.2), (0, 0, 1.8), 900, 1.6, (0.50, 0.72, 1.0))
light("Rim right", (3.8, -4.5, 3.6), (0, 0, 1.8), 620, 1.6, (0.55, 0.75, 1.0))
light("Fill", (-5, 5, 2.0), (0, 0, 1.4), 90, 4, (0.60, 0.75, 1.0))
for at, power in [((0, 0.04, 1.36), 11), ((0, 1.42, 2.02), 0.5)]:
    data = bpy.data.lights.new("Fire", "POINT")
    data.energy, data.color, data.shadow_soft_size = power, (1.0, 0.27, 0.04), 0.13
    ob = bpy.data.objects.new("Fire", data)
    ob.location = at
    scene.collection.objects.link(ob)

world = scene.world or bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True


def backdrop(tree):
    """A soft glow behind the stag, the same on the sky and the far ground."""
    where = tree.nodes.new("ShaderNodeTexCoord")
    far = tree.nodes.new("ShaderNodeVectorMath")
    far.operation = "DISTANCE"
    far.inputs[1].default_value = (0.5, 0.52, 0)
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].color = (0.046, 0.066, 0.070, 1)
    ramp.color_ramp.elements[1].color = (0.004, 0.006, 0.008, 1)
    ramp.color_ramp.elements[1].position = 0.72
    tree.links.new(where.outputs["Window"], far.inputs[0])
    tree.links.new(far.outputs["Value"], ramp.inputs[0])
    return ramp.outputs[0]


wt = world.node_tree
wt.links.new(backdrop(wt), wt.nodes["Background"].inputs[0])

# Bare, damp earth.
bpy.ops.mesh.primitive_plane_add(size=60)
ground = bpy.context.object
m = bpy.data.materials.new("Ground")
m.use_nodes = True
t = m.node_tree
p = t.nodes["Principled BSDF"]
n = t.nodes.new("ShaderNodeTexNoise")
n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 90, 9
ramp = t.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.006, 0.006, 0.005, 1)
ramp.color_ramp.elements[1].color = (0.050, 0.045, 0.034, 1)
bump = t.nodes.new("ShaderNodeBump")
bump.inputs["Distance"].default_value = 0.05
t.links.new(n.outputs[0], ramp.inputs[0])
t.links.new(ramp.outputs[0], p.inputs["Base Color"])
t.links.new(n.outputs[0], bump.inputs["Height"])
t.links.new(bump.outputs[0], p.inputs["Normal"])
p.inputs["Roughness"].default_value = 0.8
# Fades into the backdrop, so there's no horizon.
place = t.nodes.new("ShaderNodeNewGeometry")
reach = t.nodes.new("ShaderNodeVectorMath")
reach.operation = "LENGTH"
fade = t.nodes.new("ShaderNodeMapRange")
fade.interpolation_type = "SMOOTHSTEP"
fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = 1.6, 6.5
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
scene.view_settings.exposure = 0.45
scene.render.image_settings.file_format = "PNG"
camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(camera)
scene.camera = camera
for name in views or VIEWS:
    at, to, lens, aspect = VIEWS[name]
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    camera.data.dof.use_dof = name in ("head", "hero")
    camera.data.dof.focus_distance = (Vector((0.05, 1.3, 2.1)) - Vector(at)).length
    camera.data.dof.aperture_fstop = 4 if name == "head" else 2.8
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(int(width) / aspect)
    scene.render.filepath = f"{out}/{name}.png"
    bpy.ops.render.render(write_still=True)
