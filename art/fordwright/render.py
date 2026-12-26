"""Renders pictures of the Fordwright.

Run: blender -b fordwright.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES VIEW...
"""

import sys

import bpy
from mathutils import Vector

out, width, samples, *views = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene

# Where the camera is, what it looks at, focal length, width to height.
VIEWS = {
    "hero": ((1.25, 5.2, 1.35), (-.03, .05, .955), 85, .72),
    "front": ((0, 5.4, 1.2), (-.03, .05, .955), 85, .72),
    "back": ((-.7, -5.3, 1.75), (-.02, 0, .955), 85, .72),
    "side": ((5.35, .35, 1.25), (0, .08, .955), 85, .72),
    "left": ((-5.35, .75, 1.25), (0, .08, .955), 85, .72),
    "bust": ((.42, 2.3, 1.62), (-.05, .08, 1.48), 75, .9),
    "face": ((1.16, 1.06, 1.61), (.018, .055, 1.652), 125, .9),
    "face_front": ((.355, 1.53, 1.63), (.010, .055, 1.652), 125, .9),
    "face_side": ((1.55, -.32, 1.500), (.010, .055, 1.652), 125, .9),
    "hands": ((.10, 1.75, 1.42), (.06, .26, 1.13), 85, 1.2),
    "mallet": ((-1.25, 1.75, 1.85), (-.40, .38, 1.56), 85, 1.1),
    "belt": ((-.95, 1.6, 1.15), (-.06, .06, .93), 80, 1.1),
    "load": ((-.95, -2.3, 1.65), (.02, -.16, 1.26), 75, .95),
    "feet": ((.55, 1.75, .62), (-.03, .06, .15), 80, 1.35),
    "game": ((5.5, 17.0, 17.0), (0, 0, .9), 42, 1.6),
}


def light(at, to, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((2.0, 3.0, 2.7), (0, 0, 1.1), 220, 1.7, (1.0, .91, .80))
light((-2.4, -1.9, 2.6), (0, 0, 1.2), 230, .9, (.66, .82, 1.0))
light((2.4, -2.4, 2.4), (0, 0, 1.2), 150, .9, (.72, .86, 1.0))
light((-2.8, 2.8, 1.1), (0, 0, .9), 60, 2.2, (.68, .82, 1.0))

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
bump.inputs["Distance"].default_value = .02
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
fade.inputs["From Min"].default_value, fade.inputs["From Max"].default_value = .9, 3.2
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


for name in sorted(views or VIEWS, key=lambda v: v == "game"):  # It changes the light, so it's last.
    if name == "game":
        daylight()
    at, to, lens, aspect = VIEWS[name]
    camera.location = at
    camera.rotation_euler = (Vector(to) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(int(width) / aspect)
    scene.render.filepath = f"{out}/{name}.png"
    bpy.ops.render.render(write_still=True)
