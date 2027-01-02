"""Renders pictures of the Burrcaster.

Run: blender -b burrcaster.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES CLIP,SECONDS VIEW...

A view can name a head, and gear: "hero:Creel", "bust:Knot:armour:ember".
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path.append(os.path.join(os.path.dirname(HERE), "marshal"))

import gear  # noqa: E402
import rig as rigging  # noqa: E402
import skeleton  # noqa: E402

out, width, samples, pose, *views = sys.argv[sys.argv.index("--") + 1:]
scene = bpy.context.scene

# Degrees round him from the front, how far, how high, what height it looks at and how far ahead of him, focal
# length, width to height.
VIEWS = {
    "hero": (32, 6.2, 1.25, .86, .08, 100, .80),
    "front": (4, 6.2, 1.20, .86, .08, 100, .80),
    "back": (152, 6.2, 1.70, .86, .0, 100, .80),
    "left": (-58, 6.2, 1.30, .86, .08, 100, .80),
    "throw": (48, 6.6, 1.10, 1.00, .10, 82, .90),
    "bust": (30, 2.6, 1.55, 1.24, .16, 80, .90),
    "face": (22, 1.5, 1.42, 1.33, .36, 95, .85),
    "basket": (150, 2.4, 1.95, 1.22, -.10, 80, .90),
    "legs": (152, 3.2, .75, .36, .05, 85, .90),
    "above": (30, 9.0, 7.50, .80, .05, 150, .90),  # As the game sees him.
}


def light(at, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector((0, 0, 1.0)) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


light((2.2, 3.2, 3.0), 260, 1.6, (1, .92, .82))
light((-3.0, 1.6, 1.8), 80, 2.2, (.75, .87, 1))
light((-2.2, -2.6, 2.8), 95, 1.0, (.72, .85, 1))
light((2.6, -2.2, 2.0), 110, 1.0, (1, .9, .8))
world = scene.world = bpy.data.worlds.new("Dusk")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (.05, .058, .06, 1)
# The ground curves up far behind him, whichever way the camera looks.
turns = np.linspace(0, np.pi / 2, 20)
profile = np.array([(14., 0.), *zip(-7 - 5 * np.sin(turns), 5 - 5 * np.cos(turns)), (-12., 30.)])
v = [(x, y, z) for y, z in profile for x in (-40., 40.)]
data = bpy.data.meshes.new("Ground")
data.from_pydata(v, [], [(2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1) for i in range(len(profile) - 1)])
data.shade_smooth()
ground = bpy.data.objects.new("Ground", data)
scene.collection.objects.link(ground)
ground.data.materials.append(bpy.data.materials.new("Ground"))
ground.data.materials[0].use_nodes = True
shader = ground.data.materials[0].node_tree.nodes["Principled BSDF"]
shader.inputs["Base Color"].default_value, shader.inputs["Roughness"].default_value = (.030, .036, .038, 1), .92

armature = next(ob for ob in bpy.data.objects if ob.type == "ARMATURE")
clip, seconds = pose.split(",")
skeleton.put(armature, rigging.stance(rigging.bones_of(armature), rigging.CLIPS[clip][0](float(seconds))))

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples, scene.cycles.use_denoising = int(samples), True
scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
for name in views:
    view, *more = name.split(":")
    gear.show(next((m for m in more if m in gear.LOOKS), gear.LOOKS[0]), "armour" in more, "ember" in more)
    turn, far, high, to, ahead, lens, ratio = VIEWS[view]
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.lens = lens
    camera.location = math.sin(math.radians(turn)) * far, math.cos(math.radians(turn)) * far, high
    camera.rotation_euler = (Vector((0, ahead, to)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    ground.rotation_euler[2] = -math.radians(turn)
    scene.camera = camera
    scene.render.resolution_x, scene.render.resolution_y = int(width), round(int(width) / ratio)
    scene.render.filepath = os.path.join(out, name.replace(":", "_") + ".png")
    bpy.ops.render.render(write_still=True)
