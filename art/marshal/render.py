"""Renders pictures of the Marshal.

Run: blender -b marshal.blend -P render.py -- OUT_FOLDER WIDTH SAMPLES CLIP,SECONDS VIEW...

The view "button" is for the game's interface: only him, square, over blue light.
"""

import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [here, os.path.dirname(here)]

import rig as rigging  # noqa: E402
import skeleton  # noqa: E402

out, width, samples, pose, *views = sys.argv[sys.argv.index("--") + 1:]
scene = bpy.context.scene

# Degrees round him from the front, how far, how high, what height it looks at, focal length, width to height.
VIEWS = {
    "hero": (28, 6.2, 1.25, .98, 85, .62),
    "front": (0, 6.2, 1.20, .98, 85, .62),
    "back": (160, 6.2, 1.50, .98, 85, .62),
    "left": (-50, 6.2, 1.30, .98, 85, .62),
    "face": (28, 1.35, 1.80, 1.765, 105, .85),
    "bust": (25, 2.7, 1.62, 1.50, 85, .85),
    "button": (30, 2.2, 1.78, 1.765, 100, 1.),
}


def light(at, power, size, color):
    data = bpy.data.lights.new("Light", "AREA")
    data.energy, data.size, data.color = power, size, color
    ob = bpy.data.objects.new("Light", data)
    ob.location = at
    ob.rotation_euler = (Vector((0, 0, 1.1)) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(ob)


def over_light(path):
    """Puts a picture without a background over blue light with rays, as the other buttons of heroes."""
    image = bpy.data.images.load(path)
    size = image.size[0]
    p = np.empty(size * size * 4, np.float32)
    image.pixels.foreach_get(p)
    p = p.reshape(size, size, 4)
    y, x = np.mgrid[0:size, 0:size] / (size - 1) - .5
    far, turn = np.hypot(x, y - .05), np.arctan2(y - .05, x)
    rays = .5 + .5 * np.sin(turn * 22 + 1.3 * np.sin(turn * 5)) * np.clip(far * 4, 0, 1)
    glow = np.clip(1 - far / .74, 0, 1)[..., None] ** 1.25
    back = np.array([.045, .135, .36]) * (1 - glow) + np.array([.43, .70, .93]) * glow
    back = back * (.90 + .16 * rays[..., None])
    alpha = p[..., 3:]
    p[..., :3], p[..., 3] = p[..., :3] * alpha + back * (1 - alpha), 1
    image.pixels.foreach_set(p.ravel())
    image.save()


light((2.2, 3.2, 3.0), 240, 1.6, (1, .92, .82))
light((-3.0, 1.6, 1.8), 60, 2.2, (.75, .87, 1))
light((-2.2, -2.6, 2.8), 260, 1.0, (.72, .85, 1))
light((2.6, -2.2, 2.0), 90, 1.0, (1, .9, .8))
world = scene.world = bpy.data.worlds.new("Dusk")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (.05, .058, .06, 1)
bpy.ops.mesh.primitive_plane_add(size=18)
ground = bpy.context.object
ground.data.materials.append(bpy.data.materials.new("Ground"))
ground.data.materials[0].use_nodes = True
shader = ground.data.materials[0].node_tree.nodes["Principled BSDF"]
shader.inputs["Base Color"].default_value, shader.inputs["Roughness"].default_value = (.03, .036, .038, 1), .5

armature = next(ob for ob in bpy.data.objects if ob.type == "ARMATURE")
clip, seconds = pose.split(",")
skeleton.put(armature, rigging.stance(rigging.bones_of(armature), rigging.CLIPS[clip][0](float(seconds))))

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples, scene.cycles.use_denoising = int(samples), True
scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
for view in views:
    turn, far, high, to, lens, ratio = VIEWS[view]
    camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    camera.data.lens = lens
    camera.location = math.sin(math.radians(turn)) * far, math.cos(math.radians(turn)) * far, high
    camera.rotation_euler = (Vector((0, 0, to)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.film_transparent = ground.hide_render = view == "button"
    scene.render.resolution_x, scene.render.resolution_y = int(width), round(int(width) / ratio)
    scene.render.filepath = os.path.join(out, view + ".png")
    bpy.ops.render.render(write_still=True)
    if view == "button":
        over_light(scene.render.filepath)
