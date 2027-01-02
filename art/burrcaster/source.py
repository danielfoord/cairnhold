"""Builds the Burrcaster's high-detail model, which everything else is made from. Run it with Blender 5.3
and its MPFB add-on:

    blender -b -P art/burrcaster/source.py -- OUT.blend

He slings burrs for the Hollow Court: a man whom a bog has kept, in burdock leaves, with a basket of burrs
on his back. In metres, in an A-pose, looking along +Y. What can be sculpted keeps its Multires modifier on
top of clean quads. Collections: SOURCE_HIGH, GAME_LOW (empty, for export.py), HAIR and RIG. It can be run
again in the same file: it replaces what it made, and nothing else.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path.append(os.path.join(os.path.dirname(HERE), "marshal"))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import tools  # noqa: E402

tools.MADE_BY = "cairnhold burrcaster"

import body  # noqa: E402
import gear  # noqa: E402
import rig as rigging  # noqa: E402
import skeleton  # noqa: E402
from kit import say  # noqa: E402


def build():
    tools.start_again()
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.length_unit, scene.unit_settings.scale_length = "METRIC", "METERS", 1.
    base = body.starved()
    made = body.build(base)
    basket = gear.build(base, made[1].data.materials[0])
    bones = rigging.extra(dict(base.bones), basket)
    rigging.hang(bones)
    rig = skeleton.make(bones, "Burrcaster_Rig")
    some = [ob for name in ("SOURCE_HIGH", "HAIR") for ob in bpy.data.collections[name].objects]
    skeleton.attach(rig, some)
    broken = [ob.name for ob in bpy.data.collections["SOURCE_HIGH"].objects if not np.isfinite(tools.points(ob.data)).all()]
    assert not broken, f"points that are nowhere: {broken}"
    say(f"{len(some)} objects, {len(bones)} bones")
    return base, rig, bones


def main():
    for ob in [ob for ob in bpy.data.objects if ob.name in ("Cube", "Light", "Camera")]:  # Blender's own.
        bpy.data.objects.remove(ob)
    build()
    out = sys.argv[sys.argv.index("--") + 1]
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(out), compress=True)
    say("saved " + out)


if __name__ == "__main__":
    main()
