"""Builds the source model of the Marshal. Run it with Blender 5.3 that has MPFB 2:

    blender -b -P art/marshal/source.py -- FILE.blend [QUALITY]

It is safe to run again, also in a file that it made: it removes only what it made before. QUALITY is
the share of the hair, from 0 to 1. Every modifier stays live: Multires for what is sculpted, on clean
quads, then Solidify and Subdivision, and the Armature first."""

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

import bpy
import numpy as np

import armour
import cloth
import gear
import hair
import helm
import human
import skeleton
from kit import say
from tools import points, start_again


def build(quality=1.):
    start_again()
    scene = bpy.context.scene
    scene.unit_settings.system, scene.unit_settings.length_unit, scene.unit_settings.scale_length = "METRIC", "METERS", 1.
    base = human.Base()
    human.head(base)
    human.eyes(base)
    human.teeth(base)
    hair.grow(base, quality)
    f = base.f[base.rest]
    scale = np.linalg.norm(base.v[f[:, 0]] - base.v[f[:, 1]], axis=1).sum() / np.linalg.norm(base.uv[base.rest, 0] - base.uv[base.rest, 1], axis=1).sum()
    armour.suit(base, scale)
    armour.gloves(base)
    metal, gold, _ = armour.build(base)
    helm.build(base, metal, gold)
    shape = cloth.build(base, gold)
    gear.belts(base, gold)
    cloak = cloth.cloak(base, shape)
    gear.horn(gold)
    gear.sword(base, gold)
    bones = skeleton.extra(dict(base.bones), cloak)
    skeleton.hang(cloak)
    rig = skeleton.make(bones)
    skeleton.attach(rig, [ob for name in ("SOURCE_HIGH", "HAIR") for ob in bpy.data.collections[name].objects])
    # His hair is for pictures without the helm.
    bpy.data.objects["Marshal_Hair"].hide_render = True
    bpy.data.objects["Marshal_Hair"].hide_viewport = True
    broken = [ob.name for ob in bpy.data.collections["SOURCE_HIGH"].objects if not np.isfinite(points(ob.data)).all()]
    assert not broken, f"points that are nowhere: {broken}"
    say(f"{len(bpy.data.collections['SOURCE_HIGH'].objects)} objects, {len(bones)} bones")
    return base, rig, bones


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    for ob in [ob for ob in bpy.data.objects if ob.name in ("Cube", "Light", "Camera")]:  # Blender's own.
        bpy.data.objects.remove(ob)
    build(float(args[1]) if len(args) > 1 else 1.)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args[0]), compress=True)
    say("saved " + args[0])


if __name__ == "__main__":
    main()
