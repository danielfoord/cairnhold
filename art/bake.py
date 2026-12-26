"""Helpers for deriving game models from high-detail ones."""

import os
import tempfile

import bpy
import numpy as np

from bones import pieces


def arrays(mesh):
    v = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", v)
    mesh.calc_loop_triangles()
    t = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", t)
    return v.reshape(-1, 3), t.reshape(-1, 3)


def object_of(name, v, t):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v, [], t)
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def apply(ob, kind, **settings):
    m = ob.modifiers.new(kind, kind)
    for key, value in settings.items():
        setattr(m, key, value)
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob]):
        bpy.ops.object.modifier_apply(modifier=m.name)


def keep_pieces(v, t, good):
    """The pieces whose measurements pass `good(thickness, area)`."""
    label = pieces(len(v), t)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    cross = np.cross(b - a, c - a)
    of = label[t[:, 0]]
    area = np.bincount(of, np.linalg.norm(cross, axis=1) / 2)
    middle = np.stack([np.bincount(label, v[:, i]) for i in range(3)], 1)
    middle /= np.bincount(label)[:, None]
    volume = np.bincount(of, np.einsum("ij,ij->i", a - middle[of], cross) / 6)
    t = np.where(volume[of, None] < 0, t[:, ::-1], t)  # Outside out.
    volume = np.abs(volume)
    t = t[good(2 * volume / np.maximum(area, 1e-9), area)[of]]
    used, t = np.unique(t, return_inverse=True)
    return v[used], t.reshape(-1, 3)


def setup_cycles():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.device = "GPU"
    bpy.context.scene.cycles.samples = 6


def output(tree):
    return next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]


def saved(name, pixels, srgb, size):
    """An 8-bit image file from linear pixels."""
    rgb = np.clip(pixels[:, :3], 0, 1)
    if srgb:
        rgb = np.where(rgb < .0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - .055)
    image = bpy.data.images.new(name, size, size)
    image.colorspace_settings.name = "sRGB" if srgb else "Non-Color"
    image.pixels.foreach_set(np.c_[rgb, np.ones(len(rgb))].astype(np.float32).ravel())
    image.filepath_raw = os.path.join(tempfile.mkdtemp(), name + ".png")
    image.file_format = "PNG"
    image.save()
    return image
