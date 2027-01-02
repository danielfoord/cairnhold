"""Helpers for deriving game models from high-detail ones."""

import os
import struct
import tempfile
import zlib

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


def encoded(x):
    return np.where(x < .0031308, x * 12.92, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - .055)


def few_colors(x, thin=4, levels=10):
    """A PNG file with 256 colours, `thin` of which come in `levels` that let light through. With all colours it
    would be three times as large."""
    clear = x[..., 3] < .97
    rng = np.random.default_rng(1)

    def nearest(p, to):
        return ((p[:, None] - to) ** 2).sum(-1).argmin(1)

    def chosen(p, count):
        """The colours that stand for all of these."""
        p = p[rng.integers(len(p), size=24000)]
        to = p[rng.choice(len(p), count, False)]
        for _ in range(14):
            of = nearest(p, to)
            much = np.bincount(of, minlength=count)[:, None]
            total = np.stack([np.bincount(of, p[:, i], count) for i in range(3)], 1)
            to = np.where(much > 0, total / np.maximum(much, 1), p[rng.integers(len(p), size=count)])
        return to

    steps, full = np.arange(levels) / levels + .02, 256 - thin * levels
    solid, pale = chosen(x[~clear][:, :3], full), chosen(x[clear][:, :3], thin)
    index = np.empty(clear.shape, np.uint8)
    rough, back = np.unique(np.round(x[~clear][:, :3] * 63).astype(int) @ [4096, 64, 1], return_inverse=True)
    of = np.concatenate([nearest(np.stack([p // 4096, p // 64 % 64, p % 64], 1) / 63, solid) for p in np.array_split(rough, len(rough) // 20000 + 1)])
    index[~clear] = of[back.ravel()]
    index[clear] = full + thin * np.abs(x[clear][:, 3:] - steps).argmin(1) + nearest(x[clear][:, :3], pale)
    colors = np.vstack([solid, np.tile(pale, (levels, 1))])
    alpha = np.r_[np.ones(full), np.repeat(steps - .02, thin)]
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = np.c_[np.zeros(len(index), np.uint8), index].tobytes()
    eight = lambda y: np.clip(np.round(y * 255), 0, 255).astype(np.uint8).tobytes()
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", index.shape[1], index.shape[0], 8, 3, 0, 0, 0)) + chunk(b"PLTE", eight(colors)) + chunk(b"tRNS", eight(alpha)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
