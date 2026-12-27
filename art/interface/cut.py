"""Makes the game's versions of the rendered interface pictures.

A frame has corners that keep their size and a middle that stretches, so the middle can
be small. This takes most of it out:

    blender -b -P art/interface/cut.py -- RENDERS crates/game/assets/interface
"""

import sys

import bpy
import numpy as np

# The picture, and how many of its pixels its corners and its middle keep.
FRAMES = {
    "slab": ("hud-slab", 88, 64),
    "slab-court": ("hud-slab-court", 88, 64),
    "stone-dark": ("hud-btn-dark", 32, 64),
    "stone-teal": ("hud-btn-teal", 32, 64),
    "stone-fire": ("hud-btn-fire", 32, 64),
}


def read(path):
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = "Non-Color"
    # As it is stored, not multiplied by how see-through it is.
    image.alpha_mode = "CHANNEL_PACKED"
    wide, high = image.size
    pixels = np.empty(wide * high * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(high, wide, 4)


def write(pixels, path):
    high, wide, _ = pixels.shape
    image = bpy.data.images.new("cut", wide, high, alpha=True)
    image.colorspace_settings.name = "Non-Color"
    image.alpha_mode = "CHANNEL_PACKED"
    image.pixels.foreach_set(pixels.astype(np.float32).ravel())
    image.filepath_raw, image.file_format = path, "PNG"
    image.save()


def shorten(pixels, corner, middle):
    """Averages the middle rows of a picture into fewer."""
    inside = pixels[corner:-corner]
    parts = np.array_split(inside, middle)
    means = np.stack([part.mean(axis=0) for part in parts])
    return np.concatenate([pixels[:corner], means, pixels[-corner:]])


if __name__ == "__main__":
    renders, out = sys.argv[sys.argv.index("--") + 1 :]
    for name, (source, corner, middle) in FRAMES.items():
        pixels = read(f"{renders}/{source}.png")
        for _ in range(2):
            pixels = shorten(pixels, corner, middle).swapaxes(0, 1)
        write(pixels, f"{out}/{name}.png")
        print(name, pixels.shape)
