"""Makes the game's versions of the rendered interface pictures.

A frame has corners that keep their size and a middle that stretches, so the middle can
be small. This takes most of it out:

    blender -b -P art/interface/cut.py -- RENDERS crates/game/assets/interface
"""

import sys

import bpy
import numpy as np

# The picture, and how many of its pixels its corners and its middle keep.
CORNERS = {
    "slab": ("hud-slab", 88, 64),
    "slab-court": ("hud-slab-court", 88, 64),
    "stone-dark": ("hud-btn-dark", 32, 64),
    "stone-teal": ("hud-btn-teal", 32, 64),
    "stone-fire": ("hud-btn-fire", 32, 64),
    "stone-red": ("hud-btn-red", 32, 64),
    "tip": ("hud-tip", 60, 64),
    "tip-court": ("hud-tip-court", 60, 64),
}
# Frames of one shape, for each side.
WHOLE = ["core", "map", "purse", "clock", "crown"]
# Renders of the same picture in other sizes are brought to this one first.
SIZES = {"tip-court": (640, 400), "map-court": (420, 420), "purse-court": (600, 160)}
SIZES["clock-court"] = (480, 120)


def read(path, size=None):
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = "Non-Color"
    # As it is stored, not multiplied by how see-through it is.
    image.alpha_mode = "CHANNEL_PACKED"
    if size:
        image.scale(*size)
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
    for name, (source, corner, middle) in CORNERS.items():
        pixels = read(f"{renders}/{source}.png", SIZES.get(name))
        for _ in range(2):
            pixels = shorten(pixels, corner, middle).swapaxes(0, 1)
        write(pixels, f"{out}/{name}.png")
        print(name, pixels.shape)
    # The slab without its middle, to put around a picture.
    for side in ("", "-court"):
        pixels = read(f"{out}/slab{side}.png")
        rows, columns = np.indices(pixels.shape[:2])
        down = np.minimum(rows, pixels.shape[0] - 1 - rows)
        along = np.minimum(columns, pixels.shape[1] - 1 - columns)
        # Inside its inner edge, except for the stones in the corners.
        pixels[(np.minimum(down, along) >= 56) & (down + along > 143)] = 0
        write(pixels, f"{out}/rim{side}.png")
        print("rim" + side, pixels.shape)
    for name in [name + side for name in WHOLE for side in ("", "-court")]:
        pixels = read(f"{renders}/hud-{name}.png", SIZES.get(name))
        write(pixels, f"{out}/{name}.png")
        print(name, pixels.shape)
