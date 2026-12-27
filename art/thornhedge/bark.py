"""Ironbark: slabs of old bark that it wears like shutters. They stand off the body, so that its outline changes."""

import numpy as np

from kit import TAU, carve, noise, rng, smax, unit
from shapes import SIDES, around, at, groove, pick, rope


def slab(part, foot, way, out, long, wide, bend, thick=.034, taper=.85, jag=.07, hollow=0., voxel=.0076):
    """A piece of thick bark: it runs from `foot` along `way`, its outside looks `out`, and it bends around with a radius
    of `bend`. `wide` is half its width, and `hollow` curls its end outwards. After the Mossbound's."""
    way = unit(np.array(way, float))
    out = unit(np.array(out, float) - way * (np.array(out, float) @ way))
    m, foot = np.stack([np.cross(way, out), out, way]), np.array(foot, float)
    seed = rng.random(3) * 60

    def local(p):
        q = (p - foot) @ m.T
        y, z = q[..., 1] - hollow * np.clip(q[..., 2] / long, 0, 1.2) ** 2 * long, q[..., 2]
        return np.arctan2(q[..., 0], y + bend) * bend, np.hypot(q[..., 0], y + bend) - bend, z

    def ridges(u, z):
        """Broad plates with deep cracks between them, some of them broken across."""
        sway = .045 * (noise(np.stack([z, 0 * z, 0 * z], -1) + seed, 6) - .5)
        q = np.stack([u + sway, z * .30, 0 * u], -1) + seed
        deep = np.maximum(groove(q, 13, 3.4), .7 * groove(q + 11, 21, 5))
        cross = groove(np.stack([u * .5, z, 0 * u], -1) + seed + 9, 15, 7) * np.clip((noise(q + 5, 16) - .42) * 9, 0, 1)
        fine = groove(np.stack([u + sway, z * .16, 0 * u], -1) + seed + 3, 48, 2.6)
        return np.clip(1 - np.maximum(deep, cross * .8) - .30 * fine, 0, 1)

    def shape(p):
        u, h, z = local(p)
        line = lambda x, f: noise(np.stack([x, 0 * x, 0 * x], -1) + seed, f) - .5
        half = wide * (1 + (taper - 1) * np.clip(z / long, 0, 1)) * (1 + .16 * line(z + np.sign(u) * 3, 9) + .10 * line(z + np.sign(u) * 3, 38))
        ragged = jag * line(u, 24) + jag * .8 * line(u + 7, 58) + jag * .5 * line(u + 3, 120)  # Broken off across the grain, in splinters.
        ends = np.maximum(z - long - ragged * 1.4, -z + ragged * .7)
        top = h - thick * (.42 + .58 * ridges(u, z)) - .009 * (noise(np.stack([u, z * .45, 0 * u], -1) + seed, 34) - .5) - .005 * (noise(np.stack([u, z * .3, 0 * u], -1) + seed, 85) - .5)
        return smax(smax(np.maximum(top * .7, -h - .003), np.abs(u) - half, .003), ends * .8, .002)

    far = np.hypot(wide, long * .5) + abs(hollow) * long + .05
    middle = foot + way * long * .5 + out * hollow * long * .3
    carve(middle - far, middle + far, voxel, shape, part, k=lambda p: ridges(local(p)[0], local(p)[2]), flow=lambda p: np.stack(local(p), -1))
    return shape


def wall(part):
    """Three slabs upright behind the head, like the battlements of a wall."""
    for x, long, wide, lean in ((-.330, .76, .150, -.28), (.010, .95, .168, .03), (.350, .82, .155, .30)):
        slab(part, (x, -.450 + .5 * x * x, .400), (lean, -.12, 1), (x * 1.3, -1, -.10), long, wide, .42, thick=.044, taper=.80, jag=.12)


def shoulder(part, s):
    """Slabs over a shoulder, like the shingles of a roof: they reach far out and turn up at the end."""
    slab(part, (s * .600, .020, .560), (s * .62, .05, -.78), (s * .84, .10, .55), .440, .215, .26, taper=.80, hollow=.18, thick=.040, jag=.10)
    slab(part, (s * .250, -.030, .790), (s * .97, .04, -.16), (s * .18, .02, .98), .560, .225, .34, taper=.92, hollow=.14, thick=.042, jag=.10)
    slab(part, (s * .360, .200, .640), (s * .56, .50, -.62), (s * .30, .80, .50), .350, .115, .24, taper=.80, hollow=.12)


def breast(part):
    for x, z, long, wide in ((-.215, .440, .460, .105), (.210, .460, .480, .102), (.0, .400, .540, .120)):
        slab(part, (x, .378 - 1.0 * x * x + (.02 if x == 0 else 0), z), (-x * .25, -.10, -1), (x * 2.0, 1, .05), long, wide, .26, taper=.72, jag=.09)


def hip(part, s):
    slab(part, (s * .300, .100, .055), (s * .22, .10, -1), (s * 1, .42, .15), .370, .125, .20, taper=.80, hollow=.06)
    slab(part, (s * .250, -.170, .050), (s * .16, -.16, -1), (s * .7, -1, .15), .340, .115, .20, taper=.80, hollow=.06)


def forearm(part, cord):
    slab(part, (0, -.205, -.425), (0, -.08, 1), (0, -1, 0), .560, .140, .165, taper=1.10, jag=.09, hollow=.04)
    for z, r in ((-.330, .172), (-.150, .228)):
        rope(cord, around((0, -.022, z), (0, -.05, 1), (r, r * 1.02), 2.1, 70, .024), .0072, step=.010, frays=20)


def shin(part, cord):
    slab(part, (0, .150, -.360), (0, .06, 1), (0, 1, 0), .455, .118, .135, taper=1.12, jag=.08, hollow=.06)
    for z, r in ((-.285, .148), (-.095, .176)):
        rope(cord, around((0, .010, z), (0, .06, 1), (r, r * 1.04), 2.1, 70, .022), .0068, step=.010, frays=20)
