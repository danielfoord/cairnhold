"""What is larger on the game's Reedguard than on the high-detail one, so that it can be seen
from as far away as they are in the game: scales in rows that can be counted, and the pike's
heads. The materials are the same.
"""

import bpy
import numpy as np

import pike
import stuff
from bake import arrays
from kit import Part, unit
from pike import NECK
from scales import leaf, longer, read, scales
from shapes import lengths, outward

ROW, LONG = .080, .150  # How far one row of scales is below another, and how long they are.
COATS = {"BigScales": ("ScalesBase", 200, .012), "BigShoulderScales": ("ShoulderScalesBase", 150, .010),
         "BigArmScalesRight": ("ArmScalesBaseRight", 96, .008), "BigArmScalesLeft": ("ArmScalesBaseLeft", 96, .008)}

HEM, HEM_LONG, HEM_UP = 22, .150, .085  # The gold leaves along the hem: how many, how long, and how far above it they start.

# Where each blade starts, how long it is, and half its width along it.
PLAIN = (NECK + .025, .430, [(0, .0170), (.10, .0260), (.25, .0500), (.40, .0600), (.55, .0555), (.75, .0365), (.92, .0140), (1, .0003)])
RIVER = (NECK + .045, .700, [(0, .0200), (.07, .0320), (.18, .0760), (.29, .1040), (.38, .1080), (.50, .0960), (.66, .0680), (.82, .0400), (.93, .0180), (1, .0003)])
# River Steel's smaller leaves point up along the blade.
LEAF = (.330, [(0, .0120), (.12, .0170), (.38, .0250), (.65, .0210), (.86, .0105), (1, .0003)])


def leaf_line(side, u):
    """The middle of a small leaf, from its root to its tip."""
    u = np.asarray(u, float)
    x = np.interp(u, np.linspace(0, 1, 9), [.012, .062, .100, .124, .138, .147, .153, .158, .163])
    z = NECK + .020 + LEAF[0] * u ** 1.12
    return np.stack([side * x, 0 * u, z], -1)


def leaf_bend(side):
    at = np.linspace(0, 1, 120)
    c = leaf_line(side, at)
    way = unit(np.gradient(c, axis=0))
    across = np.stack([way[:, 2], 0 * at, -way[:, 0]], -1)

    def bend(v):
        u = v[..., 2]
        read = lambda a: np.stack([np.interp(u, at, a[:, i]) for i in range(3)], -1)
        return read(c) + read(across) * v[..., :1] + np.array([0, 1., 0]) * v[..., 1:2]

    return bend


def in_far_rows(ob, columns):
    """The points of a cloth that scales lie on, and which way is out."""
    p = arrays(ob.data)[0].astype(float).reshape(-1, columns, 3)
    out = outward(p, True, p.mean(1, keepdims=True))
    return p, unit(out * [1, 1, .4]) if ob.name == "ScalesBase" else out


class Hem:
    """The row of gold leaves along the hem of the coat."""

    def __init__(self, ob):
        self.p, self.out = in_far_rows(ob, 200)
        self.first = lengths(self.p)[1].mean(1)[-1] - HEM_UP  # How far down the coat they start.
        self.q = longer(self.p, HEM_LONG)
        self.n = np.concatenate([self.out, np.repeat(self.out[-1:], len(self.q) - len(self.p), 0)])
        x, y = lengths(self.q)
        self.fall = y.mean(1)
        girth = x[:, -1] + np.linalg.norm(self.q[:, 0] - self.q[:, -1], axis=1)
        self.wide = np.interp(self.first + .1, self.fall, girth) / HEM

    def point(self, turn, b, side, off):
        """A point of one: `turn` is where it hangs, from 0 to 1, `b` how far down it, and `side`
        how far across, from -1 to 1."""
        turn, b, side = np.broadcast_arrays(*(np.asarray(x, float) for x in (turn, b, side)))
        v = np.interp(self.first + b * HEM_LONG, self.fall, np.arange(len(self.fall)))
        u = (turn + side * leaf(b) * .565 / HEM) * 200
        return read(self.q, v, u, True) + unit(read(self.n, v, u, True)) * off


def make(high):
    """Adds them to the high-detail objects by name."""
    ivory = stuff.scale("ScaleBig", (.560, .490, .360), (.720, .650, .505), ROW / LONG, .30)
    made = [(Part(name), ivory) for name in COATS]
    for (part, _), (base, columns, lift) in zip(made, COATS.values()):
        p, out = in_far_rows(high[base], columns)
        scales(part, p, out, wide=.084, step=ROW, long=LONG, lift=lift, arch=.0085, thick=.0030, first=-.030 if part.name == "BigScales" else -.012, seed=len(part.name), across=21, down=31,
               rows=slice(0, -1) if part.name == "BigScales" else None)
    gold, hem = Part("BigHem"), Hem(high["ScalesBase"])
    scales(gold, hem.p, hem.out, wide=hem.wide, step=.1, long=HEM_LONG, lift=.0100, arch=.0090, thick=.0030, first=hem.first, seed=5, across=21, down=31)
    steel, river, brass = (bpy.data.materials[n] for n in ("Point", "RiverSteel", "Brass"))
    head, collar, big, leaves, socket = (Part("Big" + n) for n in ("PikeHead", "PikeCollar", "RiverHead", "RiverLeaves", "RiverCollar"))
    pike.collar(collar, NECK - .060, NECK + .050, .0215, .0125)
    pike.blade(head, *PLAIN, .0065, .0070, nicks=.6)
    pike.collar(socket, NECK - .070, NECK + .075, .0240, .0170)
    pike.blade(big, *RIVER, .0085, .0080, n=420, m=61)
    for s in (-1, 1):
        pike.blade(leaves, 0., 1., LEAF[1], .0055, .0035, leaf_bend(s), n=140, m=25)
    pike.in_place(head, collar, big, leaves, socket)
    made += [(gold, brass), (head, steel), (collar, brass), (big, river), (leaves, river), (socket, brass)]
    for part, material in made:
        high[part.name] = part.build(material)
        if "Scales" not in part.name:
            high[part.name].data.set_sharp_from_angle(angle=np.radians(40))
    return high
