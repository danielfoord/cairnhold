"""Derives the game's Antler Regent from the high-detail one, which stays as it is.

Run: blender -b HIGH.blend -P derive.py -- OUT.glb [WORK_FOLDER]

A work folder gets a .blend of the result, the shapes and the raw bakes. Those take
minutes, so while they are there they are used again: delete *.npz after changing the
high-detail model or the shapes.

The trunk, the mask, the hands and what the roots took are high-detail meshes, fused and
with fewer triangles. Roots, antlers, thorns and the lantern's cage are made anew from the
lines of the high-detail ones, and lichen and moss as blades where some of theirs grow. The
textures are baked from its materials, each shape only from what it was made of. The file
holds a near and a far mesh on one skeleton, with its animations: see rig.py.
"""

import os
import sys
import time
from itertools import islice

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import rig as rigging  # noqa: E402
from bake import apply, arrays, keep_pieces, object_of, output, saved, setup_cycles  # noqa: E402
from bones import TAU, ease, pieces  # noqa: E402
from kit import spline  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1 :]
OUT = args[0]
WORK = args[1] if len(args) > 1 else None
SIZE, FAR_SIZE = 2048, 512
GAP = 8.  # At least so many pixels between islands on the near textures.
scene = bpy.context.scene
begun = time.time()


def at(*p):
    return np.array(p, float)


# --- Where things are, as in build.py --------------------------------------

HEART, HEAD, LAMP = at(0, .05, 1.96), at(0, .20, 2.86), at(.56, .40, 2.62)
FIST, PALM = at(.55, .375, 1.745), at(-.72, .54, 2.03)
FACE = 1.74  # How much larger than a person's its mask is.
HUNG, TUFTS, ON_ANTLERS = 108, 78, 600  # Strands of the mantle, of lichen on each, and on antlers.
HEMS = 99  # Roots that it stands on. The last 15 are thick.
# The mantle at some heights: half its width and depth, and where its middle is.
MANTLE = spline(at((2.38, .15, .125, .00), (2.27, .31, .185, -.03), (1.85, .40, .26, -.05), (1.25, .47, .34, -.08),
                   (.62, .58, .45, -.12)), 60)[::-1]

# For each fused shape: what it is made of, the voxel size to fuse it with (0 keeps its
# pieces), the thinnest strand to keep, triangles near and far, how fine its texture is,
# and what else is baked onto it.
FUSED = {
    "Body": ("Trunk Core", .018, .0070, 2360, 380, 1., "Trunk Skirt Moss"),
    "Skull": ("Neck HeadRoots", .013, .0080, 640, 116, 1., "Neck HeadRoots Moss"),
    "Mask": ("Mask Filling", .0060, 0, 1180, 190, 2.1, "Mask MaskTrim HeadFire HeadRoots"),
    "ArmRight": ("ArmRight", .012, .0060, 360, 70, 1., "ArmRight Moss"),
    "ArmLeft": ("ArmLeft", .012, .0060, 400, 76, 1., "ArmLeft Moss"),
    "HandRight": ("ArmRight", .0065, .0040, 380, 50, 1.3, "ArmRight"),
    "HandLeft": ("ArmLeft", .0065, .0040, 640, 100, 1.3, "ArmLeft"),
    "Pole": ("Staff", .010, .0060, 320, 40, 1., "Staff Moss"),
    "Ribs": ("Bones", 0, 0, 430, 70, 1.4, "Bones"),
    "Heart": ("Heart", .013, 0, 150, 36, 1.5, "Heart"),
    "Flame": ("StaffFire", .013, 0, 130, 36, 1.4, "StaffFire"),
    "Skulls": ("Bones", .0085, 0, 450, 60, 1.4, "Bones Skirt"),
    "Tokens": ("StaffThings Bones", 0, 0, 230, 0, 1.3, "StaffThings Bones"),
    "Torque": ("Bronze", .0085, 0, 150, 30, 1.3, "Bronze"),
    "Brooches": ("Bronze", 0, 0, 80, 12, 1.4, "Bronze"),
    "Helmets": ("Iron", 0, 0, 270, 60, 1.2, "Iron Bronze Skirt Moss"),
    "Swords": ("Iron Bronze Dark", .0045, 0, 210, 40, 1.2, "Iron Bronze Dark"),
    "Shield": ("Wood Bronze", 0, 0, 170, 36, 1., "Wood Bronze Skirt Moss"),
    "Spears": ("Wood", 0, 0, 36, 0, .8, "Wood"),
}
# How often to smooth it. Every ridge would get a piece of the texture of its own.
SMOOTH = {"Body": 6, "Skull": 5, "ArmRight": 4, "ArmLeft": 4, "Pole": 2}
# The others: how fine their texture is, and what is baked onto them.
MADE = {
    "Hem": (.85, "Skirt Moss"), "Antlers": (1., "Antlers HeadRoots Moss"), "Cage": (1., "Staff Moss"),
    "Thorns": (.8, "Mantle Moss"), "Cloak": (.72, "Lichen Mantle Moss"), "Beard": (1.1, "Beard"),
    "Fringe": (.9, "Lichen Mantle Beard"), "Moss": (1.2, "Moss"),
}
NAMES = [*FUSED, *MADE]
BLADES = "Fringe", "Moss"  # Many are alike, so they share a few textures.
# How far from it the high-detail surface may be. Others have more.
REACH = {"Heart": .016, "Flame": .016, "Tokens": .006, "Ribs": .008, "Brooches": .010, "Torque": .012, "Swords": .008,
         "Antlers": .016, "Cage": .012, "Moss": .010, "Fringe": .022, "Thorns": .012, "HandRight": .012, "HandLeft": .010,
         "Skulls": .014, "Hem": .022, "Beard": .028, "Spears": .010, "Mask": .030, "Pole": .020}
# How many hang from the mantle, its lower edge, the arms and the antlers, near and far.
LICHEN = {"mantle": (176, 40), "edge": (46, 16), "arms": (44, 8), "antlers": (52, 14), "beard": (16, 3)}
MOSS = 330, 70
FIERY = "Body", "Mask", "Cage", "Heart", "Flame"  # The others have no glow.
TILES = {"Fringe": (30, 12), "Moss": (20, 8)}  # Blades with a texture of their own. The others borrow one.
high = {ob.name: ob for ob in scene.objects if ob.type == "MESH"}


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# --- Shapes ----------------------------------------------------------------
# A shape is points, triangles, and for each corner of those a place in metres on its own
# texture, or none.

def joined(some):
    """One of several."""
    some = [(*s, np.full((len(s[1]), 3, 2), np.nan)) if len(s) == 2 else s for s in some]
    starts = np.cumsum([0] + [len(s[0]) for s in some])
    return np.vstack([s[0] for s in some]), np.vstack([s[1] + n for s, n in zip(some, starts)]), np.vstack([s[2] for s in some])


def only(name, good):
    """The pieces of a high-detail mesh whose middle and number pass."""
    v, t = arrays(high[name].data)
    label = pieces(len(v), t)
    count = np.bincount(label)
    middle = np.stack([np.bincount(label, v[:, i]) / count for i in range(3)], 1)
    kept = np.broadcast_to(good(middle, np.arange(len(count))), len(count))
    used, t = np.unique(t[kept[label[t[:, 0]]]], return_inverse=True)
    return v[used], t.reshape(-1, 3)


def by(point, reach):
    return lambda p, n: np.linalg.norm(p - point, axis=1) < reach


HELMETS = at((-.04, .56, .20), (.47, .20, .24), (.06, -.53, .25))
SHIELD = at(.27, -.335, .60)
on_helmet = lambda p, n: (np.linalg.norm(p[:, None] - HELMETS, axis=2) < .13).any(1)
PARTS = {  # Which pieces of a high-detail mesh go into a shape, when not all do.
    ("Body", "Trunk"): lambda p, n: np.linalg.norm(p - HEART, axis=1) > .135,  # Not what holds the heart.
    ("ArmRight", "ArmRight"): lambda p, n: ~by(FIST, .085)(p, n), ("HandRight", "ArmRight"): by(FIST, .085),
    ("ArmLeft", "ArmLeft"): lambda p, n: ~by(PALM, .17)(p, n), ("HandLeft", "ArmLeft"): by(PALM, .17),
    ("Pole", "Staff"): lambda p, n: n < 4,
    ("Ribs", "Bones"): lambda p, n: n < 12, ("Tokens", "Bones"): lambda p, n: (n >= 12) & (n < 15),
    ("Skulls", "Bones"): lambda p, n: n >= 15,
    ("Torque", "Bronze"): by(at(0, .045, 2.375), .06), ("Brooches", "Bronze"): lambda p, n: (p[:, 1] > .10) & (p[:,
        2] > 2.2) & (np.abs(p[:, 0]) > .1),
    ("Helmets", "Iron"): on_helmet, ("Swords", "Iron"): lambda p, n: ~on_helmet(p, n),
    ("Swords", "Bronze"): lambda p, n: (p[:, 2] < 2) & ~on_helmet(p, n) & ~by(SHIELD, .10)(p, n),
    ("Shield", "Wood"): by(SHIELD, .08), ("Shield", "Bronze"): by(SHIELD, .10), ("Spears",
        "Wood"): lambda p, n: ~by(SHIELD, .08)(p, n),
}


def lathe(rows, sides=24):
    """A closed shape around an upright line, from (x, y, z, radius) rows."""
    x, y, z, r = np.array(rows, float).T[..., None]
    th = np.arange(sides) * TAU / sides
    ring = np.stack([x + np.sin(th) * r, y + np.cos(th) * r, z + 0 * th], -1)
    i, j = np.arange(len(rows) - 1)[:, None] * sides, np.arange(sides)
    k = (j + 1) % sides
    quads = np.stack([i + j, i + sides + j, i + sides + k, i + k], -1).reshape(-1, 4)
    n, last = len(rows) * sides, (len(rows) - 1) * sides
    v = np.vstack([ring.reshape(-1, 3), ring[0].mean(0), ring[-1].mean(0)])
    return v, np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], np.stack([j, k, 0 * j + n], 1),
                         np.stack([last + k, last + j, 0 * j + n + 1], 1)])


def core():
    """The roots that it stands on, down to where they part, and what is inside them."""
    some = [lathe([(0, -.05, .09, .40), (0, -.05, .14, .385), (0, -.03, .52, .265), (0, -.02, 1.02, .175),
        (0, -.02, 1.45, .115), (0, -.02, 1.72, .10)])]
    for n, (line, r) in enumerate(islice(strands("Skirt"), HEMS + 70)):
        inside = (line[:, 2] > .095) & (np.linalg.norm(line[:, :2] - [0, -.07], axis=1) < .50)
        if inside.sum() > 4:
            some.append(tube(line[inside], r[inside], 8, 24 if n < HEMS else 12, False)[:2])
    return joined(some)[:2]


def filling():
    """What makes the mask solid, so that it has no inside: its shape without a face."""
    ball = lambda c, size: (HEAD + (v * size + c) * FACE, t)
    th = np.linspace(0, np.pi, 24)
    v, t = lathe([(0, 0, -np.cos(a), np.sin(a) + 1e-4) for a in th], 40)
    return joined([ball((0, -.014, .022), (.087, .102, .124)), ball((0, .020, -.080), (.054, .070, .056))])[:2]


def fuse(name):
    sources, voxel, thinnest, budget = FUSED[name][:4]
    own = {"Core": core, "Filling": filling}
    some = []
    for source in sources.split():
        v, t = own[source]() if source in own else only(source, PARTS.get((name, source), lambda p, n: True))
        some.append(keep_pieces(v, t, lambda thick, area: thick >= thinnest) if thinnest else (v, t))
    v, t = joined(some)[:2]
    ob = object_of(name, v, t)
    if voxel:
        apply(ob, "REMESH", mode="VOXEL", voxel_size=voxel)
        if name in SMOOTH:
            apply(ob, "SMOOTH", factor=.5, iterations=SMOOTH[name])
        v, t = keep_pieces(*arrays(ob.data), lambda thick, area: area > (.4 if name == "Skulls" else .1) * area.max())
        bpy.data.objects.remove(ob)
        if name == "Mask":  # Its back is in the roots.
            t = t[v[t][..., 1].max(1) > HEAD[1] - .005]
            used, t = np.unique(t, return_inverse=True)
            v, t = v[used], t.reshape(-1, 3)
        ob = object_of(name, v, t)
    return fewer(ob, budget)


def fewer(ob, budget):
    apply(ob, "DECIMATE", ratio=min(1, budget / len(arrays(ob.data)[1])), use_collapse_triangulate=True)
    made = arrays(ob.data)
    bpy.data.objects.remove(ob)
    return made


def strands(name):
    """The line and the thickness of each strand, as it was made: in rings of points."""
    mesh = high[name].data
    v, t = arrays(mesh)
    label = pieces(len(v), t)
    first, count = np.unique(label, return_index=True, return_counts=True)[1:]
    corner = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", corner)
    begin = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get("loop_start", begin)
    face = begin[np.unique(label[corner[begin]], return_index=True)[1]]
    for start, n, sides in zip(first, count, corner[face + 3] - corner[face]):
        ring = v[start : start + n - 2].reshape(-1, sides, 3).astype(float)
        line = ring.mean(1)
        yield line, np.linalg.norm(ring - line[:, None], axis=2).mean(1)


def run(line):
    """How far along it each point is."""
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]


def along(line, *others, n):
    """The line and what goes with it, at n even steps, or at these shares of its length."""
    s = run(line)
    to = np.linspace(0, s[-1], n) if np.isscalar(n) else np.asarray(n) * s[-1]
    return [np.stack([np.interp(to, s, c) for c in np.atleast_2d(x.T)], 1) for x in (line, *others)]


def tube(line, r, sides, n, pointed=True):
    """A strand with few sides, as thick as the round one. It ends in a point or a cap."""
    line, r = along(line, r, n=n)
    n = len(line)
    way = unit(np.gradient(line, axis=0))
    a = unit(np.cross(way, np.eye(3)[np.argmin(np.abs(way.mean(0)))]))
    b = np.cross(way, a)
    th = np.arange(sides) * TAU / sides
    r = r * np.sqrt(TAU / (sides * np.sin(TAU / sides)))
    ring = line[:, None] + (a[:, None] * np.cos(th)[:, None] + b[:, None] * np.sin(th)[:, None]) * r[:, None]
    j = np.arange(sides)
    k = (j + 1) % sides
    last = n - 1 if pointed else n
    v = np.vstack([ring[:last].reshape(-1, 3), line[-1:], line[:1]])
    end, begin = last * sides, last * sides + 1
    s, wide = run(line), TAU * r.mean() / sides
    spot = lambda i, across: np.stack([np.broadcast_to(across * wide, j.shape), np.full(sides, s[i])], 1)
    t, uv = [], []
    for i in range(last - 1):
        t += [np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k], 1),
            np.stack([i * sides + j, (i + 1) * sides + k, (i + 1) * sides + j], 1)]
        uv += [np.stack([spot(i, j), spot(i, j + 1), spot(i + 1, j + 1)], 1),
            np.stack([spot(i, j), spot(i + 1, j + 1), spot(i + 1, j)], 1)]
    t.append(np.stack([(last - 1) * sides + j, (last - 1) * sides + k, np.full(sides, end)], 1))
    tip = spot(-1, j + .5) + [0, 0 if pointed else wide]
    uv.append(np.stack([spot(last - 1, j), spot(last - 1, j + 1), tip], 1))
    if not pointed:
        t.append(np.stack([k, j, np.full(sides, begin)], 1))
        uv.append(np.stack([spot(0, j + 1), spot(0, j), spot(0, j + .5) - [0, wide]], 1))
    return v, np.vstack(t), np.vstack(uv)


def hems(far):
    """The roots that it stands on, from inside the trunk to their tips. Also which way each
    goes, and for each point how far along its root it is."""
    every = []
    for n, (line, r) in enumerate(islice(strands("Skirt"), HEMS)):
        s = run(line)
        s /= s[-1]
        out = line[s > .72].mean(0) - [0, -.07, 0]
        every.append((n >= HEMS - 15, line, r, s, np.arctan2(out[0], out[1])))
    thin = sorted([one for one in every if not one[0]], key=lambda one: -one[2].max() * np.linalg.norm(one[1][-1][:2]))
    made, sector, share = [], [], []
    for thick, line, r, s, way in [one for one in every if one[0]] + thin[: 11 if far else 44]:
        low = np.interp(-.42 if thick else -.30, -line[:, 2], s)
        sides, steps = ((3, 5) if far else (6, 9)) if thick else (3, 4 if far else 7)
        # More of them where it bends to the ground.
        u = low + (1 - low) * np.linspace(0, 1, steps) ** .85
        made.append(tube(line, r * (1.25 if far and not thick else 1.), sides, u))
        rings = np.r_[np.repeat(u[:-1], sides), 1, u[0]]
        sector.append(np.full(len(rings), int(way % TAU / (TAU / 8))))
        share.append(rings)
    return joined(made), np.concatenate(sector), np.concatenate(share)


def antlers(far):
    big = sorted(strands("Antlers"), key=lambda one: -run(one[0])[-1])[:16]
    return joined([tube(*one, *((4, 9) if n < 2 else (3, 3)) if far else (7, 17) if n < 2 else (5, 5)) for n,
        one in enumerate(big)])


def thorns(far):
    return joined([tube(*one, 3, 2 if far else 4) for one in islice(strands("Mantle"), HUNG, HUNG + 26, 2 if far else 1)])


def cage(far):
    ribs = [one for one in islice(strands("Staff"), 4, 15, 2 if far else 1)]
    return joined([tube(line, r * (1.3 if far else 1.05), 3 if far else 4, 5 if far else 7) for line, r in ribs])


def mantle(z):
    """Half its width and depth at a height, and where its middle is."""
    return (np.interp(z, MANTLE[:, 0], MANTLE[:, i]) for i in (1, 2, 3))


def around(p):
    """The angle of a point around the mantle, how far out it is compared with that, and which way is out."""
    wide, deep, middle = mantle(p[..., 2])
    x, y = p[..., 0] / wide, (p[..., 1] - middle) / deep
    return np.arctan2(x, y) % TAU, np.hypot(x, y), unit(np.stack([x / wide, y / deep, 0 * x + .8], -1))


def cloak(far):
    """The mantle, as one sheet that ends where its strands do."""
    lines = [line for line, _ in islice(strands("Mantle"), HUNG)]
    turn = np.array([around(line[len(line) // 2 :])[0].mean() for line in lines])
    ends = np.array([line[-1, 2] for line in lines])
    columns, rows = (11, 5) if far else (27, 9)
    a = np.linspace(1.24, TAU - 1.24, columns)
    low = np.array([np.quantile(ends[np.argsort(np.abs(turn - x))[:7]], .35) for x in a]) - .06
    low += np.where(np.arange(columns) % 2, .09, -.07) + np.where(np.minimum(a, TAU - a) < 1.5, .10, 0)
    u = np.linspace(0, 1, rows)[:, None] ** .85
    z = 2.37 + (low - 2.37) * u
    wide, deep, middle = mantle(z)
    v = np.stack([np.sin(a) * wide, middle + np.cos(a) * deep, z], -1).reshape(-1, 3)
    i, j = np.arange(rows - 1)[:, None] * columns, np.arange(columns - 1)
    quads = np.stack([i + j, i + j + 1, i + columns + j + 1, i + columns + j], -1).reshape(-1, 4)
    flat = np.stack([(np.broadcast_to(a, z.shape) - np.pi) * .47, z], -1).reshape(-1, 2)  # Its own texture is the sheet laid flat.
    t = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    return v, t, flat[t]


def beard():
    """All of it as one thick piece."""
    x = np.linspace(-.115, .115, 7)
    top = HEAD + np.c_[x, .135 - 5 * x * x, -.205 + 3.2 * x * x]
    drop = .43 - 1.9 * np.abs(x)
    rows = [top + at(0, 0, .010), top + np.c_[0 * x, .026 - 32 * x**4, -drop * .30], top + np.c_[x * -.10,
        .016 + 0 * x, -drop * .68],
            top + np.c_[x * -.40, 0 * x, -drop + np.where(np.arange(7) % 2, .04, -.01)]]
    v = np.vstack(rows)
    i, j = np.arange(3)[:, None] * 7, np.arange(6)
    quads = np.stack([i + j, i + j + 1, i + 7 + j + 1, i + 7 + j], -1).reshape(-1, 4)
    t = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    flat = np.c_[np.tile(x * -1.4, 4), v[:, 2]]
    return v, t, flat[t]


# --- Blades of lichen and moss ----------------------------------------------

def evenly(points, count, first=0):
    """Numbers of points that lie apart from each other."""
    chosen = [first]
    far = np.linalg.norm(points - points[first], axis=1)
    while len(chosen) < min(count, len(points)):
        chosen.append(int(np.argmax(far)))
        far = np.minimum(far, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.array(chosen)


def tufts(name, start, stop, each):
    """Strands that hang from one point, as the line through their middle."""
    lines = [along(line, n=4)[0] for line, _ in islice(strands(name), start, stop)]
    made = []
    for i in range(0, len(lines), each):
        some = np.array(lines[i : i + each])
        made.append(np.vstack([some[:, 0].mean(0), some[:, 1].mean(0), some[:, 2].mean(0),
                               some[np.argmin(some[:, 3, 2]), 3] * .6 + some[:, 3].mean(0) * .4]))
    return np.array(made)


def ribbon(lines, out, wide):
    """Each line as a band of five triangles that ends in a point, and faces outwards."""
    side = unit(np.cross(unit(lines[:, 3] - lines[:, 0]), out))
    p = [lines[:, i] + s * side * (wide * w)[:, None] for i, w in ((0, .55), (1, 1.), (2, .8)) for s in (-1, 1)]
    return np.stack([*p, lines[:, 3]], 1)


STRIP = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 5], [2, 5, 4], [4, 5, 6]])
SPRIG = np.array([[0, 3, 2], [0, 2, 1]])


def fringe(far):
    """Lichen: points of each blade, which way it faces, and the name of what it hangs from."""
    rng = np.random.default_rng(5)
    per = HUNG * TUFTS
    lines = {"mantle": [], "edge": []}
    every = [along(line, n=4)[0] for line, _ in islice(strands("Lichen"), per)]
    for i in range(0, per, TUFTS):
        for k in range(0, TUFTS, 7):
            some = np.array(every[i + k : i + min(k + 7, TUFTS)] if k < 70 else every[i + 70 : i + TUFTS])
            lines["mantle" if k < 70 else "edge"].append(np.vstack([some[:, :3].mean(0), some[np.argmin(some[:, 3, 2]), 3]]))
            if k >= 70:
                break
    lines["antlers"] = tufts("Lichen", per, per + ON_ANTLERS, 10)
    lines["arms"] = tufts("Lichen", per + ON_ANTLERS, None, 8)
    lines["beard"] = tufts("Beard", 0, None, 22)
    made, faces, home = [], [], []
    for name, some in lines.items():
        some = np.array(some)
        count = LICHEN[name][far]
        length = some[:, 0, 2] - some[:, 3, 2]
        some = some[np.argsort(-length)][: max(count, int(len(some) * (.85 if name == "mantle" else .7)))]
        some = some[evenly(some[:, 0] * (1, 1, .8), count)]
        if name in ("mantle", "edge"):
            a = around(some)[0]
            lift = 1.055 + .055 * rng.random((len(some), 1)) + (0, .01, .02, .02)
            wide, deep, middle = mantle(some[..., 2])
            some = np.stack([np.sin(a) * wide * lift, middle + np.cos(a) * deep * lift, some[..., 2]], -1)
            some[:, 3, 2] -= .05
            out = around(some.mean(1))[2]
            ahead = ease((1.85 - np.abs(np.arctan2(some[:, 1, 0], some[:, 1, 1]))) / .45)[:, None]
            out = unit(out * (1 - .8 * ahead) + at(0, 1, 0) * ahead)  # Its front edges are seen from the front.
            w = rng.uniform(.026, .040, len(some)) * (1.9 if far else 1.)
        elif name == "beard":
            some[..., 1] += .022
            out = unit(some[:, 0] * (3, 0, 0) + at(0, 1, .2))
            w = np.full(len(some), .040 if far else .019)
        else:
            across = some.mean(1) - (HEAD if name == "antlers" else at(0, 0, 0))
            out = unit(across * (.35, 0, 0) + at(0, 1, 0) * rng.choice([-1, 1], len(some))[:,
                None] + rng.normal(size=(len(some), 3)) * .5)
            w = np.full(len(some), (.034 if far else .017) if name == "antlers" else (.05 if far else .026))
            some[:, 3, 2] -= .03
        made.append(ribbon(some, out, w))
        faces.append(out)
        home += [name] * len(some)
    return np.vstack(made), np.vstack(faces), np.array(home)


def sprigs(far):
    """Moss: some of the longest blades, larger. On shoulders, roots, head, arms and lantern."""
    v = arrays(high["Moss"].data)[0].reshape(-1, 8, 3).astype(float)
    foot, tip = v[:, :2].mean(1), v[:, 6:].mean(1)
    v, foot, tip = (x[np.linalg.norm(tip - foot, axis=1) > .026] for x in (v, foot, tip))
    x, _, z = foot.T
    zones = [((z > 2.18) & (z < 2.6), .30), (z < .22, .26), (np.linalg.norm(foot - HEAD, axis=1) < .34, .11),
             (np.linalg.norm(foot - LAMP - [0, 0, .1], axis=1) < .26,
                 .10), ((np.abs(x) > .36) & (z > 1.6) & (z < 2.15), .13), ((z > .3) & (z < 1.7), .10)]
    rng, some = np.random.default_rng(4), []
    for zone, share in zones:
        here = np.flatnonzero(zone)
        here = rng.permutation(here)[: 4000]
        count = int(MOSS[far] * share)
        middle = here[evenly(foot[here], max(count // (2 if far else 4), 1))]
        for i in middle:  # In clumps.
            close = here[np.argsort(np.linalg.norm(foot[here] - foot[i], axis=1))[: 24]]
            some += [i, *rng.permutation(close[1:])[: count // len(middle) - 1]]
    some = np.array(some)
    foot, tip = foot[some], tip[some]
    way = tip - foot
    long = np.linalg.norm(way, axis=1, keepdims=True)
    way = unit(way + at(0, 0, .3) * long) * np.clip(long * 1.75, .055, .10) * (1.7 if far else 1.)
    side = unit(np.cross(way, rng.normal(size=way.shape)))
    bend = np.cross(side, unit(way))
    wide = np.linalg.norm(way, axis=1, keepdims=True) * .17
    v = np.stack([foot - way * .14, foot + way * .30 + side * wide + bend * wide * .4, foot + way,
        foot + way * .30 - side * wide + bend * wide * .4], 1)
    return v, unit(way), np.full(len(v), "Moss")


def planted(moss, made):
    """What moss grew on may be simpler now. It moves to the nearest surface, or goes if there is none."""
    v, t, _ = joined([made[n] for n in made if n not in ("Beard", "Tokens", "Heart", "Flame")])
    tree = BVHTree.FromPolygons(v.tolist(), t.tolist())
    blades, out, home = moss
    foot = blades[:, 0] * .92 + blades[:, 2] * .08
    near_by = [tree.find_nearest(p) for p in foot]
    good = np.array([hit[3] is not None and hit[3] < .14 for hit in near_by])
    by = np.array([hit[0] if hit[0] else p for hit, p in zip(near_by, foot)]) - foot
    return (blades + by[:, None])[good], out[good], home[good]


def pooled(name, made, far):
    """For each blade, which one lends it a texture: one that is about as long and wide."""
    v, _, home = made
    long = np.linalg.norm(v[:, -1 if name == "Fringe" else 2] - v[:, 0], axis=1)
    order = np.lexsort((long, home))
    tile, lenders = np.empty(len(v), int), []
    for alike in np.array_split(order, TILES[name][far]):
        tile[alike] = len(lenders)
        lenders.append(alike[len(alike) // 2])
    return tile, np.array(lenders)


def flat(blades, tris):
    """Blades as one mesh, each with its own place on a texture."""
    n, k = blades.shape[:2]
    if k == 7:
        long = np.linalg.norm(blades[:, 6] - blades[:, 0], axis=1)
        wide = np.linalg.norm(blades[:, 3] - blades[:, 2], axis=1)
        own = np.array([[-.55, 0], [.55, 0], [-1, .33], [1, .33], [-.8, .67], [.8, .67], [0, 1]]) * (.5, 1)
    else:
        long = np.linalg.norm(blades[:, 2] - blades[:, 0], axis=1)
        wide = np.linalg.norm(blades[:, 3] - blades[:, 1], axis=1)
        own = np.array([[0, 0], [-.5, .4], [0, 1], [.5, .4]])
    uv = own * np.stack([wide, long], 1)[:, None]
    return blades.reshape(-1, 3), (np.arange(n)[:, None, None] * k + tris).reshape(-1, 3), uv[:, tris].reshape(-1, 3, 2)


# --- Meshes ----------------------------------------------------------------

def unwrap(v, t, own, tag, far):
    """A place in the texture for each corner."""
    ob = object_of("Unwrap", v, t)

    def edit(*steps):
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        for step in steps:
            step()
        bpy.ops.object.mode_set(mode="OBJECT")

    edit(lambda: bpy.ops.uv.smart_project(angle_limit=1.4, island_margin=0, area_weight=.3, scale_to_bounds=False))
    uv = np.empty(len(t) * 6, np.float32)
    layer = ob.data.uv_layers[0].uv
    layer.foreach_get("vector", uv)
    uv = uv.reshape(-1, 3, 2)
    known = ~np.isnan(own[:, 0, 0])
    uv[known] = own[known]
    layer.foreach_set("vector", uv.ravel())
    everything = lambda: bpy.ops.uv.select_all(action="SELECT")
    edit(everything, lambda: bpy.ops.uv.average_islands_scale())
    layer = ob.data.uv_layers[0].uv
    layer.foreach_get("vector", uv := uv.ravel())
    fine = np.array([FUSED[n][5] if n in FUSED else MADE[n][0] for n in NAMES])[tag[t[:, 0]]]
    layer.foreach_set("vector", (uv.reshape(-1, 6) * fine[:, None]).ravel())
    margin = (3 / FAR_SIZE if far else GAP / SIZE) * .56
    edit(everything, lambda: bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=margin,
        shape_method="CONCAVE"))
    ob.data.uv_layers[0].uv.foreach_get("vector", uv)
    bpy.data.objects.remove(ob)
    return uv.reshape(-1, 3, 2)


def shapes(far, near=None):
    """Points, triangles, a shape's number for each point, and texture places. Of the blades, only
    those that have a texture of their own are here. All of them come after that."""
    made = {}
    for name in FUSED:
        if not far:
            made[name] = fuse(name)
        elif FUSED[name][4]:
            mine = near["tag"] == NAMES.index(name)
            t = near["t"][mine[near["t"][:, 0]]]
            used, t = np.unique(t, return_inverse=True)
            made[name] = fewer(object_of(name, near["v"][used], t.reshape(-1, 3)), FUSED[name][4])
        if name in made:
            say("far" if far else "near", name, len(made[name][1]))
    made["Hem"], sector, share = hems(far)
    made["Antlers"], made["Cage"], made["Thorns"], made["Cloak"] = antlers(far), cage(far), thorns(far), cloak(far)
    if not far:
        made["Beard"] = beard()
    blades, out = {"Fringe": fringe(far), "Moss": planted(sprigs(far), made)}, {}
    for name, tris in (("Fringe", STRIP), ("Moss", SPRIG)):
        tile, lenders = pooled(name, blades[name], far)
        made[name] = flat(blades[name][0][lenders], tris)
        out |= {name + "_v": blades[name][0], name + "_out": blades[name][1], name + "_home": blades[name][2],
            name + "_tile": tile}
    for name in MADE:
        if name in made:
            count = len(made[name][1]) if name not in BLADES else len(blades[name][0]) * len(STRIP if name == "Fringe" else SPRIG)
            say("far" if far else "near", name, count)
    here = [n for n in NAMES if n in made]
    v, t, own = joined([made[n] for n in here])
    single = np.sort(np.unique(np.sort(t, 1), axis=0, return_index=True)[1])  # Some of what was made simpler is flat now.
    t, own = t[single], own[single]
    tag = np.concatenate([np.full(len(made[n][0]), NAMES.index(n)) for n in here])
    root = np.full((len(v), 2), -1.)  # Which way the root goes that a point is on, and how far along it that is.
    root[tag == NAMES.index("Hem")] = np.c_[sector, share]
    uv = unwrap(v, t, own, tag, far)
    size = np.abs(np.cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])).sum() / 2
    say(f"{size:.0%} of the texture is used")
    return {"v": v, "t": t, "tag": tag, "uv": uv, "root": root, **out}


def whole(name, s):
    """The mesh for the game, from the shapes. Also what each point belongs to."""
    lent = np.isin(s["tag"], [NAMES.index(n) for n in BLADES])
    own = ~lent[s["t"][:, 0]]
    used, t = np.unique(s["t"][own], return_inverse=True)
    v, t, uv = [s["v"][used]], [t.reshape(-1, 3)], [s["uv"][own]]
    part, root = [np.array(NAMES)[s["tag"][used]]], [s["root"][used]]
    face = [np.full((len(used), 3), np.nan)]
    for n, tris in (("Fringe", STRIP), ("Moss", SPRIG)):
        blades = s[n + "_v"]
        t.append((np.arange(len(blades))[:, None, None] * blades.shape[1] + tris).reshape(-1, 3) + sum(map(len, v)))
        lender = s["uv"][s["tag"][s["t"][:, 0]] == NAMES.index(n)].reshape(-1, len(tris), 3, 2)
        uv.append(lender[s[n + "_tile"]].reshape(-1, 3, 2))
        v.append(blades.reshape(-1, 3))
        part.append(np.char.add(n + " ", np.repeat(s[n + "_home"], blades.shape[1])))
        root.append(np.full((blades.shape[0] * blades.shape[1], 2), -1.))
        face.append(np.repeat(s[n + "_out"], blades.shape[1], 0))
    v, t, uv, face = np.vstack(v), np.vstack(t), np.concatenate(uv), np.vstack(face)
    v[:, 2] = np.maximum(v[:, 2], 0)  # The high-detail one has moss that grows into the ground.
    ob = object_of(name, v, t)
    ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv.astype(np.float32).ravel())
    ob.data.shade_smooth()
    # Blades are lit as part of what they grow on, not each by itself, which would look like noise.
    normal = np.empty(len(v) * 3, np.float32)
    ob.data.vertex_normals.foreach_get("vector", normal)
    normal = normal.reshape(-1, 3)
    blade = ~np.isnan(face[:, 0])
    normal[blade] = unit(normal[blade] * np.sign((normal[blade] * face[blade]).sum(1, keepdims=True) + 1e-6) * .45 + face[blade])
    ob.data.normals_split_custom_set_from_vertices(normal)
    say(name, f"{len(t):,} triangles, {len(v):,} points")
    return ob, np.concatenate([p.astype("U24") for p in part]), np.vstack(root)


# --- Textures --------------------------------------------------------------

def show(what):
    """Makes the high-detail materials glow with what is to be baked."""
    for ob in high.values():
        tree = ob.data.materials[0].node_tree
        shader = tree.nodes["Principled BSDF"]

        def feed(name, to):
            socket = shader.inputs[name]
            if socket.links:
                tree.links.new(socket.links[0].from_socket, to)
            elif to.type == "RGBA" or not hasattr(socket.default_value, "__len__"):
                to.default_value = socket.default_value

        glow = tree.nodes.new("ShaderNodeEmission")
        if what == "color":
            feed("Base Color", glow.inputs["Color"])
        elif what == "fire":
            # The trunk's core glows all the way down. Only show it around the heart.
            place, split = tree.nodes.new("ShaderNodeNewGeometry"), tree.nodes.new("ShaderNodeSeparateXYZ")
            above, times = tree.nodes.new("ShaderNodeMath"), tree.nodes.new("ShaderNodeMath")
            above.operation, above.inputs[1].default_value, times.operation = "GREATER_THAN", 1.5, "MULTIPLY"
            tree.links.new(place.outputs["Position"], split.inputs[0])
            tree.links.new(split.outputs["Z"], above.inputs[0])
            tree.links.new(above.outputs[0], times.inputs[1])
            feed("Emission Color", glow.inputs["Color"])
            feed("Emission Strength", times.inputs[0])
            tree.links.new(times.outputs[0], glow.inputs["Strength"])
        else:  # Roughness in red, metal in green, and in blue whether there is anything here.
            both = tree.nodes.new("ShaderNodeCombineColor")
            feed("Roughness", both.inputs["Red"])
            feed("Metallic", both.inputs["Green"])
            both.inputs["Blue"].default_value = 1
            tree.links.new(both.outputs[0], glow.inputs["Color"])
        tree.links.new(glow.outputs[0], output(tree))


def bake(low, sources, reach, kind):
    for ob in [*sources, low]:
        ob.hide_render = False
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [*sources, low]:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = low
    bpy.ops.object.bake(type=kind, use_clear=False, margin=0, use_selected_to_active=bool(sources),
                        cage_extrusion=reach, max_ray_distance=reach * 2.6, normal_space="TANGENT")
    for ob in sources:
        ob.hide_render = True


def images_of(m, looks, size):
    """The pictures that some steps bake onto a material. Each step is told to begin by `looks`."""
    target = m.node_tree.nodes.new("ShaderNodeTexImage")
    m.node_tree.nodes.active = target
    images = {}
    for look, work in looks.items():
        image = bpy.data.images.new(look, size, size, float_buffer=True, alpha=True)
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(np.zeros(size * size * 4, np.float32))
        target.image = image
        work()
        pixels = np.empty(size * size * 4, np.float32)
        image.pixels.foreach_get(pixels)
        images[look] = pixels.reshape(-1, 4)[:, :3]
        bpy.data.images.remove(image)
        say("baked", m.name, look)
    m.node_tree.nodes.remove(target)
    return images


def filled(pixels, known, size):
    """Spreads what is known over the rest, from near to far."""
    known = known.reshape(size, size, 1).astype(np.float32)
    levels = [(pixels.reshape(size, size, -1) * known, known)]
    while len(levels[-1][0]) > 1:
        half = len(levels[-1][0]) // 2
        color, weight = (x.reshape(half, 2, half, 2, -1).sum((1, 3)) for x in levels[-1])
        levels.append((color / np.maximum(weight, 1), np.minimum(weight, 1)))
    out = levels[-1][0]
    for color, weight in levels[-2::-1]:
        out = color + out.repeat(2, 0).repeat(2, 1) * (1 - weight)
    return out.reshape(size * size, -1)


def parts_of(s, m):
    """Each shape by itself, to bake onto."""
    parts = {}
    for i, name in enumerate(NAMES):
        mine = s["tag"][s["t"][:, 0]] == i
        if mine.any():
            used, t = np.unique(s["t"][mine], return_inverse=True)
            ob = parts[name] = object_of("Low" + name, s["v"][used], t.reshape(-1, 3))
            ob.data.uv_layers.new(name="UVMap").uv.foreach_set("vector", s["uv"][mine].ravel())
            ob.data.shade_smooth()
            ob.data.materials.append(m)
            ob.hide_render = True
    return parts


def burning(parts, m):
    """Bakes where the shapes that glow are, in white, and where the others are, in grey."""
    tree = m.node_tree
    glow = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(glow.outputs[0], output(tree))
    for name, low in parts.items():
        glow.inputs[0].default_value = (*[1 if name in FIERY else .5] * 3, 1)
        bake(low, [], 0, "EMIT")
        low.hide_render = True
    tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
    tree.nodes.remove(glow)


def completed(images, size):
    """Fills what rays missed and what is between the islands. Fire doesn't spread to what has none."""
    known, burns = images["extra"][:, 2] > .5, images.pop("burns")[:, 0]
    made = {look: filled(x, known if look != "open" else x.sum(1) > 0, size) for look, x in images.items()}
    made["fire"][(burns > .25) & (burns < .75)] = 0
    return made


def bake_near(m):
    for ob in high.values():
        ob.hide_render = True
        for n in ob.data.materials[0].node_tree.nodes:
            if n.type == "AMBIENT_OCCLUSION":
                n.only_local = True  # The low mesh isn't there to cast shade.
    parts = parts_of(near_shapes, m)

    def each(look):
        if look != "normal":
            show(look)
        for name, low in parts.items():
            sources = FUSED[name][6] if name in FUSED else MADE[name][1]
            bake(low, [high[n] for n in sources.split()], REACH.get(name, .035), "NORMAL" if look == "normal" else "EMIT")
            low.hide_render = True

    def shade():
        """How open each place is, among all the parts and half of the blades."""
        others = object_of("Others", *joined([flat(near_shapes[n + "_v"][::2], tris) for n,
            tris in (("Fringe", STRIP), ("Moss", SPRIG))])[:2])
        tree = m.node_tree
        glow, open_ = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeAmbientOcclusion")
        open_.samples, least = 24, tree.nodes.new("ShaderNodeMapRange")
        tree.links.new(open_.outputs["AO"], least.inputs["Value"])
        tree.links.new(least.outputs[0], glow.inputs[0])
        tree.links.new(glow.outputs[0], output(tree))
        for low in parts.values():
            low.hide_render = False
        for name, low in parts.items():  # Less shade for what is thin: light comes through that.
            thin = name in ("Cloak", "Beard", *BLADES)
            open_.inputs["Distance"].default_value, least.inputs["To Min"].default_value = (.10, .55) if thin else (.45, 0)
            bake(low, [], 0, "EMIT")
        tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
        tree.nodes.remove(glow), tree.nodes.remove(open_), tree.nodes.remove(least)
        bpy.data.objects.remove(others)

    images = images_of(m, {look: lambda look=look: each(look) for look in ("normal", "color", "extra", "fire")}
                       | {"open": shade, "burns": lambda: burning(parts, m)}, SIZE)
    for low in parts.values():
        bpy.data.objects.remove(low)
    images["normal"] = images["normal"] * 2 - 1
    return completed(images, SIZE)


def bake_far(m):
    """The far one takes its look from the near one, which is much quicker."""
    parts, tree = parts_of(far_shapes, m), near_look.node_tree
    glow, picture = tree.nodes.new("ShaderNodeEmission"), tree.nodes.new("ShaderNodeTexImage")
    tree.links.new(picture.outputs[0], glow.inputs[0])

    def each(look):
        picture.image = bpy.data.images.new("Near", SIZE, SIZE, float_buffer=True)
        picture.image.colorspace_settings.name = "Non-Color"
        picture.image.pixels.foreach_set(np.c_[near_images[look], np.ones(SIZE * SIZE)].astype(np.float32).ravel())
        tree.links.new(glow.outputs[0], output(tree))
        for low in parts.values():
            bake(low, [near], .07, "EMIT")
            low.hide_render = True

    images = images_of(m, {look: lambda look=look: each(look) for look in ("color", "extra", "fire", "open")}
                       | {"burns": lambda: burning(parts, m)}, FAR_SIZE)
    tree.links.new(tree.nodes["Principled BSDF"].outputs[0], output(tree))
    tree.nodes.remove(glow), tree.nodes.remove(picture)
    for low in parts.values():
        bpy.data.objects.remove(low)
    return completed(images, FAR_SIZE)


def cached(name, make):
    kept = os.path.join(WORK, name + ".npz") if WORK else None
    if kept and os.path.exists(kept):
        return dict(np.load(kept))
    made = make()
    if kept:
        np.savez_compressed(kept, **made)
    return made


def material_of(name):
    m = bpy.data.materials.new("Regent" + name)
    m.use_nodes = True
    return m


def finish(m, images, size):
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    metal = np.clip(images["extra"][:, 1], 0, 1)
    rough = np.zeros((size * size, 3))
    # Flat blades would flash as one, but metal may. glTF keeps roughness in green and metal in blue.
    rough[:, 1] = np.clip(images["extra"][:, 0] + (1 - metal) * .3 * (1 - images["extra"][:, 0]), 0, 1)
    rough[:, 2] = metal
    # Daylight washes bark out to grey. Darken what is dark, and leave lichen, bone and bronze bright.
    color = np.clip(images["color"], 0, 1)
    light = color @ [.21, .72, .07]
    # Lichen is the only thing that is pale green. Light gets into its strands, but not into flat blades.
    lichen = ease((color[:, 1] / np.maximum(color[:, 0], 1e-3) - .86) / .20) * ease((light - .04) / .06) * (1 - metal)
    lichen = lichen.reshape(size, size)
    for far in 1, 2, 4, 8:  # By patch, not by strand.
        lichen = sum(np.roll(lichen, by, axis) for by in (-far, 0, far) for axis in (0, 1)) / 6
    lichen = lichen.reshape(-1, 1)
    color = np.maximum(light[:, None] + (color - light[:, None]) * (1.25 - .40 * lichen), 0) * (1 + .42 * lichen)
    color *= (.62 + .43 * ease((light - .04) / .10))[:, None]
    color *= .42 + .58 * images["open"][:, :1]  # Shade between its parts, which the game doesn't have.

    def texture(name, pixels, srgb, half=False):
        n = tree.nodes.new("ShaderNodeTexImage")
        if half:  # Roughness doesn't need the detail.
            pixels = pixels.reshape(size // 2, 2, size // 2, 2, -1).mean((1, 3))
            pixels = pixels.reshape(-1, pixels.shape[-1])
        n.image = saved(f"{m.name}_{name}", pixels, srgb, size // 2 if half else size)
        return n.outputs[0]

    tree.links.new(texture("color", color, True), shader.inputs["Base Color"])
    # Its heart is over ten times as bright as white. Keep the hue, and that cracks around it are dimmer.
    peak = np.maximum(images["fire"].max(1, keepdims=True), 1e-6)
    fire = np.clip(images["fire"], 0, None) / peak * (1 - np.exp(-peak / 4))
    lit = fire.max(1) > .4
    say(m.name, f"fire: {lit.mean():.1%} of the texture is bright, and is {np.round(fire[lit].mean(0), 2)} there")
    tree.links.new(texture("fire", fire, True), shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 3
    tree.nodes.active = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture("rough", rough, False, True), split.inputs[0])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])
    if "normal" not in images:
        return
    bend = tree.nodes.new("ShaderNodeNormalMap")
    normal = images["normal"].copy()
    normal[normal[:, 2] < 0] *= -1  # Blades of moss were seen from behind.
    normal[:, 2] = np.maximum(normal[:, 2], .3)
    tree.links.new(texture("normal", unit(normal) * .5 + .5, False), bend.inputs["Color"])
    tree.links.new(bend.outputs[0], shader.inputs["Normal"])


setup_cycles()
# A graphics card would need new shaders for each of a hundred bakes. Those take longer than the
# bakes, and stay in a cache on the disk, some 100 MB each time.
scene.cycles.device = "CPU"
near_shapes = cached("shapesNear", lambda: shapes(0))
far_shapes = cached("shapesFar", lambda: shapes(1, near_shapes))
near_look, far_look = material_of("Near"), material_of("Far")
near_images = cached("bakesNear", lambda: bake_near(near_look))
for ob in high.values():
    bpy.data.meshes.remove(ob.data)  # From memory only: this file is never saved.
near, *near_parts = whole("Near", near_shapes)
far, *far_parts = whole("Far", far_shapes)
near.data.materials.append(near_look), far.data.materials.append(far_look)
far.hide_render = True
far_images = cached("bakesFar", lambda: bake_far(far_look))
finish(near_look, near_images, SIZE)
finish(far_look, far_images, FAR_SIZE)
rig = rigging.make_rig()
for low, parts in (near, near_parts), (far, far_parts):
    rigging.attach(rig, low, *parts)
    low.hide_render = False
bpy.ops.object.select_all(action="DESELECT")
for ob in rig, near, far:
    ob.select_set(True)
rigging.animate(rig)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True,
                          export_tangents=False, export_image_format="JPEG", export_image_quality=88,
                          export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True)
say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
if WORK:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "derived.blend"), copy=True)
