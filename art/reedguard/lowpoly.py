"""The shapes of the game's Reedguard, near and far, read off the high-detail one.

Each is a grid of points, or a few, with rows from its top and columns round it. The far one
takes fewer points of the same grids, and both have the same place in the texture. How that is
done is the Bridgeward's `lowpoly.py`, and so are `Shapes` and the tools after it.
"""

import openvdb
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import bigger
import brim
import fordplate
import gear
import leafshield
import pike
import stance as S
from bake import arrays
from kit import TAU, settle, slope, spline, unit
from shapes import ramp, table
from stance import at

UP = at(0, 0, 1)
SIDES = S.SIDES
LOOKS = {"Badge": "A", "Band": "B", "Patch": "D", "Rush": "C"}  # By what is on their helmet or their eye.

# Places in the texture: how wide and how high they are, in pixels of the near one.
ISLANDS = {
    "ShieldFace1": (290, 690), "ShieldFace2": (290, 690), "ShieldBack": (150, 360), "ShieldGrip": (120, 60), "ShieldStrapCape": (30, 480), "ShieldStrapPlate": (30, 480),
    "Skirt1": (520, 340), "Skirt2": (520, 340), "Gore": (40, 160), "Scales": (800, 400), "Hem": (80, 110), "ShoulderScales": (760, 170), "ArmScalesRight": (290, 150), "ArmScalesLeft": (290, 150),
    "SleeveRight": (270, 230), "SleeveLeft": (270, 230), "BracerRight": (200, 110), "BracerLeft": (200, 110), "Cape": (700, 320), "CapeCollar": (380, 60), "Pin": (64, 64), "CapeCord": (110, 14),
    "Collar": (330, 70), "Belt": (740, 40), "BeltTail": (40, 130), "Pouch": (180, 90), "WaderRight": (190, 230), "WaderLeft": (190, 230), "BootRight": (270, 340), "BootLeft": (270, 340),
    **{"Head" + x: (350, 210) for x in "ABCD"}, **{"HandRight" + x: (150, 110) for x in "ABCD"}, **{"HandLeft" + x: (130, 100) for x in "ABCD"},
    "Helmet": (460, 190), "Finial": (50, 60), "Brim": (620, 150), "BrimUnder": (300, 40), **{"Band" + x: (460, 32) for x in "ABD"}, "Badge": (110, 100), "ClothEnd": (40, 190), "Sprig": (40, 220),
    "SprigLeaf": (30, 160), "BrimPatch": (60, 60), "Pole": (44, 1500), "PikeHead": (90, 420), "PikeCollar": (90, 70), "RiverHead": (150, 600), "RiverLeaf": (44, 300), "RiverCollar": (100, 100),
    "Knife": (60, 170), "KnifeHandle": (60, 110), "Lead": (130, 80), "LeadEnd": (30, 200), "Pipes": (150, 150), "Gourd": (170, 120),
    "Cuirass": (690, 280), **{f"Leaf{s}{i}": (190, 90) for s in SIDES.values() for i in range(3)}, **{f"ThighPlate{i}": (110, 240) for i in range(4)}, "PlateStrap": (36, 200),
}

# The high-detail objects that each shape is baked from, and how far around it they may be.
SOURCES = {
    "Skirt": ("Skirt SkirtPatch SkirtThread", .016), "Scales": ("BigScales ScalesBase", .030), "Hem": ("BigHem BigScales ScalesBase Skirt", .020), "ShoulderScales": ("BigShoulderScales ShoulderScalesBase", .026),
    "Cape": ("Cape CapePatch CapeThread", .026), "CapeCollar": ("CapeCollar", .012), "Pin": ("CapePins", .012), "CapeCord": ("CapeCord", .012), "Collar": ("Collar CollarLace", .010),
    "Belt": ("Belt BeltBrass BigScales", .012), "BeltTail": ("Belt BeltBrass", .010), "Pouch": ("Pouch BeltBrass", .012),
    "Helmet": ("Helmet HelmetBrass", .010), "Finial": ("HelmetBrass", .008), "BrimPatch": ("HelmetPatch HelmetBrim", .010), "Brim": ("HelmetBrim HelmetBrass", .012), "BrimUnder": ("HelmetUnder", .014),
    "BandA": ("HelmetBandA", .010), "BandB": ("HelmetCloth", .014), "BandD": ("HelmetCord", .012), "Badge": ("HelmetBadge HelmetBadgeDark HelmetBandA Helmet", .012),
    "ClothEnd": ("HelmetCloth", .014), "SprigLeaf": ("SprigLeaf", .014), "Sprig": ("SprigHead SprigStem", .010),
    "Pole": ("Pole PoleIron PoleBrass PoleWinding PoleGrip PoleCord", .016), "PikeHead": ("BigPikeHead", .010), "PikeCollar": ("BigPikeCollar BigPikeHead Pole", .010),
    "RiverHead": ("BigRiverHead", .012), "RiverLeaf": ("BigRiverLeaves", .012), "RiverCollar": ("BigRiverCollar BigRiverHead Pole", .012),
    "ShieldBack": ("ShieldBack ShieldBrass ShieldIron ShieldPad", .022), "ShieldGrip": ("ShieldLeather ShieldLoop ShieldIron", .014), "ShieldLoop": ("ShieldLeather ShieldLoop ShieldIron", .014),
    "ShieldStrapCape": ("ShieldStrapCape ShieldStrapBrassCape", .010), "ShieldStrapPlate": ("ShieldStrapPlate ShieldStrapBrassPlate", .010),
    "KnifeHandle": ("ReedKnifeHandle ReedKnifeLoop ReedKnifeBrass Belt", .012), "Knife": ("ReedKnife", .008), "LeadEnd": ("LeadLine LeadRags LeadWeight", .012), "Lead": ("LeadLine", .014),
    "Pipes": ("Pipes PipesCord", .012), "Gourd": ("Gourd GourdCork GourdNet", .012),
    "Cuirass": ("Breastplate BreastplateTrim BreastplateStraps", .012), "PlateStrap": ("BreastplateStraps BreastplateTrim", .010),
    "ThighPlate0": ("ThighPlateRight ThighPlateTrimRight ThighPlateStrapsRight", .012), "ThighPlate2": ("ThighPlateLeft ThighPlateTrimLeft ThighPlateStrapsLeft", .012),
    **{"Head" + x: (f"Head{x} Hair{x} Eyes{x} ChinStrap" + (" EyePatch" if x == "D" else ""), .011) for x in "ABCD"},
    **{f"Shield{x}": (f"ShieldFace{x} ShieldBrass", .014) for x in "ABCD"},
    **{f"Hand{s}{x}": (f"Hand{s}{x}", .010) for x in "ABCD" for s in SIDES.values()},
}
SOURCES |= {"ThighPlate1": SOURCES["ThighPlate0"], "ThighPlate3": SOURCES["ThighPlate2"]}
for _s in SIDES.values():
    SOURCES |= {"ArmScales" + _s: (f"BigArmScales{_s} ArmScalesBase{_s}", .026), "Sleeve" + _s: ("Sleeve" + _s, .014), "Bracer" + _s: (f"Bracer{_s} BracerLace{_s} BracerBrass{_s} Sleeve{_s}", .010),
                "Wader" + _s: (f"Wader{_s} Garter{_s} GarterBuckle{_s}", .014), "Boot" + _s: (f"Foot{_s} Sole{_s} FootStrap{_s} FootBuckle{_s} Winding{_s} WindingCord{_s}", .014),
                "Leaf" + _s: (f"ShoulderPlate{_s} ShoulderPlateTrim{_s}", .012)}

# Corners that are sharper than this stay sharp: the cosine between two sides.
HARD = {"PikeHead": .93, "RiverHead": .93, "RiverLeaf": .80, "Pouch": .55, "Belt": .5, "Boot": .30, "ShieldStrap": -.5, "Shield": .60, "Cuirass": .3, "Pipes": .5, "Hem": .97, "Brim": .55, "Badge": .7}


class Shapes:
    """Triangles by the name of their shape: three corners each, and where they are in the texture."""

    def __init__(self, high, far):
        self.high, self.far, self.made, self.trees = high, far, {}, {}

    def add(self, name, p, middle, island=None, u=None, v=None, bake=True):
        """A grid of points. `middle` is on its inner side. `u` and `v` go from 0 to 1."""
        p = np.asarray(p, float)
        rows, columns = p.shape[:2]
        u = np.linspace(0, 1, columns) if u is None else np.asarray(u, float)
        v = np.linspace(0, 1, rows) if v is None else np.asarray(v, float)
        u, v = np.broadcast_to(u, (rows, columns)), np.broadcast_to(v[:, None] if v.ndim == 1 else v, (rows, columns))
        q = np.dstack([p, u, v])
        a, b, c, d = q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]
        long = lambda x, y: np.linalg.norm((x - y)[..., :3], axis=-1)
        one = (long(a, c) <= long(b, d) + 1e-6)[..., None, None]
        first = np.where(one, np.stack([a, b, c], 2), np.stack([a, b, d], 2))
        second = np.where(one, np.stack([a, c, d], 2), np.stack([b, c, d], 2))
        t = np.stack([first, second], 2).reshape(-1, 3, 5)
        normal = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3])
        size = np.linalg.norm(normal, axis=1)
        middle = np.broadcast_to(middle, p.shape) if np.ndim(middle) == 1 else middle
        inner = middle[:-1, :-1].repeat(2, 1).reshape(-1, 3)
        if np.einsum("ij,ij->", normal, t[:, :, :3].mean(1) - inner) < 0:
            t = t[:, ::-1]
        t = t[size > 2e-8]
        self.made.setdefault(name, []).append((t, island or name, bake))

    # --- Reading the high-detail model ---

    def points(self, names):
        return np.vstack([arrays(self.high[n].data)[0] for n in names.split()])

    def cloth(self, name, rows, columns, first=0):
        """The outside of a cloth. It was made from a grid, and begins with it."""
        v = arrays(self.high[name].data)[0].astype(float)
        return v[first : first + rows * columns].reshape(rows, columns, 3)

    def tree(self, names, voxel=0., grow=0.):
        """To find where a line meets objects. With a `voxel` size they are fused first, so that hairs close up."""
        key = (names, voxel)
        if key not in self.trees:
            some, count = [arrays(self.high[n].data) for n in names.split()], 0
            vs, ts = [], []
            for v, t in some:
                vs.append(v), ts.append(t + count)
                count += len(v)
            v, t = np.vstack(vs), np.vstack(ts)
            if voxel:
                grid = openvdb.FloatGrid.createLevelSetFromPolygons((v / voxel).astype(np.float32), triangles=t.astype(np.uint32),
                                                                    transform=openvdb.createLinearTransform(1.), halfWidth=grow / voxel + 2)
                v, t = grid.convertToQuads(grow / voxel)
                v = v * voxel
            self.trees[key] = BVHTree.FromPolygons(v.tolist(), t.tolist())
        return self.trees[key]

    def seen(self, tree, middle, way, far=.30):
        """How far out the surface is, for lines that come from outside to points."""
        middle, way = np.broadcast_arrays(middle, way)
        shape = way.shape[:-1]
        r = np.full(shape, np.nan)
        for i in np.ndindex(shape):
            hit = tree.ray_cast(Vector(middle[i] + way[i] * far), Vector(-way[i]), far)
            if hit[0] is not None:
                r[i] = far - hit[3]
        return r


# --- Picking points ----------------------------------------------------------

def pick(grid, rows, columns, closed, wide=(0, 0)):
    """Points of a fine grid at shares of its height and of the way round it. Each is the mean of
    those around it, so that it doesn't matter if it's on a fold or beside it. A closed grid
    gets its first column again at the end."""
    r, c = grid.shape[:2]
    out = np.empty((len(rows), len(columns), 3))
    for i, y in enumerate(rows):
        for j, x in enumerate(columns):
            m = int(round(y * (r - 1)))
            n = int(round(x * (c if closed else c - 1)))
            a = 0 if y in (0, 1) else wide[0]
            b = 0 if not closed and x in (0, 1) else wide[1]
            across = np.arange(n - b, n + b + 1)
            across = across % c if closed else np.clip(across, 0, c - 1)
            out[i, j] = grid[max(m - a, 0) : m + a + 1][:, across].mean((0, 1))
    return out


def over(p, inside, under, room, times=40):
    """Moves the points of a cloth out until it lies over other shapes everywhere, with some room."""
    q = np.vstack(under)[..., :3]
    q = np.vstack([q.mean(1), *(q[:, i] for i in range(3)), *((q[:, i] + q[:, i - 1]) / 2 for i in range(3))])
    p, n = p.copy(), np.arange(p[..., 0].size).reshape(p.shape[:2])
    a, b, c, d = (x.ravel() for x in (n[:-1, :-1], n[:-1, 1:], n[1:, 1:], n[1:, :-1]))
    t = np.vstack([np.stack(x, 1) for x in ((a, b, c), (a, c, d), (a, b, d), (b, c, d))])
    out = unit((p - inside).reshape(-1, 3))
    for _ in range(times):
        x, y, z = p.reshape(-1, 3)[t].transpose(1, 0, 2)
        way = unit(np.cross(y - x, z - x))
        way = way * np.sign((way * out[t[:, 0]]).sum(1))[:, None]
        off = np.einsum("pti,ti->pt", q[:, None] - x, way)
        foot = q[:, None] - off[..., None] * way
        share = [np.einsum("pti,ti->pt", np.cross(k - j, foot - j), way) for j, k in ((y, z), (z, x), (x, y))]
        size = sum(share)
        share = [k / np.where(size, size, 1) for k in share]
        over_it = (np.min(share, 0) >= 0) & (off > -room) & (off < .05)
        if not over_it.any():
            break
        more = np.zeros(p[..., 0].size)
        for k in range(3):
            np.maximum.at(more, np.broadcast_to(t[:, k], off.shape)[over_it], ((off + room) * share[k])[over_it])
        p += (out * more[:, None] * .7).reshape(p.shape)
    return p


def swell(p, much=1.):
    """A round thing with few sides looks thin: makes it a little wider. For closed grids."""
    n = p.shape[1] - 1
    c = p[:, :-1].mean(1, keepdims=True)
    return c + (p - c) * (1 + (1 - np.cos(np.pi / n)) * .6 * much)


def axis_of(p):
    return np.broadcast_to(p[:, :-1].mean(1, keepdims=True), p.shape)


def tube(line, radii, sides, first, squash=1.):
    """Rings along a line. `first` is where their first point lies."""
    line = np.asarray(line, float)
    way = unit(np.gradient(line, axis=0))
    x = np.broadcast_to(first, line.shape)
    x = unit(x - way * (x * way).sum(1, keepdims=True))
    y = np.cross(way, x) * squash
    a = np.linspace(0, TAU, sides + 1)
    r = np.asarray(radii, float)[:, None, None]
    return line[:, None] + (x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None]) * r


def level(shape, middle, way, out, far=.05, steps=24):
    """Where lines from the middle leave a shape."""
    p = middle + way * far
    for _ in range(steps):
        p = p + way * ((out - shape(p)) * .8)[..., None]
    return p


# --- The skirt, the coat and the belt ----------------------------------------

SLIT = .22  # Where the slits in the skirt begin.


def skirt(s):
    """Two halves, and a pleat behind each slit, so that nobody sees in between them."""
    rows = [0, .45, .82, 1] if s.far else [0, SLIT, .45, .68, .87, 1]
    columns = [0, .07, .28, .5, .72, .93, 1] if s.far else [0, .06, *np.linspace(.15, .85, 9), .94, 1]
    u = [0, .045, .28, .5, .72, .955, 1] if s.far else columns
    halves = [pick(s.cloth("Skirt", 123, 239, i * 2 * 123 * 239), rows, columns, False, (5, 9)) for i in (0, 1)]
    middle = lambda p: np.broadcast_to(at(*S.WAIST, 0), p.shape) * [1, 1, 0] + p * [0, 0, 1]
    for h in halves:
        h += unit(h - middle(h)) * (np.array([0, .010, .014, .014])[:, None, None] if s.far else .0015)  # A few flat sides lie further in than round cloth.
    joined = slice(None) if s.far else slice(0, 2)
    for (a, i), (b, j) in (((halves[0], -1), (halves[1], 0)), ((halves[1], -1), (halves[0], 0))):
        a[joined, i] = b[joined, j] = (a[joined, i] + b[joined, j]) / 2
    for i, h in enumerate(halves):
        s.add("Skirt", h, middle(h), f"Skirt{i + 1}", u, rows)
    if s.far:
        return
    for a, b in ((halves[0][:, -1], halves[1][:, 0]), (halves[1][:, -1], halves[0][:, 0])):
        inside = (a + b) / 2
        way = unit((inside - at(*S.WAIST, 0)) * [1, 1, 0])
        inside = inside - way * np.array([0, 0, .016, .026, .032, .034])[:, None]
        inside[-1, 2] += .008
        p = np.stack([a, inside, b], 1)[1:]
        s.add("Gore", p, p - way[1:, None] * .5, bake=False)


def coat(s):
    """The scales, whose seam is behind, and the gold leaves along the hem, which stand apart."""
    grid = s.cloth("ScalesBase", 73, 200)
    rows, n = ([.20, .44, .66, 1], 10) if s.far else ([.14, .30, .45, .56, .655, .80, 1], 18)
    columns = np.linspace(0, 1, n + 1)
    p = pick(grid, rows, columns + .5, True, (1, 3))
    p = swell(p + unit(p - axis_of(p)) * (.0125 if s.far else .0105))
    p[0] += unit((axis_of(p)[0] - p[0]) * [1, 1, 0]) * .020  # So that it doesn't come through the shoulders when they move.
    s.add("Scales", p, axis_of(p), v=rows, u=columns)
    hem = bigger.Hem(s.high["ScalesBase"])
    n = bigger.HEM
    for k in range(0, n, 2 if s.far else 1):
        turn, wide, b = (k + .5 * s.far) / n, 1.9 if s.far else 1.04, .30 if s.far else .42
        rows = [(b, wide), (1, 0)] if s.far else [(b, wide), (.72, 1.04), (1, 0)]
        q = np.array([hem.point(turn, down, np.array([-1, 1]) * w, .0215) for down, w in rows])
        half = np.array([[.5], [0]] if s.far else [[.5 * w / 1.04 * bigger.leaf(np.float64(down))] for down, w in rows])
        s.add("Hem", q, q - unit((q - at(*S.WAIST, 0)) * [1, 1, 0]) * .5, u=.5 + half * [-1, 1], v=[(down - b) / (1 - b) for down, _ in rows], bake=k == 0)


def mantle(s):
    grid = s.cloth("ShoulderScalesBase", 44, 150)
    rows, n = ([.04, .55, 1], 9) if s.far else ([.04, .36, .70, 1], 16)
    columns = np.linspace(0, 1, n + 1)
    p = pick(grid, rows, columns + .75, True, (1, 3))
    inside = np.broadcast_to(at(0, -.015, 1.30), p.shape)
    s.add("ShoulderScales", p + unit(p - inside) * .0100, inside, v=rows, u=columns)


def guard(side):
    """The outside of a bracer, without what is on it."""
    a, way = S.ELBOW[side], S.FORE[side]
    t = lambda p: (p - a) @ way / S.LOWER
    return lambda p: S.forearm(p, side) - .0085 - .0070 * (1 - ramp(t(p), .34, .55)) - .0030 * ramp(t(p), .84, .93)


def sleeves(s):
    for side, word in SIDES.items():
        grid = s.cloth("ArmScalesBase" + word, len(s.high["ArmScalesBase" + word].data.vertices) // 96, 96)
        rows, n = ([.30, 1], 6) if s.far else ([.20, .60, 1], 10)
        p = pick(grid, rows, np.linspace(0, 1, n + 1), True, (1, 3))
        p = swell(p + unit(p - axis_of(p)) * .0080)
        s.add("ArmScales" + word, p, axis_of(p), v=rows)
        rows, n = ([.52, .70, 1], 5) if s.far else ([.46, .56, .63, .69, .76, .86, 1], 10)
        grid = s.cloth("Sleeve" + word, len(s.high["Sleeve" + word].data.vertices) // 224, 224)
        p = swell(pick(grid, rows, np.linspace(0, 1, n + 1), True, (3, 8)))
        s.add("Sleeve" + word, p, axis_of(p), v=rows)
        n = 5 if s.far else 9
        share = np.array([.35, .90] if s.far else [.345, .60, .905])
        way = S.FORE[side]
        back = S.HANDS[side].frame[1]
        back = unit(back - way * (back @ way))
        a = np.linspace(0, TAU, n + 1) + np.pi
        ways = back * np.cos(a)[:, None] + np.cross(way, back) * np.sin(a)[:, None]
        middle = np.broadcast_to((S.ELBOW[side] + way * S.LOWER * share[:, None])[:, None], (len(share), n + 1, 3))
        p = swell(level(guard(side), middle, ways, .0035))
        s.add("Bracer" + word, p, middle, v=(share - .345) / .56)


def neck(s):
    grid = s.cloth("Collar", 19, 339)
    rows, n = ([5 / 9, 8.5 / 9], 7) if s.far else ([3.6 / 9, 5.2 / 9, 6.8 / 9, 8.7 / 9], 12)
    p = pick(grid, rows, np.linspace(0, 1, n + 1), False, (0, 4))
    p[:, 0] = p[:, -1] = (p[:, 0] + p[:, -1]) / 2
    s.add("Collar", p, np.broadcast_to(at(-.008, -.020, 1.48), p.shape), v=rows)


def waist(s):
    n = 8 if s.far else 18
    turn = np.pi / 2 + np.linspace(0, TAU, n + 1)
    p = np.stack([S.waist(turn, gear.OFF + .0040, drop) for drop in (-.0265, .0265)])
    s.add("Belt", swell(p), axis_of(p))
    c, m = gear.on_belt(np.linspace(82, 70, 8), 0, gear.OFF + .0062)
    q, m = c[-1], m[-1]
    side = unit(np.cross(UP, m))
    share = np.array([.1, 1] if s.far else [0, .36, .70, 1])
    line = np.array([q + m * (.012 + .034 * k) + UP * (.012 - .195 * k) - side * .004 for k in share])
    wide = .0210 * np.where(share < 1, 1, .45) * (1.3 if s.far else 1)
    p = np.stack([line - side * wide[:, None], line + side * wide[:, None]], 1)
    s.add("BeltTail", p, p - m * .5, v=share)
    # The pouch.
    c, n, t = gear.hang(-50, .118, gear.OFF + .028)
    box = [(-.060, -.026), (-.060, .026), (0, .036), (.060, .026), (.060, -.026)]
    if s.far:
        rows, box = [(.050, .85), (-.052, 1.05)], box[1::2]
    else:
        rows, box = [(.053, .0), (.051, .86), (.010, 1.), (-.044, 1.05), (-.053, .0)], box + [box[0]]
    p = np.array([[c + UP * z + (t * a + n * b) * k for a, b in box] for z, k in rows])
    s.add("Pouch", p, np.broadcast_to(c - n * (.3 if s.far else 0), p.shape))


# --- The cape, and the strap of the shield -----------------------------------

def cape(s):
    grid = s.cloth("Cape", 127, 419)
    rows, n = ([.05, .28, .52, .76, 1], 10) if s.far else ([.03, .18, .36, .55, .74, .90, 1], 18)
    p = pick(grid, rows, np.linspace(0, 1, n + 1), False, (4, 9))
    inside = np.broadcast_to(at(0, -.01, 1.25), p.shape)
    p = p + unit((p - inside) * [1, 1, .3]) * (.008 if s.far else .002)
    s.add("Cape", over(p, inside, [t for n in ("Scales", "ShoulderScales", "ArmScalesRight", "ArmScalesLeft") for t, _, _ in s.made[n]], .016 if s.far else .008), inside, v=rows)
    grid = s.cloth("CapeCollar", 19, 359)
    rows, n = ([.35, 1], 7) if s.far else ([.10, .42, .72, 1], 14)
    p = pick(grid, rows, np.linspace(0, 1, n + 1), False, (0, 6))
    s.add("CapeCollar", p, np.broadcast_to(p.mean((0, 1)) - [0, 0, .03], p.shape), v=rows)
    v = s.points("CapePins").astype(float)
    for e in SIDES:
        some = v[v[:, 0] * e > 0]
        c = some.mean(0)
        n = unit(slope(S.trunk, c[None])[0])
        x = unit(np.cross([0, 0, 1.], n))
        a = np.linspace(0, TAU, 5 if s.far else 8)
        r = .0215 * (1.45 if s.far else 1.10)
        ring = c + (x * np.cos(a)[:, None] + np.cross(n, x) * np.sin(a)[:, None]) * r + n * .002
        p = np.stack([np.broadcast_to(c + n * .007, ring.shape), ring])
        s.add("Pin", p, p - n * .5, u=.5 + .5 * e * np.stack([0 * a, np.cos(a)]), v=.5 - .5 * np.stack([0 * a, np.sin(a)]), bake=e == 1)
    v = s.points("CapeCord").astype(float)
    x = np.linspace(-.108, .108, 3 if s.far else 6)
    line = np.array([v[np.abs(v[:, 0] - k) < .008].mean(0) for k in x])
    wide = .0135 if s.far else .0110
    p = np.stack([line + UP * wide, line - UP * wide]) + [0, .003, 0]
    s.add("CapeCord", p, p - [0, .5, 0])


def strap(s):
    """Its middle, and which way is across it, are read off the high-detail one."""
    for name in "ShieldStrapCape", "ShieldStrapPlate":
        ring = arrays(s.high[name].data)[0].astype(float)[:3200].reshape(-1, 10, 3)
        c, side = ring.mean(1), unit(ring[:, 0] - ring[:, 2])
        first, last = (int(np.argmin(np.linalg.norm(c[a:b] - leafshield.ring_at(i), axis=1))) + a for i, a, b in ((0, 0, 40), (1, 200, 300)))
        c, side = c[first:last + 1], side[first:last + 1]
        for i in range(1, len(side)):
            side[i] *= np.sign(side[i] @ side[i - 1])
        k = np.round(np.linspace(0, 1, 7 if s.far else 16) * (len(c) - 1)).astype(int)
        out = np.cross(side[k], np.gradient(c, axis=0)[k])
        out = unit(out * np.sign((out * (c[k] - at(0, -.02, 1.33))).sum(1))[:, None])
        wide = .0255 if s.far else .0208
        p = np.stack([c[k] - side[k] * wide, c[k] + side[k] * wide], 1) + out[:, None] * (.008 if s.far else .0035)
        s.add(name, p, p - out[:, None] * .5, v=k / (len(c) - 1))


# --- Legs --------------------------------------------------------------------

def legs(s):
    for side, word in SIDES.items():
        rows, n = ([.34, .72, 1], 5) if s.far else ([.10, .38, .58, .70, .84, 1], 9)
        grid = s.cloth("Wader" + word, len(s.high["Wader" + word].data.vertices) // 208, 208)
        p = pick(grid, rows, np.linspace(0, 1, n + 1), True, (4, 8))
        c = axis_of(p)
        slim = 1 - (.30 if s.far else .14) * np.clip((p[..., 2:] - (.50 if s.far else .62)) / .10, 0, 1)  # So that it stays under the skirt.
        s.add("Wader" + word, swell(c + (p - c) * slim), c, v=rows)
        boot(s, side, word)


# Rings of a boot in its own space: where their middle is, which way is ahead or up, and where
# they are in the texture. They turn round the ankle, from level to upright, and go to the toes.
RINGS = [((None, .408), (1, 0), 0), ((None, .320), (1, 0), .15), ((None, .225), (1, 0), .32), ((None, .150), (1, 0), .46), ((-.012, .085), (.123, .060), .57),
         ((-.012, .054), (.140, .106), .65), ((.028, .048), (.095, .091), .74), ((.112, .030), (0, 1), .85), ((.165, .026), (0, 1), .93), ((.200, .024), (0, 1), .985)]


def boot(s, side, word):
    foot, tree = S.FEET[side], s.tree(f"Foot{word} Sole{word} Winding{word}")
    chosen = [RINGS[i] for i in ((0, 2, 4, 5, 7, 9) if s.far else range(10))]
    every = [-180, -140, -106, -70, -34, 0, 34, 70, 106, 140, 180]
    around = np.radians([-180, -140, -70, 0, 70, 140, 180] if s.far else every)
    rows, c = [], []
    for (y, z), way, _ in chosen:
        middle = foot.middle(z) + at(0, .004, 0) if y is None else at(0, y, z)
        if y is not None:
            middle[0] = np.interp(y, [.0, .108, .200], [.001, -.003, -.0112])
        ahead = unit(at(0, *way))
        angles, across = around.copy(), at(1, 0, 0)
        if y is not None:  # The edges of the sole are where it goes furthest out and down.
            fan = np.radians(np.linspace(108, 162, 28))
            for k, a in enumerate(around):
                if 139 < abs(np.degrees(a)) < 142:
                    ways = (ahead * np.cos(fan)[:, None] + across * np.sin(fan * np.sign(a))[:, None]) @ foot.frame
                    r = s.seen(tree, foot.world(middle), ways, .16)
                    angles[k] = np.sign(a) * fan[np.nanargmax(r * np.cos(fan - np.radians(134)))]
        ways = ahead * np.cos(angles)[:, None] + across * np.sin(angles)[:, None]
        r = s.seen(tree, foot.world(middle), ways @ foot.frame, .20)
        r = np.where(np.isnan(r), np.nanmean(r), r)
        q = middle + ways * r[:, None]
        q[:, 2] = np.where(q[:, 2] < .012, np.maximum(q[:, 2], 0), q[:, 2])
        rows.append(q), c.append(np.broadcast_to(middle, q.shape))
    tip = at(-.0115, .2115, .022)
    rows.append(np.broadcast_to(tip, rows[0].shape)), c.append(c[-1])
    p = np.array(rows)
    shaft = sum(y is None for (y, _), *_ in chosen)
    p[:shaft] = swell(p[:shaft])
    s.add("Boot" + word, foot.world(p), foot.world(np.array(c)), u=np.interp(np.degrees(around), every, np.linspace(0, 1, len(every))), v=[*(v for *_, v in chosen), 1])


# --- Heads -------------------------------------------------------------------

def world(q):
    """From the head's own space."""
    return np.asarray(q) @ S.HEAD_FRAME.T + S.HEAD


def heads(s):
    """Rows at the brow, the eyes, the nose, the mouth, the chin, and down the neck or the beard."""
    for look in LOOKS.values():
        tree = s.tree(f"Head{look} Hair{look}" + (" EyePatch" if look == "D" else ""), .0032, .0012)
        long = {"A": -.143, "C": -.178, "D": -.145}.get(look, -.120)  # Where the beard ends.
        heights = [.052, .016, -.004, -.033, -.050, -.074, -.112, *((-.145, -.178) if look == "C" else (-.129, -.160))]
        turns = [0, 9, 21, 37, 58, 80, 101, 134, 180]
        if s.far:
            heights = [.050, -.006, -.033, -.112, -.165 if look == "C" else -.155]
            turns = [0, 30, 66, 112, 180]
        turns = np.array([-t for t in turns[:0:-1]] + turns, float)
        a = np.radians(turns)
        rows = []
        for z in heights:
            c = at(0, -.012 - .018 * np.clip((-.09 - z) / .04, 0, 1), 0)
            level_ = np.where(np.abs(turns) > 62, np.maximum(z, -.155), max(z, long) if look != "B" else z)  # Only the beard goes down that far.
            middle = c + np.stack([0 * a, 0 * a, level_], -1)
            way = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
            r = s.seen(tree, world(middle), way @ S.HEAD_FRAME.T, .20)
            r = np.where(np.isnan(r), .05, r)
            rows.append(middle + way * (r + .0004)[:, None])
        p = np.array(rows)
        # The front of the face gets more of the texture.
        u = .5 + .5 * np.sign(turns) * (np.abs(turns) / 180) ** .72
        s.add("Head" + look, world(p), world(np.stack([0 * p[..., 0], 0 * p[..., 1], p[..., 2]], -1)), u=u, v=(.052 - np.array(heights)) / .230)


def helmet(s):
    """The skull, its tip, and the brim, which has two sides and its notch behind."""
    n = 8 if s.far else 16
    turns = np.linspace(-np.pi, np.pi, n + 1)
    way = np.stack([np.sin(turns), np.cos(turns), 0 * turns], -1)
    shares = np.array([1.0, .74, .36, -.02] if s.far else [1.0, .90, .74, .52, .26, -.02])
    p = np.array([level(brim.bowl, brim.MIDDLE * [1, 1, 0] + [0, 0, brim.FOOT + h * brim.TALL], way, .0012, .11) for h in shares])
    c = brim.MIDDLE + [0, 0, brim.FOOT]
    p[1:, :, :2] = c[:2] + (p[1:, :, :2] - c[:2]) * (1.035 if s.far else 1.008)
    s.add("Helmet", world(p), world(np.broadcast_to(c, p.shape)), u=turns / TAU + .5, v=(1 - shares) / 1.02)
    top = brim.MIDDLE + [0, 0, brim.FOOT + brim.TALL * .985]
    rows = [(-.004, .0150), (.022, .0150), (.047, .0004)] if s.far else [(-.004, .0130), (.009, .0072), (.020, .0110), (.032, .0080), (.047, .0004)]
    a = np.linspace(0, TAU, 4 if s.far else 7)
    p = np.array([[top + [np.cos(i) * r, np.sin(i) * r, z] for i in a] for z, r in rows])
    s.add("Finial", world(p), world(np.broadcast_to(top, p.shape) + (p - top) * [0, 0, 1]), v=[(z + .004) / .051 for z, _ in rows])
    turns = np.radians([0, 36, 72, 108, 144, 180] if s.far else [0, 18, 37, 57, 78, 99, 120, 140, 158, 172, 180])
    turns = np.r_[-turns[:0:-1], turns]
    shares = np.array([0, 1.] if s.far else [0, .52, 1.])
    more = 1.02 if s.far else 1.006
    p = np.array([brim.leaf(turns, u * more) for u in shares])
    s.add("Brim", world(p + [0, 0, .0025]), world(p - [0, 0, .5]), u=turns / TAU + .5, v=shares)
    q = p - np.array([[[0, 0, .0040 - .0065 * u ** 3]] for u in shares])  # It meets the top at the edge.
    s.add("BrimUnder", world(q), world(q + [0, 0, .5]), u=turns / TAU + .5, v=shares)
    # What is round the skull, by look.
    n = 8 if s.far else 16
    turns = np.linspace(-np.pi, np.pi, n + 1)
    way = np.stack([np.sin(turns), np.cos(turns), 0 * turns], -1)

    def ring(z, off):
        return level(lambda q: brim.bowl(q, plain=True), brim.MIDDLE * [1, 1, 0] + [0, 0, brim.FOOT + z], way, off + (.003 if s.far else .0008), .11)

    for name, rows in (("BandA", [(.0230, .0072), (.0015, .0082)]), ("BandB", [(.0350, .0060), (.0180, .0235), (.0010, .0060)]), ("BandD", [(.0280, .0095), (.0140, .0120), (.0010, .0115)])):
        rows = [rows[0], rows[-1]] if s.far and name != "BandB" else rows
        p = np.array([ring(z, off) for z, off in rows])
        s.add(name, world(p), world(np.broadcast_to(c, p.shape)), u=turns / TAU + .5)
    # The badge stands up from the band.
    x = np.array([-.034, 0, .034] if s.far else [-.034, -.018, 0, .018, .034])
    tall = np.array([.050, .078, .050] if s.far else [.054, .050, .076, .050, .056])
    surface = lambda q: brim.bowl(q, plain=True) - .0105
    lay = lambda x, z: settle(surface, np.stack([x, 0 * x + .100, brim.FOOT + z], -1), 0, 9)
    p = np.stack([lay(x, tall), lay(x * .9, 0 * x + .002)])
    s.add("Badge", world(p), world(p - [0, .5, 0]), u=(x + .034) / .068, v=np.stack([1 - tall / .078, 0 * x + .974]))
    # The ends of the cloth hang behind.
    grid = arrays(s.high["HelmetCloth"].data)[0].astype(float)[3 * 7800:]
    for i, e in enumerate((-1, 1)):
        rows = [0, .45, 1] if s.far else [0, .22, .45, .72, 1]
        p = pick(grid[i * 880 : i * 880 + 440].reshape(40, 11, 3), rows, [0, 1], False)
        s.add("ClothEnd", p, p + unit(np.cross(p[1, 1] - p[1, 0], p[2, 0] - p[1, 0])) * .5 * e, v=rows, bake=e == -1)
    # Bulrushes.
    for i, (x, y, lean, back, high, r) in enumerate(((-.0890, -.030, -.050, -.060, .205, .0068), (-.0900, -.016, -.075, -.020, .170, .0062), (-.0870, -.044, -.020, -.095, .150, .0060))):
        a = at(x, y, brim.FOOT + .006)
        end = a + [lean, back, high]
        line = spline([a, a * .65 + end * .35 + [lean * .05, 0, .02], end], 41)
        k = np.array([0, 22, 29, 36] if s.far else [0, 22, 25, 34, 37])
        r = np.array([.004, .005, .013, .003] if s.far else [.0022, .0026, r * 1.15, r * 1.15, .0014])
        q = tube(line[k], r, 2 if s.far else 4, at(1, 0, 0))
        q = q[:, :2] * [1, 1, 1] if s.far else q
        s.add("Sprig", world(q), world(np.broadcast_to(line[k][:, None], q.shape) - (at(0, .3, 0) if s.far else 0)), v=k / 40, bake=i == 0)
    for i, (x, y, lean, back, high) in enumerate(((-.0900, -.022, -.115, -.045, .150), (-.0880, -.038, -.060, -.120, .120), (-.0905, -.008, -.090, .030, .105))):
        a = at(x, y, brim.FOOT + .004)
        line = spline([a, a + [lean * .30, back * .30, high * .62], a + [lean * .75, back * .75, high * .95], a + [lean * 1.15, back * 1.15, high * .80]], 41)
        k = np.array([0, 20, 40] if s.far else [0, 13, 27, 40])
        wide = np.array([.004, .013, .002] if s.far else [.0040, .0068, .0062, .0008])
        n = unit(at(back, -lean, .2))
        side = unit(np.cross(np.gradient(line, axis=0)[k], n))
        p = np.stack([line[k] - side * wide[:, None], line[k] + side * wide[:, None]], 1)
        s.add("SprigLeaf", world(p), world(p - n * .5), v=k / 40, bake=i == 0)
    # The patch on the brim.
    a, u = np.radians(48) + np.array([-.185, .185]), np.array([.40, .95])
    p = np.array([brim.leaf(a, k) for k in u]) + [0, 0, .0085]
    s.add("BrimPatch", world(p), world(p - [0, 0, .5]))


# --- Hands, the shield and the pike ------------------------------------------

def hands(s):
    for side, word in SIDES.items():
        hand, tree = S.HANDS[side], s.tree(f"Hand{word}A", .0036, .0010)
        q = hand.local(s.points(f"Hand{word}A"))
        far = [-.100, -.030, .022] if s.far else [-.104, -.078, -.052, -.024, .004, .022]
        n = 5 if s.far else 10
        a = np.linspace(0, TAU, n + 1) + .3
        rows, c = [], []
        for x in far:
            near = q[np.abs(q[:, 0] - x) < .006]
            middle = np.r_[x, (near[:, 1:].min(0) + near[:, 1:].max(0)) / 2]
            way = np.stack([0 * a, np.cos(a), np.sin(a)], -1)
            r = s.seen(tree, hand.world(middle), way @ hand.frame, .12)
            r = np.where(np.isnan(r), np.nanmean(r), r)
            rows.append(middle + way * r[:, None]), c.append(np.broadcast_to(middle, way.shape))
        rows.append(np.broadcast_to(c[-1][0] + at(.014, 0, 0), rows[0].shape)), c.append(c[-1])
        p = hand.world(np.array(rows))
        v = (np.array([*far, far[-1] + .014]) + .104) / .140
        for look in LOOKS.values():
            s.add(f"Hand{word}{look}", p, hand.world(np.array(c)), v=v)


def shields(s):
    """Two faces, and both of them mirrored, for four looks."""
    L = leafshield
    n = 8 if s.far else 15
    y = -np.cos(np.linspace(0, np.pi, n) ** 1.0) * (L.H + .004)
    y = y * .55 + np.linspace(-1, 1, n) * (L.H + .004) * .45
    w = L.half(y * L.H / (L.H + .004)) + .0052
    w[[0, -1]] = .002
    place = lambda q: q @ L.FRAME.T + S.SHIELD
    across = np.array([-1, 0, 1.] if s.far else [-1, -.62, -.20, 0, .20, .62, 1])
    x = across * w[:, None]
    y = np.broadcast_to(y[:, None], x.shape)
    rib = np.where(across == 0, .0125, 0) * np.clip(w[:, None] / .06, 0, 1)
    p = np.stack([x, y, L.dish(x, y) + rib + .0030 + (.006 if s.far else 0) * (across == 0)], -1)
    size = (L.W + .006) * 2, (L.H + .006) * 2
    for look, mine, way in (("A", 1, 1), ("C", 2, 1), ("B", 1, -1), ("D", 2, -1)):
        s.add("Shield" + look, place(p), place(p - [0, 0, .5]), f"ShieldFace{mine}", .5 + way * x / size[0], .5 - y / size[1], bake=way == 1)
    across = np.array([-1, 1.] if s.far else [-1, -.90, 0, .90, 1])
    x = across * w[:, None]
    y = y[:, :1] + 0 * x
    deep = np.where(np.abs(across) == 1, -.0030, np.where(across == 0, L.THICK, .0175))
    q = np.stack([x, y, L.dish(x, y) - deep * np.clip(w[:, None] / .03, 0, 1)], -1)
    s.add("ShieldBack", place(q), place(q + [0, 0, .5]), None, .5 + x / size[0], .5 - y / size[1])
    if s.far:
        return
    # The loop round the forearm, and the cord that the hand holds.
    behind = lambda x, y: L.dish(x, y) - L.THICK
    e, w_ = L.local(S.ELBOW[-1]), L.local(S.WRIST[-1])
    along = unit(w_ - e)
    c = e + along * .134
    side = unit(np.cross([0, 0, 1.], along))
    side = side * np.sign(side[1])
    ring = np.array([side * .118, side * .070 - at(0, 0, .010), side * .046 - at(0, 0, .050), side * .018 - at(0, 0, .066), side * -.018 - at(0, 0, .066), side * -.046 - at(0, 0, .050), side * -.070 - at(0, 0, .010), side * -.118]) + c
    ring[[0, -1], 2] = behind(ring[[0, -1], 0], ring[[0, -1], 1]) - .004
    p = np.stack([ring - along * .029, ring + along * .029])
    s.add("ShieldLoop", place(p), place(np.broadcast_to(c, p.shape)), "ShieldGrip", np.linspace(0, 1, 8), [0, .5])
    g = L.local(S.GRIP[-1])
    line = np.array([(g[0] - .010, g[1] + k * .112, behind(g[0] - .010, g[1] + k * .112)) if abs(k) == 1 else (g[0], g[1] + k * .112, g[2]) for k in (-1, -.55, .55, 1)])
    p = tube(line, [.010, .0135, .0135, .010], 4, at(1, 0, 0))
    s.add("ShieldGrip", place(p.transpose(1, 0, 2)), place(axis_of(p).transpose(1, 0, 2)), v=np.linspace(.55, 1, 5), u=np.linspace(0, 1, 4))


POLE = 3.300  # How long the pole's place in the texture is.


def pikes(s):
    """The pole is thicker in the game than in the high-detail model, and more so far away."""
    place = lambda q: np.asarray(q) @ pike.FRAME.T + pike.FOOT
    big, n = (1.75, 4) if s.far else (1.28, 6)
    r = lambda z: pike.radius(z) * big
    low, high = pike.WOUND
    fat = .0375 * (1.35 if s.far else 1.12)
    if s.far:
        rows = [(0, .012), (.10, r(.1)), (low - .02, r(low)), (low + .03, fat), (high - .03, fat), (high + .02, r(high)), (pike.NECK, r(high))]
    else:
        rows = [(0, .008), (.064, .0215), (.076, .0280), (.212, .0268), (1.55, r(1.55)), (low - .012, r(low)), (low + .022, fat), (high - .022, fat), (high + .012, r(high)), (pike.NECK, r(high))]
    z, wide = np.array(rows).T
    p = tube(np.stack([0 * z, 0 * z, z], -1), wide, n, at(1, 0, 0))
    s.add("Pole", place(p), place(axis_of(p)), v=1 - z / POLE)
    for name, first, last, r0, bulge in (("PikeCollar", pike.NECK - .060, pike.NECK + .050, .0215, .0125), ("RiverCollar", pike.NECK - .070, pike.NECK + .075, .0240, .0170)):
        k = np.array([0, .5, 1] if s.far else [0, .06, .5, 1])
        wide = np.array([r0, r0 + bulge, .012] if s.far else [r0, r0 + bulge * .6, r0 + bulge, .010]) * (1.3 if s.far else 1.05)
        z = first + k * (last - first)
        p = tube(np.stack([0 * z, 0 * z, z], -1), wide, 4 if s.far else 7, at(1, 0, 0))
        s.add(name, place(p), place(axis_of(p)), v=1 - k)
    for name, (start, long, widths), high_, shares, wider in (("PikeHead", bigger.PLAIN, .0135, [0, .38, 1] if s.far else [0, .10, .25, .40, .57, .78, 1], 1.35 if s.far else 1.03),
                                                              ("RiverHead", bigger.RIVER, .0165, [0, .34, .66, 1] if s.far else [0, .07, .18, .29, .39, .52, .70, .86, 1], 1.15 if s.far else 1.02)):
        u = np.array(shares)
        w = table(u, widths)[0] * wider
        h = np.interp(u, [0, .8, 1], [high_, high_ * .7, .0002]) * (2. if s.far else 1.)
        z = start + u * long
        for e in (1, -1):
            p = np.stack([np.stack([-w, 0 * w, z], -1), np.stack([0 * w, e * h, z], -1), np.stack([w, 0 * w, z], -1)], 1)
            half = table(u, widths)[0] / max(x for _, x in widths) / 1.03
            s.add(name, place(p), place(p - [0, e * .5, 0]), u=.5 + .5 * half[:, None] * [-1, 0, 1], v=1 - u, bake=e == 1)
    u = np.array([0, .5, 1] if s.far else [0, .25, .5, .75, 1])
    for e in SIDES:
        line, w = bigger.leaf_line(e, u), table(u, bigger.LEAF[1])[0] * (1.6 if s.far else 1.05)
        way = unit(np.gradient(line, axis=0))
        side = np.stack([way[:, 2], 0 * u, -way[:, 0]], -1)
        p = np.stack([line - side * w[:, None], line + [0, .004, 0], line + side * w[:, None]], 1) if not s.far else np.stack([line - side * w[:, None], line + side * w[:, None]], 1)
        half = table(u, bigger.LEAF[1])[0] / .0265
        s.add("RiverLeaf", place(p), place(p - [0, .5, 0]), u=.5 + .5 * half[:, None] * (np.array([-1, 1.]) if s.far else np.array([-1, 0, 1.])), v=1 - u, bake=e == 1)


# --- What only some of them carry --------------------------------------------

def carried(s):
    c, n, t = gear.hang(18, 0, gear.OFF + .0062)  # The hooked knife.
    c = c - UP * .059 + n * .014
    down = unit(-UP + n * .10 - t * .10)
    ahead = unit(t - down * (t @ down))
    flat = np.cross(down, ahead)
    if s.far:
        q = np.array([[c - down * .06 - ahead * .017, c - down * .06 + ahead * .017], [c + down * .07 - ahead * .017, c + down * .07 + ahead * .017]])
        s.add("KnifeHandle", q, q - n * .5)
    else:
        q = tube([c - down * .062, c - down * .020, c + down * .020, c + down * .068], [.0150, .0185, .0185, .0140], 5, ahead)
        s.add("KnifeHandle", q, axis_of(q))
    line = spline([(0, .062), (.006, .110), (.030, .165), (.080, .195), (.130, .180), (.158, .138)], 41)
    k = np.array([0, 16, 28, 40] if s.far else [0, 9, 17, 25, 33, 40])
    way = unit(np.gradient(line, axis=0))[k]
    inner = np.stack([way[:, 1], -way[:, 0]], -1)
    w = np.interp(k / 40, [0, .1, .5, .8, 1], [.0085, .0100, .0130, .0095, .0008]) * (1.6 if s.far else 1.05)
    p = np.stack([line[k] - inner * w[:, None], line[k] + inner * w[:, None]], 1)
    p = c + p[..., :1] * ahead + p[..., 1:] * down
    s.add("Knife", p, p - n * .5, v=k / 40)
    # The line with a lead.
    c, n, t = gear.hang(14, 0, gear.OFF + .0062)
    c = c - UP * .100 + n * .020
    a = np.linspace(0, TAU, (5 if s.far else 9)) + np.pi / 4 * (s.far)
    round_ = t * np.cos(a)[:, None] * .62 + UP * np.sin(a)[:, None] * 1.30
    rows = [(.064, -.004), (.034, .012)] if s.far else [(.061, -.008), (.055, .012), (.040, .010)]
    q = np.array([c + round_ * r + n * k for r, k in rows])
    s.add("Lead", q, np.broadcast_to(c - n * .05, q.shape), v=[0, 1] if s.far else [0, .5, 1])
    tail = spline([c + UP * .06 + n * .018, c + t * .014 + n * .022, c - UP * .080 + t * .018 + n * .020, c - UP * .165 + t * .014 + n * .018], 41)
    line = np.vstack([tail[[8, 36]], tail[-1] + unit(at(.02, .03, -1)) * np.array([[.002], [.062], [.082]])])
    if s.far:
        q = np.stack([line[[0, 2, 4]] - t * [[.007], [.012], [.020]], line[[0, 2, 4]] + t * [[.007], [.012], [.020]]], 1)
        s.add("LeadEnd", q, q - n * .5, v=[0, .62, 1])
    else:
        q = tube(line, [.0050, .0050, .0085, .0170, .0120], 4, n)
        s.add("LeadEnd", q, axis_of(q), v=[0, .5, .62, .90, 1])
    # Reed pipes.
    p, n, t = gear.hang(18, 0, gear.OFF + .0062)
    c = p - UP * .060 + n * .016
    lean = unit(-UP + t * .16 + n * .08)
    across = unit(t - lean * (t @ lean))
    out = np.cross(lean, across) * np.sign(np.cross(lean, across) @ n)
    left, right = c - across * .060, c + across * .060
    rows = [(left - out * .010, right - out * .010), (left + out * .012, right + out * .012), (left + out * .012 + lean * .152, right + out * .012 + lean * .066), (left - out * .010 + lean * .152, right - out * .010 + lean * .066)]
    q = np.array(rows if not s.far else rows[1:3])
    s.add("Pipes", q, np.broadcast_to(c + lean * .04 - out * (.3 if s.far else 0), q.shape), v=[0, .1, .92, 1] if not s.far else [.1, .92])
    # The gourd.
    p, n, t = gear.hang(16, 0, gear.OFF + .0062)
    c = p - UP * .146 + n * .046
    lean = unit(UP - n * .16)
    rows = [(-.062, .012), (-.012, .060), (.052, .030), (.116, .010)] if s.far else [(-.062, .0008), (-.050, .0330), (-.018, .0510), (.012, .0460), (.044, .0245), (.068, .0265), (.088, .0130), (.116, .0100)]
    z, r = np.array(rows).T
    q = tube(c + lean * z[:, None], r, 4 if s.far else 8, n)
    s.add("Gourd", q, axis_of(q), v=1 - (z + .062) / .180)


# --- Ford Plate --------------------------------------------------------------

def cuirass(s):
    """A breastplate and a backplate, as one ring."""
    turns = np.radians([-90, -52, -28, 2, 34, 62, 90, 118, 146, 178, 208, 232, 270] if s.far else
                       [-90, -66, -50, -36, -20, 2, 22, 38, 52, 66, 78, 90, 102, 114, 128, 142, 158, 178, 200, 216, 230, 246, 270])
    way = np.stack([np.cos(turns), np.sin(turns), 0 * turns], -1)
    middle = lambda z: np.stack([-.004 + 0 * turns, -.014 + 0 * turns, np.broadcast_to(z, turns.shape)], -1)
    surface = lambda z: level(fordplate.cuirass, middle(z), way, .0022, .10)
    heights = np.linspace(1.12, 1.475, 143)
    inside = []
    for z in heights:
        p = surface(z)
        q = p + at(0, 1, 0) * np.where(np.sin(turns) > 0, 1, -1)[:, None] * (np.abs(np.sin(turns)) < .15)[:, None] * .02
        inside.append(np.minimum(fordplate.cut(q, True), fordplate.cut(q, False)) < .001)
    top = heights[np.argmin(np.vstack([inside, np.zeros((1, len(turns)), bool)]), 0) - 1]
    low = fordplate.bottom(surface(1.10)) - .001
    share = [0, .5, 1] if s.far else [0, .055, .30, .62, 1]
    p = np.array([surface(low + (top - low) * k) for k in share])
    c = np.array([middle(low + (top - low) * k) for k in share])
    v = np.array(share) * .95
    if not s.far:  # Its upper edge is folded in, so that it has a thickness.
        p, c, v = np.vstack([p, [p[-1] - way * .012 - UP * .003]]), np.vstack([c, c[-1:]]), np.r_[v, 1]
    s.add("Cuirass", swell(p, .8), c, u=(turns + np.pi / 2) / TAU, v=1 - v)
    v = s.points("BreastplateStraps").astype(float)
    v = v[(np.abs(v[:, 0]) < .15) & (v[:, 2] > 1.40)]
    for e in SIDES:
        q = v[v[:, 0] * e > 0]
        y, z = q[:, 1] + .012, q[:, 2] - 1.385
        a = np.radians([22, 90, 155] if s.far else [20, 48, 75, 100, 128, 156])
        near = [np.abs(np.arctan2(z, y) - k) < .09 for k in a]
        line = np.array([(np.ptp(q[i, 0]) / 2 + q[i, 0].min(), np.cos(k) * r - .012, np.sin(k) * r + 1.385) for i, k, r in zip(near, a, (np.hypot(y, z)[i].max() for i in near))])
        ways = np.stack([0 * a, np.cos(a), np.sin(a)], -1)
        p = np.stack([line - at(.0155, 0, 0), line + at(.0155, 0, 0)], 1)
        s.add("PlateStrap", p, p - ways[:, None] * .5, v=(a - a[0]) / (a[-1] - a[0]), bake=e == 1)


def shoulders(s):
    """Three leaves on each, whose edges are found on the high-detail ones."""
    for side, word in SIDES.items():
        tree = s.tree("ShoulderPlate" + word)
        arm = unit(S.ELBOW[side] - S.SHOULDER[side])
        c = S.SHOULDER[side] + at(side * .012, .000, -.012)
        ahead = unit(at(0, 1., 0) + arm * .15 * (side == 1))
        up = unit(at(side * .10, 0, 1.) - ahead * (at(side * .10, 0, 1.) @ ahead))
        out = np.cross(ahead, up)
        out = out * np.sign(out[0]) * side
        leaves = ((26, 34, .140), (62, 32, .134), (94, 28, .124))  # As in fordplate.py.
        ends = lambda i, y: leaves[i][0] + leaves[i][1] * (1 - np.clip(np.abs(y), 0, 1) ** 1.3)
        for i, (_, _, wide) in enumerate(leaves):
            y = np.array([-1, 0, 1.] if s.far else [-1, -.60, 0, .60, 1]) * .97
            rows, inner = [], []
            for k in y:
                middle = c + ahead * k * wide
                a = np.arange(-58 if i == 0 else ends(i - 1, k * wide / leaves[i - 1][2]) + 3, ends(i, k) + 3, 1.)
                way = lambda a: out * np.sin(np.radians(a))[:, None] + up * np.cos(np.radians(a))[:, None]
                r = s.seen(tree, np.broadcast_to(middle, (len(a), 3)), way(a), .24)
                ok = np.flatnonzero(~np.isnan(r) & (r > .09))
                first, last = a[ok[0]], a[ok[-1]]
                share = np.array([0, 1.] if s.far else [0, .34, .70, 1] if i == 0 else [0, .55, 1])
                b = first + (last - first) * share
                far = np.interp(b, a[ok], r[ok]) * (1.03 if s.far else 1.) + .0015
                if i:  # It goes in under the one above it.
                    b[0], far[0] = b[0] - 13, far[0] - .013
                rows.append(middle + way(b) * far[:, None]), inner.append(np.broadcast_to(middle, (len(b), 3)))
            s.add(f"Leaf{word}{i}", np.array(rows).transpose(1, 0, 2), np.array(inner).transpose(1, 0, 2), u=(y / .97 + 1) / 2, v=share)


def thighs(s):
    for i in range(4):
        word = SIDES[1 if i < 2 else -1]
        grid = s.cloth("ThighPlate" + word, 120, 61, (i % 2) * 2 * 120 * 61)
        rows = [0, .62, 1] if s.far else [0, .30, .62, .84, 1]
        p = pick(grid, rows, [0, 1] if s.far else [0, .5, 1], False, (1, 1))
        middle = np.broadcast_to(at(*S.WAIST, .85), p.shape)
        p = p + unit((p - middle) * [1, 1, 0]) * .003
        s.add(f"ThighPlate{i}", p, middle, v=rows)


# --- All of them -------------------------------------------------------------

def build(high, far):
    s = Shapes(high, far)
    for make in (skirt, coat, mantle, sleeves, neck, waist, cape, strap, legs, heads, helmet, hands, shields, pikes, carried, cuirass, shoulders, thighs):
        make(s)
    return s.made


SHARED = ["Skirt", "Gore", "Scales", "Hem", "ShoulderScales", "Collar", "Belt", "BeltTail", "Pouch", "Helmet", "Finial", "Brim", "BrimUnder", "ShieldBack", "ShieldGrip", "ShieldLoop", "Pole",
          *(x + s for s in SIDES.values() for x in ("ArmScales", "Sleeve", "Bracer", "Wader", "Boot"))]
OWN = {"Badge": "BandA Badge KnifeHandle Knife", "Band": "BandB ClothEnd Lead LeadEnd", "Patch": "BandD BrimPatch Gourd", "Rush": "BandA Sprig SprigLeaf Pipes"}
CAPE = ["Cape", "CapeCollar", "Pin", "CapeCord", "ShieldStrapCape"]
PLATE = ["Cuirass", "PlateStrap", "ShieldStrapPlate", *(f"Leaf{s}{i}" for s in SIDES.values() for i in range(3)), *(f"ThighPlate{i}" for i in range(4))]
HEAD = {False: ["PikeHead", "PikeCollar"], True: ["RiverHead", "RiverLeaf", "RiverCollar"]}


def worn(look, river, plate):
    """The shapes that one of them is made of."""
    x = LOOKS[look]
    return SHARED + OWN[look].split() + [n + x for n in ("Head", "HandRight", "HandLeft", "Shield")] + HEAD[river] + (PLATE if plate else CAPE)
