"""The shapes of the game's Bridgeward, near and far, read off the high-detail one.

Each is a grid of points, or a few, with rows from its top and columns round it. The far one
takes fewer points of the same grids, and both have the same place in the texture.
"""

import openvdb
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import belt
import boots
import helm
import plates
import shield
import stance as S
import sword
from bake import arrays
from bones import ease, pieces
from kit import TAU, settle, spline, unit
from shapes import table
from stance import at

UP = at(0, 0, 1)
SIDES = S.SIDES
LOOKS = {"Key": "A", "Rope": "B", "Horn": "C", "Scarf": "D"}  # By what they carry.

# Places in the texture: how wide and how high they are, in pixels of the near one.
ISLANDS = {
    "ShieldFace1": (610, 610), "ShieldFace2": (610, 610), "ShieldBack": (330, 330), "ShieldGrip": (120, 60),
    "Skirt1": (560, 430), "Skirt2": (560, 430), "Gore": (40, 200), "Mantle": (1040, 230), "Coat": (740, 210), "Belt": (740, 40), "BeltTail": (40, 160),
    "Pouch": (180, 90), "Scabbard": (100, 500), "MailSleeveRight": (290, 130), "MailSleeveLeft": (290, 130), "SleeveRight": (290, 280), "SleeveLeft": (240, 250),
    "CuffRight": (180, 44), "CuffLeft": (150, 40), "TrouserRight": (170, 200), "TrouserLeft": (170, 200), "BootRight": (300, 400), "BootLeft": (300, 400),
    **{"Head" + x: (380, 210) for x in "ABCD"}, **{"HandRight" + x: (150, 110) for x in "ABCD"}, **{"HandLeft" + x: (120, 90) for x in "ABCD"},
    "Helmet": (440, 180), "Peak": (180, 24), "Crest1": (230, 160), "Crest2": (230, 160), "CrestEdge1": (240, 20), "CrestEdge2": (240, 20), "Collar": (330, 60),
    "CrestTail": (70, 190), "Braid": (60, 300), "Rope": (280, 70), "Horn": (110, 200), "Key": (30, 170), "Scarf": (420, 110), "ScarfEnd": (70, 210),
    "Blade": (50, 560), "Guard": (150, 40), "Pommel": (90, 44), "RiverBlade": (70, 600), "RiverGuard": (190, 40), "RiverPommel": (60, 60), "Grip": (60, 70),
    "Cuirass": (760, 300), "ShoulderPlateRight": (300, 200), "ShoulderPlateLeft": (300, 200), "LamesRight": (200, 70), "LamesLeft": (200, 70),
    "GreaveRight": (170, 260), "GreaveLeft": (170, 260), "PlateStrap": (36, 220),
}

# The high-detail objects that each shape is baked from, and how far around it they may be.
MAIL = "MailSleeve{0} MailSleeveBase{0} MailSleeveEdge{0}"
SOURCES = {
    "Skirt": ("Skirts", .016), "Mantle": (" ".join(["Mantle MantleBase MantleEdge Coat", *(MAIL.format(s) for s in SIDES.values())]), .022),
    "Coat": ("Coat CoatClasps", .014), "Belt": ("Belt BeltBrass Coat", .012), "BeltTail": ("Belt BeltBrass", .010), "Pouch": ("Pouch BeltBrass", .012),
    "Scabbard": ("Scabbard BeltBrass Belt", .010), "Helmet": ("Helmet HelmetBrass", .010), "Peak": ("Helmet HelmetBrass", .010), "Collar": ("Collar CollarEdge", .008),
    "CrestTail": ("CrestTail CrestBrassC", .012), "Braid": ("Braid", .010), "Rope": ("ThrowLine ThrowLineStrap", .014), "Horn": ("Horn HornBrass", .010),
    "Key": ("Key KeyRing", .012), "Scarf": ("Scarf", .014), "ScarfEnd": ("Scarf", .010), "Blade": ("Blade", .006), "Guard": ("Hilt", .008), "Pommel": ("Hilt", .008), "Grip": ("Grip", .006),
    "RiverBlade": ("RiverBlade", .008), "RiverGuard": ("RiverHilt", .010), "RiverPommel": ("RiverHilt", .010),
    "ShieldBack": ("ShieldBack ShieldBrass ShieldIron", .020), "ShieldGrip": ("ShieldLeather ShieldIron ShieldPad", .014),
    "Cuirass": ("Breastplate BreastplateTrim BreastplateStraps", .012), "PlateStrap": ("BreastplateStraps BreastplateTrim", .010),
    **{"Head" + x: (f"Head{x} Hair{x} Eyes{x} ChinStrap", .011) for x in "ABCD"},
    **{f"Shield{x}": (f"ShieldFace{x} ShieldBrass", .014) for x in "ABCD"},
    **{f"Crest{x}": (f"Crest{x} CrestBrass{x}", .010) for x in "ABCD"},
    **{f"Hand{s}{x}": (f"Hand{s}{x}", .010) for x in "ABCD" for s in SIDES.values()},
}
for _s in SIDES.values():
    SOURCES |= {"MailSleeve" + _s: (f"{MAIL.format(_s)} Sleeve{_s}", .016), "Sleeve" + _s: ("Sleeve" + _s, .012), "Cuff" + _s: ("Cuff" + _s, .008),
                "Trouser" + _s: ("Trouser" + _s, .014), "Boot" + _s: (f"Boot{_s} Sole{_s} BootBuckles{_s}", .014),
                "ShoulderPlate" + _s: (f"ShoulderPlate{_s} ShoulderPlateTrim{_s}", .014), "Lames" + _s: (f"ShoulderPlate{_s} ShoulderPlateTrim{_s}", .016),
                "Greave" + _s: (f"Greave{_s} GreaveTrim{_s}", .012)}

# Corners that are sharper than this stay sharp: the cosine between two sides.
HARD = {"Blade": .93, "RiverBlade": .93, "Guard": .6, "RiverGuard": .3, "Pommel": .2, "Pouch": .55, "Belt": .5, "Boot": .30, "Shield": .60, "Crest": .5, "Greave": .3, "Cuirass": .3,
        "Key": .5, "Peak": .5, "Scabbard": .2}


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
        u, v = np.broadcast_arrays(*(np.meshgrid(u, v) if u.ndim == 1 else (u, v)))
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


# --- The coat, the mail and the belt -----------------------------------------

BAND = .893  # Where the ivory hem begins.
SLIT = .22  # Where the slits do.


def skirt(s):
    """Two halves, and a pleat behind each slit, so that nobody sees in between them."""
    rows = [0, .45, .82, 1] if s.far else [0, SLIT, .45, .68, .87, 1]
    v = [0, .45, BAND - .01, 1] if s.far else rows
    columns = [0, .07, .28, .5, .72, .93, 1] if s.far else [0, .06, *np.linspace(.15, .85, 9), .94, 1]
    u = [0, .045, .28, .5, .72, .955, 1] if s.far else columns
    size = 119 * 231
    halves = [pick(s.cloth("Skirts", 119, 231, i * 2 * size), rows, columns, False, (5, 9)) for i in (0, 1)]
    middle = lambda p: np.broadcast_to(at(*S.WAIST, 0), p.shape) * [1, 1, 0] + p * [0, 0, 1]
    for h in halves:
        h += unit((h - middle(h))) * (np.array([0, .010, .016, .016])[:, None, None] if s.far else .0015)  # A few flat sides lie further in than round cloth.
    joined = slice(None) if s.far else slice(0, 2)
    for (a, i), (b, j) in (((halves[0], -1), (halves[1], 0)), ((halves[1], -1), (halves[0], 0))):
        a[joined, i] = b[joined, j] = (a[joined, i] + b[joined, j]) / 2
    for i, h in enumerate(halves):
        s.add("Skirt", h, middle(h), f"Skirt{i + 1}", u, v)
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
    grid = s.cloth("Coat", 96, 420)
    rows, n = ([.30, .82, 1], 8) if s.far else ([.30, .52, .72, .86, 1], 18)
    columns = np.linspace(0, 1, n + 1)
    p = pick(grid, rows, columns, False, (3, 8))
    p[:, 0] = p[:, -1] = (p[:, 0] + p[:, -1]) / 2
    p = swell(p)
    # Its top goes in, so that it doesn't come through the mantle when that moves with an arm.
    middle = axis_of(p)
    p += unit((middle - p) * [1, 1, 0]) * (.040 * ease((p[..., 2:] - 1.225) / .08))
    s.add("Coat", p, middle, v=rows, u=columns)


def mantle(s):
    """The bottom row is where its waves hang lowest: between them the coat is only painted on it."""
    grid = s.cloth("MantleBase", 99, 300)
    rows, n = ([.02, .34, .68, 1], 14) if s.far else ([.02, .15, .34, .56, .79, 1], 28)
    columns = np.linspace(0, 1, n + 1)
    p = pick(grid, rows, columns, True, (2, 3))
    inside = np.broadcast_to(at(.005, -.015, 1.30), p.shape)
    s.add("Mantle", p + unit(p - inside) * .0045, inside, v=rows, u=columns)


def sleeves(s):
    for side, word in SIDES.items():
        grid = s.cloth("MailSleeveBase" + word, 31, 88)
        rows, n = ([.42, 1], 6) if s.far else ([.30, .55, .78, 1], 12 if side == 1 else 10)
        p = pick(grid, rows, np.linspace(0, 1, n + 1), True, (1, 3))
        p = swell(p + unit(p - axis_of(p)) * .0045)
        s.add("MailSleeve" + word, p, axis_of(p), v=rows)
        rows, n = ([.38, .53, .72, 1], 6) if s.far else ([.30, .42, .50, .56, .64, .74, .86, 1], 12) if side == 1 else ([.32, .46, .54, .64, .80, 1], 9)
        grid = s.cloth("Sleeve" + word, len(s.high["Sleeve" + word].data.vertices) // 208, 208)
        p = swell(pick(grid, rows, np.linspace(0, 1, n + 1), True, (3, 8)))
        s.add("Sleeve" + word, p, axis_of(p), v=rows)
        grid = s.cloth("Cuff" + word, 15, 240)
        rows = [4 / 14, 11 / 14] if s.far else [1 / 14, 5 / 14, 1 - 2 / 14]
        p = swell(pick(grid, rows, np.linspace(0, 1, n + 1), True, (0, 6)))
        first = S.WRIST[side] - S.FORE[side] * .045
        s.add("Cuff" + word, p, np.broadcast_to(first, p.shape), v=rows)


def waist(s):
    n = 8 if s.far else 18
    turn = np.pi / 2 + np.linspace(0, TAU, n + 1)
    p = np.stack([S.waist(turn, belt.OFF + .0030, drop) for drop in (-.0225, .0225)])
    s.add("Belt", swell(p), axis_of(p))
    v = s.points("Belt")
    v = v[(v[:, 1] > .08) & (v[:, 0] > .085) & (v[:, 0] < .14)]
    heights = [1.045, .868] if s.far else [1.045, .955, .868]
    rows = []
    for z in heights:
        near = v[np.abs(v[:, 2] - z) < .012]
        y, (left, right) = np.percentile(near[:, 1], 90), np.percentile(near[:, 0], [1, 99])
        rows.append([(left, y, z), (right, y, z)])
    p = np.array(rows) + [0, .002, 0]
    s.add("BeltTail", p, p - [0, .5, 0], v=(1.045 - np.array(heights)) / .177)
    # The pouch.
    c, n = (a[0] for a in belt.on_belt(-34, .070, belt.OFF + .030))
    t = unit(np.cross(UP, n))
    box = [(-.052, -.020), (-.052, .020), (0, .031), (.052, .020), (.052, -.020)]
    if s.far:
        rows, box = [(.044, .8), (-.046, 1.)], box[1::2]
    else:
        rows, box = [(.046, .0), (.045, .80), (.012, .98), (-.040, 1.06), (-.047, .0)], box + [box[0]]
    p = np.array([[c + UP * z + (t * a + n * b) * k for a, b in box] for z, k in rows])
    s.add("Pouch", p, np.broadcast_to(c - n * (.3 if s.far else 0), p.shape))


def scabbard(s):
    side, out = belt.on_belt(176, .010, belt.OFF + .022)
    along = unit(at(-.15, -.50, -.85))
    flat = unit(belt.on_belt(176)[1][0] - along * (belt.on_belt(176)[1][0] @ along))
    wide = np.cross(along, flat)
    far = np.array([-.004, .72, .862] if s.far else [-.004, .052, .40, .770, .862])
    line = side[0] + along * (far[:, None] - .075) + flat * (.012 * np.clip(far / .8, 0, 1) ** 2)[:, None]
    w, h = np.interp(far, [0, .70, .80, .862], [.0385, .0365, .0310, .0090]), np.interp(far, [0, .70, .84, .862], [.0125, .0110, .0085, .0060])
    a = np.linspace(0, TAU, 5 if s.far else 7)
    p = line[:, None] + wide * (np.cos(a) * w[:, None])[..., None] + flat * (np.sin(a) * h[:, None] * (1.1 if s.far else 1.))[..., None]
    p = np.concatenate([p, np.broadcast_to(line[-1:, None], (1, len(a), 3))])
    s.add("Scabbard", p, axis_of(p), v=[*(far + .004) / .866, 1])


# --- Legs --------------------------------------------------------------------

def legs(s):
    for side, word in SIDES.items():
        rows, n = ([.34, .72, 1], 5) if s.far else ([.10, .38, .60, .72, .84, 1], 9)
        grid = s.cloth("Trouser" + word, len(s.high["Trouser" + word].data.vertices) // 208, 208)
        p = pick(grid, rows, np.linspace(0, 1, n + 1), True, (4, 8))
        c = axis_of(p)
        slim = 1 - (.30 if s.far else .14) * np.clip((p[..., 2:] - (.46 if s.far else .62)) / .10, 0, 1)  # So that it stays under the skirt.
        s.add("Trouser" + word, swell(c + (p - c) * slim), c, v=rows)
        boot(s, side, word)


# Rings of a boot in its own space: where their middle is, which way is ahead or up, and where
# they are in the texture. They turn round the ankle, from level to upright, and go to the toes.
RINGS = [((None, .443), (1, 0), 0), ((None, .345), (1, 0), .15), ((None, .235), (1, 0), .32), ((None, .150), (1, 0), .46), ((-.012, .085), (.123, .060), .57),
         ((-.012, .054), (.140, .106), .65), ((.028, .048), (.095, .091), .74), ((.112, .030), (0, 1), .85), ((.165, .026), (0, 1), .93), ((.200, .024), (0, 1), .985)]


def boot(s, side, word):
    foot, tree = S.FEET[side], s.tree(f"Boot{word} Sole{word}")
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
    """Rows at the brow, the eyes, the nose, the mouth, the chin, and down the neck."""
    for look in LOOKS.values():
        hair = " Hair" + look if look in "AC" else ""
        tree = s.tree("Head" + look + hair, .0032, .0012)
        heights = [.052, .016, -.004, -.033, -.050, -.074, -.112, -.129, -.160]
        turns = [0, 9, 21, 37, 58, 80, 101, 134, 180]
        if look == "C":  # A long beard.
            heights = heights[:7] + [-.155, -.190, -.213]
        if s.far:
            heights = [.050, -.006, -.033, *([-.112, -.160, -.213] if look == "C" else [-.112, -.155])]
            turns = [0, 30, 66, 112, 180]
        turns = np.array([-t for t in turns[:0:-1]] + turns, float)
        a = np.radians(turns)
        rows = []
        for z in heights:
            c = at(0, -.012 - .018 * np.clip((-.09 - z) / .04, 0, 1), 0)
            level_ = np.full(len(a), z)
            if look == "C":  # Only the beard goes down that far.
                level_ = np.where(np.abs(turns) > 62, np.maximum(level_, -.155), level_)
            middle = c + np.stack([0 * a, 0 * a, level_], -1)
            way = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
            r = s.seen(tree, world(middle), way @ S.HEAD_FRAME.T, .20)
            r = np.where(np.isnan(r), .05, r)
            rows.append(middle + way * (r + .0004)[:, None])
        p = np.array(rows)
        low = -.213 if look == "C" else -.160
        # The front of the face gets more of the texture.
        u = .5 + .5 * np.sign(turns) * (np.abs(turns) / 180) ** .72
        s.add("Head" + look, world(p), world(np.stack([0 * p[..., 0], 0 * p[..., 1], p[..., 2]], -1)), u=u, v=(.052 - np.array(heights)) / (.052 - low))


def helmet(s):
    turns = [0, 60, 96, 125, 180] if s.far else [0, 22, 45, 60, 73, 87, 107, 121, 145, 180]
    turns = np.array([-t for t in turns[:0:-1]] + turns, float)
    a = np.radians(turns)
    edge = helm.on_edge(0, 721, .0016)[(np.round(turns * 2).astype(int)) % 720]
    way = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
    behind = np.clip((np.abs(turns) - 100) / 15, 0, 1)
    low = np.maximum(edge[:, 2] + .022, .045) * (1 - behind) - .008 * behind
    heights = [(None, 0), (.112, .30), (.060, .62), (None, 1)] if s.far else [(None, 0), (.124, .24), (.095, .48), (.060, .66), (low, .80), (None, 1)]
    rows, v = [np.broadcast_to(helm.MIDDLE + at(0, 0, helm.SIZE[2] + .001), edge.shape)], [x for _, x in heights]
    for z, _ in heights[1:-1]:
        middle = helm.MIDDLE * [1, 1, 0] + np.stack([0 * a, 0 * a, np.broadcast_to(z, a.shape)], -1)
        rows.append(level(helm.bowl, middle, way, .0008))
    p = np.array(rows + [edge])
    p[1:-1, :, :2] = helm.MIDDLE[:2] + (p[1:-1, :, :2] - helm.MIDDLE[:2]) * (1.03 if s.far else 1.008)
    s.add("Helmet", world(p), world(np.broadcast_to(helm.MIDDLE - [0, 0, .06], p.shape)), u=turns / 360 + .5, v=v)
    # The peak.
    a = np.linspace(-1, 1, 5 if s.far else 9)
    line = helm.on_edge(.0012, 150, .0006, -50, 50)[np.round((a + 1) / 2 * 149).astype(int)]
    long = (.0235 * np.clip(1 - np.abs(a) ** 2.6, 0, 1) ** .7)[:, None]
    way = unit((line - helm.MIDDLE) * [1, 1, 0])
    p = np.stack([line, line + way * long - UP * long * .46])
    s.add("Peak", world(p), world(p - [0, 0, .5]), u=(a + 1) / 2)


def crest(s):
    """A wave of enamelled steel: two sides, and the edge between them."""
    def sides(tall):
        fin = helm.Fin(tall)
        n = np.array([0, .25, .55, .80, 1]) if s.far else np.linspace(0, 1, 9) ** .9
        spot = lambda line, x: np.stack([np.interp(x, np.linspace(0, 1, len(line)), line[:, i]) for i in (0, 1)], -1)
        foot = fin.lower(spline(helm.FOOT, 90))[::-1]
        foot = foot - unit(foot - helm.CENTER[1:]) * .004
        over, under = fin.over, fin.under[::-1]
        t = np.array([0, 1.]) if s.far else np.array([0, .45, 1.])
        low, high, end = spot(foot, n), spot(over, n), spot(under, t)
        p = low[None] * (1 - t)[:, None, None] + high[None] * t[:, None, None]
        p += ((end - (low[-1] * (1 - t)[:, None] + high[-1] * t[:, None]))[:, None]) * (n ** 3)[None, :, None]
        return fin, p, np.vstack([high, spot(under, [.55, 0])])

    _, flat, _ = sides(1.22)
    low, size = flat.min((0, 1)) - .002, np.ptp(flat, (0, 1)) + .004
    u, v = (flat[..., 0] - low[0]) / size[0], 1 - (flat[..., 1] - low[1]) / size[1]
    thick = 1.7 if s.far else 1.
    for look, tall, mine in (("A", 1.22, 1), ("B", 1.22, 2), ("C", 1.22, 1), ("D", .78, 2)):
        fin, p, rim = sides(tall)
        for e in (1, -1):
            q = np.dstack([0 * p[..., :1], p])
            q[..., 0] = e * fin.thick(q) * thick
            s.add("Crest" + look, world(q), world(q * [0, 1, 1]), f"Crest{mine}", u, v, bake=e == 1 and look in "AB")
        q = np.dstack([np.zeros((2, len(rim), 1)), np.broadcast_to(rim, (2, *rim.shape))])
        q[..., 0] = fin.thick(q) * [[-thick], [thick]]
        s.add("Crest" + look, world(q), world(q - unit(q - helm.CENTER) * [0, .05, .05]), f"CrestEdge{mine}", bake=look in "AB")
    line = spline([(0, -.128, .070), (0, -.150, .078), (.002, -.172, .058), (.004, -.182, .000), (.008, -.178, -.075), (.010, -.170, -.140)], 41)
    share = np.array([0, .45, .92] if s.far else [0, .2, .5, .75, .95])
    wide = np.interp(share, [0, .15, .5, .85, 1], [.0085, .0120, .0190, .0150, .0050]) * (1.25 if s.far else 1.05)
    p = tube(line[np.round(share * 40).astype(int)], wide, 3 if s.far else 6, at(0, 1, 0))
    s.add("CrestTail", world(p), world(axis_of(p)), v=share)


def neck(s):
    grid = s.cloth("Collar", 37, 597)
    rows, n = ([5 / 9, 8.5 / 9], 7) if s.far else ([3.6 / 9, 5.2 / 9, 6.8 / 9, 8.7 / 9], 12)
    p = pick(grid, rows, np.linspace(0, 1, n + 1), False, (0, 6))
    p[:, 0] = p[:, -1] = (p[:, 0] + p[:, -1]) / 2
    s.add("Collar", p, np.broadcast_to(at(.008, -.020, 1.49), p.shape), v=rows)


# --- Hands, the shield and the swords ----------------------------------------

def hands(s):
    for side, word in SIDES.items():
        hand, tree = S.HANDS[side], s.tree(f"Hand{word}A", .0036, .0010)
        q = hand.local(s.points(f"Hand{word}A"))
        far = [-.100, -.030, .022] if s.far else [-.104, -.078, -.052, -.024, .004, .022] if side == 1 else [-.100, -.060, -.024, .010]
        n = 5 if s.far else 10 if side == 1 else 8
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
    n = 12 if s.far else 28
    a = np.linspace(0, TAU, n + 1)
    place = lambda q: q @ shield.FRAME.T + S.SHIELD
    more = 1 + (1 - np.cos(np.pi / n)) * .6

    def disc(rows):
        """(how far out, height) for each ring."""
        return np.array([[(np.cos(x) * r * more, np.sin(x) * r * more, h) for x in a] for r, h in rows])

    R, dish = shield.R, lambda r: shield.dish(r, 0)
    front = [(0, 0), (.55 * R, dish(.55 * R)), (R - .030, dish(R - .03) + .001), (R - .004, dish(R) + .007), (R + .005, dish(R) - .004)]
    back = [(R + .005, dish(R) - .004), (R - .012, dish(R) - .018), (R - .026, dish(R - .02) - .011), (0, -.011)]
    if s.far:
        front, back = [front[0], (R * .60, dish(R * .60)), front[4]], [back[0], (R - .02, dish(R) - .014), back[3]]
    p, q = disc(front), disc(back)
    size = (R + .006) * 2 * more
    for look, mine, way in (("A", 1, 1), ("B", 2, 1), ("C", 1, -1), ("D", 2, -1)):
        s.add("Shield" + look, place(p), place(p - [0, 0, .5]), f"ShieldFace{mine}", .5 + way * p[..., 0] / size, .5 - p[..., 1] / size, bake=way == 1)
    s.add("ShieldBack", place(q), place(q + [0, 0, .5]), None, .5 + q[..., 0] / size, .5 - q[..., 1] / size)
    if s.far:
        return
    # The strap round the forearm, and the grip.
    e, w = shield.local(S.ELBOW[-1]), shield.local(S.WRIST[-1])
    along = unit(w - e)
    c = e + along * .095
    side = unit(np.cross([0, 0, 1.], along))
    ring = np.array([side * .100 + at(0, 0, 0), side * .066 - at(0, 0, .048), side * .030 - at(0, 0, .069), side * -.030 - at(0, 0, .069), side * -.066 - at(0, 0, .048), side * -.100]) + c
    ring[[0, -1], 2] = shield.dish(ring[[0, -1], 0], ring[[0, -1], 1]) - .012
    p = np.stack([ring - along * .023, ring + along * .023])
    s.add("ShieldGrip", place(p), place(np.broadcast_to(c, p.shape)), u=np.linspace(0, 1, 6), v=[0, .5])
    g = shield.local(S.GRIP[-1])
    line = np.array([g - at(0, .098, -.030), g - at(0, .062, 0), g + at(0, .062, 0), g + at(0, .098, .030)])
    p = tube(line, [.008, .0135, .0135, .008], 4, at(1, 0, 0))
    s.add("ShieldGrip", place(p.transpose(1, 0, 2)), place(axis_of(p).transpose(1, 0, 2)), v=np.linspace(.55, 1, 5), u=np.linspace(0, 1, 4))


def swords(s):
    """The plain sword, and River Steel, which is broader in the game than in the high-detail model."""
    place = lambda q: np.asarray(q) @ sword.FRAME.T + sword.HAND.origin
    plain = [(0, .0252), (.15, .0243), (.5, .0226), (.80, .0200), (.90, .0168), (.96, .0100), (1, .0002)]
    river = [(0, .0345), (.10, .0322), (.32, .0300), (.55, .0322), (.72, .0350), (.84, .0318), (.93, .0200), (.98, .0070), (1, .0002)]
    for name, long, widths, high, shares, wider in (("Blade", .760, plain, .0036, [0, .87, 1] if s.far else [0, .5, .82, .94, 1], 1.45 if s.far else 1.06),
                                                    ("RiverBlade", .800, river, .0046, [0, .74, 1] if s.far else [0, .32, .56, .73, .87, 1], 1.50 if s.far else 1.24)):
        u = np.array(shares)
        w = table(u, widths)[0] * wider
        h = np.interp(u, [0, .7, .95, 1], [high, high * .8, high * .5, .0002]) * (2.6 if s.far else 1.)
        z = sword.GUARD + u * long
        for e in (1, -1):
            p = np.stack([np.stack([-w, 0 * w, z], -1), np.stack([0 * w, e * h, z], -1), np.stack([w, 0 * w, z], -1)], 1)
            s.add(name, place(p), place(p - [0, e * .5, 0]), v=1 - u, bake=e == 1)
    big = 1.35 if s.far else 1.
    # The guards.
    x = np.array([-.088, .088] if s.far else [-.088, -.045, 0, .045, .088])
    z = sword.GUARD - 1.9 * x * x + (.004 if s.far else 0)
    p = np.array([[(i, y * .0088 * big, k + e * .0078 * big) for y, e in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))] for i, k in zip(x, z)])
    s.add("Guard", place(p.transpose(1, 0, 2)), place(axis_of(p).transpose(1, 0, 2)), u=(x + .088) / .176)
    line = [(-.088, .0765), (-.103, .062), (-.084, .043), (-.045, .0420), (0, .0480), (.045, .0420), (.084, .043), (.103, .062), (.088, .0765)]
    line = np.array([(x, 0, z) for x, z in (line[1::2] if s.far else line)])
    r = np.interp(np.abs(line[:, 0]), [0, .05, .103], [.0120, .0088, .0070]) * big
    p = tube(line, r, 3 if s.far else 4, at(0, 1, 0), 1.)
    s.add("RiverGuard", place(p.transpose(1, 0, 2)), place(axis_of(p).transpose(1, 0, 2)), u=(line[:, 0] + .103) / .206 if s.far else np.linspace(0, 1, 9))
    # The pommels.
    n = 4 if s.far else 7
    for name, rows in (("Pommel", [(-.1115, 0), (-.1015, .8), (-.082, 1.), (-.062, .62)]), ("RiverPommel", [(-.1115, 0), (-.103, .72), (-.085, 1.), (-.066, .66)])):
        rows = [rows[0], rows[2], rows[3]] if s.far else rows
        a = np.linspace(0, TAU, n + 1)
        p = np.array([[(np.cos(i) * .0245 * k * big, np.sin(i) * .0135 * k * big, z) for i in a] for z, k in rows])
        s.add(name, place(p), place(at(0, 0, -.082) * np.ones_like(p)), v=[(z + .1115) / .05 for z, _ in rows])
    p = tube([(0, 0, -.062), (0, 0, .046)], [.0155, .0155], 3 if s.far else 6, at(1, 0, 0), .9)
    s.add("Grip", place(p), place(axis_of(p)))


# --- What only some of them carry --------------------------------------------

def carried(s):
    p, n, t = belt.hang(38, .028, belt.OFF + .016)  # The key.
    down = unit(at(.03, .05, -1) + n * .10)
    c = p - UP * .027 + n * .004
    across = unit(t - down * (t @ down))
    ring = lambda m, x, y, big, thin, sides: np.array([[m + (x * np.cos(a) + y * np.sin(a)) * r for a in np.linspace(0, TAU, sides + 1)] for r in (big + thin, big - thin)])
    if s.far:
        q = np.array([[p + UP * .03 - t * .016, p + UP * .03 + t * .016], [c + down * .148 - across * .012, c + down * .148 + across * .012]])
        s.add("Key", q, q - n * .5)
    else:
        q = ring(p, t, UP, .0250, .0042, 6)
        s.add("Key", q, q - n * .5, v=[0, .14])
        bow = c + down * .020
        q = ring(bow, across, down, .0190, .0056, 6) + n * .003
        s.add("Key", q, q - n * .5, v=[.18, .34])
        q = tube([bow + down * .016, bow + down * .130], [.0062, .0062], 3, n)
        s.add("Key", q, axis_of(q), v=[.40, .86])
        q = np.array([[bow + down * k + across * e for e in (0, .028)] for k in (.100, .128)]) + n * .002
        s.add("Key", q, q - n * .5, v=[.90, 1])
    # A line to throw to people in the river.
    p, n, t = belt.hang(-62, .105, belt.OFF + .028)
    n_ = 6 if s.far else 12
    a = np.linspace(0, TAU, n_ + 1)
    round_ = t * np.cos(a)[:, None] * .86 + UP * np.sin(a)[:, None] * 1.13
    rows = [(.078, -.006), (.072, .013), (.054, .010)] if not s.far else [(.080, 0), (.050, .010)]
    q = np.array([p + round_ * r + n * k for r, k in rows])
    s.add("Rope", q, np.broadcast_to(p - n * .05, q.shape), v=[0, .5, 1] if not s.far else [.1, .9])
    # The horn.
    p, n, t = belt.hang(30, .060, belt.OFF + .034)
    line = spline([p + t * .075 + UP * .030, p + t * .030 - UP * .008, p - t * .030 - UP * .026, p - t * .080 - UP * .012, p - t * .115 + UP * .026], 61)
    share = np.array([0, .5, 1] if s.far else [0, .25, .5, .75, 1])
    q = tube(line[np.round(share * 60).astype(int)], np.interp(share, [0, .25, .5, .75, 1], [.0310, .0245, .0190, .0130, .0095]), 4 if s.far else 7, n)
    first = line[0] + (line[6] - line[0]) * .3
    s.add("Horn", np.concatenate([np.broadcast_to(first, (1, *q.shape[1:])), q]), axis_of(np.concatenate([q[:1], q])), v=[0, *(.12 + .88 * share)])
    # A plait over the shoulder.
    v = s.points("Braid").astype(float)
    line = spline(np.array([(.020, -.060, 1.610), (.062, -.066, 1.575), (.098, -.030, 1.540), (.112, .030, 1.520), (.112, .090, 1.470), (.104, .130, 1.400), (.098, .150, 1.320), (.095, .155, 1.250)]), 61)
    for _ in range(4):  # Where the hair really is.
        near = np.linalg.norm(v[::9, None] - line[None], axis=2).argmin(1)
        for i in range(61):
            some = v[::9][np.abs(near - i) < 2]
            if len(some):
                line[i] = line[i] * .3 + some.mean(0) * .7
        line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
    share = np.array([0, .30, .62, 1] if s.far else [0, .16, .32, .48, .66, .86, 1])
    r = np.interp(share, [0, .1, .75, .88, 1], [.85, 1, .8, .6, .3]) * (.0205 if s.far else .0170)
    q = tube(line[np.round(share * 60).astype(int)], r, 3 if s.far else 5, at(1, .3, .3))
    s.add("Braid", q, axis_of(q), v=share)
    scarf(s)


def scarf(s):
    """Both turns of it as one roll, and the end on the chest."""
    v = s.points("Scarf").astype(float)
    low, high = (v[i * 8800 : (i + 1) * 8800].reshape(220, 40, 3) for i in (0, 1))
    n = 8 if s.far else 16
    j = np.round(np.linspace(0, 1, n + 1) * 220).astype(int) % 220
    line = [(low, 32), (low, 1), (high, 0), (high, 8), (high, 18)]
    v_ = np.linspace(0, 1, 5)
    if s.far:
        line, v_ = [line[0], line[2], line[4]], v_[[0, 2, 4]]
    rows = []
    for grid, k in line:
        rows.append(np.mean([np.mean([grid[(j + a) % 220, (k + b) % 40] for b in (-1, 0, 1)], 0) for a in (-4, 0, 4)], 0))
    q = np.array(rows)
    middle = (low.mean(1) + high.mean(1))[j] / 2
    s.add("Scarf", q + unit(q - middle) * .001, np.broadcast_to(middle, q.shape), v=v_)
    grid = v[17600 : 17600 + 2160].reshape(60, 36, 3)
    share = [0, .5, 1] if s.far else [0, .25, .5, .75, 1]
    p = pick(grid, share, [0, 1] if s.far else [0, .5, 1], False, (2, 3))
    p = np.concatenate([p, p[-1:] - [0, 0, .024]])
    p += [0, .003, 0]
    s.add("ScarfEnd", p, p - [0, .5, 0], v=[*(np.array(share) * .9), 1])


# --- Ford Plate --------------------------------------------------------------

def cuirass(s):
    """A breastplate and a backplate, as one ring."""
    turns = np.radians([-90, -52, -28, 2, 34, 62, 90, 118, 146, 178, 208, 232, 270] if s.far else
                       [-90, -66, -50, -36, -20, 2, 22, 38, 52, 66, 78, 90, 102, 114, 128, 142, 158, 178, 200, 216, 230, 246, 270])
    way = np.stack([np.cos(turns), np.sin(turns), 0 * turns], -1)
    middle = lambda z: np.stack([.008 + 0 * turns, -.014 + 0 * turns, np.broadcast_to(z, turns.shape)], -1)
    surface = lambda z: level(plates.cuirass, middle(z), way, .0022, .10)
    heights = np.linspace(1.12, 1.475, 143)
    inside = []
    for z in heights:
        p = surface(z)
        q = p + at(0, 1, 0) * np.where(np.sin(turns) > 0, 1, -1)[:, None] * (np.abs(np.sin(turns)) < .15)[:, None] * .02
        inside.append(np.minimum(plates.cut(q, True), plates.cut(q, False)) < .001)
    top = heights[np.argmin(np.vstack([inside, np.zeros((1, len(turns)), bool)]), 0) - 1]
    low = plates.bottom(surface(1.10)) - .001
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
        p = np.stack([line - at(.0145, 0, 0), line + at(.0145, 0, 0)], 1)
        s.add("PlateStrap", p, p - ways[:, None] * .5, v=(a - a[0]) / (a[-1] - a[0]), bake=e == 1)


def shoulders(s):
    for side, word in SIDES.items():
        tree = s.tree(f"ShoulderPlate{word} ShoulderPlateTrim{word}")
        a, b = S.SHOULDER[side], S.ELBOW[side]
        down = unit(b - a)
        out = unit(at(side, -.02, .42))
        outer = unit(out - down * (out @ down))
        ahead = np.cross(outer, down)
        ahead = ahead * np.sign(ahead[1])
        c = a * .90 + b * .10 + at(side * .006, -.002, .008)
        # A dome round the middle of the plate, as far each way as the plate goes.
        pole = unit(outer * .86 - down * .42)
        x = unit(np.cross(ahead, pole))
        n = 7 if s.far else 14
        round_ = np.linspace(0, TAU, n + 1)
        ways = x * np.cos(round_)[:, None] + ahead * np.sin(round_)[:, None]
        bend = np.radians(np.arange(20, 116, 2.))
        rows = []
        for w in ways:
            fan = pole * np.cos(bend)[:, None] + w * np.sin(bend)[:, None]
            lower = fan @ down > .02
            r = s.seen(tree, c, fan, .22)
            ok = ~np.isnan(r) & ~(lower & ((r[:, None] * fan) @ down > .058))  # Not the lames under it.
            last = np.argmin(np.r_[ok, False]) - 1
            rows.append((bend[max(last, 0)], r[max(last, 0)]))
        edge, far = np.array(rows).T
        share = [0, .62, 1] if s.far else [0, .36, .70, 1]
        p = []
        for k in share:
            fan = pole * np.cos(edge * k)[:, None] + ways * np.sin(edge * k)[:, None]
            r = s.seen(tree, c, fan, .22) if k < 1 else far
            p.append(c + fan * (np.where(np.isnan(r), .112, r) * (1.05 if s.far else 1.006))[:, None])
        s.add("ShoulderPlate" + word, np.array(p), np.broadcast_to(c - pole * .05, (len(p), n + 1, 3)), u=round_ / TAU, v=share)
        # The lames below it go round the arm.
        turn = np.radians([-80, -28, 28, 80] if s.far else [-84, -56, -28, 0, 28, 56, 84])
        ways = outer * np.cos(turn)[:, None] + ahead * np.sin(turn)[:, None]
        heights = np.array([.064, .141] if s.far else [.064, .104, .141])
        middle = a + down * heights[:, None]
        r = np.array([.0955, .0885]) + .004 if s.far else np.array([.0990, .0935, .0880])
        p = middle[:, None] + ways[None] * r[:, None, None]
        s.add("Lames" + word, p, np.broadcast_to(middle[:, None], p.shape), v=(heights - .064) / .077)


def greaves(s):
    for side, word in SIDES.items():
        foot = S.FEET[side]
        turn = np.radians([-72, -26, 26, 72] if s.far else [-75, -50, -24, 0, 24, 50, 75])
        rows = []
        share = [0, .60, 1] if s.far else [0, .30, .66, 1]
        low, high = .1420 + .035 * np.cos(turn) ** 2, .406 + .080 * np.exp(-(turn / .62) ** 2)
        for k in share:
            z = low + (high - low) * k
            c = foot.middle(z)
            way = np.stack([np.sin(turn), np.cos(turn), 0 * turn], -1)
            x = lambda q: q[..., 0] - c[..., 0]
            out = lambda q: boots.shaft(q, foot) - .0125 - .0170 * np.clip((q[..., 2] - .400) / .085, 0, 1) - .0055 * np.exp(-np.abs(x(q)) / .010)
            rows.append(level(out, c, way, .0022, .03))
        p = foot.world(np.array(rows))
        c = foot.world(np.array([foot.middle(low + (high - low) * k) for k in share]))
        s.add("Greave" + word, c + (p - c) * (1.06 if s.far else 1.015), c, u=(turn + 1.31) / 2.62, v=1 - np.array(share))


# --- All of them -------------------------------------------------------------

def build(high, far):
    s = Shapes(high, far)
    for make in (skirt, coat, mantle, sleeves, waist, scabbard, legs, heads, helmet, crest, neck, hands, shields, swords, carried, cuirass, shoulders, greaves):
        make(s)
    return s.made


SHARED = ["Skirt", "Gore", "Coat", "Mantle", "Belt", "BeltTail", "Pouch", "Scabbard", "Helmet", "Peak", "ShieldBack", "ShieldGrip",
          *(x + s for s in SIDES.values() for x in ("MailSleeve", "Sleeve", "Cuff", "Trouser", "Boot"))]
OWN = {"Key": "Collar Key", "Rope": "Collar Rope Braid", "Horn": "Collar Horn CrestTail", "Scarf": "Scarf ScarfEnd"}
PLATE = ["Cuirass", "PlateStrap", *(x + s for s in SIDES.values() for x in ("ShoulderPlate", "Lames", "Greave"))]
SWORD = {False: ["Blade", "Guard", "Pommel", "Grip"], True: ["RiverBlade", "RiverGuard", "RiverPommel", "Grip"]}


def worn(look, river, plate):
    """The shapes that one of them is made of."""
    x = LOOKS[look]
    return SHARED + OWN[look].split() + [n + x for n in ("Head", "Crest", "HandRight", "HandLeft", "Shield")] + SWORD[river] + (PLATE if plate else [])
