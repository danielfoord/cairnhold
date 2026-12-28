"""The shapes of the game's Weirbow, near and far, read off the high-detail one in the pose `rest`.

Each is a grid of points, or a few, with rows from its top and columns round it. The far one takes
fewer points, and both have the same place in the texture. How that is done is the Bridgeward's
`lowpoly.py`, and so is most of `Shapes`. But the high-detail Weirbow's cloth has been thinned, so its
points don't tell where they are on it any more: here lines from outside find the surface.
"""

import openvdb
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

import bow
import creel
import garb
import hood as hooded
import riverplate
import stance as S
import trinkets
from bake import arrays
from kit import TAU, slope, spline, unit
from shapes import ramp
from stance import at

UP = at(0, 0, 1)
SIDES = S.SIDES
LOOKS = {"Corks": "A", "Duck": "B", "Net": "C", "Coil": "D"}  # By what hangs from their belt.
S.BUILDS.update({look: S.BUILDS["A"] for look in S.BUILDS})
S.take("rest")

# Places in the texture: how wide and how high they are, in pixels of the near one.
ISLANDS = {
    "SkirtIvory": (520, 350), "SkirtTeal": (520, 350), "Coat": (500, 250), "Belt": (680, 44), "SleeveLeft": (250, 270), "SleeveRight": (240, 200), "Bracer": (200, 140),
    "TrouserRight": (180, 240), "TrouserLeft": (180, 240), "BootRight": (270, 350), "BootLeft": (270, 350), "CuffRight": (250, 66), "CuffLeft": (250, 66),
    "Hood": (500, 360), "Bill": (170, 190), "BillUnder": (100, 120), "Plume0": (30, 230), "Plume1": (30, 220), "Plume2": (30, 200),
    "Creel": (430, 350), "CreelInside": (90, 90), "VaneIvory": (40, 110), "VaneTeal": (40, 110),
    "Cape": (820, 360), "CapeCollar": (400, 26), "CapeStrap": (32, 520), "PlateStrap": (32, 520),
    "BowLimb": (100, 760), "BowGrip": (70, 100), "String": (10, 10), "ArrowShaft": (18, 420), "ArrowVane0": (26, 110), "ArrowVane1": (26, 110), "ArrowPoint": (36, 70), "FireTip": (120, 90), "Flame": (70, 170),
    "Pot": (320, 140), "PotCoals": (100, 100), "Cuirass": (660, 300), "ShoulderStrap": (30, 140), "Shell": (270, 250), "Lame0": (210, 66), "Lame1": (210, 66),
    "ShinRight": (180, 170), "ShinLeft": (180, 170), "KneeRight": (160, 120), "KneeLeft": (160, 120), "Cap": (460, 220),
    "Cork": (110, 74), "Knife": (90, 220), "Duck": (270, 130), "DuckHead": (120, 100), "DuckBill": (40, 44), "Net": (250, 250), "Coil": (40, 320), "CoilCork": (70, 60),
    **{"Head" + x: (340, 280) for x in "ABCD"}, **{"HandRight" + x: (170, 320) for x in "ABCD"}, **{"HandLeft" + x: (140, 130) for x in "ABCD"},
}

# The high-detail objects that each shape is baked from, and how far around it they may be. They are
# those of look A, or of the one before a colon.
SOURCES = {
    "SkirtIvory": ("SkirtIvory", .024), "SkirtTeal": ("SkirtTeal", .024), "Coat": ("CoatIvory CoatTeal CoatEdge CoatPegs CoatLoops", .018), "Belt": ("Belt BeltGold BeltThread", .012),
    "SleeveLeft": ("SleeveLeft", .018), "SleeveRight": ("SleeveRight SleeveRoll", .018), "Bracer": ("Bracer BracerPlate BracerLace BracerGold", .010),
    "Hood": ("Hood HoodRim HoodCord HoodThread PlumeKnob", .018), "BillUnder": ("BillUnder BillRim", .010), "Bill": ("Bill BillRim BillThread", .010), "Plume": ("Plumes", .014),
    "Creel": ("Creel CreelTeal CreelRope CreelPlug CreelLeather CreelGold", .016), "CreelInside": ("CreelLining", .016),
    "Cape": ("Cape CapeBase", .034), "CapeCollar": ("CapeRim CapeCord", .012), "CapeStrap": ("CapeStrap CapeStrapGold CapeStrapThread", .012), "PlateStrap": ("PlateStrap PlateStrapGold PlateStrapThread", .012),
    "BowLimb": ("BowUpper BowUpperHorn BowUpperSilk BowUpperGold BowUpperTip", .016), "BowGrip": ("BowGrip BowGripGold BowGripPlate", .012),
    "ArrowShaft": ("ArrowShaft ArrowSilk ArrowGold", .010), "ArrowVane": ("ArrowFeathers", .008), "ArrowPoint": ("ArrowPoint", .010), "FireTip": ("BurningHead", .018),
    "Pot": ("Pot PotCoals", .022), "PotCoals": ("PotCoals", .030),
    "Cuirass": ("Cuirass CuirassGold CuirassStraps", .012), "ShoulderStrap": ("CuirassStraps CuirassGold", .012), "Shell": ("Shell ShellGold", .014), "Lame": ("Lames LamesGold LamesStrap", .012), "Cap": ("Cap CapGold", .014),
    "Cork": ("GearCorkFloat GearSilk GearNet", .010), "Knife": ("GearStrap GearPlug GearGold GearPoint", .014),
    "Duck": ("B:Duck B:DuckEyes", .016), "DuckHead": ("B:Duck B:DuckEyes B:GearNet", .012), "DuckBill": ("B:DuckBill", .010), "Net": ("C:GearNet C:GearStrap C:GearCorkFloat", .020),
    "Coil": ("D:GearNet", .020), "CoilCork": ("D:GearCorkFloat", .010),
    **{"Head" + x: (f"{x}:Head{x} {x}:Hair{x} {x}:Eyes{x}", .012) for x in "ABCD"}, **{f"Hand{s}{x}": (f"{x}:Hand{s}", .012) for x in "ABCD" for s in SIDES.values()},
}
for _s in SIDES.values():
    SOURCES |= {"Trouser" + _s: ("Trouser" + _s, .018), "Boot" + _s: (f"Boot{_s} Welt{_s} Sole{_s} BootCord{_s} CuffStrap{_s}", .016), "Cuff" + _s: ("Cuff" + _s, .016),
                "Shin" + _s: (f"Shin{_s} ShinGold{_s} ShinStraps{_s}", .012), "Knee" + _s: (f"Shin{_s} ShinGold{_s}", .012)}

# Corners that are sharper than this stay sharp: the cosine between two sides.
HARD = {"BowLimb": .55, "ArrowPoint": .9, "ArrowVane": .9, "Vane": -1.1, "Boot": .30, "Cuirass": .3, "Bill": .35, "Creel": .35, "Knife": .55, "Shin": .4, "Lame": .5, "Cap": .5, "Pot": .4, "Belt": .5, "Flame": -.5}
PAINTED = "VaneIvory", "VaneTeal", "String", "Flame"  # Their colours come from derive.py.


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
        middle = np.broadcast_to(middle, p.shape)
        inner = middle[:-1, :-1].repeat(2, 1).reshape(-1, 3)
        if np.einsum("ij,ij->", normal, t[:, :, :3].mean(1) - inner) < 0:
            t = t[:, ::-1]
        t = t[size > 2e-8]
        self.made.setdefault(name, []).append((t, island or name, bake and (island or name) not in PAINTED))

    # --- Reading the high-detail model ---

    def arrays(self, name):
        ob = self.high[full(name)]
        v, t = arrays(ob.data)
        m = np.array(ob.matrix_world)
        return v @ m[:3, :3].T + m[:3, 3], t

    def tree(self, names, voxel=0., grow=0.):
        """To find where a line meets objects. With a `voxel` size they are fused first, so that hairs close up."""
        key = (names, voxel)
        if key not in self.trees:
            vs, ts, count = [], [], 0
            for v, t in map(self.arrays, names.split()):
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

    def felt(self, tree, middle, way, far=.30, wide=.010):
        """The same, but the mean of a few lines beside each other, so that it doesn't matter if one meets a fold."""
        middle, way = np.broadcast_arrays(middle, way)
        x = unit(np.cross(way, at(.31, .17, .93)))
        y = np.cross(way, x)
        r = np.stack([self.seen(tree, middle + x * a * wide + y * b * wide, way, far) for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))])
        some = ~np.isnan(r)
        return np.where(some.any(0), np.where(some, r, 0).sum(0) / np.maximum(some.sum(0), 1), np.nan)


def full(name):
    """The name of a high-detail object."""
    look, _, name = name.rpartition(":")
    return f"{look or 'A'} {name}"


# --- Picking points ----------------------------------------------------------

def known(r):
    """Fills in what no line has met, from beside it in the same row."""
    r = r.copy()
    for row in r.reshape(-1, r.shape[-1]):
        ok = np.flatnonzero(~np.isnan(row))
        if len(ok):
            row[:] = np.interp(np.arange(len(row)), ok, row[ok])
    return r


def swell(p, much=1.):
    """A round thing with few sides looks thin: makes it a little wider. For closed grids."""
    n = p.shape[1] - 1
    c = p[:, :-1].mean(1, keepdims=True)
    return c + (p - c) * (1 + (1 - np.cos(np.pi / n)) * .6 * much)


def axis_of(p):
    return np.broadcast_to(p[:, :-1].mean(1, keepdims=True), p.shape)


def frames(line, first):
    """Which way a line goes at each point, and two ways across it. `first` is where the first of them points."""
    way = unit(np.gradient(line, axis=0))
    x = np.broadcast_to(first, line.shape)
    x = unit(x - way * (x * way).sum(1, keepdims=True))
    return way, x, np.cross(way, x)


def tube(line, radii, sides, first, squash=1.):
    """Rings along a line."""
    line = np.asarray(line, float)
    _, x, y = frames(line, first)
    a = np.linspace(0, TAU, sides + 1)
    r = np.asarray(radii, float)[:, None, None]
    return line[:, None] + (x[:, None] * np.cos(a)[None, :, None] + y[:, None] * squash * np.sin(a)[None, :, None]) * r


def rings(s, tree, line, sides, first, far=.13, off=.001):
    """Rings along a line, as wide as what is round it."""
    line = np.asarray(line, float)
    _, x, y = frames(line, first)
    a = np.linspace(0, TAU, sides + 1)
    ways = x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None]
    r = known(s.felt(tree, line[:, None], ways, far))
    r[:, -1] = r[:, 0]
    return swell(line[:, None] + ways * (r + off)[..., None])


def between(line, shares):
    """Points on a line of straight pieces, at so many pieces from its start."""
    line = np.asarray(line, float)
    return np.stack([np.interp(shares, np.arange(len(line)), line[:, i]) for i in range(3)], 1)


def draped(s, tree, middle, turn, turns, high, low, step=1.5, far=.6, gap=9):
    """What lies over a middle like a dome, from its top to its hem: a line down for each of `turns`, in
    even steps of its length. In the space of `turn`, whose columns are across, ahead and up. All in degrees."""
    ups = np.radians(np.arange(high, low, -step))
    a = np.radians(np.asarray(turns, float))
    ways = np.stack([np.cos(a)[:, None] * np.cos(ups), np.sin(a)[:, None] * np.cos(ups), np.broadcast_to(np.sin(ups), (len(a), len(ups)))], -1)
    r = s.seen(tree, middle, ways @ turn.T, far)
    lines = []
    for way, row in zip(ways, r):
        ok = np.flatnonzero(~np.isnan(row))
        holes = np.flatnonzero(np.diff(ok) > gap)
        ok = ok[:holes[0] + 1] if len(holes) else ok
        q = way[ok] * row[ok, None]
        far_ = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
        lines.append(np.stack([np.interp(np.linspace(0, far_[-1], 60), far_, q[:, i]) for i in range(3)], 1))
    return middle + np.array(lines) @ turn.T


def mellow(p, times, closed=True):
    """Smooths a grid along its first axis."""
    for _ in range(times):
        q = np.concatenate([p[-1:], p, p[:1]]) if closed else np.concatenate([p[:1], p, p[-1:]])
        p = q[1:-1] * .5 + (q[:-2] + q[2:]) * .25
    return p


# --- The skirts, the coat and the belt -------------------------------------------

def skirts(s):
    """Two halves, with a slit in front and one behind."""
    c = S.put(at(0, -.014, S.BELT)) * [1, 1, 0]
    top, heights = 1.046, np.arange(1.044, .40, -.014)
    rows = np.array([0, .45, 1] if s.far else [0, .22, .45, .68, .87, 1])
    u = np.array([0, .10, .34, .62, .90, 1] if s.far else [0, .05, *np.linspace(.14, .86, 9), .95, 1])
    for name, middle in ("SkirtIvory", 0.), ("SkirtTeal", np.pi):
        turns = middle + np.radians(np.arange(-132, 133, 2.))
        way = np.stack([np.cos(turns), np.sin(turns), 0 * turns], -1)
        spots = np.broadcast_to(c, (len(heights), 1, 3)) + UP * heights[:, None, None]
        r = s.seen(s.tree(name), spots, way[None], .60)
        ok = ~np.isnan(r)
        first, last = (np.array([np.flatnonzero(row)[k] if row.any() else -1 for row in ok]) for k in (0, -1))
        some = first >= 0
        near, end = (np.interp(-heights, -heights[some], turns[k[some]]) for k in (first, last))
        for edge in near, end:  # It hangs lower behind. Where the front has ended, its edge goes straight on.
            jump = np.flatnonzero((np.abs(np.diff(edge)) > np.radians(5)) & (heights[1:] < .62))
            if len(jump):
                edge[jump[0] :] = edge[jump[0]]
        hem = np.array([heights[np.flatnonzero(col)[-1]] if col.any() else np.nan for col in ok.T])
        hem = known(hem[None])[0]
        hem = np.convolve(np.pad(hem, 3, "edge"), np.ones(7) / 7, "valid")
        soft = np.stack([np.roll(np.roll(np.where(ok, r, np.nan), i, 0), j, 1) for i in (-1, 0, 1) for j in (-3, -1, 0, 1, 3)])
        filled = ~np.isnan(soft)
        soft = np.where(filled.any(0), np.where(filled, soft, 0).sum(0) / np.maximum(filled.sum(0), 1), np.nan)
        soft = known(soft)
        p = np.empty((len(rows), len(u), 3))
        for i, t in enumerate(rows):
            z = np.full(len(u), top - .4 * t)
            for _ in range(12):
                a = np.interp(-z, -heights, near) * (1 - u) + np.interp(-z, -heights, end) * u
                inside = np.clip(a, near[-1] + .06, end[-1] - .06)
                z = z * .3 + .7 * (top - (top - np.interp(inside, turns, hem) - .006) * t)
            for j in range(len(u)):
                k = np.interp(-z[j], -heights, np.arange(len(heights)))
                lines = soft[int(k)] * (1 - k % 1) + soft[min(int(k) + 1, len(heights) - 1)] * (k % 1)
                far = np.interp(a[j], turns, lines) + (.024 * (0 < t) if s.far else .003 + .006 * t)
                p[i, j] = c + at(np.cos(a[j]) * far, np.sin(a[j]) * far, z[j])
        across = u
        if name == "SkirtTeal":  # In front it goes on under the ivory one, or one would look into the dark there.
            under = c + (p[:, 0] - c) @ np.array([[np.cos(.34), -np.sin(.34), 0], [np.sin(.34), np.cos(.34), 0], [0, 0, 1]]) * [.93, .93, 1]
            p, across = np.concatenate([under[:, None], p], 1), np.r_[.16, u]
        s.add(name, p, np.broadcast_to(c, p.shape) + p * [0, 0, 1], u=across, v=rows)


def coat(s):
    n = 8 if s.far else 16
    heights = [1.040, 1.18, 1.36, 1.47] if s.far else [1.040, 1.115, 1.20, 1.30, 1.40, 1.465, 1.500]
    a = np.linspace(0, TAU, n + 1) - np.pi / 2
    middle = S.put(np.array([at(0, -.014, z) for z in heights]))
    way = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    r = known(s.felt(s.tree("CoatIvory CoatTeal"), middle[:, None], way[None], .26))
    r[:, -1] = r[:, 0]
    p = swell(middle[:, None] + way[None] * (r + .002)[..., None])
    s.add("Coat", p[::-1], axis_of(p)[::-1], v=(1.500 - np.array(heights)[::-1]) / .460)


def belt(s):
    n = 8 if s.far else 18
    a = np.pi / 2 + np.linspace(0, TAU, n + 1)
    p = np.stack([S.put(S.waist(a, garb.OFF + .0045, drop)) for drop in (-.027, .027)])
    s.add("Belt", swell(p), axis_of(p))


# --- Arms --------------------------------------------------------------------------

def arms(s):
    for side, word in SIDES.items():
        shoulder, elbow, wrist = S.SHOULDER[side], S.ELBOW[side], S.WRIST[side]
        inner = unit(S.put(S.SHOULDER_REST[side] * [.3, 1, 1]) - shoulder)
        line = [shoulder + inner * .035, shoulder, elbow, wrist]
        back = S.HANDS[side].frame[1]
        if side == -1:
            n = 5 if s.far else 9
            shares = [.1, 1.45, 2.02, 2.45] if s.far else [.0, 1.25, 1.62, 1.90, 2.10, 2.28, 2.46]
            p = rings(s, s.tree("SleeveLeft"), between(line, shares), n, back)
            s.add("SleeveLeft", p, axis_of(p), v=(np.array(shares)) / 2.46)
            shares = [2.32, 2.93] if s.far else [2.31, 2.40, 2.62, 2.925]
            p = rings(s, s.tree("Bracer BracerPlate"), between(line, shares), n, back)
            s.add("Bracer", p, axis_of(p), v=(np.array(shares) - 2.31) / .62)
        else:
            n = 5 if s.far else 9
            shares = [.1, 1.45, 1.74] if s.far else [.0, 1.25, 1.48, 1.585, 1.665, 1.745]
            p = rings(s, s.tree("SleeveRight SleeveRoll"), between(line, shares), n, back)
            v = np.array(shares) / 1.80
            if not s.far:  # The roll of cloth ends round the arm.
                c = axis_of(p)[-1]
                p, v = np.vstack([p, [c + (p[-1] - c) * .72]]), np.r_[v, 1]
            s.add("SleeveRight", p, axis_of(p), v=v)
        hand(s, side, word, line)


def hand(s, side, word, line):
    """A fist. The right one comes with its bare arm."""
    frame = S.HANDS[side]
    along = [.060, .112] if s.far else [.022, .052, .082, .108]
    n = 5 if s.far else 9
    if side == 1:
        shares = [1.70, 2.0, 2.45, 2.95] if s.far else [1.68, 1.86, 2.0, 2.16, 2.42, 2.72, 2.95]
    else:
        shares = [2.90] if s.far else [2.89, 2.98]
    centres = np.vstack([between(line, shares), frame.world(np.stack([along, np.full(len(along), -.012), np.zeros(len(along))], 1))])
    v = np.linspace(0, 1, len(centres) + 1)
    if side == 1:
        far = np.r_[0, np.linalg.norm(np.diff(centres, axis=0), axis=1).cumsum()]
        v = np.r_[far / (far[-1] + .02), 1]
    # What a hand holds goes through it, so the lines must not begin beyond that.
    first = rings(s, s.tree(f"Hand{word}", .0036, .0010), centres, n, frame.frame[1], .100)
    for look in LOOKS.values():
        p = first
        end = np.broadcast_to(centres[-1] + frame.frame[0] * .012, p[0].shape)
        p = np.vstack([p, [end * .75 + p[-1] * .25]])
        s.add(f"Hand{word}{look}", p, np.vstack([axis_of(first), axis_of(first)[-1:]]), v=v)


# --- Legs --------------------------------------------------------------------------

# Rings of a boot in its own space: where their middle is, which way is ahead or up, and where
# they are in the texture. They turn round the ankle, from level to upright, and go to the toes.
RINGS = [((None, .372), (1, 0), 0), ((None, .300), (1, 0), .15), ((None, .225), (1, 0), .32), ((None, .150), (1, 0), .46), ((-.012, .085), (.123, .060), .57),
         ((-.012, .054), (.140, .106), .65), ((.028, .048), (.095, .091), .74), ((.112, .030), (0, 1), .85), ((.163, .026), (0, 1), .93), ((.194, .024), (0, 1), .985)]


def legs(s):
    for side, word in SIDES.items():
        hip, knee, foot = S.HIP[side], S.KNEE[side], S.FEET[side]
        ahead = at(np.sin(S.KNEES[side]), np.cos(S.KNEES[side]), 0)
        line = [hip, knee, foot.world(foot.middle(.395))]
        shares = np.array([.35, 1.05, 1.75] if s.far else [.12, .45, .72, .92, 1.10, 1.42, 1.85])
        p = rings(s, s.tree("Trouser" + word), between(line, shares), 5 if s.far else 9, -ahead)
        c = axis_of(p)
        slim = 1 - (.55 * ramp(p[..., 2:], .41, .53) if s.far else .20 * ramp(p[..., 2:], .50, .60))  # So that it stays under the skirt.
        s.add("Trouser" + word, c + (p - c) * slim, c, v=(shares - .12) / 1.73)
        n = 5 if s.far else 9
        a = np.linspace(0, TAU, n + 1) + np.pi
        heights = [.418, .352] if s.far else [.424, .392, .348]
        middle = foot.middle(np.array(heights))
        way = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
        r = known(s.felt(s.tree("Cuff" + word), foot.world(middle)[:, None], (way @ foot.frame)[None], .14))
        r[:, -1] = r[:, 0]
        p = swell(middle[:, None] + way[None] * (r + .001)[..., None])
        s.add("Cuff" + word, foot.world(p), foot.world(axis_of(p)))
        boot(s, side, word)


def boot(s, side, word):
    foot, tree = S.FEET[side], s.tree(f"Boot{word} Sole{word} Welt{word}")
    chosen = [RINGS[i] for i in ((0, 3, 5, 7, 9) if s.far else range(10))]
    every = [-180, -140, -106, -70, -34, 0, 34, 70, 106, 140, 180]
    around = np.radians([-180, -140, -60, 60, 140, 180] if s.far else every)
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
                    if not np.isnan(r).all():
                        angles[k] = np.sign(a) * fan[np.nanargmax(r * np.cos(fan - np.radians(134)))]
        ways = ahead * np.cos(angles)[:, None] + across * np.sin(angles)[:, None]
        r = known(s.seen(tree, foot.world(middle), ways @ foot.frame, .20)[None])[0]
        q = middle + ways * r[:, None]
        q[:, 2] = np.where(q[:, 2] < .012, np.maximum(q[:, 2], 0), q[:, 2])
        rows.append(q), c.append(np.broadcast_to(middle, q.shape))
    tip = at(-.0115, .2085, .022)
    rows.append(np.broadcast_to(tip, rows[0].shape)), c.append(c[-1])
    p = np.array(rows)
    shaft = sum(y is None for (y, _), *_ in chosen)
    p[:shaft] = swell(p[:shaft])
    s.add("Boot" + word, foot.world(p), foot.world(np.array(c)), u=np.interp(np.degrees(around), every, np.linspace(0, 1, len(every))), v=[*(v for *_, v in chosen), 1])


# --- Heads -------------------------------------------------------------------------

def world(q):
    """From the head's own space."""
    return hooded.place(q)


def hood(s):
    """From the edge round the face to the hem on the shoulders, along the lines that the cloth was made on."""
    n = 10 if s.far else 16
    rows = np.array([0, .34, .66, 1] if s.far else [0, .10, .26, .44, .62, .80, 1])
    _, m = hooded.stations(360)
    m = m[(np.arange(n) * 360 / n + 90 - .5).astype(int) % 360]  # From the crown on.
    paths = np.concatenate([world(m[:, :4]), S.put(m[:, 4:])], 1)
    line = np.stack([spline(path, 101)[(rows * 100).astype(int)] for path in paths], 1)
    low, high = S.put(at(0, -.030, 1.470)), world(at(0, -.016, .020))
    share = np.clip((line - low) @ (high - low) / ((high - low) @ (high - low)), 0, 1)[..., None]
    middle = low + (high - low) * share
    way = unit(line - middle)
    r = s.felt(s.tree("Hood HoodRim"), middle, way, .34, .006)
    rest = np.linalg.norm(line - middle, axis=-1)
    r = np.where(np.isnan(r) | (np.abs(r - rest) > .06), rest + .008, r)
    p = middle + way * (r + (.005 if s.far else .0015))[..., None]
    p, middle = (np.concatenate([x, x[:, :1]], 1) for x in (p, middle))
    s.add("Hood", p, middle, v=rows)


def heads(s):
    """The face inside the hood, with what hair there is round it."""
    for look in LOOKS.values():
        tree = s.tree(f"{look}:Head{look} {look}:Hair{look}", .0032, .0012)
        heights = [.056, -.006, -.040, -.090, -.150] if s.far else [.066, .034, .014, -.004, -.033, -.050, -.074, -.112, -.150]
        turns = np.array([-72, -30, 0, 30, 72] if s.far else [-86, -62, -40, -23, -10, 0, 10, 23, 40, 62, 86], float)
        a = np.radians(turns)
        rows = []
        for z in heights:
            c = at(0, -.012, z)
            way = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
            r = known(s.seen(tree, world(c), way @ S.HEAD_FRAME.T, .20)[None])[0]
            rows.append(c + way * (r + .0004)[:, None])
        p = np.array(rows)
        s.add("Head" + look, world(p), world(np.broadcast_to(at(0, -.012, -.04), p.shape)), u=.5 + .5 * np.sign(turns) * (np.abs(turns) / 86) ** .80, v=(.066 - np.array(heights)) / .216)


class Nothing:
    """Takes what the high-detail model is made of, and forgets it."""

    def __getattr__(self, name):
        return lambda *_, **__: None


def bill(s):
    grid = hooded.bill(*[Nothing()] * 4)
    rows, columns = ([0, 1], [-1, 0, 1]) if s.far else ([0, .30, .64, 1], [-1, -.5, 0, .5, 1])
    pick = lambda columns: np.array([[grid[int(round(v * 83)), int(round(30 + u * 30))] for u in columns] for v in rows])
    p = pick(columns)
    s.add("Bill", world(p + [0, 0, .003]), world(p - [0, 0, .5]), u=np.array(columns) * .5 + .5, v=rows)
    if not s.far:
        p = pick([-1, 0, 1])
        s.add("BillUnder", world(p - [0, 0, .002]), world(p + [0, 0, .5]), v=rows)
    root = at(0, -.118, .096)
    for i, (side, long, wide) in enumerate(((-.012, .37, .0210), (.030, .33, .0195), (-.050, .27, .0190))):  # As in hood.py.
        if s.far and i == 1:
            continue
        t = np.array([0, .40, 1] if s.far else [0, .14, .38, .68, 1])[:, None]
        way = unit(at(side * 1.6, -1., .34))
        line = root + at(side * .10, 0, 0) + way * long * t * (1 - .10 * t) + at(0, 0, -1.) * long * (.72 * t ** 2.1) + at(side, 0, 0) * t ** 2
        half = np.interp(t[:, 0], [0, .14, .38, .68, 1], [.25, .95, 1., .85, .10]) * wide * (1.9 if s.far else 1.08)
        across = at(1., 0, .1 * i)
        p = np.stack([line - across * half[:, None], line + across * half[:, None]], 1)
        s.add(f"Plume{i}", world(p), world(p - [0, 0, .5]), v=t[:, 0])


def cap(s):
    turns = np.array([-90, -40, 0, 45, 90, 135, 180, 220] if s.far else [-90, -77, -45, -10, 25, 60, 78, 90, 102, 120, 155, 190, 225, 257], float)
    c = world(at(0, -.020, .020))
    lines = draped(s, s.tree("Cap CapGold"), c, S.HEAD_FRAME, turns, 86, -30, far=.30)
    shares = [0, .55, 1] if s.far else [0, .24, .52, .80, 1]
    p = np.stack([lines[:, int(round(k * 59))] for k in shares])
    p[0] = p[0].mean(0)
    p = np.concatenate([p, p[:, :1]], 1)
    p = p + unit(p - c) * (.004 if s.far else .0015)
    s.add("Cap", p, c, u=(np.r_[turns, 270] + 90) / 360, v=shares)


# --- The quiver ----------------------------------------------------------------------

def on_back(q):
    turn, shift = creel.matrix()
    return np.asarray(q) @ turn.T + shift


def quiver(s):
    n = 7 if s.far else 13
    a = np.linspace(0, TAU, n + 1)
    shape = [(-.055, -.008), (.05, .004), (.52, .006), (1.0, .010)] if s.far else [(-.062, -.012), (-.012, .004), (.15, .006), (.34, .0065), (.56, .0065), (.80, .006), (.95, .006), (1.005, .010)]
    p = np.array([creel.around(np.full(n + 1, t), a, more) for t, more in shape])
    c = creel.LOW + creel.AXIS * (np.array([t for t, _ in shape]) * creel.LONG)[:, None]
    s.add("Creel", on_back(swell(p))[::-1], on_back(np.broadcast_to(c[:, None], p.shape))[::-1], v=(1.005 - np.array([t for t, _ in shape])[::-1]) / 1.067)
    q = np.array([creel.around(np.full(n + 1, .995), a, -.004), np.broadcast_to(creel.LOW + creel.AXIS * creel.LONG * .80, (n + 1, 3))])
    r = np.array([[.5], [0]])
    s.add("CreelInside", on_back(q), on_back(q + creel.AXIS), u=.5 + r * np.cos(a), v=.5 + r * np.sin(a), bake=not s.far)


def kite(s, name, c, way, across, shape, island):
    """A flat shape along a way: how far each row is, and half its width."""
    p = np.array([[c + way * y - across * w, c + way * y + across * w] for y, w in shape])
    y = np.array([y for y, _ in shape])
    s.add(name, p, p - np.cross(way, across) * .5, island, v=1 - (y - y[0]) / (y[-1] - y[0]))


def arrows(s):
    """A great bunch of pale feathers: each arrow is two sheets that cross."""
    for i, c, way, x, own in creel.bunch(17, .066, 8):
        out = own.uniform(.155, .245) - .0004 * i
        turned = own.uniform(0, 2)
        if i % 3 == 2 and i > 9 or s.far and i % 3:
            continue
        big = 2.1 if s.far else 1.15
        turn, _ = creel.matrix()
        start, way = on_back(c + way * (out - .20)), turn @ way
        x = turn @ x
        x, y = x * np.cos(turned) + np.cross(way, x) * np.sin(turned), np.cross(way, x * np.cos(turned) + np.cross(way, x) * np.sin(turned))
        island = "VaneTeal" if i % 3 == 0 else "VaneIvory"
        shape = [(.0, .008), (.09, .034), (.21, .012)] if s.far else [(-.02, .006), (.045, .010), (.120, .033), (.182, .026), (.200, .006)]
        for across in (x,) if s.far else (x, y):
            kite(s, "QuiverArrows", start, way, across, [(k, w * big) for k, w in shape], island)


def spindle(s, name, c, way, first, big=1., bake=False):
    """Cloth and pitch round the end of an arrow."""
    shape = [(-.066, .008), (-.030, .026), (.012, .003)] if s.far else [(-.068, .008), (-.050, .0215), (-.018, .0265), (.004, .016), (.016, .003)]
    y, r = np.array(shape).T
    p = tube(c + way * (y * big)[:, None], r * big, 3 if s.far else 5, first)
    s.add(name, p, axis_of(p), "FireTip", v=(y + .068) / .084, bake=bake)


def pitch_arrows(s):
    """The heads of burning arrows, each apart from the next one."""
    turn, _ = creel.matrix()
    for i, c, way, x, own in creel.bunch(13, .070, 9):
        out = own.uniform(.105, .180)
        if i in (1, 4, 7, 10) or s.far and i % 3:
            continue
        end, along = on_back(c + way * (out + .035 * (i % 3))), turn @ way
        spindle(s, "QuiverFires", end, along, turn @ x, 1.5 if s.far else 1.12)
        if not s.far:
            kite(s, "QuiverFires", end, along, turn @ x, [(-.26, .0065), (-.05, .0065)], "ArrowShaft")
    flames = [(0, .150, .030), (5, .115, .024), (8, .130, .026)]
    for i, c, way, x, own in creel.bunch(13, .070, 9):
        for k, long, wide in flames:
            if i == k and not (s.far and k):
                tongue(s, "QuiverFlames", on_back(c + way * .150), unit(at(.05 * k - .2, -.30, 1)), long * (1.3 if s.far else 1), wide * (1.6 if s.far else 1), k)


def tongue(s, name, base, way, long, wide, seed=0):
    """One flame: a pointed thing with a bend in it."""
    x = unit(np.cross(way, at(np.cos(seed * 2.1), np.sin(seed * 2.1), .1)))
    t, r, off = np.array([(0, .35, 0), (.30, 1., .0), (1, .0, .10)] if s.far else [(0, .45, 0), (.20, 1., .02), (.52, .66, .10), (.80, .28, .03), (1, .0, -.06)]).T
    line = np.asarray(base) + np.asarray(way) * (t * long)[:, None] + x * (off * long)[:, None]
    p = tube(line, np.maximum(r * wide, .0005), 3 if s.far else 4, x)
    s.add(name, p, axis_of(p), "Flame", v=1 - t)


# --- The cape and the straps --------------------------------------------------------------

BODY = .87  # Where the tips of the last feathers begin, as a share of the way down.


def cape(s):
    turns = np.arange(0, 360, 3.) - 90  # From behind, round by their right.
    c = S.put(at(0, -.020, 1.265))
    lines = draped(s, s.tree("Cape CapeBase"), c, np.eye(3), turns, 74, -50)
    lines = mellow(lines, 5)
    n = 12 if s.far else 20
    pick = lambda t, share: np.array([[np.interp(i % 120, np.arange(121), np.r_[lines[:, 0, k], lines[0, 0, k]]) for k in range(3)] for i in np.atleast_1d(t) * 120]) if share == 0 else \
        np.array([[np.interp(i % 120, np.arange(121), np.r_[lines[:, int(round(share * 59)), k], lines[0, int(round(share * 59)), k]]) for k in range(3)] for i in np.atleast_1d(t) * 120])
    columns = np.linspace(0, 1, n + 1)
    shares = [0, .45, .97] if s.far else [0, .16, .36, .56, .73, BODY]
    out = lambda p: unit((p - c) * [1, 1, .6])
    p = np.array([pick(columns, k) for k in shares])
    p[:, -1] = p[:, 0]
    p = p + out(p) * (np.array([.0, .010, .016])[:, None, None] if s.far else np.array([.0, .003, .004, .005, .005, .003])[:, None, None])
    s.add("Cape", p, c, u=columns, v=shares)
    count = 14 if s.far else 38
    for i in range(count):  # The tips of the last feathers.
        t = (i + .5) / count
        half = (.62 if s.far else .60) / count
        wild = np.sin(i * 2.4) * .5
        rows = [(BODY - .08 if not s.far else .90, half, .0), (.955 + .012 * wild if not s.far else 1., half * .92, .002), (1.03 + .018 * wild if not s.far else 1.08, half * .12, -.001)]
        q = []
        for share, w, lift in rows:
            inside = min(share, 1.)
            line = pick(np.array([t - w, t + w]), inside)
            if share > 1:
                line = line + (line - pick(np.array([t - w, t + w]), .92)) * (share - 1) / .08
            q.append(line + out(line) * (.006 + .005 * (i % 2) + lift + .010 * s.far))
        q = np.array(q)
        s.add("CapeTips", q, c, "Cape", u=np.array([[t - w, t + w] for _, w, _ in rows]).clip(0, 1), v=np.minimum([k for k, _, _ in rows], .995))
    if s.far:
        return
    n = 12
    a = np.linspace(0, TAU, n + 1)
    v, _ = s.arrays("CapeRim")
    middle = v.mean(0)
    turn = np.arctan2(v[:, 1] - middle[1], v[:, 0] - middle[0])
    line = np.array([v[np.abs((turn - k + np.pi) % TAU - np.pi) < .16].mean(0) for k in a])
    way = unit((line - middle) * [1, 1, 0])
    p = swell(np.stack([line + UP * .0115 - way * .002, line + way * .0085 - UP * .010]))
    s.add("CapeCollar", p, np.broadcast_to(middle - UP * .02, p.shape))


def straps(s):
    line = S.put(spline(np.array(garb.STRAP), 150))
    k = np.round(np.linspace(0, 1, 8 if s.far else 15) * 143 + 3).astype(int)
    out = slope(S.trunk, line[k])
    for name in "CapeStrap", "PlateStrap":
        r = known(s.felt(s.tree(name), line[k] - out * .03, out, .22, .004)[None])[0]
        c = line[k] - out * .03 + out * (r + (.007 if s.far else .003))[:, None]
        side = unit(np.cross(np.gradient(c, axis=0), out))
        wide = .024 if s.far else .0205
        p = np.stack([c - side * wide, c + side * wide], 1)
        s.add(name, p, p - out[:, None] * .5)


# --- The bow and an arrow ---------------------------------------------------------------------

THICK = 2.0, 1.32  # How much thicker the bow is in the game, far away and near.


def limb(s):
    big = THICK[not s.far]
    y, z, turn = S.limb(S.BOW.much)
    shares = np.array([.0, .16, .45, .74, .945] if s.far else [.084, .13, .23, .35, .48, .61, .73, .83, .90, .945])
    w, a, b = bow.section(np.minimum(shares, .90))
    slim = np.interp(shares, [0, .86, .90, .945], [1, 1, .9, .35])
    n = 4 if s.far else 6
    th = np.linspace(0, TAU, n + 1) + np.pi / 4 * s.far
    for end, name in ((1, "BowUpper"), (-1, "BowLower")):
        f = lambda m: np.interp(shares, S._s, m)
        c = np.stack([0 * shares, f(y), f(z) * end], -1)
        up = np.stack([0 * shares, np.cos(f(turn)), np.sin(f(turn)) * end], -1)
        p = c[:, None] + at(1, 0, 0) * (np.cos(th)[None] * (w * slim * big)[:, None])[..., None] + up[:, None] * (np.sin(th)[None] * np.where(np.sin(th) > 0, a[:, None], b[:, None]) * (slim * big)[:, None])[..., None]
        s.add(name, S.BOW.world(p), S.BOW.world(np.broadcast_to(c[:, None], p.shape)), "BowLimb", v=(.945 - shares) / .945, bake=end == 1)
    if s.far:
        return
    n = 6
    a = np.linspace(0, TAU, n + 1)
    p = np.array([[at(np.cos(i) * r, np.sin(i) * r, h) for i in a] for h, r in ((.092, .0245), (.0, .0225), (-.092, .0245))])
    s.add("BowGrip", S.BOW.world(p), S.BOW.world(p * [0, 0, 1]))
    top, low = at(0, *S.BOW.tip), at(0, S.BOW.tip[0], -S.BOW.tip[1])
    for name, end in (("StringUpper", top), ("StringLower", low)):
        q = np.array([end + at(0, -.0085, 0), at(0, -S.BRACE - .0085, S.REST)])
        p = tube(q, [.0042, .0042], 3, at(1, 0, 0))
        s.add(name, S.BOW.world(p), S.BOW.world(axis_of(p)), "String")


def arrow_space():
    """Where the arrow is that their right hand holds: its nock, and the matrix that turns +y along it."""
    nock, way = S.ARROW
    x = unit(np.cross(way, at(.1, .2, 1.)))
    return nock, np.stack([x, way, np.cross(x, way)], 1)


TIP = .775  # From the nock of an arrow to its point.


def arrow(s):
    nock, turn = arrow_space()
    place = lambda q: np.asarray(q, float) @ turn.T + nock
    if s.far:
        p = np.array([[at(-.0085, y, 0), at(.0085, y, 0)] for y in (0, .72)])
        s.add("ArrowShaft", place(p), place(p - [0, 0, .5]))
        kite(s, "ArrowVane", nock, turn[:, 1], turn[:, 0], [(.02, .030), (.06, .042), (.18, .008)], "VaneTeal")
        kite(s, "ArrowPoint", nock, turn[:, 1], turn[:, 0], [(.700, .024), (TIP + .01, .001)], "ArrowPoint")
        return
    y = np.array([0, .72])
    p = tube(np.stack([0 * y, y, 0 * y], -1), [.0085, .0085], 3, at(1, 0, 0))
    s.add("ArrowShaft", place(p), place(axis_of(p)))
    for i in range(3):
        a = np.pi / 2 + i * TAU / 3
        out = at(np.cos(a), 0, np.sin(a))
        t = np.array([0, .16, .5, 1])
        high = .0275 * np.interp(t, [0, .04, .16, .45, .80, 1], [.55, .90, 1.0, .86, .42, .02])
        q = np.array([[out * .004 + at(0, .036 + .135 * k, 0), out * (.0055 + h) + at(0, .036 + .135 * k - .014, 0)] for k, h in zip(t, high)])
        s.add("ArrowVane", place(q), place(q - np.cross(out, at(0, 1, 0)) * .5), f"ArrowVane{min(i, 1)}", v=t, bake=i < 2)
    for i, across in enumerate((at(1, 0, 0), at(0, 0, 1))):
        q = np.array([[at(0, y, 0) - across * w, at(0, y, 0) + across * w] for y, w in ((TIP - .070, .006), (TIP - .046, .0180 if i == 0 else .0090), (TIP + .004, .0004))])
        s.add("ArrowPoint", place(q), place(q - np.cross(across, at(0, 1, 0)) * .5), v=[0, .32, 1], bake=i == 0)


FLAME = .810  # How far the middle of the fire on a burning arrow is from its nock, as in build.py.


def burning(s):
    nock, turn = arrow_space()
    place = lambda q: np.asarray(q, float) @ turn.T + nock
    end, way = place(at(0, FLAME, 0)), turn[:, 1]
    spindle(s, "FireTip", end, way, turn[:, 0], 1.6 if s.far else 1.12, bake=not s.far)
    kite(s, "FireTip", end, way, turn[:, 0], [(-.12, .010), (-.05, .010)] if s.far else [(-.10, .008), (-.05, .008)], "ArrowShaft")
    # The flames go up and back from an arrow that lies on the string.
    for k, (lean, long, wide, back) in enumerate(((.95, .165, .030, .030), (.55, .125, .025, .045), (1.4, .110, .022, .012))[:1 if s.far else 3]):
        up = turn @ unit(at(.22 * (k - 1), -lean, 1.))
        tongue(s, "ArrowFlames", place(at(0, FLAME - back, 0)), up, long * (1.25 if s.far else 1), wide * (1.5 if s.far else 1), k + 1)


# --- What hangs from the belt -------------------------------------------------------------------

def hang(turn, drop, off):
    """A place on the belt in the pose: the point, which way is out, and to which side."""
    p, n, t = garb.hang(turn, drop, off)
    turn = S.frame_at(p)
    return S.put(p), turn @ n, turn @ t


def pot(s):
    how = trinkets.POT
    c, n, t = hang(how["turn"], how["low"] + .040, garb.OFF + how["off"])
    r = how["r"] * (1.10 if s.far else 1.03)
    a = np.linspace(0, TAU, (5 if s.far else 8) + 1)
    ring = t * np.cos(a)[:, None] + n * np.sin(a)[:, None]
    shape = [(-.060, .034), (-.010, 1.0 * r), (.040, .060)] if s.far else [(-.068, .030), (-.046, .050), (-.014, r), (.018, r * .97), (.040, .062)]
    p = np.array([c + UP * z + ring * w for z, w in shape])
    s.add("Pot", swell(p)[::-1], np.broadcast_to(c, p.shape)[::-1], v=(.040 - np.array([z for z, _ in shape])[::-1]) / .108)
    p = np.array([c + UP * .034 + ring * .060, np.broadcast_to(c + UP * .042, ring.shape)])
    k = np.array([[.5], [0]])
    s.add("PotCoals", p, np.broadcast_to(c, p.shape), u=.5 + k * np.cos(a), v=.5 + k * np.sin(a), bake=not s.far)
    top, m, _ = hang(how["turn"], .034, garb.OFF + .024)
    for w in (.5,) if s.far else (.5, .5 + TAU / 3, .5 + 2 * TAU / 3):
        q = c + (t * np.cos(w) + n * np.sin(w)) * r * .90 + UP * .040
        side = unit(np.cross(top - q, m)) * (.007 if s.far else .0045)
        p = np.array([[top - side, top + side], [q - side, q + side]])
        s.add("PotChain", p, p - m * .5, "String")
    for k, (x, y, long, wide) in enumerate(((.0, .0, .135, .030), (.022, .010, .095, .022), (-.022, -.012, .105, .023))[:1 if s.far else 3]):
        tongue(s, "PotFlames", c + UP * .030 + t * x + n * y, unit(at(.08 * k, -.12, 1)), long * (1.2 if s.far else 1), wide * (1.6 if s.far else 1), k + 3)


def pieces_of(s, name):
    """The middles of the separate pieces of an object, with how far they reach."""
    from bones import pieces
    v, t = s.arrays(name)
    label = pieces(len(v), t)
    return [(v[label == i].mean(0), np.linalg.norm(v[label == i] - v[label == i].mean(0), axis=1).max()) for i in range(label.max() + 1) if (label == i).sum() > 40]


def corks(s):
    found = sorted(pieces_of(s, "GearCorkFloat"), key=lambda x: -x[0][2])[:3]
    for i, (c, r) in enumerate(found):
        axis = unit(at(.5 - .3 * i, .1, .4 + .3 * i))
        t = np.array([-1.05, 0, 1.05] if s.far else [-1.05, -.55, .55, 1.05]) * r
        wide = np.array([.004, 1.1, .004] if s.far else [.10, .90, .90, .10]) * r
        p = swell(tube(c + axis * t[:, None], wide, 4 if s.far else 6, at(.2, .9, .1)))
        s.add("Corks", p, axis_of(p), "Cork", bake=i == 0)


def knife(s):
    p, n, t = hang(-62, 0, garb.OFF + .0058)
    c = p - UP * .045 + n * .016 - UP * .010
    down = unit(-UP + t * .24 + n * .06)
    wide = unit(t - down * (t @ down))
    shape = [(-.108, .016), (.165, .018)] if s.far else [(-.110, .0155), (-.012, .0150), (.0, .0215), (.110, .0185), (.170, .0040)]
    y, r = np.array(shape).T
    p = tube(c + down * y[:, None], r * (1.5 if s.far else 1.05), 3 if s.far else 4, wide, .62)
    s.add("Knife", p, axis_of(p), v=(y + .110) / .280)


def duck(s):
    p, n, t = garb.hang(156, 0, garb.OFF + .0058)  # As in trinkets.py.
    p = p - UP * .036
    c = p + n * .064 - UP * .098
    ahead = unit(t * -.86 + UP * .42 + n * .10)
    up = unit(UP * .9 + n * .35 - ahead * ((UP * .9 + n * .35) @ ahead))
    m = np.stack([np.cross(ahead, up), ahead, up], 1)
    turn = S.frame_at(c)
    place = lambda q: S.put(c) + np.asarray(q, float) @ (turn @ m).T
    n = 5 if s.far else 7
    a = np.linspace(0, TAU, n + 1)
    # Along it: where, how high its middle is, and half its width and height.
    shape = [(-.100, .018, .010, .006), (.0, .0, .046, .034), (.080, .006, .012, .012)] if s.far else \
        [(-.106, .018, .004, .004), (-.082, .014, .022, .013), (-.040, .002, .041, .031), (.012, -.001, .0455, .0335), (.052, .003, .034, .029), (.080, .006, .008, .010)]
    p = np.array([[at(np.cos(i) * w, y, z + np.sin(i) * h) for i in a] for y, z, w, h in shape])
    s.add("Duck", place(swell(p)), place(axis_of(p)), v=(np.array([y for y, *_ in shape]) + .106) / .186)
    shape = [(.052, .016, .020), (.076, .064, .026), (.080, .088, .004)] if s.far else [(.052, .014, .024), (.064, .040, .0185), (.076, .060, .0235), (.080, .078, .0180), (.080, .088, .003)]
    line = np.array([at(0, y, z) for y, z, _ in shape])
    p = tube(line, [r for *_, r in shape], 4 if s.far else 6, at(0, 1, 0))
    s.add("DuckHead", place(p), place(axis_of(p)))
    p = np.array([[at(-.011, .094, .062), at(0, .094, .072), at(.011, .094, .062)], [at(-.009, .126, .060), at(0, .127, .063), at(.009, .126, .060)]])
    s.add("DuckBill", place(p), place(p - [0, 0, .5]))


def net(s):
    angles = np.linspace(76, -8, 41)
    line = np.array([garb.hang(a, .046 + .016 * np.sin((a - 34) / 42 * np.pi / 2) ** 2, garb.OFF + .036)[0] for a in angles])  # As in trinkets.py.
    line = S.put(line)
    k = np.array([0, 20, 40] if s.far else [0, 3, 10, 20, 30, 37, 40])
    r = np.array([.020, .046, .020] if s.far else [.008, .036, .0415, .0425, .0415, .036, .008])
    p = swell(tube(line[k], r, 5 if s.far else 7, UP))
    s.add("Net", p, axis_of(p), v=k / 40)


def coil(s):
    p, n, t = hang(36, 0, garb.OFF + .0058)
    c = p - UP * .034 + n * .018 - UP * .062
    k = 6 if s.far else 11
    a = np.linspace(0, TAU, k + 1) + np.pi / 2
    r = .053
    line = c + n * .004 + t * (np.cos(a) * r * .74)[:, None] + UP * (np.sin(a) * r * 1.18)[:, None]
    way = unit(line - c - n * .004)
    big = .016 if s.far else .0125
    p = np.stack([line - way * big, line + n * big * 1.1, line + way * big], 1)
    s.add("Coil", p, p - n * .5, v=np.linspace(0, 1, k + 1), u=[0, .5, 1])
    q, m, u = hang(14, .060, garb.OFF + .024)
    z = np.array([.024, -.024] if s.far else [.022, .014, -.014, -.022])
    wide = np.array([.018, .018] if s.far else [.006, .0180, .0180, .006])
    p = tube(q + UP * z[:, None], wide, 3 if s.far else 5, u)
    s.add("CoilCork", p, axis_of(p))


# --- Ford Plate -----------------------------------------------------------------------------

def cuirass(s):
    """A breastplate and a backplate, as one ring."""
    turns = np.radians([-90, -52, -20, 10, 40, 68, 90, 112, 140, 170, 200, 232, 270] if s.far else
                       [-90, -66, -46, -28, -8, 12, 30, 46, 62, 78, 90, 102, 118, 134, 150, 168, 188, 208, 226, 246, 270])
    way = np.stack([np.cos(turns), np.sin(turns), 0 * turns], -1)

    def surface(z):
        p = at(0, -.014, 0) + UP * np.broadcast_to(z, turns.shape)[:, None] + way * .11
        for _ in range(24):
            p = p + way * ((.0022 - riverplate.cuirass(p)) * .8)[..., None]
        return p

    heights = np.linspace(1.10, 1.475, 151)
    inside = []
    for z in heights:
        p = surface(z)
        q = p + at(0, 1, 0) * np.where(np.sin(turns) > 0, 1, -1)[:, None] * (np.abs(np.sin(turns)) < .22)[:, None] * .03
        inside.append((np.minimum(riverplate.cut(q, True), riverplate.cut(q, False)) < .001) | (z < 1.20))
    top = heights[np.maximum(np.argmin(np.vstack([inside, np.zeros((1, len(turns)), bool)]), 0) - 1, 0)]
    low = riverplate.bottom(surface(1.10)) - .001
    share = [0, .5, 1] if s.far else [0, .06, .32, .64, 1]
    p = np.array([surface(low + (top - low) * k) for k in share])
    c = np.array([at(0, -.014, 0) + UP * (low + (top - low) * k)[:, None] for k in share])
    v = np.array(share) * .95
    if not s.far:  # Its upper edge is folded in, so that it has a thickness.
        p, c, v = np.vstack([p, [p[-1] - way * .012 - UP * .003]]), np.vstack([c, c[-1:]]), np.r_[v, 1]
    s.add("Cuirass", on_back(swell(p, .8)), on_back(c), u=(turns + np.pi / 2) / TAU, v=1 - v)
    tree = s.tree("CuirassStraps")
    for e in SIDES:
        line = spline([(e * .086, .130, 1.418), (e * .085, .090, 1.480), (e * .083, .020, 1.516), (e * .082, -.040, 1.524), (e * .084, -.105, 1.488), (e * .086, -.138, 1.425)], 41)  # As in riverplate.py.
        k = np.array([2, 20, 38] if s.far else [2, 10, 18, 26, 34, 39])
        out = unit((line - at(e * .084, -.010, 1.40))[k] * [0, 1, 1])
        r = known(s.felt(tree, on_back(line[k] - out * .05), out @ creel.matrix()[0].T, .16, .004)[None])[0]
        q = line[k] - out * .05 + out * (r + .002)[:, None]
        p = np.stack([q - at(.0165, 0, 0), q + at(.0165, 0, 0)], 1)
        s.add("ShoulderStrap", on_back(p), on_back(p - out[:, None] * .5), bake=e == 1)


def pieces_on_limbs(s):
    spaces = riverplate.spaces()
    turn, shift = spaces["shoulder"]
    c, hinge = at(-.012, 0, -.016), at(.060, -.002, .088)
    up = unit(hinge - c)  # It opens from its hinge, over the shoulder.
    ahead = at(0, 1, 0)
    out = unit(np.cross(ahead, up))
    out = out * np.sign(out @ at(-1, 0, 0))
    turns = [-80, -28, 28, 80] if s.far else [-88, -58, -29, 0, 29, 58, 88]
    lines = draped(s, s.tree("Shell ShellGold"), shift + turn @ c, turn @ np.stack([out, ahead, up], 1), turns, 84, -70, far=.30)
    share = np.array([0, .5, 1.] if s.far else [0, .26, .54, .80, 1.])
    p = np.stack([lines[:, int(round(k * 59))] for k in share])
    p = p + unit(p - shift - turn @ c) * (.004 if s.far else .001)
    s.add("Shell", p, shift + turn @ c, v=share)
    turn, shift = spaces["arm"]
    a = np.radians([100, 180, 260] if s.far else [84, 116, 148, 180, 212, 244, 276])
    way = np.stack([np.cos(a), np.sin(a), 0 * a], -1)
    for i, far in enumerate((.146, .186)):
        z = np.array([-far + .011, -far - .031])[:, None] + .0136 * np.maximum(-np.cos(a), 0)
        middle = np.stack([0 * z, 0 * z, z], -1)
        r = known(s.felt(s.tree("Lames LamesGold"), middle @ turn.T + shift, (way @ turn.T)[None], .16, .003))
        p = middle + way[None] * (r + .001)[..., None]
        s.add(f"Lame{i}", p @ turn.T + shift, middle @ turn.T + shift)
    for side, word in SIDES.items():
        turn, shift = spaces["shin" + word]
        tree = s.tree(f"Shin{word} ShinGold{word}")
        a = np.radians([-74, -30, 30, 74] if s.far else [-76, -40, 0, 40, 76])
        way = np.stack([np.sin(a), np.cos(a), 0 * a], -1)
        for name, rows in (("Shin", [.070, .240] if s.far else [.064, .150, .222, .250]), ("Knee", [.360, .418, .462] if s.far else [.358, .386, .420, .456, .476])):
            z = np.array(rows)
            narrow = np.ones(len(z)) if name == "Shin" else np.interp(z, [.358, .42, .476], [.80, 1.08, .55])
            ways = np.stack([np.sin(a[None] * narrow[:, None]), np.cos(a[None] * narrow[:, None]), 0 * a[None] * narrow[:, None]], -1)
            middle = np.stack([0 * z, 0 * z, z], -1)[:, None]
            r = known(s.felt(tree, middle @ turn.T + shift, ways @ turn.T, .16, .004))
            p = middle + ways * (r + .002)[..., None]
            s.add(name + word, p[::-1] @ turn.T + shift, np.broadcast_to(middle, p.shape)[::-1] @ turn.T + shift, v=(z[-1] - z[::-1]) / (z[-1] - z[0]))


# --- All of them -------------------------------------------------------------------------------

def build(high, far):
    s = Shapes(high, far)
    for make in (skirts, coat, belt, arms, legs, hood, heads, bill, cap, quiver, arrows, pitch_arrows, cape, straps, limb, arrow, burning, pot, corks, knife, duck, net, coil, cuirass, pieces_on_limbs):
        make(s)
    return s.made


SHARED = ["SkirtIvory", "SkirtTeal", "Coat", "Belt", "SleeveLeft", "SleeveRight", "Bracer", *(x + s for s in SIDES.values() for x in ("Trouser", "Boot", "Cuff")), "Hood", "Bill", "BillUnder", "Plume0", "Plume1", "Plume2",
          "Creel", "CreelInside", "BowUpper", "BowLower", "BowGrip", "StringUpper", "StringLower", "ArrowShaft", "ArrowVane"]
OWN = {"Corks": "Corks Knife", "Duck": "Duck DuckHead DuckBill Knife", "Net": "Net", "Coil": "Coil CoilCork Knife"}
CAPE = ["Cape", "CapeTips", "CapeCollar", "CapeStrap"]
PLATE = ["Cuirass", "ShoulderStrap", "PlateStrap", "Shell", "Lame0", "Lame1", "Cap", *(x + s for s in SIDES.values() for x in ("Shin", "Knee"))]
ARROWS = {False: ["QuiverArrows", "ArrowPoint"], True: ["QuiverFires", "QuiverFlames", "FireTip", "ArrowFlames", "Pot", "PotCoals", "PotChain", "PotFlames"]}


def worn(look, pitch, plate):
    """The shapes that one of them is made of."""
    x = LOOKS[look]
    return SHARED + OWN[look].split() + [n + x for n in ("Head", "HandRight", "HandLeft")] + ARROWS[pitch] + (PLATE if plate else CAPE)
