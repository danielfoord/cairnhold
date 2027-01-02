"""How the Marshal's armour is made: plates that are fitted to his body as grids of quads, with
Multires and Solidify modifiers, and their gilded edges, rivets and straps."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from human import BODY
from kit import Shader, noise, unit
from tools import mesh_object, mine, normals, note, points, ramp, sculpt, uv_of_points

MIRROR = np.array([-1., 1, 1])


class Fit:
    """The body that armour goes on. Angles are in degrees, from the front of an axis."""

    def __init__(self, base):
        f = base.f[(base.f < BODY).all(1)]
        self.tree = BVHTree.FromPolygons(base.v[:BODY].tolist(), f.tolist())
        self.bones = base.bones

    def frame(self, a, b, front):
        z = unit(np.asarray(b, float) - a)
        y = unit(np.asarray(front, float) - z * (np.asarray(front, float) @ z))
        return np.cross(y, z), y, z

    def around(self, a, b, front, cap, low=-.35, high=1.35, soft=(5, 3), bend=None):
        """How far the skin is from an axis, by angle and share of the way along it, smoothed."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        x, y, z = self.frame(a, b, front)
        turns, steps = 72, 70
        t = np.linspace(low, high, steps)
        r = np.empty((steps, turns))
        for i, s in enumerate(t):
            c = a + (b - a) * s + (bend(s) if bend else 0)
            for j, w in enumerate(np.arange(turns) * 2 * np.pi / turns):
                way = y * np.cos(w) + x * np.sin(w)
                hit = self.tree.ray_cast(Vector(c), Vector(way), cap)
                r[i, j] = hit[3] if hit[0] is not None else cap
        for _ in range(soft[0]):
            r = r * .5 + (np.roll(r, 1, 1) + np.roll(r, -1, 1)) * .25
        for _ in range(soft[1]):
            p = np.pad(r, ((1, 1), (0, 0)), "edge")
            r = p[1:-1] * .5 + (p[:-2] + p[2:]) * .25

        def far(s, turn):
            i = np.clip((np.asarray(s, float) - low) / (high - low) * (steps - 1), 0, steps - 1.001)
            j = (np.asarray(turn, float) / 360 * turns) % turns
            i0, j0 = np.floor(i).astype(int), np.floor(j).astype(int) % turns
            u, w, j1 = i - i0, j - np.floor(j), (j0 + 1) % turns
            return (r[i0, j0] * (1 - u) + r[i0 + 1, j0] * u) * (1 - w) + (r[i0, j1] * (1 - u) + r[i0 + 1, j1] * u) * w

        def wrap(turn, s, off):
            """A point for each angle and share, `off` from the skin."""
            turn, s = np.broadcast_arrays(np.asarray(turn, float), np.asarray(s, float))
            w = np.radians(turn)[..., None]
            c = a + (b - a) * s[..., None]
            if bend:
                c = c + np.stack([np.stack([bend(k) for k in row]) for row in s])
            return c + (y * np.cos(w) + x * np.sin(w)) * (far(s, turn) + off)[..., None]

        return wrap


def grid(turns, lows, highs, rows, power=1.):
    """Angles and shares of a patch: `lows` and `highs` are its edges at each of the angles."""
    turns = np.asarray(turns, float)
    v = np.linspace(0, 1, rows)[:, None] ** power
    lows, highs = np.broadcast_to(lows, turns.shape), np.broadcast_to(highs, turns.shape)
    return np.broadcast_to(turns, (rows, len(turns))), lows + (highs - lows) * v


def dome(c, out, up, size, over, across, rows, columns):
    """Part of an egg. It bends over the top from `up` towards `out`, by the angles `over`, and
    `across` is how far it goes to both sides."""
    out = unit(np.asarray(out, float))
    up = unit(np.asarray(up, float) - out * (np.asarray(up, float) @ out))
    side = np.cross(out, up)
    a = np.radians(np.linspace(*over, rows))[:, None]
    b = np.radians(np.linspace(*across, columns))[None]
    return np.asarray(c) + size[0] * (np.sin(a) * np.cos(b))[..., None] * out + size[1] * (np.cos(a) * np.cos(b))[..., None] * up + size[2] * np.broadcast_to(np.sin(b), (rows, columns))[..., None] * side


# --- Materials -----------------------------------------------------------------------------

def _edge(s):
    """How far a point of a plate is from its nearest edge, and how far along that it is, in metres."""
    at = s.node("SeparateXYZ", {0: s.node("Attribute", attribute_name="size").outputs["Vector"]}).outputs
    span = s.node("SeparateXYZ", {0: s.node("Attribute", attribute_name="span").outputs["Vector"]}).outputs
    m = s.math
    across = m("MINIMUM", at[0], m("SUBTRACT", span[0], at[0]))
    along = m("MINIMUM", at[1], m("SUBTRACT", span[1], at[1]))
    side = m("LESS_THAN", across, along)
    run = m("ADD", m("MULTIPLY", at[1], side), m("MULTIPLY", at[0], m("SUBTRACT", 1., side)))
    return m("MINIMUM", across, along), run


def steel(name="Marshal Steel", color=(.50, .53, .56), rough=(.19, .33), etched=True, worn=1.):
    s = Shader(name)
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    m = s.math
    wear, blotch = s.noise(rest, 60, 7), s.noise(rest, 9, 5)
    scratch = s.noise(rest, 320, 3, (1, .06, .5))
    c = s.mix(s.ramp(blotch, (.35, 0.), (.70, 1.)), tuple(x * .95 for x in color), color)
    c = s.mix(s.ramp(wear, (.60, 0.), (.80, .30 * worn)), c, (.24, .215, .19))
    r = s.mix(s.ramp(wear, (.35, 0.), (.70, 1.)), (rough[0],) * 3, (rough[1],) * 3)
    r = s.mix(s.ramp(scratch, (.60, 0.), (.72, .45 * worn)), r, (.55,) * 3)
    height = m("MULTIPLY", s.noise(rest, 75, 4), .0006 * worn)
    if etched:
        edge, run = _edge(s)
        band = m("DIVIDE", m("SUBTRACT", edge, .0125), .0062)  # From -1 to 1 across the border.
        inside = m("LESS_THAN", m("ABSOLUTE", band), 1.)
        swing = m("MULTIPLY", m("SINE", m("MULTIPLY", run, 260.)), .58)
        line = lambda way: m("LESS_THAN", m("ABSOLUTE", m("SUBTRACT", band, m("MULTIPLY", swing, way))), .20)
        braid = m("MAXIMUM", line(1.), line(-1.))
        rails = m("GREATER_THAN", m("ABSOLUTE", band), .86)
        gold = m("MULTIPLY", m("MAXIMUM", braid, rails), inside)
        ground = m("MULTIPLY", m("SUBTRACT", 1., gold), inside)
        c = s.mix(ground, c, (.060, .062, .066))
        r = s.mix(ground, r, (.52,) * 3)
        c = s.mix(gold, c, (.78, .50, .185))
        height = m("ADD", height, m("MULTIPLY", ground, -.00045))
    dirt = s.ramp(s.cavity(.018), (.10, .80 * worn), (.62, 0.))
    c = s.mix(dirt, c, (.055, .042, .032))
    r = s.mix(dirt, r, (.62,) * 3)
    s.set(Base_Color=c, Metallic=s.mix(dirt, (1.,) * 3, (.35,) * 3), Roughness=r)
    s.bump(height, 1., .9)
    return s.m


def brass(name="Marshal Gold", color=(.80, .505, .175)):
    s = Shader(name)
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    wear = s.noise(rest, 130, 6)
    c = s.mix(s.ramp(wear, (.35, 0.), (.72, 1.)), color, tuple(x * .62 for x in color))
    dirt = s.ramp(s.cavity(.007), (.15, .85), (.75, 0.))
    c = s.mix(dirt, c, (.070, .040, .018))
    s.set(Base_Color=c, Metallic=1., Roughness=s.mix(s.ramp(wear, (.3, 0.), (.75, 1.)), (.20,) * 3, (.42,) * 3))
    s.bump(s.noise(rest, 420, 4), .00022, .8)
    return s.m


def leather(name="Marshal Leather", color=(.082, .036, .018), rough=.48, grain=520):
    s = Shader(name)
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    blotch, fine = s.noise(rest, 24, 6), s.noise(rest, grain, 4)
    c = s.mix(s.ramp(blotch, (.30, 0.), (.75, 1.)), tuple(x * .55 for x in color), tuple(x * 1.5 for x in color))
    c = s.mix(s.ramp(s.cavity(.010), (.15, .8), (.7, 0.)), c, tuple(x * .15 for x in color))
    s.set(Base_Color=c, Roughness=s.mix(blotch, (rough - .12,) * 3, (rough + .16,) * 3), Specular_IOR_Level=.45)
    s.bump(fine, .0006, .8)
    return s.m


def mail(name="Marshal Mail", size=.0062, scale=1.):
    """Rows of rings that hang in each other. `scale` is metres for the whole width of the UV map."""
    s = Shader(name)
    mine(s.m)
    m = s.math
    uv = s.node("SeparateXYZ", {0: s.node("UVMap").outputs[0]}).outputs
    x, y = m("MULTIPLY", uv[0], scale / size), m("MULTIPLY", uv[1], scale / (size * .72))
    height = None
    for shift in (0., 1.):
        row = m("FLOOR", m("ADD", m("MULTIPLY", y, .5), shift * .5))
        cy = m("SUBTRACT", m("ADD", y, shift), m("ADD", m("MULTIPLY", row, 2.), 1.))  # From -1 to 1.
        px = m("ADD", x, shift * .5)
        cx = m("SUBTRACT", m("FRACT", px), .5)
        far = m("SQRT", m("ADD", m("POWER", m("MULTIPLY", cx, 1.72), 2.), m("POWER", m("MULTIPLY", cy, .74), 2.)))
        ring = m("SUBTRACT", 1., m("POWER", m("DIVIDE", m("SUBTRACT", far, .62), .235), 2.))
        lean = m("MULTIPLY", cx, .9 if shift else -.9)  # Each passes over one neighbour and under the other.
        ring = m("ADD", m("MAXIMUM", ring, 0.), m("MULTIPLY", m("GREATER_THAN", ring, 0.), m("ADD", lean, .2)))
        height = ring if height is None else m("MAXIMUM", height, ring)
    solid = s.ramp(height, (.08, 0.), (.35, 1.))
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    tone = s.mix(s.noise(rest, 40, 5), (.26, .27, .285), (.46, .47, .48))
    c = s.mix(solid, (.012, .011, .010), tone)
    c = s.mix(s.ramp(s.cavity(.020), (.10, .8), (.65, 0.)), c, (.020, .016, .012))
    s.set(Base_Color=c, Metallic=s.mix(solid, (0.,) * 3, (1.,) * 3), Roughness=s.mix(solid, (.8,) * 3, (.34,) * 3))
    s.bump(height, size * .34, 1.)
    return s.m


# --- Making objects --------------------------------------------------------------------------

def tie(ob, bones):
    """Which bones it goes with, and how much."""
    for name, w in bones.items():
        ob.vertex_groups.new(name=name).add(list(range(len(ob.data.vertices))), float(w), "REPLACE")


def quads_of(rows, columns, closed=False):
    i = np.arange(rows - 1)[:, None] * columns
    j = np.arange(columns if closed else columns - 1)[None]
    k = (j + 1) % columns
    return np.stack([i + j, i + k, i + columns + k, i + columns + j], -1).reshape(-1, 4)


def sheet(name, p, out, material, bones, levels=3, detail=None, thick=.0026, where="SOURCE_HIGH", kind="plate"):
    """A grid of points as an object. `out` is a point inside of it, or ways that are out."""
    rows, columns = p.shape[:2]
    f = quads_of(rows, columns)
    flat = p.reshape(-1, 3)
    mid = flat[f].mean(1)
    face = np.cross(flat[f[:, 1]] - flat[f[:, 0]], flat[f[:, 3]] - flat[f[:, 0]])
    away = mid - out if np.ndim(out) == 1 else np.asarray(out).reshape(-1, 3)[f].mean(1)
    flip = (face * away).sum() < 0
    du = np.concatenate([np.zeros((rows, 1)), np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), 1)], 1)
    dv = np.concatenate([np.zeros((1, columns)), np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2), 0)], 0)
    wide, long = du[:, -1].max(), dv[-1].max()
    big = max(wide, long)
    a, b = np.meshgrid(np.linspace(0, 1, columns) * wide / big, np.linspace(0, 1, rows) * long / big)
    uv = .01 + .98 * np.stack([a, b], -1).reshape(-1, 2)
    if flip:
        f = f[:, ::-1]
    ob = mesh_object(name, flat, f, where, material, uv[f])
    ob["kind"], ob["metres"], ob["grid"] = kind, big / .98, (rows, columns)
    note(ob.data, "rest", flat)
    note(ob.data, "size", np.stack([du, dv, 0 * du], -1).reshape(-1, 3))
    note(ob.data, "span", np.stack([np.broadcast_to(du[:, -1:], du.shape), np.broadcast_to(dv[-1:], dv.shape), 0 * du], -1).reshape(-1, 3))
    tie(ob, bones)
    if levels:
        sculpt(ob, levels, lambda q, n, mesh: detail(Fine(q, n, mesh)) if detail else np.zeros(len(q)))
    return ob


class Fine:
    """The finest points of a plate: where they are, and how far in from its edges."""

    def __init__(self, p, n, mesh):
        self.p, self.n = p, n
        read = lambda name: self._read(mesh, name)
        self.at, self.span = read("size")[:, :2], read("span")[:, :2]
        self.u, self.v = (self.at / np.maximum(self.span, 1e-6)).T
        inside = np.minimum(self.at, self.span - self.at)
        self.edge = np.maximum(inside.min(1), 0)

    @staticmethod
    def _read(mesh, name):
        a = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.attributes[name].data.foreach_get("vector", a)
        return a.reshape(-1, 3).astype(float)


def beaten(f, much=1.):
    """What the hammer left, and the raised line inside of the etched border."""
    d = (noise(f.p, 48) - .5) * .0006 * much + (noise(f.p + 4., 15) - .5) * .0013 * much
    d = d - .0022 * much * np.clip(noise(f.p + 9., 26) - .76, 0, 1) * 4
    return d + .0013 * np.exp(-((f.edge - .0215) / .0022) ** 2)


def tube(line, radius, sides=8, closed=False, flat=None, tip=True):
    """A ring of points for each point of a line, as a grid. `flat` is a way in which it's squashed, and how much."""
    line = np.asarray(line, float)
    way = unit(np.gradient(line, axis=0) if not closed else np.roll(line, -1, 0) - np.roll(line, 1, 0))
    if flat is not None:
        x = np.broadcast_to(np.asarray(flat[0], float), line.shape)
        x = unit(x - way * (x * way).sum(1, keepdims=True))
    else:
        x = np.zeros_like(line)
        first = np.eye(3)[np.argmin(np.abs(way[0]))]
        x[0] = unit(first - way[0] * (first @ way[0]))
        for i in range(1, len(line)):
            x[i] = unit(x[i - 1] - way[i] * (x[i - 1] @ way[i]))
    y = np.cross(way, x)
    a = np.arange(sides) / sides * 2 * np.pi
    r = np.broadcast_to(np.asarray(radius, float), len(line)).copy()
    if tip and not closed:  # Round ends.
        line = np.vstack([line[:1] - way[:1] * r[0] * .5, line, line[-1:] + way[-1:] * r[-1] * .5])
        x, y = (np.vstack([q[:1], q, q[-1:]]) for q in (x, y))
        r = np.r_[r[0] * .45, r, r[-1] * .45]
    k = flat[1] if flat is not None else 1.
    return line[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * x[:, None] * k + np.sin(a)[None, :, None] * y[:, None])


class Bits:
    """Small things that are one object: edges, rivets, straps. Each has its own strip of the UV map."""

    def __init__(self):
        self.v, self.f, self.strips, self.shapes, self.count = [], [], [], [], 0

    def add(self, p, closed=False, loop=False):
        """A grid of points. `closed` joins its columns into a tube, and `loop` its last row to the first."""
        rows, columns = p.shape[:2]
        f = quads_of(rows + loop, columns, closed) % (rows * columns)
        g = np.stack(np.meshgrid(np.arange(columns - (not closed)), np.arange(rows + loop - 1)), -1).reshape(-1, 2)
        square = np.stack([g, g + [1, 0], g + [1, 1], g + [0, 1]], 1) / [columns - (not closed), rows + loop - 1]
        self.v.append(p.reshape(-1, 3))
        self.f.append(f + self.count)
        self.strips.append(square)
        self.shapes += [rows, columns]
        self.count += rows * columns

    def line(self, line, radius, sides=8, loop=False, flat=None):
        self.add(tube(line, radius, sides, loop, flat), True, loop)

    def knob(self, c, n, size, high=.6, sides=8):
        n = unit(np.asarray(n, float))
        x = unit(np.cross(n, [.3, .5, .81]))
        y = np.cross(n, x)
        a = np.arange(sides) / sides * 2 * np.pi
        rows = [(1.02, -.15), (1., .25), (.72, .78), (.30, 1.), (.02, 1.02)]
        self.add(np.stack([np.asarray(c) + size * (r * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y) + h * high * n) for r, h in rows]), True)

    def build(self, name, material, bones=None, smooth=2, where="SOURCE_HIGH", kind="detail"):
        v, f = np.concatenate(self.v), np.concatenate(self.f)
        tall = 1 / len(self.strips)
        uv = [np.stack([.005 + .99 * s[..., 1], (i + .06 + .88 * s[..., 0]) * tall], -1) for i, s in enumerate(self.strips)]
        ob = mesh_object(name, v, f, where, material, np.concatenate(uv))
        ob["kind"], ob["shapes"] = kind, self.shapes  # Rows and columns of each thing, in the order of its points.
        note(ob.data, "rest", v)
        if bones:
            tie(ob, bones)
        if smooth:
            m = ob.modifiers.new("Subdivision", "SUBSURF")
            m.levels, m.render_levels = 1, smooth
        return ob


def finest(ob):
    """The finest points of an object with its modifiers, as they are now."""
    levels = {m.name: m.levels for m in ob.modifiers if hasattr(m, "levels")}
    for m in ob.modifiers:
        if m.type == "MULTIRES":
            m.levels = m.total_levels
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    found = points(mesh), normals(mesh), uv_of_points(mesh)
    bpy.data.meshes.remove(mesh)
    for name, much in levels.items():
        ob.modifiers[name].levels = much
    return found


def rims(ob, sides="lrbt", step=.010):
    """Lines along the edges of a plate, with the way that is out at each point: left, right, bottom, top."""
    p, n, uv = finest(ob)
    found = {}
    low, high = uv.min(0), uv.max(0)
    for side in sides:
        axis, end = {"l": (0, low), "r": (0, high), "b": (1, low), "t": (1, high)}[side]
        on = np.flatnonzero(np.abs(uv[:, axis] - end[axis]) < 1e-4)
        on = on[np.argsort(uv[on, 1 - axis])]
        line, out = p[on], n[on]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = np.linspace(0, s[-1], max(int(s[-1] / step), 4) + 1)
        found[side] = np.stack([np.interp(at, s, line[:, i]) for i in range(3)], 1), unit(np.stack([np.interp(at, s, out[:, i]) for i in range(3)], 1))
    return found


class Smith:
    """Makes plates with gilded edges on one side of the body or the middle, and mirrors those of a side."""

    def __init__(self, metal, gold):
        self.metal, self.gold = metal, gold
        self.made = []

    def plate(self, name, p, out, bones, sides="lrbt", levels=3, detail=beaten, rim=.0036, rivets=(), pair=True, thick=.0026, more=None):
        """`rivets` are shares of the width and the length, and `more(bits, ob)` adds other small things."""
        for side in (("r", "l") if pair else ("",)):
            turn = MIRROR if side == "l" else 1.
            q = p * turn
            o = np.asarray(out, float) * turn
            tied = {k.replace("*", side): w for k, w in bones.items()}
            full = name + ("_" + side.upper() if side else "")
            ob = sheet("Marshal_" + full, q, o, self.metal, tied, levels, detail, thick)
            bits = Bits()
            if sides:
                for line, n in rims(ob, sides).values():
                    bits.line(line - n * rim * .15, rim, 6)
            if len(rivets):
                fp, fn, fuv = finest(ob)
                low, high = fuv.min(0), fuv.max(0)
                for u, v in rivets:
                    i = np.linalg.norm(fuv - low - (high - low) * [u, v], axis=1).argmin()
                    bits.knob(fp[i], fn[i], .0052)
            if more:
                more(bits, ob)
            s = ob.modifiers.new("Solidify", "SOLIDIFY")
            s.thickness, s.offset = thick, -1.
            if bits.v:
                trim = bits.build("Marshal_" + full + "_Trim", self.gold, tied)
                trim["onto"] = ob.name
            self.made.append(ob)
