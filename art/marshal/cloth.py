"""The cloth of the Marshal: a mantle of heron feathers, a teal cloak under it, a tabard and a skirt of mail."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from feathers import Plumage, heron
from kit import Shader, noise, say, unit
from plates import Bits, _edge, mail, sheet
from tools import mine, note, points, ramp

UP = np.array([0., 0, 1])


def wool(name, main, border, wide=.055, gold=True, thread=900):
    """Woven cloth with a border, and braided water in gold thread along that."""
    s = Shader(name)
    mine(s.m)
    m = s.math
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    at = s.node("SeparateXYZ", {0: s.node("Attribute", attribute_name="size").outputs["Vector"]}).outputs
    edge, run = _edge(s)
    blotch, worn = s.noise(rest, 5, 6), s.noise(rest, 42, 6)
    c = s.mix(s.ramp(blotch, (.30, 0.), (.72, 1.)), tuple(x * .62 for x in main), tuple(x * 1.18 for x in main))
    b = s.mix(worn, tuple(x * .70 for x in border), border)
    inside = m("LESS_THAN", edge, wide)
    c = s.mix(inside, c, b)
    weave = m("MULTIPLY", m("SINE", m("MULTIPLY", at[0], thread * 6.28)), m("SINE", m("MULTIPLY", at[1], thread * 6.28)))
    height = m("ADD", m("MULTIPLY", weave, .00010), m("MULTIPLY", worn, .0010))
    shine, metal = .86, 0.
    if gold:
        band = m("DIVIDE", m("SUBTRACT", edge, wide * .50), wide * .27)
        on = m("LESS_THAN", m("ABSOLUTE", band), 1.)
        swing = m("MULTIPLY", m("SINE", m("MULTIPLY", run, 4.2 / wide)), .62)
        line = lambda way: m("LESS_THAN", m("ABSOLUTE", m("SUBTRACT", band, m("MULTIPLY", swing, way))), .17)
        braid = m("MULTIPLY", m("MAXIMUM", line(1.), line(-1.)), on)
        rail = m("LESS_THAN", m("ABSOLUTE", m("SUBTRACT", edge, wide * .97)), wide * .055)
        thread_ = m("MAXIMUM", braid, rail)
        c = s.mix(thread_, c, (.62, .385, .120))
        shine, metal = s.mix(thread_, (.86,) * 3, (.42,) * 3), m("MULTIPLY", thread_, .75)
        height = m("ADD", height, m("MULTIPLY", thread_, .0011))
    c = s.mix(s.ramp(s.cavity(.06), (.10, .70), (.80, 0.)), c, tuple(x * .12 for x in main))
    s.set(Base_Color=c, Roughness=shine, Metallic=metal, Sheen_Weight=.35, Sheen_Roughness=.45)
    s.bump(height, 1., .9)
    return s.m


ARMS = ("Gauntlet", "Vambrace", "Couter", "Rerebrace", "Pauldron", "Cloak")


def solid(kinds=("plate",), skip=()):
    """Everything of these kinds that is there already, to lay things on. `skip` has parts of names."""
    v, f, count = [], [], 0
    for ob in bpy.data.collections["SOURCE_HIGH"].objects:
        if ob.get("kind") in kinds and not any(x in ob.name for x in ("Marshal_Helm", *skip)):
            p = points(ob.data)
            v.append(p)
            f += [[i + count for i in q.vertices] for q in ob.data.polygons]
            count += len(p)
    return BVHTree.FromPolygons(np.concatenate(v).tolist(), f)


class Mantle:
    """A surface from the neck over the shoulders: angles round the neck, and metres down from there."""

    def __init__(self, base, tree, gap=.012):
        neck = base.bones["neck_01"][1]
        self.turns = np.linspace(0, 360, 97)[:-1]
        self.middle = np.array([0, neck[1] - .012, neck[2]])
        far = np.arange(.086, .42, .005)
        w = np.radians(self.turns)
        ways = np.stack([np.sin(w), np.cos(w)], 1)
        high = np.full((len(far), len(w)), neck[2] - .9)
        for i, r in enumerate(far):
            for j, way in enumerate(ways):
                hit = tree.ray_cast(Vector((self.middle[0] + way[0] * r, self.middle[1] + way[1] * r, neck[2] + .09 - .25 * max(r - .12, 0))), Vector((0, 0, -1)), 1.)
                if hit[0] is not None:
                    high[i, j] = hit[0].z + gap
        high[:2] = np.maximum(high[:2], neck[2] + .034)
        for i in range(1, len(far)):  # It falls steeply, but not straight down.
            high[i] = np.maximum(high[i], high[i - 1] - .005 * 3.1)
        for _ in range(10):
            high = high * .5 + (np.roll(high, 1, 1) + np.roll(high, -1, 1)) * .25
            high[1:-1] = np.maximum(high[1:-1], high[1:-1] * .5 + (high[:-2] + high[2:]) * .25)
        p = np.concatenate([self.middle[:2] + far[:, None, None] * ways[None], high[..., None]], -1)
        down = np.concatenate([np.zeros((1, len(w))), np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2), 0)])
        self.step = np.linspace(0, .46, 47)
        self.p = np.empty((47, len(w), 3))
        for j in range(len(w)):
            for k in range(3):
                self.p[:, j, k] = np.interp(self.step, down[:, j], p[:, j, k])
        for _ in range(4):
            self.p = self.p * .5 + (np.roll(self.p, 1, 1) + np.roll(self.p, -1, 1)) * .25
        a = np.gradient(self.p, axis=0)
        b = np.roll(self.p, -1, 1) - np.roll(self.p, 1, 1)
        self.n = unit(np.cross(a, b))
        self.n *= np.sign((self.n * (self.p - self.middle + [0, 0, .25])).sum(-1, keepdims=True))

    def _read(self, a, turn, down):
        j = (np.asarray(turn, float) / 360 * len(self.turns)) % len(self.turns)
        i = np.clip(np.asarray(down, float) / self.step[-1] * (len(self.step) - 1), 0, len(self.step) - 1.001)
        i0, j0 = np.floor(i).astype(int), np.floor(j).astype(int) % len(self.turns)
        u, w, j1 = (i - i0)[..., None], (j - np.floor(j))[..., None], (j0 + 1) % len(self.turns)
        return (a[i0, j0] * (1 - u) + a[i0 + 1, j0] * u) * (1 - w) + (a[i0, j1] * (1 - u) + a[i0 + 1, j1] * u) * w

    def at(self, turn, down):
        return self._read(self.p, turn, down)

    def out(self, turn, down):
        return unit(self._read(self.n, turn, down))


def weigh(ob, base):
    """Goes with the nearest of his own points. Needs no bones of its own."""
    v = points(ob.data)
    own = np.unique(base.f[base.rest])
    tree = KDTree(len(own))
    for i in own:
        tree.insert(Vector(base.v[i]), int(i))
    tree.balance()
    near = np.array([[(k, 1 / (d + .01) ** 2) for _, k, d in tree.find_n(Vector(p), 8)] for p in v])
    which, much = near[..., 0].astype(int), near[..., 1]
    much = much / much.sum(1, keepdims=True)
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    keep = {"spine_02", "spine_03", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "neck_01"}
    total = np.zeros(len(v))
    parts = {}
    for name, w in base.weights.items():
        x = (w[which] * much).sum(1)
        x[np.abs(v[:, 0]) < .0] = 0
        if x.max() > .02:
            to = name if name in keep else "spine_03"
            if name.startswith("upperarm"):
                x = x * .6
                parts.setdefault(name.replace("upperarm", "clavicle"), np.zeros(len(v)))
                parts[name.replace("upperarm", "clavicle")] += x / .6 * .4
            parts.setdefault(to, np.zeros(len(v)))
            parts[to] += x
    for x in parts.values():
        total += x
    for name, x in parts.items():
        g = ob.vertex_groups.new(name=name)
        x = x / np.maximum(total, 1e-6)
        for i in np.flatnonzero(x > .01):
            g.add([int(i)], float(x[i]), "REPLACE")


OPEN = 33.  # Degrees from the front to where the mantle starts.


def long_at(turn):
    """How far down the mantle goes."""
    off = np.minimum(turn % 360, 360 - turn % 360)
    return np.interp(off, [OPEN, 50, 75, 95, 125, 180], [.215, .250, .285, .290, .300, .335])


def mantle(base, tree, gold):
    shape = Mantle(base, tree)
    turns = np.linspace(OPEN + 1, 359 - OPEN, 45)
    v = np.linspace(0, .90, 13)[:, None]
    down = v * long_at(turns)[None]
    t = np.broadcast_to(turns, down.shape)
    under = sheet("Marshal_Mantle_Lining", shape.at(t, down), shape.out(t, down), wool("Marshal Lining", (.060, .062, .060), (.060, .062, .060), gold=False), {"spine_03": 1.}, levels=2, kind="cloth")
    weigh(under, base)
    m = under.modifiers.new("Solidify", "SOLIDIFY")
    m.thickness, m.offset = .004, -1.
    plumes = Plumage(3)
    own = plumes.own
    rows = [(.74, .150, .038, .70), (.66, .145, .038, .52), (.57, .135, .037, .36), (.48, .125, .036, .22), (.39, .115, .035, .12), (.30, .104, .033, .05), (.21, .092, .031, .0), (.12, .078, .028, .0), (.04, .064, .025, .0)]
    for j, (start, size, wide, tone) in enumerate(rows):
        ring = shape.at(turns, start * long_at(turns) + size * .5)
        girth = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
        count = int(girth[-1] / (wide * .56))
        for i in range(count + 1):
            g = (i + .5 * (j % 2)) / (count + .5) * girth[-1] + own.normal() * .004
            turn = np.interp(g, girth, turns)
            long = size * own.uniform(.90, 1.14)
            t = np.linspace(0, 1, 8)
            far = start * long_at(turn) + t * long
            drift = own.normal() * .10
            about = np.degrees(drift * t * long / .22)
            line = shape.at(turn + about, far)
            n = shape.out(turn + about, far)
            lift = .002 + (.0085 + .0060 * own.random()) * t ** .7 + .016 * own.random() * t ** 3
            line = line + n * lift[:, None]
            way = unit(np.gradient(line, axis=0))
            plumes.add(line, np.cross(way, n), wide * own.uniform(.92, 1.1), np.clip(tone + own.normal() * .09, 0, 1), curl=.30, blunt=2.6)
    ob = plumes.build("Marshal_Mantle", heron() if "Marshal Feathers" not in bpy.data.materials else bpy.data.materials["Marshal Feathers"], smooth=2)
    weigh(ob, base)
    # A rolled collar, and a clasp on each side with a chain between them.
    bits = Bits()
    clasp = [shape.at(t_, .100) + shape.out(t_, .100) * .016 for t_ in (OPEN + 3, 357 - OPEN)]
    for c, t_ in zip(clasp, (OPEN + 3, 357 - OPEN)):
        n = shape.out(t_, .100)
        bits.knob(c, n, .0300, .22, 24)
        bits.knob(c + n * .006, n, .0165, .50, 16)
        x = unit(np.cross(n, UP))
        y = np.cross(x, n)
        for a in np.arange(12) / 12 * 2 * np.pi:
            bits.knob(c + n * .005 + .0235 * (np.cos(a) * x + np.sin(a) * y), n, .0036, .8, 6)
    for sag, size in ((.040, .0044), (.066, .0038)):
        t = np.linspace(0, 1, 60)[:, None]
        line = clasp[0] + (clasp[1] - clasp[0]) * t - UP * sag * (1 - (2 * t - 1) ** 2)
        for i, q in enumerate(line):  # In front of the breastplate.
            hit = tree.ray_cast(Vector(q + [0, .2, 0]), Vector((0, -1, 0)), .4)
            if hit[0] is not None:
                line[i, 1] = max(hit[0].y + .009, 0)
        for k in range(0, 59, 1):
            a, b = line[k], line[k + 1]
            z = unit(b - a)
            n = np.array([0, 1., 0])
            x = unit(np.cross(z, n)) if k % 2 else n
            w = np.arange(8) / 8 * 2 * np.pi
            loop = (a + b) / 2 + np.cos(w)[:, None] * z * np.linalg.norm(b - a) * .78 + np.sin(w)[:, None] * x * size * .62
            bits.line(loop, size * .22, 5, loop=True)
    bits.build("Marshal_Mantle_Clasps", gold, {"spine_03": 1.}, smooth=1)
    say("mantle")
    return shape


def cloak(base, shape):
    """From below the mantle down to the calves, in deep folds, over everything on his back."""
    below = solid(("plate", "cloth", "gear"), ARMS)
    across, down = 49, 33
    u = np.linspace(-1, 1, across)
    turns = 180 + u * 92
    top = shape.at(turns, .145 + .02 * np.abs(u)) - shape.out(turns, .145 + 0 * u) * .004
    v = np.linspace(0, 1, down)[:, None]
    hem = .115 + .030 * np.cos(u * 3.1) + .02 * np.abs(u)
    z = top[:, 2] + (hem - top[:, 2]) * v
    open_ = 1 + .50 * v ** .8
    x = top[:, 0] * (1 - .12 * np.sin(np.pi * np.clip(v * 2.2, 0, 1))) * open_ + .0 * u
    rear = np.interp(np.broadcast_to(z, (down, across)), [.1, .5, .85, 1.0, 1.25, 1.5], [-.330, -.285, -.262, -.245, -.215, -.165])
    bow = 1 - np.abs(u) ** 2.2
    y = top[:, 1] + (rear * (.30 + .70 * bow) + .035 * np.abs(u) ** 3 - top[:, 1]) * ramp(v, 0, .22)
    x = np.broadcast_to(x, y.shape)
    for i in range(3, down):
        for j in range(across):
            hit = below.ray_cast(Vector((x[i, j], -.9, z[i, j])), Vector((0, 1, 0)), .9)
            if hit[0] is not None:
                y[i, j] = min(y[i, j], hit[0].y - .030)
    for _ in range(6):
        q = np.pad(y, 1, "edge")
        y[3:] = np.minimum(y, (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]) / 4)[3:]
    p = np.stack([x, y, z], -1)
    n = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    n *= np.sign((n * [0, -1, 0]).sum(-1, keepdims=True) + 1e-9)
    w = u[None] * 1.
    lean = .12 * np.sin(v * 2.3 + 1)
    fold = np.cos((w + lean) * 21.) + .45 * np.cos((w - lean * .6) * 34. + 1.3) + .30 * np.cos(w * 11 + 2. * v)
    fold = np.sign(fold) * np.abs(fold) ** .85
    p = p + n * (fold * (.006 + .030 * ramp(v, .05, .9)))[..., None]
    p[..., 0] += .010 * np.sin((w + lean) * 21. + 1.2) * ramp(v, .1, 1.)

    def creases(f):
        return .0035 * (noise(f.p * [1, 1, .35], 26) - .5) + .0016 * (noise(f.p * [1, 1, .5], 70) - .5)

    ob = sheet("Marshal_Cloak", p, -n * 0 + n, wool("Marshal Teal", (.006, .105, .112), (.60, .53, .40)), {"spine_03": 1.}, levels=3, kind="cloth", detail=creases)
    s = ob.modifiers.new("Solidify", "SOLIDIFY")
    s.thickness, s.offset = .005, 0.
    note(ob.data, "fall", np.broadcast_to(v, (down, across)).ravel())
    note(ob.data, "aside", np.broadcast_to(u, (down, across)).ravel())
    say("cloak")
    return ob


def skirts(base):
    """Mail to the middle of the thighs, and a tabard over it in front and behind."""
    hip = base.bones["thigh_r"][1]
    pelvis = base.bones["pelvis"][1]
    waist = pelvis[2] + .135
    turns = np.linspace(-179, 179, 41)
    w = np.radians(turns)[None]
    v = np.linspace(0, 1, 11)[:, None]
    z = waist - .02 + (hip[2] - .245 - waist) * v
    fold = .007 * np.cos(w * 13) * v ** 1.4 + .004 * np.cos(w * 22 + 1) * v
    half = np.interp(z, [hip[2] - .25, hip[2] - .05, waist], [.252, .222, .172]) + fold
    deep = np.interp(z, [hip[2] - .25, hip[2] - .05, waist], [.182, .168, .132]) + fold
    p = np.stack([np.sin(w) * half, pelvis[1] + .004 + np.cos(w) * deep, z + 0 * w], -1)
    wide = np.linalg.norm(np.diff(p[-1], axis=0), axis=1).sum()
    ob = sheet("Marshal_Mail_Skirt", p, np.array([0, pelvis[1], hip[2]]), mail("Marshal Mail Skirt", scale=wide / .98), {"pelvis": 1.}, levels=3, kind="cloth")
    note(ob.data, "fall", np.broadcast_to(v, (11, 41)).ravel())
    teal = wool("Marshal Tabard", (.006, .105, .112), (.60, .53, .40), wide=.040)
    for name, face, long in (("Front", 1, .565), ("Back", -1, .520)):
        u = np.linspace(-1, 1, 13)[None]
        v = np.linspace(0, 1, 17)[:, None]
        z = waist - .06 - (long - .03 * np.abs(u)) * v
        wide = .098 + .022 * v
        ahead = np.interp(z, [.40, hip[2] - .2, hip[2] - .05, waist - .06], [.212, .208, .190, .150]) * 1.
        y = pelvis[1] + face * (ahead * (1 - .10 * u ** 2) + .010 * v * np.cos(u * 7.5 + v * 1.1) + .006 * v * np.cos(u * 13))
        p = np.stack([u * wide + .006 * v * np.sin(u * 9 + v * 2), y, z], -1)
        ob = sheet("Marshal_Tabard_" + name, p, np.broadcast_to([0., face, 0], p.shape), teal, {"pelvis": 1.}, levels=3, kind="cloth", detail=lambda f: .003 * (noise(f.p * [1, 1, .4], 30) - .5))
        note(ob.data, "fall", np.broadcast_to(v, (17, 13)).ravel())
        s = ob.modifiers.new("Solidify", "SOLIDIFY")
        s.thickness, s.offset = .0035, 0.


def build(base, gold):
    tree = solid()
    skirts(base)
    return mantle(base, tree, gold)
