"""The Marshal's hair, beard, brows and lashes, strand by strand."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from human import beard
from kit import Shader, noise, say, unit
from tools import mine, ramp


class Skin:
    """The head without its finest details: to grow hair on, and to keep hair outside of."""

    def __init__(self, base):
        v, f, _, used = base.part(base.head)
        mesh = bpy.data.meshes.new("x")
        mesh.from_pydata(v.tolist(), [], f.tolist())
        ob = bpy.data.objects.new("x", mesh)
        bpy.context.scene.collection.objects.link(ob)
        ob.modifiers.new("x", "SUBSURF").levels = 2
        bpy.context.view_layer.update()
        fine = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        fine.calc_loop_triangles()
        self.v = np.array([p.co for p in fine.vertices])
        self.t = np.array([t.vertices for t in fine.loop_triangles])
        self.n = np.array([p.normal for p in fine.vertices])
        self.tree = BVHTree.FromPolygons(self.v.tolist(), self.t.tolist())
        bpy.data.objects.remove(ob)
        bpy.data.meshes.remove(mesh)

    def scatter(self, thick, count, seed):
        """Random points, more where `thick(points)` is high, and the normals there."""
        own = np.random.default_rng(seed)
        a, b, c = (self.v[self.t[:, i]] for i in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        chance = area * thick((a + b + c) / 3)
        which = own.choice(len(area), count, p=chance / chance.sum())
        r = np.sqrt(own.random(count))[:, None]
        s = own.random(count)[:, None]
        w = np.concatenate([1 - r, r * (1 - s), r * s], 1)
        p = np.einsum("ij,ijk->ik", w, self.v[self.t[which]])
        n = unit(np.einsum("ij,ijk->ik", w, self.n[self.t[which]]))
        keep = own.random(count) < np.clip(thick(p) * 1.6, 0, 1)
        return p[keep], n[keep]

    def outside(self, p, gap):
        """Moves points that are too close to the skin, or below it, out."""
        out = p.copy()
        for i, q in enumerate(p):
            at, n, _, far = self.tree.find_nearest(q, .05)
            if at is None:
                continue
            side = (Vector(q) - at).dot(n)
            g = gap if np.isscalar(gap) else gap[i]
            if side < g:
                out[i] = np.array(at) + np.array(n) * g
        return out


def strands(name, lines, radii, material, seed=0):
    """`lines` is strands by points by 3. `radii` is at the root and the tip."""
    count, each = lines.shape[:2]
    data = mine(bpy.data.hair_curves.new(name))
    data.add_curves([each] * count)
    data.position_data.foreach_set("vector", lines.astype(np.float32).ravel())
    t = np.linspace(0, 1, each)
    r = radii[0] + (radii[1] - radii[0]) * t ** 1.5
    data.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", np.tile(r, count).astype(np.float32))
    own = np.random.default_rng(seed)
    data.attributes.new("chance", "FLOAT", "CURVE").data.foreach_set("value", own.random(count).astype(np.float32))
    data.materials.append(material)
    ob = mine(bpy.data.objects.new(name, data))
    bpy.data.collections["HAIR"].objects.link(ob)
    say(f"{name}: {count:,} strands")
    return ob


def colour(name, grey, dark=.86):
    """Dark brown, with some grey strands."""
    m = mine(bpy.data.materials.new(name))
    m.use_nodes = True
    t = m.node_tree
    t.nodes.clear()
    hair = t.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model, hair.parametrization = "CHIANG", "MELANIN"
    out = t.nodes.new("ShaderNodeOutputMaterial")
    chance = t.nodes.new("ShaderNodeAttribute")
    chance.attribute_name = "chance"
    pick = t.nodes.new("ShaderNodeMapRange")
    pick.inputs["From Min"].default_value, pick.inputs["From Max"].default_value = 1 - grey, 1 - grey + .04
    pick.inputs["To Min"].default_value, pick.inputs["To Max"].default_value = dark, .17
    t.links.new(chance.outputs["Fac"], pick.inputs["Value"])
    t.links.new(pick.outputs[0], hair.inputs["Melanin"])
    for key, value in {"Melanin Redness": .18, "Roughness": .30, "Radial Roughness": .42, "Coat": .05, "Random Color": .22, "Random Roughness": .2}.items():
        hair.inputs[key].default_value = value
    t.links.new(chance.outputs["Fac"], hair.inputs["Random"])
    t.links.new(hair.outputs[0], out.inputs["Surface"])
    return m


def clump(lines, size, much, seed):
    """Pulls each strand towards a neighbour that leads, more at the tip."""
    own = np.random.default_rng(seed)
    count = len(lines)
    leaders = own.choice(count, max(count // size, 1), replace=False)
    roots = lines[leaders, 0]
    which = np.empty(count, int)
    for i in range(0, count, 4000):
        which[i:i + 4000] = ((lines[i:i + 4000, None, 0] - roots[None]) ** 2).sum(-1).argmin(1)
    lead = lines[leaders][which]
    t = np.linspace(0, 1, lines.shape[1])[None, :, None]
    share = much * ramp(t, .05, .9) * own.uniform(.55, 1., count)[:, None, None]
    return lines + (lead - lead[:, :1] + lines[:, :1] * 1. - lines + (lead[:, :1] - lines[:, :1]) * ramp(t, .1, 1.)) * share


def on_head(base, skin, count, seed=3):
    """Swept back from the brow, over the ears and down to the collar."""
    own = np.random.default_rng(seed)
    z, c = base.between[2], base.between + [0, -.095, .030]
    ear = np.array([.080, base.between[1] - .098, z - .010])

    def thick(p):
        x, y = np.abs(p[:, 0]), p[:, 1] - base.between[1]
        # The hairline: high over the brow with corners further back, then down before the ears.
        line = z + .0680 + .0055 * np.exp(-((x - .036) / .012) ** 2) - .0030 * np.exp(-(x / .012) ** 2)
        side = np.interp(-y, [.0, .016, .030, .044, .060, .082, .092, .125, .20], [.071, .068, .050, .022, .004, -.014, -.010, -.050, -.066]) + z
        low = np.maximum(line * (-y < .016), side)
        d = ramp(p[:, 2] - low + (noise(p, 260) - .5) * .009, -.001, .008)
        away = np.linalg.norm((np.c_[x, p[:, 1:]] - ear) / [.05, .021, .036], axis=1)
        return d * ramp(away, .85, 1.1)

    p, n = skin.scatter(thick, count, seed)
    each, step = 34, .0076
    long = own.uniform(.82, 1.08, len(p)) * np.interp(p[:, 2] - z, [-.06, .02, .11], [.62, .88, 1.])
    lines = np.empty((len(p), each, 3))
    lines[:, 0] = p - n * .0015
    way = unit(n * .8 + np.array([0, -.55, .25]) + own.normal(size=p.shape) * .07)
    high = own.uniform(.003, .016, len(p)) + .008 * np.clip((p[:, 2] - z) / .11, 0, 1)
    side = np.sign(p[:, 0] + own.normal(size=len(p)) * .012)
    wave = own.uniform(0, 6.28, len(p))
    for i in range(1, each):
        q = lines[:, i - 1]
        back = np.clip((c[1] + .075 - q[:, 1]) / .17, 0, 1)
        fall = np.stack([side * .10 * (1 - back) + .34 * np.sin(i * .50 + wave * .25 + q[:, 2] * 30 + q[:, 0] * 45), -(1.05 - 1.15 * back), .05 - 1.35 * ramp(back, .05, .75)], 1)
        fall = fall + (np.stack([noise(q + k, 45) for k in (3., 5., 7.)], 1) - .5) * np.array([.9, .7, .3])
        way = unit(way * .72 + unit(fall) * .28)
        lines[:, i] = skin.outside(q + way * step * long[:, None], high * ramp(i, 0, 4))
        way = unit(lines[:, i] - q)
    lines = clump(lines, 46, .58, seed)
    lines += (np.stack([noise(lines * [1, 1, .5] + k * 7 + own.random((len(lines), 1, 1)) * 2, 130) for k in range(3)], -1) - .5) * .0026 * np.linspace(0, 1, each)[None, :, None]
    return lines


def in_face(base, skin, thick, count, long, lay, seed, each=9, spread=.25):
    """Short hair: `lay(points, normals)` is which way it grows, and `long(points)` how long it is."""
    own = np.random.default_rng(seed)
    p, n = skin.scatter(thick, count, seed)
    way = unit(unit(lay(p, n)) + own.normal(size=p.shape) * spread)
    size = long(p) * own.uniform(.55, 1.1, len(p))
    t = np.linspace(0, 1, each)
    lines = np.empty((len(p), each, 3))
    lines[:, 0] = p - n * .0008
    for i in range(1, each):
        lines[:, i] = lines[:, i - 1] + way * (size / (each - 1))[:, None]
        way = unit(way + np.array([0, .03, -.14]) + own.normal(size=p.shape) * .05)
    return lines


def grow(base, quality=1.):
    skin = Skin(base)
    many = lambda n: int(n * quality)
    brown, grizzled = colour("Marshal Hair", .05, .93), colour("Marshal Beard", .07, .98)
    obs = [strands("Marshal_Hair", on_head(base, skin, many(52000)), (.000050, .000022), brown, 1)]
    down = lambda p, n: n * .50 + np.stack([np.sign(p[:, 0]) * .10, .10 + 0 * p[:, 0], -1. + 0 * p[:, 0]], 1)

    def length(p):
        chin = np.exp(-((p[:, 0] / .030) ** 2 + ((p[:, 2] - base.chin[2] - .004) / .022) ** 2))
        side = ramp(base.between[1] - .03 - p[:, 1], 0, .05)
        return .0125 + .0110 * chin - .0060 * side

    b = in_face(base, skin, lambda p: beard(base, p) * (1 + 1.1 * ramp(p[:, 2], base.mouth[2] + .006, base.mouth[2] + .012)), many(36000), length, down, 5)
    obs.append(strands("Marshal_Beard", clump(b, 26, .45, 6), (.000085, .000040), grizzled, 2))

    def brow(p):
        x, z = np.abs(p[:, 0]), p[:, 2] - base.between[2]
        middle = np.interp(x, [.010, .022, .036, .048, .058], [.0105, .0145, .0200, .0205, .0165])
        tall = np.interp(x, [.008, .014, .034, .050, .060], [.0035, .0055, .0048, .0030, .0010])
        cut = 1 - np.exp(-((p[:, 0] - scar_x(base)) / .0022) ** 2) * (p[:, 0] < 0)  # Where the scar goes through.
        return np.exp(-((z - middle) / tall) ** 4) * ramp(x, .0085, .0135) * ramp(-x, -.061, -.052) * (p[:, 1] > base.between[1] - .03) * cut

    along = lambda p, n: n * .35 + np.stack([np.sign(p[:, 0]) * np.interp(np.abs(p[:, 0]), [.010, .020, .06], [.25, .9, 1.]), 0 * p[:, 0], np.interp(np.abs(p[:, 0]), [.010, .022, .04, .06], [1., .45, .05, -.35])], 1)
    obs.append(strands("Marshal_Brows", in_face(base, skin, brow, many(2600), lambda p: .0105 + 0 * p[:, 0], along, 8, 8, .16), (.000055, .000018), colour("Marshal Brow", .05, .90), 3))
    obs.append(strands("Marshal_Lashes", lashes(base), (.000050, .000012), colour("Marshal Lash", 0., .97), 4))
    return obs


def scar_x(base):
    return base.eyes["l"][0][0] + .004


def lashes(base):
    """Along the edges of the lids, where MPFB has its cards for them."""
    own = np.random.default_rng(9)
    out = []
    for side in "lr":
        eye, r = base.eyes[side]
        for k, count, size in ((1, 70, .0052), (2, 120, .0082)):
            p = base.v[base.groups[f"helper-{side}-eyelashes-{k}"]]
            # The row nearest to the eye is at the lid.
            far = np.linalg.norm(p - eye, axis=1)
            lid = p[far < far.min() + (np.ptp(far)) * .30]
            lid = lid[np.argsort(lid[:, 0])]
            x = own.uniform(lid[0, 0], lid[-1, 0], count)
            root = np.stack([x] + [np.interp(x, lid[:, 0], np.convolve(np.pad(lid[:, i], 2, "edge"), np.ones(5) / 5, "valid")) for i in (1, 2)], 1)
            up = 1. if k == 2 else -1.
            way = unit(unit(root - eye) * 1. + np.array([0, .6, 0]) + np.stack([(x - eye[0]) * 18, 0 * x, 0 * x + .15 * up], 1) + own.normal(size=(count, 3)) * .10)
            line = [root]
            for i in range(7):
                line.append(line[-1] + way * (size * own.uniform(.8, 1.1, count) / 7)[:, None])
                way = unit(way + np.array([0, 0, .16 * up]))
            out.append(np.stack(line, 1))
    return np.concatenate(out)
