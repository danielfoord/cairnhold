"""What the Burrcaster wears and carries: a hood and a kilt of burdock leaves, a basket of burrs on his
back, a sling, and cords."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

import body
import growth
import hair
from human import BODY
from kit import Shader, noise, say, spline, unit
from plates import Bits, Fit, sheet
from skeleton import palm
from tools import mine, ramp


def withy():
    """Willow rods: brown bark, worn pale where they rub."""
    s = Shader("Burrcaster Willow")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    grain, broad = s.noise(rest, 210, 5), s.noise(rest, 17, 5)
    c = s.ramp(broad, (.34, (.060, .032, .016)), (.52, (.150, .084, .038)), (.68, (.265, .165, .080)))
    c = s.mix(s.ramp(grain, (.40, .65), (.55, 0.)), c, (.030, .016, .009))
    c = s.mix(s.ramp(s.geometry("Pointiness"), (.52, 0.), (.60, .55)), c, (.400, .275, .150))
    c = s.mix(s.ramp(s.cavity(.030), (.20, .95), (.80, 0.)), c, (.008, .005, .003))
    s.set(Base_Color=c, Roughness=.62)
    s.bump(grain, .0008)
    return s.m


def bast():
    """Plaited roots and nettle fibre."""
    s = Shader("Burrcaster Cord")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    grain, broad = s.noise(rest, 420, 5), s.noise(rest, 24, 5)
    c = s.ramp(broad, (.35, (.090, .056, .030)), (.65, (.235, .160, .090)))
    c = s.mix(s.ramp(grain, (.38, .7), (.56, 0.)), c, (.032, .019, .011))
    c = s.mix(s.ramp(s.cavity(.012), (.2, .9), (.8, 0.)), c, (.010, .006, .004))
    s.set(Base_Color=c, Roughness=.80)
    s.bump(grain, .0007)
    return s.m


def plait(bits, line, size, closed=False, sides=6, pitch=5.2):
    """Three strands along a line."""
    line = np.asarray(line, float)
    long = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
    line = spline(line, max(int(long / size * 1.5), 12))
    way = unit(np.gradient(line, axis=0))
    x = unit(np.cross(way, np.eye(3)[np.argmin(np.abs(way).mean(0))]))
    y = np.cross(way, x)
    turns = round(long / (size * pitch)) if closed else long / (size * pitch)
    t = np.linspace(0, 1, len(line)) * 2 * np.pi * turns
    for k in range(3):
        a = t + k * 2 * np.pi / 3
        p = line + size * (.62 * np.cos(a)[:, None] * x + .36 * np.sin(2 * a)[:, None] * y)
        bits.line(p[:-1] if closed else p, size * .52, sides, loop=closed)


class Skin:
    """The body, to lay cords on."""

    def __init__(self, base):
        f = base.f[(base.f < BODY).all(1)]
        self.tree = BVHTree.FromPolygons(base.v[:BODY].tolist(), f.tolist())

    def on(self, line, off, n=60):
        out = []
        for q in spline(line, n):
            at, way, *_ = self.tree.find_nearest(q)
            out.append(np.array(at) + np.array(way) * off)
        out = np.array(out)
        for _ in range(4):
            out[1:-1] = (out[:-2] + 2 * out[1:-1] + out[2:]) / 4
        return out


# --- Leaves --------------------------------------------------------------------------------

def hood(base, green, bristle):
    """Four rows of leaves, each over the next like the bracts of a burr, and burrs that caught in them. The
    lower two go round the shoulders, and everyone has them."""
    top, y = base.top, base.between[1] - .088
    on = growth.Drape([
        (0., .012, .012, y - .030, top + .030), (.12, .074, .086, y - .020, top + .014), (.28, .108, .128, y - .010, top - .050),
        (.45, .116, .140, y - .008, top - .135), (.60, .116, .134, y - .020, top - .212), (.74, .154, .138, y - .036, top - .268),
        (.88, .216, .162, y - .050, top - .312), (1., .256, .186, y - .052, top - .382), (1.2, .280, .210, y - .052, top - .505),
    ])
    made, shoulder, head = [], {"spine_03": .8, "neck_01": .2}, {"head": .8, "neck_01": .2}
    rows = (
        # How many, the angle left open in front, from and to where, half the width, how far the tips hook, and the layer.
        ("Cape", 9, 34, .66, 1.20, .080, .110, 1., shoulder), ("Collar", 8, 46, .54, .95, .074, .115, 3.6, shoulder),
        ("Hood", 7, 74, .22, .74, .078, .085, 3., head), ("Crown", 7, 58, .04, .46, .070, .070, 5., head))
    for r, (name, many, open_, a, b, wide, tip, layer, bones) in enumerate(rows):
        own = np.random.default_rng(30 + r)
        for i, turn in enumerate(np.linspace(open_, 360 - open_, many)):
            (made if bones is head else []).append(growth.leaf(f"{name}_{i}", on, green, bones, turn + own.normal() * 3, a + own.normal() * .012, b + own.normal() * .035, wide * own.uniform(.92, 1.10), layer + (i % 2) * 1.3,
                                    own.normal() * 7, tip=tip * own.uniform(.75, 1.30), seed=100 * r + i))
    # The peak: three leaves from the crown forward, that shade the eyes.
    peak = growth.Drape([
        (0., .030, .070, y - .060, top - .016), (.25, .086, .030, y - .030, top + .024), (.5, .106, .080, y + .002, top + .008),
        (.75, .116, .128, y + .006, top - .044), (1., .122, .158, y + .008, top - .100), (1.2, .124, .176, y + .008, top - .136)])
    for i, (turn, b, wide, layer) in enumerate(((-44, .80, .064, 5.), (46, .82, .066, 5.6), (2, .98, .078, 6.6))):
        made.append(growth.leaf(f"Peak_{i}", peak, green, {"head": 1.}, turn, .12, b, wide, layer, 0, curl=.45, tip=.034, seed=400 + i))
    places = []
    for turn, down, r in ((118, .16, .036), (150, .30, .042), (205, .13, .038), (-128, .36, .034), (-98, .88, .040), (-74, .97, .033), (96, .93, .036)):
        c, out = on(turn, down), on.out(np.array(turn), np.array(down))
        places.append((c + out * .085, r, out + [0, 0, .3]))
    made.append(growth.burrs("Burrs_Hood", places[:4], bristle, {"head": 1.}))
    growth.burrs("Burrs_Cape", places[4:], bristle, {"spine_03": 1.})
    return made


def kilt(base, green):
    """Two rows of leaves below the belt, and strips of sacking between them."""
    c = base.bones["pelvis"][1]
    on = growth.Drape([
        (0., .112, .076, c[1] - .012, c[2] + .100), (.18, .146, .112, c[1] - .010, c[2] + .030), (.45, .176, .146, c[1] - .004, c[2] - .085),
        (.75, .202, .180, c[1] + .002, c[2] - .225), (1., .214, .194, c[1] + .004, c[2] - .345), (1.2, .222, .204, c[1] + .004, c[2] - .440)])
    made = []
    for r, (name, many, a, b, wide, tip, layer) in enumerate((("Kilt", 9, .03, 1.02, .088, .040, 1.), ("Kilt_Top", 8, .03, .68, .080, .046, 3.6))):
        own = np.random.default_rng(60 + r)
        for i in range(many):
            turn = (i + .5 * r) / many * 360
            made.append(growth.leaf(f"{name}_{i}", on, green, {"pelvis": 1.}, turn + own.normal() * 3, a, b * own.uniform(.88, 1.14), wide * own.uniform(.92, 1.08), layer + (i % 2) * 1.3, own.normal() * 5,
                                    tip=tip * own.uniform(.7, 1.3), seed=600 + 100 * r + i))
    return made


# --- Other heads -----------------------------------------------------------------------------

def creel(base, willow, cord):
    """A fish trap of willow over his head, with a gap to look through. Its rods are tied together on top."""
    top, y = base.top, base.between[1] - .088
    shape = [
        (0., .016, .016, y - .060, top + .190), (.10, .020, .020, y - .050, top + .140), (.28, .074, .084, y - .030, top + .070), (.48, .116, .136, y - .010, top - .025),
        (.72, .134, .158, y - .004, top - .135), (1., .150, .172, y - .010, top - .262), (1.1, .158, .180, y - .012, top - .300)]
    on = growth.Drape(shape)
    rods, tied, own = Bits(), {"head": 1.}, np.random.default_rng(12)
    stakes, rows = 23, 40
    for k in range(stakes):
        turn = (k + .5) / stakes * 360
        t = np.linspace(.10, 1.04 + .07 * own.random(), 30)
        rods.line(on(turn + 1.5 * np.sin(t * 9 + k), t), .0050 - .0012 * (1 - t), 6)
        end = on(turn, .10)  # The ends splay above the knot.
        out = unit((end - on(turn + 180, .10)) * [1, 1, 0] + own.normal(size=3) * .006)
        t = np.linspace(0, 1, 8)[:, None]
        rods.line(end + t * [0, 0, own.uniform(.075, .135)] + out * t ** 1.7 * own.uniform(.03, .09), np.linspace(.0042, .0016, 8), 6)
    gap = .565, .70  # Where he looks out.
    for i in range(rows):
        down = .19 + .84 * i / (rows - 1)
        half = 62. if gap[0] < down < gap[1] else 0.
        n = stakes * 6
        turn = np.linspace(half, 360 - half, n, endpoint=bool(half))
        off = .0062 * np.cos(np.radians(turn) * stakes / 2 + (i % 2) * np.pi)
        wave = .0035 * np.sin(np.radians(turn) * 2 + i * 1.9)
        rods.line(on(turn, down + wave) + on.out(turn, down + wave) * off[:, None], .0054 + .0012 * own.random(), 6, loop=not half)
    for down, many in ((gap[0], 2), (gap[1] + .01, 2), (1.02, 3)):  # Twisted rods above and below the gap, and round the foot.
        for k in range(many):
            turn = np.linspace(0, 360, 150, endpoint=False)
            a = np.radians(turn) * 17 + k * 2 * np.pi / many
            rods.line(on(turn, down + .016 * np.cos(a)) + on.out(turn, down + .016 * np.cos(a)) * (.0075 * np.sin(a) + .004)[:, None], .0070, 6, loop=True)
    ob = rods.build("Burrcaster_Creel", willow, tied, smooth=1, kind="creel")
    ob["shape"] = [float(x) for row in shape for x in row]
    bits = Bits()
    for k in range(5):
        t = np.linspace(0, 360, 28, endpoint=False)
        bits.line(on(t, .085 + .016 * k) + on.out(t, .1) * .006, .0052, 6, loop=True)
    return [ob, bits.build("Burrcaster_Creel_Cord", cord, tied, smooth=1, kind="creel")]


def knotted(base, red):
    """His own hair, combed over and tied in a knot above his right temple, as people wore it then."""
    skin = hair.Skin(base)
    y, z = base.between[1], base.between[2]
    knot = np.array([.088, y - .060, z + .062])
    line = lambda p: ramp(p[:, 2] - (z + .046 - .55 * np.clip(y - .03 - p[:, 1], 0, .125)), 0, .012) * ramp(y + .012 - p[:, 1], 0, .01)
    roots, _ = skin.scatter(line, 15000, 5)
    own = np.random.default_rng(4)
    c = np.array([0, y - .088, z + .010])
    t = np.linspace(0, 1, 16)
    a, b = roots - c, knot - c
    ra, rb = np.linalg.norm(a, axis=1), np.linalg.norm(b)
    ua, ub = a / ra[:, None], b / rb
    angle = np.arccos(np.clip(ua @ ub, -.995, .9999))[:, None]
    way = (np.sin((1 - t) * angle)[..., None] * ua[:, None] + np.sin(t * angle)[..., None] * ub) / np.sin(angle)[..., None]
    lines = c + way * (ra[:, None] * (1 - t) + rb * t)[..., None]
    lock = noise(roots + 3., 70)[:, None]  # They go in locks, some higher than others.
    lift = .0025 + np.sin(np.pi * t) ** .7 * (.004 * own.random((len(roots), 1)) + .017 * np.clip(lock - .25, 0, 1))
    lines = skin.outside(lines.reshape(-1, 3), np.broadcast_to(lift, lines.shape[:2]).ravel()).reshape(lines.shape)
    lines += .0034 * (own.random((len(roots), 1, 3)) - .5) * np.sin(t[None, :, None] * own.uniform(6, 16, (len(roots), 1, 3)) + own.random((len(roots), 1, 3)) * 6) * np.sin(np.pi * t)[None, :, None] * 1.6
    bent = np.stack([noise(roots + k, 55) - .5 for k in (5., 9., 13.)], 1)[:, None]
    lines += bent * .016 * np.sin(np.pi * t)[None, :, None]
    made = [hair.strands("Burrcaster_Combed_Hair", lines, (.00011, .00009), red)]
    # The knot: a thick lock that goes round itself, and its end.
    out, up = unit(knot - c), np.array([0, .25, 1.])
    side = unit(np.cross(up, out))
    up = np.cross(out, side)
    w = np.linspace(0, 2 * np.pi, 26)
    eight = knot + out * .012 + (np.sin(w) * .026)[:, None] * side + (np.sin(2 * w) * .019)[:, None] * up + (np.cos(w) * .010 + .006)[:, None] * out
    tail = np.array([eight[-1], eight[-1] + side * .030 + out * .012 - up * .004, eight[-1] + side * .052 + out * .010 - up * .040, eight[-1] + side * .050 + out * .002 - up * .085])
    strands = []
    for path, thick, many in ((spline(eight, 60), .0125, 2600), (spline(tail, 30), .0105, 1200)):
        d = unit(np.gradient(path, axis=0))
        x = unit(np.cross(d, out + .01))
        q = np.cross(d, x)
        far, turn = np.sqrt(own.random(many)), own.random(many) * 2 * np.pi
        s = np.linspace(0, 1, len(path))
        r = thick * (1 - .75 * s ** 3 * (thick < .012))
        spun = turn[:, None] + 7 * s
        strands.append(path + own.normal(size=(many, 1, 3)) * .0022 * np.sin(s * np.pi * 3)[None, :, None] + (r * far[:, None] * np.cos(spun))[..., None] * x + (r * far[:, None] * np.sin(spun))[..., None] * q)
    made += [hair.strands(f"Burrcaster_Knot_{i}", p, (.00016, .00009), red) for i, p in enumerate(strands)]
    for ob, data in ((made[1], eight), (made[2], tail)):
        ob["line"] = [float(x) for x in np.asarray(data).ravel()]
    return made


def garland(base, green, bristle):
    """Burrs that grew into his scalp, with a few leaves behind them."""
    top, y = base.top, base.between[1] - .088
    on = growth.Drape([(0., .010, .010, y - .012, top + .002), (.25, .060, .072, y - .010, top - .012), (.5, .080, .100, y - .006, top - .058), (.75, .084, .106, y - .004, top - .110), (1., .084, .100, y - .010, top - .170)])
    own, places = np.random.default_rng(14), []
    for turn, down, r in ((30, .42, .036), (-20, .36, .040), (-66, .62, .037), (76, .60, .041), (122, .60, .039), (-112, .58, .042), (165, .52, .044), (-158, .66, .037), (50, .22, .042), (-58, .20, .040), (172, .16, .043), (-4, .14, .034), (118, .95, .032), (-122, .98, .033)):
        q, out = on(turn, down), on.out(np.array(turn), np.array(down))
        places.append((q + out * r * .55, r, out + own.normal(size=3) * .18 + [0, 0, .15]))
    made = [growth.burrs("Burrs_Garland", places, bristle, {"head": 1.})]
    for i, (turn, a, b) in enumerate(((118, .40, 1.25), (-116, .42, 1.30), (172, .36, 1.34), (-160, .5, 1.5), (146, .5, 1.45))):
        made.append(growth.leaf(f"Garland_{i}", on, green, {"head": 1.}, turn, a, b, .066, 2 + i * .8, 0, tip=.075, seed=700 + i))
    return made


# --- Ironbark ----------------------------------------------------------------------------------

def bark_stuff():
    """Bark as hard as iron, grey outside and red in its cracks."""
    s = Shader("Burrcaster Ironbark")
    mine(s.m)
    at = s.node("Attribute", attribute_name="size").outputs["Vector"]
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    grain, broad = s.noise(at, 120, 7, (1, .16, 1), .65), s.noise(rest, 20, 5)
    c = s.ramp(grain, (.32, (.014, .009, .007)), (.52, (.046, .036, .029)), (.72, (.118, .102, .084)))
    c = s.mix(s.ramp(broad, (.52, 0.), (.70, .55)), c, (.060, .070, .036))  # Lichen.
    c = s.mix(s.ramp(s.geometry("Pointiness"), (.44, .9), (.495, 0.)), c, (.050, .012, .006))
    c = s.mix(s.ramp(s.cavity(.025), (.2, .9), (.8, 0.)), c, (.008, .005, .004))
    s.set(Base_Color=c, Roughness=.66)
    s.bump(grain, .0016)
    return s.m


def fissured(f):
    """Long plates of bark with deep cracks between them, and ragged ends."""
    q = np.c_[f.at[:, 0] + .010 * (noise(f.p, 34) - .5) + .004 * (noise(f.p + 2, 110) - .5), f.at[:, 1] * .24, 0 * f.u]
    cell = np.abs(2 * noise(q + f.p.mean(0), 52) - 1)
    crack = np.exp(-(cell / .16) ** 2)
    return .0090 * (1 - crack) - .0080 + .0018 * (noise(np.c_[f.at[:, 0], f.at[:, 1] * .16, 0 * f.u], 190) - .5) + .0022 * (noise(f.p + 5, 24) - .5) - .0040 * ramp(.010 - f.edge, 0, .01)


def ironbark(base, bark, cord):
    """Slabs on shoulders, chest, forearms and shins."""
    fit, b, made = Fit(base), base.bones, []

    def slab(name, p, out, bones, thick=.010):
        own = np.random.default_rng(len(made))
        p = p + unit(p - out) * .0
        rows, columns = p.shape[:2]
        for row, near in ((0, 1), (-1, -2)):  # Ends that broke off.
            p[row] += (p[near] - p[row]) * own.uniform(-.75, .65, (columns, 1))
        ob = sheet("Burrcaster_" + name, p, out, bark, bones, 3, fissured, kind="bark")
        m = ob.modifiers.new("Solidify", "SOLIDIFY")
        m.thickness, m.offset = thick, -1.
        made.append(ob)

    v = np.linspace(0, 1, 7)[:, None]
    for s, sign in (("r", 1), ("l", -1)):
        side = s.upper()
        for name, upper, lower, turns, (lo, hi), off in (("Forearm", "lowerarm_", "hand_", 100, (.16, .86), .016), ("Shin", "calf_", "foot_", 84, (.08, .84), .018)):
            a, e = b[upper + s][1], b[lower + s][1]
            out = np.array([sign * .5, .1, .9]) if name == "Forearm" else np.array([sign * .15, 1, 0])
            around = fit.around(a, e, out, .12)
            turn = np.linspace(-turns, turns, 9)
            p = around(np.broadcast_to(turn, (7, 9)), lo + (hi - lo) * np.broadcast_to(v, (7, 9)), off + .010 * (v - .5) ** 2 * 4)
            slab(f"Bark_{name}_{side}", p, (a + e) / 2, {upper + s: 1.})
            bits = Bits()
            for at in (.22, .74):
                for k in range(3):
                    w = np.linspace(0, 360, 36, endpoint=False)
                    bits.line(around(w, lo + (hi - lo) * at + .016 * (k - 1) + .006 * np.sin(np.radians(w) + k), np.where(np.abs((w + 180) % 360 - 180) < turns + 6, off + .016, .008)), .0052, 6, loop=True)
            made.append(bits.build(f"Burrcaster_Bark_Cord_{name}_{side}", cord, {upper + s: 1.}, smooth=1, kind="cord"))
        # Three shingles on each shoulder, over the leaves, like roof tiles.
        arm, neck = b["upperarm_" + s][1], b["neck_01"][1]
        for k in range(3):
            c = arm + [sign * (-.052 + .038 * k), -.012, .072 - .018 * k]
            wide, long = .098 - .006 * k, .150 + .010 * k
            u = np.linspace(-1, 1, 7)[None]
            along = np.array([sign * .84, 0, -.54 - .10 * k])
            p = c + (u * wide)[..., None] * [0, 1, 0] + (v * long)[..., None] * unit(along) + (.046 - .052 * u ** 2 - .030 * v ** 2 + .004 * k)[..., None] * unit(np.array([sign * .54, 0, .84]))
            slab(f"Bark_Shoulder_{side}_{k}", p, c - [0, 0, .2], {"clavicle_" + s: .5, "spine_03": .5}, .012)
    low, high = b["spine_01"][1], b["neck_01"][1]
    around = fit.around(low, high, [0, 1, 0], .22)
    for k, (lo, hi, t0, t1) in enumerate(((.60, .98, -62, 8), (.52, .94, -6, 64), (.26, .62, -50, 46))):
        turn = np.linspace(t0, t1, 9)
        p = around(np.broadcast_to(turn, (7, 9)), hi + (lo - hi) * np.broadcast_to(v, (7, 9)), .022 + .010 * (k % 2) + .012 * v)
        slab(f"Bark_Chest_{k}", p, (low + high) / 2, {"spine_03": .75, "spine_02": .25} if k < 2 else {"spine_02": 1.}, .012)
    return made


# --- Basket ----------------------------------------------------------------------------------

class Basket:
    """Where the basket is: its foot, which way is up, and how wide it is."""

    def __init__(self, base):
        chest = base.bones["spine_03"][1]
        self.foot = np.array([.012, chest[1] - .235, chest[2] - .235])
        self.up = unit(np.array([-.05, -.22, 1.]))
        self.x = unit(np.cross([0, 1., 0], self.up))
        self.y = np.cross(self.up, self.x)
        self.tall = .47

    def at(self, turn, share, off=0.):
        """`turn` in radians from his back."""
        turn, share = np.broadcast_arrays(np.asarray(turn, float), np.asarray(share, float))
        r = np.interp(share, [0, .12, .5, .85, 1.], [.086, .108, .143, .158, .172])
        x, y = np.sin(turn) * (r + off) * 1.14, np.cos(turn) * (r + off) * .86
        return self.foot + x[..., None] * self.x + y[..., None] * self.y + (share * self.tall)[..., None] * self.up


def basket(base, willow, cord, bristle):
    b, rods, tied = Basket(base), Bits(), {"spine_03": 1.}
    own = np.random.default_rng(5)
    stakes, rows = 19, 27
    for k in range(stakes):
        a = k / stakes * 2 * np.pi
        t = np.linspace(-.01, 1.03 + .05 * own.random(), 26)
        rods.line(b.at(a + .02 * np.sin(t * 9 + k), np.clip(t, 0, None)) + np.minimum(t, 0)[:, None] * b.up, .0052 - .0012 * t, 6)
    for i in range(rows):  # In front of one stake, and behind the next.
        t = np.linspace(0, 2 * np.pi, stakes * 6, endpoint=False)
        share = .035 + .90 * i / (rows - 1) + .0045 * np.sin(t * 2 + i * 1.9) + .003 * own.normal()
        side = .0066 * np.cos(t * stakes / 2 + (i % 2) * np.pi)
        rods.line(b.at(t, share, side), .0064 + .0012 * own.random(), 6, loop=True)
    for share, size in ((.965, .0105), (.02, .0085)):  # The rim and the foot, three rods twisted.
        for k in range(3):
            t = np.linspace(0, 2 * np.pi, 150, endpoint=False)
            a = t * 17 + k * 2.094
            rods.line(b.at(t, share + .017 * np.cos(a), .0085 * np.sin(a)), size * .72, 6, loop=True)
    middle = b.at(0., 0.) * .5 + b.at(np.pi, 0.) * .5  # Its foot is woven too.
    t = np.linspace(.3, 1, 420)
    a = t * 2 * np.pi * 9
    rods.line(middle + (b.at(a, 0.) - middle) * t[:, None] + b.up * (.004 * np.cos(a * 4.5))[:, None], .0058, 6)
    for k in range(5):
        a = k / 5 * np.pi
        rods.line(b.at(a, 0.) + (b.at(a + np.pi, 0.) - b.at(a, 0.)) * np.linspace(0, 1, 8)[:, None], .0062, 6)
    for k in range(7):  # Ends that stick out.
        a, share = own.random() * 6.28, own.uniform(.15, .9)
        q = b.at(a, share, .004)
        out = unit(q - b.at(a + np.pi, share))
        way = unit(out * .7 + own.normal(size=3) * .6)
        rods.line(q + way * np.linspace(0, own.uniform(.03, .07), 5)[:, None] + b.up * np.linspace(0, .1, 5)[:, None] ** 2, np.linspace(.0045, .0018, 5), 5)
    ob = rods.build("Burrcaster_Basket", willow, tied, smooth=1, kind="basket")
    inside = np.stack([b.at(np.linspace(0, 2 * np.pi, 17), s, -.012) for s in (.0, .3, .6, .9)])
    lining = sheet("Burrcaster_Basket_Lining", inside, b.at(0, .5) * .5 + b.at(np.pi, .5) * .5, willow, tied, 0, kind="lining")
    # Burrs, heaped up, and some that caught on the outside.
    places = []
    for ring, (many, far, high) in enumerate(((8, .74, .955), (6, .42, 1.075), (1, .0, 1.155), (3, 1.03, .93))):
        for k in range(many):
            a = k / many * 2 * np.pi + ring * .5 + own.normal() * .08
            middle = b.at(a, .95) * .5 + b.at(a + np.pi, .95) * .5
            c = middle + (b.at(a, .95) - middle) * far + b.up * ((high - .95) * b.tall + own.normal() * .008)
            places.append((c, own.uniform(.050, .062), unit(c - b.at(0, .68) * .5 - b.at(np.pi, .68) * .5) + own.normal(size=3) * .25))
    for a, share, r in ((.5, .62, .040), (-.9, .42, .036), (-.2, .30, .038), (1.3, .74, .036)):
        c = b.at(a, share, .020)
        places.append((c, r, c - b.at(a + np.pi, share)))
    heap = growth.burrs("Burrs", places, bristle, tied)
    return ob, lining, heap, b


# --- Sling and cords -------------------------------------------------------------------------

SLING = .60  # Metres from the hand to the pouch.


def sling(base, cord, bristle, hide):
    """It hangs straight down from his right hand, with a burr in the pouch."""
    grip, _, _ = palm(base.bones, "r")
    bits = Bits()
    pouch = grip - [0, 0, SLING]
    for s in (-1, 1):
        line = np.array([grip + [s * .004, 0, .030], grip + [s * .006, 0, -.02], grip + [s * .020, .006, -.24], pouch + [s * .050, 0, .130], pouch + [s * .066, 0, .030]])
        plait(bits, line, .0062)
    plait(bits, [grip + [.004, 0, .026], grip + [.016, -.030, .034], grip + [.022, -.040, -.02], grip + [.020, -.038, -.09]], .0050)  # The end, round a finger.
    bits.knob(grip + [.020, -.038, -.094], [0, 0, -1], .010, 1., 8)
    strings = bits.build("Burrcaster_Sling", cord, {"sling_1": 1.}, smooth=1, kind="cord")
    a, t = np.meshgrid(np.linspace(-1.25, 1.25, 11), np.linspace(-1, 1, 7))
    wide = .052 * (1 - .62 * np.abs(a / 1.25) ** 2.5)
    p = np.stack([np.sin(a) * .068, t * wide * .92, -np.cos(a) * .050 + .014 + .020 * np.abs(t) ** 2], -1) + pouch
    cup = sheet("Burrcaster_Pouch", p, pouch + [0, 0, .05], hide, {"sling_2": 1.}, 3, lambda f: .0016 * (noise(f.p, 90) - .5) - .0012 * np.exp(-((f.edge - .006) / .0015) ** 2), kind="pouch")
    m = cup.modifiers.new("Solidify", "SOLIDIFY")
    m.thickness, m.offset = .003, 0.
    shot = growth.burrs("Shot", [(pouch + [0, 0, .012], .066, [.35, .4, 1.])], bristle, {"shot": 1.}, hooks=210)
    return strings, cup, shot


def cords(base, cord, b):
    """The straps of the basket, a belt, a plaited cord round the neck, and windings on arms and legs."""
    skin, fit, bones = Skin(base), Fit(base), base.bones
    made = []
    chest, neck = bones["spine_03"][1], bones["neck_01"][1]
    for s, side in ((1, "R"), (-1, "L")):
        bits = Bits()
        high, low = b.at(np.pi - s * .55, .84, .004), b.at(np.pi - s * .75, .10, .004)
        over = skin.on([[s * .085, neck[1] - .09, neck[2] - .03], [s * .098, neck[1] - .01, neck[2] + .02], [s * .104, neck[1] + .07, neck[2] - .04], [s * .118, chest[1] + .16, neck[2] - .14], [s * .136, chest[1] + .08, chest[2] - .01], [s * .130, chest[1] - .06, chest[2] - .07]], .013)
        plait(bits, np.vstack([high, over[::6], low]), .0115)
        made.append(bits.build(f"Burrcaster_Strap_{side}", cord, {"spine_03": .8, "spine_02": .2}, smooth=1, kind="cord"))
    bits = Bits()
    c = bones["pelvis"][1]
    t = np.linspace(0, 2 * np.pi, 40)
    for k, z in enumerate((.086, .068)):
        ring = np.stack([np.sin(t) * .152, c[1] - .012 + np.cos(t) * .116, c[2] + z + .006 * np.sin(2 * t + k)], -1)
        plait(bits, ring, .0095, closed=True)
    for x, long in ((.030, .20), (.046, .15)):
        plait(bits, [[x - .01, c[1] + .108, c[2] + .078], [x, c[1] + .156, c[2] + .03], [x + .012, c[1] + .206, c[2] + .07 - long]], .0070)
    bits.knob([.022, c[1] + .112, c[2] + .078], [0, 1, 0], .020, .8)
    made.append(bits.build("Burrcaster_Belt", cord, {"pelvis": 1.}, smooth=1, kind="cord"))
    bits = Bits()
    ring = np.stack([np.sin(t) * .082, neck[1] + .008 + np.cos(t) * .078, neck[2] + .010 - .030 * np.cos(t)], -1)
    plait(bits, ring, .0085, closed=True)
    plait(bits, skin.on([[.012, neck[1] + .09, neck[2] - .025], [.020, neck[1] + .12, neck[2] - .09], [.012, neck[1] + .12, neck[2] - .17], [.022, neck[1] + .12, neck[2] - .23]], .010, 20), .0080)
    bits.knob([.012, neck[1] + .092, neck[2] - .024], [0, 1, 0], .016, .9)
    made.append(bits.build("Burrcaster_Noose", cord, {"spine_03": .7, "neck_01": .3}, smooth=1, kind="cord"))
    for s, sign in (("r", 1), ("l", -1)):
        for name, upper, lower, front, ways in (("Arm", "lowerarm_", "hand_", [0, 1, 0], ((.42, .93, 7.),)), ("Leg", "calf_", "foot_", [0, 1, 0], ((.30, .90, 6.),))):
            around = fit.around(bones[upper + s][1], bones[lower + s][1], front, .12)
            bits = Bits()
            for a, e, turns in ways:
                for way in (1, -1):
                    u = np.linspace(0, 1, 110)
                    w = way * u * turns * 360 * .5 * sign + 40
                    bits.line(around(w, a + (e - a) * u, .0070 + .0015 * way), .0050, 6)
                for end in (a, e):
                    for k in range(3):
                        w = np.linspace(0, 360, 30, endpoint=False)
                        bits.line(around(w, end + .018 * (k - 1), .0065), .0052, 6, loop=True)
            made.append(bits.build(f"Burrcaster_{name}_Cord_{s.upper()}", cord, {upper + s: 1.}, smooth=1, kind="cord"))
    return made


LOOKS = "Hood", "Creel", "Knot", "Garland"


def build(base, hide):
    """Everything he can have on him. An object that only some have says so: "look" is the head that it
    belongs to, and "gear" is "armour" for Ironbark, "ember" for Ember Burrs and "plain" for what those replace."""
    green, willow, cord, bristle = growth.leaves(), withy(), bast(), growth.burr_stuff()
    for look, some in zip(LOOKS, (hood(base, green, bristle), creel(base, willow, cord), knotted(base, body.red_hair()), garland(base, green, bristle))):
        for ob in some:
            ob["look"] = look
    kilt(base, green)
    say("leaves and heads")
    *_, b = basket(base, willow, cord, bristle)
    sling(base, cord, bristle, hide)
    cords(base, cord, b)
    for ob in ironbark(base, bark_stuff(), cord):
        ob["gear"] = "armour"
    burning = growth.ember_stuff()
    for ob in [ob for ob in bpy.data.collections["SOURCE_HIGH"].objects if ob.get("kind") == "burr"]:
        hot = mine(ob.copy())
        hot.name = ob.name + "_Ember"
        bpy.data.collections["SOURCE_HIGH"].objects.link(hot)
        hot.material_slots[0].link = "OBJECT"
        hot.material_slots[0].material = burning
        ob["gear"], hot["gear"] = "plain", "ember"
    show()
    say("gear")
    return b


def show(look=LOOKS[0], armour=False, ember=False):
    """Hides what someone with this head and gear doesn't have."""
    for name in ("SOURCE_HIGH", "HAIR"):
        for ob in bpy.data.collections[name].objects:
            on = ob.get("look", look) == look and {None: True, "armour": armour, "ember": ember, "plain": not ember}[ob.get("gear")]
            on = on and not (ob.name == "Burrcaster_Hair" and look in ("Creel", "Knot"))
            ob.hide_render = ob.hide_viewport = not on
