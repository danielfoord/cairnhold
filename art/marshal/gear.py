"""What the Marshal carries: the great horn of the river, a sword for one hand or two, and his belts."""

import numpy as np
from mathutils import Vector

from cloth import ARMS, solid
from skeleton import palm
from kit import Shader, noise, say, spline, unit
from plates import Bits, leather, quads_of, steel, tie, tube
from tools import mesh_object, mine, note, ramp, sculpt

UP = np.array([0., 0, 1])


def horn_stuff():
    """Old horn: pale at the mouth, dark at the tip, with long fibres, and a river carved into it."""
    s = Shader("Marshal Horn")
    mine(s.m)
    m = s.math
    at = s.node("SeparateXYZ", {0: s.node("Attribute", attribute_name="size").outputs["Vector"]}).outputs  # Metres round and along.
    share = s.node("Attribute", attribute_name="share").outputs["Fac"]
    fibres = s.noise(s.node("CombineXYZ", {0: m("MULTIPLY", at[0], 60.), 1: m("MULTIPLY", at[1], 5.), 2: 0.}).outputs[0], 3., 6)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    c = s.mix(s.ramp(share, (.0, 0.), (.55, 1.)), (.030, .018, .012), (.52, .405, .255))
    c = s.mix(s.ramp(fibres, (.35, .75), (.66, 0.)), c, (.150, .085, .042))
    c = s.mix(s.ramp(s.noise(rest, 16, 5), (.55, 0.), (.75, .6)), c, (.080, .045, .026))
    c = s.mix(s.ramp(s.cavity(.012), (.15, .85), (.7, 0.)), c, (.035, .020, .012))
    s.set(Base_Color=c, Roughness=s.mix(fibres, (.24,) * 3, (.46,) * 3), Coat_Weight=.25, Coat_Roughness=.2, Subsurface_Weight=.05, Subsurface_Scale=.004)
    s.bump(fibres, .0009, .8)
    return s.m


def horn(gold):
    """Across his back: the mouth over the left shoulder, the tip at the right hip."""
    t = np.linspace(0, 1, 10)
    turn = np.radians(np.interp(t, [0, 1], [-62, 148]))
    r = np.interp(t, [0, .5, 1], [.235, .290, .335])
    c = np.array([.045, 0, 1.235])
    rear = np.interp(t, [0, .3, .6, .85, 1.], [-.320, -.345, -.350, -.335, -.325])
    line = np.stack([c[0] + np.cos(turn) * r * .98, rear, c[2] + np.sin(turn) * r], 1)
    line = spline(line, 41)
    share = np.linspace(0, 1, 41)
    radius = np.interp(share, [0, .04, .2, .5, .8, .95, 1.], [.0115, .0125, .0190, .0370, .0590, .0720, .0790])
    sides = 20
    shell = tube(line, radius, sides, tip=False)
    inner = tube(line[18:][::-1], radius[18:][::-1] - .0045, sides, tip=False)
    # Both have to start at the same side, to be joined at the mouth.
    first = np.linalg.norm(inner[0] - shell[-1, :1], axis=1).argmin()
    inner = np.roll(inner, -first, 1)
    if np.linalg.norm(inner[0, 1] - shell[-1, 1]) > np.linalg.norm(inner[0, -1] - shell[-1, 1]):
        inner = np.roll(inner[:, ::-1], 1, 1)
    p = np.concatenate([shell, inner])
    rows = len(p)
    f = quads_of(rows, sides, True)
    v = p.reshape(-1, 3)
    g = np.stack(np.meshgrid(np.arange(sides), np.arange(rows - 1)), -1).reshape(-1, 2)
    uv = .01 + .98 * np.stack([g, g + [1, 0], g + [1, 1], g + [0, 1]], 1) / [sides, rows - 1]
    ob = mesh_object("Marshal_Horn", v, f, material=horn_stuff(), uv=uv)
    ob["kind"], ob["grid"] = "gear", (rows, sides)
    along = np.r_[share, share[18:][::-1]]
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    note(ob.data, "rest", v)
    note(ob.data, "share", np.repeat(np.r_[share, .25 + 0 * share[18:]], sides))
    size = np.stack([np.broadcast_to(np.arange(sides) / sides * .25, (rows, sides)), np.broadcast_to(np.r_[far, far[18:][::-1]][:, None], (rows, sides)), np.zeros((rows, sides))], -1)
    note(ob.data, "size", size.reshape(-1, 3))
    note(ob.data, "along", np.repeat(along, sides))

    def carved(q, n, mesh):
        a = np.empty(len(mesh.vertices), np.float32)
        mesh.attributes["along"].data.foreach_get("value", a)
        a = a.astype(float)
        i = a * 40
        mid = np.stack([np.interp(i, np.arange(41), line[:, k]) for k in range(3)], 1)
        way = unit(np.stack([np.interp(i, np.arange(41), np.gradient(line[:, k])) for k in range(3)], 1))
        e = q - mid
        e = unit(e - way * (e * way).sum(1, keepdims=True))
        outside = (e * n).sum(1) > 0
        w = np.arctan2(e[:, 1], (np.cross(way, [0, 1, 0]) * e).sum(1))
        d = .0022 * (noise(q, 24) - .5) + .0006 * np.sin(a * 190 + noise(q, 30) * 6)
        for lo, hi in ((.345, .445), (.655, .765)):  # Three streams that cross, between two rings.
            on = ramp(a, lo, lo + .008) * ramp(-a, -hi, -hi + .008)
            b = (a - (lo + hi) / 2) / (hi - lo) * 2
            for k in range(3):
                d = d - on * .0020 * np.exp(-((b - .55 * np.sin(w * 4 + k * 2.094)) / .10) ** 2)
        return np.where(outside, d, 0)

    sculpt(ob, 2, carved)
    bits = Bits()
    for a, tall, high in ((.03, .030, .0030), (.235, .016, .0030), (.325, .012, .0030), (.465, .012, .0030), (.635, .014, .0034), (.785, .014, .0034), (.985, .034, .0036)):
        n_ = 7
        s = np.linspace(-1, 1, n_)
        place = np.clip(a + s * tall / 2 / far[-1], 0, 1)
        q = np.stack([np.interp(place, share, line[:, k]) for k in range(3)], 1)
        extra = np.where(place >= 1, (a + s * tall / 2 / far[-1] - 1) * far[-1], 0)
        q = q + unit(line[-1] - line[-2]) * np.maximum(extra, 0)[:, None]
        bulge = high * np.array([-.3, .8, 1., .75, 1., .8, -.3])
        bits.add(tube(q, np.interp(place, share, radius) + .0012 + bulge, 20, tip=False), True)
        bits.line(tube(q[3:5], [np.interp(place[3], share, radius) + high + .0012] * 2, 24, tip=False)[0], .0024, 6, loop=True)
    end = unit(line[0] - line[1])
    q = np.stack([line[0] + end * x for x in (-.006, .004, .016, .026, .034, .037)])
    bits.add(tube(q, [.0135, .0165, .0100, .0120, .0195, .0165], 16, tip=False), True)
    bits.build("Marshal_Horn_Bands", gold, {"horn": 1.}, smooth=2)
    tie(ob, {"horn": 1.})
    say("horn")
    return line, share, radius


def blade_stuff():
    return steel("Marshal Blade", (.60, .625, .65), (.10, .20), etched=False, worn=.12)


def sword(base, gold):
    """In the right hand. Along z from the guard, flat in x, then moved there."""
    grip, turn, _ = palm(base.bones, "r")
    place = lambda q: grip + np.asarray(q) @ turn.T
    rows = np.r_[np.linspace(0, .80, 15), .86, .905, .935, .955]
    half = np.interp(rows, [0, .10, .80, .86, .905, .935, .955], [.0300, .0275, .0215, .0190, .0135, .0070, .0006])
    thin = np.interp(rows, [0, .80, .955], [.0042, .0030, .0010])
    x = np.array([-1, -.62, -.26, 0, .26, .62, 1])
    top = .078
    faces = []
    for face in (1, -1):
        y = np.array([0, .80, 1., .62, 1., .80, 0]) * face
        deep = np.where(np.abs(x) < .1, np.clip((.62 - rows) / .08, 0, 1)[:, None], 0)
        faces.append(np.stack([x * half[:, None], (y * (1 - deep) + np.sign(y) * .40 * deep) * thin[:, None], np.broadcast_to(rows[:, None] + top, (len(rows), 7))], -1))
    ring = np.concatenate([faces[0], faces[1][:, -2:0:-1]], 1)
    sides = ring.shape[1]
    f = quads_of(len(rows), sides, True)
    g = np.stack(np.meshgrid(np.arange(sides), np.arange(len(rows) - 1)), -1).reshape(-1, 2)
    uv = .01 + .98 * np.stack([g, g + [1, 0], g + [1, 1], g + [0, 1]], 1) / [sides, len(rows) - 1]
    v = place(ring.reshape(-1, 3))
    ob = mesh_object("Marshal_Sword_Blade", v, f, material=blade_stuff(), uv=uv)
    ob["kind"], ob["grid"] = "gear", (len(rows), sides)
    ob.data.set_sharp_from_angle(angle=np.radians(24))
    note(ob.data, "rest", v)
    tie(ob, {"hand_r": 1.})
    edge = ob.data.attributes.new("crease_edge", "FLOAT", "EDGE")
    pairs = np.empty(len(ob.data.edges) * 2, np.int32)
    ob.data.edges.foreach_get("vertices", pairs)
    column = pairs.reshape(-1, 2) % sides
    edge.data.foreach_set("value", ((column[:, 0] == column[:, 1]) & np.isin(column[:, 0], [0, 6])).astype(np.float32))
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.levels, m.render_levels = 1, 3
    bits = Bits()
    # The guard: two wings that sweep towards the blade. Then ferrules, and a pommel with a knob of horn.
    for side in (1, -1):
        line = spline([(0, 0, top - .004), (side * .030, 0, top - .003), (side * .066, 0, top + .010), (side * .100, 0, top + .030), (side * .122, 0, top + .030), (side * .128, 0, top + .016)], 15)
        bits.add(place(tube(line, np.interp(np.linspace(0, 1, 15), [0, .3, .7, 1], [.0135, .0095, .0080, .0050]), 10, flat=((0, 1, 0), .85))), True)
        for k in range(3):
            q = spline([(side * (.022 + .022 * k), 0, top + .002 + .004 * k), (side * (.040 + .022 * k), 0, top + .020 + .006 * k), (side * (.062 + .020 * k), 0, top + .028 + .007 * k)], 7)
            bits.add(place(tube(q, [.0058, .0055, .0050, .0045, .0038, .0030, .0018], 8, flat=((0, 1, 0), .8))), True)
    lathe = lambda z, r: bits.add(place(tube(np.stack([[0, 0, a] for a in z]), r, 16, tip=False)), True)
    lathe([top - .020, top - .016, top - .009, top - .004], [.0145, .0175, .0170, .0140])
    low = -.150
    lathe([low + .012, low + .007, low, low - .006], [.0150, .0175, .0165, .0120])
    for a in np.arange(8) / 8 * 2 * np.pi:  # A cage round the stone.
        z = np.linspace(0, np.pi, 9)
        q = np.stack([np.sin(z) * .0250 * np.cos(a), np.sin(z) * .0250 * np.sin(a), low - .030 + np.cos(z) * .0255], 1)
        bits.add(place(tube(q, .0024, 6)), True)
    lathe([low - .052, low - .056, low - .062, low - .068], [.0090, .0115, .0085, .0015])
    bits.build("Marshal_Sword_Hilt", gold, {"hand_r": 1.})
    stone = Bits()
    z = np.linspace(.05, np.pi - .05, 9)
    stone.add(place(tube(np.stack([[0, 0, low - .030 + np.cos(a) * .0235] for a in z]), np.sin(z) * .0235, 16, tip=False)), True)
    s = Shader("Marshal Stone")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    s.set(Base_Color=s.mix(s.ramp(s.noise(rest, 130, 6), (.4, 0.), (.65, 1.)), (.004, .085, .092), (.030, .300, .290)), Roughness=.10, Coat_Weight=1., Coat_Roughness=.03)
    stone.build("Marshal_Sword_Stone", s.m, {"hand_r": 1.})
    wrap = Bits()
    rows = np.linspace(low + .008, top - .016, 46)
    swell = np.interp(rows, [low, -.04, top], [.0140, .0168, .0150]) + .0012 * np.cos(np.arange(46) * 2 * np.pi / 3)
    wrap.add(place(tube(np.stack([0 * rows, 0 * rows, rows], 1), swell, 12, tip=False, flat=((1, 0, 0), 1.22))), True)
    hide = leather("Marshal Grip", (.050, .026, .016), .5)
    wrap.build("Marshal_Sword_Grip", hide, {"hand_r": 1.}, kind="gear")
    say("sword")


def belts(base, gold):
    """A wide belt at the waist, one that hangs lower with pouches, and the strap that holds the horn."""
    hide = leather()
    tree = solid(("plate", "cloth"), ARMS)
    pelvis = base.bones["pelvis"][1]
    waist = pelvis[2] + .135
    gilt = Bits()

    def around(name, high, tall, off, turns=np.linspace(-180, 180, 49)[:-1], bones=None, lanes=(-1, -.8, 0, .8, 1)):
        rows = []
        for lane in lanes:
            row = []
            for t in turns:
                w = np.radians(t)
                z = high(t) + lane * tall / 2
                way = Vector((np.sin(w), np.cos(w), 0))
                hits = [tree.ray_cast(Vector((0, pelvis[1], high(t) + k * tall / 2)) + way * .5, -way, .4) for k in (-1, 0, 1)]
                far = max(.5 - h[3] if h[0] is not None else .10 for h in hits)
                row.append([way.x * far, pelvis[1] + way.y * far, z])
            rows.append(row)
        p = np.array(rows)
        for _ in range(40):
            far = np.linalg.norm(p[..., :2] - [0, pelvis[1]], axis=-1)
            wide = np.maximum(far, (np.roll(far, 1, 1) + np.roll(far, -1, 1)) / 2)
            p[..., :2] = [0, pelvis[1]] + (p[..., :2] - [0, pelvis[1]]) * (wide / far)[..., None]
        out = unit((p - [0, pelvis[1], 0]) * [1, 1, 0])
        belt = Bits()
        thick = np.array([.001, off, off + .0006, off, .001])[:, None, None] if len(lanes) == 5 else off
        belt.add(np.swapaxes(p + out * thick, 0, 1)[:, ::-1], False, True)
        ob = belt.build(name, hide, bones or {"spine_01": .5, "pelvis": .5}, kind="gear")
        return p[len(lanes) // 2] + out[0] * off, out[0]

    line, out = around("Marshal_Belt", lambda t: waist - .004, .052, .0062)
    front = np.abs(np.linspace(-180, 180, 49)[:-1]).argmin()
    c, n = line[front], out[front]
    # The buckle: a round shield with waves.
    gilt.knob(c + n * .002, n, .0400, .16, 28)
    gilt.knob(c + n * .007, n, .0180, .40, 20)
    w = np.arange(40) / 40 * 2 * np.pi
    for r, thick in ((.0375, .0030), (.0225, .0022)):
        gilt.line(c + n * .0068 + np.stack([np.cos(w) * r, 0 * w, np.sin(w) * r], 1), thick, 6, loop=True)
    w = np.arange(72) / 72 * 2 * np.pi
    for k in (0, np.pi):
        r = .0300 + .0042 * np.sin(w * 9 + k)
        gilt.line(c + n * .0068 + np.stack([np.cos(w) * r, 0 * w, np.sin(w) * r], 1), .0017, 5, loop=True)
    for i in range(0, 48, 3):
        if 3 < abs(i - front) < 21:
            gilt.knob(line[i] + out[i] * .0005, out[i], .0070, .5, 10)
    low, lout = around("Marshal_Belt_Low", lambda t: waist - .060 - .052 * np.cos(np.radians(t + 62)), .034, .0055)
    for i in range(0, 48, 2):
        gilt.knob(low[i] + lout[i] * .0004, lout[i], .0045, .5, 8)
    # Pouches on his right hip.
    bags = Bits()
    for t, wide, tall in ((74, .040, .070), (112, .032, .056)):
        i = np.abs(np.linspace(-180, 180, 49)[:-1] - t).argmin()
        c, n = low[i], lout[i]
        x = unit(np.cross(UP, n))
        v = np.linspace(0, 1, 9)
        rows = []
        for a in v:
            r = np.interp(a, [0, .15, .6, .9, 1.], [.72, .95, 1.08, .92, .55])
            w = np.arange(16) / 16 * 2 * np.pi
            sq = lambda q: np.sign(q) * np.abs(q) ** .6
            rows.append(c + n * (.016 + .013 * r * sq(np.cos(w))[:, None]) + x * wide * r * sq(np.sin(w))[:, None] + UP * (.010 - tall * 1.5 * a))
        bags.add(np.array(rows), True)
        u = np.linspace(-1, 1, 7)[None]
        v = np.linspace(0, 1, 7)[:, None]
        flap = c + n * (.018 + .0165 * np.sin(np.clip(v * 2.4, 0, np.pi / 2)) - .002 * u ** 2)[..., None] + x * (u * wide * 1.06 * (1 - .25 * v ** 3))[..., None] + UP * (.016 - tall * .92 * v * (1 - .18 * u ** 2))[..., None]
        bags.add(flap)
        gilt.knob(c + n * .0345 + UP * (.016 - tall * .74), n, .0085, .5, 12)
    bags.build("Marshal_Pouches", hide, {"pelvis": .8, "thigh_r": .2}, kind="gear")

    # The strap of the horn: from the right shoulder over the breast to the left hip, and up the back.
    everything = solid(("plate", "cloth"), ARMS)
    ends = [(.118, 1.492), (.060, 1.405), (-.010, 1.315), (-.082, 1.222), (-.150, 1.125)]
    path = spline([(x, 0, z) for x, z in ends], 27)
    for q in path:
        hit = everything.ray_cast(Vector((q[0], .6, q[2])), Vector((0, -1, 0)), .8)
        q[1] = hit[0].y if hit[0] is not None else .1
    for _ in range(3):
        path[1:-1, 1] = np.maximum(path[1:-1, 1], (path[:-2, 1] + path[2:, 1]) / 2)
    way = unit(np.gradient(path, axis=0))
    n = unit(np.array([0, 1., 0]) - way * way[:, 1:2])
    side = np.cross(way, n)
    lanes = np.array([-1, -.84, 0, .84, 1])[None, :, None]
    off = np.array([.0005, .0066, .0072, .0066, .0005])[None, :, None]
    strap = Bits()
    strap.add(path[:, None] + side[:, None] * lanes * .0195 + n[:, None] * off)
    strap.build("Marshal_Baldric", hide, {"spine_02": .5, "spine_03": .5}, kind="gear")
    for i in range(2, 26, 3):
        gilt.knob(path[i] + n[i] * .0070, n[i], .0052, .5, 8)
    c, a, s_ = path[17] + n[17] * .0085, way[17], side[17]
    gilt.line(np.array([c + a * .024 * x + s_ * .0255 * y for x, y in ((1, 0), (1, .8), (.8, 1), (0, 1), (-.8, 1), (-1, .8), (-1, 0), (-1, -.8), (-.8, -1), (0, -1), (.8, -1), (1, -.8))]), .0032, 6, loop=True)
    gilt.line(np.array([c - a * .024, c + a * .026]), .0024, 6)
    gilt.build("Marshal_Fittings", gold, {"spine_01": .5, "pelvis": .5})
    say("belts")
