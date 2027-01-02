"""Burdock: its leaves, which the Burrcaster wears, and its burrs, which he throws."""

import numpy as np

from kit import Shader, noise, spline, unit
from plates import sheet, tie
from tools import mesh_object, mine, note, ramp


class Drape:
    """A surface round something, by angle from the front in degrees and share of the way down. Each row of
    `shape`: that share, how wide and how deep it is there, and where its middle is in y and z."""

    def __init__(self, shape):
        rows = np.asarray(shape, float)
        fine = spline(np.c_[rows[:, [1, 2, 4, 3, 0]]], 400)
        self.rows = fine[np.argsort(fine[:, 4], kind="stable")]

    def __call__(self, turn, down):
        turn, down = np.broadcast_arrays(np.radians(np.asarray(turn, float)), np.asarray(down, float))
        wide, deep, z, y = (np.interp(down, self.rows[:, 4], self.rows[:, i]) for i in range(4))
        return np.stack([np.sin(turn) * wide, y + np.cos(turn) * deep, z], -1)

    def out(self, turn, down):
        a = self(np.asarray(turn) + 2., down) - self(np.asarray(turn) - 2., down)
        b = self(turn, np.asarray(down) + .01) - self(turn, np.asarray(down) - .01)
        return unit(np.cross(a, b) + 1e-9)


HEART = (0, .30), (.05, .74), (.14, .96), (.27, 1.), (.45, .88), (.65, .62), (.84, .29), (.95, .10), (1, .01)


def leaf(name, on, material, bones, turn, top, bottom, wide, layer=1, lean=0., curl=1., tip=.02, seed=0, rows=17, columns=9, levels=3):
    """A leaf on a Drape, its stalk up. `wide` is half its width in metres, `lean` how many degrees its tip
    is to one side, `curl` how much its edges stand up, and `tip` how far its end does."""
    own = np.random.default_rng(seed)
    t = np.linspace(0, 1, rows)[:, None]
    u = np.linspace(-1, 1, columns)[None]
    edge = np.interp(t, *zip(*HEART)) * wide * (1 + .16 * (own.random((rows, 2)) - .5)[:, [0] * (columns // 2) + [0] + [1] * (columns // 2)])
    back = .16 * np.abs(u) ** 1.6 * np.clip(1 - t * 2.4, 0, 1)  # Lobes beside the stalk.
    down = np.maximum(top + (bottom - top) * (t - back), .03)
    size = np.linalg.norm(on(turn, down)[..., :2] - on(turn + 180, down)[..., :2], axis=-1) / 2
    angle = turn + lean * t + np.degrees(u * edge / np.maximum(size, .05))
    wave = own.random(4) * 6.3
    lift = .0055 * layer + curl * (.020 * np.abs(u) ** 2.2 + .010 * np.abs(u) ** 2 * np.sin(t * 11 + wave[0] + (u > 0) * wave[1])) + .006 * np.sin(t * 5 + wave[2])
    # Its end hooks outwards and up, like the bracts of a burr.
    hook = np.clip((t - .42) / .58, 0, 1) ** 1.9
    p = on(angle, down) + on.out(angle, down) * (lift + tip * hook)[..., None] + np.array([0, 0, 1.]) * (tip * .75 * hook ** 1.6)[..., None]

    def veins(f):
        a = np.abs(f.u - .5) * 2
        main = np.exp(-(a / .055) ** 2) * (1.15 - f.v)
        side = np.abs(((f.v * 8.5 - a * 1.7 * (1 - .4 * f.v)) % 1) - .5) * 2  # 1 on a vein.
        small = 1 - np.abs(2 * noise(f.p + seed, 105) - 1)
        puffed = (1 - side ** 3) * ramp(a, .05, .25)
        d = .0030 * main + .0011 * side ** 10 * (1 - .5 * a) + .0016 * puffed * (noise(f.p + seed, 30) + .3) - .0007 * small ** 6
        return d + .0050 * (noise(f.p + 3 * seed, 17) - .5) * a

    ob = sheet("Burrcaster_" + name, p, on.out(angle, down), material, bones, levels, veins, kind="leaf")
    a, b = np.broadcast_arrays(np.abs(u), t)
    note(ob.data, "leaf", np.stack([a, b, 0 * a + own.random()], -1).reshape(-1, 3))
    m = ob.modifiers.new("Solidify", "SOLIDIFY")
    m.thickness, m.offset = .0016, 0.
    return ob


def leaves():
    """Dull green that turns to straw and rust from its edges, with red stalks and veins."""
    s = Shader("Burrcaster Leaf")
    mine(s.m)
    at = s.node("SeparateXYZ", {0: s.node("Attribute", attribute_name="leaf").outputs["Vector"]}).outputs
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    m = s.math
    broad, fine, blots = s.noise(rest, 14, 6), s.noise(rest, 260, 4), s.noise(rest, 55, 5)
    green = s.ramp(broad, (.34, (.016, .024, .009)), (.52, (.040, .052, .016)), (.70, (.082, .088, .028)))
    dry = s.ramp(blots, (.34, (.034, .016, .009)), (.55, (.098, .050, .020)), (.72, (.190, .112, .044)))
    withered = m("ADD", m("ADD", m("MULTIPLY", m("POWER", at[0], 2.5), .42), m("MULTIPLY", m("POWER", at[1], 3.), .30)), m("ADD", m("MULTIPLY", broad, .75), m("MULTIPLY", at[2], .34)))
    c = s.mix(s.ramp(withered, (.66, 0.), (.92, 1.)), green, dry)
    c = s.mix(s.ramp(blots, (.63, 0.), (.69, .75)), c, (.040, .020, .012))  # Spots of rot.
    a = m("ABSOLUTE", at[0])
    main = m("MULTIPLY", s.ramp(a, (.030, 1.), (.085, 0.)), m("SUBTRACT", 1.1, at[1]))
    bow = m("FRACT", m("SUBTRACT", m("MULTIPLY", at[1], 8.5), m("MULTIPLY", m("MULTIPLY", a, 1.7), m("SUBTRACT", 1., m("MULTIPLY", at[1], .4)))))
    side = s.ramp(m("ABSOLUTE", m("SUBTRACT", bow, .5)), (.415, 0.), (.485, .60))
    c = s.mix(m("MAXIMUM", main, side), c, (.120, .030, .048))
    c = s.mix(s.ramp(s.cavity(.025), (.15, .80), (.75, 0.)), c, (.010, .009, .005))
    s.set(Base_Color=c, Roughness=s.ramp(fine, (.3, .62), (.7, .82)), Subsurface_Weight=.10, Subsurface_Radius=(.6, 1., .2), Subsurface_Scale=.004, Specular_IOR_Level=.20)
    s.bump(s.math("ADD", fine, blots), .0006, .8)
    return s.m


# --- Burrs ---------------------------------------------------------------------------------

def one_burr(r, hooks=170, seed=0):
    """A ball of hooked bracts with a tuft of florets on top, along +Z. Points, quads, and for each point how
    far along its hook it is, plus 2 for florets."""
    own = np.random.default_rng(seed)
    v, f, k, count = [], [], [], 0

    def spike(p, out, bow, long, thick, steps, tint, first=0.):
        nonlocal count
        x = unit(np.cross(out, bow) + 1e-9)
        y = np.cross(x, out)
        t = np.linspace(0, 1, steps)[:, None, None]
        line = p[None, None] + out * (t * long) + y * (long * .30 * np.clip(t - .62, 0, 1) ** 1.6 * 4)
        line = line - out * (long * .55 * np.clip(t - .80, 0, 1) ** 1.2)
        a = np.arange(4) * np.pi / 2
        ring = np.cos(a)[None, :, None] * x + np.sin(a)[None, :, None] * y
        q = line + ring * thick * (1 - t * .93)
        i, j = np.meshgrid(np.arange(steps - 1) * 4, np.arange(4), indexing="ij")
        n = (j + 1) % 4
        v.append(q.reshape(-1, 3)), f.append(np.stack([i + j, i + n, i + n + 4, i + j + 4], -1).reshape(-1, 4) + count)
        k.append(np.repeat(first + tint * t.ravel(), 4))
        count += steps * 4

    rows, sides = 11, 16
    th, ph = np.linspace(.02, np.pi - .02, rows)[:, None], np.arange(sides)[None] * 2 * np.pi / sides
    ball = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th) + 0 * ph], -1).reshape(-1, 3) * r * .66
    i, j = np.meshgrid(np.arange(rows - 1) * sides, np.arange(sides), indexing="ij")
    n = (j + 1) % sides
    v.append(ball), f.append(np.stack([i + j, i + sides + j, i + sides + n, i + n], -1).reshape(-1, 4)), k.append(np.zeros(len(ball)))
    count += len(ball)
    golden = np.pi * (3 - 5 ** .5)
    for i in range(hooks):
        z = 1 - 2 * (i + .5) / hooks
        if z > .80:
            continue
        way = np.array([np.sqrt(1 - z * z) * np.cos(golden * i), np.sqrt(1 - z * z) * np.sin(golden * i), z])
        way = unit(way + own.normal(size=3) * .09 + [0, 0, .22])
        spike(way * r * .60, way, unit(own.normal(size=3) * .5 + [0, 0, 1.]), r * own.uniform(.44, .60), r * .058, 7, 1.)
    for i in range(54):
        a, far = golden * i, np.sqrt((i + .5) / 54) * .42
        p = np.array([np.cos(a) * far, np.sin(a) * far, .60]) * r
        way = unit(np.array([np.cos(a) * far * 1.5, np.sin(a) * far * 1.5, 1.]) + own.normal(size=3) * .10)
        spike(p, way, unit(own.normal(size=3)), r * own.uniform(.42, .66), r * .040, 4, 1., 2.)
    return np.concatenate(v), np.concatenate(f), np.concatenate(k)


def turned_to(way, seed):
    """A turn that takes +Z to a way."""
    z = unit(np.asarray(way, float))
    x = unit(np.cross(z, np.random.default_rng(seed).normal(size=3)))
    return np.stack([x, np.cross(z, x), z], 1)


def burrs(name, places, material, bones, hooks=170):
    """Several burrs as one object. Each place: its middle, its size and where its flower looks."""
    v, f, k, count = [], [], [], 0
    for i, (c, r, way) in enumerate(places):
        p, q, tint = one_burr(r, hooks, seed=i)
        v.append(p @ turned_to(way, i).T + c), f.append(q + count), k.append(tint)
        count += len(p)
    v, f = np.concatenate(v), np.concatenate(f)
    ob = mesh_object("Burrcaster_" + name, v, f, material=material)
    ob["kind"], ob["places"] = "burr", [float(x) for c, r, way in places for x in (*c, r, *way)]
    note(ob.data, "k", np.concatenate(k))
    note(ob.data, "rest", v)
    tie(ob, bones)
    return ob


def burr_stuff():
    s = Shader("Burrcaster Burr")
    mine(s.m)
    k = s.node("Attribute", attribute_name="k").outputs["Fac"]
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    broad = s.noise(rest, 22, 4)
    hook = s.ramp(k, (.0, (.018, .014, .007)), (.40, (.100, .070, .026)), (1., (.400, .270, .110)))
    hook = s.mix(s.ramp(broad, (.45, 0.), (.65, .55)), hook, (.090, .030, .018))
    floret = s.ramp(s.math("SUBTRACT", k, 2.), (0., (.060, .010, .060)), (.45, (.270, .040, .250)), (1., (.620, .210, .560)))
    s.set(Base_Color=s.mix(s.math("GREATER_THAN", k, 1.5), hook, floret), Roughness=.58, Subsurface_Weight=.08, Subsurface_Scale=.003)
    return s.m


def ember_stuff():
    """The same burrs on fire: charred hooks that glow at their ends, and flames for florets."""
    s = Shader("Burrcaster Ember Burr")
    mine(s.m)
    k = s.node("Attribute", attribute_name="k").outputs["Fac"]
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    hot = s.ramp(s.noise(rest, 60, 4), (.38, 0.), (.62, 1.))
    flower = s.math("GREATER_THAN", k, 1.5)
    at = s.math("SUBTRACT", k, s.math("MULTIPLY", flower, 2.))
    glow = s.mix(flower, s.math("MULTIPLY", s.ramp(at, (.35, .04), (.95, 1.)), hot), s.ramp(at, (0., 1.), (1., .55)))
    s.set(Base_Color=(.014, .008, .005, 1), Roughness=.85, Emission_Color=s.ramp(glow, (0., (.9, .05, .003)), (.55, (1., .20, .015)), (1., (1., .52, .11))), Emission_Strength=s.math("MULTIPLY", glow, 2.2))
    return s.m
