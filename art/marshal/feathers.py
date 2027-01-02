"""Heron feathers for the helm and the mantle: each one a small grid of quads."""

import numpy as np

from kit import Shader, unit
from plates import quads_of, tie
from tools import mesh_object, mine, note


def vane(t, blunt=2.4):
    """Half the width of a feather as a share of its widest, from the root at 0 to the tip at 1."""
    return np.clip(.22 + .78 * np.clip(t / .34, 0, 1) ** .75, 0, 1) * np.sqrt(np.clip(1 - np.clip((t - .55) / .45, 0, 1) ** blunt, 0, 1)) + .015


class Plumage:
    """Feathers that are one object. `tone` is 0 for white ones, up to 1 for dark ones."""

    def __init__(self, seed=1):
        self.v, self.f, self.at, self.tones, self.count = [], [], [], [], 0
        self.own = np.random.default_rng(seed)

    def add(self, line, side, wide, tone, across=5, curl=.18, blunt=2.4):
        """Along a line of points. `side` is which way it's wide, and `curl` how much it's hollow."""
        line = np.asarray(line, float)
        t, s = np.linspace(0, 1, len(line))[:, None], np.linspace(-1, 1, across)[None]
        way = unit(np.gradient(line, axis=0))
        side = np.broadcast_to(np.asarray(side, float), line.shape)
        side = unit(side - way * (side * way).sum(1, keepdims=True))
        out = np.cross(side, way)
        half = wide * .5 * vane(t, blunt)
        own = self.own
        ragged = 1 - .22 * own.random((len(line), across)) * np.abs(s)
        a = s * half * ragged
        p = line[:, None] + side[:, None] * a[..., None] - out[:, None] * (curl * np.abs(a) ** 1.5 / max(wide, .01) ** .5)[..., None] + way[:, None] * (np.abs(s) * half * .55 * t)[..., None]
        self.v.append(p.reshape(-1, 3))
        self.grid = len(line), across
        self.f.append(quads_of(len(line), across) + self.count)
        self.count += p[..., 0].size
        self.at.append(np.stack(np.broadcast_arrays(s, t, own.random()), -1).reshape(-1, 3))
        self.tones.append(np.full(p[..., 0].size, tone))

    def build(self, name, material, bones=None, smooth=2):
        v, f = np.concatenate(self.v), np.concatenate(self.f)
        at = np.concatenate(self.at)
        # Each has its own small square of the UV map.
        each = np.repeat(np.arange(len(self.v)), [len(x) for x in self.v])
        wide = int(np.ceil(np.sqrt(len(self.v) * 4)))
        tall = int(np.ceil(len(self.v) / wide))
        uv = np.stack([(each % wide + .06 + .88 * (at[:, 0] * .5 + .5)) / wide, (each // wide + .03 + .94 * at[:, 1]) / tall], 1)
        ob = mesh_object(name, v, f, material=material, uv=uv[f])
        ob["kind"], ob["grid"] = "feathers", self.grid  # Each feather has so many rows and columns.
        note(ob.data, "barb", at)
        note(ob.data, "tone", np.concatenate(self.tones))
        note(ob.data, "rest", v)
        if bones:
            tie(ob, bones)
        m = ob.modifiers.new("Subdivision", "SUBSURF")
        m.levels, m.render_levels = 1, smooth
        return ob


def heron(name="Marshal Feathers", light=(.70, .655, .57), dark=(.030, .050, .060), tip=(.055, .085, .100)):
    """White at the root and slate blue at the tip, with barbs that part here and there."""
    s = Shader(name)
    mine(s.m)
    m = s.math
    barb = s.node("SeparateXYZ", {0: s.node("Attribute", attribute_name="barb").outputs["Vector"]}).outputs
    tone = s.node("Attribute", attribute_name="tone").outputs["Fac"]
    off = m("ABSOLUTE", barb[0])
    slant = m("SUBTRACT", m("MULTIPLY", barb[1], 1.), m("MULTIPLY", off, .16))
    lines = m("SINE", m("MULTIPLY", m("ADD", slant, m("MULTIPLY", barb[2], 9.)), 420.))
    seed = s.node("CombineXYZ", {0: m("MULTIPLY", slant, 26.), 1: m("SIGN", barb[0]), 2: m("MULTIPLY", barb[2], 60.)}).outputs[0]
    streak = s.noise(seed, 1., 5)
    edge = m("ADD", m("SUBTRACT", barb[1], m("MULTIPLY", tone, -.55)), m("MULTIPLY", m("SUBTRACT", streak, .5), .35))
    c = s.mix(s.ramp(streak, (.3, 0.), (.75, .55)), light, tuple(x * .66 for x in light))
    c = s.mix(s.ramp(edge, (.98, 0.), (1.26, 1.)), c, tip)
    c = s.mix(s.ramp(tone, (.55, 0.), (.95, 1.)), c, s.mix(streak, dark, tip))
    shaft = s.ramp(off, (.035, 1.), (.060, 0.))
    c = s.mix(shaft, c, s.mix(tone, (.50, .40, .27), (.050, .042, .036)))
    c = s.mix(s.ramp(s.cavity(.020), (.10, .75), (.70, 0.)), c, (.035, .036, .036))
    s.set(Base_Color=c, Roughness=.62, Sheen_Weight=.25, Subsurface_Weight=.06, Subsurface_Scale=.004)
    s.bump(m("ADD", m("MULTIPLY", lines, .00016), m("ADD", m("MULTIPLY", streak, .0011), m("MULTIPLY", shaft, .0007))), 1., .9)
    return s.m
