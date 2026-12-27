"""The detailed twin of the game's shapes, to paint them from: the same stems, with bark, and sprays of blossom."""

import numpy as np

import trunk
from head import SIZE, gap, lump
from hedge import sprays
from kit import Part, TAU, carve, egg, noise, rng, rod, smax, smin, unit
from lowpoly import PROTO, sampled
from shapes import SIDES, at, ball, begin, groove, pick


def cores(name, part):
    """The rounded middles, with bark."""
    if name == "Trunk":
        trunk_ = trunk.body

        def rough(p):
            a = np.arctan2(p[..., 0], p[..., 1] + .05)
            q = np.stack([np.sin(a) * .4, np.cos(a) * .4, p[..., 2] * .22], -1)
            return trunk_(p) + .024 * groove(q, 12, 3) + .010 * groove(q + 5, 30, 3) - .024 * (noise(p, 7) - .5)

        carve((-.72, -.56, -.26), (.72, .46, .92), .0085, rough, part, k=.05)
    elif name == "Hips":
        def shape(p):
            d = egg(p, (0, -.010, -.010), (.270, .205, .165))
            for s in SIDES.values():
                d = smin(d, rod(p, (s * .10, 0, .0), (s * .165, 0, -.070), .150, .135), .05)
            return smin(d, egg(p, (0, .0, .160), (.240, .190, .160)), .08)

        carve((-.42, -.32, -.30), (.42, .32, .36), .0065, lambda p: shape(p) + .016 * groove(p * [1, 1, .3], 16, 3) - .018 * (noise(p, 8) - .5), part, k=.05)
    elif name == "Head":
        def shape(p):
            q = p / SIZE
            return smax(lump(q) + .008 * groove(q * [1, .3, 1], 22, 3), -gap(q), .012) * SIZE

        carve((-.36, -.40, -.28), (.36, .50, .33), .0060, shape, part, k=.02)


def spray(number, bold):
    """A spray to cut out, made like those of the high-detail model: 0 and 1 from above, 2 and 3 from the side. `bold` has
    fewer and larger flowers, for far away. It fits on a card."""
    begin(900 + number)
    petals, wood, size, full = Part("TwinPetals"), Part("TwinTwigs"), .030 if bold else .0195, .26 if bold else .62
    if number < 2:
        a = np.arange(40) * 2.39996
        out = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        sprays(wood, Part("Prickles"), petals, out * rng.uniform(0, .040, 40)[:, None], out, 24, .060, .118, full=full, size=size, up=0.)
    else:
        line = wood.tube([(0, -.147, 0), (.012, -.07, .004), (-.006, .0, 0), (.004, .085, .004)], [.0085, .0070, .0060, .0035], sides=12, step=.005, ridge=.12, k=.4)
        p = line[np.linspace(len(line) * .30, len(line) - 1, 24).astype(int)]
        out = unit(np.stack([(-1.) ** np.arange(24), np.linspace(.3, 1.6, 24), np.zeros(24)], 1))
        sprays(wood, Part("Prickles"), petals, p, out, 20, .050, .105, full=full, size=size, up=0.)
    return petals, wood


def twins(s, wanted):
    """Parts to build, with the name of their material, by the name of what is painted from them."""
    made = {}
    for name, stems in s.grown.items():
        if not wanted(name):
            continue
        begin(700 + sum(name.encode()))
        part = Part("Twin" + name)
        for line, r, k in stems:
            line, r = sampled(line, r, 80)
            thorn = name == PROTO + "Thorn"
            part.tube(line, r, sides=36, step=.0055, ridge=.10 if thorn else .20, k=0. if thorn else k, tip_k=1. if thorn else None)
        cores(name, part)
        made[name] = [(part, "Thorn" if name == PROTO + "Thorn" else "Blackthorn")]
    part = Part("TwinEmbers")
    for p in s.embers:
        first = len(part.k)
        ball(part, p, .035, 24, .35, 0., (1.45, .95, 1.0))
        d = unit(part.v[first] - p) @ unit(at(.1 * np.sign(p[0]), 1, .15))
        part.k[first] = np.clip(.40 + .70 * d, 0, 1)
    made["Embers"] = [(part, "FaintEmber")]
    return made
