"""The head: no skull and no face, but a gap in a hedge. A crooked bough lies across it like a brow, and both its ends
have grown into antlers. Something bars the gap, and embers are awake behind it.

Seen from where it turns on the neck, looking along +Y.
"""

import numpy as np

from hedge import lay, prickles, spine
from kit import TAU, carve, egg, noise, rng, rod, settle, smax, smin, spline, unit
from shapes import SIDES, at, ball, groove, pick

EYE = at(.064, .176, -.030)
SIZE = 1.16  # How much larger it is than the numbers below.


def lump(p):
    """What the stems lie on: a low blunt wedge with a hollow in front."""
    d = egg(p, (0, .110, .040), (.178, .215, .150))
    d = smin(d, egg(p, (0, .205, -.075), (.118, .125, .075)), .05)
    return smin(d, rod(p, (0, -.14, -.02), (0, .06, .0), .135, .150), .06)


def gap(p):
    return egg(p, (0, .335, -.008), (.146, .190, .092))


def skull(wood):
    carve((-.30, -.34, -.24), (.30, .42, .28), .0062, lambda p: smax(lump(p) + .008 * groove(p * [1, .3, 1], 22, 3), -gap(p), .012), wood, k=.02)
    lines = []
    for i in range(34):  # From the brow back over the crown, and down into the shoulders.
        u = (i / 33 - .5) * 2 + rng.normal() * .06
        r = .008 + .014 * rng.random() ** 1.6
        path = rng.normal(size=(5, 3)) * [.022, .010, .014] + [at(u * .150, .300 - .05 * u * u, .085 + .01 * (i % 2)), at(u * .175, .215, .165 - .07 * u * u), at(u * .190, .080, .185 - .09 * u * u), at(u * .175, -.080, .125 - .06 * u * u), at(u * .165, -.220, .03 - .05 * u * u)]
        lines.append(lay(wood, lump, path, r, beats=pick(2, 4), phase=i * 2.4, lift=1.2, over=1.3, sides=12))
    for s in SIDES.values():  # From the chin back around the cheeks.
        for i in range(9):
            u = i / 8
            r = .011 + .015 * rng.random()
            path = [at(-s * .040 * (1 - u), .325 - .04 * u, -.160 + .030 * u), at(s * (.070 + .070 * u), .292 - .035 * u, -.146 + .066 * u), at(s * (.150 + .025 * u), .195, -.115 + .165 * u), at(s * .205, .060, -.075 + .170 * u),
                    at(s * .180, -.100, -.065 + .130 * u), at(s * .120, -.240, -.060 + .08 * u)]
            lines.append(lay(wood, lump, path, r, beats=3, phase=i * np.pi + s, lift=.8, over=.8, sides=14))
    for i in range(5):  # Under the chin.
        x = (i - 2) * .045
        lines.append(lay(wood, lump, [at(x * .5, .325, -.125), at(x, .240, -.165), at(x * 1.2, .080, -.150), at(x * 1.3, -.16, -.12)], pick(.018, .025), lift=.4))
    return lines


def bough(wood, prickle, look):
    """One crooked limb from the tip of an antler, over the brow, to the tip of the other. Blackthorn grows in elbows."""
    line = np.array(look["bough"], float)
    line[:, 0] *= 1 + .5 * np.clip(np.abs(line[:, 0]) - .22, 0, 1)  # Its ends reach wide.
    r = np.array(look["bough_r"], float) * .88
    c = wood.tube(line, np.interp(np.linspace(0, 1, 24), np.linspace(0, 1, len(r)), r), sides=24, step=.0045, ridge=.20, wobble=.016, k=.12)
    big = np.interp(np.linspace(0, 1, len(c)), np.linspace(0, 1, len(r)), r)
    lines = [(c[::6], np.tile(at(0, .3, 1.), (len(c[::6]), 1)), .020)]
    for t, way, long in look["tines"]:
        j = int(t * (len(c) - 1))
        way = unit(at(*way))
        side = unit(np.cross(way, rng.normal(size=3)))
        thick = big[j] * .74
        tine = wood.tube([c[j] - way * thick, c[j] + way * long * .22 + side * long * .03, c[j] + way * long * .60 - side * long * .05, c[j] + way * long + at(0, 0, .10) * long], thick * np.array([1.2, .92, .78, .66, .48, .30, .04]),
                         sides=16, step=.0045, ridge=.16, wobble=.012, k=.2, tip_k=.5)
        lines.append((tine[::4], np.tile(at(0, 0, 1.), (len(tine[::4]), 1)), thick * .6))
        spine(prickle, tine[-3], tine[-1] - tine[-5], .055, thick * .26, bend=.03)
    for end, before in ((c[0], c[6]), (c[-1], c[-7])):
        if np.linalg.norm(end - at(0, .3, .1)) < .33:
            way = unit(end - before)
            a = unit(np.cross(way, [.2, .3, 1.]))
            for i in range(13):  # Snapped off, in splinters.
                th, far = i * 2.4, (r[0] if end is c[0] else r[-1]) * np.sqrt((i + .5) / 13) * .95
                p = end + (a * np.cos(th) + np.cross(way, a) * np.sin(th)) * far
                wood.tube([p - way * .03, p, p + way * pick(.010, .060)], [.0095, .0085, .0010], sides=7, step=.006, ridge=.2, k=pick(.7, 1.))
            continue
        spine(prickle, end + (before - end) * .2, end - before, .085, .0100, bend=.05)
    prickles(prickle, lines, look.get("bough_thorns", 46), .022, .065)
    return c, big


def embers(ember, eyes):
    for s in eyes:
        first = len(ember.k)
        p = EYE * [s, 1, 1]
        ball(ember, p, .0205, 24, .45, 0., (1.15, 1, .85))
        d = unit(ember.v[first] - p) @ unit(at(s * .1, 1, -.05))
        ember.k[first] = np.clip(.30 + .75 * d, 0, 1)


def bars_of_thorn(prickle, wood, rows, across=()):
    """A gate of thorns, let down in front of the gap, and briars woven through it. Each bar: where across, how long, how
    thick, how far it leans. Each briar: how high at both ends."""
    front = lambda x: .345 - 1.5 * x * x
    for x, long, r, lean in rows:
        spine(prickle, at(x, front(x), .085), at(lean, .06, -1), long, r, bend=.06, up=(0, 1, 0), sides=16, kink=.02, tip=.84)
    lines = []
    for n, (z0, z1) in enumerate(across):
        x = np.linspace(-.165, .165, 34)
        weave = np.sin((x / .165 * len(rows) / 2 + n) * np.pi) * .015
        line = np.stack([x, front(x) + weave - .02 * (np.abs(x) > .15), z0 + (z1 - z0) * (x / .33 + .5) + .006 * np.sin(x * 40 + n)], 1)
        wood.tube(line, np.array([.6, 1, 1.05, 1, 1, .8, .5]) * .0085, sides=12, step=.004, ridge=.14, wobble=.006, k=.8)
        lines.append((line[::3], np.tile(at(0, 1., 0), (len(line[::3]), 1)), .0085))
    if lines:
        prickles(prickle, lines, 12, .014, .032)


def bars_of_bone(bone, rows, long=.170):
    """The ribs of an ox, still on their breastbone: it looks out through them as through a visor. Each: side, how high it
    starts, where it meets the breastbone, how thick, and how much of it is left."""
    front = lambda z: .392 - .9 * (z + .03) ** 2
    z = np.linspace(.082, .082 - long, 60)
    line = np.stack([.004 * np.sin(z * 40), front(z), z], 1)
    knots = np.linspace(0, 1, 60) * 5
    bone.tube(line, .0125 * (1 + .30 * np.cos(knots * 2 * np.pi)) * np.interp(knots, [0, .3, 4.6, 5], [1.1, 1, .95, .55]), sides=20, step=.0028, ridge=.05, wide=((1., 0, 0), 1.9), k=.7)
    for s, z, end, r, left in rows:
        line = spline(np.array([(s * .140, .000, z - .010), (s * .214, .100, z + .012), (s * .218, .215, z + .010), (s * .165, .322, z * .7 + end * .3), (s * .085, .380, z * .3 + end * .7 - .004), (s * .014, front(end) - .004, end)]), 40)
        size = np.interp(np.linspace(0, 1, 40), [0, .3, .8, .93, 1], [.9, 1.05, .92, .85, 1.1])
        n = int(40 * left)
        bone.tube(line[:n], r * size[:n], sides=18, step=.004, ridge=.06, wobble=.006, wide=((0, .2, 1.), 1.7), k=.80, tip_k=.55 if left == 1 else .3)


def crossed(wood, prickle):
    """Boughs that have fallen across the gap, like a barred stile. They hide one of the embers."""
    lines = []
    for path, r in ((((-.170, .235, -.125), (-.105, .322, -.080), (-.010, .356, -.020), (.070, .345, .045), (.130, .305, .095)), .0205),
                    (((.165, .235, -.105), (.120, .312, -.070), (.052, .352, -.005), (.030, .352, .070), (.035, .330, .110)), .0130),
                    (((-.030, .300, -.150), (-.024, .345, -.100), (-.012, .372, -.020), (-.018, .360, .060), (-.040, .330, .110)), .0110),
                    (((-.178, .215, .010), (-.120, .305, .012), (-.040, .362, -.050), (.060, .345, -.090), (.130, .270, -.120)), .0100)):
        path = np.array(path)
        wood.tube(path, r * np.array([.8, 1., 1.1, .95, 1.05, .9]), sides=16, step=.004, ridge=.18, wobble=.016, k=pick(.1, .5))
        lines.append((spline(path, 12), np.tile(at(0, 1., 0), (12, 1)), r))
    prickles(prickle, lines, 20, .018, .050)


def grown_shut(wood, prickle):
    """Stems that have closed the gap from side to side, but for one crack."""
    lines = []
    for i in range(7):
        z = -.085 + .150 * i / 6
        s = (-1) ** i
        r = pick(.017, .024)
        path = [at(-s * .150, .235, z - .02), at(-s * .080, .312, z + .006), at(0, .342, z + s * .010), at(s * .080, .312, z - .006), at(s * .150, .235, z + .02)]
        wood.tube(path, r * np.array([.7, 1., 1.1, .95, 1.05, .9, .6]), sides=16, step=.004, ridge=.18, wobble=.016, k=pick(.1, .4))
        lines.append((spline(np.array(path), 10), np.tile(at(0, 1., 0), (10, 1)), r))
    prickles(prickle, lines, 26, .020, .055)
