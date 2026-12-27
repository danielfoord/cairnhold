"""The head: no skull and no face, but a gap in a hedge. A crooked bough lies across it like a brow, and both its ends
have grown into antlers. Something bars the gap, and embers are awake behind it.

Seen from where it turns on the neck, looking along +Y.
"""

import numpy as np

from hedge import lay, prickles, spine
from kit import TAU, carve, egg, noise, rng, rod, settle, smax, smin, spline, unit
from shapes import SIDES, at, ball, groove, pick

EYE = at(.064, .218, .006)
SIZE = 1.16


def lump(p):
    """What the stems lie on: a low blunt wedge with a hollow in front."""
    d = egg(p, (0, .110, .040), (.178, .215, .150))
    d = smin(d, egg(p, (0, .205, -.075), (.118, .125, .075)), .05)
    return smin(d, rod(p, (0, -.14, -.02), (0, .06, .0), .135, .150), .06)


def gap(p):
    return egg(p, (0, .330, .000), (.138, .135, .078))


def skull(wood):
    carve((-.30, -.34, -.24), (.30, .42, .28), .0040, lambda p: smax(lump(p) + .008 * groove(p * [1, .3, 1], 22, 3), -gap(p), .012), wood, k=.02)
    lines = []
    for i in range(13):  # From the brow back over the crown, and down into the shoulders.
        u = (i / 12 - .5) * 2 + rng.normal() * .03
        r = pick(.019, .029)
        path = [at(u * .150, .300 - .05 * u * u, .085 + .01 * (i % 2)), at(u * .175, .215, .165 - .07 * u * u), at(u * .190, .080, .185 - .09 * u * u), at(u * .175, -.080, .125 - .06 * u * u), at(u * .165, -.220, .03 - .05 * u * u)]
        lines.append(lay(wood, lump, path, r, beats=2, phase=i * 2.4, lift=.55, over=.5))
    for s in SIDES.values():  # From the chin back around the cheeks.
        for i in range(6):
            u = i / 5
            r = pick(.018, .027)
            path = [at(-s * .035 * (1 - u), .325 - .05 * u, -.135 + .055 * u), at(s * (.070 + .05 * u), .292 - .03 * u, -.120 + .085 * u), at(s * .165, .200, -.095 + .150 * u), at(s * .205, .060, -.075 + .170 * u),
                    at(s * .180, -.100, -.065 + .130 * u), at(s * .120, -.240, -.060 + .08 * u)]
            lines.append(lay(wood, lump, path, r, beats=3, phase=i * np.pi + s, lift=.65, over=.55))
    for i in range(5):  # Under the chin.
        x = (i - 2) * .045
        lines.append(lay(wood, lump, [at(x * .5, .325, -.125), at(x, .240, -.165), at(x * 1.2, .080, -.150), at(x * 1.3, -.16, -.12)], pick(.018, .025), lift=.4))
    return lines


def bough(wood, prickle, look):
    """One crooked limb from the tip of an antler, over the brow, to the tip of the other. Blackthorn grows in elbows."""
    line = np.array(look["bough"], float)
    r = np.array(look["bough_r"], float)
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
        spine(prickle, end + (before - end) * .2, end - before, .085, .0100, bend=.05)
    prickles(prickle, lines, look.get("bough_thorns", 46), .022, .065)
    return c, big


def embers(ember, eyes):
    for s in eyes:
        first = len(ember.k)
        p = EYE * [s, 1, 1]
        ball(ember, p, .0245, 30, .30, 0.)
        d = unit(ember.v[first] - p) @ unit(at(s * .1, 1, -.05))
        ember.k[first] = np.clip(.30 + .75 * d, 0, 1)


def bars_of_thorn(prickle, rows):
    """A gate of thorns, let down in front of the gap. Each: where across, how long, how thick, how far it leans."""
    for x, long, r, lean in rows:
        spine(prickle, at(x, .335 - 1.4 * x * x, .080), at(lean, .10, -1), long, r, bend=.09, up=(0, 1, 0), sides=18)


def bars_of_bone(bone, rows):
    """Ribs that close over the gap from both sides, like fingers. Each: side, how high, how far round, how thick."""
    for s, z, far, r in rows:
        a = np.linspace(-1.95, far, 22)  # From behind the cheek to the front.
        x, y = -np.sin(a - .0) * .212, .115 + np.cos(a) * .232
        line = np.stack([s * -x * -1, y, z + .030 * np.cos(a) - .012 * np.sin(a * 2)], 1)
        bone.tube(line, r * np.array([.85, 1.0, 1.0, .95, .95, 1.0, 1.12, .85]), sides=18, step=.004, ridge=.05, wobble=.006, wide=((0, 0, 1.), 1.45), k=.75)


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
