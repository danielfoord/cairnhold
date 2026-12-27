"""What was in the ground when the hedge grew: old bones, and what is left of the horses and riders that it stopped."""

import numpy as np

from hedge import lay
from kit import TAU, carve, egg, noise, rng, rod, settle, smax, smin, spline, unit
from shapes import around, at, ball, groove, pick
from trunk import body, ring


def ribs(part, wood, s, rows, front=.35, off=.075):
    """Ribs of an ox around one side of the trunk, and stems that have grown over them. Each: height, how far, thickness."""
    lines = []
    for z, end, r in rows:
        a = np.linspace(2.75, end, 14)
        path = np.array([ring(s * b, z + .085 * np.sin((b - end) / (2.75 - end) * np.pi) - .10 * (1 - (b - end) / (2.75 - end)) ** 2) for b in a])
        line = settle(body, path, off, 12)
        out = unit(line - at(0, -.05, .3))
        part.tube(line, r * np.array([.9, 1.05, 1., .95, .95, 1., 1.10, 1.2, .80]), sides=20, step=.005, ridge=.05, wobble=.01, wide=((0, 0, 1.), 1.55), k=.75)
        lines.append(line)
    for a in (2.35, 1.75, 1.15, .75):
        path = [ring(s * (a + t * .35 - .17), rows[0][0] - .06 + (rows[-1][0] - rows[0][0] + .14) * t) for t in np.linspace(0, 1, 6)]
        lay(wood, body, path, pick(.012, .018), beats=len(rows) * 1.0, phase=pick(0, 3), lift=6.2, over=1.9, k=(.3, .7), sides=13)


def long_bone(part, a, b, r):
    """A shin or a thigh, with its knuckles."""
    a, b = np.array(a, float), np.array(b, float)
    way = unit(b - a)
    side = unit(np.cross(way, [.2, .3, 1.]))
    part.tube([a, a * .75 + b * .25 + side * r * .3, a * .3 + b * .7 + side * r * .2, b], r * np.array([1.5, 1.15, .90, .82, .85, 1.05, 1.5]), sides=22, step=.004, ridge=.06, k=.8)
    for end, d in ((a, -1), (b, 1)):
        for x in (-1, 1):
            ball(part, end + side * x * r * .85 + way * d * r * .3, r * 1.12, 14, .25, .8, (1, 1, 1))
