"""Arms and legs: bundles of stems, heaviest at the forearms, with hands that close around the stake and blunt feet."""

import numpy as np

from hedge import Core, briars, bundle, prickles, spine
from kit import carve, egg, noise, rod, smax, smin, unit
from shapes import around, at, groove, pick
from stance import ANKLE, FORE, GRIP, SHIN, STAKE, THIGH, UPPER


def limb(wood, prickle, points, radii, n, r, turn, count, long=(.03, .09), wraps=4, wrap=.0100, inner=0, bulge=0., lift=.15, uneven=(.58, 1.30), over=0):
    """A core, stems around it, briars around those, and thorns. No thorns on the side of the body: `inner` is that along x.
    `over` stems were laid across the others."""
    core = Core(points, radii)
    c = core.c
    wood.tube(c[::4], np.interp(np.linspace(0, 1, 9), np.linspace(0, 1, len(core.r)), core.r) * .96, sides=40, step=.012, ridge=.05, k=.05)
    lines = bundle(wood, core, n, r, turn, lift, first=pick(0, 6), bulge=bulge, uneven=uneven)
    lines += briars(wood, core, over, r * .52, -turn * 2.4, ends=(.06, .94), k=(0., .4), base=r * .90, lift=.7)
    young = briars(wood, core, wraps, wrap, -turn * 4.2, base=r * .95)
    keep = (lambda p, w: w[:, 0] * inner < .45) if inner else None
    prickles(prickle, lines, count, *long, keep=keep)
    prickles(prickle, young, count // 2, .016, .040, keep=keep)
    return core, lines


def upper_arm(wood, prickle, s):
    limb(wood, prickle, [(-s * .045, -.005, .085), (s * .012, -.004, .015), (s * .022, -.004, -.090), (s * .008, .0, -.250), (0, 0, -UPPER - .045)], [.110, .158, .158, .122, .100], 12, .036, .85, 54,
         inner=-s, uneven=(.42, 1.42), over=3)
    for a, z, long, w in ((.05, -.02, .27, .75), (-.75, -.07, .22, .45), (.45, -.13, .17, .5)):  # Great ones on the shoulder.
        d = unit(at(s * np.cos(a), np.sin(a), w))
        spine(prickle, at(s * (.155 + .030) * np.cos(a), .185 * np.sin(a), z), d, long * pick(.9, 1.15), .0205, bend=.12, spurs=1)


def forearm(wood, prickle, s):
    limb(wood, prickle, [(0, .004, .060), (0, -.004, -.030), (s * .010, .004, -.130), (s * .006, .008, -.250), (0, .0, -FORE + .055), (0, 0, -FORE - .020)], [.092, .140, .168, .150, .102, .078],
         14, .037, 1.05, 74, long=(.03, .10), uneven=(.45, 1.38), over=2)
    for y, z, w, long in ((-.13, -.01, (0, -.85, .50), .25), (-.165, -.10, (s * .30, -.95, .30), .20), (-.160, -.19, (s * .2, -.95, .25), .155)):  # A row at the elbow, that points back.
        spine(prickle, at(s * w[0] * .1, y, z), at(*w), long * pick(.9, 1.1), .0215 * (long / .25) ** .5, bend=.10, spurs=1)


def thigh(wood, prickle, s):
    limb(wood, prickle, [(-s * .010, 0, .070), (s * .012, 0, -.030), (s * .014, .006, -.150), (s * .006, .006, -.280), (0, 0, -THIGH - .045)], [.110, .146, .150, .124, .096], 11, .037, .70, 42, inner=-s)


def shin(wood, prickle, s):
    limb(wood, prickle, [(0, -.004, .050), (0, -.006, -.030), (0, -.014, -.120), (0, -.010, -.250), (0, 0, -SHIN - .020)], [.090, .114, .122, .098, .086], 10, .034, .75, 44, inner=-s)
    for x, z, long in ((.2, -.005, .135), (-.3, -.050, .110)):  # At the knee.
        spine(prickle, at(x * .11, .125, z), at(x, 1, .42), long, .0175, bend=.1)


def foot(wood, prickle, s):
    """Blunt and heavy, like the foot of an old hedge: four thick stems run forward from the ankle, and two back."""
    sole = -ANKLE

    def shape(p):
        d = egg(p, (0, -.010, -.060), (.092, .120, .062))
        d = smin(d, rod(p, (0, -.004, .03), (0, .0, -.05), .078, .086), .03)
        d = smin(d, rod(p, (0, .05, -.055), (s * .01, .150, -.080), .075, .055, (1.5, 1, 1)), .03)
        return smax(d, sole + .003 - p[..., 2], .006)

    carve((-.24, -.20, sole - .02), (.24, .30, .14), .0055, lambda p: shape(p) + .010 * groove(p * [1, .3, 1], 24, 3) - .012 * (noise(p, 12) - .5), wood, k=.05)
    toes = []
    for x, long, r in ((-.082, .275, .035), (-.028, .335, .041), (.030, .325, .040), (.086, .255, .034)):
        tilt = x * 1.05 + s * .02
        flat = sole + r * .92
        line = [(x * .55, -.02, .070), (x * .80, .050, .010), (x + tilt * .30, .125, flat + .020), (x + tilt * .72, long * .68, flat), (x + tilt * .95 + pick(-.01, .01), long * .88, sole + r * .55), (x + tilt * 1.15 + pick(-.02, .02), long, sole + .004)]
        wood.tube(line, r * np.array([.75, .95, 1.08, 1.0, 1.12, .96, .84, .60, .36, .08]), sides=16, step=.006, ridge=.17, wobble=.018, k=pick(0, .3))
        for t, side, size in ((.45, -1, .050), (.62, 1, .060), (.80, -1, .042)):  # Thorns to both sides, that dig in.
            p = at(x + tilt * t * 1.05, long * t, flat + r * .25)
            spine(prickle, p + at(side * r * .55, 0, 0), at(side * .75, .75, .10), size * pick(.8, 1.2), .0088, bend=-.10, sides=9)
        toes.append((np.linspace(line[2], line[4], 8), np.tile(at(0, 0, 1.), (8, 1)), r))
    for x in (-.050, .052):
        r = .034
        line = [(x * .7, -.03, .075), (x, -.080, .000), (x * 1.3, -.130, sole + r * 1.1), (x * 1.5, -.175, sole + r * .9)]
        wood.tube(line, r * np.array([.8, 1., 1.1, 1.05, .75, .30]), sides=16, step=.007, ridge=.15, wobble=.014, k=pick(0, .3))
    for z, lean in ((.030, .012), (.004, -.015)):
        wood.tube(around((0, -.002, z), (0, lean * 9, 1), (.118, .112), 1.15, 28, .03, pick(0, 6)), [.006, .013, .014, .013, .013, .005], sides=12, step=.004, k=pick(.5, .8))
    prickles(prickle, toes, 11, .018, .042)


def hand(wood, prickle, s):
    """Three thick fingers and a thumb. The stake lies along x at GRIP, and the thumb is on the side of its point."""
    c, out, down = GRIP, at(0, 1, 0), at(0, 0, -1)

    def shape(p):
        d = egg(p, (0, -.008, -.070), (.112, .058, .092))
        d = smin(d, rod(p, (0, 0, .045), (0, -.004, -.050), .076, .078), .04)
        d = smin(d, egg(p, (-s * .075, -.040, -.040), (.052, .055, .060)), .03)  # The ball of the thumb.
        q = p - c
        return smax(d, STAKE + .002 - np.hypot(q[..., 1], q[..., 2]), .006)

    carve((-.20, -.17, -.24), (.20, .13, .14), .0046, lambda p: shape(p) + .008 * groove(p * [1, 1, .3], 26, 3) - .010 * (noise(p, 14) - .5), wood, k=.05)
    turn = lambda a, far: c + (out * np.cos(a)[:, None] + down * np.sin(a)[:, None]) * far[:, None]
    lines = []
    for x, r, long in ((-s * .068, .0315, 1.), (s * .004, .0340, 1.03), (s * .076, .0315, .96)):
        a = np.linspace(-.75, 3.30 * long, 22)
        far = STAKE + r * np.interp(a, [-.75, -.1, .5, 1.6, 3.2], [1.3, 1.22, 1.06, 1.0, .98])
        p = turn(a, far) + at(1, 0, 0) * (x * np.interp(a, [-.75, .3, 3.2], [.80, 1.0, .94]))[:, None]
        size = r * np.interp(a, [-.75, -.2, .22, .60, 1.05, 1.50, 1.95, 2.35, 3.0, 3.3], [.90, 1.0, 1.20, .96, .92, 1.17, .94, .92, 1.08, .72])
        wood.tube(p, size, sides=18, step=.0046, ridge=.13, wobble=.006, k=pick(.0, .3))
        way = unit(p[-1] - p[-3])
        spine(prickle, p[-1] - way * .008, way + at(0, -.22, 0), .062, r * .56, bend=-.06, up=(0, 1, 0))
        d = unit(p[6] - c)
        spine(prickle, p[6] + d * r * .75, d + at(0, 0, .35), pick(.055, .085), .0125, bend=.12)
        lines.append((p[2:14], unit(p[2:14] - c), r))
        wood.tube([(x * .45, .034, .070), (x * .62, .046, -.010), (x * .82, .044, -.070), p[2] + d * r * .35, p[5] + d * r * .3], np.array([.55, .72, .70, .62, .22]) * r, sides=14, step=.004, ridge=.16,
                  wobble=.010, k=pick(.2, .6))
    r = .0345
    a = np.linspace(5.55, 3.05, 18)
    far = STAKE + r * np.interp(a, [3.0, 4.6, 5.55], [.98, 1.02, 1.25])
    p = turn(a, far) + at(1, 0, 0) * (-s * np.interp(a, [3.0, 4.6, 5.6], [.150, .146, .110]))[:, None]
    p = np.vstack([at(-s * .030, -.010, -.010), at(-s * .070, -.024, .012), p])
    wood.tube(p, r * np.array([.7, 1.0, 1.05, 1.18, .96, .92, 1.08, 1.12, .90, .66]), sides=18, step=.0046, ridge=.13, wobble=.006, k=pick(.0, .3))
    way = unit(p[-1] - p[-3])
    spine(prickle, p[-1] - way * .008, way, .058, r * .56, bend=.05)
    for z in (.040, .064):
        wood.tube(around((0, 0, z), (pick(-.2, .2), pick(-.2, .2), 1), (.096, .088), 1.2, 28, .02, pick(0, 6)), [.005, .011, .012, .012, .005], sides=12, step=.004, k=pick(.5, .9))
    prickles(prickle, lines, 9, .014, .030)
