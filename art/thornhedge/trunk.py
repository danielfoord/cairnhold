"""The trunk: a laid hedge. Stakes stand all around it, long stems lean across and weave between them, and a twisted
binding runs along the top. Everything is seen from the chest, but for the hips."""

import numpy as np

from hedge import Core, lay, prickles, spine
from kit import TAU, carve, egg, noise, rng, rod, settle, smin, unit
from shapes import SIDES, at, groove, pick


BIG = 1.06  # How much larger it is than the numbers below.


def body(p):
    """Broad and blunt: high shoulders that run into a hump, and hardly a waist."""
    p = p / BIG
    d = egg(p, (0, -.010, .230), (.355, .275, .320))
    d = smin(d, egg(p, (0, -.130, .455), (.450, .270, .290)), .10)
    for s in SIDES.values():
        d = smin(d, rod(p, (s * .10, -.040, .500), (s * .435, .0, .450), .205, .190), .07)
    return smin(d, egg(p, (0, .0, -.020), (.265, .215, .170)), .09) * BIG


def ring(a, z, x=1.):
    """A place near the trunk, at an angle from the front and a height. It still has to be laid on it."""
    wide = np.interp(z, [-.15, .1, .35, .6, .75], [.30, .39, .62, .58, .34])
    deep = np.interp(z, [-.15, .1, .35, .6, .75], [.24, .30, .34, .34, .24])
    return at(np.sin(a) * wide * x, np.cos(a) * deep * x - np.interp(z, [.2, .7], [.0, .13]), z) * BIG


def weave(part):
    """Gives back the lines of its stems, for thorns to grow on."""
    def rough(p):
        x, y = p[..., 0], p[..., 1]
        a = np.arctan2(x, y + .05)
        q = np.stack([np.sin(a) * .4, np.cos(a) * .4, p[..., 2] * .22], -1)
        return body(p) + .020 * groove(q, 14, 3) + .008 * groove(q + 5, 34, 3) - .020 * (noise(p, 7) - .5)

    carve((-.72, -.56, -.26), (.72, .46, .92), .0125, rough, part, k=.05)
    lines = []
    n = 17
    for i in range(n):  # The stakes, from the waist up over the shoulders.
        a = (i + .5) * TAU / n + rng.normal() * .05
        r = pick(.017, .036)
        s, c = np.sin(a), np.cos(a)
        lean = pick(-.22, .22)
        path = [ring(a, -.17), ring(a + lean * .5, .05), ring(a + lean, .32), ring(a + lean, .56), at(s * .29, -.14 + c * .18, .85), at(s * .05, -.16 + c * .06, .91)]
        lines.append(lay(part, body, path, r, beats=5, phase=i * np.pi, lift=.10, over=.60))
    for s in SIDES.values():  # The laid stems: low at the breastbone, over the side, and up to the back.
        for i in range(13):
            u = i / 12
            r = pick(.018, .046) * (1 - .15 * u)
            a0, a1 = s * (.02 + .10 * (i % 3) - .10), s * pick(2.7, 3.9)
            z0, z1 = -.10 + .56 * u + pick(-.02, .02), .20 + .62 * u
            path = [ring(a0 + (a1 - a0) * t, z0 + (z1 - z0) * (t ** .85) + .05 * np.sin(np.pi * t)) for t in np.linspace(0, 1, 7)]
            lines.append(lay(part, body, path, r, beats=7, phase=i * np.pi + (s > 0) * 1.3, lift=1.0, over=.70, sunk=True))
    for s in SIDES.values():  # Over the shoulders, from the breast to the shoulder blades.
        for i in range(6):
            x = s * (.10 + .075 * i)
            r = pick(.020, .046)
            path = np.array([at(x * .55, .25, .30 - i * .02), at(x * .9, .22, .50), at(x * 1.02, .08, .74), at(x * 1.0, -.14, .82), at(x * .92, -.36, .66), at(x * .8, -.42, .40)]) * BIG + rng.normal(size=(6, 3)) * .018
            lines.append(lay(part, body, path, r, beats=3, phase=i * 2.1, lift=1.05, over=.45, sunk=True))
    return lines


def binding(part):
    """Two long briars twisted around each other, along the top of the hedge."""
    lines = []
    for turn in (0, np.pi):
        a = np.linspace(-2.75, 2.75, 90)
        z = .40 + .10 * np.cos(a) * -1 + .02 * np.sin(a * 5)
        line = settle(body, np.array([ring(b, c) for b, c in zip(a, z)]), .095 + .016 * np.sin(a * 13 + turn), 12)
        line[:, 2] += .018 * np.cos(a * 13 + turn)
        part.tube(line, np.array([.4, 1, 1, 1.1, 1, .9, 1, .4]) * .0165, sides=14, step=.005, ridge=.14, k=pick(.6, .9))
        out = unit(line - at(0, -.08, .40))
        lines.append((line, out, .0165))
    return lines


def crawlers(part, n):
    """Young briars that wander over everything."""
    lines = []
    for _ in range(n):
        a, z, s = pick(-np.pi, np.pi), pick(-.05, .5), pick(-1, 1)
        path = [ring(a + s * t * pick(1.0, 1.4), z + t * pick(.1, .3) + pick(-.05, .05)) for t in np.linspace(0, 1, 6)]
        lines.append(lay(part, body, path, pick(.0065, .0125), beats=6, phase=pick(0, 6), lift=5.4, over=1.6, k=(.6, 1.), sides=10, taper=(.5, 1, 1, .9, .8, .2)))
    return lines


def great_thorns(part, rows):
    """The long ones, out of the back and shoulders. Each: where on the trunk, which way, how long, how thick."""
    for p, way, long, r in rows:
        p = settle(body, at(*p) * BIG, .02, 12)
        spine(part, p, unit(at(*way)), long, r, bend=pick(-.02, .09), spurs=int(long / .16), kink=.028)


def fan(n, tilt=0., long=(.34, .74), r=(.024, .038), side=(.26, .42)):
    """Thorns like rays, no two alike: a high row out of the hump, a lower one behind, and a few on each shoulder."""
    rows = []
    for i in range(n):
        u = (i + pick(.2, .8)) / n * 2 - 1
        size = rng.random() ** .8
        rows.append(((u * .44, -.20 - .10 * (i % 2), .66 - .10 * u * u), (u * .85 + tilt + rng.normal() * .16, -.40 - .22 * (i % 2) + rng.normal() * .12, .90 - .25 * abs(u)),
                     (long[0] + (long[1] - long[0]) * size) * (1.05 - .20 * abs(u)), r[0] + (r[1] - r[0]) * size))
    for i in range(n - 2):
        u = (i + pick(.2, .8)) / (n - 2) * 2 - 1
        size = rng.random()
        rows.append(((u * .44, -.42, .44 - .08 * (i % 2)), (u * .75 + rng.normal() * .16, -.95, .34 + rng.normal() * .2), (long[0] + (long[1] - long[0]) * size) * .74, (r[0] + (r[1] - r[0]) * size) * .85))
    for s in SIDES.values():
        for x, y, z, w, k in ((.50, -.04, .60, (.70, -.12, .72), 1.), (.56, .10, .50, (.92, .40, .34), .72), (.50, -.20, .54, (.74, -.55, .50), .86)):
            rows.append(((s * x, y, z), (s * w[0], w[1] + rng.normal() * .15, w[2] + rng.normal() * .15), pick(*side) * k, pick(*r) * .8))
    return rows


def stubs(part, cut, spots):
    """Where the hedge was laid: a stem cut through aslant with one blow, orange inside. Each: where, which way, how long,
    how thick. It is longer where other stems would lie over its face."""
    hedge = np.vstack(part.v)
    for p, way, long, r in spots:
        way = unit(at(*way))
        p = settle(body, at(*p) * BIG, .03, 12)
        side = unit(np.cross(way, rng.normal(size=3)))
        q = hedge - p
        up = q @ way
        over = up[(np.linalg.norm(q - up[:, None] * way, axis=1) < r * 1.5) & (up < .20)]
        long = float(np.clip(np.r_[0, over].max() + r * .5, long, long + .10))
        end = p + way * long + side * long * .10
        part.tube([p - way * .08, p, p + way * long * .5 + side * long * .06, end - way * r * .75], r * np.array([.9, 1.1, 1., 1.02, 1.]), sides=22, step=.005, ridge=.12, k=.1)
        face = unit(way + side * pick(.5, .9))  # Aslant.
        a = unit(np.cross(face, way))
        b = np.cross(face, a)
        long_way = 1 / max(face @ way, .4)
        th, far = np.linspace(0, TAU, 40, endpoint=False), np.linspace(0, 1, 9)
        rim = 1 + .05 * np.sin(th * 3 + pick(0, 6)) + .03 * np.sin(th * 7 + pick(0, 6))
        rows = [end + way * r * .55 + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None] * long_way) * (r * 1.03 * f * rim)[:, None] + face * .0012 * np.sin(f * 34) for f in far]
        rows.append(rows[-1] - way * r * 1.6)
        v = np.vstack(rows)
        i, j = np.arange(9)[:, None] * 40, np.arange(40)[None]
        cut.add(v, np.stack([i + j, i + 40 + j, i + 40 + (j + 1) % 40, i + (j + 1) % 40], -1).reshape(-1, 4), v, np.r_[np.repeat(.05 * np.abs(np.sin(far * 17)), 40), np.full(40, .9)])


# --- Hips ------------------------------------------------------------------

def hips(part, briar):
    def shape(p):
        d = egg(p, (0, -.010, -.010), (.270, .205, .165))
        for s in SIDES.values():
            d = smin(d, rod(p, (s * .10, 0, .0), (s * .165, 0, -.070), .150, .135), .05)
        return smin(d, egg(p, (0, .0, .160), (.240, .190, .160)), .08)

    carve((-.42, -.32, -.30), (.42, .32, .36), .0062, lambda p: shape(p) + .016 * groove(p * [1, 1, .3], 16, 3) - .018 * (noise(p, 8) - .5), part, k=.05)
    core = Core([(0, 0, -.13), (0, -.005, .02), (0, -.005, .16), (0, -.01, .33)], [.215, .222, .205, .230])
    core.a, core.b = core.a * 1.22, core.b * .96
    lines = []
    for i in range(15):
        a = (i + .5) * TAU / 15
        r = pick(.026, .038)
        turn = .75
        path = [at(np.sin(a + turn * t) * w * 1.18, np.cos(a + turn * t) * w * .95, z) for t, z, w in ((0, -.14, .19), (.3, .0, .225), (.6, .14, .212), (1, .31, .225))]
        lines.append(lay(part, shape, path, r, lift=.35))
    for i, z in enumerate((-.015, .035, .080)):  # Bound around with more of itself.
        a = np.linspace(0, TAU * 1.12, 26) + i * 2.0
        path = np.stack([np.sin(a) * .31, np.cos(a) * .25, z + .035 * np.sin(a * 1 + i * 2) + np.linspace(-.02, .02, 26)], 1)
        lines.append(lay(part, shape, path, pick(.020, .027), beats=9, phase=i * 2, lift=2.0, over=.35, k=(.3, .6), n=80))
    return shape, lines


def fringe(part, prickle, shape, n=17):
    """Boughs that hang over its thighs: they hide where the legs begin, and swing."""
    lines = []
    for i in range(n):
        a = (i + rng.random() * .6) * TAU / n
        s, c = np.sin(a), np.cos(a)
        long = pick(.20, .34) * (1.10 if abs(s) > .5 else .92)
        p = settle(shape, at(s * .31, c * .24, pick(.0, .06)), .035, 8)
        out = at(s, c * .9, 0)
        r = pick(.016, .027)
        line = np.array([p + at(0, 0, .05) - out * .03, p + out * .02, p + out * (.055 + .02 * rng.random()) + at(0, 0, -long * .45), p + out * (.050 + pick(-.01, .05)) + at(pick(-.02, .02), 0, -long)])
        part.tube(line, r * np.array([.8, 1.1, 1., .95, .75, .50, .04]), sides=13, step=.006, ridge=.18, wobble=.02, k=pick(.1, .6))
        t = np.linspace(0, 1, 12)[:, None]
        lines.append((np.vstack([line[1] + (line[2] - line[1]) * t, line[2] + (line[3] - line[2]) * t[1:]]), np.tile(out, (23, 1)), r))
    prickles(prickle, lines, n * 6, .035, .085)
