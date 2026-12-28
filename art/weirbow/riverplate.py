"""Ford Plate for an archer: a breastplate with a keel and river waves, one great shoulder like a mussel
shell on the side of the bow, plates on shins and knees, and a steel cap over the hood. The other
shoulder stays free, for the arm that draws. It takes the place of the cape.

Each piece keeps its shape and is made once, in a space of its own: see `spaces`.
"""

import numpy as np

import hood
import marshboots
import stance as S
from kit import egg, noise, rod, say, settle, slope, smax, spline, unit
from shapes import buckle, dome, plate, ramp, ribbon, rivets, table
from stance import at

UP = at(0, 0, 1)


def dents(p, much=1.):
    """What hooves and hooks have left."""
    return (noise(p, 17) - .5) * .0022 * much + .0060 * much * np.clip(noise(p + 2., 13) - .72, 0, 1) * 3


def spaces():
    """Where the left shoulder and both shins are in the pose that was taken: turn and shift."""
    found = {}
    s = -1
    arm = unit(S.ELBOW[s] - S.SHOULDER[s])
    f = S.frame_at(at(0, -.02, 1.36))
    # It turns halfway with the arm, so that it stays over the shoulder.
    down = unit(arm * .55 - f[:, 2] * .60)
    ahead = f[:, 1] if S.POSE != "drawn" else unit(f[:, 1] * .8 + f[:, 0] * .1)
    ahead = unit(ahead - down * (ahead @ down))
    found["shoulder"] = np.stack([np.cross(ahead, -down), ahead, -down], 1), S.SHOULDER[s]
    z = -arm  # And along the arm itself.
    x = f[:, 0] * .8 - f[:, 1] * .2 if S.POSE != "drawn" else at(.45, 0, -.9)
    x = unit(x - z * (x @ z))
    found["arm"] = np.stack([x, np.cross(z, x), z], 1), S.SHOULDER[-1]
    for s, foot in S.FEET.items():
        up = unit(S.KNEE[s] - S.ANKLE[s])
        a = (S.TOES[s] + S.KNEES[s]) / 2
        front = at(np.sin(a), np.cos(a), 0)
        front = unit(front - up * (front @ up))
        found["shin" + S.SIDES[s]] = np.stack([np.cross(front, up), front, up], 1), S.ANKLE[s]
    return found


# --- The breastplate, on the upright trunk -------------------------------------------------

def bottom(p):
    return S.BELT + .040 + .55 * p[..., 0] ** 2


def cuirass(p):
    x, z = p[..., 0], p[..., 2]
    d = S.torso(p) - .0330 - .0060 * ramp(z, 1.16, 1.30)
    d = d - .0150 * np.exp(-(np.maximum(z - bottom(p), 0) / .020) ** 2)
    front = ramp(p[..., 1], .00, .05)
    keel = .0220 * np.exp(-np.abs(x) / .030) * np.exp(-((z - 1.235) / .120) ** 2)
    waves = 0
    for i in range(3):  # They break on the keel.
        line = 1.128 + .026 * i + .0100 * np.cos(np.abs(x) * 62 + .4) * (1 - .15 * i)
        waves = waves + .0036 * np.exp(-((z - line) / .0042) ** 2)
    fan = np.abs(x) / (.060 + .55 * np.clip(z - 1.13, 0, 1))
    flutes = .0026 * np.abs(np.sin(fan * np.pi * 1.5)) ** .7 * ramp(np.abs(x), .012, .030) * ramp(z, 1.200, 1.235) * ramp(-z, -1.415, -1.375)
    return (d - front * (keel + (waves + flutes) * ramp(.150 - np.abs(x), 0, .03)) + dents(p)) * .95


def cut(p, front):
    """Above 0 outside a plate. On the side that draws, the hole for the arm is deeper."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    neck = 1.468 - (.047 if front else .018) * np.exp(-(x / .064) ** 4)
    wide, = table(np.clip(z, 1.18, 1.48), [(1.18, .240), (1.225, .212), (1.255, .176), (1.290, .150), (1.340, .136), (1.400, .128), (1.480, .120)])
    wide = wide - .022 * (x > 0) * ramp(z, 1.23, 1.33)
    d = smax(z - neck, (np.abs(x) - wide) * .80, .012)
    return smax(smax(d, bottom(p) - z, .004), -y - .012 if front else y + .020, .010)


def body(steel, gold, straps):
    for front in (True, False):
        low, high = (at(-.25, -.05, 1.05), at(.25, .25, 1.48)) if front else (at(-.25, -.24, 1.05), at(.25, .01, 1.50))
        plate(steel, gold, low, high, .0031, cuirass, lambda p: cut(p, front), .0036, .0046)
        for x in np.linspace(-.105, .105, 7):
            q = at(x, .17 if front else -.19, 0)
            rivets(gold, [q + UP * (bottom(q) + .026)], cuirass, .0018, .0044)
    solid = lambda p: np.minimum(S.torso(p), rod(np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1), (.03, -.034, 1.520), (.16, -.012, 1.470), .038, .044))
    for s in S.SIDES:
        line = spline([(s * .086, .130, 1.418), (s * .085, .090, 1.480), (s * .083, .020, 1.516), (s * .082, -.040, 1.524), (s * .084, -.105, 1.488), (s * .086, -.138, 1.425)], 80)
        line = settle(solid, line, .0400, 8)
        for _ in range(40):
            line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
            line = line + slope(solid, line) * np.maximum(.0370 - solid(line), 0)[:, None]
        out = slope(solid, line)
        ribbon(straps, line, out, .0290, .0044, 1.)
        buckle(gold, line[14] + out[14] * .0032, out[14], line[15] - line[13], .0400, .0280, .0027)
        for z in (1.150, 1.205):
            a = np.linspace(-.080, .060, 40)
            p = np.stack([np.full(40, s * .20), a - .015, np.full(40, z)], -1)
            for _ in range(20):
                p = p - at(s, 0, 0) * (cuirass(p) - .0032)[:, None] * .9
            ribbon(straps, p, slope(cuirass, p), .0220, .0038, 1.)
            for i in (3, 36):
                n = slope(cuirass, p[i][None])[0]
                dome(gold, p[i] + n * .0016, n, .0050)
    say("breastplate")


# --- The shoulder: x to the inside, y ahead and z up from the joint --------------------------

def shoulder(steel, gold):
    """A shell with broad ribs, that opens from a hinge near the neck and goes down over the arm."""
    c, hinge = at(-.012, .000, -.016), at(.060, -.002, .088)
    spread = unit(at(-.70, 0, -.72))

    def ribs(p):
        q = p - hinge
        return np.arctan2(q[..., 1], q @ spread), np.linalg.norm(q, axis=-1)

    def shell(p):
        q = p - c
        turn, far = ribs(p)
        flare = .0200 * np.clip((far - .200) / .08, 0, 1.3) ** 2
        rings = .0011 * np.sin(far * 210) * ramp(far, .05, .09)
        ridge = np.abs(np.cos(turn * 4.5)) ** .75
        return (egg(q, (0, 0, 0), (.1060, .1220, .1080)) - .0074 * ridge * ramp(far, .02, .10) - flare - rings + dents(p, .4)) * .92

    def edge(p):
        turn, far = ribs(p)
        reach = .272 - .034 * np.abs(turn) ** 1.7 + .0150 * np.abs(np.cos(turn * 4.5)) ** .6
        d = smax(far - reach, np.abs(turn) - 1.36, .03)
        return smax(d, p[..., 0] - .058, .010)

    plate(steel, gold, at(-.21, -.19, -.19), at(.10, .19, .15), .0027, shell, edge, .0038, .0050)
    q = settle(shell, hinge[None] + at(-.034, 0, .02), .0, 10)[0]
    dome(gold, q, slope(shell, q[None])[0], .0165, .6, 20)
    for turn in np.radians([-60, -20, 20, 60]):
        way = unit(spread * np.cos(turn) + at(0, 1, 0) * np.sin(turn))
        rivets(gold, [hinge + way * .075 + at(-.01, 0, .03)], shell, .0018, .0046)
    say("shoulder")


def lames(steel, gold, straps):
    """Two plates below it, that go with the arm: z is up along it, and -x is outside."""
    outer = at(-1, 0, 0)
    for far, r in ((.186, .0800), (.146, .0860)):
        m = at(0, 0, -far)
        surface = lambda p: (np.hypot(p[..., 0], p[..., 1]) - r + .24 * (p[..., 2] - m[2]) - .0040 * np.exp(-((p[..., 2] - m[2] + .012) / .004) ** 2)) * .96
        rim = lambda p: smax(np.abs(p[..., 2] - m[2] - .16 * np.maximum(-p[..., 0], 0) + .010) - .0245, .010 - p @ outer, .012)
        plate(steel, gold, m - .14, m + .14, .0029, surface, rim, .0032, .0038)
    a = np.linspace(-2.6, 2.6, 60)
    for z, r in ((-.186, .0660),):
        q = np.stack([np.cos(a) * r, np.sin(a) * r, 0 * a + z], -1)
        ribbon(straps, q, unit(q * [1, 1, 0]), .0190, .0034, 1.)


# --- Shins and knees: x to the right, y ahead and z up from the ankle ------------------------

class _Leg:
    """A leg that stands upright, for the shape of the boot."""

    def middle(self, z):
        return at(0, 0, 1) * np.asarray(z, float)[..., None]


def shins(plates, trims, straps):
    leg = _Leg()
    for s in S.SIDES:
        steel, gold, leather = plates[s], trims[s], straps[s]
        real = lambda p: p * at(s, 1, 1) + at(0, 0, S.ANKLE[s][2])  # As the boot has it: x to the outside, and z from the ground.

        def surface(p):
            q = real(p)
            d = marshboots.shaft(q, leg) - .0165 - .0070 * np.exp(-np.abs(q[..., 0]) / .010) * (q[..., 1] > 0) - .0100 * np.exp(-((q[..., 2] - .335) / .020) ** 2)
            return (d + dents(p, .4)) * .95

        def edge(p):
            q = real(p)
            turn = np.abs(np.arctan2(q[..., 0], q[..., 1] + .004))
            low = .148 + .028 * np.cos(np.clip(turn, 0, 1.5)) ** 2
            return smax(smax((turn - np.radians(78)) * .058, q[..., 2] - .336 - .012 * np.cos(turn * 2), .012), low - q[..., 2], .012)

        plate(steel, gold, at(-.12, -.09, .03), at(.12, .12, .29), .0027, surface, edge, .0032, .0042)
        knee = at(0, .010, .418)

        def cop(p):
            q = p - knee
            turn = np.arctan2(q[..., 0], q[..., 1] + .02)
            return (egg(q, (0, 0, 0), (.0840, .0880, .0760)) - .0100 * np.exp(-np.abs(q[..., 0]) / .009) - .0030 * np.abs(np.cos(turn * 5)) ** .8 * ramp(np.abs(q[..., 2]), .01, .05) + dents(p, .4)) * .93

        def rim(p):
            q = p - knee
            turn = np.arctan2(q[..., 0], q[..., 1] + .02)
            high = .055 * np.clip(np.cos(turn * .80), 0, 1) ** .7
            return smax(np.abs(q[..., 2] + .008) - high, np.abs(turn) - 1.50 - .12 * (turn * s > 0), .012)

        plate(steel, gold, knee - .125, knee + .125, .0027, cop, rim, .0034, .0044)
        for z in (.120, .215):
            turn = np.radians(np.linspace(72, 288, 60))
            q = np.stack([np.sin(turn) * .07, np.cos(turn) * .07, np.full(60, z)], -1)
            boot = lambda p: marshboots.shaft(real(p), leg)
            for _ in range(5):
                q = settle(boot, q, .0110, 2)
                q[:, 2] = z
            ribbon(leather, q, slope(boot, q), .0190, .0034, 1.)
        turn = np.radians(np.linspace(82, 278, 60))
        q = knee + np.stack([np.sin(turn) * .0870, np.cos(turn) * .0850 - .004, 0 * turn - .008], -1)
        ribbon(leather, q, unit((q - knee) * [1, 1, 0]), .0210, .0036, 1.)
    say("shins")


# --- The cap, in the head's space --------------------------------------------------------------

def cap(steel, gold):
    def surface(h):
        comb = .0200 * np.exp(-np.abs(h[..., 0]) / .0065) * np.exp(-((h[..., 1] + .020) / .085) ** 2) * ramp(h[..., 2], .06, .10)
        turn = np.arctan2(h[..., 0], h[..., 1] + .02)
        flutes = .0018 * np.abs(np.sin(turn * 6)) ** .7 * ramp(h[..., 2], .055, .075) * ramp(-h[..., 2], -.135, -.115)
        return (hood.head(h) - .0215 - comb - flutes + dents(h, .35)) * .95

    def edge(h):
        turn = np.abs(np.degrees(np.arctan2(h[..., 0], h[..., 1] + .02)))
        low = np.interp(turn, [0, 35, 60, 90, 120, 150, 180], [.094, .086, .060, .026, .012, -.010, -.020])
        return (low - h[..., 2]) * .85

    plate(steel, gold, at(-.14, -.19, -.06), at(.14, .15, .19), .0026, surface, edge, .0036, .0050)
    for a in (75, 110, 150, 210, 250, 285):
        t = np.radians(a)
        low = np.interp(min(a, 360 - a), [0, 35, 60, 90, 120, 150, 180], [.094, .086, .060, .026, .012, -.010, -.020])
        rivets(gold, [at(np.sin(t) * .11, np.cos(t) * .11 - .02, low + .016)], surface, .0018, .0044)
    say("cap")
