"""The Marshal's animations. They move the skeleton in skeleton.py, and both models can have them.

He looks along +Y, and his right side is +X. Every clip is a function of time that says how he stands:
hips, trunk, head, feet, and where the sword is. Hands and feet follow that.
"""

import os
import sys

import bpy
import numpy as np

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

import bones as shared  # noqa: E402
from bones import FPS, TAU, ease, keys  # noqa: E402
from kit import unit  # noqa: E402
from skeleton import Stance, drape, mixed, spin, tilt  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that the feet don't slide.
RUN, WALK = 3.4, 1.45
# Seconds that each blow takes, and when it lands.
STRIKE, STRIKE_HIT = 1.2, 0.5
SWEEP, SWEEP_HIT = 1.2, 0.5
# What he does when he uses an ability: orders with a raised sword, and the horn.
DRILL, HORN = 2.0, 2.4
DIE = 2.8

NEUTRAL = .165  # How far apart his ankles are from the middle.


class Pose:
    """In metres and degrees. `hips` and `chest` have pitch, yaw and roll, and the chest adds to the hips.
    The head turns by itself. Each foot has x, y, how high, yaw and pitch."""

    shift = np.array([.01, .0, -.040])
    hips, chest, head = (-2, 14, 0), (-5, -12, 0), (-4, -2, 0)
    right, left = (.175, -.17, 0, -32, 0), (-.135, .17, 0, 6, 0)
    grip, blade, edge = np.array([.10, .33, 1.13]), np.array([-.10, .34, 1.]), np.array([0, 1, -.3])
    elbow_r, elbow_l = np.array([1, -.35, -.75]), np.array([-1, -.2, -.75])
    both = 1.  # Whether the left hand is at the sword too, from 0 to 1.
    palm = np.array([-.345, .125, 1.02])  # Where that hand is otherwise,
    wrist = tilt(0, 0, 8)  # and how it's turned from the forearm.
    fist = .55
    back, sway, wave, lie = 3., 0., 0., 0.
    horn = 0.  # From his back to his lips, from 0 to 1.
    knees = None, None


def stance(bones, p):
    s = Stance(bones)
    s.shift = np.asarray(p.shift, float)
    s.turn["pelvis"] = tilt(*p.hips)
    for name, share in (("spine_01", .25), ("spine_02", .35), ("spine_03", .40)):
        s.bend(name, *(np.array(p.chest) * share))
    free = mixed(tilt(*p.head), s.rot("spine_03") @ tilt(*p.head), p.lie)
    s.turn["neck_01"] = mixed(s.rot("spine_03"), free, .45)
    s.turn["head"] = free
    for side, at, knee in (("r", p.right, p.knees[0]), ("l", p.left, p.knees[1])):
        x, y, lift, yaw, pitch = at
        s.foot(side, x, y + bones["foot_" + side][1][1], lift, yaw, pitch, knee)
    # Shoulders go a little way with the arms.
    blade = unit(np.asarray(p.blade, float))
    high = ramped(p.grip[2], 1.25, 1.9)
    s.bend("clavicle_r", yaw=7 * ramped(p.grip[1], 0, .4), roll=-16 * high)
    s.hold("r", p.grip, blade, p.edge, p.elbow_r)
    second = np.asarray(p.grip, float) - blade * .105
    if p.both > 0:
        s.bend("clavicle_l", yaw=-7 * ramped(second[1], 0, .4), roll=16 * high)
        s.hold("l", second, blade, p.edge, p.elbow_l)
    if p.both < 1:
        gripping = {n: s.rot(n) for n in bones if n.endswith("_l") and not n.startswith(("thigh", "calf", "foot", "ball"))} if p.both > 0 else None
        for n in [n for n in s.turn if gripping and n in gripping]:
            del s.turn[n]
        s.bend("clavicle_l", roll=10 * ramped(p.palm[2], 1.25, 1.9))
        s.arm("l", p.palm, p.elbow_l)
        s.turn["hand_l"] = s.rot("lowerarm_l") @ p.wrist
        s.fist("l", p.fist)
        if gripping:
            own = {n: s.rot(n) for n in gripping}
            for n in gripping:
                s.turn[n] = mixed(own[n], gripping[n], ease(p.both))
    if p.horn > 0:
        horn(s, bones, p.horn)
        held = float(ease((p.horn - .25) / .55))
        if held > 0:
            left = [n for n in bones if n.endswith("_l") and n.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky"))]
            free = {n: s.rot(n) for n in left}
            for n in left:
                s.turn.pop(n, None)
            at, way, thick = on_horn(s, bones)
            out = np.cross(way, [1., 0, .35])  # The back of the hand, below.
            s.hold("l", at + unit(out) * (thick - .016) * -np.sign(out[2]), way, [1., 0, .35], p.elbow_l)
            s.fist("l", .86)
            held = {n: mixed(free[n], s.rot(n), held) for n in left}
            s.turn.update(held)
    drape(s, p.back, p.sway, p.wave, p.lie)
    return s


def ramped(x, a, b):
    return float(ease((x - a) / (b - a)))


def curve(t, *points):
    """A smooth way through (time, vector) points."""
    return np.array([keys(t, *((when, p[i]) for when, p in points)) for i in range(len(points[0][1]))])


# --- The horn ----------------------------------------------------------------------------------

LIPS = np.array([0, .205, 1.690])  # At rest.
TIP = np.array([.1555, -.325, 1.028])  # The narrow end of the horn on his back: see gear.py.


def horn(s, bones, share):
    """It comes round his left side, until its tip is at his lips and its mouth in front and above."""
    a = np.radians(262)
    side = spin([0, 0, 1], 14)
    ahead, up = side @ [0, 1., 0], np.array([0, 0, 1.])
    x = np.cos(a) * ahead + np.sin(a) * up
    z = -np.sin(a) * ahead + np.cos(a) * up
    there = np.stack([x, np.cross(z, x), z], 1)
    lips = s.head("head") + s.rot("head") @ (LIPS - bones["head"][1])
    rest = s.rot("spine_03")
    start = s.head("horn")
    end = lips - there @ (TIP - bones["horn"][1])
    way = np.array([-.62, .0, .10])  # Past his shoulder.
    u = ease(share)
    s.turn["horn"] = mixed(rest, there, u)
    s.place["horn"] = start * (1 - u) ** 2 + 2 * u * (1 - u) * (start * .5 + end * .5 + way) + end * u ** 2


def on_horn(s, bones, turn=2.):
    """Where the left hand holds it, which way it goes there, and how thick it is: see gear.py."""
    def at(turn):
        t = (turn + 62) / 210
        r, a = np.interp(t, [0, .5, 1], [.235, .290, .335]), np.radians(turn)
        p = np.array([.045 + np.cos(a) * r * .98, np.interp(t, [0, .3, .6], [-.320, -.345, -.350]), 1.235 + np.sin(a) * r])
        return s.place["horn"] + s.rot("horn") @ (p - bones["horn"][1])
    return at(turn), unit(at(turn + 3) - at(turn - 3)), np.interp((turn + 62) / 210, [.2, .5], [.0190, .0370])


# --- Clips -------------------------------------------------------------------------------------

def rest_pose():
    p = Pose()
    p.shift = np.array([.018, 0, -.012])
    p.hips, p.chest, p.head = (0, 5, 2), (3, -7, -4), (-3, -8, 0)
    p.right, p.left = (.120, -.03, 0, -16, 0), (-.155, .10, 0, 20, 0)
    p.grip, p.blade, p.edge = np.array([.43, .17, .88]), np.array([.16, .62, -.66]), np.array([.05, .60, .66])
    p.elbow_r, p.elbow_l = np.array([.7, -1, -.1]), np.array([-.9, -.8, -.1])
    p.both, p.back = 0., 0.
    return p


def idle(t):  # 4 seconds, a loop.
    p, u = rest_pose(), t / 4
    breath = np.sin(TAU * 2 * u)
    slow = np.sin(TAU * u)
    p.shift = p.shift + [.006 * slow, 0, .003 * breath]
    p.chest = (3 + 1.3 * breath, -7 + 1.5 * slow, -4)
    p.head = (-3 - .8 * breath, -8 + 17 * keys(u, (0, 0), (.22, 0), (.34, 1), (.60, 1), (.74, -.35), (.90, -.35), (1, 0)), 0)
    p.grip = p.grip + [.004 * slow, 0, .006 * breath]
    p.palm = p.palm + np.array([0, 0, .007 * breath])
    p.sway, p.wave = 1.6 * np.sin(TAU * u + .6), 1.8 * np.sin(TAU * 2 * u + 1)
    return p


def ready(t):  # 2.4 seconds, a loop.
    p, u = Pose(), t / 2.4
    breath, slow = np.sin(TAU * 2 * u), np.sin(TAU * u)
    p.shift = p.shift + [.012 * slow, .012 * np.cos(TAU * u), .005 * breath]
    p.chest = (-5 + 1.2 * breath, -12 + 2 * slow, 0)
    p.grip = p.grip + np.array([.010 * slow, .006 * breath, .010 * breath])
    p.blade = p.blade + np.array([.05 * np.sin(TAU * u + .8), .05 * np.cos(TAU * u), 0])
    p.head = (-4, -2 + 3 * slow, 0)
    p.sway, p.wave = 2 * np.sin(TAU * u - .8), 1.6 * np.sin(TAU * 2 * u)
    return p


def gait(u, stride, down, front, lift, heel, toe):
    """One foot in a cycle that starts when it lands: how far ahead, how high, and its pitch. It is on the
    ground for a share `down` of the cycle, and goes back then as fast as he goes forward."""
    u = u % 1
    if u < down:
        k = u / down
        return front - stride * u, 0., keys(k, (0, toe), (.18, 0), (.55, 0), (1, -heel))
    k = (u - down) / (1 - down)
    back = front - stride * down
    y = back + (front - back) * keys(k, (0, 0), (.12, -.01), (.80, 1.03), (1, 1))
    return y, lift * np.sin(np.pi * np.clip(k, 0, 1)) ** 1.2, keys(k, (0, -heel), (.25, -heel * 1.25), (.72, toe * .8), (1, toe))


def walk(u):
    p = rest_pose()
    r, l = (gait(u + k, WALK, .60, .40, .075, 34, 14) for k in (0, .5))
    c, s, twice = np.cos(TAU * u), np.sin(TAU * u), np.cos(2 * TAU * (u - .02))
    p.right, p.left = (.105, r[0], r[1], -7, r[2]), (-.105, l[0], l[1], 7, l[2])
    p.shift = np.array([.020 * np.sin(TAU * (u - .05)), .0, -.040 - .016 * twice])
    p.hips, p.chest, p.head = (-3, 7 * c, 2.0 * s), (-1, -12 * c, -2.5 * s), (-3, 0, 0)
    p.grip = np.array([.41, .10 - .09 * c, .90 + .015 * twice])
    p.blade, p.edge = np.array([.14, .72, -.48]), np.array([.05, .50, .74])
    p.palm = np.array([-.34, .10 + .19 * c, .96 + .03 * abs(c)])
    p.back, p.sway, p.wave = 9 + 2 * twice, 3 * np.sin(TAU * u - .9), 3.5 * np.sin(2 * TAU * u)
    return p


def run(u):
    p = Pose()
    r, l = (gait(u + k, RUN, .27, .34, .27, 52, 8) for k in (0, .5))
    c, s, twice = np.cos(TAU * (u - .03)), np.sin(TAU * u), np.cos(2 * TAU * (u - .135))
    p.right, p.left = (.095, r[0], r[1], -4, r[2]), (-.095, l[0], l[1], 4, l[2])
    p.shift = np.array([.012 * np.sin(TAU * (u - .05)), .02, -.068 - .030 * twice])
    p.hips, p.chest, p.head = (-9, 13 * c, 2 * s), (-9, -25 * c, -2 * s), (-7, 0, 0)
    # The sword is at his side, with its point back and up.
    p.grip = np.array([.37, .13 - .15 * c, 1.04 + .03 * twice])
    p.blade, p.edge = np.array([.20, -.66 - .10 * c, .62]), np.array([.10, .62, .70])
    p.elbow_r, p.elbow_l = np.array([.55, -1, -.1]), np.array([-.55, -1, -.15])
    p.palm = np.array([-.27, .16 + .25 * c, 1.14 + .10 * c])
    p.wrist, p.fist, p.both = tilt(0, 0, 4), .85, 0.
    p.back, p.sway, p.wave = 33 + 4 * twice, 4 * np.sin(TAU * u - .9), 6 * np.sin(2 * TAU * u)
    return p


def arc(degrees, side=0., lean=0.):
    """A blade that swings over his head in an upright plane, and its edge. 90 is up, and 0 forward."""
    a = np.radians(degrees)
    turn = tilt(0, side, lean)
    return turn @ [0, np.cos(a), np.sin(a)], turn @ [0, np.sin(a), -np.cos(a)]


def strike(t):  # Over his head, and down in front.
    p, h, end = Pose(), STRIKE_HIT, STRIKE
    k = lambda *points: keys(t, *points)
    p.grip = curve(t, (0, p.grip), (.16, (.10, .18, 1.52)), (.32, (.06, .06, 1.90)), (.40, (.04, .28, 1.86)), (h, (.01, .58, 1.26)), (h + .08, (.0, .52, .98)),
                   (.80, (.01, .48, .98)), (end, p.grip))
    p.blade, p.edge = arc(k((0, 73), (.16, 105), (.32, 168), (.40, 120), (h, 8), (h + .08, -24), (.80, -18), (end, 73)), k((0, 8), (.32, -4), (h, 4), (end, 8)), k((0, 0), (.32, 12), (h, 0), (end, 0)))
    p.hips = curve(t, (0, p.hips), (.32, (5, 20, 0)), (h, (-9, -2, 0)), (.80, (-9, -2, 0)), (end, p.hips))
    p.chest = curve(t, (0, p.chest), (.32, (13, -2, 3)), (h, (-24, -12, 0)), (h + .10, (-30, -12, 0)), (.80, (-22, -12, 0)), (end, p.chest))
    p.head = curve(t, (0, p.head), (.32, (2, -2, 0)), (h, (-10, -2, 0)), (.80, (-8, -2, 0)), (end, p.head))
    p.shift = curve(t, (0, p.shift), (.30, (.03, -.07, -.030)), (h, (-.01, .15, -.120)), (.80, (-.01, .13, -.115)), (end, p.shift))
    step = ease((t - .24) / .22) - ease((t - .84) / .30)
    p.left = (-.135, .17 + .20 * step, .07 * np.sin(np.pi * np.clip((t - .24) / .22, 0, 1)) + .04 * np.sin(np.pi * np.clip((t - .84) / .30, 0, 1)), 6, 0)
    p.right = (.175, -.17, 0, -32, k((0, 0), (.3, 0), (h, -24), (.80, -22), (end, 0)))
    p.elbow_r, p.elbow_l = curve(t, (0, p.elbow_r), (.32, (1, .15, .10)), (h, (1, -.2, -.8)), (end, p.elbow_r)), curve(t, (0, p.elbow_l), (.32, (-1, .30, .05)), (h, (-1, -.2, -.8)), (end, p.elbow_l))
    p.back, p.wave = k((0, 3), (.30, -4), (h, 20), (.74, 9), (end, 3)), k((0, 0), (h, 6), (.8, -3), (end, 0))
    return p


def sweep(t):  # From his right shoulder across the front, down to the left.
    p, h, end = Pose(), SWEEP_HIT, SWEEP
    k = lambda *points: keys(t, *points)
    p.grip = curve(t, (0, p.grip), (.18, (.28, .12, 1.42)), (.34, (.34, .02, 1.52)), (.43, (.28, .34, 1.40)), (h, (.08, .50, 1.24)), (h + .09, (-.18, .40, 1.06)),
                   (.80, (-.20, .34, 1.02)), (end, p.grip))
    # The blade goes round him in a plane that slopes down to his left.
    a = np.radians(k((0, 62), (.34, 158), (.43, 100), (h, 8), (h + .09, -74), (h + .20, -100), (.84, -96), (end, 62)))
    slope = k((0, 62), (.34, 28), (h, 22), (.84, 30), (end, 62))
    turn = tilt(0, 0, 0) @ spin([0, 1, 0], -slope)
    swung, led = turn @ [np.sin(a), np.cos(a), 0], turn @ [-np.cos(a), np.sin(a), 0]
    share = ease(t / .16) * (1 - ease((t - .92) / .28))  # To and from the guard.
    p.blade, p.edge = unit(p.blade) * (1 - share) + swung * share, unit(p.edge) * (1 - share) + led * share
    p.hips = curve(t, (0, p.hips), (.34, (0, -10, 0)), (h, (-6, 20, 0)), (h + .12, (-6, 32, 0)), (.80, (-6, 30, 0)), (end, p.hips))
    p.chest = curve(t, (0, p.chest), (.34, (2, -38, 4)), (h, (-10, 2, -3)), (h + .12, (-12, 26, -4)), (.80, (-10, 24, -3)), (end, p.chest))
    p.head = curve(t, (0, p.head), (.34, (-3, -6, 0)), (h, (-6, 2, 0)), (.80, (-6, 8, 0)), (end, p.head))
    p.shift = curve(t, (0, p.shift), (.32, (.05, -.05, -.050)), (h, (-.03, .09, -.095)), (.80, (-.04, .09, -.095)), (end, p.shift))
    p.right = (.175, -.17, 0, k((0, -32), (.30, -32), (h + .05, -12), (.85, -12), (end, -32)), k((0, 0), (.32, 0), (h, -20), (.80, -24), (end, 0)))
    p.elbow_r, p.elbow_l = curve(t, (0, p.elbow_r), (.34, (.8, -.9, -.2)), (h, (.8, -.3, -.9)), (end, p.elbow_r)), curve(t, (0, p.elbow_l), (.34, (-.3, .5, -1)), (h, (-1, -.2, -.6)), (end, p.elbow_l))
    p.back, p.sway, p.wave = k((0, 3), (.3, 0), (h, 13), (.8, 6), (end, 3)), k((0, 0), (.34, -8), (h + .08, 15), (.85, -4), (end, 0)), k((0, 0), (h, 5), (end, 0))
    return p


def drill(t):  # The sword goes up, he shouts, and points it at the enemy.
    p, end = Pose(), DRILL
    k = lambda *points: keys(t, *points)
    p.both = k((0, 1), (.14, 0), (1.72, 0), (end, 1))
    p.grip = curve(t, (0, p.grip), (.20, (.30, .24, 1.34)), (.46, (.31, .10, 2.02)), (1.00, (.31, .09, 2.04)), (1.24, (.25, .60, 1.56)), (1.55, (.25, .59, 1.55)), (end, p.grip))
    p.blade, p.edge = arc(k((0, 73), (.20, 100), (.46, 86), (1.0, 92), (1.24, -2), (1.34, 5), (1.55, 3), (end, 73)), k((0, 8), (.46, -6), (1.24, 0), (end, 8)))
    p.elbow_r = curve(t, (0, p.elbow_r), (.46, (1, .2, -.2)), (1.24, (.8, -.2, -.9)), (end, p.elbow_r))
    p.palm = curve(t, (0, (-.03, .33, 1.06)), (.30, (-.44, .14, 1.02)), (1.0, (-.47, .08, 1.00)), (1.24, (-.44, -.02, 1.04)), (1.60, (-.40, .08, 1.02)), (end, (-.03, .33, 1.06)))
    p.elbow_l = curve(t, (0, p.elbow_l), (.40, (-.9, -.8, -.2)), (1.5, (-.9, -.8, -.2)), (end, p.elbow_l))
    p.fist = k((0, .9), (.4, .8), (1.6, .8), (end, .9))
    p.hips = curve(t, (0, p.hips), (.46, (3, 10, 0)), (1.0, (3, 10, 0)), (1.24, (-5, 22, 0)), (1.55, (-5, 22, 0)), (end, p.hips))
    p.chest = curve(t, (0, p.chest), (.46, (11, -6, -4)), (1.0, (12, -6, -4)), (1.24, (-7, 12, 0)), (1.55, (-7, 12, 0)), (end, p.chest))
    p.head = curve(t, (0, p.head), (.46, (11, 2, 0)), (1.0, (12, -2, 0)), (1.24, (-4, -3, 0)), (end, p.head))
    p.shift = curve(t, (0, p.shift), (.46, (.0, -.03, -.018)), (1.0, (.0, -.03, -.014)), (1.24, (.0, .09, -.075)), (1.55, (.0, .09, -.072)), (end, p.shift))
    p.back, p.wave = k((0, 3), (.3, -3), (.6, 7), (1.0, 3), (1.28, 17), (1.6, 5), (end, 3)), 2.5 * np.sin(t * 6)
    return p


def blow(t):  # He takes the great horn from his back, and sounds it.
    p, end = Pose(), HORN
    k = lambda *points: keys(t, *points)
    p.both = k((0, 1), (.12, 0), (end - .14, 0), (end, 1))
    p.horn = k((0, 0), (.14, 0), (.58, 1), (1.72, 1), (2.16, 0), (end, 0))
    low = (.42, .10, .90)
    p.grip = curve(t, (0, p.grip), (.40, low), (1.85, low), (end, p.grip))
    p.blade, p.edge = (curve(t, (0, a), (.40, b), (1.85, b), (end, a)) for a, b in ((unit(p.blade), (.22, .62, -.58)), (unit(p.edge), (.05, .58, .66))))
    p.elbow_r, p.elbow_l = curve(t, (0, p.elbow_r), (.4, (.7, -1, -.1)), (1.85, (.7, -1, -.1)), (end, p.elbow_r)), curve(t, (0, p.elbow_l), (.3, (-1, -.3, -.3)), (.6, (-.8, .1, -1)), (1.75, (-.8, .1, -1)), (end, p.elbow_l))
    p.palm = curve(t, (0, (-.03, .33, 1.06)), (.20, (-.46, -.06, 1.40)), (.40, (-.50, .22, 1.50)), (.58, (-.13, .52, 1.52)), (1.72, (-.13, .52, 1.52)), (1.94, (-.50, .22, 1.50)),
                   (2.14, (-.46, -.06, 1.40)), (end, (-.03, .33, 1.06)))
    p.fist, p.wrist = .7, tilt(0, 0, 0)
    p.hips = curve(t, (0, p.hips), (.58, (2, 6, 0)), (1.72, (3, 6, 0)), (end, p.hips))
    p.chest = curve(t, (0, p.chest), (.24, (0, 16, 0)), (.58, (4, -2, 0)), (.80, (12, -4, 0)), (1.66, (9, -4, 0)), (2.10, (0, 14, 0)), (end, p.chest))
    p.head = curve(t, (0, p.head), (.58, (0, 4, 0)), (.80, (13, 2, 0)), (1.66, (11, 2, 0)), (2.0, (0, 2, 0)), (end, p.head))
    p.shift = curve(t, (0, p.shift), (.58, (.0, -.02, -.020)), (1.7, (.0, -.03, -.016)), (end, p.shift))
    p.back, p.wave = k((0, 3), (.5, 6), (.9, 11), (1.7, 9), (end, 3)), 3 * np.sin(t * 7) * ease((t - .5) / .3) * ease((1.9 - t) / .3)
    return p


def die(t):  # He goes down on his knees, leans on the sword, and falls forward to his left.
    p, end = Pose(), DIE
    k = lambda *points: keys(t, *points)
    fall = 2.02
    p.both = k((0, 1), (1.42, 1), (1.62, 0), (end, 0))
    p.shift = curve(t, (0, p.shift), (.16, (.02, -.10, -.05)), (.44, (.02, -.06, -.20)), (.74, (.0, .02, -.455)), (.86, (.0, .03, -.440)), (1.40, (.0, .03, -.455)), (1.72, (-.05, .16, -.52)),
                    (fall, (-.10, .30, -.800)), (fall + .10, (-.10, .30, -.775)), (fall + .22, (-.10, .30, -.800)), (end, (-.10, .30, -.800)))
    p.hips = curve(t, (0, p.hips), (.16, (9, 10, 0)), (.74, (2, 4, 0)), (1.30, (-5, 4, -2)), (1.66, (-34, 8, -6)), (fall, (-84, 8, -10)), (end, (-84, 8, -10)))
    p.chest = curve(t, (0, p.chest), (.16, (18, -14, 4)), (.60, (-14, -6, 0)), (.90, (-30, -4, 0)), (1.20, (-22, -6, 2)), (1.50, (-34, 0, -4)), (fall, (2, 8, 2)), (fall + .14, (-9, 8, 2)), (end, (-9, 8, 2)))
    p.head = curve(t, (0, p.head), (.16, (16, -6, 0)), (.80, (-32, 0, 0)), (1.20, (-6, -6, 0)), (1.60, (-34, 0, 0)), (fall, (10, 20, 0)), (fall + .14, (-4, 30, 0)), (end, (-4, 30, 0)))
    knee = ease((t - .30) / .42)
    lying = ease((t - 1.50) / .50)
    # On his knees, his shins lie behind him.
    for side, x, y in (("right", .175, -.17), ("left", -.135, .17)):
        far = -.47 if side == "right" else -.40
        setattr(p, side, (x * (1 - lying * .2) - .08 * lying, y + (far - y) * knee - .26 * lying, .020 * knee + .0 * lying, (-32 if side == "right" else 6) * (1 - .6 * knee), -74 * knee))
    p.knees = tuple(unit((np.array([a, 1, .0]) * (1 - knee * .9) + np.array([a, .5, -1.]) * knee) * (1 - lying) + np.array([a * 10, .2, .15]) * lying) for a in (.10, -.10))
    # The point of the sword goes into the ground in front of him.
    stuck = lambda x, y, z: np.array([x, y, z])
    p.grip = curve(t, (0, p.grip), (.16, (.16, .26, 1.24)), (.46, (.10, .40, 1.10)), (.74, (.04, .50, .965)), (1.35, (.04, .50, .955)), (1.70, (.20, .78, .62)), (fall, (.42, 1.06, .09)), (fall + .08, (.42, 1.06, .11)),
                   (fall + .2, (.42, 1.06, .062)), (end, (.42, 1.06, .062)))
    down, ahead = stuck(0, .10, -1), stuck(0, 1, .1)
    p.blade = unit(curve(t, (0, unit(p.blade)), (.16, (.1, .1, 1)), (.34, (.5, .9, .30)), (.56, (.2, .6, -.75)), (.74, down), (1.35, down), (1.70, (.35, .60, -.72)), (fall, (.55, .84, -.02)), (end, (.55, .84, -.02))))
    p.edge = unit(curve(t, (0, unit(p.edge)), (.16, (0, 1, -.1)), (.34, (.2, .1, -1)), (.56, (.0, 1, .7)), (.74, ahead), (1.35, ahead), (1.70, (.6, .6, .5)), (fall, (.84, -.55, -.05)), (end, (.84, -.55, -.05))))
    p.palm = curve(t, (0, (-.03, .33, 1.06)), (1.40, (.03, .50, 1.06)), (1.70, (-.42, .62, .70)), (fall, (-.60, .95, .11)), (end, (-.60, .95, .10)))
    p.elbow_r, p.elbow_l = curve(t, (0, p.elbow_r), (.8, (1, -.2, -.4)), (1.4, (1, -.2, -.4)), (fall, (1, -.1, .25)), (end, (1, -.1, .25))), curve(t, (0, p.elbow_l), (.8, (-1, -.2, -.4)), (1.4, (-1, -.2, -.4)), (fall, (-1, -.2, .25)), (end, (-1, -.2, .25)))
    p.wrist, p.fist = tilt(0, 0, 0), k((0, .9), (1.5, .8), (fall, .35), (end, .3))
    p.back, p.wave = k((0, 3), (.16, -8), (.45, 6), (.74, -6), (1.0, 4), (1.4, 2), (1.8, 14), (end, 0)), k((0, 0), (.5, 5), (.9, -3), (1.3, 0), (end, 0))
    p.lie = ease((t - 1.55) / .55)
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "die": (die, DIE),
    "drill": (drill, DRILL),
    "horn": (blow, HORN),
    "idle": (idle, 4.0),
    "ready": (ready, 2.4),
    "run": (run, 1.0),
    "strike": (strike, STRIKE),
    "sweep": (sweep, SWEEP),
    "walk": (walk, 1.0),
}


def bones_of(rig):
    """The skeleton of an armature as Stance wants it."""
    return {b.name: (b.parent.name if b.parent else None, np.array(b.head_local), np.array(b.tail_local)) for b in rig.data.bones}


def animate(rig):
    bones = bones_of(rig)
    bpy.context.scene.render.fps = FPS
    rig.animation_data_create()
    for name, (pose, seconds) in CLIPS.items():
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        rig.animation_data.action = action
        for frame in range(round(seconds * FPS) + 1):
            shared.put(rig, stance(bones, pose(frame / FPS)).moved(), frame)
