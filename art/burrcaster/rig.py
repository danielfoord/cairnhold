"""The Burrcaster's skeleton and animations, for the high-detail model and the game's.

The skeleton is MPFB's `game_engine` one, with bones for basket and sling. He looks along +Y, and his right
side is +X. Every clip is a function of time that says how he stands: hips, trunk, head, feet and hands, and
which way the two halves of the sling point.
"""

import os
import sys

import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path.append(os.path.join(os.path.dirname(HERE), "marshal"))

import bones as shared  # noqa: E402
from bones import FPS, TAU, curve, ease, gait, keys  # noqa: E402
from gear import SLING  # noqa: E402
from kit import unit  # noqa: E402
from skeleton import Stance, _group, mixed, palm, tilt  # noqa: E402
from tools import points, ramp  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that the feet don't slide.
RUN, WALK = 2.9, 1.2
# Seconds that a throw takes, and when the burr leaves the sling. The next one is in it at the end, which must
# be before the simulation throws again. When enemies are upon him, he swings the loaded sling at them.
SHOOT, SHOOT_HIT = 2.2, 1.0
STRIKE, STRIKE_HIT = 1.1, 0.45
DOWN = np.array([0, 0, -1.])
FLOOR = .045  # How near the ground the sling gets.


def extra(bones, basket):
    """Adds the bones that a body doesn't have."""
    grip = palm(bones, "r")[0]
    half, pouch = grip + DOWN * SLING / 2, grip + DOWN * SLING
    bones["basket"] = ("spine_03", basket.foot, basket.foot + basket.up * basket.tall)
    bones["sling_1"] = ("hand_r", grip, half)
    bones["sling_2"] = ("sling_1", half, pouch)
    bones["shot"] = ("sling_2", pouch, pouch - DOWN * .08)
    return bones


def hang(bones):
    """How basket, sling and kilt go with their bones."""
    of = bpy.data.objects
    for name in ("Basket", "Basket_Lining", "Burrs", "Burrs_Ember"):
        _group(of["Burrcaster_" + name], {"basket": np.ones(len(of["Burrcaster_" + name].data.vertices))})
    strings = of["Burrcaster_Sling"]
    top, half = bones["sling_1"][1][2], bones["sling_2"][1][2]
    low = ramp(half - points(strings.data)[:, 2], -.05, .05)
    _group(strings, {"sling_1": 1 - low, "sling_2": low})
    hip, knee = bones["thigh_r"][1][2], bones["calf_r"][1][2]
    for ob in of:
        if ob.name.startswith("Burrcaster_Kilt"):
            p = points(ob.data)
            legs = .94 * ramp(hip + .09 - p[:, 2], 0, (hip - knee) * .42)
            right = ramp(p[:, 0], -.12, .12)
            _group(ob, {"pelvis": 1 - legs, "thigh_r": legs * right, "thigh_l": legs * (1 - right)})


class Pose:
    """In metres and degrees. `hips` and `chest` have pitch, yaw and roll, and the chest adds to the hips.
    The head turns by itself. Each foot has x, y, how high, yaw and pitch. Hands are where the wrists are."""

    shift = np.array([.0, -.05, -.115])
    hips, chest, head = (-14, 10, 0), (-30, 4, 0), (-2, -4, 0)
    right, left = (.175, -.20, 0, -26, 0), (-.150, .19, 0, 10, 0)
    hand_r, hand_l = np.array([.40, .20, .96]), np.array([-.27, .36, 1.02])
    wrist_r, wrist_l = tilt(0, 0, 0), tilt(0, 0, 0)
    elbow_r, elbow_l = np.array([.9, -.6, -.1]), np.array([-.9, -.6, -.2])
    fist_r, fist_l = .92, .34
    upper, lower = DOWN, DOWN  # Which way the halves of the sling point.
    basket = (0, 0, 0)
    shot = "pouch"  # Where the burr is: also "basket" or "hand", the left one.
    into = 0.  # How far it is on its way from there to the pouch, from 0 to 1.
    knees = None, None
    lie = 0.


def between(a, b):
    """The smallest turn from one way to another."""
    return np.array(Vector(a).rotation_difference(Vector(b)).to_matrix())


def stance(bones, p):
    s = Stance(bones)
    s.shift = np.asarray(p.shift, float)
    s.turn["pelvis"] = tilt(*p.hips)
    for name, share in (("spine_01", .25), ("spine_02", .35), ("spine_03", .40)):
        s.bend(name, *(np.array(p.chest) * share))
    free = mixed(tilt(*p.head), s.rot("spine_03") @ tilt(*p.head), p.lie)
    s.turn["neck_01"] = mixed(s.rot("spine_03"), free, .35)
    s.turn["head"] = free
    for side, at, knee in (("r", p.right, p.knees[0]), ("l", p.left, p.knees[1])):
        x, y, lift, yaw, pitch = at
        s.foot(side, x, y + bones["foot_" + side][1][1], lift, yaw, pitch, knee)
    for side, sign, hand, elbow, wrist, fist in (("r", 1, p.hand_r, p.elbow_r, p.wrist_r, p.fist_r), ("l", -1, p.hand_l, p.elbow_l, p.wrist_l, p.fist_l)):
        high = float(ease((hand[2] - 1.15) / .6))  # A shoulder goes a little way with its arm.
        s.bend("clavicle_" + side, yaw=sign * 8 * float(ease(hand[1] / .4)), roll=-sign * 20 * high)
        s.arm(side, hand, elbow)
        s.turn["hand_" + side] = s.rot("lowerarm_" + side) @ wrist
        s.fist(side, fist)
    s.bend("basket", *p.basket)
    for name, way, long in (("sling_1", p.upper, SLING / 2), ("sling_2", p.lower, SLING / 2)):
        way, high = unit(np.asarray(way, float)), s.head(name)[2]
        if high + way[2] * long < FLOOR:  # It lies on the ground.
            rise = np.clip((FLOOR - high) / long, -1, .9)
            flat = np.array([way[0], way[1], 0]) + [1e-4, 2e-4, 0]
            way = unit(flat) * np.sqrt(1 - rise ** 2) + [0, 0, rise]
        s.turn[name] = between(DOWN, way)
    if p.shot != "pouch":
        there = s.head("shot")
        if p.shot == "basket":
            at = s.head("basket") + s.rot("basket") @ (bones["basket"][2] - bones["basket"][1]) * .90
        else:
            grip, _, out = palm(bones, "l")
            at = s.head("hand_l") + s.rot("hand_l") @ (grip - bones["hand_l"][1] - out * .020)
        s.place["shot"] = at + (there - at) * p.into
    return s


def rest_pose():
    return Pose()


def idle(t):  # 4 seconds, a loop.
    p, u = rest_pose(), t / 4
    breath, slow = np.sin(TAU * 2 * u), np.sin(TAU * u)
    p.shift = p.shift + [.010 * slow, 0, .005 * breath]
    p.chest = (p.chest[0] + 1.6 * breath, p.chest[1], 1.5 * slow)
    p.head = (p.head[0] - 1.2 * breath, p.head[1] + 13 * np.sin(TAU * u + .6), 5 * slow)
    p.hand_r = p.hand_r + [0, .01 * slow, .008 * breath]
    p.hand_l = p.hand_l + [.01 * slow, 0, .012 * breath]
    swing = np.sin(TAU * 2 * u - .5)
    p.upper, p.lower = np.array([.05 * swing, .12 * swing, -1]), np.array([.08 * np.sin(TAU * 2 * u - .9), .20 * np.sin(TAU * 2 * u - .9), -1])
    return p


def whirl(degrees, lag=0.):
    """A way that goes round: in an upright plane with its axis to the side. 0 is down, and 90 forward."""
    a = np.radians(degrees - lag)
    return np.array([.16, np.sin(a), -np.cos(a)])


def ready(t):  # 2.4 seconds, a loop: the sling goes round beside him.
    p, u = rest_pose(), t / 2.4
    breath, slow = np.sin(TAU * 2 * u), np.sin(TAU * u)
    a = 360 * 2 * u
    p.shift = np.array([.010 * slow, -.04, -.140 + .006 * breath])
    p.chest, p.head = (-24 + 1.5 * breath, -16 + 2 * slow, 2), (-4, 4 + 4 * slow, 0)
    p.hand_r = np.array([.47, -.02, 1.17]) + .045 * np.array([0, np.sin(np.radians(a + 50)), -np.cos(np.radians(a + 50))])
    p.hand_l = np.array([-.26, .44, 1.20]) + [.01 * slow, 0, .015 * breath]
    p.elbow_r, p.fist_l = np.array([.7, -.9, .0]), .25
    p.upper, p.lower = whirl(a), whirl(a, 14)
    return p


def walk(u):
    p = rest_pose()
    r, l = (gait(u + k, WALK, .60, .36, .085, 32, 12) for k in (0, .5))
    c, s, twice = np.cos(TAU * u), np.sin(TAU * u), np.cos(2 * TAU * (u - .02))
    p.right, p.left = (.125, r[0], r[1], -12, r[2]), (-.125, l[0], l[1], 12, l[2])
    p.shift = np.array([.028 * np.sin(TAU * (u - .05)), -.05, -.115 - .016 * twice])
    p.hips, p.chest, p.head = (-15, 8 * c, 3 * s), (-29, -13 * c, -4 * s), (-2, 3 * c, 2 * s)
    p.hand_r = np.array([.42, .22 - .13 * c, .97 + .02 * twice])
    p.hand_l = np.array([-.30, .30 + .20 * c, 1.00 + .05 * abs(c)])
    p.upper, p.lower = np.array([.05, -.16 - .30 * np.cos(TAU * u - .5), -1]), np.array([.05, -.10 - .46 * np.cos(TAU * u - .95), -1])
    p.basket = (1.5 * twice, 0, 3 * s)
    return p


def run(u):
    p = Pose()
    r, l = (gait(u + k, RUN, .30, .34, .24, 50, 6) for k in (0, .5))
    c, s, twice = np.cos(TAU * (u - .03)), np.sin(TAU * u), np.cos(2 * TAU * (u - .135))
    p.right, p.left = (.115, r[0], r[1], -6, r[2]), (-.115, l[0], l[1], 6, l[2])
    p.shift = np.array([.016 * np.sin(TAU * (u - .05)), -.05, -.125 - .032 * twice])
    p.hips, p.chest, p.head = (-22, 13 * c, 3 * s), (-31, -24 * c, -4 * s), (0, 0, 0)
    p.hand_r, p.hand_l = np.array([.42, .16 - .24 * c, 1.06 + .06 * twice]), np.array([-.34, .26 + .30 * c, 1.12 + .10 * c])
    p.elbow_r, p.elbow_l, p.fist_l = np.array([.7, -1, .1]), np.array([-.7, -1, .1]), .5
    p.upper = np.array([.14, -.95 - .25 * c, -.72 + .30 * twice])
    p.lower = np.array([.10, -1.05, -.50 - .45 * np.cos(2 * TAU * (u - .26))])
    p.basket = (4 * np.cos(2 * TAU * (u - .22)), 0, 5 * s)
    return p


def shoot(t):  # Twice round over his head, and off it goes. Then he takes the next burr out of the basket.
    p, end, go = ready(0), SHOOT, SHOOT_HIT
    k = lambda *points: keys(t, *points)
    at = lambda now, *points: curve(t, (0, now), *points, (end, now))
    p.shift = at(p.shift, (.45, (.03, -.12, -.100)), (.82, (.03, -.12, -.095)), (go, (.0, .03, -.110)), (1.20, (-.02, .09, -.150)), (1.60, (.0, -.02, -.120)))
    p.hips = at(p.hips, (.45, (-4, -14, 2)), (.82, (-3, -16, 2)), (go, (-14, 8, 0)), (1.20, (-20, 20, -2)), (1.60, (-10, 8, 0)))
    p.chest = at(p.chest, (.45, (-6, -24, 4)), (.82, (-2, -28, 5)), (go, (-20, 6, 0)), (1.20, (-36, 24, -3)), (1.50, (-16, 18, 4)), (1.86, (-26, 0, 0)))
    p.head = at(p.head, (.45, (2, 2, 0)), (go, (-2, 0, 0)), (1.25, (0, 0, 0)), (1.50, (-4, 22, -4)), (1.84, (-26, -10, 0)))
    p.right, p.left = (p.right[0], p.right[1], 0, -26, k((0, 0), (.85, 0), (1.18, -38), (1.6, 0), (end, 0))), p.left
    # Round and round, faster and faster, and the hand goes a little ahead of it.
    turn = TAU * 2 * (min(t / go, 1.) ** 1.5 - 1)
    round_ = lambda a, low: np.array([np.cos(a), np.sin(a), low])
    up = ease(t / .30)
    p.hand_r = at(p.hand_r, (.30, (.34, -.02, 1.66)), (.84, (.30, -.10, 1.70)), (go, (.24, .30, 1.66)), (1.10, (.14, .58, 1.34)), (1.26, (.02, .56, .98)), (1.55, (.24, .42, 1.22)), (1.90, (.24, .44, 1.36)))
    p.hand_r = p.hand_r + .060 * up * round_(turn + 1.1, 0) * (1 - ease((t - go + .1) / .1))
    p.upper = round_(turn, -.20) * up + DOWN * (1 - up)
    p.lower = round_(turn - .30 * up, -.24 + .12 * np.cos(turn)) * up + DOWN * (1 - up)
    if t > go:  # One end is loose now: it flies out in front of him, and falls.
        p.upper = curve(t, (go, round_(0, -.20)), (go + .09, (.30, 1, .10)), (1.30, (-.10, .55, -.9)), (1.48, (.0, -.20, -1)), (1.66, (.0, .08, -1)), (end, DOWN))
        p.lower = curve(t, (go, round_(-.30, -.12)), (go + .09, (.30, 1, .45)), (1.24, (.10, 1, -.25)), (1.46, (.0, .10, -1)), (1.62, (.0, -.22, -1)), (1.80, (.0, .05, -1)), (end, DOWN))
        p.shot = "basket" if t < 1.50 else "hand" if t < 1.98 else "pouch"
        p.into = ease((t - 1.84) / .14)
    p.hand_l = at(p.hand_l, (.40, (-.34, .46, 1.38)), (.82, (-.30, .52, 1.42)), (go, (-.42, .22, 1.16)), (1.20, (-.44, .0, 1.14)), (1.38, (-.34, -.06, 1.60)), (1.50, (-.19, -.12, 1.66)), (1.66, (-.28, .22, 1.34)), (1.84, (.12, .44, .84)), (1.98, (.12, .44, .84)))
    p.elbow_l = at(p.elbow_l, (1.2, (-.9, -.8, .1)), (1.48, (-.9, .1, .6)), (1.84, (-.9, -.3, -.2)))
    p.elbow_r = at(p.elbow_r, (.3, (1, -.5, -.3)), (go, (1, -.2, -.3)), (1.3, (1, -.3, .1)))
    p.fist_l = k((0, .25), (1.40, .15), (1.52, .55), (1.90, .55), (2.02, .15), (end, .25))
    p.basket = (k((0, 0), (go, 0), (1.16, -7), (1.34, 4), (1.50, 0), (end, 0)), 0, k((0, 0), (.6, 3), (1.1, -4), (1.4, 0), (1.50, -4), (1.64, 2), (end, 0)))
    return p


def strike(t):  # Over his head, and down in front.
    p, end, hit = ready(0), STRIKE, STRIKE_HIT
    at = lambda now, *points: curve(t, (0, now), *points, (end, now))
    p.shift = at(p.shift, (.24, (.03, -.14, -.080)), (hit, (.0, .08, -.150)), (.62, (.0, .10, -.190)))
    p.hips = at(p.hips, (.24, (-4, -14, 2)), (hit, (-18, 12, 0)), (.62, (-22, 14, 0)))
    p.chest = at(p.chest, (.24, (-2, -26, 4)), (hit, (-28, 10, 0)), (.62, (-38, 16, -2)))
    p.head = at(p.head, (.24, (4, 2, 0)), (hit, (-6, 0, 0)), (.62, (-4, 0, 0)))
    p.hand_r = at(p.hand_r, (.20, (.40, -.22, 1.52)), (.33, (.30, .02, 1.74)), (hit, (.16, .56, 1.34)), (.60, (.08, .58, .96)), (.80, (.26, .34, 1.02)))
    a = keys(t, (0, 0), (.20, -95), (.33, -175), (hit, -272), (.60, -335), (.78, -368), (.94, -354), (end, -360))
    late = keys(t, (0, 0), (.20, -25), (.36, -40), (hit, -6), (.62, 22), (.84, -8), (end, 0))
    p.upper, p.lower = whirl(a) * [.4, 1, 1], whirl(a - late) * [.4, 1, 1]
    p.hand_l = at(p.hand_l, (.24, (-.36, .44, 1.36)), (hit, (-.44, .10, 1.10)), (.66, (-.44, .02, 1.08)))
    p.elbow_r = at(p.elbow_r, (.3, (1, -.4, -.2)), (.6, (1, -.3, .0)))
    p.right = (p.right[0], p.right[1], 0, -26, keys(t, (0, 0), (.25, 0), (.55, -34), (.85, 0), (end, 0)))
    p.basket = (keys(t, (0, 0), (.3, 3), (.54, -8), (.74, 3), (end, 0)), 0, 0)
    return p


PRONE = np.array([.0, .30, -.800])  # How far the hips are from where they stand when he lies on his face.


def lying(p, share, ahead=0., apart=1.):
    """Legs of someone who lies on his face, mixed with how he stands. `ahead` is where his hips are."""
    for side, sign, x, y in (("right", 1, .17, -.86), ("left", -1, .19, -.80)):
        now = np.array(getattr(p, side), float)
        there = np.array([sign * x * apart, ahead + y, .0, -sign * 24, -78])
        setattr(p, side, tuple(now + (there - now) * share))
    bent = [unit(np.array([sign * .2, 1, 0]) * (1 - share) + np.array([sign * 1., .15, -.3]) * share) for sign in (1, -1)]
    p.knees = tuple(bent)


def die(t):  # 2 seconds: struck, he goes down on his knees, and then on his face below the basket.
    p, end, flat = ready(0), 2., 1.10
    at = lambda now, *points: curve(t, (0, now), *points)
    p.shift = at(p.shift, (.14, (.02, -.13, -.10)), (.42, (.02, -.10, -.33)), (.62, (.02, -.03, -.450)), (.78, (.02, .04, -.470)), (flat, PRONE + [.02, 0, 0]), (flat + .10, PRONE + [.02, 0, .018]), (flat + .22, PRONE + [.02, 0, 0]), (end, PRONE + [.02, 0, 0]))
    p.hips = at(p.hips, (.14, (4, 6, 0)), (.60, (-4, 4, 2)), (.80, (-22, 2, 2)), (flat, (-86, 0, 0)), (end, (-86, 0, 0)))
    p.chest = at(p.chest, (.14, (8, 14, -6)), (.45, (-36, 4, 2)), (.78, (-40, 0, 0)), (flat, (-4, 4, 0)), (flat + .1, (-9, 4, 0)), (end, (-5, 4, 0)))
    p.head = at(p.head, (.14, (22, 10, 0)), (.50, (-34, 0, 0)), (.86, (-30, 0, 0)), (flat, (14, 20, 0)), (flat + .14, (0, 36, 0)), (end, (0, 36, 0)))
    knee, down = ease((t - .22) / .40), ease((t - .74) / .36)
    for side, sign, x, y in (("right", 1, .175, -.20), ("left", -1, -.150, .19)):
        setattr(p, side, (x, y + (-.50 - y) * knee, .010 * knee, -sign * 26 * (1 - .5 * knee), -72 * knee))
    p.knees = tuple(unit(np.array([a, 1, 0]) * (1 - knee) + np.array([a, .5, -1.]) * knee) for a in (.15, -.15))
    if down > 0:
        kneeling = p.knees
        lying(p, down, PRONE[1])
        p.knees = tuple(unit(a * (1 - down) + b * down) for a, b in zip(kneeling, p.knees))
    p.hand_r = at(p.hand_r, (.16, (.50, .02, 1.34)), (.50, (.42, .30, .84)), (.80, (.44, .50, .58)), (flat, (.52, .98, .060)), (end, (.52, .98, .060)))
    p.hand_l = at(p.hand_l, (.16, (-.44, .30, 1.40)), (.50, (-.16, .36, .92)), (.80, (-.34, .58, .52)), (flat, (-.50, .86, .060)), (end, (-.50, .86, .060)))
    p.elbow_r, p.elbow_l = at(p.elbow_r, (.8, (1, -.3, -.1)), (flat, (1, -.3, .35)), (end, (1, -.3, .35))), at(p.elbow_l, (.8, (-1, -.3, -.1)), (flat, (-1, -.3, .35)), (end, (-1, -.3, .35)))
    p.upper = at(DOWN, (.2, (.4, -.5, -.9)), (.5, (.3, .3, -1)), (.9, (.5, .7, -.4)), (flat, (.55, .8, -.2)), (end, (.55, .8, -.2)))
    p.lower = at(DOWN, (.2, (.5, -.9, -.6)), (.5, (.3, .5, -1)), (.9, (.9, .4, -.4)), (flat, (1, .25, -.1)), (end, (1, .25, -.1)))
    p.fist_r, p.fist_l = keys(t, (0, .92), (.9, .8), (flat, .45), (end, .40)), keys(t, (0, .25), (flat, .2), (end, .30))
    p.basket = (at((0., 0, 0), (.14, (6, 0, 0)), (.5, (-6, 0, 2)), (flat, (-14, 0, 6)), (flat + .14, (3, 0, 9)), (end, (0, 0, 8))))
    p.lie = ease((t - .8) / .3)
    return p


def down(t):  # 1 second: run over by a horse. Flat after a quarter of it, and up again by the end.
    p = ready(0)
    at = lambda now, *points: curve(t, (0, now), *points, (1., now))
    p.shift = at(p.shift, (.08, (.0, .08, -.28)), (.20, PRONE), (.36, PRONE + [0, 0, .01]), (.54, (.0, .10, -.56)), (.74, (.0, .0, -.30)))
    p.hips = at(p.hips, (.08, (-34, 4, 0)), (.20, (-86, 0, 0)), (.36, (-84, 0, 0)), (.54, (-44, 0, 0)), (.74, (-22, 0, 0)))
    p.chest = at(p.chest, (.08, (-14, 0, 0)), (.20, (-4, 0, 0)), (.38, (14, 0, 0)), (.56, (-12, -4, 0)), (.74, (-34, -8, 0)))
    p.head = at(p.head, (.08, (-26, 0, 0)), (.22, (8, 20, 0)), (.38, (20, 8, 0)), (.60, (6, 0, 0)))
    share = ease((t - .03) / .15) * (1 - ease((t - .42) / .24))
    lying(p, share, PRONE[1])
    for side, hop in (("right", .06), ("left", .09)):
        x, y, lift, yaw, pitch = getattr(p, side)
        setattr(p, side, (x, y, lift + hop * np.sin(np.pi * np.clip((t - .42) / .24, 0, 1)), yaw, pitch))
    p.hand_r = at(p.hand_r, (.10, (.46, .46, .72)), (.20, (.46, .74, .060)), (.38, (.42, .70, .060)), (.56, (.40, .50, .50)), (.76, (.44, .22, .92)))
    p.hand_l = at(p.hand_l, (.10, (-.44, .50, .72)), (.20, (-.46, .76, .060)), (.42, (-.42, .72, .060)), (.58, (-.36, .58, .42)), (.78, (-.30, .46, .94)))
    p.elbow_r, p.elbow_l = at(p.elbow_r, (.2, (1, -.3, .4)), (.4, (1, -.4, .4))), at(p.elbow_l, (.2, (-1, -.3, .4)), (.4, (-1, -.4, .4)))
    p.upper = at(DOWN, (.1, (.4, .7, -.5)), (.22, (.6, .8, -.2)), (.40, (.6, .7, -.3)), (.6, (.2, -.3, -1)), (.8, (.1, .2, -1)))
    p.lower = at(DOWN, (.1, (.5, .9, .1)), (.22, (.9, .5, -.1)), (.40, (.9, .4, -.2)), (.6, (.3, -.6, -.8)), (.8, (.1, .3, -1)))
    p.basket = at((0., 0, 0), (.1, (-12, 0, 0)), (.24, (8, 0, 4)), (.34, (-2, 0, 0)), (.55, (-4, 0, 0)), (.8, (3, 0, 0)))
    p.lie = ease((t - .10) / .10) * (1 - ease((t - .36) / .2))
    return p


def tumble(t):  # 1.5 seconds: killed at a run. He flies on to his face, and slides.
    p, flat, still = run(.36), .48, 1.05
    at = lambda now, *points: curve(t, (0, now), *points)
    far = lambda y, up=0.: PRONE * [1, 0, 1] + [0, y, up]
    p.shift = at(p.shift, (.12, (.0, .52, -.14)), (.30, (.0, 1.22, -.42)), (flat, far(1.86)), (flat + .12, far(2.14, .03)), (.80, far(2.36)), (still, far(2.44)), (1.5, far(2.44)))
    p.hips = at(p.hips, (.12, (-34, 0, 0)), (.30, (-66, 0, 4)), (flat, (-94, 0, 4)), (flat + .12, (-82, 0, 2)), (.80, (-87, 0, 0)), (1.5, (-86, 0, 0)))
    p.chest = at(p.chest, (.14, (-22, 0, 0)), (.30, (-10, 0, 0)), (flat, (4, 0, 0)), (flat + .12, (-7, 4, 0)), (1.5, (-5, 4, 0)))
    p.head = at(p.head, (.14, (14, 0, 0)), (.30, (22, 0, 0)), (flat, (16, 10, 0)), (flat + .14, (2, 34, 0)), (1.5, (0, 40, 0)))
    hips = p.shift[1]
    now = np.array([p.right, p.left], float)
    share = ease(t / .34)
    for i, (side, sign, x, y, late) in enumerate((("right", 1, .18, -.86, 0.), ("left", -1, .20, -.80, .05))):
        there = np.array([sign * x, hips + y, 0, -sign * 24, -78.])
        q = now[i] + (there - now[i]) * share
        q[1] = (now[i][1] + hips * .75) * (1 - share) + there[1] * share
        q[2] = now[i][2] * (1 - share) + keys(t, (0, 0), (.16, .16), (.34, .50), (.46, .56), (.64 + late, .03), (.74 + late, .09), (.88 + late, 0), (1.5, 0))
        q[4] = now[i][4] * (1 - share) + keys(t, (0, 0), (.3, -100), (.5, -128), (.72, -84), (1.5, -78)) * share
        setattr(p, side, tuple(q))
    p.knees = tuple(unit(np.array([sign * .1, 1, 0]) * (1 - share) + np.array([sign * .8, .2, -.6]) * share) for sign in (1, -1))
    p.hand_r = at(p.hand_r, (.14, (.46, .98, 1.14)), (.32, (.46, 1.86, .74)), (flat, (.48, 2.50, .16)), (.60, (.50, 2.74, .060)), (still, (.52, 3.10, .060)), (1.5, (.52, 3.10, .060)))
    p.hand_l = at(p.hand_l, (.14, (-.44, 1.02, 1.20)), (.32, (-.48, 1.84, .80)), (flat, (-.50, 2.46, .18)), (.60, (-.50, 2.64, .060)), (still, (-.52, 2.94, .060)), (1.5, (-.52, 2.94, .060)))
    p.elbow_r, p.elbow_l = at(p.elbow_r, (flat, (1, -.3, .35)), (1.5, (1, -.3, .35))), at(p.elbow_l, (flat, (-1, -.3, .35)), (1.5, (-1, -.3, .35)))
    p.upper = at(unit(p.upper), (.3, (.2, -.9, .3)), (flat, (.4, .4, .3)), (.66, (.5, .9, -.1)), (1.5, (.5, .9, -.1)))
    p.lower = at(unit(p.lower), (.3, (.2, -1, .5)), (flat, (.4, .1, .8)), (.66, (.7, .9, -.1)), (.85, (1, .4, -.1)), (1.5, (1, .4, -.1)))
    p.fist_r = keys(t, (0, .92), (.5, .7), (1., .42), (1.5, .40))
    p.basket = at(p.basket, (.3, (10, 0, 0)), (flat, (-16, 0, 4)), (.66, (5, 0, 8)), (.84, (-3, 0, 8)), (1.5, (0, 0, 8)))
    p.lie = ease((t - .2) / .3)
    return p


# Name: the pose at a time, and seconds. The gaits are one cycle in one second.
CLIPS = {
    "die": (die, 2.0),
    "down": (down, 1.0),
    "idle": (idle, 4.0),
    "ready": (ready, 2.4),
    "run": (run, 1.0),
    "shoot": (shoot, SHOOT),
    "strike": (strike, STRIKE),
    "tumble": (tumble, 1.5),
    "walk": (walk, 1.0),
}


def bones_of(rig):
    """The skeleton as plain numbers, from an armature."""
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
