"""The Thornhedge's skeleton and animations, for any look and level of detail.

`attach` binds meshes to the skeleton by which part each point is of. `animate` makes one action per clip.

It looks along +Y, and its right side is +X. Turns are pitch, yaw and roll, in the world: a positive pitch lifts the nose,
a positive yaw turns to its left, and a positive roll leans to its right. Its parts are stiff and lie over each other, so
each follows one joint. All looks share the stance of the first one, with the stake on the right. Both hands stay on the
stake in every clip, until it dies: they are placed from it, and may slide along it.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "mossbound")]
import bones  # noqa: E402
from bones import FPS, TAU, ease, keys, wave  # noqa: E402
from fall import fall, go, moved  # noqa: E402
from looks import LOOKS  # noqa: E402
from pose import frame_of, knee  # noqa: E402
from shapes import turned  # noqa: E402
from stance import ANKLE, FORE, HIP, NECK, SHIN, SHOULDER, THIGH, UPPER, grasp, stance  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't slide.
RUN, WALK = 3.0, 1.2
# Seconds that each blow takes, and when it lands.
THRUST, THRUST_HIT = 1.2, 0.5
SWEEP, SWEEP_HIT = 1.3, 0.55
# How bright its embers glow, times the texture.
FIRE = 8.


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


# --- Its body at rest: the high-detail model's first look -------------------

SIDE = {"R": 1, "L": -1}
WORD = {"R": "Right", "L": "Left"}
LIMBS = {"thigh": "Thigh", "shin": "Shin", "foot": "Foot", "upper": "UpperArm", "fore": "Forearm", "hand": "Hand"}
JOINTS = ("Hips", "Chest", "Head", "Stake", *(j + w for w in WORD.values() for j in LIMBS.values()))
STOOD = LOOKS["Gate"]["pose"]
REST = stance(**STOOD)
# How each look holds its head: down, to its left, and over to its left.
HEADS = {"Gate": (-.06, .10, .05), "Ribs": (-.24, -.12, -.20), "Shut": (-.36, .04, .16), "Nest": (.06, .30, -.24)}
BUTT, TIP = .72, 2.88  # How far the ends of the stake are from where its right hand holds it, at rest.
TOE, HEEL = at(0, .30, -ANKLE), at(0, -.17, -ANKLE)  # What a foot turns on, seen from the ankle.
SOLE = np.array([(x, y, -ANKLE) for x, y in ((-.21, .26), (.21, .26), (-.10, .34), (.10, .34), (0, -.04))])  # Its outline.
# The great thorns and the blossom on its back shiver. What they turn on, and their middle, seen from the chest.
ROOT, CROWN = at(0, -.17, .38), at(0, -.36, .90)

FRAMES = {"hips": REST["Hips"], "chest": REST["Chest"], "head": REST["Head"], "crown": moved(REST["Chest"][:3, :3], go(REST["Chest"], ROOT)),
          **{f"{s}_{limb}": REST[LIMBS[limb] + WORD[s]] for s in SIDE for limb in LIMBS}, "stake": REST["Stake"]}
PARENTS = {"hips": None, "chest": "hips", "head": "chest", "crown": "chest", "stake": "R_hand",
           **{f"{s}_{limb}": parent if parent in ("hips", "chest") else f"{s}_{parent}" for s in SIDE for limb, parent in (
               ("thigh", "hips"), ("shin", "thigh"), ("foot", "shin"), ("upper", "chest"), ("fore", "upper"), ("hand", "fore"))}}
# Where each ends, seen from itself.
ENDS = {"hips": (0, 0, .18), "chest": (0, 0, .60), "head": (0, .15, 0), "crown": CROWN - ROOT, "stake": (0, 0, 1.),
        **{f"{s}_{limb}": end for s in SIDE for limb, end in (("thigh", (0, 0, -THIGH)), ("shin", (0, 0, -SHIN)), ("foot", TOE), ("upper", (0, 0, -UPPER)),
                                                              ("fore", (0, 0, -FORE)), ("hand", (0, 0, -.15)))}}
UNREST = {name: np.linalg.inv(m) for name, m in FRAMES.items()}
LOINS = at(0, -.010, .190)  # Where the chest is, seen from the hips.


def rest_of(joint, look):
    """Where a joint is at rest. The looks only differ in how they hold their heads."""
    if joint != "Head":
        return REST[joint]
    down, side, over = HEADS[look]
    return moved(turned(0, 0, side) @ turned(down, over, 0), REST["Head"][:3, 3])


# --- Weights ---------------------------------------------------------------

def weights(v, t, part):
    """How much each point follows each bone. `part` has the joint of its part, or the name of what bends."""
    w = {name: np.zeros(len(v)) for name in FRAMES}
    for joint, bone in {"Hips": "hips", "Chest": "chest", "Head": "head", "Stake": "stake", **{LIMBS[limb] + WORD[s]: f"{s}_{limb}" for s in SIDE for limb in LIMBS}}.items():
        w[bone][part == joint] = 1
    seen = lambda name: (v - FRAMES[name][:3, 3]) @ FRAMES[name][:3, :3]
    crown = part == "Crown"  # What grows on its back, more so the further it stands out.
    share = crown * ease((seen("chest")[:, 2] - .30) / .45)
    w["crown"] += share
    w["chest"] += crown - share
    # The boughs that hang from its hips lie on the thighs, and go along with them.
    fringe = part == "Fringe"
    q = seen("hips")
    share = fringe * .75 * ease((.02 - q[:, 2]) / .16)
    right = ease(q[:, 0] / .16 + .5)
    w["R_thigh"] += share * right
    w["L_thigh"] += share * (1 - right)
    w["hips"] += fringe - share
    return w


def attach(rig, ob, part):
    bones.attach(rig, ob, part, weights)


def make_rig():
    return bones.make_rig({name: (PARENTS[name], m[:3, 3], go(m, at(*ENDS[name]))) for name, m in FRAMES.items()})


# --- Posing ----------------------------------------------------------------

def stood(x, y, yaw, z=0., heel=0.):
    """Where a foot is, from the place of its ankle while it was flat on the ground."""
    x, y, _ = at(x, y, 0) + turned(0, 0, yaw) @ (TOE * [1, 1, 0])
    return at(x, y, z, heel, yaw)


class Pose:
    """What the body does at one moment. As it is made, it stands like the high-detail model.

    `held` is where its right hand holds the stake at rest, and `way` where that points. `grips` is how far along the
    stake from there each hand is, right and left. `edge` turns the stake about itself. Elbows point as if the chest
    looked ahead. A foot is placed by the ground under its toes: right, forward, up, how far the heel is turned up (or the
    toes, below 0), and yaw. See `stood`."""

    def __init__(self, **changes):
        twist = STOOD.get("twist", -.44)
        self.hips_at, self.hips = at(.0, -.080, .795), at(-.10, twist * .35, 0)
        self.chest, self.head = at(-.08, twist, .03), at(-.06, .10, .05)
        self.held, self.way, self.edge, self.grips = at(.425, .440, .690), at(-.085, .40, .91), at(0), at(0, .42)
        self.elbow_R, self.elbow_L = turned(0, 0, -twist) @ at(.95, -.40, .05), turned(0, 0, -twist) @ at(-.70, .15, -.70)
        self.shift_R, self.shift_L = at(0, 0, 0), at(.03, .06, -.02)  # Of the shoulders, seen from the chest.
        self.foot_R, self.foot_L = stood(.375, -.285, -.55), stood(-.350, .230, .22)
        self.knee_R, self.knee_L = at(.25, 1, 0), at(-.25, 1, 0)  # Seen from the foot.
        self.change(**changes)

    def change(self, **changes):
        for name, value in changes.items():
            setattr(self, name, np.array(value, float).reshape(-1))
        return self

    def but(self, **changes):
        other = Pose()
        other.__dict__.update({name: x.copy() for name, x in self.__dict__.items()})
        return other.change(**changes)

    def plant(self, butt, way):
        """Sets the end of the stake down somewhere."""
        return self.change(held=at(*butt) + unit(at(*way)) * BUTT, way=way)


def between(t, *some, late={}):
    """A smooth way through (time, pose) pairs. What is `late` comes that many seconds after the rest."""
    made = Pose()
    for name, x in made.__dict__.items():
        now = t - late.get(name, 0)
        setattr(made, name, at(*[keys(now, *[(a, p.__dict__[name][i]) for a, p in some]) for i in range(len(x))]))
    return made


def swing(a, b):
    """The shortest turn from one way to another."""
    a, b = unit(a), unit(b)
    axis, c = np.cross(a, b), a @ b
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k @ k / max(1 + c, 1e-6)


def frames(p, exact=False):
    """Where each bone is. `exact` gives how far each limb falls short too."""
    g, short = {}, {}
    g["hips"] = moved(turned(p.hips[0], p.hips[2], p.hips[1]), p.hips_at)
    g["chest"] = moved(turned(p.chest[0], p.chest[2], p.chest[1]), go(g["hips"], LOINS))
    g["head"] = moved(turned(p.head[0], p.head[2], p.head[1]), go(g["chest"], NECK))
    g["crown"] = moved(g["chest"][:3, :3], go(g["chest"], ROOT))
    ahead, along = turned(0, 0, p.chest[1]), unit(p.way)
    stake = swing(REST["Stake"][:3, 2], along) @ REST["Stake"][:3, :3]
    g["stake"] = moved(stake @ turned(0, 0, p.edge[0]), p.held)
    for s, i in SIDE.items():
        top = go(g["chest"], SHOULDER * [i, 1, 1] + getattr(p, "shift_" + s))
        pole = ahead @ getattr(p, "elbow_" + s)
        elbow, hand = grasp(top, p.held + along * p.grips["RL".index(s)], along, i, pole)
        wrist = hand[:3, 3]
        way = unit(wrist - top)
        front = -unit(pole - way * (pole @ way))
        short[s + " hand"] = max(np.linalg.norm(wrist - top) - (UPPER + FORE) * .999, 0)
        g[s + "_upper"], g[s + "_fore"], g[s + "_hand"] = frame_of(top, top - elbow, front), frame_of(elbow, elbow - wrist, front), hand
        x, y, z, heel, yaw = getattr(p, "foot_" + s)
        turn = turned(0, 0, yaw)
        tilt, pivot = turn @ turned(-heel), TOE if heel > 0 else HEEL
        ankle = at(x, y, z) - turn @ (TOE - pivot) - tilt @ pivot
        ankle[2] = max(ankle[2], -(SOLE @ tilt[2]).min())  # Its toes don't go into the ground.
        g[s + "_foot"] = moved(tilt, ankle)
        hip, pole = go(g["hips"], HIP * [i, 1, 1]), turn @ getattr(p, "knee_" + s)
        way = ankle - hip
        far = np.linalg.norm(way)
        short[s + " foot"] = max(far - (THIGH + SHIN) * .999, 0)
        end = hip + way * min(1, (THIGH + SHIN) * .999 / far)
        bent = knee(hip, end, THIGH, SHIN, pole)
        front = unit(pole - unit(way) * (pole @ unit(way)))
        g[s + "_thigh"], g[s + "_shin"] = frame_of(hip, hip - bent, front), frame_of(bent, bent - end, front)
    return (g, short) if exact else g


FINE = 12  # Steps in a frame, for what swings.


def trailing(track, step, loops):
    """Lets the crown shiver after the chest, on a stiff spring. `step` is how many seconds there are between frames."""
    n, dt = len(track) - 1, step / FINE
    rounds = 4 if loops else 3  # The first are for it to settle: in the first pose, unless it goes round.
    x = v = None
    for i in range(rounds * n + 1):
        here, after = [track[k % n if loops else min(max(k - (rounds - 1) * n, 0), n)]["chest"] for k in (i, i + 1)]
        if x is None:
            x, v = go(here, CROWN), at(0, 0, 0)
        if i >= (rounds - 1) * n:
            pin = go(here, ROOT)
            track[i - (rounds - 1) * n]["crown"] = moved(swing(go(here, CROWN) - pin, x - pin) @ here[:3, :3], pin)
        for k in range(FINE):
            m, was = here + (after - here) * (k + 1) / FINE, here + (after - here) * k / FINE
            home, pin = go(m, CROWN), go(m, ROOT)
            v = v + (900 * (home - x) - 14 * (v - (home - go(was, CROWN)) / dt)) * dt
            old, x = x, x + v * dt
            away = x - home  # It can't go far.
            x = home + away * min(1, .055 / max(np.linalg.norm(away), 1e-6))
            x = pin + unit(x - pin) * np.linalg.norm(CROWN - ROOT)
            v = (x - old) / dt
    if loops:
        track[n]["crown"] = track[0]["crown"]
    return track


# --- Falling ---------------------------------------------------------------

# Where each piece can hit the ground or another, seen from its joint, and how large it is there.
BALLS = {
    "hips": [(-.14, 0, .02, .17), (.14, 0, .02, .17), (0, -.02, .10, .18)],
    "chest": [(0, .02, .10, .24), (-.24, .03, .36, .24), (.24, .03, .36, .24), (0, -.18, .50, .26), (-.36, -.06, .56, .20), (.36, -.06, .56, .20), (0, .08, .36, .26), (0, -.24, .76, .14), (-.28, -.24, .74, .10), (.28, -.24, .74, .10)],
    "head": [(0, .13, .05, .22), (0, .22, -.09, .14), (-.36, .28, .28, .06), (.36, .28, .28, .06), (-.53, .29, .46, .05), (.53, .32, .50, .05), (0, -.05, .02, .16)],
    "stake": [(0, 0, z, .045) for z in np.linspace(-.70, 2.84, 13)],
    **{f"{s}_{limb}": some for s in SIDE for limb, some in {
        "thigh": [(0, 0, -.06, .18), (0, 0, -.20, .17), (0, 0, -.34, .14)], "shin": [(0, .01, -.06, .15), (0, 0, -.19, .14), (0, 0, -.32, .12)],
        "foot": [(0, -.02, -.05, .06), (0, .10, -.05, .06), (-.12, .26, -.08, .03), (.12, .26, -.08, .03)], "upper": [(0, 0, -.04, .17), (0, 0, -.22, .17), (0, 0, -.40, .145)],
        "fore": [(0, -.01, -.06, .19), (0, -.02, -.24, .19), (0, -.01, -.40, .165)], "hand": [(0, -.04, -.05, .11), (0, -.08, -.15, .12)]}.items()},
}
MASSES = {"hips": 8., "chest": 16., "head": 4., "stake": 4., **{f"{s}_{limb}": much for s in SIDE for limb, much in {"thigh": 5., "shin": 4., "foot": 2., "upper": 4., "fore": 4., "hand": 2.}.items()}}


def ties(start):
    """What holds together, and where. The hands hold the stake where they are as it dies."""
    return [("chest", "hips", LOINS), ("head", "chest", NECK), ("stake", "R_hand", start["R_hand"][:3, :3].T @ (start["stake"][:3, 3] - start["R_hand"][:3, 3])),
            *((f"{s}_{limb}", parent if parent in ("hips", "chest") else f"{s}_{parent}", at(*spot) * [SIDE[s], 1, 1]) for s in SIDE for limb, parent, spot in (
                ("thigh", "hips", HIP), ("shin", "thigh", (0, 0, -THIGH)), ("foot", "shin", (0, 0, -SHIN)), ("upper", "chest", SHOULDER), ("fore", "upper", (0, 0, -UPPER)), ("hand", "fore", (0, 0, -FORE)))),
            ("L_hand", "stake", start["stake"][:3, :3].T @ (start["L_hand"][:3, 3] - start["stake"][:3, 3]))]


# --- Clips -----------------------------------------------------------------

def loop(t, length, *points):
    """A smooth curve through (time, value) points that ends as it begins."""
    before, after = [(a - length, b) for a, b in points], [(a + length, b) for a, b in points]
    return keys(t, *before, *points, *after)


def step(u, phase, down, stride, lift, heel, kick, land):
    """A foot in a cycle: forward, up and heel. On the ground it moves back as fast as the body goes forward. It lands on
    its heel, with its toes up by `land`, and leaves with its heel up."""
    q, reach = (u - phase) % 1.0, stride * down
    if q < down:
        s = q / down
        return reach * (.5 - s), 0., heel * ease((s - .55) / .45) - land * (1 - ease(s / .25))
    s = (q - down) / (1 - down)
    # It leaves and lands at the speed of the ground, so that it neither jerks nor stubs.
    speed = -stride * (1 - down)
    forward = (2*s**3 - 3*s**2 + 1) * -reach / 2 + (s**3 - 2*s**2 + s) * speed + (3*s**2 - 2*s**3) * reach / 2 + (s**3 - s**2) * speed
    return forward, lift * np.sin(np.pi * s ** .85) ** 1.2, keys(s, (0, heel), (.22, heel + kick), (.65, .15), (1, -land))


def steps(t, foot, *some):
    """A foot that stands still but for its steps: from when, until when, where to, and how high. It goes up before it goes
    along, so that it doesn't slide. Its heel is as it was."""
    x, y, yaw, z = *foot[:2], foot[4], 0.
    for begins, ends, to, high in some:
        s = np.clip((t - begins) / (ends - begins), 0, 1)
        far = ease((s - .12) / .74)
        x, y, yaw = (a + (b - a) * far for a, b in zip((x, y, yaw), (to[0], to[1], to[4])))
        z += high * np.sin(np.pi * s) ** .8
    return at(x, y, z, foot[3], yaw)


def beat(u, late, times=1):
    return np.cos(TAU * times * (u - late))


def idle(t):  # 4 seconds, a loop. It leans on its stake, and stirs like a hedge in the wind.
    p, u = Pose(), t / 4
    sway = wave(u)
    p.hips_at += at(.022 * sway, .012 * wave(u, .2), -.022 + .008 * wave(u * 2, .1))
    p.hips += at(0, .03 * sway, .02 * sway)
    p.chest += at(-.03 + .025 * wave(u * 2, .15), .05 * wave(u, .9), .035 * wave(u, .92))
    p.head += at(.03 * wave(u * 2, .05), loop(t, 4, (.5, .10), (1.2, .28), (1.9, .24), (2.6, -.22), (3.3, -.16)), loop(t, 4, (.8, .02), (1.6, .12), (2.7, -.08), (3.4, -.02)))
    p.plant((.505, .158, .055), at(-.114 - .012 * wave(u, .85), .40 + .02 * wave(u, .1), .90))
    p.shift_R += at(0, 0, .012 * wave(u * 2, .1))
    p.shift_L += at(0, 0, .012 * wave(u * 2, .1))
    return p


# The end of the stake stands on the ground behind the back foot, its weight is low behind it, and the point is as high
# as a horse's chest.
HEELED, BACK_FOOT, FRONT_FOOT = (.55, -1.10, .055), stood(.19, -.76, -.82), stood(-.18, .40, -.06)
BRACED = Pose(hips_at=(-.04, -.16, .565), hips=(-.12, -.70, -.05), chest=(-.30, -.92, -.20), head=(-.10, -.12, .0),
              grips=(.52, 1.46), elbow_R=(.75, -.62, -.10), elbow_L=(-.55, .10, -.80), shift_L=(.03, .10, -.02),
              knee_R=turned(0, 0, .82) @ at(.5, .9, 0), foot_R=BACK_FOOT, foot_L=FRONT_FOOT).plant(HEELED, (-.05, .93, .35))


def ready(t):  # 4 seconds, a loop: braced against horses, for as long as it takes.
    p, u = BRACED.but(), t / READY
    breath, shifts = wave(u * 2), wave(u, .1)
    p.hips_at += at(.012 * shifts, .030 * shifts, .012 * wave(u * 2, .1) - .010)
    p.hips += at(.0, .04 * shifts, .0)
    p.chest += at(.035 * breath, .05 * wave(u, .05), -.030 * shifts)
    p.head += at(.03 * wave(u * 2, .8), loop(t, READY, (.4, .02), (1.0, .10), (2.0, .08), (2.6, -.10), (3.5, -.07)), .04 * wave(u, .3))
    p.plant(HEELED, p.way + at(.006 * wave(u, .2), 0, .008 * wave(u * 2, .85) + .008 * shifts))
    p.shift_R += at(0, 0, .015 * wave(u * 2, .05))
    p.shift_L += at(0, .010 * shifts, .015 * wave(u * 2, .05))
    p.foot_R[3] = .05 + .05 * wave(u, .1)
    return p


def walk(u):  # Heavy, from side to side, with the stake for a staff.
    p = Pose()
    p.hips_at = at(.045 * beat(u, .30), -.037 - .03 * beat(u, .03) + .02 * beat(u, .12, 2), .745 + .020 * beat(u, .30, 2))
    p.hips = at(-.12, -.10 - .16 * beat(u, .02), .06 * beat(u, .30))
    p.chest = at(-.20 + .03 * beat(u, .1, 2), -.30 + .16 * beat(u, .05), -.07 * beat(u, .33))
    p.head = at(-.12 + .04 * beat(u, .55, 2), .06 + .05 * beat(u, .4), -.10 + .05 * beat(u, .4))
    for s, phase in ("R", .0), ("L", .5):
        y, z, heel = step(u, phase, .60, WALK, .10, .60, .30, .16)
        p.change(**{"foot_" + s: stood(SIDE[s] * .215, y - .04, -SIDE[s] * .22, z, heel)})
    # It sets the stake down along with its left foot, and hauls itself past it.
    y, z, _ = step(u, .48, .36, WALK, .09, 0, 0, 0)
    butt = at(.525, .39 + y, .055 + z)
    p.held = at(.57 + .015 * beat(u, -.12), .425 + .13 * beat(u, .46) + .045 * beat(u, .14), 0)
    p.held[2] = butt[2] + np.sqrt(BUTT ** 2 - ((p.held - butt)[:2] ** 2).sum())
    p.way = p.held - butt
    p.grips = at(-.01 + .012 * beat(u, -.04), .40)
    p.elbow_L += at(.34 - .085 * beat(u, .09), -.15, .11 - .08 * beat(u, -.12))
    return p


def run(u):
    p = Pose()
    down = .27
    p.hips_at = at(.020 * beat(u, .14), -.05 + .03 * beat(u, .30, 2), .632 + .040 * beat(u, .41, 2))
    p.hips = at(-.34 - .05 * beat(u, .27, 2), -.12 - .22 * beat(u, .02), .07 * beat(u, .14))
    p.chest = at(-.50 - .05 * beat(u, .20, 2), -.42 + .13 * beat(u, .04), -.07 * beat(u, .16))
    p.head = at(-.16 + .06 * beat(u, .08, 2), -.02 + .04 * beat(u, .1), .05 * beat(u, .3))
    for s, phase in ("R", .0), ("L", .5):
        y, z, heel = step(u, phase, down, RUN, .20, .80, .80, .14)
        p.change(**{"foot_" + s: stood(SIDE[s] * .185, y - .04, -SIDE[s] * .08, z, heel)})
    # The stake goes ahead of it, over the heads of those in front.
    p.held = p.hips_at + at(.575, .46 + .03 * beat(u, .1), .035)
    p.way = at(-.135 + .03 * beat(u, .05), .77, .64 + .04 * beat(u, .45, 2))
    p.grips = at(0, .62)
    return p


def thrust(t):  # Drawn back, and driven in with all its weight.
    p, h = ready(0), THRUST_HIT
    drawn = p.but(hips=(-.05, -.85, .0), chest=(-.20, -1.12, -.06), held=(.57, -.74, .43), way=(.03, .83, .17), grips=(.46, 1.52), elbow_L=(-.88, .19, -1.22),
                  elbow_R=(.76, -.63, -.43), head=(-.11, -.1, .06), hips_at=(.0, -.21, .62))
    comes = p.but(hips=(-.18, -.60, -.05), chest=(-.38, -.80, -.24), held=(.52, -.35, .6), way=(.07, .98, .27), grips=(.46, 1.31), elbow_L=(-.75, .36, -.97),
                  elbow_R=(.82, -.61, -.1), head=(-.13, -.15, .04), hips_at=(.0, -.07, .61))
    lands = p.but(hips=(-.28, -.45, -.10), chest=(-.48, -.50, -.24), shift_R=(0, .06, 0), held=(.51, .15, .75), way=(-.09, 1.02, .19), grips=(.52, .98),
                  elbow_L=(-.54, .04, -.74), elbow_R=(.71, -.55, .07), head=(-.12, -.03, .0), hips_at=(.0, .05, .55))
    ends = lands.but(chest=(-.52, -.46, -.26), held=(.51, .14, .75), way=(-.08, .97, .18), grips=(.55, 1.0), elbow_L=(-.58, .09, -.76), elbow_R=(.94, -.51, .12),
                     head=(-.11, -.04, .0), hips_at=(.0, .06, .54))
    back = p.but(hips=(-.15, -.68, -.05), chest=(-.32, -.88, -.18), held=(.63, -.43, .48), way=(-.03, .96, .35), grips=(.52, 1.44), elbow_L=(-.62, .27, -.85),
                 elbow_R=(.81, -.5, -.13), head=(-.12, -.15, .04), hips_at=(-.01, -.1, .57))
    q = between(t, (0, p), (.20, drawn), (h - .10, comes), (h, lands), (h + .09, ends), (.90, back), (THRUST, p), late={"head": .02})
    q.foot_L = steps(t, FRONT_FOOT, (h - .24, h - .01, stood(-.17, .66, -.06), .11), (.78, 1.04, FRONT_FOOT, .06))
    q.foot_R = steps(t, BACK_FOOT)
    q.foot_R[3] = keys(t, (0, p.foot_R[3]), (.20, .02), (h, .62), (h + .09, .68), (.95, .22), (THRUST, p.foot_R[3]))
    return q


def sweep(t):  # Hoisted over its shoulder, and brought around low and wide.
    p, h = ready(0), SWEEP_HIT
    hoists = p.but(hips=(-.05, -.90, .02), chest=(-.12, -1.10, .04), held=(.64, .06, .79), way=(.17, .43, .68), grips=(-.26, .57), elbow_L=(-.58, .47, -.72),
                   elbow_R=(.78, -.64, -.11), head=(-.08, -.29, .2), hips_at=(-.01, -.18, .68))
    drawn = p.but(hips=(.0, -1.0, .06), chest=(-.05, -1.32, .10), held=(.78, -.07, 1.07), way=(.25, -.69, .75), grips=(-.17, .43), elbow_L=(-.75, .57, -.16),
                  elbow_R=(1.28, -.26, .04), head=(-.17, -.35, .12), hips_at=(-.04, -.23, .63))
    comes = p.but(hips=(-.12, -.65, -.02), chest=(-.28, -.95, -.05), held=(.8, .66, .84), way=(.92, .37, .24), grips=(-.25, .14), elbow_L=(-.65, .2, -.96),
                  elbow_R=(.26, -.56, .4), head=(-.12, -.06, .01), hips_at=(.08, -.09, .64))
    lands = p.but(hips=(-.20, -.35, -.04), chest=(-.38, -.52, -.06), held=(.59, .96, 1.01), way=(-.17, .65, .21), grips=(-.44, -.02), elbow_L=(-.98, .58, -.59),
                  elbow_R=(.48, -.2, -.04), head=(-.1, .01, .07), hips_at=(-.03, -.04, .57))
    ends = p.but(hips=(-.18, -.10, .0), chest=(-.34, .22, .06), held=(-.32, 1.0, .91), way=(-.73, .42, -.01), grips=(-.35, .13), elbow_L=(-.57, .17, -.83),
                 elbow_R=(.99, -.72, .54), head=(-.09, .1, .04), hips_at=(-.01, -.01, .55))
    back = p.but(hips=(-.12, -.55, .0), chest=(-.25, -.70, -.06), held=(.53, .24, .63), way=(-.26, .84, .35), grips=(.25, 1.0), elbow_L=(-.55, .13, -.66),
                 elbow_R=(.0, -.73, .13), head=(-.08, .02, .0), hips_at=(-.04, -.11, .59))
    q = between(t, (0, p), (.16, hoists), (.30, drawn), (h - .10, comes), (h, lands), (h + .13, ends), (.98, back), (SWEEP, p), late={"head": -.03})
    q.foot_L = steps(t, FRONT_FOOT, (.16, .42, stood(-.20, .55, .12), .10), (.86, 1.12, FRONT_FOOT, .06))
    q.foot_R = steps(t, BACK_FOOT)
    q.foot_R[3:] = keys(t, (0, p.foot_R[3]), (.30, .02), (h, .45), (h + .13, .60), (1.0, .22), (SWEEP, p.foot_R[3])), keys(t, (0, -.82), (.30, -.90), (h + .13, -.60), (1.0, -.75), (SWEEP, -.82))
    return q


def down(t):  # 1 second: ridden down. It lands on its haunches and on its great thorns, and gets up along its stake.
    p = ready(0)
    hit = p.but(knee_R=(.35, .8, .5), knee_L=(-.35, .8, .5), hips=(.25, -.50, .05), chest=(.15, -.62, .10), held=(.7, -.24, .64), way=(-.27, .75, .41), grips=(.09, .94),
                elbow_L=(-.56, .13, -.83), elbow_R=(.8, -.07, .12), head=(-.38, -.08, -.1), hips_at=(.03, -.3, .49))
    flat = p.but(knee_R=(.35, .6, 1.4), knee_L=(-.35, .6, 1.4), hips=(.90, -.20, .0), chest=(.75, -.25, .05), held=(.38, -.43, .83), way=(-.27, .72, .54),
                 grips=(.05, .55), elbow_L=(-1.13, .22, -.14), elbow_R=(1.2, -.09, .13), head=(.59, -.05, .1), hips_at=(.03, -.46, .3))
    thud = flat.but(chest=(.68, -.22, .05), held=(.4, -.45, .71), way=(-.29, .83, .61), grips=(-.18, .64), elbow_L=(-1.03, .04, .03), elbow_R=(.85, .17, -.25),
                    head=(.6, -.05, .09), hips_at=(.03, -.5, .33))
    lies = flat.but(held=(.43, -.44, .71), way=(-.24, .81, .57), grips=(-.05, .51), elbow_L=(-1.11, .28, -.03), elbow_R=(.8, .12, -.27), head=(.61, -.04, .09),
                    hips_at=(.02, -.49, .31))
    sits = p.but(knee_R=(.45, .8, .9), knee_L=(-.35, .8, .9), hips=(.35, -.40, .0), chest=(-.10, -.50, .0), held=(.51, -.46, .57), way=(-.06, .86, .64),
                 grips=(.05, .89), elbow_L=(-.55, .01, -.77), elbow_R=(1.16, -.74, -.09), head=(-.08, -.06, .0), hips_at=(.0, -.42, .32))
    heaves = p.but(hips=(-.15, -.60, .0), chest=(-.42, -.80, -.10), held=(.61, -.35, .42), way=(-.07, 1.06, .29), grips=(.35, 1.29), elbow_L=(-.32, .22, -.52),
                   elbow_R=(.1, -.83, .23), head=(-.05, -.11, .01), hips_at=(-.02, -.26, .44))
    q = between(t, (0, p), (.10, hit), (.25, flat), (.36, thud), (.45, lies), (.64, sits), (.83, heaves), (1., p), late={"head": .03})
    q.foot_L = steps(t, FRONT_FOOT, (.02, .36, stood(-.30, .20, .30), .26), (.60, .84, FRONT_FOOT, .06))
    q.foot_R = steps(t, BACK_FOOT, (.02, .38, stood(.34, .10, -.40), .20), (.66, .96, BACK_FOOT, .08))
    q.foot_L[3], q.foot_R[3] = keys(t, (0, 0), (.20, -.45), (.36, 0), (1, 0)), keys(t, (0, p.foot_R[3]), (.22, -.40), (.38, 0), (.62, 0), (.82, .40), (1, p.foot_R[3]))
    return q


def die():
    """It reels back from the blow, and falls on its face, away from its stake. What grows on its back stays up."""
    p = Pose()
    reels = p.but(hips_at=(-.02, -.16, .770), hips=(.05, -.10, -.05), chest=(.14, -.30, -.10), head=(.30, .25, .20), held=(.42, .36, .74), way=(-.02, .34, .93))
    sways = reels.but(hips_at=(-.05, -.08, .740), hips=(-.12, .0, -.10), chest=(-.30, -.10, -.18), head=(-.35, .15, .25), held=(.40, .42, .72), way=(-.10, .42, .90))
    n = 14
    made = [frames(between(i / FPS, (0, p), (.14, reels), (.50, sways), late={"head": .04})) for i in range(n + 1)]
    fell = fall(made[-2], made[-1], 1 / FPS, round(DIE * FPS) - n + 1, BALLS, MASSES, ties(made[-1]), {("L_hand", "stake"): .02, ("stake", "R_hand"): .22}, .04, .75, 1.05,
                lies={"chest": ((0, -1, .25), 60, .1), "hips": ((0, -1, 0), 60, .1)}, push={"chest": ((-.3, 1.2, 0), (-1.5, .4, 0))})
    return made[:-1] + fell


def tumble():
    """Killed as it runs: it pitches over its own feet, and its weight carries it on."""
    p, n = run(.30), 7
    trips = p.but(hips_at=(.02, .62, .640), hips=(-.95, -.15, .05), chest=(-1.25, -.40, -.10), head=(-.90, .0, .10), held=(.55, 1.05, .62), way=(-.10, .95, .20),
                  foot_R=stood(.18, .12, -.08, .05, 1.0), foot_L=stood(-.18, .22, .08, .25, 1.5))
    dives = trips.but(hips_at=(.03, 1.30, .66), hips=(-1.25, -.2, .1), chest=(-1.45, -.40, 0), held=(.55, 1.8, .5), foot_R=stood(.18, .72, -.08, .22, 1.5), foot_L=stood(-.18, .80, .08, .34, 1.7))
    made = [frames(between(i / FPS, (-.1, p.but(hips_at=p.hips_at - at(0, .62, 0), held=p.held - at(0, .62, 0))), (0, p), (.16, trips), (.30, dives))) for i in range(n + 1)]
    fell = fall(made[-2], made[-1], 1 / FPS, round(TUMBLE * FPS) - n + 1, BALLS, MASSES, ties(made[-1]), {("L_hand", "stake"): .0, ("stake", "R_hand"): .10}, .0, .6, .75)
    return made[:-1] + fell


READY, DIE, TUMBLE = 4.0, 2.0, 1.5
# Name: the pose at a time, or all of them, how many seconds, whether it repeats, and for the gaits how fast it usually
# goes, in metres per second. Those are one cycle in one second.
CLIPS = {
    "die": (die, DIE, False, None),
    "down": (down, 1.0, False, None),
    "idle": (idle, 4.0, True, None),
    "ready": (ready, READY, True, None),
    "run": (run, 1.0, True, 6.7),
    "sweep": (sweep, SWEEP, False, None),
    "thrust": (thrust, THRUST, False, None),
    "tumble": (tumble, TUMBLE, False, None),
    "walk": (walk, 1.0, True, 2.),
}


def track_of(clip):
    """Where every bone is in each frame of a clip."""
    how, seconds, loops, speed = CLIPS[clip]
    count = round(seconds * FPS)
    track = how() if how in (die, tumble) else [frames(how(f / FPS)) for f in range(count + 1)]
    if loops:
        track[-1] = dict(track[0])
    for g in track:
        g.setdefault("crown", moved(g["chest"][:3, :3], go(g["chest"], ROOT)))
    return trailing(track, {"run": RUN, "walk": WALK}[clip] / speed / FPS if speed else 1 / FPS, loops)


def animate(rig):
    clips = {}
    for clip, (_, seconds, _, _) in CLIPS.items():
        track = [{name: Matrix((m @ UNREST[name]).tolist()) for name, m in g.items()} for g in track_of(clip)]
        clips[clip] = lambda t, track=track: track[round(t * FPS)], seconds
    bones.animate(rig, clips, lambda moves: moves)
