"""The Mossbound's skeleton and animations, for any look and level of detail.

`attach` binds meshes to the skeleton by which part each point is of. `animate` makes one
action per clip.

It looks along +Y, and its right side is +X. Turns are pitch, yaw and roll, in the world:
a positive pitch lifts the nose, a positive yaw turns to its left, and a positive roll
leans to its right. Its bones are stiff and only tied together, so each follows one joint
and they can come apart. Moss and shroud follow the bones by themselves: see `trailing`.
When it dies, its bones fall as real ones would: see `falling`.
"""

import os
import sys

import numpy as np
from mathutils import Matrix

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import bones  # noqa: E402
import pose as stood  # noqa: E402
from bones import FPS, TAU, ease, keys, wave  # noqa: E402
from pose import ANKLE, ATLAS, FORE, HIP, SHIN, THIGH, UPPER, frame_of, knee  # noqa: E402
from shapes import turned  # noqa: E402

# Metres covered in a cycle. The game plays these clips by distance, so that feet don't
# slide.
RUN, WALK = 3.0, 1.2
# Seconds that each blow takes, and when it lands.
STRIKE, STRIKE_HIT = 0.7, 0.3
SWEEP, SWEEP_HIT = 0.7, 0.3
# How bright its embers glow, times the texture.
FIRE = 6.


def at(*p):
    return np.array(p, float)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


# --- Its body at rest: the high-detail model's first look -------------------

SIDE = {"R": 1, "L": -1}
WORD = {"R": "Right", "L": "Left"}
LIMBS = {"thigh": "Thigh", "shin": "Shin", "foot": "Foot", "upper": "UpperArm", "fore": "Forearm", "hand": "Hand"}
JOINTS = ("Hips", "Chest", "Head", "Weapon", *(j + w for w in WORD.values() for j in LIMBS.values()))
REST = stood.pose()
# How each look holds its head: down, to its left, and over to its left.
HEADS = {"Bound": (-.13, .13, .16), "Crowned": (-.05, -.05, -.24), "Veiled": (-.24, .15, -.44), "Blind": (.02, .12, .10)}
TOE = at(0, .165, -ANKLE - .014)  # Seen from the ankle: what a foot stands and turns on. The game's feet are thicker.
NECK, TAIL = at(0, -.06, .36), at(0, -.20, -.08)  # What the mantle hangs from, and its middle low down, seen from the chest.
# The same for the front and the back of the shroud, seen from the pelvis.
WAIST = {"shroud_front": at(.0, .10, .03), "shroud_back": at(0, -.10, .03)}
HEMS = {"shroud_front": at(.01, .31, -.40), "shroud_back": at(.01, -.085, -.42)}


def moved(turn, to):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, to
    return m


def go(m, p):
    return m[:3, :3] @ p + m[:3, 3]


FRAMES = {"hips": REST["Hips"], "chest": REST["Chest"], "head": REST["Head"], "mantle": moved(REST["Chest"][:3, :3], go(REST["Chest"], NECK)),
          **{name: moved(REST["Hips"][:3, :3], go(REST["Hips"], p)) for name, p in WAIST.items()},
          **{f"{s}_{limb}": REST[LIMBS[limb] + WORD[s]] for s in SIDE for limb in LIMBS}}
PARENTS = {"hips": None, "chest": "hips", "head": "chest", "mantle": "chest", "shroud_front": "hips", "shroud_back": "hips",
           **{f"{s}_{limb}": parent if parent in ("hips", "chest") else f"{s}_{parent}" for s in SIDE for limb, parent in (
               ("thigh", "hips"), ("shin", "thigh"), ("foot", "shin"), ("upper", "chest"), ("fore", "upper"), ("hand", "fore"))}}
# Where each ends, seen from itself.
ENDS = {"hips": (0, 0, .15), "chest": (0, 0, .30), "head": (0, 0, .18), "mantle": TAIL - NECK, **{n: HEMS[n] - WAIST[n] for n in WAIST},
        **{f"{s}_{limb}": end for s in SIDE for limb, end in (("thigh", (0, 0, -THIGH)), ("shin", (0, 0, -SHIN)), ("foot", TOE), ("upper", (0, 0, -UPPER)),
                                                              ("fore", (0, 0, -FORE)), ("hand", (0, 0, -.11)))}}
UNREST = {name: np.linalg.inv(m) for name, m in FRAMES.items()}
SOCKETS = {s: (REST["Chest"][:3, :3].T @ (REST["UpperArm" + WORD[s]][:3, 3] - REST["Chest"][:3, 3])) for s in SIDE}  # Of the arms, seen from the chest.
LOINS = REST["Hips"][:3, :3].T @ (REST["Chest"][:3, 3] - REST["Hips"][:3, 3])  # Where the chest is, seen from the pelvis.


def rest_of(joint, look):
    """Where a joint is at rest. The looks only differ in how they hold their heads."""
    if joint != "Head":
        return REST[joint]
    down, side, over = HEADS[look]
    return moved(turned(0, 0, side) @ turned(down, over, 0), REST["Head"][:3, 3])


def told_apart(look, name, v, far):
    """What sets the looks apart from above: more so far away. Places are seen from the chest or the head."""
    much = 1. if far else .6
    x, y, z = v.T.copy()
    if name == "Antlers":  # A wide fork, one tall antler, two that spread flat, and one that comes out in front.
        wide, deep, tall = {"Bound": (.22, .0, .06), "Crowned": (.10, .0, .30), "Veiled": (.42, .0, -.08), "Blind": (.0, .36, .16)}[look]
        off = ease(np.linalg.norm(v - [0, 0, .08], axis=1) / .25 - .3)
        return v + np.stack([x * wide, y * deep, (z - .10) * tall], 1) * (off * much)[:, None]
    if name in ("Mantle", "Tresses") or name.startswith("BarkShoulder"):
        high, low = ease((z - .12) / .25), ease((.16 - z) / .30)
        back = ease(-y / .20)
        if look == "Bound":  # A yoke: broad at the shoulders, and narrow below.
            x = x * (1 + much * (.20 * high - .30 * low))
        elif look == "Crowned":  # A cape that trails down on its left.
            z = z - much * low * .16 * (.6 + .8 * ease(.5 - x / .3))
            x = x * (1 - much * .06 * high)
        elif look == "Veiled":  # A high hump.
            hump = np.exp(-(x / .17) ** 2) * ease((z + .05) / .25)
            y, z = y - much * .085 * hump * back, z + much * .05 * hump
            x = x * (1 - much * (.20 * high + .10 * low))
        else:  # Short and round, and lopsided.
            z = z + much * low * .13 * ease((.1 - z) / .2)
            x = x * (1 + much * .12 * ease(-x / .1) * high)
        return np.stack([x, y, z], 1)
    return v


# --- Weights ---------------------------------------------------------------

STIFF = {"Skull": "head", "HeadMoss": "head", "Antlers": "head", "Torso": "chest", "Neck": "chest", "BarkChest": "chest", "Pelvis": "hips",
         "Handle": "R_hand", "Cleaver": "R_hand", "Flint": "R_hand", "FlintBlades": "R_hand",
         **{word + WORD[s]: f"{s}_{limb}" for s in SIDE for limb, word in LIMBS.items()}, **{"BarkShin" + WORD[s]: f"{s}_shin" for s in SIDE}}


def weights(v, t, part):
    """How much each point follows each bone. `part` has the name of its part."""
    w = {name: np.zeros(len(v)) for name in FRAMES}
    for name, bone in STIFF.items():
        w[bone][part == name] = 1
    seen = lambda name: (v - FRAMES[name][:3, 3]) @ FRAMES[name][:3, :3]
    belly = part == "Belly"
    way = FRAMES["chest"][:3, 3] - FRAMES["hips"][:3, 3]
    up = ease(((v - FRAMES["hips"][:3, 3]) @ way / (way @ way) - .15) / .75)
    w["chest"] += belly * up
    w["hips"] += belly * (1 - up)
    # Over the shoulders the mantle goes along with the arms, and further down it swings.
    q = seen("chest")
    mossy = np.isin(part, ("Mantle", "Tresses")) * 1.
    bark = {s: part == "BarkShoulder" + WORD[s] for s in SIDE}
    arms = {s: mossy * .55 * ease((q[:, 0] * i - .13) / .15) * ease((q[:, 2] - .10) / .20) + bark[s] * .35 for s, i in SIDE.items()}
    hangs = mossy * ease((.34 - q[:, 2]) / .45) * ease((.10 - q[:, 1]) / .12) * (1 - arms["R"] - arms["L"])
    for s in SIDE:
        w[f"{s}_upper"] += arms[s]
    w["mantle"] += hangs
    w["chest"] += np.maximum(mossy + bark["R"] + bark["L"] - arms["R"] - arms["L"] - hangs, 0)
    # The shroud hangs from the belt.
    q = seen("hips")
    cloth = part == "Shroud"
    low = cloth * ease((.05 - q[:, 2]) / .13)
    front = ease((q[:, 1] + .03 + .10 * q[:, 2]) / .08)
    w["shroud_front"] += low * front
    w["shroud_back"] += low * (1 - front)
    w["hips"] += cloth - low
    return w


def attach(rig, ob, part):
    bones.attach(rig, ob, part, weights)


def make_rig():
    return bones.make_rig({name: (PARENTS[name], m[:3, 3], go(m, at(*ENDS[name]))) for name, m in FRAMES.items()})


# --- Posing ----------------------------------------------------------------

class Pose:
    """What the body does at one moment. As it is made, it stands like the high-detail model.

    Hands are placed from their shoulders, and where hands, elbows and the weapon point is said as if
    its chest looked ahead. `edge` turns the weapon's edge that way, more so the longer it is.
    Feet are placed by their toes: right, forward, up, how far the heel is turned up, and yaw."""

    def __init__(self, **changes):
        self.hips_at, self.hips = at(0, -.115, .815), at(-.55, .05, 0)
        self.chest, self.head = at(-.90, -.14, .03), at(-.13, .13, .16)
        self.hand_R, self.hand_L = at(.25, -.01, -.55), at(-.27, .38, -.46)
        self.elbow_R, self.elbow_L = at(.55, -.80, -.10), at(-.80, -.55, .10)
        self.along, self.edge, self.palm, self.back = at(.74, .50, -.45), at(0, 0, 0), at(.10, .52, -.85), at(-.45, .78, .42)
        self.foot_R, self.foot_L = at(.185, .378, 0, 0, -.16), at(-.230, -.155, 0, 0, .34)
        self.knee_R, self.knee_L = at(.16, 1, 0), at(-.16, 1, 0)  # Seen from the foot.
        self.change(**changes)

    def change(self, **changes):
        for name, value in changes.items():
            setattr(self, name, at(*value))
        return self

    def but(self, **changes):
        other = Pose()
        other.__dict__.update({name: x.copy() for name, x in self.__dict__.items()})
        return other.change(**changes)


def between(t, *some, late={}):
    """A smooth way through (time, pose) pairs. What is `late` comes that many seconds after the rest."""
    made = Pose()
    for name, x in made.__dict__.items():
        now = t - late.get(name, 0)
        setattr(made, name, at(*[keys(now, *[(a, p.__dict__[name][i]) for a, p in some]) for i in range(len(x))]))
    return made


def frames(p, exact=False):
    """Where each bone is. `exact` gives how far each limb falls short too."""
    g, short = {}, {}
    g["hips"] = moved(turned(p.hips[0], p.hips[2], p.hips[1]), p.hips_at)
    g["chest"] = moved(turned(p.chest[0], p.chest[2], p.chest[1]), go(g["hips"], LOINS))
    g["head"] = moved(turned(p.head[0], p.head[2], p.head[1]), go(g["chest"], ATLAS))
    ahead = turned(0, 0, p.chest[1])
    for s, i in SIDE.items():
        top = go(g["chest"], SOCKETS[s])
        wrist = top + ahead @ getattr(p, "hand_" + s)
        pole = ahead @ getattr(p, "elbow_" + s)
        way = wrist - top
        far = np.linalg.norm(way)
        short[s + " hand"] = max(far - (UPPER + FORE) * .998, 0)
        wrist = top + way * min(1, (UPPER + FORE) * .998 / far)
        elbow = knee(top, wrist, UPPER, FORE, pole)
        front = -unit(pole - unit(way) * (pole @ unit(way)))
        g[s + "_upper"], g[s + "_fore"] = frame_of(top, top - elbow, front), frame_of(elbow, elbow - wrist, front)
        if s == "L":
            g["L_hand"] = frame_of(wrist, -(ahead @ p.palm), ahead @ p.back)
        else:  # The handle lies across the palm, so the way it points sets the hand.
            along = unit(ahead @ p.along)
            up = unit(elbow - wrist + at(0, 0, .02)) - ahead @ p.edge
            up = unit(up - along * (up @ along))
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = -along, np.cross(up, -along), up, wrist
            g["R_hand"] = m
        x, y, z, heel, yaw = getattr(p, "foot_" + s)
        turn = turned(0, 0, yaw)
        tilt = turn @ turned(-heel)
        ankle = at(x, y, z) - tilt @ TOE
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


def swing(a, b):
    """The shortest turn from one way to another."""
    a, b = unit(a), unit(b)
    axis, c = np.cross(a, b), a @ b
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + k + k @ k / max(1 + c, 1e-6)


FINE = 12  # Steps in a frame, for what swings.


def trailing(track, step, loops, speed=0.):
    """Adds what the bones pull along: the mantle on a spring, and the shroud in front and behind like
    pendulums that the legs push away. `step` is how many seconds there are between frames."""
    n = len(track) - 1
    rounds = 4 if loops else 3  # The first are for it to settle: in the first pose, unless it goes round.
    hung = {"mantle": ("chest", NECK, TAIL), **{name: ("hips", WAIST[name], HEMS[name]) for name in WAIST}}
    for name, (parent, top, end) in hung.items():
        long, dt = np.linalg.norm(end - top), step / FINE
        x = v = across = None
        for i in range(rounds * n + 1):
            here, after = [track[k % n if loops else min(max(k - (rounds - 1) * n, 0), n)] for k in (i, i + 1)]
            pin, away = go(here[parent], top), here[parent][:3, :3] @ (end - top)
            if x is None:
                x, v = pin + (away if name == "mantle" else at(0, 0, -long)), at(0, 0, 0)
            d = unit(x - pin)
            if i >= (rounds - 1) * n:
                m = moved(swing(away, d) @ here[parent][:3, :3], pin)
                if name != "mantle":  # On the ground, cloth lies flat.
                    flat = np.cross(d, unit(np.cross(at(0, 0, 1), d) + at(1e-6, 0, 0)))
                    was = m[:3, 1] if across is None else across
                    flat = flat if flat @ was > 0 else -flat
                    across = unit(m[:3, 1] + (flat - m[:3, 1]) * ease((.42 - pin[2]) / .24))
                    m[:3, :3] = swing(m[:3, 1], across) @ m[:3, :3]
                track[i - (rounds - 1) * n][name] = m
            for k in range(FINE):
                share = (k + 1) / FINE
                m = here[parent] + (after[parent] - here[parent]) * share
                was, pin = pin, go(m, top)
                away = m[:3, :3] @ (end - top)
                if name == "mantle":
                    pull = 420 * (pin + away - x) - 13 * (v - (pin - was) / dt) + at(0, 0, -2)
                else:
                    pull = at(0, 0, -9.8) - 2.2 * (v - (pin - was) / dt * .4) - at(0, 1.3 * speed, 0)
                v = v + pull * dt
                old, x = x, x + v * dt
                if name == "mantle":  # It can't lift far, and even less sink into the back.
                    d, a = unit(x - pin), unit(away)
                    most = np.where((d - a) @ m[:3, 1] > 0, .10, .42)
                    off = np.linalg.norm(d - a)
                    d = unit(a + (d - a) * min(1, most / max(off, 1e-6)))
                else:
                    d = pushed(unit(x - pin), pin, m, here, after, share, 1 if name == "shroud_front" else -1)
                x = pin + d * long
                x[2] = max(x[2], .05)
                v = (x - old) / dt
        if loops:
            track[n][name] = track[0][name]
    return track


def pushed(d, pin, hips, here, after, share, side):
    """A way to hang that is in front of both thighs, or behind them, though not as far as their knees:
    it lies over them, and then drops."""
    ahead = unit(hips[:3, 1] * [1, 1, 0])
    if np.linalg.norm(hips[:3, 1] * [1, 1, 0]) < .3:
        return d
    lean = np.arctan2(d @ ahead * side, -d[2])
    for s in SIDE:
        q = (here[s + "_shin"] + (after[s + "_shin"] - here[s + "_shin"]) * share)[:3, 3] - pin
        if q[2] < .05:
            lean = max(lean, np.arctan2(q @ ahead * side, .12 - q[2]) * .72)
    across = d - ahead * (d @ ahead)
    across[2] = 0
    lean = min(lean, 1.2)
    return unit(ahead * side * np.sin(lean) + at(0, 0, -1) * np.cos(lean) + across * .6)


# --- Falling ---------------------------------------------------------------

# Balls that stand for each bone when it hits the ground or another: where, seen from the bone, and how large.
# The last ones of the right hand are the weapon.
BALLS = {
    "hips": [(-.10, .03, .06, .055), (.10, .03, .06, .055), (0, -.06, .05, .055), (-.05, .02, -.08, .035), (.05, .02, -.08, .035), (0, .15, -.03, .03), (.04, .02, .15, .03),
             (-.14, .08, .02, .02), (.14, .08, .02, .02)],
    "chest": [(-.09, .13, .24, .06), (.09, .13, .24, .06), (-.10, .12, .06, .07), (.10, .12, .06, .07), (0, -.02, -.02, .05), (-.20, -.12, .30, .13), (.20, -.12, .30, .13),
              (0, -.16, .22, .13), (0, -.17, .06, .10), (-.30, .06, .28, .09), (.30, .06, .28, .09)],
    "head": [(0, .02, .08, .10), (0, .08, -.03, .045), (0, -.07, .09, .11), (-.17, -.03, .22, .02), (.17, -.03, .22, .02), (-.24, .0, .38, .015), (.24, .0, .38, .015)],
    "thigh": [(0, 0, -.02, .045), (0, 0, -.21, .075), (0, 0, -.40, .06)],
    "shin": [(0, .055, .045, .055), (0, .01, -.20, .065), (0, 0, -.40, .045)],
    "foot": [(0, -.09, -.06, .035), (0, .19, -.07, .015), (.045, .08, -.08, .02), (-.045, .08, -.08, .02), (0, .0, .0, .03)],
    "upper": [(0, 0, 0, .05), (0, 0, -.15, .055), (0, 0, -.34, .045)],
    "fore": [(0, 0, 0, .035), (0, 0, -.11, .045), (0, 0, -.32, .05)],
    "L_hand": [(0, -.01, -.03, .03), (.0, -.03, -.18, .025), (.06, -.03, -.09, .02), (-.03, -.03, -.17, .02)],
    "R_hand": [(0, -.02, -.06, .04), (-.62, -.036, -.13, .012), (-.66, -.036, -.27, .012), (-.50, -.036, -.24, .012), (-.45, -.036, -.05, .015), (.18, -.045, -.095, .035)],
}
MASSES = {"hips": 3., "chest": 6., "head": 2.2, "thigh": 1.4, "shin": 1.1, "foot": .6, "upper": .9, "fore": .8, "L_hand": .5, "R_hand": 1.4}
BODIES = [name for name in FRAMES if name not in ("mantle", *WAIST)]
TIES = {"chest": ("hips", LOINS * .5), "head": ("chest", ATLAS),
        **{f"{s}_upper": ("chest", SOCKETS[s]) for s in SIDE}, **{f"{s}_fore": (f"{s}_upper", at(0, 0, -UPPER)) for s in SIDE},
        **{f"{s}_hand": (f"{s}_fore", at(0, 0, -FORE)) for s in SIDE}, **{f"{s}_thigh": ("hips", HIP * [i, 1, 1]) for s, i in SIDE.items()},
        **{f"{s}_shin": (f"{s}_thigh", at(0, 0, -THIGH)) for s in SIDE}, **{f"{s}_foot": (f"{s}_shin", at(0, 0, -SHIN)) for s in SIDE}}


def tilted(w):
    """Small turns, as matrices."""
    m = np.zeros((len(w), 3, 3))
    m[:, 0, 1], m[:, 0, 2], m[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    m -= m.transpose(0, 2, 1)
    return np.eye(3) + m + m @ m / 2


def falling(before, start, step, count, lets_go, stays, limp, calm, lies, push={}, rate=3600):
    """Lets the bones fall from a pose, as fast as they moved since the one `step` seconds before, and gives a
    pose for each of `count` frames. `lets_go` has when each comes loose from the next, if it does. Up to
    `stays` the rest is held where it was, from then on until `limp` ever less keeps it in its pose, and
    from `calm` on it comes to rest. `lies` has which way of a bone ends up, how strongly, and from when on, `push` a speed and a spin
    that bones get as they are let go."""
    of = lambda name, table: table[name if name in table else name[2:]]
    names, n = BODIES, len(BODIES)
    number = {name: i for i, name in enumerate(names)}
    balls = [np.array(of(name, BALLS)) for name in names]
    middle = np.array([b[:, :3].mean(0) for b in balls])
    mass = np.array([of(name, MASSES) for name in names])
    inert = mass * np.array([(((b[:, :3] - c) ** 2).sum(1) + b[:, 3] ** 2).mean() for b, c in zip(balls, middle)])
    body = np.repeat(np.arange(n), [len(b) for b in balls])
    spots, sizes = np.vstack([b[:, :3] - c for b, c in zip(balls, middle)]), np.concatenate([b[:, 3] for b in balls])
    heavy = mass[body] / np.array([len(b) for b in balls])[body]
    turn = np.array([start[name][:3, :3] for name in names])
    place = np.array([go(start[name], c) for name, c in zip(names, middle)])
    speed = (place - np.array([go(before[name], c) for name, c in zip(names, middle)])) / step
    off = np.array([start[name][:3, :3] @ before[name][:3, :3].T for name in names])
    spin = np.stack([off[:, 2, 1] - off[:, 1, 2], off[:, 0, 2] - off[:, 2, 0], off[:, 1, 0] - off[:, 0, 1]], 1) / 2 / step
    was, stood_so, sway, reel = place.copy(), turn.copy(), speed.copy(), spin.copy()
    free = np.full(n, float(stays))
    for name in names[1:]:
        free[number[name]] = min(lets_go.get(name, stays), free[number[TIES[name][0]]])
    rises, wants = np.array([number[name] for name in lies]), np.array([unit(at(*way)) for way, _, _ in lies.values()])
    strong, since = np.array([(much, begins) for _, much, begins in lies.values()]).T
    child = np.array([number[c] for c in TIES])
    parent = np.array([number[p] for p, _ in TIES.values()])
    hook_b = np.array([p for _, p in TIES.values()]) - middle[parent]
    # The other end of the tie, wherever it is as they start.
    hook_a = np.array([start[c][:3, :3].T @ (go(start[p], q) - start[c][:3, 3]) for c, (p, q) in TIES.items()]) - middle[child]
    held = turn[parent].transpose(0, 2, 1) @ turn[child]
    loose = np.array([lets_go.get(c, 1e9) for c in TIES])
    light = np.minimum(mass[child], mass[parent])
    lighter = np.minimum(inert[child], inert[parent])
    near = set(zip(child, parent)) | set(zip(parent, child))
    apart = np.array([[a < b and (a, b) not in near for b in body] for a in body])
    first, second = np.nonzero(apart)
    reach = sizes[first] + sizes[second]
    made, end = [], (count - 1) / FPS
    for i in range(round((count - 1) / FPS * rate) + 1):
        t = i / rate
        dt = (1 - .98 * ease((t - end + .35) / .33)) / rate  # Its time runs out, so that it ends still.
        for name, (v_, w_) in push.items():
            if t <= free[number[name]] < t + 1 / rate:
                speed[number[name]] += v_
                spin[number[name]] += w_
        if i % (rate // FPS) == 0:
            made.append({name: moved(turn[k], place[k] - turn[k] @ middle[k]) for k, name in enumerate(names)})
        force, twist = mass[:, None] * at(0, 0, -9.8), np.zeros((n, 3))
        arm = np.einsum("nij,nj->ni", turn[body], spots)
        p, v = place[body] + arm, speed[body] + np.cross(spin[body], arm)
        push_ = np.zeros_like(p)
        # The ground holds up, and drags.
        deep = np.maximum(sizes - p[:, 2], 0)
        up = np.where(deep > 0, np.maximum(heavy * (80000 * deep - 260 * v[:, 2]), 0), 0)
        along = v * [1, 1, 0]
        push_ -= along * (np.minimum(.75 * up / np.maximum(np.linalg.norm(along, axis=1), 1e-6), heavy * 200))[:, None]
        push_[:, 2] += up
        # So do other bones.
        gap = p[first] - p[second]
        far = np.linalg.norm(gap, axis=1)
        hit = np.flatnonzero(far < reach)
        if len(hit):
            a, b, way = first[hit], second[hit], gap[hit] / np.maximum(far[hit], 1e-6)[:, None]
            f = way * (np.minimum(heavy[a], heavy[b]) * np.maximum(1500 * (reach[hit] - far[hit]) - 25 * ((v[a] - v[b]) * way).sum(1), 0))[:, None]
            np.add.at(push_, a, f), np.add.at(push_, b, -f)
        np.add.at(force, body, push_), np.add.at(twist, body, np.cross(arm, push_))
        # What ties them together, until it lets go.
        a, b = np.einsum("nij,nj->ni", turn[child], hook_a), np.einsum("nij,nj->ni", turn[parent], hook_b)
        tie = np.clip((loose - t) / .08, 0, 1) * light
        pull = (9000 * (place[parent] + b - place[child] - a)
                - 90 * (speed[child] + np.cross(spin[child], a) - speed[parent] - np.cross(spin[parent], b))) * tie[:, None]
        np.add.at(force, child, pull), np.add.at(force, parent, -pull)
        np.add.at(twist, child, np.cross(a, pull)), np.add.at(twist, parent, np.cross(b, -pull))
        keep = np.clip((free - t) / .05, 0, 1)[:, None]
        fades = np.exp(-5 * t) * dt
        was, stood_so = was + sway * fades, tilted(reel * fades) @ stood_so
        force += (500 * (was - place) - 30 * speed) * mass[:, None] * keep
        off = stood_so @ turn.transpose(0, 2, 1)
        twist += (np.stack([off[:, 2, 1] - off[:, 1, 2], off[:, 0, 2] - off[:, 2, 0], off[:, 1, 0] - off[:, 0, 1]], 1) * 250 - 25 * spin) * inert[:, None] * keep
        up = np.einsum("nij,nj->ni", turn[rises], wants)
        lift = (strong * ease((t - since) / .3))[:, None]
        twist[rises] += (np.cross(up, at(0, 0, 1)) * lift - spin[rises] * lift * .07) * inert[rises, None]
        firm = np.clip((limp - t) / max(limp - stays, 1e-6), 0, 1) ** 2
        off = turn[child] @ (turn[parent] @ held).transpose(0, 2, 1)
        bend = -np.stack([off[:, 2, 1] - off[:, 1, 2], off[:, 0, 2] - off[:, 2, 0], off[:, 1, 0] - off[:, 0, 1]], 1) / 2
        bend = (bend * 260 * firm - (4 + 14 * firm) * (spin[child] - spin[parent])) * (lighter * np.minimum(tie / light, 1))[:, None]
        np.add.at(twist, child, bend), np.add.at(twist, parent, -bend)
        slow = np.exp(-dt * (.3 + 45 * ease((t - calm) / .35)))
        speed = (speed + force / mass[:, None] * dt) * slow
        spin = (spin + twist / inert[:, None] * dt) * slow * np.exp(-dt * 1.2)
        place = place + speed * dt
        turn = tilted(spin * dt) @ turn
        if i % 16 == 0:
            x = turn[:, :, 0] / np.linalg.norm(turn[:, :, 0], axis=1, keepdims=True)
            y = turn[:, :, 1] - x * (x * turn[:, :, 1]).sum(1, keepdims=True)
            y /= np.linalg.norm(y, axis=1, keepdims=True)
            turn = np.stack([x, y, np.cross(x, y)], 2)
    return made


# --- Clips -----------------------------------------------------------------

def loop(t, length, *points):
    """A smooth curve through (time, value) points that ends as it begins."""
    before, after = [(a - length, b) for a, b in points], [(a + length, b) for a, b in points]
    return keys(t, *before, *points, *after)


def snaps(t, length, *points, quick=.09):
    """Holds each value until it jumps to the next, in a loop."""
    held = []
    for i, (a, b) in enumerate(points):
        held += [(a, points[i - 1][1]), (a + quick, b)]
    return loop(t, length, *held)


def step(u, phase, down, stride, lift, heel, kick):
    """A foot in a cycle: forward, up and heel. On the ground it moves back as fast as the
    body goes forward."""
    q, reach = (u - phase) % 1.0, stride * down
    if q < down:
        s = q / down
        return reach * (.5 - s), 0., heel * (.22 * (1 - ease(s / .3)) + ease((s - .50) / .50))
    s = (q - down) / (1 - down)
    # It leaves and lands at the speed of the ground, so that it neither jerks nor stubs.
    speed = -stride * (1 - down)
    forward = (2*s**3 - 3*s**2 + 1) * -reach / 2 + (s**3 - 2*s**2 + s) * speed + (3*s**2 - 2*s**3) * reach / 2 + (s**3 - s**2) * speed
    return forward, lift * np.sin(np.pi * s ** .80) ** 1.2, keys(s, (0, heel), (.22, heel + kick), (.70, .10), (1, heel * .22))


def idle(t):  # 4 seconds, a loop.
    p, u = Pose(), t / 4
    shiver = lambda when, long: np.sin(TAU * 11 * (t - when)) * max(0, 1 - abs(t - when - long / 2) * 2 / long)
    sway = wave(u)
    p.hips_at += at(.030 * sway, .015 * wave(u, .2), -.030 + .010 * wave(u * 2, .1))
    p.hips += at(.02 * wave(u * 2), .05 * sway, .03 * sway)
    p.chest += at(-.05 + .035 * wave(u * 3, .1), snaps(t, 4, (.6, .16), (1.9, -.17), (3.1, .02), quick=.16), .05 * wave(u, .3) + .02 * shiver(2.5, .35))
    look = snaps(t, 4, (.5, .55), (1.15, .30), (1.8, -.45), (2.45, -.60), (3.0, .05), (3.6, .12))
    p.head = at(-.10 + snaps(t, 4, (.5, .10), (1.8, -.16), (3.0, 0.)) + .02 * wave(u * 3, .2), .05 + look,
                .10 + snaps(t, 4, (.8, .42), (1.8, .05), (2.2, -.46), (3.05, .0), quick=.12) + .05 * shiver(1.3, .3) + .05 * shiver(3.3, .3))
    # The free hand comes up and opens, and drops again.
    up = loop(t, 4, (0, 0), (.9, 0), (1.25, 1), (2.3, .85), (2.6, 0), (3.2, .0))
    p.hand_L += at(-.03, .06, .17) * up + at(.010, .012, .008) * shiver(1.6, .4) + at(0, .01, .012 * wave(u * 3))
    p.palm = p.palm * (1 - up) + unit(at(.35, .80, .15)) * up
    p.back = p.back * (1 - up) + unit(at(-.75, .15, -.65)) * up
    p.hand_R += at(.01 * wave(u, .6), .02 * wave(u * 2, .4), .012 * wave(u * 3, .5) + .015 * shiver(2.6, .3))
    p.along += at(0, .10 * wave(u, .4), .06 + .10 * wave(u * 2, .1) + .05 * shiver(2.6, .3))
    return p


CROUCH = Pose(hips_at=(.02, -.14, .690), hips=(-.70, -.12, 0), chest=(-1.02, -.42, .05), head=(-.02, .10, .06),
              hand_R=(.30, -.36, -.12), elbow_R=(.75, -.55, -.35), along=(.34, -.42, .84), hand_L=(-.12, .52, -.22), elbow_L=(-.85, -.20, -.30),
              palm=(.25, .90, -.10), back=(-.35, .20, .90), foot_R=(.215, -.110, 0, .12, -.42), foot_L=(-.185, .400, 0, 0, .10))


def ready(t):  # 1.6 seconds, a loop: an enemy is in reach.
    p, u = CROUCH.but(), t / READY
    # It shifts from foot to foot, with a dip each time, and its shoulders lag behind.
    p.hips_at += at(.060 * wave(u), .035 * wave(u, .3), .030 * wave(u * 2, .1))
    p.hips += at(.04 * wave(u * 2, .1), .09 * wave(u, .1), .08 * wave(u))
    p.chest += at(.08 * wave(u * 2, .2), .16 * wave(u, .17), .09 * wave(u, .07))
    p.head += at(.03 * wave(u * 2, .3), .05 * wave(u, .6), snaps(t, READY, (.35, .24), (1.05, -.18), quick=.12))
    p.hand_R += at(.02 * wave(u, .3), .04 * wave(u, .2), .045 * wave(u * 2, .4))
    p.along += at(.12 * wave(u, .4), .18 * wave(u * 2, .5), 0)
    p.hand_L += at(.04 * wave(u, .5), .06 * wave(u * 2, .1), .06 * wave(u, .8))
    p.palm += at(0, .2 * wave(u * 2, .3), .2 * wave(u, .3))
    p.foot_R[3] += .10 * wave(u, .25)
    return p


def beat(u, late, times=1):
    return np.cos(TAU * times * (u - late))


def walk(u):
    p = Pose()
    # A limp: it falls onto its right foot, and drags that along.
    p.hips_at = at(.042 * beat(u, .80), -.13 + .025 * beat(u, .15, 2), .728 + .018 * beat(u, .32, 2) - .034 * beat(u, .70))
    p.hips = at(-.60 + .04 * beat(u, .1, 2), -.16 * beat(u, .05), .13 * beat(u, .72))
    p.chest = at(-1.00 - .10 * beat(u, .74) + .03 * beat(u, .2, 2), .22 * beat(u, .08), -.05 * beat(u, .76) + .04 * beat(u, .1, 2))
    p.head = at(-.05 + .08 * beat(u, .60, 2) + .06 * beat(u, .30), .08 * beat(u, .3), .10 + .16 * beat(u, .85))
    y, z, heel = step(u, .0, .56, WALK, .13, .55, .50)
    p.foot_L = at(-.165, y + .06, z, heel, .12)
    y, z, heel = step(u, .53, .60, WALK, .075, .75, .15)
    p.foot_R = at(.170, y + .02, z, heel, -.26)
    p.hand_L = at(-.17 - .03 * beat(u, .5), .22 + .22 * beat(u, .54), -.49 + .08 * beat(u, .54) + .02 * beat(u, .04))
    p.palm, p.back = at(.10, .45 + .25 * beat(u, .62), -.88), at(-.45, .80, .40)
    p.hand_R = at(.20, .10 + .10 * beat(u, .04), -.545 + .02 * beat(u, .72))
    p.along = at(.52, .74, -.23 + .10 * beat(u, .15))
    return p


def run(u):
    p = Pose()
    down = .27
    p.hips_at = at(.018 * beat(u, .14), -.10 + .03 * beat(u, .30, 2), .690 + .045 * beat(u, .41, 2))
    p.hips = at(-.86 - .07 * beat(u, .27, 2), -.24 * beat(u, .02), .09 * beat(u, .14))
    p.chest = at(-1.27 - .08 * beat(u, .20, 2), .26 * beat(u, .04), -.10 * beat(u, .16))
    p.head = at(.02 + .12 * beat(u, .08, 2), .04 * beat(u, .1), .07 * beat(u, .3))
    for s, phase in ("L", .0), ("R", .5):
        y, z, heel = step(u, phase, down, RUN, .20, .75, .95)
        p.change(**{"foot_" + s: (SIDE[s] * .125, y - .03, z, heel, -SIDE[s] * .06)})
    # The free hand claws its way forwards, and the weapon trails.
    p.hand_L = at(-.16 - .06 * beat(u, .75), .16 + .44 * beat(u, .52), -.34 + .16 * beat(u, .42))
    p.elbow_L = at(-.90, -.35, .25)
    p.palm, p.back = at(.12, .55 + .55 * beat(u, .60), -.60 + .35 * beat(u, .45)), at(-.35, .70, .62)
    p.hand_R = at(.27, -.30 + .13 * beat(u, .04), -.40 + .05 * beat(u, .30, 2))
    p.elbow_R = at(.80, -.30, .45)
    p.along = at(.20 + .10 * beat(u, .2), -.95, .02 + .16 * beat(u, .44, 2))
    return p


def strike(t):  # Over the head, and down in front with all its weight.
    p, h = ready(0), STRIKE_HIT
    up = p.but(hips_at=(.0, -.08, .775), hips=(-.45, -.10, 0), chest=(-.55, -.30, -.04), head=(-.05, .02, .05), hand_R=(.10, -.10, .50),
               elbow_R=(.85, .10, .15), along=(.10, -.80, .50),
               hand_L=(-.14, .42, .10), foot_L=(-.185, .52, .11, .25, .06), foot_R=(.215, -.110, 0, .30, -.42))
    over = up.but(hips_at=(-.02, .10, .700), hips=(-.70, .05, 0), chest=(-.95, .05, -.02), hand_R=(-.02, .42, .32), along=(.02, .35, .92), edge=(0, .8, -.2),
                  hand_L=(-.24, .25, -.25),
                  foot_L=(-.185, .70, .0, 0, .05), foot_R=(.215, -.110, 0, .60, -.42))
    lands = over.but(hips_at=(-.03, .24, .600), hips=(-.95, .22, 0), chest=(-1.25, .38, 0), head=(-.08, .02, -.10), hand_R=(-.10, .55, -.26),
                     elbow_R=(.75, -.10, .20), along=(-.02, .97, -.10), edge=(0, 0, -.9),
                     hand_L=(-.36, -.22, -.30), palm=(-.1, .1, -.9), back=(-.8, .3, .1), foot_R=(.215, -.110, 0, .85, -.42))
    ends = lands.but(hips_at=(-.03, .27, .575), chest=(-1.36, .46, 0), head=(-.02, .0, -.16), hand_R=(-.13, .48, -.36), along=(-.10, .95, -.14))
    back = p.but(hips_at=(.0, -.02, .665), hips=(-.76, -.04, 0), chest=(-1.12, -.10, 0), hand_R=(.26, .02, -.46), along=(.55, .55, .15),
                 foot_L=(-.185, .52, .05, .25, .08), foot_R=(.215, -.110, 0, .35, -.42))
    return between(t, (0, p), (.13, up), (h - .08, over), (h, lands), (h + .08, ends), (.56, back), (STRIKE, p), late={"head": -.02, "hand_L": .02})


def sweep(t):  # Drawn back across its chest, and out: a slash with the back of the hand.
    p, h = ready(0), SWEEP_HIT
    drawn = p.but(hips_at=(-.03, -.08, .660), hips=(-.74, .22, 0), chest=(-1.05, .62, .10), head=(-.05, -.02, .20), hand_R=(-.40, .34, -.12),
                  elbow_R=(.35, .70, .10), along=(-.85, .0, .45),
                  hand_L=(-.20, .10, -.40), elbow_L=(-.9, -.5, 0), palm=(.10, .35, -.90), back=(-.50, .75, .30), foot_L=(-.185, .50, .05, .20, .10))
    comes = drawn.but(hips_at=(.0, .10, .640), hips=(-.80, .08, 0), chest=(-1.12, .28, .0), hand_R=(-.22, .55, -.08), elbow_R=(.75, .20, .10),
                      along=(-.80, .56, .05), edge=(.7, .8, .3), foot_L=(-.185, .66, .0, 0, .10))
    lands = comes.but(hips_at=(.03, .20, .630), hips=(-.84, -.10, 0), chest=(-1.15, -.12, -.06), head=(-.05, .05, -.05), hand_R=(.14, .60, -.12),
                      elbow_R=(.75, -.15, .35), along=(-.12, 1., -.02), edge=(1.5, .2, .1),
                      hand_L=(-.34, -.18, -.25), palm=(.10, .15, -1.), back=(-.70, .60, .10), foot_R=(.215, -.110, 0, .60, -.42))
    ends = lands.but(hips_at=(.05, .20, .625), chest=(-1.12, -.55, -.12), head=(-.03, .12, -.12), hand_R=(.52, .20, -.12), elbow_R=(.55, -.75, .10),
                     along=(.95, -.05, .10), edge=(.3, -.7, .0), hand_L=(-.42, -.10, -.18))
    back = p.but(hips_at=(.04, .02, .655), chest=(-1.05, -.60, 0), hand_R=(.44, -.20, -.18), along=(.75, -.50, .45), foot_L=(-.185, .52, .05, .25, .10),
                 foot_R=(.215, -.110, 0, .25, -.42))
    aside = p.but(hips=(-.72, .04, 0), chest=(-1.02, .10, .08), hand_R=(.26, .36, .02), elbow_R=(.90, .10, .10), along=(.20, -.08, .95),
                  hand_L=(-.18, .30, -.32), foot_L=(-.185, .42, .03, .15, .10))
    return between(t, (0, p), (.09, aside), (.18, drawn), (h - .055, comes), (h, lands), (h + .09, ends), (.53, back), (SWEEP, p),
                   late={"head": -.03, "hand_L": .02})


def down(t):  # 1 second: ridden down, flat on its back, and up again.
    p = ready(0)
    hit = p.but(hips_at=(.02, -.26, .560), hips=(.25, -.10, .05), chest=(-.10, -.30, .15), head=(-.55, .0, -.20), hand_R=(.35, .35, .10),
                along=(.45, .35, .85), hand_L=(-.30, .48, .15),
                foot_L=(-.20, .62, .16, -.20, .10), foot_R=(.21, .15, .05, .10, -.30))
    flat = p.but(hips_at=(.02, -.42, .240), hips=(1.15, -.05, .05), chest=(1.30, -.10, .08), head=(1.15, .0, .25), hand_R=(.48, .10, -.06),
                 elbow_R=(.8, -.3, -.3), along=(.60, -.70, .02),
                 hand_L=(-.50, -.25, -.12), elbow_L=(-.6, .6, -.4), palm=(-.7, -.6, .0), back=(.0, .1, .9), foot_L=(-.26, .42, .34, -.60, .30), foot_R=(.24, .30, .26, -.40, -.25))
    thud = flat.but(hips_at=(.02, -.46, .265), hips=(1.10, -.05, .05), chest=(1.20, -.10, .05), head=(1.05, .0, .20), foot_L=(-.26, .22, .05, .0, .30),
                    foot_R=(.24, .28, .08, 0, -.25), hand_L=(-.48, -.20, -.02))
    # It throws itself forwards onto its free hand, and gets its feet under it.
    sits = flat.but(hips_at=(-.05, -.42, .215), hips=(.30, .25, -.10), chest=(-.35, .35, -.15), head=(-.05, .0, -.05), hand_R=(.32, .32, -.22),
                    elbow_R=(.8, -.5, 0), along=(.55, .60, .30),
                    hand_L=(-.30, -.16, -.36), elbow_L=(-.7, -.4, .3), palm=(-.2, -.35, -.9), back=(-.2, .9, -.3), foot_L=(-.22, .20, .0, .15, .30), foot_R=(.23, .16, .0, .30, -.30))
    crawls = sits.but(hips_at=(-.04, -.25, .420), hips=(-.85, .20, -.05), chest=(-1.35, .20, -.05), head=(.10, .05, .10), hand_R=(.32, .10, -.42),
                      along=(.60, .65, .04),
                      hand_L=(-.20, .40, -.30), palm=(.0, .45, -.85), back=(-.3, .8, .4), foot_L=(-.20, .30, .03, .30, .20), foot_R=(.22, -.05, .02, .60, -.40))
    return between(t, (0, p), (.10, hit), (.25, flat), (.35, thud), (.44, flat.but(hips_at=(.02, -.45, .235), foot_L=(-.25, .20, 0, 0, .30),
                                                                                   foot_R=(.24, .22, 0, 0, -.25))), (.62, sits), (.80, crawls), (1., p),
                   late={"head": .03, "hand_R": .02, "hand_L": .02})


def die():
    """It reels, and the roots let go: first of an arm, then of all the rest."""
    p = Pose()
    reels = p.but(hips_at=(.0, -.19, .775), hips=(-.28, .15, .05), chest=(-.30, .30, .12), head=(.50, .35, .30), hand_R=(.42, .15, -.30),
                  along=(.65, .55, .10), hand_L=(-.45, .30, -.05),
                  palm=(-.4, .8, .1), back=(-.4, .1, .9))
    sways = reels.but(hips_at=(.03, -.13, .770), hips=(-.45, .10, .08), chest=(-.62, .05, .16), head=(-.10, -.10, .45), hand_R=(.40, .22, -.42),
                      hand_L=(-.36, .30, -.34))
    n = 9
    made = [frames(between(i / FPS, (0, p), (.12, reels), (.40, sways), late={"head": .03})) for i in range(n + 1)]
    fell = falling(made[-2], made[-1], 1 / FPS, round(DIE * FPS) - n + 1,
                   {"L_fore": .03, "R_hand": .16, "head": .27, "L_hand": .35, "R_fore": .42, "L_shin": .50, "R_foot": .52, "R_thigh": .55, "L_upper": .48}, .28, .62, 1.05,
                   {"chest": ((0, -1, .15), 90, .38), "head": ((0, 1, .2), 90, .38)},
                   {"head": ((-.5, 1.0, .5), (-4., .5, 1.)), "chest": ((.1, .5, 0), (-2.5, 0, .4)), "hips": ((0, -.2, 0), (0, 0, 0)), "L_fore": ((-.3, .2, 0), (2., 2., 0)), "R_hand": ((.3, 0, 0), (0, 2., 1.))})
    return made[:-1] + fell


def tumble():
    """Killed as it runs: it pitches over its own feet, rolls over a shoulder, and slides to a stop on its chest."""
    p = run(.30)
    trips = p.but(hips_at=(.02, .62, .700), hips=(-1.25, -.15, .05), chest=(-1.75, -.10, -.05), head=(-1.5, .0, .10), hand_L=(-.22, .50, -.30),
                  elbow_L=(-.9, -.1, .2), palm=(.0, .4, -.9), back=(-.3, .9, .3),
                  hand_R=(.35, .20, -.35), elbow_R=(.9, -.1, .2), along=(.95, -.10, .30), foot_R=(.12, .02, .06, 1.0, -.06), foot_L=(-.14, -.10, .30, 1.9, .06))
    dives = trips.but(hips_at=(.03, 1.32, .800), hips=(-2.15, -.25, .15), chest=(-2.75, -.35, .25), head=(-4.0, -.20, .20), hand_L=(-.30, .30, -.30),
                      hand_R=(.42, .10, -.20), along=(.75, .55, .30),
                      foot_R=(.15, .62, .72, 2.4, -.06), foot_L=(-.16, .68, .95, 2.6, .06), knee_R=(.25, .6, -.8), knee_L=(-.25, .6, -.8))
    over = dives.but(hips_at=(.05, 2.02, .600), hips=(-3.55, -.25, .20), chest=(-4.25, -.30, .20), head=(-5.1, -.15, .10), hand_L=(-.40, .25, .05),
                     palm=(-.8, .5, -.2), hand_R=(.48, .15, .05), along=(.8, .5, .2),
                     foot_R=(.17, 2.15, .98, 3.9, -.10), foot_L=(-.18, 2.05, .82, 4.0, .10), knee_R=(.3, -.6, .7), knee_L=(-.3, -.6, .7), elbow_L=(-.9, .3, -.2), elbow_R=(.9, .3, -.2))
    rolls = over.but(hips_at=(.05, 2.55, .330), hips=(-4.85, -.15, .10), chest=(-5.45, -.20, .10), head=(-5.7, -.05, .0), hand_L=(-.42, .32, -.05),
                     hand_R=(.45, .30, -.05),
                     foot_R=(.19, 2.98, .20, 5.6, -.15), foot_L=(-.20, 2.86, .12, 5.8, .15), knee_R=(.3, .2, 1.), knee_L=(-.3, .2, 1.))
    kneels = rolls.but(hips_at=(.03, 2.92, .380), hips=(-6.75, .0, .05), chest=(-7.25, -.05, .10), head=(-6.6, .10, .10), hand_L=(-.35, .45, -.05),
                       hand_R=(.42, .42, -.05), elbow_L=(-.9, -.3, .2), elbow_R=(.9, -.3, .2),
                       palm=(-.20, .95, -.20), back=(-.20, .10, .95),
                       foot_R=(.25, 2.78, .0, 6.9, -.3), foot_L=(-.25, 2.66, .0, 7.1, .3), knee_R=(.25, 1., .2), knee_L=(-.25, 1., .2))
    n = 20
    made = [frames(between(i / FPS, (-.1, p.but(hips_at=p.hips_at - at(0, .6, 0))), (0, p), (.11, trips), (.24, dives), (.37, over), (.50, rolls),
                           (.66, kneels), (.78, kneels.but(hips_at=(.03, 3.10, .30), chest=(-7.7, -.05, .12)))))
            for i in range(n + 1)]
    fell = falling(made[-2], made[-1], 1 / FPS, round(TUMBLE * FPS) - n + 1, {}, 0, .5, .34,
                   {"chest": ((.15, -1, .1), 90, .1), "head": ((-.20, -.40, 1), 500, -.3)},
                   {"R_foot": ((4., 0, 0), (0, 0, 0)), "L_foot": ((-1.5, 0, 0), (0, 0, 0))})
    return made[:-1] + fell


READY, DIE, TUMBLE = 1.6, 1.9, 1.5
# Name: the pose at a time, or all of them, how many seconds, whether it repeats, and for the gaits how fast it usually goes, in metres
# per second. Those are one cycle in one second.
CLIPS = {
    "die": (die, DIE, False, None),
    "down": (down, 1.0, False, None),
    "idle": (idle, 4.0, True, None),
    "ready": (ready, READY, True, None),
    "run": (run, 1.0, True, 7.),
    "strike": (strike, STRIKE, False, None),
    "sweep": (sweep, SWEEP, False, None),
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
    return trailing(track, {"run": RUN, "walk": WALK}[clip] / speed / FPS if speed else 1 / FPS, loops, speed or 0.)


def animate(rig):
    clips = {}
    for clip, (_, seconds, _, _) in CLIPS.items():
        track = [{name: Matrix((m @ UNREST[name]).tolist()) for name, m in g.items()} for g in track_of(clip)]
        clips[clip] = lambda t, track=track: track[round(t * FPS)], seconds
    bones.animate(rig, clips, lambda moves: moves)
