"""How a Mossbound stands: a frame for each joint. The parts are built in the frame of the joint that moves them.

In each frame +Z runs back along the limb, towards the body, and +Y is the front of it: of a shin, the
crest, and of a hand, its back. Metres.
"""

import numpy as np

from kit import unit
from shapes import SIDES, at, turned

THIGH, SHIN, UPPER, FORE = .415, .400, .345, .325
ANKLE = .082  # How high above the ground it is.
ATLAS = at(0, .088, .430)  # Where the skull sits, seen from the chest.
SHOULDER = at(.222, .062, .322)  # Of the right arm, seen from the chest.
HIP = at(.098, .012, -.040)  # Seen from the pelvis.
GRIP = at(0, -.036, -.101)  # Where the middle of the handle is, seen from the right hand.

# What a stance is made of. Others change some of it.
STANCE = dict(
    hips=(0, -.115, .815), tilt=.55, lean=.90, twist=-.14, roll=.03,
    head=(-.13, .13, .16),  # Down, to its left, and over to its left, in the world.
    shoulders={"Right": (.012, -.035, -.012), "Left": (.004, .045, -.006)},
    feet={"Right": (.160, .215, -.16), "Left": (-.175, -.310, .34)},  # Where the ankles are, and which way they point.
    hands={"Right": (.510, .090, .610), "Left": (-.500, .480, .700)},
    elbows={"Right": (.55, -.80, -.10), "Left": (-.80, -.55, .10)},
    weapon=(.74, .50, -.45),  # Which way it points.
    palm=(.10, .52, -.85), back=(-.45, .78, .42),  # Which way the open hand points, and its back.
)


def frame_of(origin, up, front):
    """A joint's frame, as a matrix."""
    z = unit(np.array(up, float))
    y = np.array(front, float)
    y = unit(y - z * (y @ z))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = np.cross(y, z), y, z, origin
    return m


def knee(top, end, a, b, pole):
    """Where a limb of two lengths bends, on the side of `pole`."""
    way = end - top
    far = min(np.linalg.norm(way), (a + b) * .999)
    way = unit(way)
    along = (a * a - b * b + far * far) / (2 * far)
    pole = np.array(pole, float)
    return top + way * along + unit(pole - way * (pole @ way)) * np.sqrt(max(a * a - along * along, 0))


def move(m, p):
    return np.asarray(p, float) @ m[:3, :3].T + m[:3, 3]


def back(m, p):
    """Points of the world, seen from a joint."""
    return (np.asarray(p, float) - m[:3, 3]) @ m[:3, :3]


def pose(**changes):
    s = STANCE | changes
    for key in ("shoulders", "feet", "hands", "elbows"):
        s[key] = STANCE[key] | changes.get(key, {})
    joints = {}
    hips = np.eye(4)
    hips[:3, :3], hips[:3, 3] = turned(-s["tilt"], 0, s["twist"] * -.35), s["hips"]
    joints["Hips"] = hips
    chest = np.eye(4)
    chest[:3, :3] = turned(0, 0, s["twist"]) @ turned(-s["lean"], s["roll"], 0)
    chest[:3, 3] = np.array(s["hips"]) + turned(0, 0, s["twist"] * .3) @ at(0, -.045, .200)
    joints["Chest"] = chest
    down, side, over = s["head"]
    head = np.eye(4)
    head[:3, :3], head[:3, 3] = turned(0, 0, side) @ turned(down, over, 0), move(chest, ATLAS)
    joints["Head"] = head
    for name, i in SIDES.items():
        hip = move(hips, HIP * [i, 1, 1])
        x, y, turn = s["feet"][name]
        ankle = at(x, y, ANKLE)
        toes = at(np.sin(-turn), np.cos(-turn), 0)
        bent = knee(hip, ankle, THIGH, SHIN, toes + at(i * .12, 0, 0))
        joints["Thigh" + name] = frame_of(hip, hip - bent, toes)
        joints["Shin" + name] = frame_of(bent, bent - ankle, toes)
        joints["Foot" + name] = frame_of(ankle, (0, 0, 1), toes)
        top = move(chest, SHOULDER * [i, 1, 1] + s["shoulders"][name])
        wrist = np.array(s["hands"][name], float)
        elbow = knee(top, wrist, UPPER, FORE, s["elbows"][name])
        pole = unit(top + wrist - 2 * elbow)
        joints["UpperArm" + name] = frame_of(top, top - elbow, pole)
        joints["Forearm" + name] = frame_of(elbow, elbow - wrist, pole)
        if name == "Left":
            joints["HandLeft"] = frame_of(wrist, -np.array(s["palm"]), s["back"])
        else:  # The handle lies across the palm, so the way it points sets the hand.
            along = unit(np.array(s["weapon"], float))
            up = unit(elbow - wrist + at(0, 0, .02))
            up = unit(up - along * (up @ along))
            m = np.eye(4)
            m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = -along, np.cross(up, -along), up, wrist
            joints["HandRight"] = m
            held = np.eye(4)
            held[:3, 0], held[:3, 1], held[:3, 2], held[:3, 3] = np.cross(up, along), up, along, move(m, GRIP)
            joints["Weapon"] = held
    return joints
