"""How a Thornhedge stands: a frame for each joint. The parts are built in the frame of the joint that moves them.

In each frame +Z runs back along the limb, towards the body, and +Y is the front of it: of a shin, its crest, and of a
hand, its back. Metres. The frames themselves are made as the Mossbound's are.
"""

import numpy as np

from kit import unit
from pose import frame_of, knee, move
from shapes import SIDES, at, turned

THIGH, SHIN, UPPER, FORE = .380, .365, .480, .490
ANKLE = .110  # How high above the ground it is.
NECK = at(0, .250, .615)  # Seen from the chest.
SHOULDER = at(.505, .010, .455)  # Of the right arm, seen from the chest.
HIP = at(.165, .0, -.050)  # Seen from the hips.
GRIP = at(0, -.080, -.135)  # Where the middle of the stake is, seen from a hand.
STAKE = .043  # Its radius where the hands are.

# What a stance is made of. Others change some of it.
STANCE = dict(
    hips=(.0, -.080, .795), tilt=.10, lean=.08, twist=-.44, roll=.03,
    head=(-.06, .10, .05),  # Down, to its left, and over to its left, in the world.
    shoulders={"Right": (0, 0, 0), "Left": (.03, .06, -.02)},
    feet={"Right": (.390, -.250, -.55), "Left": (-.350, .230, .22)},  # Where the ankles are, and which way they point.
    stake=(.425, .440, .690), way=(-.085, .40, .91), roll_stake=0.,  # Where the right hand holds it, and where it points.
    grips={"Right": 0., "Left": .42},  # How far along it the hands are.
    elbows={"Right": (.95, -.40, .05), "Left": (-.70, .15, -.70)},
)


def grasp(top, hold, along, i, pole):
    """Elbow and hand of an arm that holds the stake at a place."""
    wrist = hold + unit(top - hold) * .15
    for _ in range(12):
        elbow = knee(top, wrist, UPPER, FORE, pole)
        up = elbow - wrist
        up = unit(up - along * (up @ along))
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2] = -i * along, np.cross(up, -i * along), up
        wrist = hold - m[:3, :3] @ GRIP
    m[:3, 3] = wrist
    return elbow, m


def stance(**changes):
    s = STANCE | changes
    for key in ("shoulders", "feet", "grips", "elbows"):
        s[key] = STANCE[key] | changes.get(key, {})
    joints = {}
    hips = np.eye(4)
    hips[:3, :3], hips[:3, 3] = turned(0, 0, s["twist"] * .35) @ turned(-s["tilt"], 0, 0), s["hips"]
    joints["Hips"] = hips
    chest = np.eye(4)
    chest[:3, :3] = turned(0, 0, s["twist"]) @ turned(-s["lean"], s["roll"], 0)
    chest[:3, 3] = move(hips, (0, -.010, .190))
    joints["Chest"] = chest
    down, side, over = s["head"]
    head = np.eye(4)
    head[:3, :3], head[:3, 3] = turned(0, 0, side) @ turned(down, over, 0), move(chest, NECK)
    joints["Head"] = head
    along, held = unit(np.array(s["way"], float)), np.array(s["stake"], float)
    for name, i in SIDES.items():
        hip = move(hips, HIP * [i, 1, 1])
        x, y, turn = s["feet"][name]
        ankle, toes = at(x, y, ANKLE), at(np.sin(-turn), np.cos(-turn), 0)
        bent = knee(hip, ankle, THIGH, SHIN, toes + at(i * .25, 0, 0))
        joints["Thigh" + name] = frame_of(hip, hip - bent, toes)
        joints["Shin" + name] = frame_of(bent, bent - ankle, toes)
        joints["Foot" + name] = frame_of(ankle, (0, 0, 1), toes)
        top = move(chest, SHOULDER * [i, 1, 1] + s["shoulders"][name])
        elbow, hand = grasp(top, held + along * s["grips"][name], along, i, s["elbows"][name])
        wrist = hand[:3, 3]
        pole = unit(top + wrist - 2 * elbow)
        joints["UpperArm" + name] = frame_of(top, top - elbow, pole)
        joints["Forearm" + name] = frame_of(elbow, elbow - wrist, pole)
        joints["Hand" + name] = hand
        reach = np.linalg.norm(top - wrist)
        if reach > UPPER + FORE:
            print(f"{name} arm is {reach - UPPER - FORE:.3f} m too short")
    side = unit(np.cross(along, at(0, 0, 1)) + at(1e-4, 0, 0))
    side = side * np.cos(s["roll_stake"]) + np.cross(along, side) * np.sin(s["roll_stake"])
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = side, np.cross(along, side), along, held
    joints["Stake"] = m
    return joints
