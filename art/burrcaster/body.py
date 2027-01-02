"""The Burrcaster's body: a man who lay in a bog for a thousand years. The peat tanned his skin, and it
shrank onto his bones.

It starts from the MPFB base mesh, as the Marshal's does, whose points and faces it keeps. MPFB and its
meshes come from the MakeHuman community. The base mesh and its shapes are CC0.
"""

import numpy as np
from mathutils.kdtree import KDTree

import hair
from human import Base, bind, fill
from kit import Shader, noise, say, unit
from plates import Bits
from tools import mesh_object, mine, near_line, note, ramp, sculpt

WHO = dict(gender=1., age=.86, muscle=.42, weight=0., proportions=.25, height=.46)
SHAPES = {
    "head-age-incr": .8, "head-fat-decr": 1., "nose-volume-decr": .5, "mouth-lowerlip-volume-decr": .8,
    "*-cheek-volume-decr": 1., "*-cheek-inner-decr": .8, "*-cheek-bones-incr": .9,
    "neck-scale-horiz-decr": .8, "neck-scale-depth-decr": .5,
}
FOREARM, HAND = .045, 1.24  # Metres that the forearms are longer, and how much larger the hands are.


def starved():
    """The base mesh without the flesh. The joints stay as thick as they were."""
    base = Base(WHO, SHAPES)
    v, b, w = base.v, base.bones, base.weights

    def thin(bone, end, *profile, off=(0, 0, 0)):
        """How thick a limb still is, at shares of its length. `off` is where the bone is in the flesh."""
        a, c = b[bone][1] + off, b[end][1] + off
        t = (v - a) @ (c - a) / ((c - a) @ (c - a))
        much = np.interp(t, *zip(*profile))
        v[:] += ((much - 1) * w[bone])[:, None] * (v - a - t[:, None] * (c - a))

    for s in "lr":
        thin("upperarm_" + s, "lowerarm_" + s, (0, .84), (.2, .70), (.5, .56), (.82, .68), (1, .92))
        thin("lowerarm_" + s, "hand_" + s, (0, .92), (.14, .84), (.35, .68), (.7, .68), (1, .92))
        thin("thigh_" + s, "calf_" + s, (0, .80), (.2, .66), (.5, .56), (.82, .70), (1, .94))
        thin("calf_" + s, "foot_" + s, (0, .94), (.14, .80), (.35, .58), (.7, .64), (1, .94), off=(0, .014, 0))
    thin("neck_01", "head", (0, .92), (.4, .74), (1, .84))

    # A hollow belly below the ribs, and nothing to sit on.
    low, high = b["pelvis"][1][2], b["neck_01"][1][2]
    share = (v[:, 2] - low) / (high - low)
    trunk = sum(w[n] for n in ("pelvis", "spine_01", "spine_02", "spine_03"))
    middle = b["spine_02"][1][1]
    hollow = trunk * np.exp(-((share - .22) / .17) ** 2)
    ahead = np.clip((v[:, 1] - middle) / .09, 0, 1)
    v[:, 1] -= hollow * ahead * .058
    v[:, 0] *= 1 - .17 * hollow
    flat = trunk * np.exp(-((share - .74) / .14) ** 2)
    v[:, 1] -= flat * ahead * .014
    seat = (w["pelvis"] + w["thigh_l"] + w["thigh_r"]) * np.exp(-((share + .10) / .15) ** 2)
    v[:, 1] += seat * np.clip((middle - .01 - v[:, 1]) / .09, 0, 1) * .050

    # Long forearms and large hands, for throwing. Their bones go with them.
    for s in "lr":
        elbow, wrist = b["lowerarm_" + s][1], b["hand_" + s][1]
        way = unit(wrist - elbow)
        hand = [n for n in b if n.endswith("_" + s) and n.startswith(("hand", "thumb", "index", "middle", "ring", "pinky"))]
        in_hand = sum(w[n] for n in hand)
        t = np.clip((v - elbow) @ way / np.linalg.norm(wrist - elbow), 0, 1)
        v[:] += in_hand[:, None] * (HAND - 1) * (v - wrist) + ((w["lowerarm_" + s] + in_hand) * t)[:, None] * way * FOREARM
        for n in hand:
            up, head, tail = b[n]
            b[n] = (up, *(wrist + (p - wrist) * HAND + way * FOREARM for p in (head, tail)))
        up, head, _ = b["lowerarm_" + s]
        b["lowerarm_" + s] = (up, head, b["hand_" + s][1])
    say("starved")
    return base


# --- What shows through the skin -----------------------------------------------------------

class Surface:
    """Draws on the finest points of a sculpture: cords and knobs under the skin."""

    def __init__(self, p, n):
        self.p, self.n, self.d = p, n, np.zeros(len(p))
        self.tree = KDTree(len(p))
        for i, q in enumerate(p):
            self.tree.insert(q, i)
        self.tree.balance()

    def onto(self, q):
        return self.p[self.tree.find(q)[1]]

    def cord(self, points, high, wide, steps=24, ends=.15):
        """Something long under the skin. The points needn't be on it."""
        points = np.asarray(points, float)
        t = np.linspace(0, len(points) - 1, steps)
        line = np.stack([np.interp(t, np.arange(len(points)), c) for c in points.T], 1)
        line = np.array([self.onto(q) for q in line])
        line[1:-1] = (line[:-2] + 2 * line[1:-1] + line[2:]) / 4
        near = np.linalg.norm(self.p - line.mean(0), axis=1) < np.linalg.norm(line - line.mean(0), axis=1).max() + wide * 4
        far, along = near_line(self.p[near], line)
        self.d[near] += high * np.exp(-(far / wide) ** 2) * ramp(along, 0, ends) * ramp(1 - along, 0, ends)

    def knob(self, q, high, wide):
        self.d += high * np.exp(-(np.linalg.norm(self.p - self.onto(q), axis=1) / wide) ** 2)


def skeleton_under(base, p, n):
    """How far each of the finest points moves out, in metres."""
    b, s = base.bones, Surface(p, n)
    x, y, z = p.T
    low, high = b["pelvis"][1][2], b["neck_01"][1][2]
    tall, middle = high - low, b["spine_03"][1][1]
    wide = np.abs(x)
    shoulder = np.abs(b["upperarm_l"][1][0])

    # Ribs start high at the spine, drop towards the side, and come up again to the breastbone.
    turn = np.arctan2(wide, y - middle)
    drop = np.interp(turn, [0, .35, .8, 1.6, 2.4, np.pi], [.030, .068, .092, .066, .022, 0])
    arch = low + tall * np.interp(turn, [0, .5, 1.2, np.pi], [.62, .44, .30, .34])
    on = ramp(z, arch - .006, arch + .020) * ramp(high - .035 - z, 0, .05) * ramp(shoulder - .012 - wide, 0, .03)
    on = on * np.where(y > middle, ramp(wide, .010, .034), ramp(wide, .018, .046))
    blade = np.exp(-(((wide - .085) / .045) ** 2 + ((z - high + .105) / .075) ** 2)) * (y < middle)
    rib = np.abs(np.cos(np.pi * (z + drop - high) / .0285)) ** 1.6
    s.d += on * (1 - .75 * blade) * (.0105 * rib - .0070)
    s.d -= .0030 * np.exp(-((z - arch + .018) / .014) ** 2) * (y > middle) * ramp(shoulder - wide, 0, .03)  # Below the arch.

    for side, sign in (("l", -1), ("r", 1)):
        at = lambda name, i=1: b[f"{name}_{side}"][i]
        neck, arm = b["neck_01"][1], at("upperarm")
        s.cord([[sign * .018, neck[1] + .09, high - .030], [sign * .075, neck[1] + .085, high - .018], [arm[0] * .96, arm[1] + .02, arm[2] + .045]], .0105, .0095)
        # The shoulder blade: its spine, its inner edge and its tip.
        s.cord([[sign * .050, -.2, high - .070], [sign * .100, -.2, high - .048], [arm[0], arm[1] - .03, arm[2] + .05]], .0085, .0110)
        s.cord([[sign * .048, -.2, high - .068], [sign * .052, -.2, high - .125], [sign * .078, -.2, high - .185]], .0080, .0120)
        s.knob(arm + [sign * .015, .0, .055], .0060, .018)
        # Cords of the neck.
        s.cord([b["head"][1] + [sign * .058, -.015, .020], [sign * .016, neck[1] + .085, high - .010]], .0060, .0070)
        s.cord([b["head"][1] + [sign * .022, .060, -.005], [sign * .010, neck[1] + .080, high + .010]], .0035, .0050)
        # Elbow, both bones of the forearm, and the tendons of the hand.
        elbow, wrist = at("lowerarm"), at("hand")
        s.knob(elbow + [0, -.05, .01], .0085, .014)
        for off in ([0, -.05, -.012], [0, -.02, .05], [0, .05, .01]):
            s.cord([elbow + off, (elbow + wrist) / 2 + off, wrist + np.array(off) * .7], .0042, .0070)
        s.knob(wrist + [0, -.05, .02], .0045, .0085)
        for finger in ("index", "middle", "ring", "pinky"):
            first, second, third = (at(f"{finger}_0{k}") for k in (1, 2, 3))
            up = np.array([sign * .03, 0, .05])
            s.cord([wrist + up, first + up], .0032, .0034)
            for joint, much in ((first, .0042), (second, .0032), (third, .0022)):
                s.knob(joint + up * .6, much, .0075)
        # Hip, knee and shin, the cords behind the knee, and those of the foot.
        hip, knee, ankle, ball = at("thigh"), at("calf"), at("foot"), at("ball")
        s.cord([[sign * .050, .2, hip[2] + .030], [sign * .115, .12, hip[2] + .085], [sign * .135, 0, hip[2] + .105], [sign * .09, -.1, hip[2] + .095]], .0100, .0150)
        s.knob(knee + [0, .08, .012], .0085, .021)
        s.knob(knee + [0, .08, -.045], .0050, .012)
        s.cord([knee + [0, .08, -.050], (knee + ankle) / 2 + [-sign * .004, .08, 0], ankle + [0, .06, .05]], .0065, .0080)
        for k in (-1, 1):
            s.cord([knee + [k * .028, -.06, .11], knee + [k * .026, -.06, -.02]], .0060, .0075)
            s.knob(ankle + [k * .05, 0, .005], .0055, .013)
            s.cord([hip * .25 + knee * .75 + [k * .03, .06, 0], hip * .7 + knee * .3 + [k * .03, .06, 0]], .0045, .0120)
        s.cord([ankle + [0, -.06, .12], ankle + [0, -.06, .0]], .0060, .0070)
        for k in range(-2, 3):
            s.cord([ankle + [k * .006, .06, .02], ball + [k * .0135, .0, .05]], .0032, .0042)
    for i in range(17):  # The spine.
        s.knob([0, -.3, high + .012 - i * (.026 + .0006 * i)], .0078, .0115)
    s.cord([[0, .3, high - .045], [0, .3, low + tall * .63]], .0030, .0110)

    face(base, s)

    # Folds where the skin is loose, and hide that dried. Bent, or they would follow a grid.
    skin = ramp(np.abs(s.d), .007, .001)  # Less where a bone stretches it.
    bent = p + .030 * np.stack([noise(p + k, 21) - .5 for k in (1., 4., 9.)], 1) + .010 * np.stack([noise(p + k, 70) - .5 for k in (2., 5., 8.)], 1)
    bent = bent @ unit(np.array([[1., .5, .2], [-.4, 1., .6], [.1, -.6, 1.]])).T
    fold = lambda scale, seed: (1 - np.abs(2 * noise(bent + seed, scale) - 1)) ** 6
    s.d += skin * (.0017 * fold(33, 2.) - .0013 * fold(58, 7.))
    s.d += .0016 * (noise(bent, 60) - .5) + .0008 * (noise(bent, 210) - .5) - .0006 * np.clip(noise(p + 4, 520) - .62, 0, 1)
    return s.d


def face(base, s):
    """Sunken cheeks and temples, and a nose without its flesh."""
    p, d, z = s.p, s.d, base.between[2]
    x = np.abs(p[:, 0])
    at = lambda c, r: np.exp(-(np.linalg.norm((np.c_[x, p[:, 1:]] - c) / r, axis=1)) ** 2)
    ahead = ramp(p[:, 1], base.between[1] - .070, base.between[1] - .030)
    eye, nose, mouth = np.abs(base.eyes["r"][0]), base.nose, base.mouth
    d += .0060 * at([eye[0] + .002, base.between[1] + .025, z + .021], [.024, .03, .0075]) * ahead  # Brow,
    d += .0055 * at([.050, base.between[1] + .002, z - .026], [.018, .03, .0085])  # cheekbone,
    d -= .0120 * at([.049, mouth[1] - .036, mouth[2] + .012], [.014, .04, .026])  # and the hollow below it.
    d -= .0085 * at([.066, base.between[1] - .020, z + .030], [.014, .03, .026])
    d -= .0070 * at([.012, nose[1] - .012, nose[2] + .004], [.0055, .016, .010])
    d += .0025 * at([0, nose[1] - .01, z - .010], [.005, .02, .016])
    d += .0045 * at([.030, mouth[1] - .040, base.chin[2] + .010], [.030, .05, .007])


def grin(base, p):
    """From 0 to 1: where the lips no longer cover the teeth."""
    x, z = p[:, 0], p[:, 2] - base.mouth[2] - .12 * np.abs(p[:, 0])
    far = (x / .0290) ** 2 + (z / np.where(z > 0, .0090, .0078)) ** 2 + .22 * (noise(p, 95) - .5)
    return ramp(far, 1.12, .80) * ramp(p[:, 1], base.mouth[1] - .035, base.mouth[1] - .022)


def sockets(base, p):
    """From 0 to 1: where the eyes were."""
    out = np.zeros(len(p))
    for c, _ in base.eyes.values():
        far = ((p[:, 0] - c[0]) / .0195) ** 2 + ((p[:, 2] - c[2] - .002) / .0150) ** 2
        out = np.maximum(out, ramp(far, 1.25, .45) * (p[:, 1] > c[1] - .03))
    return out


def pressed(base, p):
    """Eyes and mouth are made by pressing whatever is there into a shape: metres along Y."""
    y = p[:, 1].copy()
    for c, r in base.eyes.values():
        far = np.clip(((p[:, 0] - c[0]) / .0195) ** 2 + ((p[:, 2] - c[2] - .002) / .0150) ** 2, 0, 1.3)
        near = np.abs(p[:, 0] - c[0]) < .026
        y = np.where(near, y + (c[1] + r * .55 - .020 * (1 - far) - y) * sockets(base, p), y)
    x, z = p[:, 0], p[:, 2] - base.mouth[2] - .12 * np.abs(p[:, 0])
    return y + (base.mouth[1] - .0165 - 10 * x ** 2 - y) * grin(base, p) - p[:, 1]


def hide():
    """Skin that the peat tanned: nearly black in the folds, red-brown where bones stretch it."""
    s = Shader("Burrcaster Hide")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    open_ = s.cavity(.030)
    broad, fine, streaks = s.noise(rest, 9, 6), s.noise(rest, 130, 5), s.noise(rest, 30, 7, (1, 1, .22))
    c = s.ramp(broad, (.32, (.016, .010, .008)), (.52, (.040, .022, .014)), (.70, (.082, .042, .023)))
    c = s.mix(s.ramp(streaks, (.52, 0.), (.70, .70)), c, (.012, .008, .007))
    c = s.mix(s.ramp(s.geometry("Pointiness"), (.508, 0.), (.575, .70)), c, (.185, .098, .050))
    c = s.mix(s.ramp(open_, (.25, .92), (.80, 0.)), c, (.009, .005, .004))
    c = s.mix(s.ramp(fine, (.60, 0.), (.74, .35)), c, (.060, .060, .030))
    c = s.mix(s.node("Attribute", attribute_name="mouth").outputs["Fac"], c, (.010, .005, .004))
    c = s.mix(s.node("Attribute", attribute_name="socket").outputs["Fac"], c, (.005, .003, .003))
    s.set(Base_Color=c, Roughness=s.ramp(s.math("ADD", s.math("MULTIPLY", fine, .5), s.math("MULTIPLY", broad, .5)), (.35, .54), (.65, .76)),
          Specular_IOR_Level=.24, Subsurface_Weight=.05, Subsurface_Radius=(1., .3, .1), Subsurface_Scale=.006)
    s.bump(s.math("ADD", fine, s.noise(rest, 900, 4)), .0006, .8)
    return s.m


def teeth(base):
    """Long, brown and crooked, and two are gone."""
    s = Shader("Burrcaster Teeth")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    c = s.ramp(s.noise(rest, 160, 5, (1, 1, .3)), (.32, (.060, .028, .012)), (.55, (.185, .105, .046)), (.72, (.320, .215, .110)))
    c = s.mix(s.ramp(s.cavity(.004), (.2, .9), (.8, 0.)), c, (.012, .006, .004))
    s.set(Base_Color=c, Roughness=.38)
    own, bits = np.random.default_rng(3), Bits()
    wide = [.0082, .0066, .0072, .0064, .0060]
    for row, gone in ((1, (1, 3)), (-1, (-1, 2))):
        for side in (-1, 1):
            x = .0002
            for i, w in enumerate(wide):
                w = w * (.80 if row < 0 else .95)
                middle, x = side * (x + w / 2), x + w + .0003
                if (i + 1) * side == gone[1] * gone[0]:
                    continue
                long = own.uniform(.0085, .0115) * (1.12 if i == 2 else 1)
                lean = own.normal() * .10
                z0 = base.mouth[2] + .12 * abs(middle) + row * .0006
                y0 = base.mouth[1] - .0105 - 10 * middle ** 2
                a = np.arange(8) / 8 * 2 * np.pi
                across = np.array([1., -20 * middle, 0]) / np.hypot(1, 20 * middle)
                rows = []
                for t, big in ((.0, .55), (.05, .90), (.35, 1.), (.75, .84), (1., .62)):
                    q = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .6 * w * .48 * big
                    d = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .7 * .0026 * (.7 + .3 * big)
                    rows.append(np.array([middle, y0, z0 + row * t * long]) + (q + lean * t * long)[:, None] * across + d[:, None] * [0, 1, 0])
                bits.add(np.array(rows), True)
    return bits.build("Burrcaster_Teeth", s.m, {"head": 1.}, smooth=2, kind="teeth")


def embers(base):
    """What is left burning where the eyes were."""
    s = Shader("Burrcaster Ember")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    hot = s.ramp(s.noise(rest, 190, 5), (.36, 0.), (.62, 1.))
    s.set(Base_Color=(.02, .008, .004, 1), Emission_Color=s.mix(hot, (1., .10, .008), (1., .46, .09)), Emission_Strength=s.math("ADD", 2.5, s.math("MULTIPLY", hot, 16.)))
    bits = Bits()
    for c, r in base.eyes.values():
        bits.knob([c[0], c[1] + r * .55 - .0200, c[2] + .001], [0, 1, .05], .0062, 1., 12)
    return bits.build("Burrcaster_Eyes", s.m, {"head": 1.}, smooth=2, kind="eyes")


def locks(base):
    """Hair that the peat turned red: thin locks that come out below the hood."""
    own, lines = np.random.default_rng(8), []
    for side in (-1, 1):
        for k in range(6):
            root = np.array([side * own.uniform(.068, .082), base.between[1] - own.uniform(.045, .100), base.between[2] + own.uniform(.0, .045)])
            long, sway = own.uniform(.10, .21), own.normal(size=3) * .012
            t = np.linspace(0, 1, 14)[:, None]
            middle = root + [side * .012, .016, 0] * np.sin(t * 2.2) + [side * .020, .030, -long] * t + sway * np.sin(t * 6)
            for _ in range(46):
                off = own.normal(size=3) * [.0045, .0055, .004]
                lines.append(middle + off * (1 - .72 * t) + own.normal(size=3) * .006 * t ** 2 + .0016 * np.sin(t * own.uniform(8, 18) + own.random(3) * 6))
    lines = np.array(lines)
    return hair.strands("Burrcaster_Hair", lines, (.00017, .00005), red_hair())


def red_hair():
    s = Shader("Burrcaster Hair")
    mine(s.m)
    chance = s.node("Attribute", attribute_name="chance").outputs["Fac"]
    s.set(Base_Color=s.ramp(chance, (.0, (.018, .006, .004)), (.45, (.060, .016, .007)), (1., (.170, .052, .018))), Roughness=.58, Specular_IOR_Level=.30)
    return s.m


def build(base, levels=3):
    """Head, body, teeth, eyes and hair, as separate objects."""
    material, made = hide(), []
    for name, faces in (("Head", base.head), ("Body", base.rest)):
        v, f, uv, used = base.part(faces)
        ob = mesh_object("Burrcaster_" + name, v, f, material=material, uv=fill(uv))
        note(ob.data, "rest", v)
        note(ob.data, "mouth", grin(base, v) if name == "Head" else 0 * v[:, 0])
        note(ob.data, "socket", sockets(base, v) if name == "Head" else 0 * v[:, 0])
        bind(ob, base, used)
        rim = KDTree(len(v))  # Head and body meet where nothing may move.
        for i in np.flatnonzero(np.isin(used, base.f[base.head]) & np.isin(used, base.f[base.rest])):
            rim.insert(v[i], int(i))
        rim.balance()
        still = lambda p: ramp([rim.find(q)[2] if abs(q[2] - base.bones["neck_01"][1][2]) < .2 and abs(q[0]) < .2 else 1. for q in p], .002, .022)
        sculpt(ob, levels, lambda p, n, mesh: (skeleton_under(base, p, n) * still(p) * (1 - sockets(base, p)) * (1 - grin(base, p)))[:, None] * n + pressed(base, p)[:, None] * [0, 1, 0])
        made.append(ob)
        say(name, len(v), "points")
    teeth(base), embers(base), locks(base)
    return made
