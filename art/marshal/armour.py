"""The Marshal's own plate armour. Its theme is the river: braided water etched and gilded along every
edge, waves on the breast, and ribs like those of mussel shells on shoulders, elbows and knees."""

import numpy as np

from human import BODY, bind
from kit import noise, say, unit
from plates import Fit, Smith, beaten, brass, dome, grid, leather, mail, steel
from tools import mesh_object, note, ramp, sculpt

UP = np.array([0., 0, 1])


def suit(base, scale):
    """What he wears below the plates: mail on trunk and arms, leather on legs and feet. It has the
    shape of his skin, a little further out. `scale` is metres for the whole width of the UV map."""
    faces = base.rest
    c = base.v[base.f[faces]].mean(1)
    wrist = base.bones["hand_r"][1]
    fore = unit(wrist - base.bones["lowerarm_r"][1])
    faces = faces[(np.c_[np.abs(c[:, 0]), c[:, 1:]] - wrist) @ fore < .02]
    v, f, uv, used = base.part(faces)
    low = v[f].mean(1)[:, 2] < base.bones["thigh_r"][1][2] - .10
    ob = mesh_object("Marshal_Mail", v, f, material=mail(scale=scale), uv=uv)
    ob.data.materials.append(leather("Marshal Breeches", (.060, .040, .028), .6))
    ob.data.polygons.foreach_set("material_index", low.astype(np.int32))
    ob["kind"] = "suit"
    note(ob.data, "rest", v)
    bind(ob, base, used)
    sculpt(ob, 2, lambda p, n, mesh: .0055 + .0030 * (noise(p, 30) - .5))
    return ob


def gloves(base):
    """Leather gloves: the skin of the hands, a little further out."""
    c = base.v[base.f].mean(1)
    body = (base.f < BODY).all(1)
    hand = base.bones["hand_r"][1]
    fore = unit(base.bones["hand_r"][1] - base.bones["lowerarm_r"][1])
    faces = np.flatnonzero(body & (((np.abs(c[:, 0])[:, None] * [1, 0, 0] + c * [0, 1, 1] - hand) @ fore) > -.05) & (np.abs(c[:, 0]) > hand[0] - .06))
    v, f, uv, used = base.part(faces)
    ob = mesh_object("Marshal_Gloves", v, f, material=leather("Marshal Gloves", (.070, .038, .022), .55), uv=uv)
    ob["kind"] = "suit"
    note(ob.data, "rest", v)
    bind(ob, base, used)
    sculpt(ob, 2, lambda p, n, mesh: .0020 + .0010 * (noise(p, 160) - .5) + .0009 * np.abs(noise(p, 75) - .5))
    return ob


def ribs(f, count, high, a=.10, b=.95):
    """Ribs that open like those of a shell along the length of a plate."""
    return high * (np.abs(np.cos(np.pi * (f.u - .5) * count)) ** .6 - .5) * ramp(f.v, a, a + .2) * ramp(f.edge, .018, .032)


def build(base, metal=None, gold=None):
    metal, gold = metal or steel(), gold or brass()
    fit, smith = Fit(base), Smith(metal, gold)
    b = {k: (h, t) for k, (_, h, t) in base.bones.items()}
    torso(base, fit, smith, b)
    arms(base, fit, smith, b)
    legs(base, fit, smith, b)
    say(f"{len(smith.made)} plates")
    return metal, gold, smith


# --- Trunk -----------------------------------------------------------------------------------

def torso(base, fit, smith, b):
    low, top = b["pelvis"][0], b["neck_01"][0]
    a, c = np.array([0, low[1] + .010, low[2]]), np.array([0, top[1] - .020, top[2]])
    tall = c[2] - a[2]
    z = lambda h: (h - a[2]) / tall
    waist, arm, collar = low[2] + .135, b["upperarm_r"][0][2], top[2]
    wrap = fit.around(a, c, [0, 1, 0], .235, -.45, 1.2, (4, 4))
    fit.trunk, fit.trunk_z = wrap, z

    def breast(turn, s):
        h = s * tall + a[2]
        t = np.radians(turn)
        front = np.clip(np.cos(t), 0, 1)
        globe = .016 * np.exp(-((h - (arm - .075)) / .105) ** 2) * front
        keel = .017 * np.exp(-np.abs(turn) / 7.) * np.exp(-((h - arm + .10) / .15) ** 2)
        flare = .020 * np.clip((waist + .030 - h) / .03, 0, 1.2) ** 2
        return .0165 + globe + keel + flare

    def waves(f):
        d = beaten(f, .8)
        x, h = np.abs(f.p[:, 0]), f.p[:, 2]
        for i in range(3):  # They rise from the keel and roll over the ribs.
            line = waist + .070 + .030 * i + .55 * x + .0105 * np.sin(x * 66 - i * .9)
            d = d + .0042 * np.exp(-((h - line) / .0052) ** 2) * ramp(f.edge, .024, .040) * ramp(x, .0, .012)
        fan = np.arctan2(x, h - (arm - .175))
        up = ramp(h, arm - .062 + .35 * x, arm - .040 + .35 * x)
        return d + .0028 * (np.abs(np.cos(fan * 9.5)) ** .55 - .6) * up * ramp(f.edge, .024, .045)

    turns = np.array([-97, -84, -70, -56, -43, -31, -20, -10, -3.5, 3.5, 10, 20, 31, 43, 56, 70, 84, 97.])
    high = np.interp(np.abs(turns), [0, 10, 24, 40, 52, 62, 74, 86, 97], [collar - .052, collar - .051, collar - .036, collar - .016, collar - .020, collar - .050, arm - .020, arm - .070, arm - .082])
    down = waist + .004 * np.abs(turns) / 97 - .012 * np.exp(-(turns / 22) ** 2)
    t, s = grid(turns, z(down), z(high), 17)
    smith.plate("Breastplate", wrap(t, s, breast(t, s)), [0, a[1], arm - .1], {"spine_02": .5, "spine_03": .5}, pair=False, levels=4, detail=waves, rim=.0046, thick=.0035)

    def back(f):
        d = beaten(f, .8)
        x, h = np.abs(f.p[:, 0]), f.p[:, 2]
        return d + .0030 * (np.abs(np.cos(x * 48)) ** .6 - .5) * ramp(h, waist + .05, waist + .09) * ramp(f.edge, .024, .045)

    turns = np.linspace(96, 264, 15)
    off = np.abs(turns - 180)
    high = np.interp(off, [0, 20, 38, 50, 62, 74, 84], [collar + .006, collar + .004, collar - .006, collar - .028, arm - .010, arm - .066, arm - .082])
    t, s = grid(turns, z(waist + 0 * turns), z(high), 13)
    smith.plate("Backplate", wrap(t, s, .0165 + .020 * np.clip((waist + .030 - s * tall - a[2]) / .03, 0, 1.2) ** 2), [0, a[1], arm - .1], {"spine_02": .5, "spine_03": .5}, pair=False, levels=3, detail=back, rim=.0042, thick=.0030)

    # Hoops below the waist, each under the one above.
    for i in range(4):
        h0 = waist + .006 - .033 * i
        turns = np.linspace(-172, 172, 29)
        hang = .013 * np.cos(np.radians(turns * 2)) * (i + 1) / 4
        t, s = grid(turns, z(h0 - .046 - hang), z(h0 + .004 - hang * .6), 5)
        open_ = .017 + .0105 * i + .0045 * (1 - np.linspace(0, 1, 5)[:, None])
        smith.plate(f"Fauld_{i + 1}", wrap(t, s, open_), [0, a[1], h0], {"pelvis": .75 - .15 * (i == 0), "spine_01": .25 + .15 * (i == 0)}, sides="b", pair=False, levels=3, rim=.0034, detail=lambda f: beaten(f, .5), rivets=[(.5 + k * .115, .55) for k in (-3, -2, -1, 0, 1, 2, 3)])

    # The collar.
    n0, n1 = b["neck_01"][0], b["head"][0]
    neck = fit.around(n0 - [0, .012, .03], n1, [0, 1, 0], .10, -.9, 1.1, (10, 8))
    for i, (lo, hi, off) in enumerate(((-.10, .22, .026), (.12, .42, .0215), (.33, .66, .0175))):
        turns = np.linspace(-170, 170, 21)
        dip = .10 * np.cos(np.radians(turns))
        t, s = grid(turns, lo - dip * 1.6, hi - dip, 4)
        smith.plate(f"Gorget_{i + 1}", neck(t, s, off + .012 * (1 - np.linspace(0, 1, 4)[:, None]) * (i == 0) + .0035), n0, {"neck_01": .5 + .2 * (i == 2), "spine_03": .5 - .2 * (i == 2)}, sides="t", pair=False, levels=3, rim=.0036, detail=lambda f: beaten(f, .5))


# --- Arms ------------------------------------------------------------------------------------

def arms(base, fit, smith, b):
    sh, el, wr = b["upperarm_r"][0], b["lowerarm_r"][0], b["hand_r"][0]
    arm, fore = unit(el - sh), unit(wr - el)
    over = unit(np.array([.62, .0, .80]) - arm * (np.array([.62, 0, .80]) @ arm))  # The upper side of the arm.
    ahead = np.cross(over, arm) * np.sign(np.cross(over, arm)[1])

    # The shoulder: a shell, and plates below it that go with the arm.
    c = sh + [-.004, -.004, -.020]
    up = unit(np.array([-.42, 0, 1.]))

    def shell(f):
        return beaten(f, .7) + ribs(f, 9, .0058, .12)

    p = dome(c, [.93, 0, -.36], up, (.146, .128, .138), (-40, 84), (-80, 80), 13, 15)
    smith.plate("Pauldron", p, c, {"clavicle_*": .55, "upperarm_*": .45}, levels=4, detail=shell, rim=.0048, thick=.0034)
    wrap = fit.around(sh, el, over, .088, -.3, 1.3, (8, 6))
    for i, t0 in enumerate((.215, .330, .445)):
        turns = np.linspace(-112, 112, 13)
        t, s = grid(turns, t0 + .03 * np.cos(np.radians(turns * 1.2)), t0 + .185 + .05 * np.cos(np.radians(turns * 1.3)), 5)
        flare = .0035 * np.linspace(0, 1, 5)[:, None]
        smith.plate(f"Pauldron_Lame_{i + 1}", wrap(t, s, .0315 - .0055 * i + flare), sh + arm * .15, {"upperarm_*": 1.}, sides="t", levels=3, rim=.0036, detail=lambda f: beaten(f, .5), rivets=[(.10, .4), (.90, .4)])
    turns = np.linspace(-174, 174, 17)
    t, s = grid(turns, .54, .865 - .03 * np.cos(np.radians(turns)), 7)
    smith.plate("Rerebrace", wrap(t, s, .0125 + .006 * ramp(s, .78, .88)), sh + arm * .2, {"upperarm_*": 1.}, sides="t", levels=3, rim=.0034)

    # The elbow: a cop with a fan to the outside.
    bend = unit(unit(sh - el) + unit(wr - el))
    tip = -bend
    hinge = unit(np.cross(arm, fore))  # The axis of the joint, to the outside.
    hinge = hinge * np.sign(hinge @ over)
    p = dome(el + tip * .004, tip, unit(-arm + fore * .2), (.066, .074, .068), (12, 158), (-76, 76), 11, 11)
    smith.plate("Couter", p, el, {"upperarm_*": .5, "lowerarm_*": .5}, levels=4, rim=.0040, detail=lambda f: beaten(f, .5) + ribs(f, 5, .0036, .05) + .005 * np.exp(-np.abs(f.u - .5) / .03) * ramp(f.edge, .01, .03))
    a = np.radians(np.linspace(-80, 80, 11))[None] * 1.
    r = np.linspace(.016, .068, 6)[:, None]
    lobe = 1 + .10 * np.abs(np.cos(a * 3.4))
    along = unit(fore - arm)
    side = unit(np.cross(hinge, along)) * 1.
    side = side * np.sign(side @ -tip)
    fan = el + tip * .012 + hinge * (.0555 + .010 * (r / .068) ** 2)[..., None] + (r * lobe * np.sin(a))[..., None] * along + (r * lobe * np.cos(a))[..., None] * side * .85
    smith.plate("Couter_Fan", fan, el, {"upperarm_*": .5, "lowerarm_*": .5}, sides="lrt", levels=4, rim=.0036, detail=lambda f: beaten(f, .3) + .0030 * (np.abs(np.cos(np.pi * (f.u - .5) * 5)) ** .6 - .5) * ramp(f.v, .1, .5))

    # The forearm.
    wrap = fit.around(el, wr, over, .075, -.3, 1.3, (8, 6))
    turns = np.linspace(-175, 175, 19)
    t, s = grid(turns, .165 + .05 * np.cos(np.radians(turns)), .90, 11)

    def vambrace(f):
        d = beaten(f, .7)
        for i in range(3):
            d = d + .0030 * np.exp(-((f.at[:, 1] - f.span[:, 1] * .5 - .020 * (i - 1) - .008 * np.sin(f.u * 2 * np.pi * 4 + i)) / .0036) ** 2) * ramp(f.edge, .02, .035)
        return d

    smith.plate("Vambrace", wrap(t, s, .0115 + .010 * (1 - ramp(s, .1, .34)) + .0035 * np.exp(-np.abs(t) / 10)), (el + wr) / 2, {"lowerarm_*": 1.}, sides="bt", levels=4, detail=vambrace, rim=.0038)

    # The gauntlet.
    hand, mid = b["hand_r"][0], b["middle_01_r"][0]
    along = unit(mid - hand)
    across = unit(b["pinky_01_r"][0] - b["index_01_r"][0])
    flat = np.cross(along, across)
    flat = flat * np.sign(flat @ over)  # The back of the hand.
    turns = np.linspace(-172, 172, 19)
    w = np.radians(turns)[None]
    s = np.linspace(0, 1, 7)[:, None]
    wide = np.interp(s, [0, .25, 1], [.0375, .0395, .0620])
    thick_ = np.interp(s, [0, .25, 1], [.0300, .0330, .0570])
    way = unit(fore * .8 + along * .2)
    side = unit(np.cross(way, flat))
    back = np.cross(side, way) * np.sign(np.cross(side, way) @ flat)
    c0 = hand + way * .012
    cuff = c0 - way * (s * (.118 + .022 * np.cos(w)))[..., None] + (wide * np.sin(w))[..., None] * side + (thick_ * np.cos(w))[..., None] * back
    smith.plate("Gauntlet_Cuff", cuff, hand - way * .05, {"hand_*": .55, "lowerarm_*": .45}, sides="bt", levels=4, rim=.0038, detail=lambda f: beaten(f, .6) + .0024 * (np.abs(np.cos(f.u * np.pi * 9)) ** .6 - .5) * ramp(f.edge, .022, .035))
    # The back of the hand, in three plates, then the fingers.
    knuckle = (b["index_01_r"][0] + b["pinky_01_r"][0]) / 2
    for i in range(3):
        u = np.linspace(-1, 1, 11)[None]
        v = np.linspace(0, 1, 5)[:, None]
        t = (i + v * 1.25) / 3.1
        half = np.interp(t, [0, .5, 1.1], [.0370, .0460, .0490])
        c = hand * 1. + (knuckle - hand) * t[..., None] * 1.02
        p = c + (u * half)[..., None] * across + (.0315 - .0030 * i + .0015 * (1 - v) - .0260 * np.abs(u) ** 2.6 + .0015 * (v > .9))[..., None] * flat
        smith.plate(f"Gauntlet_Hand_{i + 1}", p, hand - flat * .05, {"hand_*": 1.}, sides="t", levels=3, rim=.0024, detail=lambda f: (noise(f.p, 60) - .5) * .0008, thick=.0018)
    for finger in ("index", "middle", "ring", "pinky", "thumb"):
        for i in (1, 2, 3):
            head, tail = b[f"{finger}_0{i}_r"]
            z_ = unit(tail - head)
            n = flat if finger != "thumb" else unit(flat * .55 - across * .80)
            n = unit(n - z_ * (n @ z_))
            x = np.cross(z_, n)
            r = {"index": .0112, "middle": .0116, "ring": .0110, "pinky": .0098, "thumb": .0128}[finger] * (1.06 - .07 * i)
            w = np.radians(np.linspace(-98, 98, 7))[None]
            v = np.linspace(-.10, 1.02 if i < 3 else 1.10, 5)[:, None]
            swell = r + .0030 + .0016 * np.exp(-((v + .02) / .16) ** 2) - .0035 * ramp(v, .85, 1.15) * (i == 3)
            p = head + (tail - head) * v[..., None] + (swell * np.cos(w))[..., None] * n + (swell * np.sin(w))[..., None] * x
            smith.plate(f"Gauntlet_{finger.title()}_{i}", p, head + (tail - head) * .5, {f"{finger}_0{i}_*": 1.}, sides="b" if i == 1 else "", levels=2, rim=.0016, detail=lambda f: .0012 * np.exp(-((f.v - .5) / .07) ** 2), thick=.0012)


# --- Legs ------------------------------------------------------------------------------------

def legs(base, fit, smith, b):
    hip, knee, ankle = b["thigh_r"][0], b["calf_r"][0], b["foot_r"][0]
    front = np.array([.10, 1, 0])
    wrap = fit.around(hip, knee, front, .125, -.3, 1.3, (8, 6))
    turns = np.linspace(-120, 128, 17)
    t, s = grid(turns, .17 + .05 * np.sin(np.radians(turns)) ** 2, .865 - .02 * np.cos(np.radians(turns)), 13)

    def cuisse(f):
        d = beaten(f)
        fan = (f.u - .5) * 1.6
        return d + .0030 * (np.abs(np.cos(np.pi * fan * 4.5)) ** .6 - .5) * np.exp(-(fan / .55) ** 4) * ramp(f.v, .22, .40) * ramp(-f.v, -.90, -.78) * ramp(f.edge, .022, .04)

    smith.plate("Cuisse", wrap(t, s, .0125 + .0050 * np.exp(-np.abs(t) / 9) + .004 * ramp(s, .74, .87)), (hip + knee) / 2, {"thigh_*": 1.}, levels=4, detail=cuisse, rim=.0042)
    # A plate that hangs from the hoops over the thigh.
    turns = np.linspace(-44, 74, 11)
    u = (turns - 15) / 59
    t, s = grid(turns, -.020 + .055 * np.sin(np.radians(turns - 15)) ** 2 - .05 * u, .345 - .085 * np.abs(u) ** 2.4, 10)
    lift = .046 - .012 * np.linspace(0, 1, 10)[:, None] + .010 * np.linspace(0, 1, 10)[:, None] ** 3
    smith.plate("Tasset", wrap(t, s, lift), (hip + knee) / 2, {"pelvis": .45, "thigh_*": .55}, levels=4, rim=.0042, detail=lambda f: beaten(f, .7) + .0042 * (np.abs(np.cos(np.pi * (f.u - .5) * 5)) ** .6 - .5) * ramp(f.v, .15, .35) * ramp(f.edge, .022, .04))

    # The knee.
    c = knee + [0, -.010, .0]
    shin = unit(ankle - knee)
    p = dome(c, [.05, 1, 0], UP, (.0800, .0800, .0730), (34, 146), (-82, 82), 11, 13)
    smith.plate("Poleyn", p, c, {"thigh_*": .5, "calf_*": .5}, levels=4, rim=.0042, detail=lambda f: beaten(f, .5) + ribs(f, 7, .0042, .04) + .006 * np.exp(-np.abs(f.u - .5) / .025) * ramp(f.edge, .01, .03))
    a = np.radians(np.linspace(-78, 78, 11))[None]
    r = np.linspace(.018, .078, 6)[:, None]
    lobe = 1 + .10 * np.abs(np.cos(a * 3.4))
    fan = c + np.array([.0725, .006, 0]) + np.array([1, 0, 0]) * (.014 * (r / .078) ** 2)[..., None] + (r * lobe * np.sin(a))[..., None] * UP - (r * lobe * np.cos(a))[..., None] * np.array([0, .9, 0])
    smith.plate("Poleyn_Fan", fan, c, {"thigh_*": .5, "calf_*": .5}, sides="lrt", levels=4, rim=.0036, detail=lambda f: beaten(f, .3) + .0030 * (np.abs(np.cos(np.pi * (f.u - .5) * 5)) ** .6 - .5) * ramp(f.v, .1, .5))
    leg = fit.around(hip, knee, front, .125, -.3, 1.3, (10, 6))
    calf = fit.around(knee, ankle, front, .10, -.3, 1.3, (8, 6))
    for name, f_, lo, hi, off, bone in (("Poleyn_Upper", leg, .800, .950, .0200, "thigh_*"), ("Poleyn_Lower", calf, .070, .215, .0205, "calf_*")):
        turns = np.linspace(-98, 98, 13)
        t, s = grid(turns, lo, hi, 5)
        smith.plate(name, f_(t, s, off), knee, {bone: 1.}, sides="b" if "Upper" in name else "t", levels=3, rim=.0032, detail=lambda f: beaten(f, .4))
    turns = np.linspace(-175, 175, 19)
    t, s = grid(turns, .145 + .03 * np.cos(np.radians(turns)), .935 + .035 * np.cos(np.radians(turns * 1.)), 13)
    smith.plate("Greave", calf(t, s, .0115 + .0070 * np.exp(-np.abs(t) / 8) + .007 * ramp(s, .88, .98)), (knee + ankle) / 2, {"calf_*": 1.}, sides="bt", levels=4, rim=.0040, detail=lambda f: beaten(f, .9))

    # The foot: plates from the instep to the toes.
    ball, toe = b["ball_r"][0], b["ball_r"][1]
    heel = ankle + [0, -.055, -.055]
    toe = toe + unit((toe - ankle) * [1, 1, 0]) * .030
    way = unit((toe - heel) * [1, 1, 0])
    side = np.cross(way, UP)
    long = (toe - heel) @ way
    floor = .004
    lanes = [(.18, .46, "foot_*"), (.40, .57, "foot_*"), (.515, .665, "foot_*"), (.61, .745, "foot_*"), (.695, .825, "ball_*"), (.78, 1.03, "ball_*")]
    for i, (v0, v1, bone) in enumerate(lanes):
        rows = 5 if i < 5 else 8
        v = np.linspace(v1, v0, rows)[:, None]
        high = np.interp(v, [.18, .30, .45, .60, .75, .88, .97, 1.03], [.128, .112, .088, .070, .058, .050, .036, .001]) + .0030 * (5 - i) / 5 + .0018
        half = np.interp(v, [.18, .30, .45, .60, .75, .88, .97, 1.03], [.048, .048, .052, .058, .061, .055, .038, .001]) + .0014 * (5 - i) / 5
        u = np.radians(np.linspace(-90, 90, 13))[None]
        bow = np.sign(np.sin(u)) * np.abs(np.sin(u)) ** .85
        c = heel * [1, 1, 0] + way * (v * long)[..., None] + [0, 0, floor]
        drop = -.012 * np.abs(np.sin(u)) * (i < 5)
        p = c + (half * bow)[..., None] * side + (high * np.cos(u) ** .80)[..., None] * UP + (drop)[..., None] * way
        smith.plate(f"Sabaton_{i + 1}", p, c[0, 0] + UP * .01, {bone: 1.}, sides="b" if i < 5 else "", levels=3, rim=.0028, thick=.0020, detail=lambda f: beaten(f, .4) + .0026 * np.exp(-np.abs(f.u - .5) / .03) * ramp(f.edge, .004, .012))
    v = np.linspace(.0, .24, 6)[:, None]
    u = np.radians(np.linspace(90, 270, 13))[None]
    p = heel * [1, 1, 0] + [0, 0, floor] + way * (.060 + .070 * np.cos(u) * (1 - .10 * v / .24))[..., None] + side * (.041 * np.sin(u))[..., None] + UP * (v * .40)[..., None]
    smith.plate("Sabaton_Heel", p, heel * [1, 1, 0] + way * .06 + UP * .05, {"foot_*": 1.}, sides="t", levels=3, rim=.0030, thick=.0020, detail=lambda f: beaten(f, .4))
