"""The Marshal's helm, in the likeness of a heron: a bowl with a comb that runs out into a beak over the
nose, cheek plates like folded wings, and a wing of real feathers on each side."""

import numpy as np

from feathers import Plumage, heron
from mathutils import Vector

from kit import say, unit
from plates import Bits, Fit, Smith, beaten, brass, dome, finest, steel
from tools import ramp

UP = np.array([0., 0, 1])


def over(tree, c, way, gap):
    """Points in the given ways from a middle, or from one for each, so far outside of the skin. Hollows are bridged: it's a shell
    of steel, and there's a lining of a few millimetres under it."""
    c = np.broadcast_to(c, way.shape)
    r = np.empty(way.shape[:2])
    for i, j in np.ndindex(*r.shape):
        hit = tree.ray_cast(Vector(c[i, j] + way[i, j] * .4), Vector(-way[i, j]), .4)
        r[i, j] = .4 - hit[3] if hit[0] is not None else 0
    least = r.copy()
    around = lambda a: sum(np.roll(np.pad(a, 1, "edge"), k, x)[1:-1, 1:-1] for k in (-1, 1) for x in (0, 1)) / 4
    for _ in range(60):
        r = np.maximum(r, around(r))
    for _ in range(3):
        r = np.maximum(r * .5 + around(r) * .5, least)
    return c + way * (r + gap)[..., None]


def build(base, metal=None, gold=None):
    metal, gold = metal or steel(), gold or brass()
    smith, fit = Smith(metal, gold), Fit(base)
    eye = base.between
    c = np.array([0, base.between[1] - .076, eye[2] + .003])  # The middle of his skull, at the height of the ears.
    bones = {"head": 1.}

    def bowl(f):
        d = beaten(f, .5)
        mid = np.abs(f.u - .5)
        comb = .020 * np.exp(-mid / .026) * ramp(f.v, .0, .22) * ramp(-f.v, -1., -.66)
        flutes = .0030 * (np.abs(np.cos(np.pi * (f.u - .5) * 13)) ** .6 - .5) * ramp(mid, .05, .12) * ramp(-mid, -.43, -.36) * ramp(f.v, .10, .24) * ramp(-f.v, -.94, -.80)
        return d + comb + flutes

    # Over the top from just above the brows to the nape. Its poles are at the ears.
    way = unit(dome(c, [0, 1, 0], UP, (1., 1., 1.), (75, -120), (-84, 84), 21, 17) - c)
    p = over(fit.tree, c, way, .0115)
    ear = p[:, [0, -1]].mean(0)[1]  # Where a boss holds wing and cheek plate.

    def crest(bits, ob):  # On top of the comb, as it was sculpted.
        q, n, uv = finest(ob)
        at = (uv - uv.min(0)) / np.ptp(uv, axis=0)
        on = np.flatnonzero((np.abs(at[:, 0] - .5) < 1e-3) & (at[:, 1] > .05) & (at[:, 1] < .90))
        on = on[np.argsort(at[on, 1])][::5]
        bits.line(q[on] + n[on] * .0010, np.interp(np.linspace(0, 1, len(on)), [0, .15, .8, 1], [.0022, .0046, .0042, .0020]), 6)

    smith.plate("Helm_Bowl", p, c, bones, sides="bt", levels=4, detail=bowl, rim=.0052, pair=False, thick=.0030, more=crest)

    # The beak: a slim bar from under the rim down over the nose.
    nose, rim = base.nose, p[0, 8]
    z = np.linspace(rim[2] + .014, nose[2] + .002, 11)
    line = []
    for h in z:
        hit = fit.tree.ray_cast(Vector((.0004, .5, h)), Vector((0, -1, 0)), .5)
        line.append([0, hit[0].y + .0075, h])
    line = np.array(line)
    line[:3, 1] = np.minimum(line[:3, 1], rim[1] - .004)
    for _ in range(3):  # Over the hollow between brow and nose.
        line[1:-1, 1] = np.maximum(line[1:-1, 1], (line[:-2, 1] + line[2:, 1]) / 2)
    half = np.interp(np.linspace(0, 1, 11), [0, .22, .5, .78, .94, 1], [.0200, .0135, .0098, .0115, .0085, .0030])[:, None]
    u = np.linspace(-1, 1, 7)[None]
    p = line[:, None] + (u * half)[..., None] * [1, 0, 0] - (.55 * np.abs(u * half) ** 1.25 * 1.6)[..., None] * [0, 1, 0]
    smith.plate("Helm_Beak", p, c, bones, sides="lrb", levels=3, rim=.0022, pair=False, detail=lambda f: beaten(f, .2) + .0030 * np.exp(-np.abs(f.u - .5) / .10))

    # The cheeks.
    s = np.linspace(0, 1, 13)[:, None]
    fore = np.interp(s, [0, .10, .30, .50, .66, .80, 1.], [37, 30, 31, 38, 46, 54, 52])
    rear = np.interp(s, [0, .2, .5, 1.], [66, 90, 112, 117])
    u = np.linspace(0, 1, 9)[None]
    w = np.radians(fore + (rear - fore) * u)
    low, high = base.chin[2] - .002, eye[2] + .020
    z = low + (high - low) * (s + .14 * u * (1 - s) - .08 * (1 - u) * (1 - s))
    flat = np.stack([np.sin(w), np.cos(w), 0 * w], -1)
    p = over(fit.tree, np.stack([0 * z, 0 * z + c[1], z], -1), flat, (.0080 + .0050 * (1 - s) ** 1.5) * np.ones_like(u))

    def cheek(f):
        return beaten(f, .4) + .0034 * (np.abs(np.cos(np.pi * (f.u * 3.2 + f.v * 1.3))) ** .6 - .5) * ramp(f.edge, .020, .034)

    smith.plate("Helm_Cheek", p, c - [0, 0, .04], bones, sides="lrb", levels=4, detail=cheek, rim=.0040)

    # The tail: three hoops that follow the back of his head, and open a little over the collar.
    turns = np.linspace(93, 267, 17)
    w = np.radians(turns)
    flat = np.stack([np.sin(w), np.cos(w), 0 * w], 1)
    heights = np.linspace(eye[2] - .020, eye[2] - .150, 27)
    r = np.linalg.norm(over(fit.tree, np.stack([0 * heights, 0 * heights + c[1], heights], 1)[:, None], np.broadcast_to(flat, (27, 17, 3)), 0) - np.stack([0 * heights, 0 * heights + c[1], heights], 1)[:, None], axis=2)
    r = np.maximum.accumulate(np.minimum(r, np.linalg.norm(flat * [.080, .112, 0], axis=1)), 0)  # No narrower below than above.
    for i in range(3):
        v = np.linspace(0, 1, 5)[:, None]
        z = eye[2] - .034 - .0270 * i - .0345 * v + 0 * w[None]
        at = np.stack([np.interp(-z[:, k], -heights, r[:, k]) for k in range(17)], 1)
        off = .0085 + .0040 * i + .0055 * v + .0050 * i * v
        p = np.array([0, c[1], 0]) + flat * (at + off)[..., None] + z[..., None] * UP
        smith.plate(f"Helm_Tail_{i + 1}", p, np.array([0, c[1], z.mean()]), bones, sides="lrt", pair=False, levels=3, detail=lambda f: beaten(f, .4), rim=.0030, rivets=[(.06, .5), (.94, .5), (.5, .5)])

    # A boss at each ear, where the wings start.
    knobs = Bits()
    for side in (1, -1):
        root = np.array([side * (ear[0] - .0015), ear[1], ear[2] + .002])
        n = np.array([side, .05, .10])
        knobs.knob(root, n, .0290, .30, 20)
        knobs.knob(root + unit(n) * .0075, n, .0175, .55, 16)
        x = unit(np.cross(unit(n), UP))
        y = np.cross(x, unit(n))
        for a in np.arange(10) / 10 * 2 * np.pi:
            knobs.knob(root + unit(n) * .0075 + .0228 * (np.cos(a) * x + np.sin(a) * y), n, .0037, .8, 6)
    knobs.build("Marshal_Helm_Bosses", gold, bones)
    wings(ear)
    say("helm")
    return smith


def wings(ear):
    cover = heron()
    for side, letter in ((1, "R"), (-1, "L")):
        root = np.array([side * (ear[0] + .0045), ear[1] - .008, ear[2] + .006])
        plumes = Plumage(4)
        for row, (count, long, wide, tone, near) in enumerate([(11, (.170, .370), .038, .34, .000), (10, (.110, .225), .033, .12, .006), (9, (.060, .130), .027, .0, .011)]):
            for i in range(count):
                u = i / (count - 1)  # From the lowest, that points back, to the highest.
                turn = np.radians(-4 + 66 * u ** .92)
                size = long[0] + (long[1] - long[0]) * np.sin(np.pi * (.12 + .72 * u)) ** 1.1 * (.72 + .36 * u)
                lean = .58 - .20 * u
                way = unit(np.array([side * lean, -np.cos(turn), np.sin(turn)]))
                t = np.linspace(0, 1, 9)[:, None]
                start = root + [side * near, .012 - .030 * (1 - u), -.022 + .040 * u]
                line = start + way * size * t + np.array([side * .035, -.085, -.055 * (1 - u)]) * size / .3 * t ** 2
                flat = np.cross(way, [side, .1, .1])
                plumes.add(line, flat, wide * (.82 + .3 * u), tone + .12 * plumes.own.random(), curl=.16 * side, blunt=3.)
        plumes.build("Marshal_Helm_Wing_" + letter, cover, {"head": 1.})
        # Long plumes, as herons have them behind the eye.
        long = Plumage(8)
        for k, (size, rise, far) in enumerate(((.46, .74, .30), (.40, .60, .36), (.33, .48, .40))):
            t = np.linspace(0, 1, 17)[:, None]
            way = unit(np.array([side * far * .75, -1., rise]))
            line = root + [side * .006, -.02, .006 - .012 * k] + way * size * t + np.array([side * .02, -.02, -.13]) * t ** 2.2
            long.add(line, np.cross(way, [side, 0, .2]), .0150, 1., across=3, curl=.0, blunt=1.4)
        long.build("Marshal_Helm_Plumes_" + letter, heron("Marshal Plumes", (.012, .105, .115), (.008, .085, .095), (.010, .030, .034)) if letter == "R" else long_material(), {"head": 1.})


def long_material():
    import bpy
    return bpy.data.materials["Marshal Plumes"]
