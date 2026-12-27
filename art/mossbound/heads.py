"""Puts a head together: skull, jaw, antlers, moss, ember and what the dead one wore."""

import numpy as np

import skull
from cloth import bandage, sheet
from growth import drapes, fruiting, heap, moss_on
from kit import TAU, carve, noise, rng, settle, smax, spline, unit
from shapes import at, ball, begin, pick, skin, turned
from skull import BIG, HINGE, SOCKET


def head(look, put):
    """`put` gives the part with a name. All but the jaw are built in the frame of the head."""
    seed, fine = look["seed"], look.get("fine", .28)
    begin(seed)
    shape = skull.skull(put("Skull"), look)
    solid = shape
    if not look.get("no_jaw"):
        jaw = skull.jaw(put("Jaw"), look)
        turn = turned(*look["jaw"])
        jaw_here = lambda p: jaw((p - HINGE) @ turn)
        solid = lambda p: np.minimum(shape(p), jaw_here(p))

    begin(seed + 100)
    lines = []
    for one, grips in zip(look["antlers"], look["grips"]):
        beam = np.array(one["beam"]) * BIG
        lines.append(skull.antler(put("Antlers"), beam, [(a, np.array(b) * BIG, c) for a, b, c in one["tines"]], [r * 1.10 for r in one["r"]]))
        skull.grip_roots(put("HeadRoots"), shape, beam[0] * .5 + beam[1] * .5, grips, .0058, k=(.35, .8))

    begin(seed + 200)
    moss, tress = put("HeadMoss"), put("HeadTresses")
    mounds = np.array([(x * BIG, y * BIG, z * BIG, r * BIG) for x, y, z, r in look["head_moss"]])

    def mossy(p):
        d = heap(p, mounds, .010)
        return d - .010 * (noise(p, 30) - .5) - .006 * (noise(p, 80) - .5)

    grow_on(moss, lambda p: smax(mossy(p), -(shape(p) + .004), .004), mounds, int(9_000 * fine), int(5_500 * fine ** .7), .0030)
    v, n = skin(moss)
    low = v[(n[:, 2] < -.2) & (v[:, 1] < .02)]
    if len(low):
        drapes(tress, low, 22, .04, .12, 6, .008, .0014)
    fruiting(put("MossFruit"), v[n[:, 2] > .6], n[n[:, 2] > .6], 40, .016, .034)

    s = look["ember"]
    p = SOCKET[s] - at(0, .016, 0)
    ball(put("Ember"), p, .0100, 34, .75, 0)
    ember = put("Ember")
    ember.k[-1] = np.clip(1.05 - np.linalg.norm((ember.v[-1] - p - at(0, .010, 0)), axis=1) / .013, .06, 1)
    for _ in range(7):  # Fine roots in the socket, around it.
        a = pick(0, TAU)
        out = at(np.cos(a), 0, np.sin(a))
        b = p + out * .024 + at(0, pick(.004, .018), 0)
        put("HeadRoots").tube([b, p + out * .014 + at(0, .010, 0), p + turned(0, .9, 0) @ out * .010 + at(0, -.004, 0)], [.0024, .0018, .0010], sides=7, step=.003, wobble=.004, k=.4)
    if not look.get("socket_root"):  # The other one is full of moss.
        eye = SOCKET[-s]
        plug = [(*(eye + at(pick(-.009, .009), pick(-.014, .004), pick(-.008, .008))), pick(.012, .017)) for _ in range(6)]
        if look.get("tears"):
            x = look["tears"]
            track = np.array([(.0300, .092, .0240), (.0285, .091, .0120), (.0310, .084, .0000), (.0330, .078, -.0140), (.0320, .080, -.0320), (.0290, .082, -.0480)]) * [x, 1, 1] * BIG
            track = settle(solid, spline(track, 15), 0, 10)
            plug += [(*q, r) for q, r in zip(track, np.interp(np.arange(15), [0, 3, 14], [.0095, .0062, .0030]) * rng.uniform(.75, 1.25, 15))]
        plug = np.array(plug)
        grow_on(moss, lambda p: heap(p, plug, .004) - .004 * (noise(p, 90) - .5), plug, 2_200, 1_500, .0014, (.004, .0075), .62)
        drapes(tress, plug[-2:, :3] if look.get("tears") else plug[:, :3] + at(0, .010, -.012), 5, .02, .055, 4, .003, .0011)

    begin(seed + 300)
    if look.get("chin_cloth"):
        chin_cloth(put("ChinCloth"), solid)
    if look.get("veil"):
        for x0, x1, x2, z0, z2 in ((-.020, -.010, -.028, .125, -.045), (.006, .016, .010, .128, -.060), (.030, .040, .024, .118, -.050), (-.044, -.040, -.050, .110, -.030),
                                   (.052, .054, .050, .100, -.030), (-.004, -.020, -.006, .126, -.055)):
            line = at((x0 * 1.3, -.030, .140), (x0 * 1.1, .030, .138), (x0, .072, z0 - .020), (x1, .094, .066), ((x1 + x2) / 2 + pick(-.01, .01), .106, .020), (x2, .098, -.012), (x2, .086, z2)) * BIG
            line = spline(line, 20)
            d = solid(line)
            line = np.where((d < .004)[:, None], settle(solid, line, .004, 12), line)
            r = pick(.0040, .0068)
            put("HeadRoots").tube(line, [r * .25, r * .8, r * 1.1, r, r * .8, r * .2], sides=14, step=.0035, wobble=.010, k=pick(.35, .8))
        for z in (.052, .006):
            line = settle(solid, at((-.066, .050, z + .01), (-.030, .095, z), (.010, .108, z - .006), (.045, .086, z + .008), (.068, .040, z + .012)) * BIG, .005, 12)
            put("HeadRoots").tube(line, [.0014, .0036, .0040, .0034, .0010], sides=12, step=.0035, wobble=.012, k=.6)
    if look.get("beard"):
        for _ in range(26):
            a = pick(-1.25, 1.25)
            p = at(np.sin(a) * .040, .012 + np.cos(a) * .055, -.012) * BIG
            long = pick(.05, .13) * (1.15 - .4 * abs(a))
            r = pick(.0022, .0056)
            put("HeadRoots").tube([p + at(0, -.004, .016), p, p + at(pick(-.012, .012), pick(-.004, .012), -long * .5), p + at(pick(-.02, .02), pick(-.02, .01), -long)],
                                  [r, r * 1.1, r * .7, .0004], sides=9, step=.004, wobble=.016, k=pick(.3, .9))
    if look.get("stuffed"):
        plug = np.array([(*(at(pick(-.020, .020), pick(.026, .062), pick(-.050, -.030)) * BIG), pick(.011, .018)) for _ in range(12)])
        grow_on(moss, lambda p: smax(heap(p, plug, .006) - .006 * (noise(p, 80) - .5), -solid(p) + .001, .002), plug, 2_600, 1_700, .0018)
        drapes(tress, plug[:, :3] + at(0, .010, -.012), 9, .04, .10, 5, .005, .0012)
    # What it hangs on: roots from the neck, around the joint.
    begin(seed + 400)
    for _ in range(15):
        a = pick(0, TAU)
        p = at(np.sin(a) * .045, -.020 + np.cos(a) * .050, -.050)
        q = settle(shape, at(np.sin(a) * .050, -.026 + np.cos(a) * .060, .020) * BIG, .003, 12)
        end = settle(shape, q + at(np.sin(a) * .03, np.cos(a) * .02 - .01, pick(.02, .06)), .002, 12)
        if end[1] > .035:
            continue
        r = pick(.0035, .0075)
        put("HeadRoots").tube([p, (p + q) / 2 + at(np.sin(a), np.cos(a), 0) * .006, q, end], [r, r * 1.1, r, r * .2], sides=12, step=.004, wobble=.008, k=pick(.2, .7))
    return solid


def grow_on(moss, shape, mounds, blades, rosettes, voxel=.0022, length=(.005, .012), size=1.):
    """Carves mounds of moss and covers them with leaves."""
    first = moss.count
    before = len(moss.v)
    low, high = (mounds[:, :3] - mounds[:, 3:]).min(0) - .02, (mounds[:, :3] + mounds[:, 3:]).max(0) + .02
    carve(low, high, voxel, shape, moss, k=lambda p: np.clip(.12 + .30 * noise(p, 30), 0, 1))
    v, f = moss.v[before], moss.f[before] - first
    n = np.zeros_like(v)
    side = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for c in range(4):
        np.add.at(n, f[:, c], side)
    moss_on(moss, v, unit(n), lambda p: np.ones(len(p)), blades, rosettes, up=-1.2, length=length, size=size)


def chin_cloth(part, solid):
    """A strip from under the chin, over the temples, to a knot on the crown."""
    middle = at(0, .045, .032) * BIG
    th = np.linspace(-np.pi + .30, np.pi + .30, 90)
    far = np.zeros(90)
    for i, a in enumerate(th):  # The outermost point each way.
        way = at(np.sin(a), 0, np.cos(a))
        r = np.linspace(.030, .165, 160)
        p = middle + way * r[:, None] + at(0, .010, 0) * np.cos(a)
        inside = np.flatnonzero(solid(p) < .001)
        far[i] = r[inside[-1]] if len(inside) else .05
    for _ in range(5):  # Pulled tight, so it bridges hollows.
        far = np.maximum(far, (np.roll(far, 3) + np.roll(far, -3)) / 2)
    ring = middle + np.stack([np.sin(th), .16 * np.cos(th), np.cos(th)], 1) * (far + .002)[:, None]
    for shift, wide, seed, k in ((-.018, .026, 1, .35), (-.004, .022, 5, .50)):
        line = ring + at(0, 1, 0) * (shift + .006 * np.sin(th * 2 + seed))[:, None] + (ring - middle) * (.010 if seed == 1 else .022)
        bandage(part, solid, line, (0, 1, 0), wide, k, rows=230, columns=15, seed=seed, threads=60)
    top = ring[np.argmin(np.abs(th - .20))] + at(0, 0, .010)
    knot(part, top)


def knot(part, p):
    """Two loops pulled through each other, and two torn ends."""
    for turn, lean in ((.3, .5), (1.9, -.4)):
        c, s = np.cos(turn), np.sin(turn)
        th = np.linspace(0, TAU, 26)
        ring = p + np.stack([np.cos(th) * c * .013, np.cos(th) * s * .013, np.sin(th) * .009], 1) + at(-s, c, 0) * (np.sin(th) * .006 * lean)[:, None]
        part.tube(ring, [.0062, .0070, .0058, .0068, .0062], sides=16, step=.0018, ridge=.30, wobble=.003, k=.35)
    for side, long in ((1, .075), (-1, .052)):
        t = np.linspace(0, 1, 30)
        line = p + np.stack([side * (.010 + long * .75 * t), -.010 * t + .012 * np.sin(t * 5), .010 + .020 * np.sin(t * 2.2) - .060 * t ** 2], 1)
        u = np.linspace(-.5, .5, 9)
        wide = .010 + .018 * t
        across = unit(np.stack([.2 * np.sin(t * 4), np.ones(30), .5 * np.sin(t * 3 + side)], 1))
        q = line[:, None] + across[:, None] * (u[None] * wide[:, None])[..., None] + at(0, 0, 1) * (.0025 * np.sin(u * 14 + side) * t[:, None])[..., None]
        keep = 27 - 7 * noise(np.stack([u * 9, 0 * u, 0 * u], -1) + side, 1)[None] - np.arange(30)[:, None]
        sheet(part, q, .0012, .3 + .3 * t[:, None], keep, threads=26)
