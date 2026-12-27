"""The bones of a Mossbound, but for its skull. Each is built in the frame of the joint that moves it.

They have a person's proportions, but are half as thick again: thin ones would vanish in the game.
"""

import numpy as np

from kit import carve, egg, noise, rod, smax, smin, spline, unit
from pose import FORE, GRIP, HIP, SHIN, SHOULDER, THIGH, UPPER
from shapes import Limb, at, groove, pick

FINE = .0015


def bone(part, shape, low, high, voxel=.0022, grain=(1, 1, .12), rough=1., k=None):
    """Carves bone that has lain in the ground: pitted, and cracked along its grain."""
    grain = np.array(grain, float)

    def worn(p):
        q = p * grain
        cracks = .0013 * groove(q + 3, 42, 7) * np.clip((noise(p, 14) - .42) * 5, 0, 1)
        pits = .0016 * np.clip(noise(p, 120) - .62, 0, 1) * 3
        return shape(p) + rough * (cracks + pits - .0022 * (noise(p, 38) - .5))

    return carve(np.array(low, float), np.array(high, float), voxel, worn, part, k=k or stained)


def stained(p):
    """How pale it is: less so where earth has clung to it."""
    return np.clip(.15 + 1.0 * noise(p, 17) + .30 * (noise(p, 55) - .5), 0, 1)


# --- Legs ------------------------------------------------------------------

def thigh(part, s):
    line = Limb([(s * .040, -.004, -.030), (s * .040, .010, -.12), (s * .024, .017, -.24), (s * .006, .006, -THIGH + .06), (0, 0, -THIGH + .02)],
                [.0205, .0180, .0168, .0185, .0270], 12)

    def shape(p):
        d = egg(p, (0, 0, 0), (.0270, .0270, .0270))
        d = smin(d, rod(p, (0, 0, 0), (s * .038, -.004, -.030), .0150, .0190), .008)
        d = smin(d, line(p), .012)
        d = smin(d, egg(p, (s * .053, -.008, -.018), (.0170, .0215, .0250)), .010)  # Where muscles held on.
        d = smin(d, egg(p, (-s * .012, -.014, -.070), (.012, .012, .016)), .012)
        for x in (-.0225, .0225):
            d = smin(d, egg(p, (x, -.006, -THIGH + .012), (.0205, .0320, .0265)), .008)
        return smax(d, -egg(p, (0, -.034, -THIGH + .002), (.0085, .022, .022)), .005)

    bone(part, shape, (-.09, -.06, -THIGH - .04), (.09, .06, .05))


def shin(part, s):
    line = Limb([(0, .002, -.030), (0, .008, -.09), (s * .001, .004, -.20), (-s * .002, 0, -SHIN + .06), (-s * .003, 0, -SHIN + .012)],
                [.0300, .0205, .0165, .0150, .0200], 12)
    thin = Limb([(s * .036, -.014, -.036), (s * .037, -.014, -.12), (s * .034, -.012, -.25), (s * .028, -.008, -SHIN + .03), (s * .026, -.006, -SHIN - .010)],
                [.0125, .0082, .0080, .0088, .0125], 10)

    def shape(p):
        d = egg(p, (0, -.002, -.018), (.0420, .0290, .0165))
        d = smin(d, line(p), .012)
        d = smin(d, rod(p, (0, .021, -.045), (0, .013, -.22), .0085, .0060), .010)  # The crest.
        d = smin(d, egg(p, (-s * .023, 0, -SHIN - .002), (.0105, .0165, .0180)), .008)
        d = np.minimum(d, thin(p))
        return np.minimum(d, smin(egg(p, (0, .0295, .016), (.0245, .0120, .0260)), rod(p, (0, .036, .004), (0, .027, -.052), .0060, .0050, (1.6, 1, 1)), .008))  # The kneecap.

    bone(part, shape, (-.08, -.06, -SHIN - .04), (.08, .08, .07))


def foot(part, s, lost=()):
    """Flat on the ground, which is at -.082. `lost` are toes that are gone."""
    lumps = [((0, .006, -.016), (.0220, .0300, .0195)), ((s * .002, -.036, -.049), (.0205, .0390, .0290)), ((-s * .010, .045, -.028), (.0190, .0110, .0170)),
             ((s * .021, .040, -.050), (.0145, .0220, .0160)), ((-s * .020, .066, -.040), (.0110, .0140, .0165)),
             ((-s * .003, .066, -.036), (.0090, .0130, .0155)), ((s * .011, .063, -.042), (.0090, .0130, .0145))]
    bones = []
    for n, (x, x0, y1, r, long) in enumerate(((-.034, -.022, .142, .0088, .062), (-.012, -.005, .152, .0064, .060), (.006, .007, .147, .0062, .056),
                                              (.023, .017, .138, .0062, .050), (.040, .027, .124, .0064, .042))):
        base, head = at(s * x0, .074 - n * .003, -.044 - .002 * n), at(s * x, y1, -.082 + r * 1.45)
        middle = (base + head) / 2 + at(0, 0, .007)
        bones.append((Limb([base, middle, head], [r * 1.35, r * .86, r * 1.15], 6), head, r * 1.42))
        if n in lost:
            continue
        way = unit(at(s * x * .5, .10, 0))
        joints = [head]
        for part_, lift in (((.50, .011), (.80, .008), (1., .001)) if n else ((.62, .006), (1., .001))):
            joints.append(at(*(head + way * long * part_)[:2], -.082 + r * .95 + lift))
        for a, b in zip(joints, joints[1:]):
            tip = b is joints[-1]
            bones.append((Limb([a + (b - a) * .10, (a + b) / 2, b - (b - a) * (0 if tip else .08)], [r * 1.18, r * .80, r * (.62 if tip else 1.02)], 5), a, r * 1.2))

    def shape(p):
        d = np.full(p.shape[:-1], 9.)
        for center, size in lumps:
            d = smin(d, egg(p, center, size), .0015)
        for line, end, r in bones:
            d = smin(d, smin(line(p), egg(p, end, (r, r, r)), .004), .0012)
        return smax(d, -.0818 - p[..., 2], .002)

    bone(part, shape, (-.09, -.10, -.09), (.09, .24, .02), FINE, (1, .15, 1), .8)


# --- Arms ------------------------------------------------------------------

def upper_arm(part, s):
    line = Limb([(s * .004, -.002, -.020), (s * .004, 0, -.09), (s * .001, .002, -.19), (0, -.002, -UPPER + .05), (0, 0, -UPPER + .014)],
                [.0215, .0158, .0142, .0155, .0150], 12)

    def shape(p):
        d = egg(p, (-s * .008, -.004, 0), (.0260, .0255, .0255))
        d = smin(d, egg(p, (s * .014, .006, -.010), (.0165, .0190, .0225)), .010)
        d = smin(d, line(p), .012)
        d = smin(d, rod(p, (-.031, -.002, -UPPER + .018), (.030, -.002, -UPPER + .018), .0105, .0105), .014)
        d = smin(d, rod(p, (-.020, .002, -UPPER + .002), (.022, .002, -UPPER + .002), .0145, .0135), .008)
        return smax(d, -egg(p, (0, -.020, -UPPER + .022), (.0110, .0100, .0130)), .004)

    bone(part, shape, (-.07, -.05, -UPPER - .03), (.07, .05, .04))


def forearm(part, s):
    ulna = Limb([(-s * .004, -.020, .020), (-s * .006, -.010, -.016), (-s * .013, -.008, -.10), (-s * .015, -.004, -.21), (-s * .017, 0, -FORE + .010)],
                [.0125, .0150, .0108, .0088, .0102], 12)
    radius = Limb([(s * .016, .005, -.020), (s * .014, .005, -.045), (s * .024, .005, -.13), (s * .022, .004, -.22), (s * .010, .002, -FORE + .012)],
                  [.0130, .0092, .0100, .0108, .0180], 12)

    def shape(p):
        d = smin(ulna(p), egg(p, (-s * .005, .008, -.018), (.0110, .0110, .0085)), .008)
        d = smax(d, -egg(p, (-s * .004, .006, .003), (.030, .0150, .0125)), .004)  # Where the upper arm turns in it.
        return np.minimum(d, smin(radius(p), egg(p, (s * .018, .002, -FORE + .006), (.0100, .0120, .0130)), .008))

    bone(part, shape, (-.06, -.06, -FORE - .03), (.06, .05, .05))


# Of each finger, from the first to the little one: how far across the palm its knuckle is, how far down,
# how long its three bones are, and how thick.
FINGERS = ((.0315, -.1010, (.0500, .0320, .0265), .0076), (.0100, -.1050, (.0550, .0360, .0285), .0080),
           (-.0115, -.1015, (.0520, .0335, .0275), .0076), (-.0310, -.0945, (.0420, .0265, .0235), .0068))
WRIST_BONES = (((.017, .001, -.012), (.0120, .0100, .0095)), ((.002, .002, -.010), (.0105, .0100, .0095)), ((-.013, .001, -.012), (.0100, .0095, .0095)),
               ((-.017, -.008, -.017), (.0065, .0065, .0070)), ((.023, -.002, -.030), (.0100, .0095, .0095)), ((.010, .003, -.029), (.0085, .0095, .0095)),
               ((-.004, .003, -.030), (.0095, .0100, .0115)), ((-.018, .001, -.029), (.0095, .0095, .0100)))


def hand(part, thumb, chains, lost=()):
    """`thumb` is 1 if it's on the +X side. `chains` has the joints of each finger, then those of the thumb."""
    m = at(thumb, 1, 1)
    bones = []
    for n, ((x, z, _, r), chain) in enumerate(zip(FINGERS, chains)):
        head = at(x, 0, z)
        base = at(x * .62, .002, -.040)
        bones.append((Limb([base * m, ((base + head) / 2 + at(0, .003, 0)) * m, head * m], [r * 1.25, r * .82, r * 1.10], 6), head * m, r * 1.38))
        if n not in lost:
            bones += phalanges(chain, r)
    chain = chains[4]
    bones.append((Limb([at(.026, -.004, -.034) * m, (at(.026, -.004, -.034) * m + chain[0]) / 2 + at(0, .002, 0), chain[0]], [.0110, .0080, .0098], 6), chain[0], .0112))
    bones += phalanges(chain, .0086)

    def shape(p):
        d = np.full(p.shape[:-1], 9.)
        for center, size in WRIST_BONES:
            d = smin(d, egg(p, at(*center) * m, size), .0012)
        for line, end, r in bones:
            d = smin(d, smin(line(p), egg(p, end, (r, r, r)), .003), .0010)
        return d

    points = np.vstack([line.c for line, _, _ in bones])
    bone(part, shape, np.minimum(points.min(0), -.03) - .02, np.maximum(points.max(0), .02) + .02, FINE, (1, 1, .3), .55)
    return shape


def phalanges(chain, r):
    out = []
    for a, b in zip(chain, chain[1:]):
        last = b is chain[-1]
        # The last bone is a blunt point, as the nail is gone.
        out.append((Limb([a + (b - a) * .08, a * .55 + b * .45, b - (b - a) * (0 if last else .07)], np.array([1.12, .74, .42 if last else .98]) * r, 6), a, r * 1.20))
    return out


def open_hand(part, thumb=1, curl=(.42, .50, .55, .70), lost=()):
    """Reaches: the fingers are spread, and bent like a rake."""
    m, chains = at(thumb, 1, 1), []
    for (x, z, longs, _), bend, spread in zip(FINGERS, curl, (.20, .05, -.10, -.27)):
        p, a, chain = at(x, 0, z), bend * .35 - .10, []
        chain.append(p * m)
        for long in longs:
            p = p + long * 1.12 * at(np.sin(spread) * np.cos(a), -np.sin(a), -np.cos(a) * np.cos(spread))
            chain.append(p * m)
            a += bend
        chains.append(chain)
    p, chain = at(.050, -.016, -.066), []
    for way, long in ((None, 0), (at(.62, -.42, -.70), .046), (at(.38, -.62, -.72), .036)):
        p = p if way is None else p + unit(way) * long
        chain.append(p * m)
    return hand(part, thumb, [*chains, chain], lost)


def closed_hand(part, thumb=-1, r=.0185):
    """Around a handle that lies along X, through GRIP. Its fingers go around as far as their bones are long."""
    m, chains = at(thumb, 1, 1), []
    middle = GRIP[1:]
    for n, (x, z, longs, thick) in enumerate(FINGERS):
        p = at(-middle[0], z - middle[1])  # Across the handle: y, z.
        far, a = np.linalg.norm(p), np.arctan2(p[1], p[0])
        rho = r + thick * 1.05
        chain = [at(x, 0, z) * m]
        for i, long in enumerate(longs):
            # Down onto the handle, then around it.
            to = max(rho, far - .012) if i == 0 else rho
            c = np.clip((far * far + to * to - long * long) / (2 * far * to), -1, 1)
            a, far = a - np.arccos(c), to
            chain.append(at(x + (i + 1) * .0012 * (1.5 - n), middle[0] + far * np.cos(a), middle[1] + far * np.sin(a)) * m)
        chains.append(chain)
    rho = r + .0092
    chain = [at(.050, -.018, -.066) * m]
    for a, x in ((3.30, .056), (4.15, .046)):  # The thumb comes around the other way.
        chain.append(at(x, middle[0] + rho * np.cos(a), middle[1] + rho * np.sin(a)) * m)
    return hand(part, thumb, [*chains, chain])


# --- Trunk -----------------------------------------------------------------

SPINE = at((0, .000, -.010), (0, -.016, .080), (0, -.024, .170), (0, -.016, .255), (0, .010, .330), (0, .046, .385), (0, .078, .420))
FRONT = ((.082, .292), (.128, .118))  # Of the breastbone: y and z of its top and its end.


def vertebra(p, center, up, size, spike):
    """`spike` is how long its back point is."""
    front = unit(at(0, 1, 0) - up * up[1])
    q = p - center
    q = np.stack([q[..., 0], q @ front, q @ up], -1) / size
    d = egg(q, (0, .006, 0), (.0205, .0170, .0125))
    d = smin(d, rod(q, (0, -.010, 0), (0, -.018 - spike, -.010 - spike * .5), .0068, .0062), .006)
    x = np.stack([np.abs(q[..., 0]), q[..., 1], q[..., 2]], -1)
    return smin(d, rod(x, (.008, -.008, 0), (.030, -.016, .003), .0062, .0056), .005) * size


def column(part, points, n, size, spike, loose=.0):
    """A row of vertebrae along a line."""
    line = spline(points, n)
    ways = unit(np.gradient(line, axis=0))
    knots = [(c + at(pick(-1, 1), pick(-1, 1), 0) * loose, w) for c, w in zip(line, ways)]
    sizes, spikes = np.linspace(*size, n), np.linspace(*spike, n)

    def shape(p):
        d = np.full(p.shape[:-1], 9.)
        for (c, w), a, b in zip(knots, sizes, spikes):
            d = np.minimum(d, vertebra(p, c, w, a, b))
        return d

    bone(part, shape, line.min(0) - [.06, .09, .05], line.max(0) + [.06, .05, .04], .0023, (1, 1, 1), .8)


def rib_line(n, s):
    """The middle of a rib, counted from the top: from the spine round to the front."""
    z = .318 - .0335 * n
    y0 = np.interp(z, SPINE[:, 2], SPINE[:, 1]) - .004
    wide = (.066, .098, .121, .136, .145, .150, .151, .146, .134, .116)[n]
    end_z = FRONT[0][1] - .0265 * n
    y1 = np.interp(end_z, [FRONT[1][1], FRONT[0][1]], [FRONT[1][0], FRONT[0][0]])
    if n > 6:
        end_z, y1 = z - .055, .085 - .02 * (n - 7)
    middle, deep = (y0 + y1) / 2, (y1 - y0) / 2
    drop = .030 + .0085 * n
    out = []
    for a, fall in ((8, 0.), (38, .10), (72, .42), (104, .78), (132, 1.)):
        a = np.radians(a)
        out.append(at(s * wide * np.sin(a), middle - deep * 1.08 * np.cos(a) - .012 * np.sin(a), z + .006 - drop * fall))
    if n <= 6:
        out += [at(s * wide * .42, y1 - .006, (z - drop) * .35 + end_z * .65), at(s * .014, y1, end_z)]
    else:
        out[-1] = out[-1] * [.94, 1, 1]
    return np.array(out)


def ribs(part, broken=None):
    """`broken` says, for a side and a rib, how much of it is left."""
    broken = broken or {}
    for s in (1, -1):
        for n in range(10):
            left = broken.get((s, n), 1.)
            line = spline(rib_line(n, s), 40)[: max(4, int(40 * left))]
            if left <= 0:
                continue
            r = .0114 + .0010 * np.sin(n * 1.7 + s)
            ends = [.80, 1.05, 1.08, 1, 1, .98, 1.04, 1.02] if left == 1 else [.80, 1.05, 1.05, 1, 1, .95, .72, .25]
            line = line + np.array([0, 0, 1]) * (pick(-.003, .003) * np.linspace(0, 1, len(line))[:, None])
            part.tube(line, np.array(ends) * r, sides=16, step=.0035, ridge=.07, wobble=.004, wide=((0, .18, 1), 1.8), k=pick(.35, .95), tip_k=pick(.1, .8))
    top, end = at(0, FRONT[0][0] + .004, FRONT[0][1] + .010), at(0, FRONT[1][0] + .003, FRONT[1][1])

    def breast(p):
        d = rod(p, top, top * .72 + end * .28, .0225, .0140, (1, .42, 1))
        d = smin(d, rod(p, top * .70 + end * .30, end, .0140, .0165, (1, .42, 1)), .006)
        return smin(d, rod(p, end, end + at(0, .004, -.035), .0080, .0045, (1, .6, 1)), .006)

    bone(part, breast, end - [.05, .06, .05], top + [.05, .04, .04], .0017)


def collar(part):
    """Collarbones and shoulder blades."""
    for s in (1, -1):
        tip = at(s * .200, .034, .352)
        part.tube([(s * .016, .084, .306), (s * .060, .094, .318), (s * .115, .066, .338), (s * .165, .038, .352), tip], [.0120, .0090, .0088, .0098, .0115], sides=14,
                  step=.004, ridge=.08, wobble=.004, k=.75)
        socket = SHOULDER * [s, 1, 1] + at(-s * .034, -.006, -.002)
        low, inner = at(s * .120, -.060, .150), at(s * .078, -.052, .318)

        def blade(p, s=s, tip=tip, socket=socket, low=low, inner=inner):
            q = p + at(0, 1, 0) * (.10 * np.abs(p[..., 0:1]) ** 1.2)
            normal = unit(np.cross(inner - low, socket - low))
            d = np.abs((q - low) @ normal) - .0042
            for a, b in ((low, inner), (inner, socket), (socket, low)):
                out = unit(np.cross(b - a, normal))
                out = out * -np.sign(out @ ((low + inner + socket) / 3 - a))
                d = smax(d, (q - a) @ out - .008, .006)
            d = smin(d, rod(p, inner * .6 + low * .4 + at(0, -.006, .02), tip + at(0, -.028, .002), .0060, .0100), .008)
            d = smin(d, rod(p, tip + at(0, -.028, .002), tip, .0110, .0105, (1, 1, .7)), .006)
            d = smin(d, egg(p, socket, (.0140, .0210, .0240)), .010)
            return smin(d, rod(p, socket + at(0, .010, .020), socket + at(s * .012, .040, .012), .0080, .0070), .008)

        bone(part, blade, np.minimum(low, tip) - .06, np.maximum(inner, tip) + .06, .0026)


def pelvis(part):
    """In its own frame: the hip joints are at HIP and the spine leaves from its back."""
    def shape(p):
        m = np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)
        # The wings are pieces of a thin bowl.
        q = m - at(.020, .055, .050)
        bowl = np.abs(np.linalg.norm(q / at(1.05, 1.0, 1.0), axis=-1) - .110) - .0050
        d = smax(bowl, egg(m, (.108, -.006, .050), (.052, .085, .066)), .006)
        rim = Limb([(.052, -.074, .050), (.088, -.052, .096), (.124, -.008, .106), (.134, .040, .082), (.124, .062, .048)], [.0120, .0105, .0110, .0120, .0110], 10)
        d = smin(d, rim(m), .010)
        d = smin(d, rod(m, (.112, .038, .030), HIP + at(.004, 0, .010), .0140, .0230), .014)
        d = smin(d, rod(m, (.066, -.060, .040), HIP + at(-.004, -.008, .014), .0180, .0200), .014)
        d = smin(d, egg(m, HIP, (.0330, .0330, .0330)), .010)
        d = smin(d, rod(m, HIP + at(-.012, .016, -.006), (.010, .066, -.050), .0125, .0125), .010)  # Forward to where they meet.
        d = smin(d, rod(m, HIP + at(-.006, -.018, -.012), (.062, -.032, -.098), .0150, .0165), .010)  # What it sat on.
        d = smin(d, rod(m, (.062, -.030, -.100), (.012, .058, -.062), .0110, .0100), .008)
        d = smax(d, -egg(m, HIP + at(.012, .002, -.002), (.0285, .0285, .0285)), .004)
        return smin(d, np.minimum(rod(p, (0, -.072, .070), (0, -.092, .000), .0300, .0200, (1.15, .7, 1)), rod(p, (0, -.092, .000), (0, -.074, -.050), .0190, .0070, (1.1, .7, 1))), .010)

    bone(part, shape, (-.17, -.13, -.14), (.17, .11, .14), .0024, (1, 1, 1))
