"""The Fordwright's head and neck.

In metres, in the head's own space: the eyes are at height 0, the face looks along +Y, and
the crown is .1185 above. `figure.py` says where the head goes.

The face is one surface: how far it is from an upright axis, for each direction and height.
It goes smoothly through landmarks, and lips, folds and wrinkles are relief on it. The nose,
eyelids, ears, jaw and neck are shapes that are blended into it.
"""

import numpy as np

from kit import carve, egg, noise, rng, rod, settle, slope, smax, smin, spline, unit

EYE = np.array([.0315, .0700, .0005])
BALL = .0123
AXIS = -.004  # Where the upright axis is, along y.


def mirrored(p):
    return np.stack([np.abs(p[..., 0]), p[..., 1], p[..., 2]], -1)


def path(p, points, radii, k=.003):
    """A bent rod through several points."""
    d = None
    for a, b, ra, rb in zip(points[:-1], points[1:], radii[:-1], radii[1:]):
        one = rod(p, a, b, ra, rb)
        d = one if d is None else smin(d, one, k)
    return d


def far_from(p, points):
    d = np.full(p.shape[:-1], 9.)
    for a, b in zip(points[:-1], points[1:]):
        d = np.minimum(d, rod(p, a, b, 0, 0))
    return d


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


# --- The face as a map -----------------------------------------------------

# Level by level, from the middle to the side. The nose and the eyes aren't in it.
LANDMARKS = {
    .078: [(0, .0765), (.020, .0745), (.040, .0635), (.055, .0450), (.0640, .0220), (.0690, 0)],
    .060: [(0, .0868), (.020, .0848), (.040, .0745), (.055, .0565), (.0655, .0320), (.0715, .0080), (.0735, -.012)],
    .042: [(0, .0940), (.020, .0922), (.038, .0828), (.052, .0650), (.0622, .0420), (.0692, .0170), (.0740, -.008)],
    .025: [(0, .0968), (.012, .0978), (.025, .0966), (.038, .0888), (.0485, .0748), (.0555, .0590), (.0612, .0410), (.0680, .0165), (.0728, -.006)],
    .013: [(0, .0890), (.012, .0872), (.022, .0884), (.034, .0862), (.0455, .0742), (.0545, .0575), (.0620, .0390), (.0685, .0155), (.0725, -.006)],
    .000: [(0, .0870), (.012, .0805), (.018, .0752), (.0315, .0752), (.046, .0662), (.0555, .0540), (.0635, .0370), (.0690, .0145), (.0720, -.006)],
    -.012: [(0, .0885), (.014, .0830), (.024, .0802), (.034, .0778), (.0460, .0700), (.0570, .0545), (.0645, .0350), (.0688, .0125), (.0705, -.006)],
    -.024: [(0, .0905), (.016, .0862), (.028, .0832), (.040, .0768), (.0508, .0655), (.0592, .0490), (.0650, .0300), (.0678, .0090), (.0688, -.008)],
    -.036: [(0, .0935), (.018, .0890), (.028, .0842), (.040, .0750), (.0500, .0610), (.0572, .0440), (.0620, .0250), (.0652, .0040), (.0660, -.010)],
    -.048: [(0, .0962), (.012, .0948), (.022, .0898), (.032, .0820), (.0425, .0692), (.0510, .0520), (.0570, .0330), (.0606, .0120), (.0620, -.006)],
    -.060: [(0, .0968), (.012, .0952), (.022, .0898), (.031, .0820), (.0410, .0672), (.0486, .0500), (.0545, .0300), (.0585, .0090), (.0595, -.008)],
    -.070: [(0, .0950), (.012, .0933), (.022, .0878), (.031, .0790), (.0400, .0650), (.0474, .0480), (.0532, .0280), (.0568, .0080), (.0575, -.008)],
    -.082: [(0, .0908), (.012, .0893), (.022, .0842), (.031, .0745), (.0395, .0600), (.0462, .0420), (.0512, .0230), (.0540, .0040)],
    -.094: [(0, .0935), (.010, .0922), (.020, .0862), (.030, .0730), (.0380, .0560), (.0440, .0380), (.0490, .0180)],
    -.106: [(0, .0955), (.010, .0938), (.020, .0862), (.029, .0710), (.0360, .0540), (.0410, .0340)],
    -.118: [(0, .0915), (.010, .0895), (.019, .0815), (.027, .0660), (.0330, .0500)],
    -.132: [(0, .0850), (.010, .0830), (.018, .0745), (.025, .0600)],
}
STEP = .0004
WIDE = .085  # Metres for a turn of one radian, on the map.
TURNS = np.arange(-1.92, 1.92, STEP / WIDE)
LEVELS = np.arange(-.136, .100, STEP)


def through(points, values, at):
    """The smoothest surface through some values."""
    def kernel(a, b):
        r2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return r2 * np.log(r2 + 1e-12)

    n = len(points)
    side = np.c_[np.ones(n), points]
    a = np.block([[kernel(points, points) + np.eye(n) * .010, side], [side.T, np.zeros((3, 3))]])
    w = np.linalg.solve(a, np.r_[values, 0, 0, 0])
    return np.concatenate([kernel(q, points) @ w[:n] + np.c_[np.ones(len(q)), q] @ w[n:] for q in np.array_split(at, 40)])


def make_base():
    marks = np.array([(x * s, y, z) for z, row in LANDMARKS.items() for x, y in row for s in ((-1, 1) if x else (1,))])
    turn = np.arctan2(marks[:, 0], marks[:, 1] - AXIS)
    far = np.hypot(marks[:, 0], marks[:, 1] - AXIS)
    # On a coarse grid, as it's smooth.
    t, z = np.linspace(TURNS[0], TURNS[-1], 150), np.linspace(LEVELS[0], LEVELS[-1], 100)
    grid = np.stack(np.meshgrid(t * WIDE, z, indexing="ij"), -1).reshape(-1, 2)
    r = through(np.c_[turn * WIDE, marks[:, 2]] * 10, far, grid * 10).reshape(150, 100)
    r = np.stack([np.interp(LEVELS, z, row) for row in r])
    return np.stack([np.interp(TURNS, t, column) for column in r.T], 1)


def blur(m, size):
    """Softens a map. `size` is in metres."""
    n = max(1, int(round(size / STEP)))
    weights = np.exp(-.5 * (np.arange(-3 * n, 3 * n + 1) / n) ** 2)
    weights /= weights.sum()
    for axis in (0, 1):
        m = np.apply_along_axis(lambda row: np.convolve(np.pad(row, 3 * n, "edge"), weights, "valid"), axis, m)
    return m


BASE = blur(make_base(), .0014)
PLACE = np.stack([BASE * np.sin(TURNS)[:, None], AXIS + BASE * np.cos(TURNS)[:, None], np.broadcast_to(LEVELS, BASE.shape)], -1)
X, Z = np.abs(PLACE[..., 0]), PLACE[..., 2]
SIDE = np.sign(PLACE[..., 0])
FRONT = np.abs(TURNS)[:, None] < 1.35


def on_base(x, z):
    """The point of the map that is seen from the front at x, z."""
    j = int(np.clip((z - LEVELS[0]) / STEP, 0, len(LEVELS) - 1))
    inside = np.abs(TURNS) < 1.4
    turn = np.interp(x, PLACE[inside, j, 0], TURNS[inside])
    r = np.interp(turn, TURNS, BASE[:, j])
    return np.array([r * np.sin(turn), AXIS + r * np.cos(turn), z])


def along(points):
    """How far each place on the map is from a line, and how far along it that is."""
    line = np.array([on_base(x, z) for x, z in spline(points, 40)])
    d, t = np.full(BASE.shape, 1.), np.zeros(BASE.shape)
    low, high = line.min(0) - .016, line.max(0) + .016
    near = ((PLACE > low) & (PLACE < high)).all(-1)
    p = PLACE[near]
    best, where = np.full(len(p), 9.), np.zeros(len(p))
    for i, (a, b) in enumerate(zip(line[:-1], line[1:])):
        h = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-12), 0, 1)
        far = np.linalg.norm(p - a - h[:, None] * (b - a), axis=1)
        closer = far < best
        best[closer], where[closer] = far[closer], (i + h[closer]) / 39
    d[near], t[near] = best, where
    return d, t


relief, creases = np.zeros(BASE.shape), np.zeros(BASE.shape)
local = np.random.default_rng(11)


def wrinkle(points, deep, wide, both=True):
    """A line in the skin that fades out at its ends, with fuller skin beside it."""
    global relief, creases
    for s in ((-1, 1) if both else (1,)):
        q = np.array(points, float) + local.normal(size=(len(points), 2)) * .0007
        d, t = along(q * [s, 1])
        much = deep * local.uniform(.70, 1.2) * np.sin(np.pi * np.clip(t, .02, .98)) ** .6 * (.6 + .8 * noise(PLACE + s, 130))
        relief = relief - much * np.exp(-(d / wide) ** 2) + much * .40 * np.exp(-((d - 2.3 * wide) / (1.5 * wide)) ** 2)
        creases = np.maximum(creases, np.clip(much / .0015, 0, 1) * np.exp(-(d / (wide * 1.2)) ** 2))


def swell(x, z, wide, tall, much, turn=0.):
    global relief
    a, b = (X - x) * np.cos(turn) + (Z - z) * np.sin(turn), (Z - z) * np.cos(turn) - (X - x) * np.sin(turn)
    relief = relief + much * np.exp(-(a / wide) ** 2 - (b / tall) ** 2) * FRONT


# Flesh.
swell(.0470, -.0440, .0100, .0130, -.0014, -.35)  # Hollow below the cheekbone.
swell(.0520, -.0640, .0080, .0160, .0009)  # Where the jaw is clenched.
swell(.0300, -.0105, .0110, .0030, .0006, -.10)  # Barely a bag below the eye.
swell(.0220, -.0165, .0100, .0022, -.0010, -.62)  # The trough that runs down from the inner corner.
swell(.0130, .0250, .0080, .0060, .0008)
swell(.0390, .0125, .0130, .0045, .0016, -.22)  # The brow hangs over the lid.
swell(0, -.1030, .0060, .0080, .0005)
# The fold from the nose to beside the mouth: the cheek is fuller than the lip.
for s in (-1, 1):
    d, t = along(np.array([(.0188, -.0320), (.0232, -.0385), (.0300, -.0480), (.0350, -.0600), (.0362, -.0720)]) * [s, 1])
    line = spline([(.0188, -.0320), (.0232, -.0385), (.0300, -.0480), (.0350, -.0600), (.0362, -.0720)], 60)
    outer = (X > np.interp(-Z, -line[:, 1], line[:, 0])) & (SIDE == s)
    fade = np.sin(np.pi * np.clip(t * .92 + .08, 0, 1)) ** .5
    fade = fade * (1 - .55 * t)
    relief += np.where(outer, np.exp(-(d / .0090) ** 2) * (1 - np.exp(-(d / .0036) ** 2)), 0) * .0019 * fade
    relief -= .0007 * np.exp(-(d / .0022) ** 2) * fade
    creases = np.maximum(creases, .34 * fade * np.exp(-(d / .0020) ** 2))
for z, deep in ((.0440, .0009), (.0525, .0012), (.0610, .0011), (.0690, .0007)):
    wrinkle([(-.046, z - .004), (-.030, z + .002), (-.012, z + .0012), (0, z - .0008), (.013, z + .0010), (.031, z + .0024), (.045, z - .003)], deep, .0016, False)
wrinkle([(.0062, .0300), (.0070, .0215), (.0058, .0130)], .0013, .0014)
wrinkle([(.0100, .0290), (.0108, .0220)], .0007, .0012)
for (x, z), deep in (((.0590, .0095), .0004), ((.0625, .0035), .0007), ((.0615, -.0045), .0008), ((.0575, -.0115), .0005)):
    wrinkle([(.0500, .0005 + z * .30), (.0545, z * .62), (x, z)], deep, .0012)
wrinkle([(.0185, -.0105), (.0300, -.0140), (.0430, -.0105)], .0006, .0009)
wrinkle([(.0200, -.0130), (.0300, -.0170), (.0420, -.0145)], .0006, .0010)
wrinkle([(.0230, -.0175), (.0310, -.0210), (.0400, -.0200)], .0004, .0010)
wrinkle([(.0290, -.0720), (.0312, -.0810), (.0300, -.0900)], .0009, .0018)
wrinkle([(.0440, -.0350), (.0488, -.0480), (.0475, -.0620)], .0008, .0022)
wrinkle([(.0400, -.0440), (.0428, -.0560), (.0415, -.0680)], .0006, .0018)
wrinkle([(-.0170, -.0800), (-.0090, -.0830), (0, -.0838), (.0090, -.0830), (.0170, -.0800)], .0008, .0026, False)

# Mouth.
CORNER = .0268
curve = lambda *points: np.interp(X, *np.array(spline(points, 60)).T)
PART = curve((0, -.0674), (.0060, -.0667), (.0150, -.0673), (.0220, -.0677), (CORNER, -.0682))
OVER = curve((0, -.0627), (.0055, -.0613), (.0150, -.0640), (.0220, -.0664), (CORNER, -.0681))
UNDER = curve((0, -.0757), (.0090, -.0753), (.0170, -.0731), (.0230, -.0702), (CORNER, -.0683))
PART = PART + .0004 * np.sin(PLACE[..., 0] * 90)  # A little higher on one side.
ends = np.sqrt(np.clip(1 - (X / CORNER) ** 2, 0, 1)) * FRONT
t = np.clip((Z - PART) / np.maximum(OVER - PART, 1e-4), 0, 1)
lips = .0013 * np.sin(np.pi * t ** .62) * ends
t = np.clip((PART - Z) / np.maximum(PART - UNDER, 1e-4), 0, 1)
lips = lips + .0021 * np.sin(np.pi * t ** .70) * ends
red_lips = ((Z < OVER) & (Z > UNDER) & (X < CORNER) & FRONT).astype(float)
lips = lips + .00016 * red_lips * np.sin(PLACE[..., 0] * 3900 + 3 * noise(PLACE, 300))  # Fine upright lines.
relief = relief + blur(lips, .0007)
parting = np.exp(-((Z - PART) / .00075) ** 2) * np.clip((CORNER + .0015 - X) / .003, 0, 1) * FRONT
relief = relief - .0024 * parting
relief = relief - .0017 * np.exp(-((X - CORNER - .0008) ** 2 + (Z + .0686) ** 2) / .0030 ** 2) * FRONT  # Corners, tucked in.
swell(.0045, -.0555, .0016, .0060, .0005, .12)  # Between the nose and the lip.
swell(0, -.0555, .0024, .0060, -.0007)
creases = np.maximum(creases, parting)
LIPS = blur(red_lips, .0011)
relief = relief + (noise(PLACE, 45) - .5) * .0008 + (noise(PLACE, 130) - .5) * .00035

STEEP = 1 / np.sqrt(1 + np.gradient(BASE, STEP, axis=1) ** 2 + (np.gradient(BASE, STEP / WIDE, axis=0) / BASE) ** 2)


def read(m, p):
    """Looks a map up, for any points."""
    a = np.clip((np.arctan2(p[..., 0], p[..., 1] - AXIS) - TURNS[0]) * WIDE / STEP, 0, len(TURNS) - 1.001)
    b = np.clip((p[..., 2] - LEVELS[0]) / STEP, 0, len(LEVELS) - 1.001)
    i, j = a.astype(int), b.astype(int)
    f, g = a - i, b - j
    return (m[i, j] * (1 - f) + m[i + 1, j] * f) * (1 - g) + (m[i, j + 1] * (1 - f) + m[i + 1, j + 1] * f) * g


FACE = BASE + relief

# --- The head as a shape ---------------------------------------------------


def opening(m):
    """Where the lids are open: below 0 inside. The upper lid covers the top of the iris."""
    t = (m[..., 0] - EYE[0]) / .0150
    lift = .0010 * t
    high = EYE[2] + lift + .0035 * np.clip(1 - np.abs(t + .16) ** 2.3, 0, 1)
    low = EYE[2] + lift - .0046 * np.clip(1 - np.abs(t - .10) ** 2.4, 0, 1)
    return np.maximum(np.maximum(m[..., 2] - high, low - m[..., 2]), np.maximum(np.abs(t) * .0150 - .0150, .064 - m[..., 1]))


EAR = np.array([.0700, -.0020, -.0100])
back, up = unit(np.array([.42, -.90, 0])), np.array([.15, -.17, .97])
up = unit(up - back * (up @ back))
EAR_FRAME = np.stack([back, np.cross(up, back) * np.sign(np.cross(up, back)[0]), up])  # Back, out and up.


def ear(m):
    q = (m - EAR) @ EAR_FRAME.T
    q = q + .0008 * (noise(m, 60) - .5)[..., None]
    d = egg(q, (.0165, .0000, .0030), (.0165, .0034, .0262))
    d = smin(d, egg(q, (.0085, -.0050, -.0010), (.0095, .0080, .0200)), .005)  # What joins it to the head.
    d = smin(d, egg(q, (.0110, .0004, -.0225), (.0082, .0034, .0082)), .006)  # Lobe.
    d = smax(d, -egg(q, (.0125, .0075, -.0010), (.0085, .0080, .0125)), .003)
    rim = [(.0060, .0010, -.0005), (.0060, .0024, .0100), (.0105, .0034, .0225), (.0190, .0042, .0282), (.0280, .0046, .0235),
           (.0325, .0046, .0115), (.0318, .0042, -.0010), (.0262, .0034, -.0120), (.0195, .0018, -.0215)]
    d = smin(d, path(q, rim, [.0016, .0021, .0025, .0027, .0027, .0025, .0022, .0020, .0016], .002), .0022)
    fold = [(.0170, .0020, .0195), (.0215, .0036, .0110), (.0228, .0040, .0010), (.0192, .0036, -.0095), (.0140, .0030, -.0145)]
    d = smin(d, path(q, fold, [.0016, .0022, .0025, .0024, .0022], .002), .003)
    return smin(d, egg(q, (.0030, .0026, -.0050), (.0036, .0030, .0060)), .003)


def skull(p):
    """What the hair lies on."""
    m = mirrored(p)
    d = egg(m, (0, -.0100, .0320), (.0765, .0925, .0865))
    d = smin(d, egg(m, (0, .0300, .0400), (.0600, .0610, .0560)), .020)
    d = smin(d, rod(m, (.0590, -.0060, -.0100), (.0490, .0010, -.0580), .0120, .0130), .014)
    return smin(d, rod(m, (0, -.0270, -.0500), (0, -.0430, -.2100), .0500, .0560), .014)


def nose(p):
    bend = np.array([1., 0, 0]) * .0013 * np.exp(-((p[..., 2:3] + .006) / .010) ** 2)  # It has been broken.
    n = mirrored(p - bend)
    d = path(n, [(0, .0830, .0170), (0, .0900, .0040), (0, .0972, -.0110), (0, .1058, -.0270)], [.0070, .0060, .0066, .0074], .006)
    d = smin(d, rod(n, (0, .0850, .0000), (0, .0950, -.0330), .0070, .0095), .006)
    d = smin(d, rod(n, (.0070, .0835, -.0020), (.0110, .0900, -.0320), .0045, .0060), .009)
    d = smin(d, egg(n, (0, .1078, -.0322), (.0094, .0090, .0080)), .009)
    d = smin(d, egg(n, (.0127, .0965, -.0365), (.0054, .0112, .0074)), .0050)
    d = smin(d, rod(n, (0, .1060, -.0385), (0, .0960, -.0445), .0030, .0040), .004)
    d = d + .0010 * np.exp(-(((n[..., 0] - .0128) / .0030) ** 2 + ((n[..., 2] + .0290) / .0030) ** 2)) * (n[..., 1] > .085)
    return smax(d, -egg(n, (.0070, .0998, -.0428), (.0034, .0064, .0036)), .0018)


NECK_LINES = [[(0, .017, -.132), (.022, .012, -.130), (.040, -.004, -.122)], [(0, .012, -.150), (.024, .006, -.147), (.044, -.012, -.138)]]


def bald(p):
    """The head without its nose, ears, lids, jaw and neck."""
    far = np.hypot(p[..., 0], p[..., 1] - AXIS)
    d = (far - read(FACE, p)) * read(STEEP, p)
    turn = np.abs(np.arctan2(p[..., 0], p[..., 1] - AXIS))
    much = (1 - ramp(turn, 1.32, 1.75)) * (1 - ramp(p[..., 2], .056, .086))
    return d * much + skull(p) * (1 - much)


def skin(p):
    p = np.asarray(p, float)
    m = mirrored(p)
    d = bald(p)
    # The jaw is cut off below. Its edge goes up towards the ear.
    wide = np.clip(m[..., 0] / .040, 0, 1) ** 1.2
    low = -.1185 + (.0850 - np.maximum(m[..., 1], -.040)) * (.08 + .46 * wide)
    d = smax(d, (low - p[..., 2]) * .9, .013)
    # Lids: a sharp fold above, and below they run into the cheek.
    lid = egg(m, EYE, (.0170, .0142, .0140))
    d = smin(d, lid, .0026 + .0050 * ramp(-p[..., 2], -.004, .006))
    d = smin(d, nose(p), .0075)
    q = rod(m, (0, -.0270, -.0500), (0, -.0430, -.2100), .0500, .0560)
    q = smin(q, rod(m, (.0500, -.0260, -.0300), (.0130, .0010, -.1720), .0110, .0100), .024)
    q = smin(q, egg(m, (0, .0170, -.1240), (.0105, .0115, .0160)), .012)
    for points in NECK_LINES:
        q = q + .0011 * np.exp(-(far_from(m, points) / .0020) ** 2)
    d = smin(d, q, .014)
    near = m[..., 0] > .052
    if near.any():
        d = np.where(near, smin(d, ear(m), .0050), d)
    d = d + (noise(p, 110) - .5) * .0004
    return smax(d, -opening(m), .0009)


# --- Colour and hair -------------------------------------------------------

def degrees(p):
    return np.degrees(np.abs(np.arctan2(p[..., 0], p[..., 1] - AXIS)))


HAIR = np.array([(0, .0775), (20, .0785), (36, .0835), (48, .0700), (58, .0470), (65, .0300), (69, .0120), (77, -.0300), (89, -.0300), (91, .0200), (104, .0225), (114, .0150),
                 (122, -.0150), (128, -.0360), (180, -.0580)])
BEARD = np.array([(0, -.0495), (8, -.0495), (15, -.0470), (22, -.0510), (30, -.0580), (46, -.0530), (60, -.0420), (70, -.0260), (90, -.0220)])


def scalp(p):
    """Above 0 where long hair and sideburns grow."""
    return p[..., 2] - np.interp(degrees(p), *HAIR.T) + (noise(p, 90) - .5) * .008 + (noise(p, 260) - .5) * .008


def is_sideburn(p):
    return (degrees(p) < 90) & (p[..., 2] < .034 + .010 * (noise(p, 200) - .5)) & (degrees(p) > 60)


def beard(p):
    """How thick stubble grows."""
    a = degrees(p)
    grows = ramp(np.interp(a, *BEARD.T) - p[..., 2] + (noise(p, 80) - .5) * .012, -.007, .020)
    grows = grows * ramp(p[..., 2], -.150, -.112) * (1 - ramp(a, 74, 92) * ramp(-p[..., 2], .020, .050))
    grows = np.maximum(grows, .85 * (a > 71) * (a < 90) * ramp(-p[..., 2], .004, .030) * (p[..., 2] > -.055))
    bare = np.exp(-((np.abs(p[..., 0]) - .0170) ** 2 + (p[..., 2] + .0810) ** 2) / .0060 ** 2) * .6
    return grows * (1 - bare) * np.clip(1 - read(LIPS, p) * 1.8, 0, 1)


def tint(p):
    """How red the skin is, how much hair grows in it, and whether it's a nail."""
    m = mirrored(p)
    glow = lambda at, r, much: much * np.exp(-((m - np.array(at)) ** 2).sum(-1) / r ** 2)
    red = glow((0, .108, -.034), .017, .50) + glow((.013, .100, -.036), .009, .35) + glow((.044, .068, -.022), .023, .50)
    red = red + glow((.080, -.018, -.006), .026, .75) + glow((0, .095, -.104), .014, .25) + glow((0, .097, .022), .014, .22) + glow((0, .02, -.16), .05, .30)
    red = np.maximum(red * (.55 + .9 * noise(p, 55)), read(LIPS, p) * .42)
    rim = np.clip(1 - np.abs(opening(m)) / .0016, 0, 1) * (m[..., 1] > .072)  # Lids are red at the edge.
    red = np.maximum(red, rim * .8)
    return np.stack([np.clip(red, 0, 1), np.maximum(beard(p) * .55, ramp(scalp(p), -.004, .006) * np.where(is_sideburn(p), ramp(p[..., 2], -.034, .004), 1)), 0 * red], -1)


def worn(p):
    """Creases, and dark skin round the eyes."""
    m = mirrored(p)
    around = np.exp(-(np.linalg.norm((m - EYE) * [1, .6, 1.15], axis=-1) / .0170) ** 4) * .42
    return np.clip(np.maximum(read(creases, p) * (p[..., 1] > 0), around), 0, 1)


def strands(part, p, r, k):
    """Many hairs at once. `p` has the points of each, `r` its thickness at each point."""
    n, c = p.shape[:2]
    t = unit(np.gradient(p, axis=1))
    a = unit(np.cross(t, np.array([.31, .52, .79])))
    b = np.cross(t, a)
    th = np.arange(3) * 2 * np.pi / 3
    v = p[:, :, None] + (a[:, :, None] * np.cos(th)[:, None] + b[:, :, None] * np.sin(th)[:, None]) * np.broadcast_to(r, (n, c))[..., None, None]
    i = (np.arange(n)[:, None, None] * c + np.arange(c - 1)[None, :, None]) * 3
    j = np.arange(3)[None, None]
    j2 = (j + 1) % 3
    f = np.stack([i + j, i + j2, i + 3 + j2, i + 3 + j], -1).reshape(-1, 4)
    flow = np.stack(np.broadcast_arrays(np.linspace(0, 1, c)[None, :, None], 0., np.arange(n)[:, None, None]), -1)
    part.add(v.reshape(-1, 3), f, np.broadcast_to(flow, (n, c, 3, 3)).reshape(-1, 3), np.repeat(k, c * 3))


def locks(part, p, out, wide, k):
    """As `strands`, but flat, so that they take a third of the faces. `out` is which way they face."""
    n, c = p.shape[:2]
    side = unit(np.cross(unit(np.gradient(p, axis=1)), out)) * np.broadcast_to(wide, (n, c))[..., None] / 2
    v = np.stack([p - side, p + side], 2)
    i = (np.arange(n)[:, None] * c + np.arange(c - 1)[None]) * 2
    f = np.stack([i, i + 1, i + 3, i + 2], -1).reshape(-1, 4)
    flow = np.stack(np.broadcast_arrays(np.linspace(0, 1, c)[None, :, None], np.array([0, 1.]), np.arange(n)[:, None, None]), -1)
    part.add(v.reshape(-1, 3), f, flow.reshape(-1, 3), np.repeat(k, c * 2))


TIE = np.array([0, -.1120, -.0480])


def scatter(count, low, high, keep):
    """Points on the skin where `keep` is above 0, as likely as it is high."""
    p = settle(skin, rng.uniform(low, high, (count, 3)), 0, 9)
    good = (np.abs(skin(p)) < .001) & (rng.random(count) < keep(p))
    return p[good]


def build(skin_, eyes, hair, lashes):
    box = np.array([.105, .150, .215])
    middle = np.array([0, 0, -.085])
    carve(middle - box, middle + box, .00095, lambda p: smax(skin(p), -.205 - p[..., 2], .004), skin_, flow=tint, k=worn)
    for s in (-1, 1):
        at = EYE * [s, 1, 1]
        gaze = unit(np.array([.03 - s * .03, 1, -.035]))  # `k` is the angle from where they look.
        th, ph = np.meshgrid(np.linspace(0, np.pi, 90), np.linspace(0, 2 * np.pi, 96, False), indexing="ij")
        a = unit(np.cross(gaze, [0, 0, 1.]))
        b = np.cross(gaze, a) * -1
        d = gaze * np.cos(th)[..., None] + (a * np.cos(ph)[..., None] + b * np.sin(ph)[..., None]) * np.sin(th)[..., None]
        r = BALL + .0009 * np.clip(1 - (th / .50) ** 2, 0, 1)
        i, j = np.arange(89)[:, None] * 96, np.arange(96)[None]
        f = np.stack([i + j, i + 96 + j, i + 96 + (j + 1) % 96, i + (j + 1) % 96], -1).reshape(-1, 4)
        # `flow` has how high it is on the eye, for the shadow of the lid.
        eyes.add((at + d * r[..., None]).reshape(-1, 3), f, np.stack([np.cos(ph), np.sin(ph), d[..., 2]], -1).reshape(-1, 3), th.reshape(-1))
        # The wet corner.
        carve(at - .02, at + .02, .0008, lambda p: egg(p, (s * .0178, .0758, -.0004), (.0020, .0028, .0015)), skin_,
              flow=lambda p: np.broadcast_to([.9, 0, 0], p.shape))
        for high, count in ((True, 46), (False, 18)):
            t = np.linspace(-.85, .95, count) + rng.normal(size=count) * .02
            x = EYE[0] + t * .0150
            z = EYE[2] + .0010 * t + (.0035 * np.clip(1 - np.abs(t + .16) ** 2.3, 0, 1) if high else -.0046 * np.clip(1 - np.abs(t - .10) ** 2.4, 0, 1))
            y = EYE[1] + np.sqrt(np.clip(.0139 ** 2 - (x - EYE[0]) ** 2 * .70 - (z - EYE[2]) ** 2, 0, 1))
            root = np.stack([x, y, z], -1)
            way = np.stack([t * .55, 1 + 0 * t, np.full(count, .0 if high else -.45)], -1) + rng.normal(size=(count, 3)) * .14
            u = np.linspace(0, 1, 5)[None, :, None]
            length = (.0048 if high else .0024) * (.6 + .4 * rng.random(count))[:, None, None]
            line = root[:, None] + unit(way)[:, None] * u * length + np.array([0, 0, .45 if high else -.2]) * u * u * length
            strands(lashes, line * [s, 1, 1], np.linspace(.00010, .00003, 5)[None], np.full(count, .20))

    # Eyebrows, going grey.
    for s in (-1, 1):
        n = 430
        t = rng.beta(1.05, 1.35, n)
        line = spline([(.0095, .100, .0150), (.0200, .100, .0195), (.0340, .092, .0235), (.0460, .079, .0205), (.0535, .070, .0145)], 200)
        c = line[(t * 199).astype(int)] + np.array([0, 0, 1.]) * (rng.normal(size=n) * .0022 * (1.25 - .85 * t))[:, None]
        root = settle(skin, c * [s, 1, 1], -.0002, 6)
        out = slope(skin, root)
        way = unit(np.stack([s * (.45 + .9 * t), 0 * t, .62 - 1.15 * t], -1) + rng.normal(size=(n, 3)) * .22)
        way = unit(way - out * (way * out).sum(-1, keepdims=True) + out * .22)
        u = np.linspace(0, 1, 6)[None, :, None]
        length = rng.uniform(.0055, .0100, n)[:, None, None]
        p = root[:, None] + way[:, None] * u * length - out[:, None] * u * u * length * .20
        strands(hair, p, np.linspace(.00015, .00004, 6)[None], np.clip(.52 + rng.normal(size=n) * .26, 0, 1))

    # Three days of beard.
    root = scatter(40_000, (-.075, -.01, -.150), (.075, .12, -.02), lambda p: beard(p) ** 1.3 * .75)
    out = slope(skin, root)
    n = len(root)
    way = unit(out * .50 + [0, .10, -.80] + rng.normal(size=(n, 3)) * .25)
    u = np.linspace(0, 1, 3)[None, :, None]
    p = root[:, None] - out[:, None] * .0002 + way[:, None] * u * rng.uniform(.0014, .0034, n)[:, None, None]
    grey = np.clip(.58 + rng.normal(size=n) * .28 + .25 * (np.abs(root[:, 0]) < .022), 0, 1)
    strands(hair, p, np.linspace(.00015, .00007, 3)[None], grey)

    # Sideburns, that run into it.
    root = scatter(44_000, (-.085, -.01, -.040), (.085, .05, .045), lambda p: is_sideburn(p) * ramp(scalp(p), -.003, .006) * ramp(p[..., 2], -.034, .004) * (np.abs(p[..., 0]) < .076) * .9)
    out = slope(skin, root)
    n = len(root)
    way = unit(np.array([0, -.35, -1.]) + out * .22 + rng.normal(size=(n, 3)) * .16)
    long = np.interp(root[:, 2], [-.035, .010, .030], [.0035, .0090, .0150]) * rng.uniform(.7, 1.1, n)
    u = np.linspace(0, 1, 5)[None, :, None]
    p = root[:, None] + way[:, None] * u * long[:, None, None] - out[:, None] * u * u * long[:, None, None] * .16
    strands(hair, p, np.linspace(.00020, .00007, 5)[None], np.clip(.62 + rng.normal(size=n) * .22, 0, 1))

    # Hair, combed back over the ears to a cord at the nape.
    root = scatter(62_000, (-.085, -.115, -.075), (.085, .090, .125), lambda p: ramp(scalp(p), -.004, .009) * ~is_sideburn(p - [0, 0, .008]))
    n, c = len(root), 13
    u = np.linspace(0, 1, c)
    middle = np.array([0, -.012, .025])
    a, b = root - middle, TIE - middle
    way, end = unit(a), np.broadcast_to(unit(b), a.shape)

    def turned(a, b, u):
        away = np.maximum(np.arccos(np.clip((a * b).sum(-1), -1, 1)), .02)[..., None]
        return (a * np.sin((1 - u) * away) + b * np.sin(u * away)) / np.sin(away)

    # From the front it goes over the crown, not down the face.
    over = unit(np.stack([way[:, 0] * 1.1, 0 * way[:, 0] - .15, np.maximum(way[:, 2], .15) + .25 * ramp(way[:, 1], -.1, .8)], -1))
    s = u[None, :, None]
    direct = turned(way[:, None], end[:, None], s)
    bent = turned(turned(way[:, None], over[:, None], s), turned(over[:, None], end[:, None], s), s)
    front = ramp(way[:, 1], -.35, .15)[:, None, None]
    far = np.linalg.norm(a, axis=-1)[:, None, None] * (1 - s) + np.linalg.norm(b) * s
    p = middle + unit(direct * (1 - front) + bent * front) * far
    t = np.clip(1 - ((p[..., 1] + .021) / .034) ** 2, 0, 1)
    over = -.010 + .036 * np.sqrt(t) + .004 * rng.random((n, 1))
    p[..., 2] = np.where((np.abs(p[..., 0]) > .030) & (root[:, 1:2] > -.030) & (t > 0), np.maximum(p[..., 2], over), p[..., 2])
    lay = .0002 + (.0010 + .0050 * rng.random(n) ** 1.4)[:, None] * np.sin(np.clip(u * 4, 0, np.pi / 2))[None]
    lay = lay * (1 + .7 * (noise(np.repeat(root[:, None], c, 1) * [1, .3, 1], 70) - .5))
    wild = rng.random(n) < .03
    lay[wild] += (rng.random(wild.sum()) * .008)[:, None] * np.sin(u * np.pi)[None]
    for _ in range(3):
        p[:, 2:-1] = p[:, 2:-1] * .4 + (p[:, 1:-2] + p[:, 3:]) * .3
    over = lambda p: np.minimum(bald(p), skull(p))
    p[:, 1:] = settle(over, p[:, 1:].reshape(-1, 3), 0, 6).reshape(n, c - 1, 3)
    p[:, 2:-1] = p[:, 2:-1] * .5 + (p[:, 1:-2] + p[:, 3:]) * .25
    out = slope(over, p.reshape(-1, 3)).reshape(n, c, 3)
    p = p + out * lay[..., None]
    end = TIE + unit(p[:, -1] - TIE - [0, .02, 0]) * [.0085, .004, .0085] * np.sqrt(rng.random(n))[:, None]
    gather = np.clip((u - .72) / .28, 0, 1)[None, :, None] ** 1.5
    p = p * (1 - gather) + (end[:, None] + np.array([0, -.010, 0])) * gather
    tone = np.clip(.40 + .9 * (noise(root * [1, .4, .6], 55) - .5) + rng.normal(size=n) * .15
                   + .30 * np.exp(-((np.abs(root[:, 0]) - .066) / .012) ** 2), 0, 1)
    locks(hair, p, out + rng.normal(size=(n, 1, 3)) * .25, np.interp(u, [0, .1, .8, 1], [.0002, .0008, .0009, .0005])[None], tone)
    # The tail.
    n = 1500
    turn, far = rng.random(n) * 2 * np.pi, np.sqrt(rng.random(n))
    line = spline([TIE + [0, -.010, 0], TIE + [0, -.026, -.010], TIE + [.004, -.033, -.045], TIE + [.010, -.026, -.085], TIE + [.012, -.022, -.105]], 14)
    wide = np.interp(np.linspace(0, 1, 14), [0, .12, .45, .8, 1], [.0085, .0095, .0150, .0110, .0030])
    p = line[None] + np.stack([np.cos(turn) * far, .8 * np.sin(turn) * far, 0 * far], -1)[:, None] * wide[None, :, None]
    p = p + (noise(p * [1, 1, .5] + rng.random((n, 1, 3)) * .02, 60)[..., None] - .5) * .006
    keep = rng.uniform(.75, 1, n)
    p = np.stack([np.stack([np.interp(np.linspace(0, q, 14), np.linspace(0, 1, 14), one[:, i]) for i in range(3)], 1) for one, q in zip(p, keep)])
    out = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)[:, None] + 0 * p
    locks(hair, p, out, np.linspace(.0010, .0004, 14)[None], np.clip(.42 + rng.normal(size=n) * .2, 0, 1))
