"""The hood: waxed teal cloth with an ivory stripe over the crown, a stiff peak like a heron's bill,
and the long plumes that a heron has at the back of its head.

It is one tube of cloth, from the edge round the face to the hem on the shoulders, and is simulated
in each pose, so that it twists when they look along an arrow. The peak and the plumes keep their
shape. What isn't in the pose is in the head's own space, as the faces are.
"""

import numpy as np

import faces
import plumage
import stance as S
from cloth import Solid, drape, finer, outside, rumple, smooth, soft_folds
from kit import TAU, egg, noise, say, slope, smin, spline, unit
from shapes import lengths, outward, quads, ramp, sheet
from stance import at

# From where the edge of the face is seen, in degrees from their right: points on the head that the
# cloth goes over, from the edge back and down; then two on the upright trunk.
PATHS = [(0, (.0790, .0360, -.010), (.0920, .0040, .008), (.0935, -.0340, -.030), (.0850, -.0320, -.090), (.0980, -.024, 1.495), (.190, -.020, 1.412)),
         (45, (.0600, .0700, .056), (.0700, .0200, .104), (.0690, -.0800, .066), (.0700, -.1020, -.060), (.0780, -.104, 1.495), (.135, -.145, 1.400)),
         (90, (.0000, .0960, .076), (.0000, .0200, .1345), (.0000, -.1180, .088), (.0000, -.1300, -.060), (.0000, -.128, 1.500), (.000, -.178, 1.395)),
         (-45, (.0640, .0290, -.084), (.0730, .0120, -.096), (.0750, .0060, -.114), (.0740, .0160, -.134), (.0840, .046, 1.462), (.130, .100, 1.385)),
         (-90, (.0000, .0580, -.128), (.0000, .0520, -.138), (.0000, .0460, -.150), (.0000, .0460, -.166), (.0000, .088, 1.440), (.000, .135, 1.360))]


def place(p):
    return np.asarray(p, float) @ S.HEAD_FRAME.T + S.HEAD


def local(p):
    return (p - S.HEAD) @ S.HEAD_FRAME


def head(h):
    """A plain head inside it, with room at the back for the shape of the hood."""
    d = smin(faces.skull(h), egg(h, (0, .034, -.058), (.0530, .0590, .0640)), .02)
    d = smin(d, egg(np.stack([np.abs(h[..., 0]), h[..., 1], h[..., 2]], -1), (.0800, -.016, -.006), (.0125, .0240, .0340)), .012)  # The ears.
    return smin(d, egg(h, (0, -.050, .052), (.056, .086, .058)), .03)


def solid_head(hands=True):
    """What the hood lies on: the head, the shoulders, and a hand beside the face."""
    def shape(p):
        d = np.minimum(S.trunk(p) - .012, head(local(p)))
        for s in S.SIDES:
            d = np.minimum(d, S.upper_arm(p, s) - .010)
        return d

    low, high = S.HEAD - [.34, .34, .46], S.HEAD + [.34, .34, .20]
    return Solid(shape, low, high, .006)


def stations(n):
    """The paths for n columns that go once round the edge of the face."""
    rows = []
    for a, *points in PATHS:
        rows.append((a, np.array(points, float)))
        if abs(a) != 90:
            rows.append((180 - a, np.array(points, float) * [-1, 1, 1]))
    rows.sort(key=lambda r: r[0] % 360)
    a = np.array([r[0] % 360 for r in rows], float)
    m = np.array([r[1] for r in rows])
    a, m = np.r_[a[-2:] - 360, a, a[:2] + 360], np.concatenate([m[-2:], m, m[:2]])
    fine = spline(np.c_[a, a * 0, a * 0, m.reshape(len(a), -1)], 1200)
    turn = (np.arange(n) + .5) / n * 360
    return turn, np.stack([np.interp(turn, fine[:, 0], fine[:, 3 + i]) for i in range(m[0].size)], 1).reshape(n, *m.shape[1:])


def cloth(part, rim, cord, thread):
    columns, rows = 144, 54
    turn, m = stations(columns)
    world = np.concatenate([place(m[:, :4]), S.put(m[:, 4:])], 1)
    p = np.stack([spline(path, rows) for path in world], 1)
    solid = solid_head()
    p = outside(p, solid, .0095, 4)
    for _ in range(6):
        q = smooth(p, True, 2)
        p = np.concatenate([p[:1], outside(q[1:], solid, .0095, 2)])
    start, rest = p, p * 1.045
    held = np.zeros((rows, columns))
    held[:2] = 1
    wild = np.random.default_rng(6)
    start = start + ((noise(start, 24)[..., None] - .5) * .004 + wild.normal(size=start.shape) * .0004) * (1 - held[..., None])
    p = drape(start, rest, held, solid, .0095, steps=170, rounds=16, stiff=.30, weight=8., grip=.55)
    p = finer(smooth(p, True, 3), True, 1)
    t = np.linspace(0, 1, len(p))[:, None]
    a = np.radians(np.interp(np.arange(p.shape[1]) / 2, np.arange(columns), turn))[None]
    round_neck = np.exp(-((t - .66) / .13) ** 2)
    p = soft_folds(p, .0100, round_neck * (1 - .6 * np.clip(np.sin(a), 0, 1)), pitch=.036, bow=(.8, 1.6), wander=.9, seed=3)
    p = rumple(p, True, .13, .045, .0036, ramp(t, .10, .5), lean=2., seed=6)
    p = rumple(p, True, .05, .022, .0009, 1., lean=1., seed=16)
    p = outside(smooth(p, True, 1), solid, .0080, 1)
    p = settled(p, t)
    if S.HOLDS[1] == "string" and S.BOW.draw > .5:  # The hand at the jaw presses it in.
        p = beside_hand(p)
        under = lambda q: np.minimum(S.trunk(q), head(local(q)))
        half = len(p) * 5 // 9  # On the chest the feathers go between them.
        p[2:half] = S.off_string(p[2:half], under, .009)
        p[half:] = S.off_string(p[half:], under, .030)
    out = outward(smooth(p, True, 2), True, S.HEAD + S.HEAD_FRAME @ at(0, -.02, -.04))
    x, y = lengths(p)
    middle = p.shape[1] / 4  # The column over the crown.
    girth = np.linalg.norm(np.roll(p, -1, 1) - p, axis=2)
    across = np.concatenate([np.zeros((len(p), 1)), girth.cumsum(1)[:, :-1]], 1)
    across = across - np.array([np.interp(middle, np.arange(p.shape[1]), row) for row in across])[:, None]
    half = np.interp(y, [0, .06, .16, .23, .30, .40], [.0300, .0300, .0240, .0150, .0060, -.012])
    flow = np.stack([across, y, np.minimum(y, y[-1:] - y)], -1)
    sheet(part, p, out, .0042, True, flow, half - np.abs(across))
    # The edge round the face is turned over a cord, and sewn.
    edge = p[0] - (p[1] - p[0]) * .2
    rim.tube(np.vstack([edge, edge[:1]]), [.0050, .0050], sides=12, step=.004, ridge=.10)
    from shapes import sew
    sew(thread, p[5] + out[5] * .0021, out[5], .0095, .0010, 2.)
    hem = p[-1] + out[-1] * .0006
    cord.tube(np.vstack([hem, hem[:1]]), [.0026, .0026], sides=8, step=.005, ridge=.2)
    say("hood")
    return p


def settled(p, t):
    """Lays the hem on the shoulders where a lifted arm has pushed it up."""
    body = lambda q: S.trunk(q)
    for _ in range(6):
        far = body(p) - .026
        p = p - slope(body, p) * (np.maximum(far, 0) * ramp(t, .86, 1.) * .5)[..., None]
        p[1:] = p[1:] * .6 + smooth(p, True, 1)[1:] * .4
    return p


def beside_hand(p):
    """Keeps the cloth between the face and the fingers."""
    import grasp
    g, hand = grasp.Grasp(1, S.HOLDS[1]), S.HANDS[1]
    away = -hand.frame[1]  # Out of the palm, to the face.
    q = p.copy()
    for _ in range(14):
        d = g(hand.local(q.reshape(-1, 3))).reshape(q.shape[:2])
        q = q + away * np.maximum(.004 - d, 0)[..., None] * .7
    q[1:-1] = smooth(q, True, 2)[1:-1]
    return q


def bill(top, under, rim, seam):
    """The peak, in the head's space: two stiff sides that meet in a ridge, as on a heron's bill, and run
    out to a point far in front of the eyes. It keeps the rain off, and the sun."""
    n, m = 84, 61
    v, u = np.linspace(0, 1, n)[:, None], np.linspace(-1, 1, m)[None]
    line = lambda *p: np.interp(v[:, 0], np.linspace(0, 1, 200), spline(np.array(p, float), 200)[:, 1])[:, None]
    half = line((0, .0740, 0), (.12, .0610, 0), (.28, .0455, 0), (.50, .0300, 0), (.75, .0160, 0), (.92, .0068, 0), (1, .0012, 0))
    ridge = line((0, .0960, 0), (.20, .0930, 0), (.50, .0800, 0), (.80, .0590, 0), (1, .0390, 0))
    drop = line((0, .0560, 0), (.20, .0440, 0), (.50, .0265, 0), (.80, .0120, 0), (1, .0012, 0))
    side = np.abs(u)
    root = .0940 - .0560 * side ** 2.0  # The line where it leaves the hood.
    y = root * (1 - v) + .2920 * v
    x = u * half
    gable = np.sqrt(side ** 2 + .010) - .10  # Straight sides, with a round ridge.
    z = ridge - drop * (gable / (np.sqrt(1.010) - .10)) ** 1.08
    p = np.stack(np.broadcast_arrays(x, y, z), -1)
    p = p + (noise(p, 30)[..., None] - .5) * at(0, 0, .0022)
    out = outward(p, False, at(0, .12, 0))
    a, b = lengths(p)
    edge = np.minimum(half * (1 - side) * 1.2, .292 - y)
    flow = np.stack([x + 0 * y, y + 0 * x, edge + 0 * x], -1)
    stripe = np.interp(v, [0, .5, 1], [.0300, .0135, .0010]) - np.abs(x)
    thick = .0020
    f = quads(n, m)
    q = p.reshape(-1, 3)[f[0]]
    f = f if np.cross(q[1] - q[0], q[2] - q[0]) @ out[0, 0] > 0 else f[:, ::-1]
    top.add((p + out * thick).reshape(-1, 3), f, flow.reshape(-1, 3), stripe.reshape(-1))
    under.add((p - out * thick).reshape(-1, 3), f[:, ::-1], np.stack([a, b, 0 * a], -1).reshape(-1, 3), 0.)
    line = np.concatenate([p[:, 0], p[::-1, -1]])
    rim.tube(line, [.0026, .0030, .0036, .0030, .0026], sides=10, step=.004, ridge=.03)
    from shapes import sew
    for e in (4, -5):
        sew(seam, p[6:-22, e] + out[6:-22, e] * (thick + .0002), out[6:-22, e], .0090, .0009, 2.)
    return p


def crest(part, knob, looks=((-.012, .37, .0210, 1.), (.030, .33, .0195, .95), (-.050, .27, .0190, .02))):
    """Plumes from the back of the crown. Each: how far to the side it goes, how long and wide it is, and how dark."""
    root = at(0, -.118, .096)
    for i, (side, long, wide, dark) in enumerate(looks):
        t = np.linspace(0, 1, 64)[:, None]
        way = unit(at(side * 1.6, -1., .34))
        line = root + at(side * .10, 0, 0) + way * long * t * (1 - .10 * t) + at(0, 0, -1.) * long * (.72 * t ** 2.1) + at(side, 0, 0) * t ** 2
        plumage.plume(part, line, np.broadcast_to(at(1., 0, .1 * i), line.shape), wide, dark, seed=i * 1.7)
    from shapes import dome
    dome(knob, root + at(0, .010, -.004), unit(at(0, -.8, .75)), .0125, .75, 20)
    a = np.linspace(0, TAU, 40)
    n = unit(at(0, -.8, .75))
    x, y = at(1, 0, 0), np.cross(n, at(1, 0, 0))
    knob.tube(root + at(0, .010, -.004) + (x * np.cos(a)[:, None] + y * np.sin(a)[:, None]) * .0128, [.0026, .0026], sides=9, step=.002, ridge=.05)
