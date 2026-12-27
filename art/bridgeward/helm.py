"""The helmet, which leaves the face open: a steel skull with an arch over each ear, a tail of
plates over the neck, and a crest that breaks forward like a wave.

In the head's own space, as `faces.py`.
"""

import numpy as np

from faces import locks
from kit import carve, egg, noise, settle, slope, smax, spline, unit
from shapes import dome, ramp, ribbon, sheet

MIDDLE = np.array([0, -.0100, .0320])
SIZE = np.array([.0905, .1095, .1050])


def turn_of(p):
    """Degrees from the front, on either side."""
    return np.degrees(np.arctan2(np.abs(p[..., 0]), p[..., 1] - MIDDLE[1]))


def bowl(p, more=0.):
    """The outside of the steel. Below the middle its sides are upright, and it flares behind."""
    p = np.asarray(p, float)
    q = p.copy()
    q[..., 2] = np.maximum(q[..., 2], MIDDLE[2])
    z, a = p[..., 2], turn_of(p)
    d = egg(q, MIDDLE, SIZE + more)
    behind = ramp(a, 106, 142)
    fall = np.maximum(-.012 - z, 0)
    lame = fall / .0215
    step = np.where(fall > 0, (lame - np.floor(lame)) * .0032, 0)
    d = d - behind * (.62 * fall + 1.4 * fall ** 2 + step)
    d = d + .10 * np.maximum(.030 - z, 0) * ramp(-a, -86, -50)  # It closes in at the temples.
    ridge = .0030 * np.exp(-(p[..., 0] / .0110) ** 2) * ramp(z, .040, .090)
    return d - ridge


# The lower edge: degrees from the front, and how high it is.
EDGE = np.array([(0, .0395), (8, .0405), (22, .0440), (38, .0425), (49, .0330), (55, .0140), (60, .0035), (68, .0010), (74, .0040), (79, .0220), (86, .0315),
                 (96, .0330), (107, .0290), (115, .0130), (119, -.0120), (124, -.0400), (132, -.0560), (146, -.0660), (164, -.0720), (180, -.0740)])
_fine = np.linspace(0, 180, 361)
_edge = np.interp(_fine, *EDGE.T)
_edge = np.convolve(np.pad(_edge, 6, "reflect"), np.hanning(13) / np.hanning(13).sum(), "valid")
_steep = 1 / np.sqrt(1 + (np.gradient(_edge, np.radians(_fine)) / .100) ** 2)


def below(p, up=0.):
    """Above 0 below the edge."""
    a = turn_of(p)
    return (np.interp(a, _fine, _edge) + up - p[..., 2]) * np.interp(a, _fine, _steep)


def on_edge(up=0., n=420, off=0., low=0, high=360):
    """Points along the edge."""
    a = np.radians(np.linspace(low, high, n))
    folded = np.degrees(np.where(a > np.pi, 2 * np.pi - a, a))
    z = np.interp(folded, _fine, _edge) + up
    p = MIDDLE * [1, 1, 0] + np.stack([np.sin(a) * .1, np.cos(a) * .1, z], -1)
    for _ in range(12):
        way = unit((p - MIDDLE) * [1, 1, 0])
        p = p - way * (bowl(p) - off)[:, None]
    return p


def build(cap, bowl_, brass, strap):
    # The arming cap: quilted linen, that shows round the face.
    low = lambda p: below(p, -.0062 - .004 * ramp(turn_of(p), 110, 130))
    carve((-.11, -.13, -.11), (.11, .11, .15), .0031, lambda p: smax(np.maximum(bowl(p, -.0062), -bowl(p, -.0140) - .0012 * np.abs(np.sin(p[..., 0] * 330))), low(p), .003), cap)
    line = on_edge(-.0060, 420, -.0068)
    cap.tube(np.vstack([line, line[:1]]), [.0034, .0034], sides=8, step=.003, ridge=.03)
    # The steel.
    carve((-.12, -.20, -.10), (.12, .13, .16), .0018, lambda p: smax(np.abs(bowl(p) + .0019) - .0020 + (noise(p, 26) - .5) * .0006, below(p), .0008), bowl_)
    line = on_edge(0, 520, .0002)
    brass.tube(np.vstack([line, line[:1]]), [.0027, .0027], sides=10, step=.0022, ridge=.02)
    # A band above the edge, with waves on it, and rivets.
    for low_, high_ in ((-52, 52),):
        line = on_edge(.0125, 260, .0014, low_, high_)
        n = slope(bowl, line)
        ribbon(brass, line, n, .0165, .0022)
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        t = unit(np.gradient(line, axis=0))
        up = np.cross(n, t)
        up = up * np.sign(up[:, 2:3])
        brass.tube(line + n * .0016 + up * (np.sin(far / .0195 * 2 * np.pi) * .0036)[:, None], [.0013, .0013], sides=8, step=.0016, ridge=0)
    for a in np.r_[np.linspace(124, 236, 9)]:
        for up in (.0085, .0300):
            p = on_edge(up, 1, .0002, a, a)
            dome(brass, p[0], slope(bowl, p)[0], .0034)
    # A short peak that keeps the rain off.
    line = on_edge(.0012, 150, .0006, -50, 50)
    a = np.linspace(-1, 1, 150)[:, None]
    long = .0215 * np.clip(1 - np.abs(a) ** 2.6, 0, 1) ** .7
    way = unit((line - MIDDLE) * [1, 1, 0])
    u = np.linspace(0, 1, 9)
    p = np.stack([line + way * long * t + np.array([0, 0, -1.]) * long * (.30 * t + .16 * t * t) for t in u])
    n = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    sheet(bowl_, p, n * np.sign(n[4, 75, 2]), .0020)
    brass.tube(p[-1], [.0021, .0021], sides=8, step=.002, ridge=.02)
    # The strap under the chin, from the temples.
    side = [(.0868, .0300, .0060), (.0800, .0330, -.0250), (.0700, .0400, -.0620), (.0590, .0480, -.0930), (.0390, .0610, -.1190), (0, .0715, -.1305)]
    line = spline(side + [(-x, y, z) for x, y, z in side[-2::-1]], 130)
    ribbon(strap, line, unit(line - np.array([0, .035, -.070])), .0120, .0026)
    for s in (-1, 1):
        p = settle(bowl, np.array([[s * .0860, .0300, .0120]]), .0004, 8)
        dome(brass, p[0], slope(bowl, p)[0], .0048)


# --- Crests ------------------------------------------------------------------

CENTER = np.array([0, -.0100, .0320])


def arc(a, r, x=0.):
    """A point above the middle of the head. `a` is in degrees up from the front."""
    a = np.radians(a)
    return np.stack(np.broadcast_arrays(x, CENTER[1] + np.cos(a) * r, CENTER[2] + np.sin(a) * r), -1)


_angles = np.linspace(10, 200, 191)


def _reach():
    p = arc(_angles, .10)
    for _ in range(12):
        way = unit(p - CENTER)
        p = p - way * bowl(p)[:, None]
    return np.linalg.norm(p - CENTER, axis=1)


ROOT = _reach()


# The crest is a fin of enamelled steel, like a wave that breaks forward. How far forward and
# how high its edge is, from the nape to the hollow under the curl.
WAVE = [(-.1180, .0440), (-.1300, .0720), (-.1260, .1060), (-.1060, .1400), (-.0740, .1700), (-.0340, .1920), (.0100, .2030), (.0480, .2000), (.0760, .1860), (.0920, .1640), (.0915, .1500)]
HOLLOW = [(.0915, .1500), (.0800, .1610), (.0640, .1650), (.0510, .1570), (.0470, .1430), (.0510, .1290), (.0530, .1130), (.0480, .1000)]
FOOT = [(.0480, .1000), (.0300, .1120), (.0000, .1180), (-.0480, .1070), (-.0850, .0800), (-.0990, .0480), (-.1180, .0440)]


class Fin:
    def __init__(self, tall=1.):
        self.tall = tall
        self.over, self.under, foot = (self.lower(spline(p, 90)) for p in (WAVE, HOLLOW, FOOT))
        self.edge = np.vstack([self.over, self.under[1:], foot[1:-1]])
        # How far each place of a grid is from the edge.
        self.low, self.step = np.array([-.160, .010]), .0010
        grid = np.stack(np.meshgrid(np.arange(290), np.arange(230), indexing="ij"), -1) * self.step + self.low
        a, b = self.edge, np.roll(self.edge, -1, 0)
        q = grid.reshape(-1, 2)
        d, inside = np.full(len(q), 9.), np.zeros(len(q), bool)
        for i, j in zip(a, b):
            h = np.clip((q - i) @ (j - i) / max((j - i) @ (j - i), 1e-12), 0, 1)
            d = np.minimum(d, np.linalg.norm(q - i - h[:, None] * (j - i), axis=1))
            inside ^= ((i[1] > q[:, 1]) != (j[1] > q[:, 1])) & (q[:, 0] < (j[0] - i[0]) * (q[:, 1] - i[1]) / (j[1] - i[1] + 1e-12) + i[0])
        self.d = np.where(inside, -d, d).reshape(grid.shape[:2])

    def lower(self, p):
        """Brings points nearer to the helmet."""
        q = p - CENTER[1:]
        a, r = np.degrees(np.arctan2(q[:, 1], q[:, 0])), np.linalg.norm(q, axis=1)
        root = np.interp(a, _angles, ROOT)
        r = np.where(r > root, root + (r - root) * self.tall, r)
        return CENTER[1:] + np.stack([np.cos(np.radians(a)), np.sin(np.radians(a))], -1) * r[:, None]

    def __call__(self, p):
        q = np.clip((p[..., 1:] - self.low) / self.step, 0, np.array(self.d.shape) - 1.001)
        i = q.astype(int)
        f, g = q[..., 0] - i[..., 0], q[..., 1] - i[..., 1]
        i, j = i[..., 0], i[..., 1]
        return (self.d[i, j] * (1 - f) + self.d[i + 1, j] * f) * (1 - g) + (self.d[i, j + 1] * (1 - f) + self.d[i + 1, j + 1] * f) * g

    def thick(self, p):
        r = np.linalg.norm((p - CENTER)[..., 1:], axis=-1)
        a = np.degrees(np.arctan2(p[..., 2] - CENTER[2], p[..., 1] - CENTER[1]))
        return .0100 + .0060 * np.exp(-np.maximum(r - np.interp(a, _angles, ROOT), 0) / .012)

    def build(self, enamel, brass, tail=None):
        carve((-.024, -.160, .030), (.024, .125, .238), .0017, lambda p: smax(self(p), np.abs(p[..., 0]) - self.thick(p), .0060), enamel)
        flat = lambda q, x=0.: np.c_[np.full(len(q), x), q]
        way = np.gradient(self.over, axis=0)
        way = way / np.linalg.norm(way, axis=1)[:, None]
        # Lines of water in it, on both sides, that follow the back of the wave.
        for deep, first, last in ((.0060, 1, 90), (.0190, 9, 82), (.0320, 16, 72), (.0450, 24, 60)):
            deep = deep if first == 1 else deep * self.tall
            line = (self.over + np.stack([way[:, 1], -way[:, 0]], -1) * deep)[first:last]
            line = line[self(flat(line)) < -.004]
            for s in (-1, 1):
                q = flat(line)
                q[:, 0] = s * self.thick(q)
                brass.tube(q, [.0010, .0022, .0026, .0024, .0010], sides=8, step=.002, ridge=0)
        # Its foot is riveted to the helmet.
        for a in (66, 88, 110, 132, 154):
            for s in (-1, 1):
                p = settle(bowl, arc(np.array([a]), np.interp(a, _angles, ROOT), s * .0165), .0003, 8)
                dome(brass, p[0], slope(bowl, p)[0], .0032)
        if tail is not None:
            self.tail(tail, brass)

    def tail(self, part, brass):
        """Horsehair from a socket behind, down to the shoulders."""
        own = np.random.default_rng(4)
        n = 1500
        line = spline([(0, -.128, .070), (0, -.150, .078), (.002, -.172, .058), (.004, -.182, .000), (.008, -.178, -.075), (.010, -.170, -.140)], 14)
        wide = np.interp(np.linspace(0, 1, 14), [0, .15, .5, .85, 1], [.0085, .0120, .0190, .0150, .0050])
        th, r = own.random(n) * 2 * np.pi, np.sqrt(own.random(n))
        p = line[None] + np.stack([np.cos(th) * r, np.sin(th) * r * .7, 0 * th], -1)[:, None] * wide[None, :, None]
        p = p + (noise(p * [1, 1, .4] + own.random((n, 1, 3)) * .015, 60)[..., None] - .5) * .008
        locks(part, p, np.stack([np.cos(th), np.sin(th), 0 * th], -1)[:, None], np.linspace(.0024, .0010, 14)[None], np.broadcast_to(np.linspace(.2, 1, 14), (n, 14)))
        brass.tube([(0, -.114, .066), (0, -.126, .069), (0, -.136, .074)], [.0125, .0110, .0115], sides=20, step=.002, ridge=0)
