"""The two swords, in the space of `stance.Hand`: x to the knuckles, y out of the back of the
hand, and z towards the point. Both are turned a little in the fist."""

import numpy as np

import stance as S
from kit import TAU, carve, egg, noise, rod, smax, smin
from shapes import dome, lathe, move, quads, table

HAND = S.HANDS[1]
TURN = np.radians(30)
FRAME = (np.array([[np.cos(TURN), np.sin(TURN), 0], [-np.sin(TURN), np.cos(TURN), 0], [0, 0, 1]]) @ HAND.frame).T
GUARD = .0500


def in_place(parts):
    for part in parts:
        move(part, FRAME, HAND.origin)


def blade(part, start, long, widths, thick, groove, nicks=0.):
    """`widths` has rows of (0 to 1 along it, half its width). `groove(u, x)` says how deep it is
    hollowed, for places from -1 to 1 across it."""
    n, m = 340, 33
    u = np.linspace(0, 1, n)
    w, = table(u, widths)
    w = np.maximum(w, .0002)
    t = np.interp(u, [0, .7, .95, 1], [thick, thick * .72, thick * .45, .0003])
    x = np.sin(np.linspace(-np.pi / 2, np.pi / 2, m))
    ax = np.abs(x)[None]
    high = t[:, None] * np.maximum(1 - ax ** 1.35, 0) * (1 - groove(u[:, None], x[None])) + .00022
    bite = nicks * np.clip(noise(np.stack([u * 34, 0 * u + 3., 0 * u], -1), 1.) - .70, 0, 1) * 4
    side = np.stack([x[None] * (w * (1 - bite * .04))[:, None], high, np.broadcast_to((start + u * long)[:, None], high.shape)], -1)
    other = side[:, ::-1] * [1, -1, 1]
    v = np.concatenate([side, other], 1)
    flow = np.stack([v[..., 0], np.sign(v[..., 1]) * .5, v[..., 2]], -1)
    part.add(v.reshape(-1, 3), quads(n, 2 * m, True), flow.reshape(-1, 3), 0.)


def wrapped(part, low, high, r, pitch, deep):
    s = np.linspace(low, high, 150)
    swell = 1 + .10 * np.cos((s - (low + high) / 2) / (high - low) * TAU)
    lathe(part, (0, 0, 0), (0, 0, 1), np.c_[s, (r - deep + deep * np.abs(np.sin(s * np.pi / pitch)) ** .6) * swell], 28, squash=(1.06, .90), first=(1, 0, 0))


def plain(steel, hilt, grip):
    """Straight, narrow, and a little chipped, with one groove. The guard is bowed like a bridge."""
    hollow = lambda u, x: .50 * np.exp(-(x / .30) ** 2) * np.clip((.66 - u) / .06, 0, 1)
    blade(steel, GUARD, .760, [(0, .0252), (.15, .0243), (.5, .0226), (.80, .0200), (.90, .0168), (.96, .0100), (1, .0002)], .0033, hollow, 1.)
    bow = lambda x: GUARD - .0005 - 1.9 * x * x

    def cross(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        d = smax(np.abs(z - bow(x)) * .92 - .0062 - .0030 * np.clip((np.abs(x) - .055) / .03, 0, 1), np.abs(y) - .0088, .003)
        d = smax(d, np.abs(x) - .0880, .004)
        return smin(d, egg(p, (0, 0, GUARD - .002), (.017, .0125, .0110)), .006) + (noise(p, 70) - .5) * .0008

    carve((-.095, -.016, .020), (.095, .016, .066), .0013, cross, hilt)
    wrapped(grip, -.0590, .0450, S.GRIP_R[1], .0062, .0012)
    lathe(hilt, (0, 0, -.0820), (0, 1, 0), [(-.0130, .00001), (-.0125, .0130), (-.0085, .0205), (-.0060, .0235), (0, .0245), (.0060, .0235), (.0085, .0205), (.0125, .0130), (.0130, .00001)], 44, rough=.0010)
    lathe(hilt, (0, 0, 0), (0, 0, 1), [(-.0640, .0100), (-.0620, .0150), (-.0580, .0158), (-.0555, .0140)], 28)
    dome(hilt, (0, 0, -.1055), (0, 0, -1), .0062, .7, 16)
    in_place((steel, hilt, grip))


def river(steel, hilt, grip, wire):
    """River Steel: broader, and widest near the point, with a shallow groove. The guard is two waves."""
    hollow = lambda u, x: .38 * np.exp(-(x / .34) ** 2) * np.clip((.74 - u) / .05, 0, 1)
    blade(steel, GUARD, .800, [(0, .0345), (.10, .0322), (.32, .0300), (.55, .0322), (.72, .0350), (.84, .0318), (.93, .0200), (.98, .0070), (1, .0002)], .0040, hollow)
    for s in (-1, 1):  # Each arm runs out, dips, and curls up at its end.
        line = [(s * .004, 0, .0480), (s * .030, 0, .0440), (s * .058, 0, .0400), (s * .084, 0, .0430), (s * .102, 0, .0560), (s * .103, 0, .0710), (s * .092, 0, .0770), (s * .084, 0, .0700), (s * .088, 0, .0625)]
        hilt.tube(line, [.0088, .0082, .0074, .0070, .0064, .0056, .0048, .0040, .0034], sides=18, step=.002, ridge=0, wide=((0, 1, 0), 1.35))
    carve((-.03, -.02, .025), (.03, .02, .080), .0012, lambda p: smin(egg(p, (0, 0, .0470), (.0220, .0140, .0125)), rod(p, (0, 0, .048), (0, 0, .066), .0135, .0040, (1.5, .62, 1)), .006), hilt)
    wrapped(grip, -.0590, .0430, S.GRIP_R[1], .0085, .0014)
    s = np.linspace(-.057, .041, 420)
    a = s / .0085 * np.pi
    wire.tube(np.stack([np.cos(a) * .0152, np.sin(a) * .0130, s], -1), [.0008, .0008], sides=6, step=.002, ridge=0)
    # The pommel is a ring, like the arch of a bridge and what the river shows of it.
    a = np.linspace(0, TAU, 60)
    hilt.tube(np.stack([np.cos(a) * .0185, 0 * a, -.0850 + np.sin(a) * .0185], -1), [.0072, .0072], sides=16, step=.002, ridge=0)
    lathe(hilt, (0, 0, 0), (0, 0, 1), [(-.0690, .0080), (-.0660, .0140), (-.0600, .0162), (-.0560, .0145)], 28)
    carve((-.02, -.008, -.105), (.02, .008, -.065), .0010, lambda p: smax(np.abs(p[..., 1]) - .0030, np.hypot(p[..., 0], p[..., 2] + .085) - .0170, .001), hilt)
    in_place((steel, hilt, grip, wire))
