"""The shape of the horse, as distances. x is mirrored: the right side stands for both."""

import numpy as np

from kit import egg, rod, smax, smin, unit

# The head lies along its own y axis, from the poll to the muzzle.
POLL = np.array([0, 1.10, 2.13])
HEAD_PITCH = np.radians(-57)


def head_local(p):
    c, s = np.cos(-HEAD_PITCH), np.sin(-HEAD_PITCH)
    q = p - POLL
    return np.stack([q[..., 0], q[..., 1] * c - q[..., 2] * s, q[..., 1] * s + q[..., 2] * c], -1)


def head_world(q):
    c, s = np.cos(HEAD_PITCH), np.sin(HEAD_PITCH)
    q = np.asarray(q, float)
    return np.stack([q[..., 0], q[..., 1] * c - q[..., 2] * s, q[..., 1] * s + q[..., 2] * c],
                    -1) + POLL


def mirrored(p):
    m = np.array(p, float)
    m[..., 0] = np.abs(m[..., 0])
    return m


NECK = [((0, .46, 1.36), .275), ((0, .70, 1.62), .235), ((0, .88, 1.87), .185),
        ((0, 1.01, 2.05), .140), ((0, 1.10, 2.11), .108)]


def neck(m):
    d = None
    for (a, ra), (b, rb) in zip(NECK, NECK[1:]):
        r = rod(m, a, b, ra, rb, (.64, 1, 1))
        d = r if d is None else smin(d, r, .04)
    # The crest arches above it.
    crest = rod(m, (0, .34, 1.62), (0, .60, 1.90), .055, .062, (.8, 1, 1))
    crest = smin(crest, rod(m, (0, .60, 1.90), (0, .84, 2.14), .062, .055, (.8, 1, 1)), .06)
    crest = smin(crest, rod(m, (0, .84, 2.14), (0, 1.04, 2.21), .055, .036, (.8, 1, 1)), .06)
    return smin(d, crest, .12)


def trunk(m):
    """The body without legs, neck or head."""
    d = egg(m, (0, -.06, 1.25), (.315, .66, .345))
    d = smin(d, egg(m, (0, .30, 1.25), (.285, .42, .385)), .10)
    d = smin(d, egg(m, (.085, -.58, 1.35), (.225, .38, .275)), .12)  # Croup
    d = smin(d, egg(m, (.105, -.76, 1.21), (.175, .21, .27)), .10)
    d = smin(d, egg(m, (.110, .60, 1.23), (.165, .205, .235)), .07)  # Breast
    d = smin(d, rod(m, (0, .40, 1.555), (0, .02, 1.525), .085, .080), .11)  # Withers
    d = smin(d, rod(m, (.150, .34, 1.50), (.205, .60, 1.14), .110, .125), .07)  # Shoulder
    return d


def legs(m):
    # Fore: upper arm, forearm, knee, cannon, tendon, fetlock, pastern.
    d = rod(m, (.205, .56, 1.14), (.200, .43, 1.00), .130, .108)
    d = smin(d, rod(m, (.198, .44, 1.00), (.188, .495, .66), .100, .056, (.88, 1, 1)), .06)
    d = smin(d, egg(m, (.188, .505, .605), (.056, .060, .080)), .035)
    d = smin(d, rod(m, (.188, .498, .56), (.188, .490, .24), .038, .034), .025)
    d = smin(d, rod(m, (.188, .452, .54), (.188, .448, .23), .017, .019), .014)
    d = smin(d, egg(m, (.188, .478, .195), (.045, .053, .050)), .025)
    d = smin(d, rod(m, (.188, .490, .18), (.188, .552, .090), .037, .042), .025)
    # Hind: thigh, stifle, gaskin, hock, cannon.
    h = egg(m, (.200, -.60, 1.12), (.130, .235, .290))
    h = smin(h, egg(m, (.225, -.44, 1.01), (.090, .110, .120)), .06)
    h = smin(h, rod(m, (.215, -.52, .98), (.195, -.775, .70), .110, .056, (.80, 1, 1)), .06)
    h = smin(h, rod(m, (.195, -.70, .92), (.195, -.850, .69), .050, .026), .03)  # Tendon
    h = smin(h, egg(m, (.195, -.815, .635), (.052, .066, .080)), .030)
    h = smin(h, rod(m, (.195, -.875, .69), (.195, -.850, .60), .026, .022), .02)
    h = smin(h, rod(m, (.195, -.812, .58), (.195, -.800, .24), .040, .036), .025)
    h = smin(h, rod(m, (.195, -.857, .56), (.195, -.842, .23), .017, .019), .014)
    h = smin(h, egg(m, (.195, -.812, .195), (.046, .054, .051)), .025)
    h = smin(h, rod(m, (.195, -.800, .18), (.195, -.735, .090), .038, .043), .025)
    return np.minimum(d, h) - .007


def head(m):
    q = head_local(m)
    q[..., 0] = np.abs(q[..., 0])
    d = egg(q, (0, .055, -.020), (.095, .130, .105))  # Skull
    d = smin(d, egg(q, (.040, .130, -.095), (.048, .125, .112)), .035)  # Jowl
    d = smin(d, rod(q, (0, .10, -.005), (0, .47, -.030), .088, .050, (.88, 1, 1)), .04)  # Nose
    d = smin(d, rod(q, (.022, .20, -.130), (.018, .47, -.092), .036, .030), .03)  # Jaw
    d = smin(d, egg(q, (0, .515, -.055), (.062, .072, .066)), .035)  # Muzzle
    d = smin(d, egg(q, (0, .535, -.112), (.038, .040, .026)), .012)  # Lower lip
    d = smin(d, rod(q, (.076, .13, -.020), (.050, .31, -.034), .012, .008), .018)  # Cheek ridge
    d = smin(d, rod(q, (.055, .100, .050), (.080, .165, .034), .016, .012), .022)  # Brow
    eye = np.array([.078, .150, .010])
    d = smax(d, -egg(q, eye + [.008, 0, 0], (.022, .030, .021)), .010)
    d = smin(d, egg(q, eye - [.008, 0, 0], (.024, .027, .022)), .003)
    d = smax(d, -egg(q, (.044, .552, -.030), (.017, .025, .013)), .010)  # Nostril
    d = smin(d, egg(q, (.040, .550, -.012), (.014, .024, .010)), .014)
    d = smax(d, -rod(q, (.060, .470, -.095), (0, .590, -.097), .004, .004), .008)  # Mouth
    return d


def ear(m):
    q = head_local(m) - np.array([.058, .005, .075])
    way = unit(np.array([.16, -.10, 1.0]))
    up = q @ way
    side = q - up[..., None] * way
    u = np.clip(up / .155, 0, 1)
    wide = .034 * np.sin(np.pi * np.clip(u * .86 + .14, 0, 1)) ** .7 + .002
    d = np.linalg.norm(side * [1, 1.35, 1], axis=-1) - wide
    d = np.maximum(d, np.maximum(-up - .02, up - .150))
    hollow = np.linalg.norm((side - np.array([.012, .016, 0])) * [1, 1.2, 1], axis=-1) - wide * .72
    return smax(d * .8, -np.maximum(hollow, .018 - up) * .8, .004)


def body(m):
    """Trunk and neck: what cloth and armour lie on."""
    return smin(trunk(m), neck(m), .12)


def horse(p):
    m = mirrored(p)
    d = smin(body(m), legs(m), .055)
    d = smin(d, head(m), .045)
    d = smin(d, ear(m), .012)
    # Hollows: behind the elbow, the flank and the throat; and the line down the chest.
    d = smax(d, -egg(m, (.36, -.33, 1.20), (.07, .10, .20)), .10)
    return smax(d, -rod(m, (0, .84, 1.36), (0, .84, 1.06), .020, .020), .05)
