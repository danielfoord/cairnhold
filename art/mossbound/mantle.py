"""The moss on its shoulders and back: one strong shape, with mounds, a ragged hem, and thousands of leaves on it."""

import numpy as np

from growth import cushions, drapes, flowers, fruiting, heap, moss_on
from kit import carve, egg, noise, rng, rod, smax, smin, unit
from pose import back, move
from shapes import at, pick, skin


def core_of(chest, head, look):
    """What the mounds sit on, in the world."""
    s_right, s_left = look.get("shoulders", (1., 1.))

    def core(p):
        q = back(chest, p)
        d = egg(q, (0, -.080, .300), (.165, .128, .150))
        d = smin(d, egg(q, (0, -.080, .180), (.150, .058, .150)), .05)
        d = smin(d, egg(q, (.186, -.012, .312), (.106 * s_right, .112, .084 * s_right)), .05)
        d = smin(d, egg(q, (-.186, -.012, .312), (.106 * s_left, .112, .084 * s_left)), .05)
        d = smin(d, rod(q, (-.14, .050, .350), (.14, .050, .350), .046, .046), .04)
        return smin(d, rod(q, (0, -.095, .10), (0, -.135, -.020), .080, .035, (1.35, .8, 1)), .05)  # The end of it hangs behind.

    return core


def mantle(moss, tress, fruit, bloom, joints, look):
    fine = look.get("fine", .28)
    chest, head = joints["Chest"], joints["Head"]
    core = core_of(chest, head, look)
    middle = move(chest, (0, -.05, .28))
    n = look.get("mounds", 130)
    d = unit(rng.normal(size=(n * 3, 3)) * [1.25, .9, .9])
    starts = middle + d * [.24, .16, .16]
    mounds = cushions(core, starts, .026, look.get("big", .054))
    q = back(chest, mounds[:, :3])
    # None in front of the throat or under the arms.
    keep = ~((q[:, 1] > .030) & (np.abs(q[:, 0]) < .085)) & ~((q[:, 1] > .055) & (q[:, 2] < .335)) & (q[:, 2] > -.06) & ~((np.abs(q[:, 0]) > .15) & (q[:, 2] < .27))
    keep &= np.linalg.norm(mounds[:, :3] - move(head, (0, -.02, .085)), axis=1) > .118 + mounds[:, 3]
    mounds = mounds[keep][:n]
    # Tongues that hang from its hem.
    hem = []
    for _ in range(look.get("tongues", 34)):
        side = pick(-1, 1)
        x = side * .225
        z = np.interp(abs(side), [0, .45, .75, 1], [-.030, .040, .16, .270]) + pick(-.02, .03)
        y = np.interp(abs(side), [0, .6, 1], [-.125, -.100, -.020 + pick(-.05, .06)])
        a = move(chest, (x, y, z))
        long = look.get("hem", .17) * pick(.4, 1.3) * (1 + .45 * np.sign(side) * look.get("lopsided", -1))
        hem.append((a, a + at(side * .02 + pick(-.02, .02), pick(-.03, .02), -long), pick(.022, .038), pick(.004, .010)))

    def shape(p):
        d = smin(core(p) + .010, heap(p, mounds), .012)
        for a, b, r0, r1 in hem:
            d = smin(d, rod(p, a, b, r0, r1), .012)
        d = d - .030 * (noise(p, 15) - .5) - .010 * (noise(p, 46) - .5) - .005 * (noise(p, 95) - .5)
        q = back(chest, p)
        d = smax(d, -egg(q, (0, .045, .170), (.158, .112, .200)), .012)  # Room for the ribs, the throat and the skull.
        d = smax(d, -rod(q, (0, .055, .330), (0, .16, .440), .052, .060), .012)
        return smax(d, .108 - np.linalg.norm(p - move(head, (0, .0, .085)), axis=-1), .010)

    low, high = middle - [.42, .34, .56], middle + [.42, .34, .26]
    carve(low, high, .0046, shape, moss, k=lambda p: np.clip(.24 + .34 * noise(p, 14), 0, 1))
    v, n_ = skin(moss)
    moss_on(moss, v, n_, lambda p: np.ones(len(p)), int(46_000 * fine), int(28_000 * fine ** .6), up=-.75, size=fine ** -.25)
    seen = back(chest, v)
    hanging = v[(n_[:, 2] < -.35) & (v[:, 2] < middle[2] - .02) & (seen[:, 1] < .035) & (np.abs(seen[:, 0]) > .02)]
    drapes(tress, hanging, look.get("drapes", 120), .05, look.get("long", .20), 7, .012)
    lit = n_[:, 2] > .55
    fruiting(fruit, v[lit], n_[lit], look.get("fruit", 220), .018, .042)
    flowers(bloom, v[lit], n_[lit], look.get("flowers", 16), .0125)
