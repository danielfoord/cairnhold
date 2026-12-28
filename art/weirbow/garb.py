"""What they wear: a coat that is ivory on the right and teal on the left, long behind, open where
the legs need it, one sleeve in a bracer and the other rolled up. The cloth is simulated as the
Reedguard's is."""

import numpy as np

import stance as S
from cloth import Drum, Solid, drape, finer, outside, rumple, smooth, soft_folds
from kit import TAU, carve, noise, say, settle, slope, smax, spline, unit
from shapes import around, buckle, dome, lathe, lengths, outward, ramp, ribbon, sew, sheet, tube_of
from stance import at

UP = at(0, 0, 1)


def dressed(p):
    """The body with boots on: what cloth lies on."""
    import marshboots
    d = S.body(p)
    for s in S.SIDES:
        d = np.minimum(d, S.forearm(p, s))
    for s, foot in S.FEET.items():
        near = (p[..., 2] < .50) & (np.linalg.norm(p[..., :2] - foot.origin[:2], axis=-1) < .30)
        if near.any():
            d[near] = np.minimum(d[near], np.maximum(marshboots.shaft(foot.local(p[near]), foot), p[near][..., 2] - .47) - .004)
    return d


def solid_body():
    e = np.array([*S.SHOULDER.values(), *S.ELBOW.values(), *S.WRIST.values(), *S.KNEE.values(), *S.ANKLE.values(), S.HEAD])
    return Solid(dressed, [*(e.min(0)[:2] - .16), .26], [*(e.max(0)[:2] + .16), max(1.62, e[:, 2].max() + .10)], .008)


def crumple(start, rest, solid, off, held, **how):
    wild = np.random.default_rng(3)
    start = start + (noise(start, 24)[..., None] - .5) * .006 + wild.normal(size=start.shape) * .0004
    return drape(start, rest, held, solid, off, **how)


def even(p, wide, times):
    """Takes the kinks out of the two side edges of a piece of cloth."""
    i = np.arange(p.shape[1])
    near = np.clip(1 - np.minimum(i, i[::-1]) / wide, 0, 1)[None, :, None] * .5
    for _ in range(times):
        q = p.copy()
        q[1:-1] = (p[:-2] + p[2:]) / 2
        p = p * (1 - near) + q * near
    return p


# --- The coat -----------------------------------------------------------------------

MIDDLE = at(0, -.014)


def bodice(ivory, teal, cord, horn, rope):
    """From the neck to the belt. The teal half is folded over the ivory one, and tied."""
    z = np.r_[np.linspace(1.512, 1.10, 74), np.linspace(1.096, S.BELT - .030, 14)]
    front = np.interp(z, [1.02, 1.10, 1.25, 1.40, 1.52], [.072, .070, .058, .032, .004])  # Where the edge is, across.
    edge = np.arctan2(.130, front)

    def surface(turn, off):
        rows = []
        for i, level in enumerate(z):
            above = level - S.BELT
            loose = .0110 + .0110 * np.exp(-((above - .055) / .040) ** 2) - .004 * np.exp(-((above + .01) / .03) ** 2)
            pleat = np.sin(turn[i] * 31 + 2.5 * np.sin(turn[i] * 3 + 1)) * .0032 * np.exp(-((above - .02) / .060) ** 2)
            rows.append(around(S.torso, MIDDLE, np.full(turn.shape[1], level), turn[i], loose + off[i] + pleat))
        return smooth(np.array(rows), False, 2)

    t = np.linspace(0, 1, 100)[None]
    halves = []
    for part, low, high, off in ((ivory, np.full(len(z), -np.pi / 2 - .02), edge + .16, 0.), (teal, edge, np.full(len(z), 1.5 * np.pi + .02), .0042)):
        turn = low[:, None] * (1 - t) + high[:, None] * t
        lift = off * (1 - ramp(np.abs(turn - edge[:, None]), .30, .60))
        p = finer(surface(turn, lift), False, 1)
        p = rumple(p, False, .16, .050, .0036, 1., lean=.35 if off else -.35, seed=5 + off * 100)
        p = rumple(p, False, .06, .026, .0011, 1., lean=.8, seed=15)
        p = smooth(p, False, 1)
        out = outward(p, False, at(0, -.014, 1.25))
        x, y = lengths(p)
        e = x if off else np.full(x.shape, .5)
        halves.append((p, out, e))
        world = S.put(p)
        sheet(part, world, outward(world, False, S.put(at(0, -.014, 1.25))), .0034, False, np.stack([x, y, e], -1), back=False)
    p, out, _ = halves[1]
    line, n = p[:, 0], out[:, 2]
    rim = S.put(line + n * .0012)
    cord.tube(rim[4:-2], [.0026, .0026], sides=8, step=.004, ridge=.12)
    # Horn pegs in loops of cord.
    for level in (1.395, 1.285, 1.180):
        i = int(np.argmin(np.abs(line[:, 2] - level)))
        c, m = p[i, 3] + n[i] * .0080, n[i]
        way = unit(p[i, 6] - p[i, 0])
        c = c - way * .010
        q = np.array([c - way * .024 - m * .002, c, c + way * .024 - m * .002])
        horn.tube(S.put(q), [.0032, .0058, .0062, .0056, .0030], sides=12, step=.003, ridge=.05, k=.35)
        for e in (-1, 1):
            loop = [c + way * .040 - m * .0060 + UP * e * .003, c + way * .018 + UP * e * .0085 - m * .001, c - way * .004 + UP * e * .0075 + m * .001, c - way * .010 - m * .002]
            rope.tube(S.put(np.array(loop)), [.0019, .0019], sides=7, step=.003, ridge=.25)
            rope.tube(S.put(np.array([c - way * .030 - m * .0060 + UP * e * .003, c - way * .012 - m * .001 + UP * e * .004, c + m * .004])), [.0019, .0019], sides=7, step=.003, ridge=.25)
    say("bodice")
    return np.concatenate([S.put(h[0]).reshape(-1, 3) for h in halves])


def skirts(ivory, teal, legs, seed=4):
    """Open in front and behind, to the knee in front and to the calf behind."""
    columns, rows = 200, 58
    turn = np.pi / 2 - .20 + (np.arange(columns) + .5) / columns * TAU  # Starts at the front, and goes round by their left.
    back = .5 - .5 * np.sin(turn)
    long = .418 + .172 * ramp(back, .25, 1.)
    top = S.put(S.waist(turn, .0085, -.004))
    lowest = S.put(S.waist(turn, .0085, .30))
    girth = np.linalg.norm(np.roll(top, -1, 0) - top, axis=1).sum()
    axis = S.put(at(0, -.014, S.BELT))
    way = unit((lowest - S.put(at(0, -.014, S.BELT - .30))) * [1, 1, 0])
    t = np.linspace(0, 1, rows)[:, None]
    wave = (np.cos(turn * 9 + 2.2 * np.sin(turn * 2 + 1)) * .050 + np.cos(turn * 17 + 3 * np.sin(turn + 2)) * .012)[None] * t
    start = top + way * (.10 * t ** .75 + wave)[..., None] - UP * (long * .985 * t)[..., None]
    r = girth / TAU * (1 + 1.75 * t * long / .5)
    rest = np.stack(np.broadcast_arrays(np.cos(turn)[None] * r, np.sin(turn)[None] * r, -long * t), -1)
    held = np.zeros((rows, columns))
    held[:2] = 1
    cone = top[None] + way[None] * (.034 * t ** .75)[..., None] - UP * (long * t * .97)[..., None]
    near = [c[(c[:, 2] < axis[2] - .02)] for c in legs]
    drum = Drum(np.concatenate([*near, top - [0, 0, .01], finer(cone, True, 2).reshape(-1, 3)]), axis[:2], .30, 1.12)
    start[2:] = outside(start[2:], drum, .010)
    cut = np.repeat(np.arange(rows) >= 9, columns)
    p = drape(start, rest, held, drum, .004, steps=240, rounds=18, stiff=.10, cut=cut, weight=9.)
    cloud = []
    for part, half in ((teal, p[:, :columns // 2]), (ivory, p[:, columns // 2:])):
        q = finer(smooth(half, False, 2), False, 1)
        t = np.linspace(0, 1, len(q))[:, None]
        q = rumple(q, False, .30, .060, .0050, np.clip(t * 5, 0, 1), lean=.2, seed=seed)
        q = rumple(q, False, .09, .034, .0018, np.clip(t * 3, 0, 1), lean=.6, seed=seed + 10)
        q = even(outside(smooth(q, False, 1), drum, .007), 14, 60)
        # Where the halves meet, the teal one lies over the other.
        side = np.minimum(np.arange(q.shape[1]), np.arange(q.shape[1])[::-1])
        out = outward(q, False, at(*axis[:2], .8))
        q = q + out * (.0045 * np.clip(1 - side / 26, 0, 1) * (1 if part is teal else -1))[None, :, None]
        x, y = lengths(q)
        slit = np.minimum(x, x[:, -1:] - x) + np.maximum(.070 - y, 0) * 3
        edge = np.minimum(y[-1:] - y, slit * 1.7)
        flow = np.stack([x.mean(0)[None].repeat(len(q), 0), y, edge], -1)
        sheet(part, q, outward(q, False, at(*axis[:2], .8)), .0050, False, flow)
        cloud.append(q.reshape(-1, 3))
    say("skirts")
    return np.concatenate(cloud)


# --- Sleeves and the bracer --------------------------------------------------------------

def sleeves(long, short, roll, solid):
    """The arm that holds the bow is covered to the bracer. The other sleeve is rolled above the elbow."""
    s = -1
    shoulder, elbow, wrist = S.SHOULDER[s], S.ELBOW[s], S.WRIST[s]
    inner = unit(S.put(S.SHOULDER_REST[s] * [.3, 1, 1]) - shoulder)
    end = elbow + S.FORE[s] * S.LOWER * .46
    straight = np.linalg.norm(wrist - shoulder) / (S.UPPER + S.LOWER) > .95
    start, rest = tube_of([shoulder + inner * .028, shoulder * .5 + elbow * .5, elbow + unit(elbow - (shoulder + wrist) / 2) * (.006 if not straight else 0), elbow * .45 + end * .55, end],
                          [.074, .078, .076, .070, .062, .054, .044], 104, .0072, 1.08, 1.04)
    held = np.zeros(start.shape[:2])
    held[:4], held[-3:] = 1, 1
    p = finer(smooth(crumple(start, rest, solid, .008, held, steps=150, rounds=16, stiff=.22, weight=4.5, grip=.8), True, 4))
    t = np.linspace(0, 1, len(p))[:, None]
    inside = unit((shoulder + wrist) / 2 - elbow)
    crease = np.clip((unit(p - p.mean(1, keepdims=True)) @ inside) * .8 + .4, .04, 1)
    p = soft_folds(p, .0080 if not straight else .0045, crease ** 1.3 * np.exp(-((t - .62) / .17) ** 2), pitch=.036, bow=(1.0, -.7), wander=.7, seed=4)
    p = soft_folds(p, .0062, ramp(t, .45, .9), pitch=.044, bow=(1.7, 1.0), wander=1.2, seed=11)
    p = rumple(p, True, .11, .040, .0042, .4 + .6 * t, lean=-3., seed=1)
    p = S.off_string(smooth(p, True, 1), gap=.010)
    along = (p - elbow) @ S.FORE[s] / S.LOWER  # It goes flat into the bracer.
    arm = lambda q: S.forearm(q, s)
    for _ in range(3):
        p = p - slope(arm, p) * (np.maximum(arm(p) - .0050, 0) * ramp(along, .24, .33))[..., None]
    sheet(long, p, outward(p, True, p.mean(1, keepdims=True)), .0026, True, back=False)
    s = 1
    shoulder, elbow = S.SHOULDER[s], S.ELBOW[s]
    inner = unit(S.put(S.SHOULDER_REST[s] * [.3, 1, 1]) - shoulder)
    end = shoulder * .34 + elbow * .66
    start, rest = tube_of([shoulder + inner * .028, shoulder * .6 + elbow * .4, end], [.076, .080, .076, .068], 104, .0072, 1.12, 1.05)
    held = np.zeros(start.shape[:2])
    held[:4], held[-2:] = 1, 1
    p = finer(smooth(crumple(start, rest, solid, .009, held, steps=120, rounds=14, stiff=.22, weight=4.5, grip=.8), True, 4))
    t = np.linspace(0, 1, len(p))[:, None]
    p = soft_folds(p, .0075, ramp(t, .15, .6), pitch=.042, bow=(1.5, .9), wander=1.1, seed=21)
    p = rumple(p, True, .10, .038, .0036, .4 + .6 * t, lean=3., seed=2)
    sheet(short, smooth(p, True, 1), outward(p, True, p.mean(1, keepdims=True)), .0026, True, back=False)
    # Three turns of cloth, one over the other.
    way = unit(elbow - shoulder)
    a = unit(np.cross(way, at(0, 1, .2)))
    b = np.cross(way, a)
    th = np.arange(150) / 150 * TAU
    for i, (along, r, thick) in enumerate(((-.018, .0600, .0120), (.002, .0590, .0135), (.021, .0560, .0125))):
        v = np.linspace(0, TAU, 18, False)
        lump = noise(np.stack([np.cos(th) * 2.2, np.sin(th) * 2.2, 0 * th + i * 3], -1), 1.) - .5
        c = end + way * (along + .012 * lump)[:, None]
        out = a * np.cos(th)[:, None] + b * np.sin(th)[:, None]
        q = c[None] + out[None] * (r + .006 * lump + np.cos(v)[:, None] * thick * (1 + .35 * lump))[..., None] + way * (np.sin(v)[:, None] * thick * 1.15 + .0 * th)[..., None]
        q = np.concatenate([q, q[:1]])
        q = rumple(q, True, .05, .030, .0030, 1., lean=6., seed=30 + i)
        sheet(roll, q, outward(q, True, c.mean(0)) * 0 + unit(q - c[None]), .0010, True, back=False)
    say("sleeves")


def bracer(leather, plate, lace, brass):
    """On the arm that holds the bow: hard leather, with a smooth plate of horn where the string strikes."""
    s = -1
    a, way = S.ELBOW[s], S.FORE[s]
    inside = S.BOW.frame[0]  # The string passes on their right of that arm.
    front = unit(inside - way * (inside @ way))
    side = np.cross(way, front)

    def place(p):
        q = p - a
        return (q @ way) / S.LOWER, np.arctan2(q @ side, q @ front)

    plain = lambda p: S.forearm(p, s) - .0080 - .0080 * (1 - ramp(place(p)[0], .30, .52)) - .0035 * ramp(place(p)[0], .84, .95)

    def edge(p):
        t, turn = place(p)
        ends = np.maximum(.285 + .045 * np.abs(turn) / np.pi - t, t - .930 + .040 * np.abs(turn) / np.pi) * S.LOWER
        return smax(ends, (np.abs(turn) - 2.75 - .08 * np.sin(t * 9)) * .042, .006)

    def shell(p):
        t, turn = place(p)
        rim = np.exp(-((edge(p) + .0075) / .0014) ** 2) * .0010
        return plain(p) + (noise(p, 34) - .5) * .0026 + rim

    middle = a + way * S.LOWER * .60
    carve(middle - .15, middle + .15, .0024, lambda p: smax(np.abs(shell(p)) - .0018, edge(p), .0014), leather)

    def panel(p):
        t, turn = place(p)
        x, y = (t - .60) / .235, turn / .62
        d = ((np.abs(x) ** 2.6 + np.abs(y) ** 2.6) ** (1 / 2.6) - 1) * .036
        return smax(np.abs(plain(p) - .0042 + .0006 * np.abs(np.sin(turn * 12)) * (np.abs(x) < .8)) - .0022, d, .0020)

    carve(middle - .15, middle + .15, .0018, panel, plate)
    spot = lambda t, turn, off=.0030: settle(plain, a + way * S.LOWER * t + (front * np.cos(turn) + side * np.sin(turn)) * .05, off, 8)
    for t, turn in ((.40, 0), (.80, 0), (.60, .56), (.60, -.56), (.455, .42), (.455, -.42), (.745, .42), (.745, -.42)):
        q = spot(t, turn, .0056)
        dome(brass, q, slope(plain, q[None])[0], .0034, .6, 12)
    steps = np.linspace(.37, .87, 8)
    for i, t in enumerate(steps):
        left, right = spot(t, 2.58), spot(t, -2.58)
        for q in (left, right):
            dome(brass, q - slope(plain, q[None])[0] * .0008, slope(plain, q[None])[0], .0034, .5, 12)
        if i + 1 < len(steps):
            for q, turn in ((left, -2.58), (right, 2.58)):
                r = spot(steps[i + 1], turn)
                m = settle(plain, (q + r) / 2, .0045 + .002 * (turn > 0), 6)
                lace.tube([q, m, r], [.0015, .0017, .0015], sides=6, step=.003, ridge=.2)
    say("bracer")


# --- The belt ----------------------------------------------------------------------------

OFF = .0260


def on_belt(turn, drop=0., off=OFF):
    """A point of the belt on the upright trunk, and which way is out. In degrees, from their right."""
    a = np.radians(np.atleast_1d(np.asarray(turn, float)))
    p = S.waist(a, off, drop)
    return p, unit(slope(S.torso, p) * [1, 1, 0])


def hang(turn, drop, off):
    p, n = on_belt(turn, drop, off)
    return p[0], n[0], unit(np.cross(UP, n[0]))


def belt(leather, brass, thread):
    """Broad, and closed by a hook like those that eels are caught with."""
    first = {p: len(p.v) for p in (leather, brass, thread)}
    line, out = on_belt(np.linspace(0, 360, 260)[:-1])
    line, out = smooth(line[None], True, 10)[0], unit(smooth(out[None], True, 10)[0])
    ribbon(leather, line, out, .0500, .0054, closed=True)
    for e in (-1, 1):
        sew(thread, line + out * .0028 + UP * e * .0195, out, .0095, .0010, 2.)
    p, n, t = hang(90, 0, OFF + .0070)
    for e in (-1, 1):  # Two rings, and the hook between them.
        c = p + t * e * .046
        a = np.linspace(0, TAU, 60)
        brass.tube(c + UP * np.sin(a)[:, None] * .0245 + t * np.cos(a)[:, None] * .0135, [.0036, .0036], sides=12, step=.002, ridge=.03)
        q, m, _ = hang(90 + e * 24 * -1, 0, OFF + .0045)
        ribbon(leather, np.array([q + UP * 0 - m * .001 + t * e * .012, q, c + t * e * .012, c + n * .004]), m, .040, .0050, 1.)
        dome(brass, q + t * e * .004 + m * .0024 + UP * .010, m, .0046)
        dome(brass, q + t * e * .004 + m * .0024 - UP * .010, m, .0046)
    a = np.linspace(0, 1, 60)
    hook = p + n * .0075 + t * (np.sin((a - .5) * np.pi * 1.35) * .040)[:, None] + UP * (np.sin((a - .5) * np.pi * 2.7) * -.0135)[:, None]
    brass.tube(hook, [.0040, .0056, .0062, .0070, .0062, .0056, .0040], sides=14, step=.002, ridge=.03, wide=(n, .75))
    for i in (0, -1):
        dome(brass, hook[i], n, .0062, .9, 14)
    posed(first)


def posed(first):
    """Bends what was made on the upright trunk into the pose."""
    for part, n in first.items():
        for i in range(n, len(part.v)):
            part.v[i] = S.put(part.v[i])


# --- Straps over it all ---------------------------------------------------------------------

def over(line, clouds, gap, reach=.022, rounds=12):
    """Lays a line on top of whatever it crosses. `clouds` are points of that."""
    solid = lambda p: np.minimum(S.trunk(p), 9.)
    n = slope(solid, line)
    points = np.concatenate(clouds)
    points = points[((points > line.min(0) - .08) & (points < line.max(0) + .08)).all(1)]
    high = np.zeros(len(line))
    for i, (p, m) in enumerate(zip(line, n)):
        q = points - p
        up = q @ m
        near = (np.linalg.norm(q - up[:, None] * m, axis=1) < reach) & (up > -.03) & (up < .09)
        high[i] = up[near].max() if near.any() else 0.
    for _ in range(rounds):
        wide = np.pad(high, 1, "edge")
        high = np.maximum(high, wide[:-2] * .5 + wide[2:] * .5 - .0004)
    for _ in range(rounds // 3):
        wide = np.pad(high, 1, "edge")
        high = high * .5 + (wide[:-2] + wide[2:]) * .25
    return line + n * (high + gap)[:, None], n


# From the mouth of the quiver over the right shoulder, across the chest, round the left hip and back.
STRAP = [(.128, -.158, 1.470), (.128, -.095, 1.512), (.122, -.020, 1.532), (.112, .055, 1.490), (.080, .112, 1.400), (.010, .125, 1.280), (-.075, .108, 1.165), (-.140, .040, 1.095),
         (-.158, -.040, 1.070), (-.140, -.115, 1.058)]


def strap(leather, brass, thread, path, clouds, wide=.036, clasp=.44, k=1.):
    """A strap along points of the upright trunk."""
    line = settle(S.trunk, S.put(spline(np.array(path), 150)), .004, 6)
    first = line
    line, n = over(line, clouds, .0040)
    low = ((line - first) * n).sum(1)
    for i in range(500):  # It is pulled tight over what sticks out.
        line[1:-1] = line[1:-1] * .2 + (line[:-2] + line[2:]) * .4
        line[1:-1] += (n * np.maximum(low - ((line - first) * n).sum(1), 0)[:, None])[1:-1]
    for _ in range(6):
        line[1:-1] = line[1:-1] * .5 + (line[:-2] + line[2:]) * .25
    n = unit(smooth(n[None], False, 6)[0])
    ribbon(leather, line, n, wide, .0042, 0.)
    side = np.cross(unit(np.gradient(line, axis=0)), n)
    for e in (-1, 1):
        sew(thread, line + n * .0022 + side * e * (wide / 2 - .005), n, .0100, .0010, 2.)
    i = int(len(line) * clasp)
    buckle(brass, line[i] + n[i] * .0036, n[i], line[i + 1] - line[i - 1], wide + .014, .034, .0030)
    j = i + 9
    ribbon(leather, line[j - 1:j + 2], n[j - 1:j + 2] * 1., wide + .008, .0110, 1.)
    return line


def ring(part, c, axis, r, thick):
    a = np.linspace(0, TAU, 50)
    x = unit(np.cross(axis, at(.3, .5, .8)))
    y = np.cross(axis, x)
    part.tube(c + (x * np.cos(a)[:, None] + y * np.sin(a)[:, None]) * r, [thick, thick], sides=10, step=.002, ridge=.03)


def cork(part, c, axis, r, long, sides=22):
    s = np.linspace(-1, 1, 12)
    lathe(part, c, axis, np.c_[np.r_[-long / 2, s * long / 2, long / 2], np.r_[.002, r * (1 - np.abs(s) ** 5 * .35), .002]], sides, rough=.0012)
