"""The quilted coat, the trousers, and the mail over them. The cloth is simulated."""

import numpy as np

import boots
import shield
import stance as S
from cloth import Drum, Solid, drape, finer, outside, rumple, smooth, soft_folds
from kit import TAU, noise, rod, say, slope, unit
from shapes import around, dome, lengths, outward, ramp, ribbon, sheet, tube_of
from stance import at

BOOT = lambda p, s: np.maximum(boots.shaft(S.FEET[s].local(p), S.FEET[s]), p[..., 2] - .47)


def dressed(p):
    d = S.body(p)
    for s in S.SIDES:
        d = np.minimum(d, S.forearm(p, s))
    for s, foot in S.FEET.items():
        near = (p[..., 2] < .50) & (np.linalg.norm(p[..., :2] - foot.origin[:2], axis=-1) < .30)
        if near.any():
            d[near] = np.minimum(d[near], BOOT(p[near], s) - .004)
    return d


def crumple(start, rest, solid, off, held, **how):
    wild = np.random.default_rng(3)
    start = start + (noise(start, 24)[..., None] - .5) * .006 + wild.normal(size=start.shape) * .0004
    return drape(start, rest, held, solid, off, **how)


def quilt(p, out, count, deep, part=1., closed=True):
    """Channels that run down a coat, stitched between."""
    columns = p.shape[1]
    turn = (np.arange(columns) if closed else np.arange(columns) + .5) / columns * count
    x = np.abs((turn + .5) % 1 - .5) * 2  # 0 on the stitches and 1 in the middle.
    puff = (1 - (1 - np.clip(x, 0, 1)) ** 2.6) - .5
    lumps = .75 + .6 * (noise(p * [1, 1, .5], 34) - .35)
    return p + out * (puff[None] * lumps * deep * part)[..., None]


# --- Trousers ----------------------------------------------------------------

def trousers(parts, solid):
    legs = []
    for s, part in parts.items():
        foot = S.FEET[s]
        end = foot.world(foot.middle(.385))
        hip, knee = S.HIP[s], S.KNEE[s]
        front = at(np.sin(S.KNEES[s]), np.cos(S.KNEES[s]), 0)
        start, rest = tube_of([hip + at(-s * .004, -.006, .010), hip * .5 + knee * .5 + at(s * .004, 0, 0), knee + front * .004, knee * .5 + end * .5 - front * .008, end],
                              [.092, .092, .084, .074, .068, .062, .050], 104, .0085, 1.085, 1.04)
        rows = len(start)
        held = np.zeros(start.shape[:2])
        held[:3], held[-3:] = 1, 1
        off = np.full(rows, .006)
        off[-6:] = -.02
        p = finer(crumple(start, rest, solid, off[:, None], held, steps=150, rounds=18, stiff=.14, weight=5., grip=.9))
        t = np.linspace(0, 1, len(p))[:, None]
        p = rumple(smooth(p, True, 3), True, .30, .045, .0045, .5 + .5 * t, lean=2. * s, seed=s)
        turn = np.arange(p.shape[1]) / p.shape[1] * TAU
        behind = np.clip(.55 - np.sin(turn + S.KNEES[s]), .08, 1)[None]
        p = soft_folds(p, .0085, np.exp(-((t - .74) / .10) ** 2) * behind, pitch=.040, bow=(.8, .6), seed=3 + s)
        p = soft_folds(p, .0060, ramp(t, .74, .86) * (1 - ramp(t, .93, .97)), count=12, lean=2.5 * s, wander=1., seed=6 + s)
        # Tucked into the boot.
        q = foot.local(p)
        deep = np.maximum(boots.shaft(q, foot) + .0065, 0) * (1 - ramp(boots.top(q), -.012, .012))
        p = smooth(p - slope(lambda q: BOOT(q, s), p) * deep[..., None], True, 2)
        sheet(part, p, outward(p, True, p.mean(1, keepdims=True)), .0024, True, back=False)
        legs.append(p.reshape(-1, 3))
    say("trousers")
    return legs


# --- Sleeves -----------------------------------------------------------------

def sleeves(parts, cuffs, solid):
    for s, part in parts.items():
        shoulder, elbow, wrist = S.SHOULDER[s], S.ELBOW[s], S.WRIST[s]
        end = elbow + S.FORE[s] * (S.LOWER - .034)
        start, rest = tube_of([shoulder + at(-s * .020, 0, .004), shoulder * .5 + elbow * .5, elbow + unit(elbow - (shoulder + wrist) / 2) * .004, elbow * .45 + end * .55, end],
                              [.068, .068, .064, .060, .056, .050, .0385], 104, .0072, 1.055, 1.03)
        held = np.zeros(start.shape[:2])
        held[:4], held[-3:] = 1, 1
        p = finer(smooth(crumple(start, rest, solid, .009, held, steps=150, rounds=18, stiff=.45, weight=2.4, grip=.9), True, 6))
        t = np.linspace(0, 1, len(p))[:, None]
        inside = unit((shoulder + wrist) / 2 - elbow)
        n = outward(p, True, p.mean(1, keepdims=True))
        inner = np.clip((unit(p - p.mean(1, keepdims=True)) @ inside) * .8 + .4, .04, 1)
        p = soft_folds(p, .0055, inner ** 1.4 * np.exp(-((t - .54) / .12) ** 2), pitch=.036, bow=(1.0, -.7), wander=.6, seed=5 + s)
        p = soft_folds(p, .0045, ramp(t, .60, .92), pitch=.040, bow=(1.6, .9), wander=1.1, seed=12 + s)
        tight = np.clip(inner * 1.6, 0, 1) * np.exp(-((t - .52) / .13) ** 4)  # Inside the elbow it is pressed flat.
        p = smooth(p, True, 5)
        p = p + (smooth(p, True, 40) - p) * tight[..., None]
        n = outward(smooth(p, True, 6), True, p.mean(1, keepdims=True))
        p = quilt(p, n, 13, .0058, (1 - ramp(t, .80, .88)) * (1 - .7 * tight)) - n * (.0065 * ramp(t, .80, .90))[..., None]  # Into the cuff.
        if s == -1:  # It stays behind the shield.
            q = shield.local(p)
            p = p - S.SHIELD_OUT * np.maximum(q[..., 2] - shield.dish(q[..., 0], q[..., 1]) + shield.THICK + .004, 0)[..., None]
        sheet(part, p, outward(p, True, p.mean(1, keepdims=True)), .0030, True, back=False)
        # A cuff in ivory, turned back.
        turn = np.linspace(0, TAU, 121)[:-1]
        rows = []
        a = unit(np.cross(S.FORE[s], S.HANDS[s].frame[1]))
        b = np.cross(a, S.FORE[s])
        for i, (along, r) in enumerate([(-.012, .0350), (.0000, .0365), (.0015, .0395), (-.004, .0425), (-.018, .0455), (-.034, .0478), (-.041, .0476), (-.043, .0450)]):
            wave = (noise(np.stack([np.cos(turn) * 1.4, np.sin(turn) * 1.4, 0 * turn + i * .12 + s], -1), 1.) - .5) * .0030
            c = wrist - S.FORE[s] * .022 + S.FORE[s] * along
            rows.append(c + (a * np.cos(turn)[:, None] * 1.05 + b * np.sin(turn)[:, None] * .95) * (r + wave)[:, None])
        q = finer(np.array(rows), True)
        sheet(cuffs[s], q, outward(q, True, q.mean((0, 1))), .0030, True)
    say("sleeves")


# --- The skirts of the coat --------------------------------------------------

LONG, BAND = .485, .052


def skirts(part, under, legs):
    """Two halves, with a slit in front and behind, over a linen shirt. `flow` ends with how far it is to the edge."""
    columns, rows = 232, 60
    turn = np.pi / 2 + .10 + (np.arange(columns) + .5) / columns * TAU  # From the front, round by their left.
    top = S.waist(turn, .0120, .004)
    girth = np.linalg.norm(np.roll(top, -1, 0) - top, axis=1).sum()
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    t = np.linspace(0, 1, rows)[:, None]
    wave = np.cos(turn * 7 + 2.0 * np.sin(turn * 2 + 1))[None] * .024 * t
    start = top + way * (.105 * t ** .75 + wave)[..., None] - at(0, 0, 1) * (LONG * .985 * t)[..., None]
    r = girth / TAU * (1 + .97 * t)
    rest = np.stack(np.broadcast_arrays(np.cos(turn)[None] * r, np.sin(turn)[None] * r, -LONG * t), -1)
    held = np.zeros((rows, columns))
    held[:2] = 1
    # Quilting is stiff: it stands out from the legs, more in front and behind the stride.
    cone = top[None] + way[None] * (.088 * t ** .75 * (1 + .10 * np.sin(turn) ** 2))[..., None] - at(0, 0, 1) * (LONG * t * .97)[..., None]
    drum = Drum(np.concatenate([*legs, top - [0, 0, .01], finer(cone, True, 2).reshape(-1, 3)]), S.WAIST, .50, 1.10)
    start[2:] = outside(start[2:], drum, .012)
    cut = np.repeat(np.arange(rows) >= 13, columns)
    p = drape(start, rest, held, drum, .004, steps=220, rounds=20, stiff=.62, cut=cut, weight=7.)
    halves = []
    for half in (p[:, :columns // 2], p[:, columns // 2:]):
        q = finer(smooth(half, False, 2), False, 1)
        t = np.linspace(0, 1, len(q))[:, None]
        q = rumple(q, False, .26, .085, .0042, np.clip(t * 5, 0, 1), lean=.2, seed=4)
        q = outside(smooth(q, False, 2), drum, .004)
        x, y = lengths(q)
        hem = y[-1:] - y
        slit = np.minimum(x, x[:, -1:] - x) + np.maximum(.105 - y, 0) * 3
        edge = np.minimum(hem, slit * 2.1)
        out = outward(smooth(q, False, 8), False, at(*S.WAIST, .8))
        plain = 1 - ramp(edge, BAND - .002, BAND + .008)
        q = quilt(q, out, 13, .0085, ramp(edge, BAND + .001, BAND + .012), False) + out * (.0030 * plain)[..., None]
        flow = np.stack([x.mean(0)[None].repeat(len(q), 0), y, edge], -1)
        sheet(part, q, outward(q, False, at(*S.WAIST, .8)), .0062, False, flow)
        halves.append(q)
    turn = np.linspace(0, TAU, 220, False)
    top, t = S.waist(turn, .0060, .010), np.linspace(0, 1, 44)[:, None]
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    folds = .0065 * np.cos(turn * 19 + 2 * np.sin(turn * 3)) + .0040 * np.cos(turn * 31 + 1.)
    shirt = top[None] + way[None] * ((.070 + .010 * np.sin(turn) ** 2) * t ** .75 + folds * t)[..., None] - at(0, 0, 1) * ((LONG - .045) * t)[..., None]
    # It stays inside the coat: how near the coat comes, for each direction and height.
    bins = lambda p: (((np.arctan2(p[..., 1] - S.WAIST[1], p[..., 0] - S.WAIST[0]) / TAU % 1) * 120).astype(int) % 120, np.clip((p[..., 2] - .45) / .65 * 50, 0, 49).astype(int))
    far = lambda p: np.linalg.norm(p[..., :2] - S.WAIST, axis=-1)
    least = np.full((120, 50), 9.)
    for q in halves:
        np.minimum.at(least, bins(q), far(q))
    least = np.minimum.reduce([np.roll(least, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    shirt = smooth(outside(shirt, Drum(np.concatenate([*legs, top - [0, 0, .01]]), S.WAIST, .50, 1.10), .005), True, 2)
    shirt[..., :2] = S.WAIST + (shirt[..., :2] - S.WAIST) * np.minimum(1, (least[bins(shirt)] - .009) / far(shirt))[..., None]
    sheet(under, shirt, outward(shirt, True, at(*S.WAIST, .8)), .0020, True)
    say("skirts")


def body(part, brass):
    """The coat above the belt, closed in front with clasps."""
    columns, rows = 420, 96
    turn = np.pi / 2 + .012 + (np.arange(columns) + .5) / columns * (TAU - .024)
    belt = S.waist(turn, 0)[:, 2]
    p = []
    for i in range(rows):
        t = i / (rows - 1)
        z = 1.450 * (1 - t) + (belt - .020) * t
        above = z - belt
        off = .0135 + .013 * np.exp(-((above - .052) / .030) ** 2) + .003 * np.clip(above / .3, 0, 1)
        p.append(around(S.trunk, S.WAIST * t + at(0, -.012) * (1 - t), z, turn, off))
    p = smooth(np.array(p), False, 2)
    t = np.linspace(0, 1, rows)[:, None]
    side = np.abs(np.cos(turn))[None] ** 2  # It is creased most at the sides, above the belt.
    p = rumple(p, False, .060, .070, .0065, (.25 + .75 * side) * np.exp(-((t - .84) / .16) ** 2), lean=.5, seed=9)
    p = rumple(p, False, .22, .080, .0040, 1 - t * .5, lean=1.2, seed=3)
    p = smooth(p, False, 3)
    out = outward(smooth(p, False, 6), False, at(.01, -.012, 1.2))
    x, y = lengths(p)
    slit = np.minimum(x, x[:, -1:] - x)
    p = quilt(p, out, 25, .0080, ramp(slit, .026, .034), False) + out * (.0024 * (1 - ramp(slit, .023, .027)))[..., None]
    sheet(part, p, outward(p, False, at(.01, -.012, 1.2)), .0050, False, np.stack([x.mean(0)[None].repeat(rows, 0), y, slit * 2.1], -1), back=False)
    for i in (46, 60, 74):
        a, b = p[i, 5], p[i, -6]
        c, n = (a + b) / 2, unit(out[i, 3] + out[i, -4])
        way = unit(a - b)
        for e in (-1, 1):
            q = c + way * e * .0170 + n * .0044
            brass.tube([q + way * -e * .014, q, q + way * e * .006], [.0024, .0030, .0052], sides=12, step=.002, ridge=0, wide=((0, 0, 1), 1.0))
            dome(brass, q + way * e * .007, n, .0062, .55, 14)
        brass.tube([c + way * .008 + n * .0060, c + n * .0082, c - way * .008 + n * .0060], [.0044, .0050, .0044], sides=12, step=.002, ridge=0)
    say("coat")


def neck(p):
    return rod(p, (.004, -.030, 1.43), (.011, -.012, 1.60), .060, .0545)


def collar(part, edge):
    """It stands round the neck, inside the mail."""
    turn = np.linspace(np.pi / 2 + .03, np.pi / 2 + TAU - .03, 150)
    middle = at(.008, -.020)
    rows = []
    for z, off in ((1.470, .010), (1.505, .013), (1.540, .015), (1.566, .017), (1.576, .0185), (1.580, .0220), (1.574, .0255), (1.560, .0262), (1.520, .0255), (1.480, .0240)):
        lean = .030 * np.clip(np.sin(turn), 0, 1)
        rows.append(around(neck, middle, z - lean, turn, off + .004 * np.clip(np.sin(turn), 0, 1)))
    p = finer(np.array(rows), False, 2)
    p = p + (noise(p, 40)[..., None] - .5) * .003
    out = outward(p, False, at(.008, -.020, 1.53))
    sheet(part, p, out, .0030)
    i = int(np.argmax(p[:, 75, 2]))
    ribbon(edge, p[i] + at(0, 0, .0012), at(0, 0, 1), .0110, .0044)


# --- Mail --------------------------------------------------------------------

ACROSS, DOWN = .0108, .0052  # How far apart the rings are.


def rings(part, p, out, closed=True, keep=None, brass=None, ring=10, wire=3):
    """Real rings on a grid of points, each through four others. `keep` and `brass` say for
    rows from the top and turns round it which there are, and which are of brass."""
    x, y = lengths(p)
    down = y.mean(1)
    girth = x[:, -1] + (np.linalg.norm(p[:, 0] - p[:, -1], axis=1) if closed else 0)
    columns = p.shape[1]
    count, places = 0, []
    for j, far in enumerate(np.arange(DOWN / 2, down[-1], DOWN)):
        v = np.interp(far, down, np.arange(len(down)))
        want = np.interp(v, np.arange(len(girth)), girth) / ACROSS
        if not count or abs(want / count - 1) > .07:
            count = int(round(want))
        u = (np.arange(count) + .5 * (j % 2)) / count
        places.append(np.stack([np.full(count, v), u * (columns if closed else columns - 1), np.full(count, 1 - 2 * (j % 2)), np.full(count, far), u], -1))
    at_ = np.concatenate(places)
    v, u, way, far, turn = at_.T
    if keep is not None:
        ok = keep(far, turn)
        v, u, way, far, turn = (a[ok] for a in (v, u, way, far, turn))

    def read(m):
        i, j = np.clip(np.floor(v).astype(int), 0, len(m) - 2), np.floor(u).astype(int)
        f, g = (v - i)[:, None], (u - j)[:, None]
        a, b = j % columns, (j + 1) % columns if closed else np.minimum(j + 1, columns - 1)
        return (m[i, a] * (1 - g) + m[i, b] * g) * (1 - f) + (m[i + 1, a] * (1 - g) + m[i + 1, b] * g) * f

    c, n = read(p), unit(read(out))
    side = np.roll(p, -1, 1) - np.roll(p, 1, 1) if closed else np.gradient(p, axis=1)
    t = read(unit(side))
    t = unit(t - n * (t * n).sum(1, keepdims=True))
    d = np.cross(n, t)
    wild = np.random.default_rng(5)
    a = way * .50 + wild.normal(size=len(c)) * .09
    b = wild.normal(size=len(c)) * .10
    e1 = unit(t + n * b[:, None])
    e2 = unit(d * np.cos(a)[:, None] + n * np.sin(a)[:, None])
    e3 = np.cross(e1, e2)
    big, thin = .0050, .00100
    th, ph = np.linspace(0, TAU, ring, False), np.linspace(0, TAU, wire, False) + .4
    circle = e1[:, None] * np.cos(th)[None, :, None] + e2[:, None] * np.sin(th)[None, :, None]
    q = c[:, None, None] + circle[:, :, None] * (big + thin * np.cos(ph))[None, None, :, None] + e3[:, None, None] * (thin * np.sin(ph))[None, None, :, None]
    i, j = np.arange(ring)[:, None], np.arange(wire)[None]
    f = np.stack([i * wire + j, (i + 1) % ring * wire + j, (i + 1) % ring * wire + (j + 1) % wire, i * wire + (j + 1) % wire], -1).reshape(-1, 4)
    gold = np.zeros(len(c), bool) if brass is None else brass[1](far, turn)
    for to, which in ((part, ~gold), (brass and brass[0], gold)):
        if which.any():
            m = which.sum()
            many = (np.arange(m)[:, None, None] * ring * wire + f).reshape(-1, 4)
            tone = np.repeat(wild.random(m), ring * wire)
            to.add(q[which].reshape(-1, 3), many, np.zeros((m * ring * wire, 3)), tone)


def mail(base, links, brass, solid):
    """Short sleeves, and a mantle on the shoulders that covers where they start. The parts of
    the mantle are at 0, and those of the sleeves at 1 and -1."""
    for s in S.SIDES:
        a, b = S.SHOULDER[s], S.ELBOW[s]
        start, rest = tube_of([a + at(-s * .03, 0, .010), a * .72 + b * .28, a * .30 + b * .70], [.080, .086, .088, .092], 88, .0075, 1.0, 1.0)
        held = np.zeros(start.shape[:2])
        held[:4] = 1
        p = finer(smooth(crumple(start, rest, solid, .024, held, steps=130, rounds=16, stiff=.05, weight=12., grip=.6), True, 3))
        out = outward(p, True, p.mean(1, keepdims=True))
        sheet(base[s], p[::2, ::2], out[::2, ::2], .0012, True, back=False)
        end = lengths(p)[1].mean(1)[-1]
        rings(links[s], p + out * .0030, out, brass=(brass[s], lambda far, _: far > end - .0165))
    # The mantle.
    long, columns, rows = .275, 150, 50
    turn = (np.arange(columns) + .5) / columns * TAU
    t = np.linspace(0, 1, rows)[:, None]
    c = np.stack([.006 + 0 * t, -.014 + .012 * t, 1.548 - .55 * long * t], -1)
    r = .073 + .80 * long * t
    start = c + np.stack(np.broadcast_arrays(np.cos(turn)[None] * r * 1.10, np.sin(turn)[None] * r * .98, -(.034 * np.sin(turn)[None]) * (1 - t)), -1)
    r = .073 + .70 * long * t
    rest = np.stack(np.broadcast_arrays(np.cos(turn)[None] * r, np.sin(turn)[None] * r, -long * t), -1) * [1, 1, .72]
    held = np.zeros((rows, columns))
    held[:2] = 1
    p = drape(start, rest, held, solid, .025 + .005 * t, steps=240, rounds=18, stiff=.04, weight=12., grip=.25)
    p = finer(smooth(p, True, 2))
    q = outside(p, solid, .026, 2)
    p = smooth(q, True, 2)
    near = 1 - ramp(lengths(p)[1], .010, .060)  # It closes round the collar.
    for _ in range(3):
        p = p + slope(neck, p) * ((.0335 - neck(p)) * near)[..., None]
    p = smooth(p, True, 2)
    out = outward(p, True, at(0, -.02, 1.38))
    # Its edge goes in waves.
    waves = 22
    end = lengths(p)[1].mean(1)[-1]
    lowest = lambda turn: end - .0230 * (.5 - .5 * np.cos(turn * waves * TAU)) ** .8
    far = lengths(p)[1].mean(1)[:, None]
    sheet(base[0], p, out, .0012, True, back=False, missing=far > lowest(np.arange(columns * 2) / (columns * 2))[None] - .003)
    rings(links[0], p + out * .0030, out, keep=lambda far, turn: far < lowest(turn), brass=(brass[0], lambda far, turn: far > lowest(turn) - .0125))
    say("mail")


def solid_body():
    return Solid(dressed, (-.56, -.36, .30), (.52, .40, 1.62), .008)
