"""What they wear: a linen coat, scales over it, bracers, and a waxed cape against the spray.
The cloth is simulated. The way it is made started from the Bridgeward's `coat.py`."""

import numpy as np

import leafshield
import stance as S
from cloth import Drum, Solid, drape, finer, outside, rumple, smooth, soft_folds
from kit import TAU, carve, noise, rod, say, settle, slope, smax, unit
from scales import scales
from shapes import around, dome, lengths, outward, ramp, sew, sheet, tube_of
from stance import at


def crumple(start, rest, solid, off, held, **how):
    wild = np.random.default_rng(3)
    start = start + (noise(start, 24)[..., None] - .5) * .006 + wild.normal(size=start.shape) * .0004
    return drape(start, rest, held, solid, off, **how)


def dressed(p):
    import waders
    d = S.body(p)
    for s in S.SIDES:
        d = np.minimum(d, S.forearm(p, s))
    for s, foot in S.FEET.items():
        near = (p[..., 2] < .50) & (np.linalg.norm(p[..., :2] - foot.origin[:2], axis=-1) < .30)
        if near.any():
            d[near] = np.minimum(d[near], np.maximum(waders.shaft(foot.local(p[near]), foot), p[near][..., 2] - .47) - .004)
    return d


def solid_body():
    return Solid(dressed, (-.62, -.36, .30), (.62, .46, 1.62), .008)


# --- Sleeves and bracers -------------------------------------------------------

def sleeves(parts, solid):
    """Wide linen, tucked into the bracers."""
    for s, part in parts.items():
        shoulder, elbow, wrist = S.SHOULDER[s], S.ELBOW[s], S.WRIST[s]
        end = elbow + S.FORE[s] * S.LOWER * .47
        start, rest = tube_of([shoulder + at(-s * .020, 0, .004), shoulder * .5 + elbow * .5, elbow + unit(elbow - (shoulder + wrist) / 2) * .006, elbow * .45 + end * .55, end],
                              [.070, .074, .076, .075, .072, .064, .046], 112, .0070, 1.10, 1.05)
        held = np.zeros(start.shape[:2])
        held[:4], held[-3:] = 1, 1
        p = finer(smooth(crumple(start, rest, solid, .008, held, steps=170, rounds=18, stiff=.22, weight=4.5, grip=.8), True, 4))
        t = np.linspace(0, 1, len(p))[:, None]
        inside = unit((shoulder + wrist) / 2 - elbow)
        inner = np.clip((unit(p - p.mean(1, keepdims=True)) @ inside) * .8 + .4, .04, 1)
        p = soft_folds(p, .0080, inner ** 1.3 * np.exp(-((t - .66) / .16) ** 2), pitch=.034, bow=(1.0, -.7), wander=.7, seed=5 + s)
        p = soft_folds(p, .0062, ramp(t, .45, .9), pitch=.044, bow=(1.7, 1.0), wander=1.2, seed=12 + s)
        p = rumple(p, True, .11, .040, .0042, .4 + .6 * t, lean=3. * s, seed=2 + s)
        p = smooth(p, True, 1)
        if s == -1:
            p = leafshield.keep_behind(p, .006)
        sheet(part, p, outward(p, True, p.mean(1, keepdims=True)), .0024, True, back=False)
    say("sleeves")


def bracers(leathers, laces, brass):
    """Stiff leather from the wrist to below the elbow, laced along the inside, with a reed on its back."""
    for s in S.SIDES:
        a, way = S.ELBOW[s], S.FORE[s]
        back = S.HANDS[s].frame[1]
        back = unit(back - way * (back @ way))
        side = np.cross(way, back)

        def place(p):
            q = p - a
            return (q @ way) / S.LOWER, np.arctan2(q @ side, q @ back)

        def shell(p):
            t, turn = place(p)
            d = S.forearm(p, s) - .0085 - .0070 * (1 - ramp(t, .34, .55)) - .0030 * ramp(t, .84, .93)
            d = d + (noise(p, 34) - .5) * .0030
            stem = np.abs(turn - .02 - .10 * np.sin(t * 6)) * .04
            for low, lean in ((.42, .22), (.50, -.22), (.58, .20), (.66, -.17)):  # A reed, pressed into it.
                stem = np.minimum(stem, np.maximum(np.abs(turn - lean * np.clip((t - low) / .16, 0, 1) ** .8 * 2.4) * .04, np.maximum(low - t, t - low - .20) * .26))
            return d + .0011 * np.exp(-(stem / .0014) ** 2) * ramp(t, .38, .41) * (1 - ramp(t, .87, .89))

        def edge(p):
            t, turn = place(p)
            ends = np.maximum(.345 + .035 * np.cos(turn) - t, t - .905 + .030 * np.cos(turn)) * S.LOWER
            return smax(ends, (np.abs(turn) - 2.80 - .10 * np.sin(t * 9)) * .042, .006)

        middle = a + way * S.LOWER * .62
        carve(middle - .13, middle + .13, .0019, lambda p: smax(np.abs(shell(p)) - .0018, edge(p), .0014), leathers[s])
        plain = lambda p: S.forearm(p, s) - .0085 - .0070 * (1 - ramp(place(p)[0], .34, .55)) - .0030 * ramp(place(p)[0], .84, .93)
        spot = lambda t, turn: settle(plain, a + way * S.LOWER * t + (back * np.cos(turn) + side * np.sin(turn)) * .05, .0030, 8)
        steps = np.linspace(.42, .84, 7)
        for i, t in enumerate(steps):
            left, right = spot(t, 2.62), spot(t, -2.62)
            for q in (left, right):
                dome(brass[s], q - slope(plain, q[None])[0] * .0008, slope(plain, q[None])[0], .0036, .5, 12)
            if i + 1 < len(steps):
                for q, turn in ((left, -2.62), (right, 2.62)):
                    r = spot(steps[i + 1], turn)
                    m = settle(plain, (q + r) / 2, .0045 + .002 * (turn > 0), 6)
                    laces[s].tube([q, m, r], [.0014, .0016, .0014], sides=6, step=.003, ridge=.2)
    say("bracers")


# --- The coat --------------------------------------------------------------------

LONG, BAND, SPLIT = .440, .058, -.42


def even(p, wide, times):
    """Takes the kinks out of the two side edges of a piece of cloth."""
    i = np.arange(p.shape[1])
    near = np.clip(1 - np.minimum(i, i[::-1]) / wide, 0, 1)[None, :, None] * .5
    for _ in range(times):
        q = p.copy()
        q[1:-1] = (p[:-2] + p[2:]) / 2
        p = p * (1 - near) + q * near
    return p


def mend(patch, thread, p, out, top, low, left, right, off):
    """A piece of other cloth sewn over a hole."""
    q, n = p[top:low, left:right], out[top:low, left:right]
    q = q + n * off
    x, y = lengths(q)
    edge = np.minimum(np.minimum(x, x[:, -1:] - x), y[-1:] - y)
    sheet(patch, q, n, .0022, False, np.stack([x, y, np.minimum(edge, y)], -1))
    ring = lambda g: np.concatenate([g[2, 2:-2], g[2:-2, -3], g[-3, -3:1:-1], g[-3:1:-1, 2]])
    sew(thread, ring(q) + ring(n) * .0016, ring(n), .0110, .0011, 2.)


def skirts(part, legs, patch, thread):
    """Heavy linen that falls to the knee, open in front of the right thigh and behind the
    left. `flow` ends with how far it is to the edge. Gives back its points."""
    columns, rows = 240, 62
    turn = np.pi / 2 + SPLIT + (np.arange(columns) + .5) / columns * TAU
    top = S.waist(turn, .0080, .004)
    girth = np.linalg.norm(np.roll(top, -1, 0) - top, axis=1).sum()
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    t = np.linspace(0, 1, rows)[:, None]
    wave = (np.cos(turn * 10 + 2.4 * np.sin(turn * 2 + 1)) * .046 + np.cos(turn * 19 + 3 * np.sin(turn + 2)) * .012)[None] * t
    start = top + way * (.085 * t ** .75 + wave)[..., None] - at(0, 0, 1) * (LONG * .985 * t)[..., None]
    r = girth / TAU * (1 + 1.45 * t)
    rest = np.stack(np.broadcast_arrays(np.cos(turn)[None] * r, np.sin(turn)[None] * r, -LONG * t), -1)
    held = np.zeros((rows, columns))
    held[:2] = 1
    cone = top[None] + way[None] * (.034 * t ** .75)[..., None] - at(0, 0, 1) * (LONG * t * .97)[..., None]
    drum = Drum(np.concatenate([*legs, top - [0, 0, .01], finer(cone, True, 2).reshape(-1, 3)]), S.WAIST, .50, 1.10)
    start[2:] = outside(start[2:], drum, .010)
    cut = np.repeat(np.arange(rows) >= 14, columns)
    p = drape(start, rest, held, drum, .004, steps=250, rounds=20, stiff=.10, cut=cut, weight=9.)
    cloud = []
    for half in (p[:, :columns // 2], p[:, columns // 2:]):
        q = finer(smooth(half, False, 2), False, 1)
        t = np.linspace(0, 1, len(q))[:, None]
        q = rumple(q, False, .30, .060, .0050, np.clip(t * 5, 0, 1), lean=.2, seed=4)
        q = rumple(q, False, .09, .034, .0016, np.clip(t * 3, 0, 1), lean=.6, seed=14)
        q = even(outside(smooth(q, False, 1), drum, .004), 14, 60)
        x, y = lengths(q)
        slit = np.minimum(x, x[:, -1:] - x) + np.maximum(.105 - y, 0) * 3
        edge = np.minimum(y[-1:] - y, slit * 2.6)
        flow = np.stack([x.mean(0)[None].repeat(len(q), 0), y, edge], -1)
        out = outward(q, False, at(*S.WAIST, .8))
        sheet(part, q, out, .0052, False, flow)
        if not cloud:
            mend(patch, thread, q, out, 66, 88, 26, 54, .0034)
        cloud.append(q.reshape(-1, 3))
    say("skirts")
    return np.concatenate(cloud)


def coat_grid(cloud, columns=300):
    """Where the scales lie, from the neck to the hips, over the skirts."""
    turn = np.pi / 2 + np.arange(columns) / columns * TAU
    p = []
    belt = S.waist(turn, 0)[:, 2]
    for t in np.linspace(0, 1, 70):
        z = 1.458 * (1 - t) + (belt + .004) * t
        above = z - belt
        p.append(around(S.trunk, S.WAIST * t + at(0, -.012) * (1 - t), z, turn, .0130 + .010 * np.exp(-((above - .050) / .030) ** 2)))
    top = smooth(np.array(p), True, 3)
    way = np.stack([np.cos(turn), np.sin(turn), 0 * turn], -1)
    t = np.linspace(0, 1, 40)[1:, None]
    low = top[-1] + way * (.050 * t ** .8)[..., None] - at(0, 0, 1) * (.205 * t)[..., None]
    drum = Drum(cloud, S.WAIST, .50, 1.10)
    low = outside(low, drum, .010)
    low = outside(smooth(low, True, 24), drum, .006)
    return finer(smooth(np.concatenate([top, low]), True, 3), True)


def coat(ivory, steel, brass, base, cloud):
    p = coat_grid(cloud)
    out = unit(outward(smooth(p, True, 6), True, p.mean(1, keepdims=True)) * [1, 1, .4])
    sheet(base, p[::3, ::3], out[::3, ::3], .0016, True, back=False)
    n = scales(ivory, p, out, rows=slice(0, -1), others=[(steel, .022), (brass, .008)], first=.004)
    n += scales(brass, p, out, rows=slice(-1, None), first=.004)
    say(f"{n} scales on the coat")


def arms(ivory, steel, base, solid):
    """Short sleeves of scales."""
    for s in S.SIDES:
        a, b = S.SHOULDER[s], S.ELBOW[s]
        start, rest = tube_of([a + at(-s * .03, 0, .010), a * .72 + b * .28, a * .36 + b * .64], [.082, .088, .088, .090], 96, .0075, 1.0, 1.0)
        held = np.zeros(start.shape[:2])
        held[:4] = 1
        p = finer(smooth(crumple(start, rest, solid, .019, held, steps=110, rounds=14, stiff=.2, weight=8., grip=.6), True, 4))
        out = outward(p, True, p.mean(1, keepdims=True))
        sheet(base[s], p[::2, ::2], out[::2, ::2], .0012, True, back=False)
        scales(ivory[s], p, out, wide=.039, step=.036, long=.071, lift=.0062, others=[(steel[s], .03)], seed=11 + s)


def mantle(ivory, steel, base, solid):
    """Scales on the shoulders. They cover where the sleeves start."""
    long, columns, rows = .215, 150, 44
    turn = (np.arange(columns) + .5) / columns * TAU
    t = np.linspace(0, 1, rows)[:, None]
    c = np.stack([-.006 + 0 * t, -.014 + .012 * t, 1.548 - .55 * long * t], -1)
    r = .070 + .80 * long * t
    start = c + np.stack(np.broadcast_arrays(np.cos(turn)[None] * r * 1.10, np.sin(turn)[None] * r * .98, -(.034 * np.sin(turn)[None]) * (1 - t)), -1)
    r = .070 + .72 * long * t
    rest = np.stack(np.broadcast_arrays(np.cos(turn)[None] * r, np.sin(turn)[None] * r, -long * t), -1) * [1, 1, .72]
    held = np.zeros((rows, columns))
    held[:2] = 1
    p = drape(start, rest, held, solid, .019 + .004 * t, steps=200, rounds=16, stiff=.10, weight=12., grip=.25)
    p = smooth(outside(finer(smooth(p, True, 3)), solid, .020, 2), True, 9)
    near = 1 - ramp(lengths(p)[1], .010, .060)
    for _ in range(3):
        p = p + slope(neck, p) * ((.0300 - neck(p)) * near)[..., None]
    p = smooth(p, True, 3)
    out = outward(smooth(p, True, 4), True, at(0, -.02, 1.38))
    sheet(base, p[::2, ::2], out[::2, ::2], .0012, True, back=False)
    scales(ivory, p, out, wide=.041, step=.037, long=.073, lift=.0058, arch=.0044, first=.004, seed=21, others=[(steel, .03)])
    say("mantle")


def neck(p):
    return rod(p, (-.004, -.030, 1.43), (-.011, -.012, 1.60), .060, .0545)


def collar(part, cord):
    """A quilted collar that stands round the neck and is laced in front."""
    turn = np.linspace(np.pi / 2 + .05, np.pi / 2 + TAU - .05, 170)
    middle = at(-.008, -.020)
    rows = []
    for z, off in ((1.465, .0090), (1.500, .0110), (1.535, .0125), (1.560, .0140), (1.572, .0160), (1.577, .0200), (1.571, .0245), (1.558, .0275), (1.535, .0290), (1.516, .0290)):
        front = np.clip(np.sin(turn), 0, 1)
        rows.append(around(neck, middle, z - .036 * front, turn, off + (.013 if off > .0265 else .004) * front))
    p = finer(np.array(rows), False, 1)
    p = p + (noise(p, 40)[..., None] - .5) * .003
    out = outward(p, False, at(-.008, -.020, 1.53))
    x = lengths(p)[0]
    ridge = np.abs(np.sin(x / .0165 * np.pi)) ** .5
    outer = ramp(np.arange(len(p)) / len(p), .55, .70)[:, None]
    sheet(part, p + out * ((ridge - .5) * .0034 * outer)[..., None], out, .0030)
    for i in (13, 15):
        a, b = p[i, 2], p[i, -3]
        n = unit(out[i, 2] + out[i, -3])
        cord.tube([a - n * .002, a + n * .0045, (a + b) / 2 + n * .0070, b + n * .0045, b - n * .002], [.0020, .0022, .0022, .0022, .0020], sides=8, step=.002, ridge=.25)


# --- The cape ----------------------------------------------------------------------

def cape(part, cowl, brass, cord, patch, thread, solid):
    """Waxed cloth to the small of the back, pinned below both collar bones, so that the chest
    and the arms stay free."""
    columns, rows = 210, 64
    turn = np.radians(np.linspace(-128, 128, columns))  # From behind: to their right above 0.
    t = np.linspace(0, 1, rows)[:, None]
    long = np.interp(np.abs(np.degrees(turn)), [0, 50, 95, 128], [.560, .500, .400, .335])[None]
    way = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], -1)
    front = np.clip(-np.cos(turn), 0, 1)
    top = at(-.007, -.016, 1.545) + way * [.079, .083, 0] - at(0, 0, 1) * (.055 * front)[:, None]
    far = t * long
    waves = (np.cos(turn * 13 + 2.2 * np.sin(turn * 2 + .6)) * .040 + np.cos(turn * 23 + 3 * np.sin(turn + 1)) * .010) * ramp(np.abs(turn), 2.25, 1.75) * ramp(t, .15, .9)
    start = top + way * (far * .80 + waves)[..., None] - at(0, 0, 1) * (far * (.52 + .25 * front))[..., None]
    f = .94
    r = .080 + f * far
    rest = np.stack(np.broadcast_arrays(np.sin(turn)[None] * r, -np.cos(turn)[None] * r, -far * np.sqrt(1 - f * f)), -1)
    held = np.zeros((rows, columns))
    held[:2] = 1
    pins = {}
    for s, column in ((1, columns - 1), (-1, 0)):  # The front edges lie on the chest as far as the pin.
        pin = at(s * .112, .075, 1.425 + .02 * s)
        for _ in range(12):
            pin = pin + at(0, 1, .2) * (.042 - S.trunk(pin[None])[0]) * .8
        n = int(round(np.linalg.norm(pin - top[column]) / (long[0, column] / (rows - 1)))) + 1
        for i in range(n):
            q = top[column] + (pin - top[column]) * i / (n - 1)
            q = settle(S.trunk, q[None], .040, 6)[0] if i > 2 else q
            for k in range(3):
                start[i, column - s * k] = q + at(s * .006 * k, 0, .002 * k)
                held[i, column - s * k] = 1
        pins[s] = pin
    start = np.where(held[..., None] > 0, start, outside(start, solid, .040, 2))
    p = drape(start, rest, held, solid, .042, closed=False, steps=280, rounds=18, stiff=.07, weight=9., grip=.30)
    p = finer(smooth(p, False, 1), False)
    for _ in range(220):  # Its weight pulls out what lies across it, and leaves the folds that go down.
        p[3:-1] = p[3:-1] * .4 + (p[2:-2] + p[4:]) * .3
    a, t = np.interp(np.linspace(0, 1, p.shape[1]), np.linspace(0, 1, columns), turn), np.linspace(0, 1, len(p))[:, None]
    deep = np.cos(a * 10.5 + 1.9 * np.sin(a * 1.7 + .5) + .35 * np.sin(t * 4)) + .45 * np.cos(a * 19 + 2.5 * np.sin(a * 2.3 + 2) - .5 * t)
    deep = (deep - .3 * np.abs(deep)) * .0125 * ramp(t, .12, 1.) ** .8 * ramp(np.abs(a), 2.1, 1.8)
    p = p + outward(smooth(p, False, 10), False, at(0, -.02, 1.30)) * deep[..., None]
    p = rumple(p, False, .50, .044, .0026, ramp(t, .15, .6), lean=.1, seed=6)
    p = rumple(p, False, .14, .024, .0007, .6, lean=.8, seed=16)  # Wax makes it crease.
    p = even(leafshield.keep_behind(outside(smooth(p, False, 1), solid, .041), .012), 12, 60)
    x, y = lengths(p)
    edge = np.minimum(np.minimum(x, x[:, -1:] - x), y[-1:] - y)
    flow = np.stack([x.mean(0)[None].repeat(len(p), 0), y, edge], -1)
    out = outward(smooth(p, False, 4), False, at(0, -.02, 1.30))
    sheet(part, p, out, .0034, False, flow)
    mend(patch, thread, p, out, 82, 109, 246, 288, .0024)
    # A rolled collar.
    turn = np.radians(np.linspace(-124, 124, 180))
    way = np.stack([np.sin(turn), -np.cos(turn), 0 * turn], -1)
    front = np.clip(-np.cos(turn), 0, 1)
    rows = []
    for z, r in ((1.528, .092), (1.548, .0895), (1.566, .0905), (1.577, .0945), (1.580, .1000), (1.574, .1060), (1.560, .1105), (1.543, .1140), (1.531, .1165), (1.526, .1150)):
        rows.append(at(-.007, -.016, z) + way * [r * .97, r, 0] - at(0, 0, 1) * (.058 * front)[:, None])
    rows = np.array(rows)
    thin = .30 + .70 * ramp(np.abs(turn), np.radians(124), np.radians(104))  # Its ends are sewn shut.
    rows = rows.mean(0) + (rows - rows.mean(0)) * thin[None, :, None]
    q = finer(rows, False, 1)
    q = q + outward(q, False, at(-.007, -.016, 1.54)) * ((noise(q * [1, 1, 2.], 26) - .5) * .010)[..., None]
    x, y = lengths(q)
    edge = np.minimum(np.minimum(x, x[:, -1:] - x), y[-1:] - y)
    sheet(cowl, q, outward(q, False, at(-.007, -.016, 1.545)), .0040, False, np.stack([x, y, edge + .02], -1))
    # Two pins shaped like the leaf of a water lily, and a cord between them.
    for s, pin in pins.items():
        n = slope(S.trunk, pin[None])[0]
        lily(brass, pin + n * .004, n, .0215, s)
    a, b = (pins[s] + slope(S.trunk, pins[s][None])[0] * .009 for s in (1, -1))
    for sag, twist_ in ((.030, 0.), (.047, .004)):
        u = np.linspace(0, 1, 40)[:, None]
        line = a * (1 - u) + b * u + at(0, 0, -1) * sag * 4 * u * (1 - u)
        for _ in range(20):
            line = line + at(0, 1, 0) * np.maximum(.047 + twist_ - S.trunk(line), 0)[:, None] * .7
        cord.tube(line, [.0034, .0034], sides=9, step=.003, ridge=.3)
    say("cape")


def lily(brass, c, n, r, s=1):
    """A round leaf with a notch and veins."""
    n = unit(n)
    u = unit(np.cross([0, 0, 1.], n))
    v = np.cross(n, u)

    def solid(p):
        q = p - c
        x, y, z = q @ u * s, q @ v, q @ n
        a, far = np.arctan2(y, x), np.hypot(x, y)
        d = far - r * (1 - .035 * np.cos(a * 9))
        d = np.maximum(d, .0040 - np.abs(((a - .9 + np.pi) % TAU - np.pi)) * far * 1.4)
        top = .0022 + .0010 * np.abs(np.cos(a * 4.5)) ** 8 * np.clip(far / r * 3, 0, 1) + .10 * far * (far / r)
        return smax(d, np.abs(z - top + .0012) - .0016, .001)

    carve(c - r * 1.4, c + r * 1.4, .0008, solid, brass)
    dome(brass, c + n * .002, n, .0048, .8, 14)
