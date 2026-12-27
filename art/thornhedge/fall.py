"""Lets a body fall, as stiff pieces that are tied together. After the Mossbound's, whose bones come apart: a Thornhedge
stays in one piece, and drops its stake.

Balls stand for each piece when it hits the ground or another.
"""

import numpy as np

from bones import FPS, ease


def go(m, p):
    return m[:3, :3] @ p + m[:3, 3]


def moved(turn, to):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, to
    return m


def tilted(w):
    """Small turns, as matrices."""
    m = np.zeros((len(w), 3, 3))
    m[:, 0, 1], m[:, 0, 2], m[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
    m -= m.transpose(0, 2, 1)
    return np.eye(3) + m + m @ m / 2


def off(a, b):
    """About how far each has to turn to get from b to a, in the world."""
    m = a @ b.transpose(0, 2, 1)
    return np.stack([m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], 1) / 2


def fall(before, start, step, count, balls, masses, ties, lets_go, stays, limp, calm, stiff=.12, lies={}, push={}, rate=3600):
    """Lets the pieces fall from a pose, as fast as they moved since the one `step` seconds before, and gives a pose for
    each of `count` frames. `ties` has pairs of pieces, and where they meet, seen from the second. The first of them says
    what a piece hangs from. `lets_go` has when a pair comes loose, if it does.

    Up to `stays` it is held where it was. From then on it is kept in its pose ever less, until `limp`, though never less
    than `stiff`. From `calm` on it comes to rest. `lies` has which way of a piece ends up, how strongly, and from when
    on. `push` has a speed and a spin that pieces get as they are let go."""
    names, n = list(balls), len(balls)
    number = {name: i for i, name in enumerate(names)}
    some = [np.array(balls[name], float) for name in names]
    middle = np.array([b[:, :3].mean(0) for b in some])
    mass = np.array([masses[name] for name in names], float)
    inert = mass * np.array([(((b[:, :3] - c) ** 2).sum(1) + b[:, 3] ** 2).mean() for b, c in zip(some, middle)])
    body = np.repeat(np.arange(n), [len(b) for b in some])
    spots, sizes = np.vstack([b[:, :3] - c for b, c in zip(some, middle)]), np.concatenate([b[:, 3] for b in some])
    heavy = mass[body] / np.array([len(b) for b in some])[body]
    turn = np.array([start[name][:3, :3] for name in names])
    place = np.array([go(start[name], c) for name, c in zip(names, middle)])
    speed = (place - np.array([go(before[name], c) for name, c in zip(names, middle)])) / step
    spin = off(turn, np.array([before[name][:3, :3] for name in names])) / step
    was, stood, sway, reel = place.copy(), turn.copy(), speed.copy(), spin.copy()
    rises, wants = np.array([number[name] for name in lies], int), np.array([np.array(way, float) / np.linalg.norm(way) for way, _, _ in lies.values()]).reshape(-1, 3)
    strong, since = np.array([(much, begins) for _, much, begins in lies.values()], float).reshape(-1, 2).T
    child, parent = (np.array([number[pair[i]] for pair in ties]) for i in (0, 1))
    hook_b = np.array([spot for _, _, spot in ties]) - middle[parent]
    # The other end of the tie, wherever it is as they start.
    hook_a = np.array([start[c][:3, :3].T @ (go(start[p], np.array(spot, float)) - start[c][:3, 3]) for c, p, spot in ties]) - middle[child]
    held = turn[parent].transpose(0, 2, 1) @ turn[child]
    loose = np.array([lets_go.get((c, p), 1e9) for c, p, _ in ties])
    light, lighter = np.minimum(mass[child], mass[parent]), np.minimum(inert[child], inert[parent])
    near = {pair for c, p in zip(child, parent) for pair in ((c, p), (p, c))}
    # Next to each other, or both next to the same one: their balls touch as they stand.
    beside = near | {(a, c) for a, b in near for b_, c in near if b == b_}
    first, second = np.nonzero(np.array([[a < b and (a, b) not in beside for b in body] for a in body]))
    reach = .7 * (sizes[first] + sizes[second])  # They give way to each other more than the ground does.
    made, end = [], (count - 1) / FPS
    for i in range(round(end * rate) + 1):
        t = i / rate
        dt = (1 - .98 * ease((t - end + .30) / .28)) / rate  # Its time runs out, so that it ends still.
        for name, (v_, w_) in push.items():
            if t <= stays < t + 1 / rate:
                speed[number[name]] += v_
                spin[number[name]] += w_
        if i % (rate // FPS) == 0:
            made.append({name: moved(turn[k], place[k] - turn[k] @ middle[k]) for k, name in enumerate(names)})
        force, twist = mass[:, None] * [0, 0, -9.8], np.zeros((n, 3))
        arm = np.einsum("nij,nj->ni", turn[body], spots)
        p, v = place[body] + arm, speed[body] + np.cross(spin[body], arm)
        # The ground holds up, and drags.
        deep = np.maximum(sizes - p[:, 2], 0)
        up = np.where(deep > 0, np.maximum(heavy * (60000 * deep - 300 * v[:, 2]), 0), 0)
        along = v * [1, 1, 0]
        pushed = -along * np.minimum(.85 * up / np.maximum(np.linalg.norm(along, axis=1), 1e-6), heavy * 200)[:, None]
        pushed[:, 2] += up
        # So do other pieces.
        gap = p[first] - p[second]
        far = np.linalg.norm(gap, axis=1)
        hit = np.flatnonzero(far < reach)
        if len(hit):
            a, b, way = first[hit], second[hit], gap[hit] / np.maximum(far[hit], 1e-6)[:, None]
            f = way * (np.minimum(heavy[a], heavy[b]) * np.maximum(2500 * (reach[hit] - far[hit]) - 40 * ((v[a] - v[b]) * way).sum(1), 0))[:, None]
            np.add.at(pushed, a, f), np.add.at(pushed, b, -f)
        np.add.at(force, body, pushed), np.add.at(twist, body, np.cross(arm, pushed))
        # What ties them together, until it lets go.
        a, b = np.einsum("nij,nj->ni", turn[child], hook_a), np.einsum("nij,nj->ni", turn[parent], hook_b)
        tie = np.clip((loose - t) / .08, 0, 1)
        pull = (20000 * (place[parent] + b - place[child] - a)
                - 140 * (speed[child] + np.cross(spin[child], a) - speed[parent] - np.cross(spin[parent], b))) * (tie * light)[:, None]
        np.add.at(force, child, pull), np.add.at(force, parent, -pull)
        np.add.at(twist, child, np.cross(a, pull)), np.add.at(twist, parent, np.cross(b, -pull))
        keep = np.clip((stays - t) / .05, 0, 1)
        fades = np.exp(-5 * t) * dt
        was, stood = was + sway * fades, tilted(reel * fades) @ stood
        force += (500 * (was - place) - 30 * speed) * mass[:, None] * keep
        twist += (500 * off(stood, turn) - 25 * spin) * inert[:, None] * keep
        up = np.einsum("nij,nj->ni", turn[rises], wants)
        lift = (strong * ease((t - since) / .3))[:, None]
        twist[rises] += (np.cross(up, [0, 0, 1]) * lift - spin[rises] * lift * .07) * inert[rises, None]
        firm = stiff + (1 - stiff) * np.clip((limp - t) / max(limp - stays, 1e-6), 0, 1) ** 2
        bend = -off(turn[child], turn[parent] @ held)
        bend = (bend * 420 * firm - (6 + 16 * firm) * (spin[child] - spin[parent])) * (lighter * tie)[:, None]
        np.add.at(twist, child, bend), np.add.at(twist, parent, -bend)
        slow = np.exp(-dt * (.3 + 45 * ease((t - calm) / .35)))
        speed = (speed + force / mass[:, None] * dt) * slow
        spin = (spin + twist / inert[:, None] * dt) * slow * np.exp(-dt * 1.2)
        place = place + speed * dt
        turn = tilted(spin * dt) @ turn
        if i % 16 == 0:
            x = turn[:, :, 0] / np.linalg.norm(turn[:, :, 0], axis=1, keepdims=True)
            y = turn[:, :, 1] - x * (x * turn[:, :, 1]).sum(1, keepdims=True)
            y /= np.linalg.norm(y, axis=1, keepdims=True)
            turn = np.stack([x, y, np.cross(x, y)], 2)
    return made
