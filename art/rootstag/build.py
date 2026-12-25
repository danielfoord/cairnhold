"""Builds the high-detail Rootstag and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend

Metres. The stag looks along +Y, which glTF export turns into Bevy's forward, -Z.
Everything here is generated: no outside assets.
"""

import sys

import bpy
import numpy as np
import openvdb

rng = np.random.default_rng(7)
TAU = 2 * np.pi
HEART = np.array([0.0, 0.04, 1.36])
SKULL_AT = np.array([0.0, 1.36, 2.03])
SKULL_SIZE = 1.30
SKULL_PITCH = np.radians(-38)


# --- Small maths -----------------------------------------------------------

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def spline(points, n):
    """A smooth curve through the points, sampled at n even steps. Any columns."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        a, b, c, d = p[i - 1 : i + 3]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2
                          + (3 * b - a - 3 * c + d) * t**3))
    out = np.vstack([*out, p[-2:-1]])
    k = min(3, out.shape[1])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(out[:, :k], axis=0), axis=1))]
    at = np.linspace(0, s[-1], n)
    return np.stack([np.interp(at, s, out[:, j]) for j in range(out.shape[1])], 1)


_lattice = rng.random((32, 32, 32))


def noise(p, scale):
    """Smooth 3D noise from 0 to 1."""
    p = np.asarray(p) * scale + 100.0
    i = np.floor(p).astype(int)
    f = p - i
    f = f * f * (3 - 2 * f)
    total = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (np.where(dx, f[..., 0], 1 - f[..., 0])
                     * np.where(dy, f[..., 1], 1 - f[..., 1])
                     * np.where(dz, f[..., 2], 1 - f[..., 2]))
                total = total + w * _lattice[(i[..., 0] + dx) % 32, (i[..., 1] + dy) % 32,
                                             (i[..., 2] + dz) % 32]
    return total


# --- Mesh parts ------------------------------------------------------------

class Part:
    """One object with one material. `flow` follows the grain; `k` is up to the material."""

    def __init__(self, name):
        self.name = name
        self.v, self.f, self.flow, self.k, self.n = [], [], [], [], []
        self.count = 0
        self.tubes = 0

    def add(self, v, f, flow, k, n=None):
        self.v.append(v)
        self.f.append(np.asarray(f) + self.count)
        self.flow.append(flow)
        self.k.append(np.broadcast_to(k, len(v)))
        self.n.append(np.zeros_like(v) if n is None else n)
        self.count += len(v)

    def tube(self, points, radii, sides=14, step=0.011, ridge=0.26, wobble=0.0, wide=None,
             k=0.0, tip_k=None):
        """A swept strand. `wide=(axis, ratio)` flattens it so that it's wide along the axis."""
        points = np.asarray(points, float)
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        rings = max(6, int(length / step))
        c = spline(points, rings)
        u = np.linspace(0, 1, rings)
        radii = np.asarray(radii, float)
        r = np.interp(u, np.linspace(0, 1, len(radii)), radii)
        seed = rng.random(3) * 50
        if wobble:
            along = np.stack([u * length, 0 * u, 0 * u], 1)
            c = c + wobble * (np.stack([noise(along + seed + j * 9, 7) for j in range(3)], 1) - 0.5)
        t = unit(np.gradient(c, axis=0))
        if wide is not None:
            a = np.broadcast_to(np.asarray(wide[0], float), t.shape)
            a = unit(a - t * (a * t).sum(1, keepdims=True))
        else:
            a = np.zeros_like(t)
            first = np.eye(3)[np.argmin(np.abs(t[0]))]
            a[0] = unit(first - t[0] * first.dot(t[0]))
            for i in range(1, rings):
                a[i] = unit(a[i - 1] - t[i] * a[i - 1].dot(t[i]))
        b = np.cross(t, a)
        ang = np.linspace(0, TAU, sides, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        s = u * length
        # Ridges that drift around the strand, and knots.
        drift = 3.0 * noise(np.stack([s, 0 * s, 0 * s], 1) + seed, 4)
        lobes = rng.integers(3, 6)
        bump = np.abs(np.sin((ang[None] + drift[:, None]) * lobes / 2 + seed[0]))
        bump = 1 + ridge * (bump - 0.6)
        ring = np.stack(np.broadcast_arrays(ca[None], sa[None], s[:, None] * 5), -1)
        bump = bump * (1 + ridge * 1.6 * (noise(ring + seed, 1.6) - 0.5))
        rr = r[:, None] * bump
        flat = wide[1] if wide is not None else 1.0
        out = a[:, None] * ca[None, :, None] + b[:, None] * sa[None, :, None] / flat
        v = (c[:, None] + out * rr[..., None]).reshape(-1, 3)
        i = np.arange(rings - 1)[:, None] * sides
        j = np.arange(sides)[None]
        j2 = (j + 1) % sides
        f = np.stack([i + j, i + j2, i + sides + j2, i + sides + j], -1).reshape(-1, 4)
        # Close the ends.
        v = np.vstack([v, c[0] - t[0] * r[0] * 0.4, c[-1] + t[-1] * r[-1] * 0.6])
        n = rings * sides
        jj = np.arange(sides)
        j3 = (jj + 1) % sides
        last = (rings - 1) * sides
        cap = np.concatenate([
            np.stack([np.full(sides, n), j3, jj, jj], 1),
            np.stack([np.full(sides, n + 1), last + jj, last + j3, last + j3], 1)])
        flow = np.stack(np.broadcast_arrays(ca[None] * r[:, None], sa[None] * r[:, None],
                                            s[:, None]), -1).reshape(-1, 3)
        flow = np.vstack([flow, [0, 0, 0], [0, 0, length]]) + [self.tubes * 3.7 % 97, 0, 0]
        kk = np.repeat(k + u * ((tip_k if tip_k is not None else k) - k), sides)
        kk = np.r_[kk, k, tip_k if tip_k is not None else k]
        self.add(v, np.vstack([f, cap]), flow, kk,
                 np.vstack([unit(out.reshape(-1, 3)), -t[:1], t[-1:]]))
        self.tubes += 1
        return c

    def build(self, material):
        v, f = np.vstack(self.v), np.vstack(self.f)
        tri = f[:, 2] == f[:, 3]
        sizes = np.where(tri, 3, 4)
        keep = np.ones(f.shape, bool)
        keep[tri, 3] = False
        mesh = bpy.data.meshes.new(self.name)
        mesh.vertices.add(len(v))
        mesh.vertices.foreach_set("co", v.astype(np.float32).ravel())
        mesh.loops.add(int(sizes.sum()))
        mesh.loops.foreach_set("vertex_index", f[keep].astype(np.int32))
        mesh.polygons.add(len(f))
        mesh.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(sizes)[:-1]].astype(np.int32))
        mesh.attributes.new("flow", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", np.vstack(self.flow).astype(np.float32).ravel())
        mesh.attributes.new("k", "FLOAT", "POINT").data.foreach_set(
            "value", np.concatenate(self.k).astype(np.float32))
        mesh.update(calc_edges=True)
        mesh.validate()
        mesh.shade_smooth()
        ob = bpy.data.objects.new(self.name, mesh)
        ob.data.materials.append(material)
        bpy.context.scene.collection.objects.link(ob)
        print(f"{self.name}: {len(f):,} faces")
        return ob


root, bone, antler = Part("Roots"), Part("Bones"), Part("Antlers")
core, moss, lichen = Part("Core"), Part("Moss"), Part("Lichen")
iron, ember, fungus, hoof = Part("Iron"), Part("Ember"), Part("Fungus"), Part("Hooves")
bronze = Part("Bronze")


# --- Body ------------------------------------------------------------------

# Along the body: y, z, half width, half height, how far the back humps up.
SECTIONS = spline(np.array([
    (-1.02, 1.30, 0.06, 0.09, 1.0),
    (-0.92, 1.38, 0.17, 0.19, 1.0),
    (-0.70, 1.41, 0.245, 0.27, 1.0),
    (-0.45, 1.41, 0.235, 0.25, 1.0),
    (-0.15, 1.39, 0.225, 0.26, 1.0),
    (0.15, 1.38, 0.285, 0.34, 1.10),
    (0.40, 1.41, 0.335, 0.42, 1.30),
    (0.62, 1.48, 0.310, 0.42, 1.28),
    (0.82, 1.62, 0.245, 0.35, 1.12),
    (0.98, 1.79, 0.195, 0.27, 1.0),
    (1.10, 1.96, 0.155, 0.19, 1.0),
    (1.18, 2.10, 0.118, 0.13, 1.0),
]), 400)


def body(y_index, theta, scale=1.0):
    """A point on the body. `y_index` runs 0 (rump) to 1 (skull). `theta` 0 is the back."""
    at = np.clip(y_index, 0, 1) * (len(SECTIONS) - 1)
    s = np.stack([np.interp(at, np.arange(len(SECTIONS)), SECTIONS[:, j]) for j in range(5)], -1)
    d = np.gradient(SECTIONS[:, :2], axis=0)
    d = unit(np.stack([np.interp(at, np.arange(len(d)), d[:, j]) for j in range(2)], -1))
    up = np.where(np.cos(theta) > 0, s[..., 4], 1.0) * s[..., 3] * np.cos(theta) * scale
    return np.stack(np.broadcast_arrays(s[..., 2] * np.sin(theta) * scale,
                                        s[..., 0] - d[..., 1] * up,
                                        s[..., 1] + d[..., 0] * up), -1)


def at_y(y):
    """The body index where the body's middle is at y."""
    return np.interp(y, SECTIONS[:, 0], np.linspace(0, 1, len(SECTIONS)))


def body_strand(y0, y1, theta, twist, scale, radius, wander=0.35, part=root):
    i = np.linspace(at_y(y0), at_y(y1), 14)
    seed = rng.random(3) * 40
    line = np.stack([i * 9, 0 * i, 0 * i], 1)
    th = theta + twist * np.linspace(0, 1, 14) + wander * (noise(line + seed, 1) - 0.5) * 2
    sc = scale * (1 + 0.10 * (noise(line + seed + 11, 1.3) - 0.5))
    part.tube(body(i, th, sc), np.array([0.25, 0.8, 1, 1, 0.9, 0.75, 0.25]) * radius, wobble=0.02)


def pick(low, high):
    return rng.uniform(low, high)


for _ in range(58):  # Along the back, rump to neck.
    body_strand(pick(-1.0, -0.6), pick(0.5, 1.18), pick(-0.95, 0.95), pick(-0.3, 0.3),
                pick(0.86, 1.02), pick(0.014, 0.032))
for _ in range(150):  # Chest and neck, twisting like rope.
    body_strand(pick(0.27, 0.62), pick(0.85, 1.23), pick(0, TAU), pick(0.5, 1.7),
                pick(0.84, 1.04), pick(0.012, 0.034))
for _ in range(66):  # Haunches.
    body_strand(pick(-1.02, -0.88), pick(-0.52, -0.30), pick(0, TAU), pick(-0.5, 0.5),
                pick(0.86, 1.04), pick(0.013, 0.032))
for _ in range(12):  # Breastbone.
    body_strand(pick(-0.6, -0.4), pick(0.35, 0.6), np.pi + pick(-0.30, 0.30), 0,
                pick(0.88, 1.0), pick(0.011, 0.022))
for _ in range(9):  # Strays across the ribs.
    body_strand(pick(-0.6, -0.35), pick(0.3, 0.6), rng.choice([-1, 1]) * pick(1.1, 2.6),
                pick(-0.8, 0.8), pick(0.98, 1.05), pick(0.006, 0.012))

for low, high in [(-0.99, -0.42), (0.30, 1.22)]:  # Darkness behind the strands.
    i = np.linspace(at_y(low), at_y(high), 40)
    th = np.linspace(0, TAU, 40, endpoint=False)
    close = np.sin(np.linspace(0, np.pi, 40)) ** 0.35 * 0.86 + 0.01
    v = body(i[:, None], th[None], close[:, None]).reshape(-1, 3)
    a, b = np.arange(39)[:, None] * 40, np.arange(40)[None]
    f = np.stack([a + b, a + (b + 1) % 40, a + 40 + (b + 1) % 40, a + 40 + b], -1).reshape(-1, 4)
    core.add(v, f, v, 0)

# Ribs, wide along the body. Two have snapped.
for n, y in enumerate(np.linspace(-0.40, 0.34, 9)):
    for side in (-1, 1):
        end = 1.35 if (n, side) in [(3, 1), (6, -1)] else 2.75
        th = np.linspace(0.10, end, 9)
        i = at_y(y + 0.02 - 0.10 * np.sin(th))
        p = body(i, side * th, 0.965)
        bone.tube(p, [0.019, 0.020, 0.018, 0.016, 0.013 if end < 2 else 0.010], sides=16,
                  ridge=0.07, wide=((0, 1, 0), 1.9))
# Vertebrae, and the spines that rise from them.
for y in np.linspace(-0.93, 1.02, 25):
    p = body(at_y(y), 0.0, 0.97)
    size = 0.07 + 0.27 * np.exp(-((y - 0.42) / 0.27) ** 2) + pick(0, 0.03)
    lean = np.array([pick(-0.02, 0.02), -0.45, 1.0])
    bone.tube([p - [0, 0, 0.05], p + lean * size * 0.5, p + lean * size + [0, -size * 0.25, 0]],
              [0.034, 0.026, 0.017, 0.003], ridge=0.14, wide=((0, 1, 0), 1.5))


# --- Legs ------------------------------------------------------------------

def leg(chain, radii, side, count, joint=3):
    chain = np.array(chain, float) * [side, 1, 1]
    line = spline(np.c_[chain, radii], 60)
    # Bone from the elbow down.
    low = line[24:56]
    bone.tube(low[::3, :3], np.interp(np.linspace(0, 1, 9), [0, .12, .45, .62, .72, .9, 1],
                                      [.046, .040, .031, .038, .030, .031, .040]), ridge=0.10)
    knee = chain[joint]
    for _ in range(5):  # Knobs of the joint.
        d = unit(rng.normal(size=3)) * 0.022
        bone.tube([knee + d - [0, 0, .03], knee + d, knee + d + [0, 0, .03]], [.014, .037, .014],
                  ridge=0.05)
    for n in range(count):
        # Most strands belong to the muscle. Some reach down to the hoof.
        start = pick(0, 0.12)
        stop = pick(0.90, 0.99) if n % 3 == 0 else pick(0.42, 0.74)
        u = np.linspace(start, stop, 13)
        l = np.stack([np.interp(u * 59, np.arange(60), line[:, j]) for j in range(4)], 1)
        t = unit(np.gradient(l[:, :3], axis=0))
        a = unit(np.cross(t, [1.0, 0, 0]))
        b = np.cross(t, a)
        th = pick(0, TAU) + pick(0.8, 2.6) * rng.choice([-1, 1]) * np.linspace(0, 1, 13)
        r = l[:, 3] * pick(0.72, 1.02)
        p = l[:, :3] + (a * np.cos(th)[:, None] + b * np.sin(th)[:, None]) * r[:, None]
        thick = pick(0.011, 0.027) if stop < 0.8 else pick(0.007, 0.013)
        root.tube(p, np.array([0.3, 1, 1, 0.8, 0.55, 0.2]) * thick, wobble=0.018)
    # Dark inside of the thigh or shoulder.
    core.tube(line[4:32:4, :3], line[4:32:4, 3] * 0.74, sides=16, ridge=0)
    # A cloven hoof.
    pastern, ground = chain[-2], chain[-1]
    for toe in (-1, 1):
        x = np.array([toe, 0, 0])
        hoof.tube([pastern + x * .012, pastern + x * .022 + [0, .03, -.05],
                   ground + x * .037 + [0, .040, 0.05], ground + x * .039 + [0, .062, -.012]],
                  [.028, .040, .051, .060], sides=20, ridge=0.07, wide=((0, 1, 0), 1.45))
        back = pastern + x * .028 + [0, -.03, 0]
        hoof.tube([back, back + [toe * .008, -.022, -.03], back + [toe * .008, -.026, -.06]],
                  [.013, .013, .004], sides=10)


def front(side, shift):
    leg([(0.15, 0.46, 1.74), (0.290, 0.56, 1.36), (0.275, 0.38, 1.03),
         (0.245, 0.47 + shift * .6, 0.60), (0.240, 0.42 + shift, 0.18),
         (0.240, 0.45 + shift, 0.0)], [0.11, 0.185, 0.130, 0.072, 0.050, 0.046], side, 70)


def hind(side, shift):
    leg([(0.12, -0.60, 1.64), (0.225, -0.62, 1.36), (0.255, -0.40, 1.00),
         (0.225, -0.70 + shift * .5, 0.77), (0.215, -0.93 + shift * .6, 0.66),
         (0.215, -0.92 + shift * .7, 0.52), (0.215, -0.82 + shift, 0.18),
         (0.215, -0.78 + shift, 0.0)],
        [0.11, 0.185, 0.150, 0.090, 0.066, 0.058, 0.048, 0.046], side, 72, 4)
    heel = np.array([side * .215, -0.93 + shift * .6, 0.67])
    bone.tube([heel, heel + [0, -.06, .05], heel + [0, -.10, .13]], [.034, .028, .006])


front(1, 0.16), front(-1, -0.10), hind(1, -0.08), hind(-1, 0.18)


# --- Skull -----------------------------------------------------------------

def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def egg(p, center, size):
    q = (p - np.array(center)) / np.array(size)
    n = np.linalg.norm(q, axis=-1)
    return n * (n - 1) / np.maximum(np.linalg.norm(q / np.array(size), axis=-1), 1e-6)


def rod(p, a, b, ra, rb, squash=(1, 1, 1)):
    s = np.array(squash, float)
    a, b = np.array(a) / s, np.array(b) / s
    q = p / s - a
    h = np.clip(q @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(q - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h)


def skull_world(p):
    c, s = np.cos(SKULL_PITCH), np.sin(SKULL_PITCH)
    p = np.asarray(p, float) * SKULL_SIZE
    return np.stack([p[..., 0], p[..., 1] * c - p[..., 2] * s, p[..., 1] * s + p[..., 2] * c],
                    -1) + SKULL_AT


def carve(low, high, voxel, shape, part, place, k=0.0):
    """Turns a distance function into a mesh."""
    axes = [np.arange(l, h, voxel) for l, h in zip(low, high)]
    d = np.empty([len(a) for a in axes], np.float32)
    for i, x in enumerate(axes[0]):
        yy, zz = np.meshgrid(axes[1], axes[2], indexing="ij")
        d[i] = shape(np.stack([np.full_like(yy, x), yy, zz], -1))
    grid = openvdb.FloatGrid(1.0)
    grid.copyFromArray(np.clip(d / voxel, -4, 4))
    points, quads = grid.convertToQuads(0.0)
    points = points * voxel + np.array(low)
    # OpenVDB's faces point inwards for this sign.
    v = quads[:, ::-1]
    tri = points[v[:, :3]]
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    part.add(place(points), v if volume > 0 else quads, points * 1.0, k)


def skull(p):
    m = p.copy()
    m[..., 0] = np.abs(m[..., 0])  # The same on both sides,
    rough = noise(p, 38) - 0.5  # but not the wear.
    d = egg(m, (0, -0.10, 0.015), (0.078, 0.115, 0.078))
    d = smin(d, egg(m, (0, 0.015, 0.050), (0.092, 0.105, 0.046)), 0.035)
    d = smin(d, rod(m, (0, 0.05, 0.015), (0, 0.375, -0.030), 0.072, 0.034, (0.86, 1, 1)), 0.030)
    d = smin(d, rod(m, (0.020, 0.10, 0.066), (0.012, 0.335, 0.012), 0.017, 0.012), 0.014)
    # Cheek arch, brow and the rim of the eye.
    d = smin(d, rod(m, (0.058, 0.150, -0.020), (0.104, 0.035, -0.022), 0.013, 0.013), 0.018)
    d = smin(d, rod(m, (0.104, 0.035, -0.022), (0.083, -0.110, -0.012), 0.013, 0.010), 0.014)
    eye = np.array([0.090, 0.040, 0.024])
    q = m - eye
    axis = unit(np.array([0.90, 0.36, 0.18]))
    out = q @ axis
    ring = np.hypot(np.linalg.norm(q - out[..., None] * axis, axis=-1) - 0.044, out + 0.004)
    d = smin(d, ring - 0.0125, 0.014)
    d = smin(d, rod(m, (0.045, 0.085, 0.078), (0.108, -0.005, 0.066), 0.012, 0.014), 0.018)
    # Antler roots and the crest behind.
    d = smin(d, rod(m, (0.050, -0.045, 0.070), (0.070, -0.075, 0.135), 0.036, 0.034), 0.020)
    d = smin(d, rod(m, (0, -0.06, 0.080), (0, -0.21, 0.050), 0.018, 0.024), 0.030)
    # Holes: eyes, tear pits, nose and temples.
    d = smax(d, -egg(m, eye - axis * 0.006, (0.039, 0.039, 0.039)), 0.007)
    d = smax(d, -egg(m, (0.050, 0.140, 0.034), (0.018, 0.034, 0.012)), 0.010)
    d = smax(d, -egg(m, (0.0, 0.372, 0.012), (0.024, 0.085, 0.024)), 0.008)
    d = smax(d, -egg(m, (0.096, -0.055, 0.018), (0.024, 0.052, 0.034)), 0.016)
    d = smax(d, -egg(m, (0, 0.17, -0.085), (0.034, 0.20, 0.045)), 0.012)
    # Cracks, thin and only in places.
    crack = np.abs(noise(p + 3, 17) - 0.5) * 0.05
    where = noise(p + 9, 9)
    d = smax(d, -(crack - 0.0011 + np.maximum(0, 0.60 - where) * 0.05), 0.002)
    return d + rough * 0.0035 + (noise(p, 95) - 0.5) * 0.0013


def jaw(p):
    m = p.copy()
    m[..., 0] = np.abs(m[..., 0])
    d = rod(m, (0.082, -0.098, -0.014), (0.068, -0.060, -0.120), 0.015, 0.023, (0.8, 1, 1))
    d = smin(d, rod(m, (0.066, -0.055, -0.120), (0.044, 0.120, -0.128), 0.024, 0.018,
                    (0.62, 1, 1)), 0.020)
    d = smin(d, rod(m, (0.044, 0.120, -0.128), (0.012, 0.315, -0.118), 0.017, 0.014), 0.016)
    return d + (noise(p, 40) - 0.5) * 0.004


carve((-.15, -.26, -.12), (.15, .45, .19), 0.0022, skull, bone, skull_world)
carve((-.12, -.15, -.17), (.12, .36, .03), 0.0026, jaw, bone, skull_world)


def tooth(at, tip, r):
    at, tip = np.array(at, float), np.array(tip, float)
    bone.tube(skull_world([at, at * .45 + tip * .55 + [0, .004, 0], tip]), [r, r * .8, r * .12],
              sides=9, step=.003, ridge=.05)


for side in (-1, 1):
    for y in np.linspace(0.085, 0.235, 9):  # Cheek teeth.
        x = 0.050 - (y - 0.085) * 0.13
        tooth((side * x, y, -0.040), (side * x, y, -0.074 - pick(0, .008)), 0.0095)
        tooth((side * x * .93, y + .006, -0.112), (side * x * .93, y + .006, -0.090), 0.0085)
    tooth((side * .026, .318, -.044), (side * .031, .322, -.132), 0.0095)  # Tusks.
    tooth((side * .016, .350, -.050), (side * .016, .362, -.086), 0.0065)
    for x, y in [(.006, .322), (.015, .312), (.022, .292)]:
        tooth((side * x, y, -.110), (side * x, y + .014, -.080 - pick(0, .008)), 0.0062)


# --- Antlers ---------------------------------------------------------------

antler_tips = []
for side in (-1, 1):
    flip = np.array([side, 1, 1])
    base = skull_world([side * 0.068, -0.072, 0.118])
    jitter = lambda s: rng.normal(size=3) * s
    beam = np.array([(0, 0, 0), (.09, -.12, .12), (.33, -.33, .30), (.66, -.40, .58),
                     (.86, -.26, .94), (.84, -.02, 1.26)])
    beam = base + (beam + [[0] * 3] + np.vstack([[0] * 3, *[jitter(.018) for _ in range(5)]])) * flip
    width = [.042, .040, .036, .033, .027, .019, .004]
    line = antler.tube(beam, width, sides=26, step=.007, ridge=.22, wobble=.015, k=0, tip_k=.95)
    for _ in range(12):  # The burr at the base.
        a = pick(0, TAU)
        d = np.array([np.cos(a), np.sin(a), pick(-.2, .3)]) * .036
        antler.tube([base + d * .6, base + d * 1.15, base + d * 1.35 + [0, 0, .012]],
                    [.014, .013, .005], sides=8, step=.004)
    # Tines: where on the beam, which way, how long, how thick.
    for n, (u, way, length, thick) in enumerate([
        (.05, (.12, 1.0, .35), .44, .027), (.15, (.38, .95, .55), .40, .025),
        (.33, (.05, .75, .85), .44, .025), (.50, (.10, .45, 1.0), .56, .027),
        (.66, (.75, .10, .85), .42, .022), (.80, (-.45, .30, .85), .36, .018),
        (.90, (.65, .45, .75), .26, .014)]):
        p = line[int(u * (len(line) - 1))]
        way = unit(np.array(way) + jitter(.08)) * flip
        curl = np.array([0, .05, .30]) * length
        broken = (side, n) == (-1, 3)
        if broken:
            length *= .42
        pts = [p, p + way * length * .35 - curl * .15, p + way * length * .7 + curl * .15,
               p + way * length + curl * (.2 if broken else .8)]
        t = antler.tube(pts, [thick, thick * .85, thick * .62, thick * (.55 if broken else .10)],
                        sides=20, step=.007, ridge=.2, k=u * .6, tip_k=.6 if broken else 1)
        antler_tips.append(t)
        if n in (3, 4) and not broken:  # Forks.
            q = t[int(len(t) * .55)]
            w2 = unit(way + np.array([.7 * side * (1 if n == 3 else -1), .3, .2]))
            antler_tips.append(antler.tube(
                [q, q + w2 * .08, q + w2 * .17 + [0, 0, .05]], [thick * .6, thick * .45, .003],
                sides=16, step=.007, ridge=.2, k=.5, tip_k=1))
    antler_tips.append(line)
    # Roots climbing the antler.
    for _ in range(4):
        m = line[: int(len(line) * pick(.22, .45))][::6]
        a = pick(0, TAU) + np.linspace(0, pick(5, 9), len(m))
        off = np.stack([np.cos(a), np.sin(a) * .5, np.sin(a)], 1) * np.linspace(.050, .038, len(m))[:, None]
        root.tube(m + off, [.011, .009, .006, .002], sides=9)

# Strands that grip the back of the skull.
for _ in range(26):
    a = pick(-2.4, 2.4)
    s, c = np.sin(a), np.cos(a)
    pts = skull_world([(s * .070, -.33, -.03 + c * .06), (s * .088, -.17, .02 + c * .085),
                       (s * .097, pick(-.10, -.02), .02 + c * .092),
                       (s * pick(.09, .10), pick(0, .05), .03 + c * .085)])
    root.tube(pts, [.004, .014, .009, .002], wobble=.01)


# --- Fire ------------------------------------------------------------------

def ball(part, center, radius, rings, rough, k):
    th, ph = np.meshgrid(np.linspace(0, np.pi, rings), np.linspace(0, TAU, rings * 2, False),
                         indexing="ij")
    d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    r = radius * (1 + rough * (noise(d + 5, 3) - .5) + rough * .6 * (noise(d + 8, 8) - .5))
    v = (np.array(center) + d * r[..., None]).reshape(-1, 3)
    w = rings * 2
    i, j = np.arange(rings - 1)[:, None] * w, np.arange(w)[None]
    f = np.stack([i + j, i + w + j, i + w + (j + 1) % w, i + (j + 1) % w], -1).reshape(-1, 4)
    part.add(v, f, v, k)


ball(ember, HEART, 0.120, 90, 0.9, 0.0)
for side in (-1, 1):
    ball(ember, skull_world([side * .076, .036, .022]), 0.017, 24, 0.1, 0.24)
for _ in range(34):  # Tendrils that hold the heart.
    d = unit(rng.normal(size=3) * [1, 1.5, 1])
    far = HEART + d * [.22, .42, .27]
    root.tube([HEART + d * .085, HEART + d * .15 + rng.normal(size=3) * .02,
               HEART + d * .20 + rng.normal(size=3) * .03, far],
              [.004, .010, .011, .014], sides=10, wobble=.02)


# --- Things from the barrow -------------------------------------------------

def sword(at, way, length, width):
    """An old blade, buried point first."""
    at, way = np.array(at, float), unit(np.array(way, float))
    flat = unit(np.cross(way, [0.3, 1, 0.1]))
    iron.tube([at - way * .15, at + way * length * .5, at + way * length], [width] * 3, sides=14,
              step=.008, ridge=.10, wide=(flat, 5.5), k=0)
    g = at + way * length
    bronze.tube([g - flat * .085 + way * .018, g, g + flat * .085 + way * .018], [.011, .015, .011],
                sides=12, step=.006, ridge=.12)
    core.tube([g, g + way * .06, g + way * .12], [.012, .014, .012], sides=12, step=.004, ridge=.3)
    ball(bronze, g + way * .135, .021, 16, .15, 0)


sword((.12, .26, 1.80), (.50, -.42, 1.0), .50, .030)
sword((-.15, .10, 1.70), (-.62, -.55, .85), .44, .028)
sword((-.02, -.45, 1.62), (.16, -.80, .80), .38, .025)
# A spear, snapped off.
core.tube([(.18, .56, 1.70), (.42, .42, 2.02), (.62, .30, 2.30)], [.013, .013, .012], sides=10,
          ridge=.1)

# A twisted torque around the neck, with grave tokens.
i, turn = at_y(0.93), np.linspace(0, TAU, 160)
ring = body(np.full(160, i), turn, 1.13)
for phase in (0, TAU / 3, 2 * TAU / 3):
    a = turn * 22 + phase
    out = unit(ring - ring.mean(0))
    side = unit(np.cross(np.gradient(ring, axis=0), out))
    bronze.tube((ring + (out * np.cos(a)[:, None] + side * np.sin(a)[:, None]) * .012)[:-1],
                [.0115, .0115], sides=10, step=.005, ridge=.05)
for th in np.linspace(np.pi - 1.0, np.pi + 1.0, 7):
    top = body(i, th, 1.18)
    drop = pick(.05, .10)
    bronze.tube([top, top - [0, 0, drop]], [.003, .003], sides=6)
    a = np.linspace(0, TAU, 40)
    disc = top - [0, 0, drop + .028] + np.stack([np.cos(a), 0 * a, np.sin(a)], 1) * .024
    bronze.tube(disc, [.007, .007], sides=8, step=.004, ridge=.1)


# --- Growth ----------------------------------------------------------------

rv, rn = np.vstack(root.v), np.vstack(root.n)


def sprout(count, where):
    """Points on the roots' outer side, chosen by the weight `where` gives."""
    mid = np.stack([0 * rv[:, 0], rv[:, 1], np.interp(rv[:, 1], SECTIONS[:, 0], SECTIONS[:, 1])], 1)
    out = unit(rv - mid)
    w = where(rv) * np.clip((rn * out).sum(1) - .3, 0, 1)
    at = rng.choice(len(rv), count, p=w / w.sum())
    return zip(rv[at], unit(rn[at] + out[at]))


# Hooked thorns on the shoulders, neck and haunches.
for p, n in sprout(170, lambda v: (v[:, 2] > 1.25) * (np.abs(v[:, 1] + .02) > .38) * (v[:, 1] < 1.2)):
    size = rng.choice([pick(.04, .09), pick(.09, .19)], p=[.72, .28])
    way = unit(n + [0, -.35, .25] + rng.normal(size=3) * .2)
    root.tube([p - way * .02, p + way * size * .5, p + way * size + [0, -size * .22, size * .22]],
              np.array([.16, .10, .012]) * size + .001, sides=10, step=.006)
# Fine rootlets that come loose and curl.
for p, n in sprout(900, lambda v: (v[:, 2] > .15) * 1.0):
    size = pick(.05, .20)
    a, b = unit(np.cross(n, rng.normal(size=3))), rng.normal(size=3) * .3
    root.tube([p, p + n * size * .25, p + (n * .35 + a * .35 + b) * size,
               p + (n * .3 + a * .8 + b - [0, 0, .45]) * size], [.005, .004, .0028, .0008],
              sides=6, step=.012, wobble=.03)


def mossy(p):
    """How thick moss grows at a point."""
    back = np.clip((p[:, 2] - 1.42) / .25, 0, 1)
    patch = np.clip((noise(p, 6.5) - .40) * 5, 0, 1)
    hot = np.linalg.norm(p - HEART, axis=1) < .22
    return back * patch * ~hot


def grow(count, up, low, high, width, spread):
    w = mossy(rv) * np.clip((rn[:, 2] - up) * 2, 0, 1)
    pickd = rng.choice(len(rv), count, p=w / w.sum())
    p, n = rv[pickd], rn[pickd]
    p = p + rng.normal(size=p.shape) * .004
    way = unit(n + rng.normal(size=p.shape) * spread + [0, -.25, .35])
    side = unit(np.cross(way, rng.normal(size=p.shape)))
    clump = noise(p, 24)
    length = rng.uniform(low, high, count) * (.45 + 1.1 * clump)
    bend = np.cross(side, way)
    rows = []
    for t, wd in [(0, .8), (.45, 1), (.8, .7), (1, .12)]:
        mid = p + way * (length * t)[:, None] + (bend * .4 - [0, 0, .35]) * (length * t * t)[:, None]
        rows += [mid - side * width * wd, mid + side * width * wd]
    v = np.stack(rows, 1).reshape(-1, 3)
    b = np.arange(count)[:, None] * 8
    f = np.concatenate([b + [0, 1, 3, 2], b + [2, 3, 5, 4], b + [4, 5, 7, 6]])
    tint = np.clip(noise(p, 9) * .7 + rng.random(count) * .3, 0, 1)
    moss.add(v, f, v, np.repeat(tint, 8))


grow(230_000, -0.1, .009, .022, .0026, .9)
grow(9_000, 0.35, .030, .070, .0022, .45)


def hang(p, length, thick=.0022):
    p = np.asarray(p, float)
    t = np.linspace(0, 1, 7)[:, None]
    push = rng.normal(size=3) * [.10, .10, 0] * length
    pts = p + [0, 0, -length] * t + push * np.sin(t * pick(2, 5)) + rng.normal(size=(7, 3)) * .004
    lichen.tube(pts, [thick, thick, thick * .7, thick * .2], sides=4, step=.03, ridge=0,
                k=pick(0, 1))


def tuft(p, count, low, high, spread, thick=.0022):
    for _ in range(count):
        hang(p + rng.normal(size=3) * spread, pick(low, high), thick)


for _ in range(95):  # Mane.
    y, th = pick(.55, 1.17), np.pi + rng.normal() * .7
    tuft(body(at_y(y), th, 1.0), 22, .10, .22 + .24 * (1.2 - y), .016)
for _ in range(34):  # Flanks and belly.
    y = pick(-.95, .45)
    tuft(body(at_y(y), rng.choice([-1, 1]) * pick(.9, 1.35), 1.02), 12, .05, .20, .014)
    tuft(body(at_y(y), np.pi + rng.normal() * .3, 1.0), 9, .05, .20, .014)
for _ in range(46):  # Antlers.
    line = antler_tips[rng.integers(len(antler_tips))]
    tuft(line[int(pick(.05, .75) * len(line))], 11, .05, .30, .009, .0017)
for x in np.linspace(-.05, .05, 11):  # Beard.
    tuft(skull_world([x, .02 + pick(0, .20), -.13]), 14, .05, .20, .008)
for _ in range(16):  # Tail.
    tuft(body(0.0, pick(0, TAU), 1.0), 14, .15, .42, .015, .003)

for _ in range(26):  # Shelf fungus on the shoulders and haunches.
    y = rng.choice([pick(.38, .72), pick(-.9, -.6)])
    p = body(at_y(y), rng.choice([-1, 1]) * pick(.6, 1.5), 1.03)
    out = unit((p - [0, p[1], p[2]]) * [1, 0, 0] + [0, pick(-.4, .4), .1])
    r = pick(.018, .042)
    a = np.linspace(0, TAU, 28, endpoint=False)
    s2 = unit(np.cross(out, [0, 0, 1.0]))
    rows = []
    for scale, h in [(.05, .32), (.6, .30), (.93, .12), (1, 0), (.9, -.10), (.05, -.14)]:
        wave = 1 + .08 * np.sin(a * 5 + pick(0, 6))
        rows.append(p + (out * (np.cos(a) * wave)[:, None] + s2 * (np.sin(a) * wave)[:, None])
                    * r * scale + [0, 0, h * r])
    v = np.vstack(rows)
    i, j = np.arange(5)[:, None] * 28, np.arange(28)[None]
    f = np.stack([i + j, i + 28 + j, i + 28 + (j + 1) % 28, i + (j + 1) % 28], -1).reshape(-1, 4)
    fungus.add(v, f, v, np.repeat([0, .3, .8, 1, .9, .5], 28))


# --- Materials -------------------------------------------------------------

class Shader:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.p = self.t.nodes["Principled BSDF"]

    def node(self, kind, inputs=None, **settings):
        n = self.t.nodes.new("ShaderNode" + kind)
        for key, value in settings.items():
            setattr(n, key, value)
        for key, value in (inputs or {}).items():
            self.put(n.inputs[key], value)
        return n

    def put(self, socket, value):
        if hasattr(value, "is_output"):
            self.t.links.new(value, socket)
        else:
            socket.default_value = value

    def set(self, **inputs):
        for key, value in inputs.items():
            self.put(self.p.inputs[key.replace("_", " ")], value)

    def attr(self, name):
        n = self.node("Attribute", attribute_name=name)
        return n.outputs["Vector"] if name == "flow" else n.outputs["Fac"]

    def noise(self, vector, scale, detail=6, stretch=(1, 1, 1), rough=.6):
        m = self.node("Mapping", {"Vector": vector, "Scale": stretch})
        n = self.node("TexNoise", {"Vector": m.outputs[0], "Scale": scale, "Detail": detail,
                                   "Roughness": rough})
        return n.outputs[0]

    def ramp(self, value, *stops):
        n = self.node("ValToRGB", {0: value})
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(.5)
        for i, (at, color) in enumerate(stops):
            e[i].position = at
            e[i].color = (*color, 1) if isinstance(color, tuple) else (color,) * 3 + (1,)
        return n.outputs[0]

    def math(self, op, a, b=0.0):
        n = self.node("Math", operation=op)
        self.put(n.inputs[0], a), self.put(n.inputs[1], b)
        return n.outputs[0]

    def mix(self, fac, a, b, blend="MIX"):
        n = self.node("Mix", data_type="RGBA", blend_type=blend)
        for socket, value in zip([n.inputs[0], n.inputs[6], n.inputs[7]], [fac, a, b]):
            self.put(socket, (*value, 1) if isinstance(value, tuple) and len(value) == 3 else value)
        return n.outputs[2]

    def bump(self, height, distance, strength=1.0):
        n = self.node("Bump", {"Height": height, "Distance": distance, "Strength": strength})
        self.set(Normal=n.outputs[0])

    def geometry(self, name):
        return self.node("NewGeometry").outputs[name]

    def cavity(self, distance):
        """1 in the open, 0 in tight corners."""
        return self.node("AmbientOcclusion", {"Distance": distance}, samples=8).outputs["AO"]


def bark():
    s = Shader("Bark")
    flow = s.attr("flow")
    grain = s.noise(flow, 95, 8, (1, 1, .10), .68)
    broad = s.noise(flow, 16, 4, (1, 1, .35))
    color = s.ramp(grain, (.30, (.010, .006, .004)), (.52, (.060, .036, .022)),
                   (.72, (.190, .130, .085)))
    color = s.mix(s.ramp(broad, (.40, 0.), (.72, .55)), color, (.105, .098, .080))
    color = s.mix(s.ramp(s.cavity(.05), (.15, 1.), (.75, 0.)), color, (.004, .0025, .002))
    # Green film where rain lands.
    up = s.node("SeparateXYZ", {0: s.geometry("Normal")}).outputs[2]
    film = s.math("MULTIPLY", s.ramp(up, (.35, 0.), (.95, 1.)),
                  s.ramp(s.noise(s.geometry("Position"), 9), (.45, 0.), (.62, .75)))
    s.set(Base_Color=s.mix(film, color, (.050, .070, .014)), Roughness=s.ramp(broad, (.35, .50), (.65, .88)))
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", broad, .5)), .022)
    # The heart's fire shows in the cracks nearby.
    near = s.node("VectorMath", {0: s.geometry("Position"), 1: tuple(HEART)},
                  operation="DISTANCE").outputs["Value"]
    heat = s.math("MULTIPLY", s.ramp(near, (.10, 1.), (.46, 0.)),
                  s.ramp(grain, (.36, 1.), (.46, 0.)))
    s.set(Emission_Color=(1, .20, .018, 1), Emission_Strength=s.math("MULTIPLY", heat, 6))
    return s.m


def old_bone():
    s = Shader("Bone")
    pos = s.geometry("Position")
    stain = s.noise(pos, 13, 7)
    fine = s.noise(pos, 130, 5)
    color = s.ramp(stain, (.30, (.190, .110, .052)), (.50, (.440, .335, .205)),
                   (.68, (.660, .575, .420)))
    color = s.mix(s.ramp(fine, (.36, .7), (.50, 0.)), color, (.150, .085, .040))
    color = s.mix(s.ramp(s.cavity(.045), (.20, 1.), (.85, 0.)), color, (.030, .014, .006))
    s.set(Base_Color=color, Roughness=s.ramp(fine, (.3, .72), (.7, .48)),
          Subsurface_Weight=.12, Subsurface_Radius=(.02, .010, .005), Subsurface_Scale=.4)
    s.bump(s.math("ADD", fine, s.math("MULTIPLY", stain, .6)), .0035)
    return s.m


def horn():
    s = Shader("Antler")
    flow = s.attr("flow")
    grain = s.noise(flow, 120, 7, (1, 1, .06), .65)
    color = s.ramp(grain, (.32, (.030, .016, .008)), (.52, (.150, .088, .046)),
                   (.72, (.330, .225, .130)))
    tip = s.ramp(s.attr("k"), (.55, 0.), (1., .85))
    color = s.mix(tip, color, (.700, .610, .440))
    color = s.mix(s.ramp(s.cavity(.03), (.2, .9), (.8, 0.)), color, (.014, .008, .004))
    s.set(Base_Color=color, Roughness=.55)
    s.bump(grain, .006)
    return s.m


def leafy(name, low, mid, high, soft):
    s = Shader(name)
    s.set(Base_Color=s.ramp(s.attr("k"), (.15, low), (.5, mid), (.85, high)), Roughness=.85,
          Subsurface_Weight=soft, Subsurface_Radius=(.01, .012, .004), Subsurface_Scale=.5,
          Sheen_Weight=.25)
    return s.m


def metal(name, bright, crust, rusty):
    s = Shader(name)
    pos = s.geometry("Position")
    wear = s.ramp(s.noise(pos, 34, 8), (rusty, 1.), (rusty + .10, 0.))
    s.set(Base_Color=s.mix(wear, bright, crust), Metallic=s.math("SUBTRACT", 1, wear),
          Roughness=s.mix(wear, (.34, .34, .34), (.9, .9, .9)))
    s.bump(s.noise(pos, 120, 6), .004)
    return s.m


def fire():
    s = Shader("Ember")
    pos = s.geometry("Position")
    warp = s.mix(.10, pos, s.node("TexNoise", {"Vector": pos, "Scale": 14}).outputs[1])
    cells = s.node("TexVoronoi", {"Vector": warp, "Scale": 26}, feature="DISTANCE_TO_EDGE")
    cracks = s.ramp(cells.outputs[0], (0., 1.), (.045, .40), (.13, .015))
    glow = s.math("MAXIMUM", cracks, s.attr("k"))
    s.set(Base_Color=(.012, .006, .004, 1), Roughness=.9,
          Emission_Color=s.ramp(glow, (0., (.8, .03, .002)), (.5, (1., .16, .012)),
                                (1., (1., .42, .07))),
          Emission_Strength=s.math("MULTIPLY", glow, 13))
    return s.m


def plain(name, color, rough):
    s = Shader(name)
    s.set(Base_Color=(*color, 1), Roughness=rough)
    return s.m


bpy.ops.wm.read_factory_settings(use_empty=True)
for part, material in [
    (root, bark()), (bone, old_bone()), (antler, horn()),
    (core, plain("Dark", (.006, .004, .003), .95)),
    (moss, leafy("Moss", (.014, .030, .005), (.050, .080, .011), (.140, .165, .026), .15)),
    (lichen, leafy("Lichen", (.055, .070, .034), (.120, .140, .070), (.230, .240, .140), .1)),
    (iron, metal("Iron", (.30, .29, .28), (.105, .035, .012), .52)),
    (bronze, metal("Bronze", (.36, .20, .07), (.022, .042, .032), .47)),
    (ember, fire()),
    (fungus, leafy("Fungus", (.110, .050, .020), (.300, .160, .065), (.620, .480, .300), .2)),
    (hoof, plain("Hoof", (.022, .016, .013), .42)),
]:
    part.build(material)

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
