"""Tools for building high-detail models from formulas, in Blender's Python.

Metres. Models look along +Y, which glTF export turns into Bevy's forward, -Z.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import bpy
import numpy as np
import openvdb

rng = np.random.default_rng(7)
TAU = 2 * np.pi
begun = time.time()


def say(*words):
    print(f"[{time.time() - begun:5.1f}s]", *words, flush=True)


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
        say(f"{self.name}: {len(f):,} faces")
        return ob


# --- Shapes as distances ---------------------------------------------------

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


def carve(low, high, voxel, shape, part, k=0.0, flow=None, block=12):
    """Turns a distance function into a mesh. Only looks closely near the surface."""
    low, high = np.array(low, float), np.array(high, float)
    n = np.ceil((high - low) / voxel / block).astype(int)
    size = block * voxel
    ijk = np.stack(np.meshgrid(*[np.arange(c) for c in n], indexing="ij"), -1).reshape(-1, 3)
    far = shape(low + (ijk + .5) * size - voxel / 2)
    grid = openvdb.FloatGrid(4.0)
    for at in ijk[far < -1.25 * size]:
        grid.fill(tuple(int(x) for x in at * block), tuple(int(x) for x in at * block + block - 1),
                  -4.0)
    near = ijk[np.abs(far) <= 1.25 * size]
    cell = np.stack(np.meshgrid(*[np.arange(block)] * 3, indexing="ij"), -1)

    def look(some):
        p = low + (some[:, None, None, None] * block + cell) * voxel
        return some, np.clip(shape(p) / voxel, -4, 4).astype(np.float32)

    with ThreadPoolExecutor(5) as pool:
        for some, d in pool.map(look, np.array_split(near, max(1, len(near) // 48))):
            for at, values in zip(some, d):
                grid.copyFromArray(np.ascontiguousarray(values),
                                   ijk=tuple(int(x) for x in at * block))
    points, quads = grid.convertToQuads(0.0)
    points = points * voxel + low
    v = quads[:, ::-1]
    tri = points[v[:, :3]]
    volume = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum()
    part.add(points, v if volume > 0 else quads, points * 1.0 if flow is None else flow(points),
             k(points) if callable(k) else k)
    return points


def slope(shape, p, e=.002):
    """Which way is out."""
    p = np.asarray(p, float)
    return unit(np.stack([shape(p + d) - shape(p - d) for d in np.eye(3) * e], -1))


def settle(shape, p, off=0.0, steps=8):
    """Moves points onto a surface, or `off` above it."""
    p = np.array(p, float)
    for _ in range(steps):
        p -= slope(shape, p) * (shape(p) - off)[..., None] * .9
    return p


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
