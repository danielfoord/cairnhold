"""Derives the game's Burrcaster from the source model, which stays as it is. Run it with Blender 5.3:

    blender -b SOURCE.blend -P art/burrcaster/export.py -- OUT.glb [WORK_FOLDER [TEXTURE_SIZE]]

A work folder gets the textures, a report and a .blend of the result. It also keeps the raw bakes, which
take minutes: delete *.npz after a change to the source model. A size of 0 bakes nothing.

GAME_LOW gets a near mesh of at most 4,000 triangles and a far one of less than half, for each of his four
heads with each set of gear. They share one texture, and what there are many of shares places in it: leaves,
burrs, cords, and the left and right half of his body. Normals, colours, fire, how open and how thick each
place is are baked from high to low, for each part only from what it was made of, with a cage around it.
"""

import json
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
sys.path.append(os.path.join(os.path.dirname(HERE), "marshal"))

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.kdtree import KDTree  # noqa: E402

import tools  # noqa: E402

tools.MADE_BY = "cairnhold burrcaster"

import gear  # noqa: E402
import growth  # noqa: E402
import lower  # noqa: E402
import rig as rigging  # noqa: E402
from bake import setup_cycles  # noqa: E402
from kit import say, unit  # noqa: E402
from lower import ISLANDS, Piece, baked, cached, corner_normals, faces_of, facing, fewer, filled, finest, island, material, mesh_of, only_show, only_used, packed, parts, pipe, report, seen, skin_of, solid_tree, strip_uv, weights  # noqa: E402
from tools import mine, normals, points, ramp, uv_of_points  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
OUT, WORK = args[0], args[1] if len(args) > 1 else None
SIZE = int(args[2]) if len(args) > 2 else 2048
MOST = 4000
LEAF = .080, .115, .030  # How a leaf is coloured in the game, on average.
FIRE = 6.  # How bright what burns is in the file. The game has its own numbers.
N = "Burrcaster_"
GEAR = "", "Armour", "Both", "Weapon"

for ob in bpy.data.objects:  # What is hidden isn't worked out.
    ob.hide_viewport = ob.hide_render = False
high, low_home, rig = lower.begin(N, SIZE, WORK)
BONES = rigging.bones_of(rig)
for ob in high.values():
    if ob.get("gear") == "ember":
        ob.data = ob.data.copy()
        ob.data.materials[0] = bpy.data.materials["Burrcaster Ember Burr"]
        ob.material_slots[0].link = "DATA"


# --- Shapes ------------------------------------------------------------------------------------
# Each function returns parts, near or far. `SAMPLES` are baked too, but aren't in any mesh.

SAMPLES, FINE = [], {}


def grid_of(name):
    """The finest points and normals of something that was made as a grid, in rows and columns, and its size."""
    if name not in FINE:
        mesh, ob = finest(name), high[name]
        p, n, uv = points(mesh), normals(mesh), uv_of_points(mesh)
        level = next(m.total_levels for m in ob.modifiers if m.type == "MULTIRES")
        R, C = ((k - 1) * 2 ** level + 1 for k in ob["grid"])
        size = np.ptp(uv, axis=0)
        cell = np.round((uv - uv.min(0)) / size * [C - 1, R - 1]).astype(int)
        order = np.argsort(cell[:, 1] * C + cell[:, 0])
        FINE[name] = p[order].reshape(R, C, 3), n[order].reshape(R, C, 3), size * ob["metres"]
    return FINE[name]


def some_of(name, us, vs):
    p, n, size = grid_of(name)
    at = np.ix_(np.round(np.asarray(vs) * (p.shape[0] - 1)).astype(int), np.round(np.asarray(us) * (p.shape[1] - 1)).astype(int))
    return p[at], n[at], size


def body(far):
    """The right half of his skin, which the left one mirrors, with the cords round it."""
    if "body" not in FINE:
        v, t, uv = skin_of(N + "Body", lambda c: c[:, 0] > 0)
        leaves = solid_tree([n for n, ob in high.items() if ob.get("kind") == "leaf" and "look" not in ob])
        good = seen(v, t, [leaves, BVHTree.FromPolygons(v.tolist(), t.tolist())], .03)
        t, uv = t[good], uv[good]
        uv = island("Body", v, t, uv, .74)
        FINE["body"] = *only_used(v, t), uv
    v, t, uv = fewer(*FINE["body"], 210 if far else 820)
    v[np.abs(v[:, 0]) < .007, 0] = 0  # The halves meet.
    return [Piece("Body", v, t, uv, [N + x for x in ("Body", "Arm_Cord_R", "Leg_Cord_R", "Noose")], .014, True)]


def mouth():
    """His lips no longer cover his teeth. From a few steps away that is one surface: points on it, in rows."""
    if "mouth" not in FINE:
        trees = []
        for name in ("Head", "Teeth"):
            mesh = finest(N + name)
            trees.append(BVHTree.FromPolygons(points(mesh).tolist(), [p.vertices[:] for p in mesh.polygons]))
        xs, zs = np.linspace(-.042, .042, 9), np.linspace(1.551, 1.501, 5)
        y = np.array([[max(hit[0][1] for tree in trees if (hit := tree.ray_cast((x, .30, z), (0, -1, 0)))[0]) for x in xs] for z in zs])
        for _ in range(2):  # Gaps between teeth are in the picture.
            y = np.maximum(y, (np.pad(y, 1, "edge")[1:-1, :-2] + np.pad(y, 1, "edge")[1:-1, 2:]) / 2)
        FINE["mouth"] = np.stack([*np.broadcast_arrays(xs[None], y, zs[:, None])], -1)
    return FINE["mouth"]


def face(far):
    if "face" not in FINE:
        v, t, uv = skin_of(N + "Head", lambda c: c[:, 0] < 9, .05)
        c, over = v[t].mean(1), mouth()
        front = np.interp(np.abs(c[:, 0]), over[0, 4:, 0], over[:, 4:, 1].mean(0))
        inside = (np.abs(c[:, 0]) < .028) & (c[:, 2] > 1.510) & (c[:, 2] < 1.543) & (c[:, 1] > .05) & (c[:, 1] < front - .006)
        good = (c[:, 2] > BONES["neck_01"][1][2] - .016) & ~inside
        t, uv = t[good], uv[good]
        FINE["face"] = *only_used(v, t), island("Head", v, t, uv, 1.55)
    v, t, uv = fewer(*FINE["face"], 120 if far else 430)
    out = [Piece("Head", v, t, uv, [N + x for x in ("Head", "Teeth", "Eyes")], .014)]
    rows, columns = (slice(None, None, 4), slice(None, None, 4)) if far else (slice(None, None, 2), slice(None))
    p = mouth()[rows, columns] + [0, .0012, 0]
    ISLANDS["Mouth"] = .084 * 2.4, .050 * 2.4
    us, vs = np.linspace(0, 1, p.shape[1]), np.linspace(0, 1, len(p))
    v = p.reshape(-1, 3)
    out.append(Piece("Mouth", v, *facing(v, faces_of(*p.shape[:2]), strip_uv(*p.shape[:2], us, vs), np.broadcast_to([0, 1., 0], v.shape)), [N + "Head", N + "Teeth"], .018, ties=[N + "Head"]))
    return out


# How many leaves of each row are baked. The others look like one of those.
LEAVES = {"Cape": 3, "Collar": 2, "Hood": 2, "Crown": 2, "Peak": 3, "Kilt_Top": 2, "Kilt": 3, "Garland": 1}


def leaves(row, far):
    """Each is a strip that is as wide as it all the way down. Its outline is cut out by its texture."""
    out = []
    for name in sorted(n for n in high if n.startswith(N + row + "_") and n[len(N + row) + 1:].isdigit()):
        i = int(name.rsplit("_", 1)[1])
        p = grid_of(name)[0]
        R, C = p.shape[:2]
        middle = p[:, C // 2]
        half = np.linalg.norm(p[:, [0, -1]] - middle[:, None], axis=2)
        wide = half.max() * 1.05
        long = np.linalg.norm(np.diff(middle, axis=0), axis=1).sum()
        vs = np.array([-.04, .58, 1.03] if far else [-.04, .38, .64, .84, 1.03])
        rows = np.round(np.clip(vs, 0, 1) * (R - 1)).astype(int)
        line = middle[rows] + unit(np.gradient(middle, axis=0))[rows] * ((vs - np.clip(vs, 0, 1)) * long)[:, None]
        edges = np.round(np.clip(vs, .05, .80) * (R - 1)).astype(int)
        sides = unit(p[edges][:, [0, -1]] - middle[edges][:, None]) * wide * np.interp(vs, [.7, 1], [1, .5])[:, None, None]
        v = line[:, None] + (sides if far else np.stack([sides[:, 0], 0 * line, sides[:, 1]], 1))
        columns = v.shape[1]
        part = np.interp(vs, [.7, 1], [1, .5])
        uv = np.stack([.5 + np.linspace(-.5, .5, columns)[None] * part[:, None], np.repeat((vs[:, None] + .04) / 1.07, columns, 1)], -1).reshape(-1, 2)
        t = faces_of(len(vs), columns)
        v = v.reshape(-1, 3)
        t, uv = facing(v, t, uv[t], np.repeat(grid_of(name)[1][rows, C // 2], columns, 0))
        which = f"{row}_{i % LEAVES[row]}"
        if i < LEAVES[row]:
            ISLANDS[which] = wide * 2 * .74, long * .74
        out.append(Piece(which, v, t, uv, [name], .065, bake=i < LEAVES[row]))
    return out


def pan(name, rings, sources, out, reach, room, ties=None):
    """A dish of rings of points that closes in one. Its place in the texture is as seen from above."""
    sides = len(rings[0])
    v = np.concatenate([*rings[:-1], rings[-1][:1]])
    a = np.arange(sides) / sides * 2 * np.pi
    far = np.linspace(1, 0, len(rings))
    flat = np.concatenate([np.stack([np.cos(a), np.sin(a)], 1) * f for f in far[:-1]] + [[[0, 0]]]) * .5 + .5
    last = (len(rings) - 2) * sides
    t = np.concatenate([faces_of(len(rings) - 1, sides, True), [[last + i, last + (i + 1) % sides, len(v) - 1] for i in range(sides)]])
    t, uv = facing(v, t, flat[t], np.broadcast_to(out, v.shape))
    ISLANDS[name] = (np.linalg.norm(rings[0] - rings[0].mean(0), axis=1).max() * 2 * room,) * 2
    return Piece(name, v, t, uv, [N + s for s in sources], reach, ties=ties)


BASKET = gear.Basket(SimpleNamespace(bones=BONES))


def basket(far):
    b, out, sides = BASKET, [], 7 if far else 12
    turn = np.arange(sides) / sides * 2 * np.pi
    downs = (0, .97) if far else (0, .30, .66, .97)
    p = np.stack([b.at(turn, s, .0075) for s in downs])
    pipe("Basket", p, range(len(downs)), range(sides), ["Basket"], .60, .020, out, size=np.array(downs) / .97)
    if not far:
        out.append(pan("BasketFoot", [b.at(turn, .0, .0075), np.repeat(b.at(0., 0.)[None] * .5 + b.at(np.pi, 0.)[None] * .5, sides, 0)], ["Basket"], -b.up, .016, .8))
        p = np.stack([b.at(turn, .985, .0075), b.at(turn, .93, -.020)])
        pipe("BasketRim", p, range(2), range(sides), ["Basket", "Basket_Lining"], .7, .016, out, inside=True)
    return out


def heap(hot, far):
    """What is below the burrs in the basket, as they look from above."""
    b, sides = BASKET, 6 if far else 8
    turn = np.arange(sides) / sides * 2 * np.pi
    middle = lambda share: (b.at(0., .95) + b.at(np.pi, .95)) / 2 + b.up * (share - .95) * b.tall
    ring = lambda share, far_: middle(share) + (b.at(turn, .95) - middle(.95)) * far_
    grow = .025 if far else 0.
    name = "HeapEmber" if hot else "Heap"
    return [pan(name, [ring(.955, .99), ring(1.045 + grow, .78), ring(1.12 + grow, 0.)], ["Burrs_Ember" if hot else "Burrs", "Basket_Lining"], b.up, .065, .8)]


CARD = 1.28  # Half the width of a picture of a burr, by its size.


def burr(name, c, r, way, seed, ties, far, bake=False, source=()):
    """Three pictures that cross: one from above, and two from the side."""
    x = growth.turned_to(way, seed)
    flat = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * CARD
    out = []
    for k, (a, b, off) in enumerate((((1, 0, 0), (0, 1, 0), .18), ((1, 0, 0), (0, 0, 1), 0.), ((0, 1, 0), (0, 0, 1), 0.))):
        v = flat @ np.array([a, b], float) * (.92 if k == 0 else 1) + [0, 0, off]
        t = np.array([[0, 1, 2], [0, 2, 3]])
        t, uv = facing(v, t, (flat / CARD * .5 + .5)[t], np.broadcast_to((0, 0, 1) if k == 0 else np.cross(a, b), v.shape))
        # From afar there is no picture of its bumps, so each corner looks as a ball would there.
        round_ = unit(v + [0, 0, .5]) @ x.T if far else None
        out.append(Piece(name + ("Top" if k == 0 else "Side"), v * r @ x.T + c, t, uv, list(source) or ties, r * 1.3, bake=bake and k < 2, ties=ties, way=round_))
    return out


def burrs(what, hot, far):
    """One for each in an object of the source: all look alike."""
    out, name = [], N + what + ("_Ember" if hot else "")
    places = np.reshape(high[name]["places"], (-1, 7))
    if what == "Burrs":
        places = places[[0, 2, 4, 6, 9, 11, 14]] if far else places
    for i, q in enumerate(places):
        out += burr("BurrEmber" if hot else "Burr", q[:3], q[3] * (1.15 if far else 1.06), q[4:], i, [name], far)
    return out


def sample(hot):
    """A burr by itself, to bake from."""
    at, r = np.array([4., 2. * hot, 1.]), .060
    name = "SampleEmber" if hot else "Sample"
    ob = growth.burrs(name, [(at, r, (0, 0, 1))], bpy.data.materials["Burrcaster Ember Burr" if hot else "Burrcaster Burr"], {"basket": 1.}, hooks=230)
    high[ob.name] = ob
    low = "BurrEmber" if hot else "Burr"
    for side in ("Top", "Side"):
        ISLANDS[low + side] = (2 * CARD * r * 1.5,) * 2
    SAMPLES.extend(p for p in burr(low, at, r, (0, 0, 1), 0, [ob.name], False, True, [ob.name]) if p.bake)


def line_of(name, first, n):
    """The middle of a plait: of three things in an object, from the one with this number on."""
    some = list(parts(name))[first:first + 3]
    lines = [q.mean(1) for q in some]
    at = np.linspace(0, 1, n)
    return np.mean([np.stack([np.interp(at, np.linspace(0, 1, len(q)), c) for c in q.T], 1) for q in lines], 0)


def rod(name, line, r, sides, sources, out, room=1., bake=True, pair=False, reach=.008):
    from plates import tube
    p = tube(line, r, sides, tip=False)
    pipe(name, p, range(len(line)), range(sides), sources, room, reach, out)
    out[-1].bake, out[-1].pair = bake, pair


def sling(far):
    out = []
    for k in range(2):
        rod("String", line_of("Sling", 3 * k, 3 if far else 4), .0150 if far else .0105, 3, ["Sling"], out, .9, k == 0)
    if not far:
        us, vs = np.linspace(0, 1, 4), (0, .5, 1)
        p, n, size = some_of(N + "Pouch", us, vs)
        v, way = p.reshape(-1, 3), n.reshape(-1, 3)
        ISLANDS["Pouch"] = tuple(size * .7)
        out.append(Piece("Pouch", v, *facing(v, faces_of(3, 4), strip_uv(3, 4, us, vs), way), [N + "Pouch"], .008))
    return out


def straps(far):
    out = []
    if not far:
        rod("Strap", line_of("Strap_R", 0, 8), .0135, 3, ["Strap_R"], out, .6, pair=True, reach=.010)
    sides, c = 7 if far else 11, BONES["pelvis"][1]
    turn = np.arange(sides) / sides * 2 * np.pi
    p = np.stack([np.stack([np.sin(turn) * .150, c[1] - .012 + np.cos(turn) * .114, 0 * turn + c[2] + z], 1) for z in (.052, .102)])
    pipe("Belt", p, range(2), range(sides), ["Belt"], .8, .014, out)
    return out


def strand(name, line, out_, wide, sources, far, bake, ties):
    """Hair that hangs along a line, cut out by its texture."""
    at = np.linspace(0, len(line) - 1, 2 if far else 4).round().astype(int)
    q = line[at]
    way = unit(np.gradient(line, axis=0))[at]
    side = unit(np.cross(way, out_)) * wide
    v = np.stack([q - side, q + side], 1).reshape(-1, 3)
    t = faces_of(len(at), 2)
    flat = strip_uv(len(at), 2)
    t, uv = facing(v, t, flat, np.broadcast_to(out_, v.shape))
    if bake:
        ISLANDS[name] = wide * 2 * 1.6, np.linalg.norm(np.diff(line, axis=0), axis=1).sum() * 1.6
    return Piece(name, v, t, uv, sources, .03, bake=bake, ties=ties)


def locks(far):
    """Hair that hangs down beside his face."""
    if "locks" not in FINE:
        FINE["locks"] = ribbons("Ribbons_Lock", "Hair", 1, .0006, slice(0, 46)).mean(0)
        data = bpy.data.objects[N + "Hair"].data
        p = np.empty(len(data.points) * 3, np.float32)
        data.points.foreach_get("position", p)
        FINE["each"] = p.reshape(12, -1, data.curves[0].points_length, 3).astype(float).mean(1)
    return [strand("Lock", q, np.array([np.sign(q[0, 0]), .5, .0]), .021, [N + "Ribbons_Lock"], far, k == 0, [N + "Head"]) for k, q in enumerate(FINE["each"]) if not far or k % 3 == 0]


def creel(far):
    """The trap over his head. What is behind its gap is part of its picture."""
    on, out, sides = growth.Drape(np.reshape(high[N + "Creel"]["shape"], (-1, 5))), [], 7 if far else 12
    turn = np.arange(sides) / sides * 360
    downs = (.12, .46, 1.04) if far else (.12, .28, .46, .60, .74, 1.04)
    p = np.stack([on(turn, d) + on.out(turn, np.full(sides, d)) * .008 for d in downs])
    pipe("Creel", p, range(len(downs)), range(sides), ["Creel", "Creel_Cord", "Head", "Eyes", "Teeth"], .9, .026, out, size=(np.array(downs) - .12) / .92)
    out[-1].deep = .16  # As far as his eyes.
    sides = 4 if far else 7
    turn = np.arange(sides) / sides * 360
    knot = on(turn, .12)
    c = knot.mean(0)
    for k in range(2 if far else 3):  # What sticks out on top is pictures that cross.
        a = k * np.pi / (2 if far else 3)
        side = np.array([np.cos(a), np.sin(a), 0]) * .100
        v = np.array([c - side + [0, 0, -.01], c + side + [0, 0, -.01], c + side + [0, 0, .175], c - side + [0, 0, .175]])
        t = np.array([[0, 1, 2], [0, 2, 3]])
        t, uv = facing(v, t, np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])[t], np.broadcast_to([np.sin(a), -np.cos(a), 0], v.shape))
        out.append(Piece("Tuft", v, t, uv, [N + "Creel", N + "Creel_Cord"], .10, bake=k == 0))
    ISLANDS["Tuft"] = .20, .185
    for piece in out:
        piece.ties = [N + "Creel"]
    return out


def ribbons(name, source, every, wide, some=slice(None)):
    """Hair as thin flat blades, because only meshes can be baked from."""
    data = bpy.data.objects[N + source].data
    p = np.empty(len(data.points) * 3, np.float32)
    data.points.foreach_get("position", p)
    line = p.reshape(-1, data.curves[0].points_length, 3).astype(float)[some][::every]
    k = line.shape[1]
    out = unit(line - line.reshape(-1, 3).mean(0) + [0, 0, .02])
    side = unit(np.cross(np.gradient(line, axis=1), out)) * wide
    v = np.stack([line - side, line + side], 2).reshape(-1, 3)
    i = (np.arange(len(line))[:, None] * k * 2 + np.arange(k - 1)[None] * 2).ravel()
    mesh = mine(bpy.data.meshes.new(name))
    mesh.from_pydata(v.tolist(), [], np.stack([i, i + 1, i + 3, i + 2], 1).tolist())
    mesh.attributes.new("chance", "FLOAT", "POINT").data.foreach_set("value", np.repeat(np.random.default_rng(5).random(len(line)), k * 2).astype(np.float32))
    mesh.materials.append(data.materials[0])
    ob = mine(bpy.data.objects.new(N + name, mesh))
    low_home.objects.link(ob)
    ob.vertex_groups.new(name="head").add(list(range(len(v))), 1., "REPLACE")
    high[ob.name] = ob
    return line


def knot(far):
    """Hair combed over his head, the knot it's tied in, and the end of it."""
    if "hair" not in FINE:
        FINE["hair"] = [ribbons(f"Ribbons_{i}", s, e, w) for i, (s, e, w) in enumerate((("Combed_Hair", 1, .00075), ("Knot_0", 1, .0005), ("Knot_1", 1, .0005)))]
        combed = FINE["hair"][0].reshape(-1, 3)
        tree = KDTree(len(combed))
        for i, q in enumerate(combed):
            tree.insert(q, i)
        tree.balance()
        v, t, uv = skin_of(N + "Head", lambda c: np.array([tree.find(q)[2] < .024 for q in c]), .05)
        n = corner_normals(v, t)
        v = np.array([q + w * .0085 for q, w in zip(v, n)])
        FINE["cap"] = *only_used(v, t), island("Hair", v, t, uv, .9)
    out = [Piece("Hair", *fewer(*FINE["cap"], 50 if far else 240), [N + "Ribbons_0"], .020, ties=[N + "Head"])]
    tied, end = FINE["hair"][1].reshape(-1, 3), FINE["hair"][2].mean(0)
    c = tied.mean(0)
    wide, axes = np.linalg.eigh(np.cov((tied - c).T))
    r = np.sqrt(np.maximum(wide, 1e-9)) * 1.95
    rows, sides = (3, 4) if far else (5, 7)
    a, b = np.arange(sides) / sides * 2 * np.pi, np.linspace(.12, np.pi - .12, rows)[:, None]
    p = c + np.stack([np.cos(b) + 0 * a, np.sin(b) * np.cos(a), np.sin(b) * np.sin(a)], -1) * r[[2, 1, 0]] @ axes[:, [2, 1, 0]].T
    pipe("Knot", p, range(rows), range(sides), ["Ribbons_1"], 1.2, .010, out)
    for k, way in enumerate(([0, -1., .1], [1., 0, .1])[:1 if far else 2]):
        out.append(strand("KnotEnd", end, np.array(way), .030, [N + "Ribbons_2"], far, k == 0, [N + "Ribbons_2"]))
    return out


def bark(far):
    """Ironbark. The left side mirrors the right."""
    out = []
    for name in sorted(n for n, ob in high.items() if ob.get("kind") == "bark"):
        short = name[len(N):]
        if "_L" in short:
            continue
        round_ = "Shoulder" not in short
        end = .07 if round_ else 0  # Its edges stand off, and would be seen from behind.
        us, vs = np.linspace(end, 1 - end, (4 if round_ else 3) if far else (6 if round_ else 4)), np.linspace(0, 1, 2 if far else 4)
        p, n, size = some_of(name, us, vs)
        v, way = p.reshape(-1, 3), n.reshape(-1, 3)
        rows, columns = p.shape[:2]
        place = short.replace("_R", "").replace("_", "")
        cords = [x for x in high if x.startswith(N + "Bark_Cord_") and x.endswith("_R") and short.split("_")[1] in x]
        ISLANDS[place] = tuple(size * .72)
        out.append(Piece(place, v + way * .003, *facing(v, faces_of(rows, columns), strip_uv(rows, columns, us, vs), way), [name, *cords], .016, "_R" in short, ties=[name]))
    return out


def shapes():
    """For near and far: what everyone has, what each head has, and what goes with the gear."""
    found = []
    for far in (False, True):
        mesh = {
            "all": [*body(far), *basket(far), *sling(far), *straps(far), *(p for row in ("Cape", "Collar", "Kilt", "Kilt_Top") for p in leaves(row, far))],
            "Hood": [*face(far), *locks(far), *(p for row in ("Hood", "Crown", "Peak") for p in leaves(row, far))],
            "Creel": creel(far), "Knot": [*face(far), *knot(far)], "Garland": [*face(far), *locks(far), *leaves("Garland", far)],
            "armour": bark(far)}
        for hot in (False, True):
            word = "ember" if hot else "plain"
            mesh[word] = [*heap(hot, far), *(p for what in ("Burrs", "Burrs_Cape", "Shot") for p in burrs(what, hot, far))]
            for look in ("Hood", "Garland"):
                mesh[word + look] = burrs("Burrs_" + look, hot, far)
        found.append(mesh)
    for hot in (False, True):
        sample(hot)
    return found


def worn(mesh, look, what):
    """The parts of one mesh."""
    fire = "ember" if what in ("Weapon", "Both") else "plain"
    return mesh["all"] + mesh[look] + (mesh["armour"] if what in ("Armour", "Both") else []) + mesh[fire] + mesh.get(fire + look, [])


def to_bake(near):
    """Every place in the texture once."""
    out, had = [], set()
    for p in [p for some in near.values() for p in some] + SAMPLES:
        if p.bake and p.island not in had:
            had.add(p.island)
            out.append(p)
    assert had == set(ISLANDS), had ^ set(ISLANDS)
    return out


# --- The textures ------------------------------------------------------------------------------

def finished(images, places):
    """Colour, normal and fire, and how open, rough and metal it is in red, green and blue."""
    images = {k: x.astype(np.float32) for k, x in images.items()}
    much = np.clip(images["extra"][..., 2:], 0, 1)
    known = much[..., 0] > .5
    color, extra, fire = (filled(images[k] / np.maximum(much, .5), known) for k in ("color", "extra", "fire"))
    alpha = np.ones_like(much)
    open_ = filled(images["open"], known)[..., :1]
    normal = images["normal"] * 2 - 1
    normal[normal[..., 2] < 0] *= -1
    normal[..., 2] = np.maximum(normal[..., 2], .30)
    normal = unit(np.where(known[..., None], normal, [0, 0, 1]))
    for name, (x, y, w, h, turned) in places.items():
        a = slice(max(int(y) - 3, 0), int(y + h) + 4), slice(max(int(x) - 3, 0), int(x + w) + 4)
        if name.split("_")[0] in LEAVES or name.startswith("Kilt"):  # Each leaf lies under the one above.
            alpha[a] = much[a]
            rows, columns = open_[a].shape[:2]
            along = np.linspace(0, 1, columns)[None, :, None] if turned else np.linspace(0, 1, rows)[:, None, None]
            open_[a] = np.minimum(open_[a], .38 + .62 * ramp(along, .10, .62))
            # Light comes through them, but not in the game, and from high up they'd be as brown as he is.
            color[a] *= np.array(LEAF) / color[a][much[a][..., 0] > .5].mean(0)
        if name.startswith(("Burr", "Hair", "Lock", "KnotEnd", "Tuft")):
            alpha[a], open_[a] = np.clip(much[a] * 1.25, 0, 1), 1
        if name in ("BurrTop", "BurrSide", "Heap"):  # Purple is how he is known. Hooks would be a pale rim round it.
            color[a] *= np.where(color[a][..., 2:] > color[a][..., 1:2] * 1.25, [1.5, 1.4, 1.9], [.52, .60, .40])
        if name in ("BurrEmberTop", "BurrEmberSide", "HeapEmber"):  # The game's fire is so bright that orange turns pink.
            fire[a] *= [.85, .42, .12]
        if name in ("Lock", "KnotEnd", "Hair", "Knot"):  # Or it would shine like leather.
            extra[a] = np.maximum(extra[a], [.74, 0, 0])
            usual = (color[a] * much[a]).sum((0, 1)) / much[a].sum()
            color[a] = (usual + (color[a] - usual) * .75) * [1.15, .55, .40]  # Red, or from high up he looks bald.
        if name in ("Creel", "Basket", "BasketRim"):  # Dark between the withies, if there is nothing behind.
            color[a], open_[a] = color[a] * much[a] + .006 * (1 - much[a]), open_[a] * (.3 + .7 * much[a])
        if name in ("Body", "Head", "Mouth"):  # He'd be a black shape from where the player looks.
            color[a] = color[a] * (1.3 if name == "Mouth" else 1.55) + .004
            open_[a] = .45 + .55 * open_[a]
            if name != "Body":  # The corners of his mouth are holes.
                color[a] = np.maximum(color[a], np.median(color[a].reshape(-1, 3), 0) * .42)
    light = color @ np.array([.21, .72, .07], np.float32)
    color = np.maximum(light[..., None] + (color - light[..., None]) * 1.12, 0) * (.62 + .38 * open_)
    orm = np.concatenate([np.clip(open_, 0, 1), np.clip(extra[..., :1], .2, 1), 0 * open_], -1)
    thick = filled(1 - images["thickness"], known)[..., :1].repeat(3, -1)
    fire = np.where(known[..., None], fire, 0) / 12

    def smaller(x, by):
        n = len(x) // by
        return x.reshape(n, by, n, by, -1).mean((1, 3))

    return {"Near": {"color": color, "alpha": alpha, "orm": orm, "normal": normal * .5 + .5, "fire": np.clip(fire, 0, 1), "thickness": thick},
            "Far": {"color": smaller(color, 4), "alpha": np.clip(smaller(alpha, 4) * 1.4, 0, 1), "orm": smaller(orm, 4), "fire": np.clip(smaller(fire, 4) * 1.6, 0, 1)}}


def main():
    if WORK:
        os.makedirs(WORK, exist_ok=True)
    source = report([high[n] for n in sorted(high)])
    near, far = shapes()
    todo = to_bake(near)
    places = packed(lower.LAID)
    for mesh, word in ((near, "near"), (far, "far")):
        say(word, {k: sum(len(p.t) * (1 + p.pair) for p in some) for k, some in mesh.items()})
    looks = {}
    if SIZE:
        setup_cycles()
        bpy.context.scene.cycles.device = "CPU"  # A graphics card would need new shaders for each bake.
        bpy.context.scene.cycles.use_light_tree = False
        # Only what everyone has casts shade.
        alone = tuple(k for k in ISLANDS if not k.startswith(("Body", "Basket", "Belt", "Strap")))
        looks = finished(cached(f"bakes{SIZE}", lambda: baked(todo, places, alone, tuple(k for k in alone if k != "Head"), ("normal", "color", "extra", "open", "thickness", "fire"))), places)
        say("textures")
    made = []
    for word, mesh in (("Near", near), ("Far", far)):
        stuff = material(word, looks.get(word), FIRE)
        for look in gear.LOOKS:
            for what in GEAR:
                some = worn(mesh, look, what)
                ob, of, left = mesh_of(f"{look}{word}{what}", some, places, lower.LAID, stuff)
                weights(ob, some, of, left)
                made.append(ob)
    made.sort(key=lambda ob: ob.name)
    for ob in list(bpy.data.objects):  # From memory only: the source file is never saved.
        if ob not in made and ob != rig:
            bpy.data.objects.remove(ob)
    for ob in made:
        ob.hide_render = False
        ob.parent = rig
        ob.modifiers.new("Armature", "ARMATURE").object = rig
    rig.hide_viewport = rig.hide_render = False
    found = report(made)
    for line in found:
        say(", ".join(f"{k}: {v}" for k, v in line.items()))
    say("source:", sum(x["triangles"] for x in source), "triangles shown in the viewport,", sum(x["edges of over two faces"] for x in source), "edges of over two faces,",
        sum(x["unweighted points"] for x in source), "unweighted points")
    count = {x["mesh"]: x["triangles"] for x in found}
    for name, n in count.items():
        assert n <= MOST and ("Far" in name or count[name.replace("Near", "Far")] * 2 < n), (name, n)
    assert all(x["unweighted points"] == 0 and x["most bones on a point"] <= 4 for x in found)
    if WORK:
        with open(os.path.join(WORK, "report.json"), "w") as f:
            json.dump({"game": found, "source": source}, f, indent=1)
    rig.name = "Rig"
    rigging.animate(rig)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in [rig, *made]:
        ob.select_set(True)
    bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", use_selection=True, export_yup=True, export_tangents=False, export_image_format="AUTO",
                              export_image_quality=90, export_animations=True, export_animation_mode="ACTIONS", export_optimize_animation_size=True,
                              export_influence_nb=4, export_all_influences=False)
    only_show(OUT, [gear.LOOKS[0] + word for word in ("Near", "Far")])
    say(f"{OUT}: {os.path.getsize(OUT) / 1e6:.1f} MB")
    if WORK:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(WORK, "game.blend"), copy=True)


main()
