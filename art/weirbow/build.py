"""Builds the high-detail Weirbow and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend [--from OLD.blend [WHO.]SECTION...] [--only WHO...]

With `--from` only some sections are built, for all or for one of them, and the rest is taken from an
older file. `--only` leaves the others out.

Metres. They look along +Y, which glTF export turns into Bevy's forward, -Z. The cloth is simulated, and
everything else is generated: no outside assets.

There are four looks, A to D, each with a face, a build, a stance and gear of their own, and "Drawn",
which is look A at full draw. Each is a collection. Beside it stand "... Cape" or "... Ford Plate", and
"... Arrows" or "... Pitch Arrows": a soldier has one of either pair. The file opens on look A.
Heads and quivers are made once, in a space of their own, and put in place by their objects: `spaces` in
the scene has the matrices, and `joints` the joints and the bow of every stance, for a skeleton.
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
# Its own modules come first. `shapes`, `faces` and `matter` are the Bridgeward's, `cloth` the Fordwright's, and `heads`, `scales` and `stuff` the Reedguard's.
sys.path[:0] = [ART, HERE]
sys.path += [os.path.join(ART, "bridgeward"), os.path.join(ART, "fordwright"), os.path.join(ART, "reedguard")]
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

import hues  # noqa: E402
import stance as S  # noqa: E402
from kit import Part, say  # noqa: E402

WHO = {"A": ("A", "ready"), "Drawn": ("A", "drawn")}  # Look and pose.
made = []  # Parts, and where they go: collection, material, name and matrix of each object.
section = who = None
SMOOTH = {"Point", "Plate", "Gold", "Soot", "Horn", "PaleHorn"}
_solid = {}


def group(kind=""):
    """The collection of the one that is being made. `kind` is one of its choices."""
    return (("Drawn" if who == "Drawn" else "Look " + who) + " " + kind).strip()


def part(name, material, kind=""):
    p = Part(f"{who} {name}")
    made.append((p, [(group(kind), material, f"{who} {name}", None)], f"{who}.{section}"))
    return p


def pair(name, material, kind=""):
    return {s: part(name + S.SIDES[s], material, kind) for s in S.SIDES}


def cloud(*names):
    """The points of parts of the same soldier, made now or in the older file."""
    found = []
    for name in names:
        new = [np.vstack(p.v) for p, places, _ in made if places[0][2] == f"{who} {name}" and p.v]
        ob = bpy.data.objects.get(f"{who} {name}")
        if new:
            found += new
        elif ob:
            v = np.empty(len(ob.data.vertices) * 3, np.float32)
            ob.data.vertices.foreach_get("co", v)
            found.append(v.reshape(-1, 3).astype(float))
    return np.concatenate(found)


def solid():
    import garb
    if who not in _solid:
        _solid[who] = garb.solid_body()
    return _solid[who]


# --- What each of them wears, in their own stance ------------------------------------

def make_boots():
    import marshboots
    marshboots.feet(pair("Boot", "Hide"), pair("Welt", "Welt"), pair("Sole", "CorkSole"), pair("BootCord", "Tarred"))
    marshboots.cuffs(pair("Cuff", "Fleece"), pair("CuffStrap", "Strap"))
    marshboots.trousers(pair("Trouser", "Trouser"), solid())


def make_coat():
    import garb
    garb.bodice(part("CoatIvory", "CoatIvory"), part("CoatTeal", "CoatTeal"), part("CoatEdge", "GoldCord"), part("CoatPegs", "PaleHorn"), part("CoatLoops", "Cord"))
    garb.skirts(part("SkirtIvory", "SkirtIvory"), part("SkirtTeal", "SkirtTeal"), [cloud("TrouserRight", "BootRight", "CuffRight"), cloud("TrouserLeft", "BootLeft", "CuffLeft")])
    garb.belt(part("Belt", "Belt"), part("BeltGold", "Gold"), part("BeltThread", "Thread"))


def make_sleeves():
    import garb
    garb.sleeves(part("SleeveLeft", "SleeveIvory"), part("SleeveRight", "SleeveTeal"), part("SleeveRoll", "SleeveTeal"), solid())
    garb.bracer(part("Bracer", "Bracer"), part("BracerPlate", "PaleHorn"), part("BracerLace", "Cord"), part("BracerGold", "Gold"))


def make_hands():
    import grasp
    skin = "Skin" + WHO[who][0]
    grasp.build(pair("Hand", skin), part("Tab", "Tab"), part("TabCord", "Tarred"))


def make_hood():
    import hood
    hood.cloth(part("Hood", "Hood"), part("HoodRim", "HoodRim"), part("HoodCord", "GoldCord"), part("HoodThread", "Thread"))


def make_cape():
    import garb
    import plumage
    plumage.cape(part("Cape", "Feather", "Cape"), part("CapeBase", "CapeBase", "Cape"), part("CapeRim", "SleeveTeal", "Cape"), part("CapeCord", "GoldCord", "Cape"), solid(), cloud("Hood"))
    garb.strap(part("CapeStrap", "Strap", "Cape"), part("CapeStrapGold", "Gold", "Cape"), part("CapeStrapThread", "Thread", "Cape"), STRAP, [cloud("Cape", "CapeBase", "CapeRim", "CoatIvory", "CoatTeal", "Belt")])


# From the mouth of the quiver over the right shoulder, across the chest, round the left hip and back.
STRAP = [(.128, -.158, 1.470), (.128, -.095, 1.512), (.122, -.020, 1.532), (.112, .055, 1.490), (.080, .112, 1.400), (.010, .125, 1.280), (-.075, .108, 1.165), (-.140, .040, 1.095),
         (-.158, -.040, 1.070), (-.140, -.115, 1.058)]


def make_bow():
    import bow
    parts = {name: part("Bow" + name, m) for name, m in (("Upper", "Willow"), ("UpperHorn", "Horn"), ("UpperSilk", "Silk"), ("UpperGold", "Gold"), ("UpperTip", "Horn"),
                                                       ("Lower", "Willow"), ("LowerHorn", "Horn"), ("LowerSilk", "Silk"), ("LowerGold", "Gold"), ("LowerTip", "Horn"),
                                                       ("Grip", "EelSkin"), ("GripGold", "Gold"), ("GripPlate", "PaleHorn"), ("String", "Bowstring"), ("StringServing", "Serving"))}
    for end, name in ((1, "Upper"), (-1, "Lower")):
        bow.limb(end, *(parts[name + x] for x in ("", "Horn", "Silk", "Gold", "Tip")))
    bow.grip(parts["Grip"], parts["GripGold"], parts["GripPlate"])
    bow.string(parts["String"], parts["StringServing"])
    bow.in_place(parts.values(), {})
    arrow = [part(n, m, "Arrows") for n, m in (("ArrowShaft", "Shaft"), ("ArrowSilk", "Silk"), ("ArrowFeathers", "Feather"), ("ArrowPoint", "Point"), ("ArrowGold", "Gold"))]
    bow.shaft(arrow[0], arrow[1])
    bow.feathering(arrow[2], k=(-2., .02, .02), first=np.pi / 2)
    bow.broadhead(arrow[3], arrow[4])
    place_arrow(arrow)


def place_arrow(parts):
    import bow
    from shapes import move
    at, turn = bow.arrow_frame() if S.HOLDS[1] == "string" else S.ARROW
    for p in parts:
        move(p, turn, at)


# --- What is made once ----------------------------------------------------------------

def shared(name, material, spots, kind=""):
    """A part in a space of its own, with an object for each of `spots`: who has it."""
    p = Part(name)
    places = []
    for w, matrix in spots.items():
        c = ("Drawn" if w == "Drawn" else "Look " + w) + (" " + kind if kind else "")
        places.append((c, material(w) if callable(material) else material, f"{w} {name}", matrix))
    made.append((p, places, "all." + section))
    return p


def matrix(turn, shift):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = turn, shift
    return m


SPACES = {}  # Of each soldier: where the head's space is, and the upright trunk's at the chest and at the hips.


def once_heads():
    import visages
    for look, how in visages.LOOKS.items():
        spots = {w: SPACES[w]["head"] for w, (l, _) in WHO.items() if l == look}
        if spots:
            visages.Fowler(**how).build(shared("Head" + look, "Skin" + look, spots), shared("Eyes" + look, "Eye" + look, spots), shared("Hair" + look, "Hair" + look, spots))
            say("face " + look)


def once_bills():
    import hood
    spots = {w: SPACES[w]["head"] for w in WHO}
    hood.bill(shared("Bill", "Bill", spots), shared("BillUnder", "BillUnder", spots), shared("BillRim", "Gold", spots), shared("BillThread", "Thread", spots))
    hood.crest(shared("Plumes", "Feather", spots), shared("PlumeKnob", "Gold", spots))


def once_quiver():
    import creel
    spots = {w: SPACES[w]["chest"] for w in WHO}
    names = (("Creel", "Wicker"), ("CreelTeal", "WickerTeal"), ("CreelRope", "Rope"), ("CreelLining", "Lining"), ("CreelPlug", "Plug"), ("CreelLeather", "Strap"), ("CreelGold", "Gold"))
    creel.basket(*(shared(n, m, spots) for n, m in names))
    creel.arrows(*(shared(n, m, spots, "Arrows") for n, m in (("QuiverShafts", "Shaft"), ("QuiverSilk", "Silk"), ("QuiverFeathers", "Feather"))))
    creel.pitch_arrows(*(shared(n, m, spots, "Pitch Arrows") for n, m in (("FireShafts", "Shaft"), ("FirePoints", "Soot"), ("FireHeads", "Coals"), ("FireCollar", "Soot"))))


SECTIONS = {name[5:]: f for name, f in list(globals().items()) if name.startswith("make_")}
ONCE = {name[5:]: f for name, f in list(globals().items()) if name.startswith("once_")}


def spaces():
    import creel
    joints = {}
    for w, (look, pose) in WHO.items():
        S.take(pose, look)
        c = np.array([0, 0, S.BELT])
        f = S.frame_at(c)
        SPACES[w] = dict(head=matrix(S.HEAD_FRAME, S.HEAD), chest=matrix(*creel.matrix()), hips=matrix(f, S.put(c) - f @ c))
        b = S.BOW
        joints[w] = dict(hips=S.put([0, -.018, .96]), chest=S.put([0, -.02, 1.27]), neck=S.put([0, -.028, 1.50]), head=S.HEAD, bow=b.grip, bow_frame=b.frame, draw=b.draw,
                         tips=[b.world([0, b.tip[0], e * b.tip[1]]) for e in (1, -1)], nock=b.world(b.nock),
                         **{n + S.SIDES[s]: getattr(S, n.upper())[s] for n in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist") for s in S.SIDES})
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else [plain(x) for x in v] if isinstance(v, list) else v
    bpy.context.scene["joints"] = json.dumps({w: {k: plain(v) for k, v in j.items()} for w, j in joints.items()})
    bpy.context.scene["spaces"] = json.dumps({w: {k: v.tolist() for k, v in m.items()} for w, m in SPACES.items()})


def main():
    global section, who
    words = sys.argv[sys.argv.index("--") + 1:]
    out, old, chosen = words[0], None, None
    if "--only" in words:
        i = words.index("--only")
        for w in set(WHO) - set(words[i + 1:]):
            del WHO[w]
        words = words[:i]
    if "--from" in words:
        i = words.index("--from")
        old, chosen = words[i + 1], words[i + 2:]
        bpy.ops.wm.open_mainfile(filepath=old)
    wanted = lambda w, s: chosen is None or s in chosen or f"{w}.{s}" in chosen or f"{w}.*" in chosen
    for ob in list(bpy.data.objects):
        w, _, s = ob.get("section", ".").partition(".")
        if not s or wanted(w, s) or (w != "all" and w not in WHO):
            bpy.data.objects.remove(ob)
    for m in list(bpy.data.materials):
        m.name = "old " + m.name
    spaces()
    for w, (look, pose) in WHO.items():
        who = w
        for section in [s for s in SECTIONS if wanted(w, s)]:
            S.take(pose, look)
            SECTIONS[section]()
            say(f"made {w}.{section}")
    for section in [s for s in ONCE if wanted("all", s)]:
        ONCE[section]()
        say("made " + section)
    scene, materials = bpy.context.scene, {}

    def material(name):
        if name not in materials:
            materials[name] = hues.make(name)
        return materials[name]

    for ob in list(bpy.data.objects):  # From the older file.
        ob.material_slots[0].link = "OBJECT"
        ob.material_slots[0].material = material(ob["material"])
        if ob.get("space"):  # The stance may have changed.
            ob.matrix_world = Matrix(SPACES[ob.name.split()[0]][ob["space"]].tolist())
    for p, places, of in made:
        if not p.v:
            continue
        mesh = None
        for where, name, called, place in places:  # One mesh for all who have it.
            if mesh is None:
                ob = p.build(material(name))
                mesh = ob.data
                scene.collection.objects.unlink(ob)
                if name in SMOOTH:
                    mesh.set_sharp_from_angle(angle=np.radians(40))
            else:
                ob = bpy.data.objects.new(called, mesh)
            ob.name = called
            ob.material_slots[0].link = "OBJECT"
            ob.material_slots[0].material = material(name)
            ob["section"], ob["material"] = of, name
            if place is not None:
                ob.matrix_world = Matrix(place.tolist())
                w = called.split()[0]
                ob["space"] = next(k for k, m in SPACES[w].items() if m is place)
            if where not in bpy.data.collections:
                scene.collection.children.link(bpy.data.collections.new(where))
            bpy.data.collections[where].objects.link(ob)
    for c in [c for c in scene.collection.children if not c.objects]:
        bpy.data.collections.remove(c)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    for c in sorted(scene.collection.children, key=lambda c: c.name):
        say(f"{c.name}: {sum(len(o.data.polygons) for o in c.objects):,} faces")
    say(f"{sum(len(m.polygons) for m in bpy.data.meshes):,} faces in all")
    first = "Look A" if "Look A" in bpy.data.collections else scene.collection.children[0].name
    for layer in bpy.context.view_layer.layer_collection.children:  # The file opens on one plain soldier.
        layer.exclude = layer.name not in (first, first + " Cape", first + " Arrows")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    say("saved")


main()
