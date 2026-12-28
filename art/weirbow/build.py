"""Builds the high-detail Weirbow and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend [--from OLD.blend [WHO.]SECTION...] [--only WHO...]
or:  blender -b --factory-startup -P build.py -- OUT.blend --rest OLD.blend

With `--from` only some sections are built, for all or for one of them, and the rest is taken from an
older file. `--only` leaves the others out. `--rest` makes what the game's model is derived from: look A in
the pose of its skeleton, with the hands and the gear of the other looks. The rest is taken from the older file.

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

WHO = {"A": ("A", "ready"), "B": ("B", "stand"), "C": ("C", "reach"), "D": ("D", "lean"), "Drawn": ("A", "drawn")}  # Look and pose.
made = []  # Parts, and where they go: collection, material, name and matrix of each object.
section = who = None
# These come with more faces than their shapes need. What share of them is left?
THIN = {"Hand": .44, "Head": .40, "Boot": .30, "Sole": .30, "Welt": .30, "Cuirass": .30, "Shell": .30, "Lames": .4, "Cap": .30, "Shin": .30, "Pot": .4, "Bracer": .3, "Hood": .34, "Skirt": .30,
        "Coat": .24, "Trouser": .22, "Sleeve": .45, "Creel": .60, "Duck": .5, "BowUpperSilk": .4, "BowLowerSilk": .4, "Cuff": .6, "Gear": .5}
SMOOTH = {"Point", "Plate", "Gold", "Soot", "Horn", "PaleHorn"}
_solid, _legs = {}, {}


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
        new = [np.vstack(p.v) for p, places, _ in made if places[0][2] == f"{who} {name}" and places[0][3] is None and p.v]
        shared = [(np.vstack(p.v), m) for p, places, _ in made for _, _, called, m in places if called == f"{who} {name}" and m is not None and p.v]
        ob = bpy.data.objects.get(f"{who} {name}")
        if shared:
            v, m = shared[0]
            found.append(v @ m[:3, :3].T + m[:3, 3])
        elif new:
            found += new
        elif ob:
            v = np.empty(len(ob.data.vertices) * 3, np.float32)
            ob.data.vertices.foreach_get("co", v)
            m = np.array(ob.matrix_world)
            found.append(v.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3])
    return np.concatenate(found)


def solid():
    import garb
    if who not in _solid:
        _solid[who] = garb.solid_body()
    return _solid[who]


# --- What each of them wears, in their own stance ------------------------------------

def make_boots():
    import marshboots
    look = WHO[who][0]
    marshboots.feet(pair("Boot", "Hide" + look), pair("Welt", "Welt"), pair("Sole", "CorkSole"), pair("BootCord", "Tarred"))
    marshboots.cuffs(pair("Cuff", "Fleece"), pair("CuffStrap", "Strap"))
    _legs[who] = marshboots.trousers(pair("Trouser", "Trouser" + look), solid())


def make_coat():
    import garb
    import marshboots
    if who not in _legs:  # The boots are from an older file.
        _legs[who] = marshboots.trousers({s: Part("Trouser") for s in S.SIDES}, solid())
    garb.bodice(part("CoatIvory", "CoatIvory"), part("CoatTeal", "CoatTeal"), part("CoatEdge", "GoldCord"), part("CoatPegs", "PaleHorn"), part("CoatLoops", "Cord"))
    garb.skirts(part("SkirtIvory", "SkirtIvory"), part("SkirtTeal", "SkirtTeal"), [np.concatenate([cloud("Boot" + n, "Cuff" + n), legs]) for n, legs in zip(("Right", "Left"), _legs[who])])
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
    garb.strap(part("CapeStrap", "Strap", "Cape"), part("CapeStrapGold", "Gold", "Cape"), part("CapeStrapThread", "Thread", "Cape"), garb.STRAP, [cloud("Cape", "CapeBase", "CapeRim", "CoatIvory", "CoatTeal", "Belt")])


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


def along(way):
    """A matrix that turns +y along it."""
    x = np.cross(way, S.at(.1, .2, 1.))
    x /= np.linalg.norm(x)
    return np.stack([x, way, np.cross(x, way)], 1)


def arrow_frame():
    import bow
    return bow.arrow_frame() if S.HOLDS[1] == "string" else (S.ARROW[0], along(S.ARROW[1]))


def place_arrow(parts):
    from shapes import move
    at, turn = arrow_frame()
    for p in parts:
        move(p, turn, at)


def make_gear():
    """Something small of their own."""
    import garb
    import trinkets
    look = WHO[who][0]
    corks, dyed, line, steel, leather, wood, gold = [part("Gear" + m, m) for m in ("CorkFloat", "Silk", "Net", "Point", "Strap", "Plug", "Gold")]
    if look == "A":
        trinkets.floats(corks, dyed, line, leather)
        trinkets.knife(steel, wood, leather, gold)
    if look == "B":
        trinkets.duck(part("Duck", "Duck"), part("DuckEyes", "Horn"), part("DuckBill", "PaleHorn"), line, leather)
        trinkets.knife(steel, wood, leather, gold)
    if look == "C":
        trinkets.net(line, corks, leather)
    if look == "D":
        trinkets.coil(line, corks, steel, leather)
        trinkets.knife(steel, wood, leather, gold)
    garb.posed({p: 0 for p in (*(m[0] for m in made if m[2] == f"{who}.gear"),)})


FLAME = .800  # How far from the nock the fire of a burning arrow is.


def make_fire():
    """A burning arrow in the hand, and what flames there are. They go up, however someone stands."""
    import bow
    import creel
    import trinkets
    from shapes import move
    k = "Pitch Arrows"
    wood, silk, feathers, coals, iron = [part("Burning" + n, m, k) for n, m in (("Shaft", "Shaft"), ("Silk", "Silk"), ("Feathers", "Feather"), ("Head", "Coals"), ("Point", "Soot"))]
    at, turn = arrow_frame()
    if "quiver" in S.POSES[S.POSE]["right"]:  # It comes out of the quiver head first.
        way = -S.ARROW[1]
        at, turn = at + S.ARROW[1] * S.POSES[S.POSE]["right"]["reach"] - way * .50, along(way)
    bow.shaft(wood, silk, long=FLAME)
    bow.feathering(feathers, k=(-2., .02, .02), first=np.pi / 2)
    creel.firehead(coals, iron, FLAME + .010, 2.)
    for p in (wood, silk, feathers, coals, iron):
        move(p, turn, at)
    fire = part("Flames", "Flame", k)
    trinkets.blaze(fire, at + turn @ S.at(0, FLAME - .030, 0), .165, 6, 1, (-.10, -.25, 0))
    f, shift = creel.matrix()
    for i, c, way, x, own in creel.bunch(13, .070, 9):
        if i in (1, 6, 9):
            trinkets.blaze(fire, f @ (c + way * .150) + shift, .085, 3, 5 + i, (.0, -.25, 0))
    m = SPACES[who]["hips"]
    trinkets.blaze(fire, m[:3, :3] @ trinkets.fire_at() + m[:3, 3], .120, 6, 3, (.10, -.15, 0))


def make_straps():
    """The strap of the quiver again, over the breastplate."""
    import garb
    garb.strap(part("PlateStrap", "Strap", "Ford Plate"), part("PlateStrapGold", "Gold", "Ford Plate"), part("PlateStrapThread", "Thread", "Ford Plate"), garb.STRAP,
               [cloud("Cuirass", "CuirassStraps", "CoatIvory", "CoatTeal", "Belt", "Hood")])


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


def once_plate():
    import riverplate
    k = "Ford Plate"
    every = lambda space: {w: SPACES[w][space] for w in WHO}
    riverplate.body(shared("Cuirass", "Plate", every("fit"), k), shared("CuirassGold", "Gold", every("fit"), k), shared("CuirassStraps", "Strap", every("fit"), k))
    riverplate.shoulder(shared("Shell", "Plate", every("shoulder"), k), shared("ShellGold", "Gold", every("shoulder"), k))
    riverplate.lames(shared("Lames", "Plate", every("arm"), k), shared("LamesGold", "Gold", every("arm"), k), shared("LamesStrap", "Strap", every("arm"), k))
    both = lambda n, m: {s: shared(n + S.SIDES[s], m, every("shin" + S.SIDES[s]), k) for s in S.SIDES}
    riverplate.shins(both("Shin", "Plate"), both("ShinGold", "Gold"), both("ShinStraps", "Strap"))
    riverplate.cap(shared("Cap", "Plate", every("head"), k), shared("CapGold", "Gold", every("head"), k))


def once_pot():
    import trinkets
    spots = {w: SPACES[w]["hips"] for w in WHO}
    trinkets.pot(*(shared(n, m, spots, "Pitch Arrows") for n, m in (("Pot", "Gold"), ("PotChains", "Soot"), ("PotCoals", "Coals"), ("PotLoop", "Strap"))))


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
    import riverplate
    joints = {}
    for w, (look, pose) in WHO.items():
        S.take(pose, look)
        c = np.array([0, 0, S.BELT])
        f = S.frame_at(c)
        chest = matrix(*creel.matrix())
        SPACES[w] = dict(head=matrix(S.HEAD_FRAME, S.HEAD), chest=chest, hips=matrix(f, S.put(c) - f @ c), **{k: matrix(*m) for k, m in riverplate.spaces().items()})
        g = S.BUILDS["A"][0]  # The plate is made for A, and is wider for the others.
        wide = np.diag([S.GIRTH / g, (.35 + .65 * S.GIRTH) / (.35 + .65 * g), 1.])
        c = S.at(0, -.014, 0)
        SPACES[w]["fit"] = chest @ matrix(wide, c - wide @ c)
        b = S.BOW
        joints[w] = dict(hips=S.put([0, -.018, .96]), chest=S.put([0, -.02, 1.27]), neck=S.put([0, -.028, 1.50]), head=S.HEAD, bow=b.grip, bow_frame=b.frame, draw=b.draw,
                         tips=[b.world([0, b.tip[0], e * b.tip[1]]) for e in (1, -1)], nock=b.world(b.nock),
                         **{n + S.SIDES[s]: getattr(S, n.upper())[s] for n in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist") for s in S.SIDES})
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else [plain(x) for x in v] if isinstance(v, list) else v
    bpy.context.scene["joints"] = json.dumps({w: {k: plain(v) for k, v in j.items()} for w, j in joints.items()})
    bpy.context.scene["spaces"] = json.dumps({w: {k: v.tolist() for k, v in m.items()} for w, m in SPACES.items()})


def thin(ob, name):
    """Takes out the faces that don't change its shape."""
    share = [v for k, v in THIN.items() if name.startswith(k)]
    if not share or len(ob.data.polygons) < 4000:
        return
    m = ob.modifiers.new("Thin", "DECIMATE")
    m.ratio = share[0]
    old, called = ob.data, ob.data.name
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    ob.modifiers.clear()
    ob.data = new
    bpy.data.meshes.remove(old)
    new.name = called


def main():
    global section, who
    words = sys.argv[sys.argv.index("--") + 1:]
    out, old, chosen = words[0], None, None
    if "--only" in words:
        i = words.index("--only")
        for w in set(WHO) - set(words[i + 1:]):
            del WHO[w]
        words = words[:i]
    if "--rest" in words:
        S.BUILDS.update({look: S.BUILDS["A"] for look in S.BUILDS})
        del WHO["Drawn"]
        WHO.update({look: (look, "rest") for look in WHO})
        words = [out, "--from", words[words.index("--rest") + 1], "A.*", *(f"{look}.{s}" for look in "BCD" for s in ("hands", "gear"))]
    if "--from" in words:
        i = words.index("--from")
        old, chosen = words[i + 1], words[i + 2:]
        bpy.ops.wm.open_mainfile(filepath=old)
    wanted = lambda w, s: chosen is None or s in chosen or f"{w}.{s}" in chosen or f"{w}.*" in chosen
    for ob in list(bpy.data.objects):
        w, _, s = ob.get("section", ".").partition(".")
        gone = ob.name.split()[0] not in WHO or (w != "all" and WHO[w][1] == "rest")
        if not s or wanted(w, s) or gone:
            bpy.data.objects.remove(ob)
    for m in list(bpy.data.materials):
        m.name = "old " + m.name
    spaces()
    S.take("ready", "A")
    for section in [s for s in ONCE if wanted("all", s)]:
        ONCE[section]()
        say("made " + section)
    for w, (look, pose) in WHO.items():
        who = w
        for section in [s for s in SECTIONS if wanted(w, s)]:
            S.take(pose, look)
            SECTIONS[section]()
            say(f"made {w}.{section}")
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
                thin(ob, called.split()[-1])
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
    for m in sorted(bpy.data.meshes, key=lambda m: -len(m.polygons))[:30]:
        say(f"  {m.name}: {len(m.polygons):,}")
    say(f"{sum(len(m.polygons) for m in bpy.data.meshes):,} faces in all")
    first = "Look A" if "Look A" in bpy.data.collections else scene.collection.children[0].name
    for layer in bpy.context.view_layer.layer_collection.children:  # The file opens on one plain soldier.
        layer.exclude = layer.name not in (first, first + " Cape", first + " Arrows")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    say("saved")


main()
