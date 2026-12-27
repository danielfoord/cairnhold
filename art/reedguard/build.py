"""Builds the high-detail Reedguard and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend [--from OLD.blend SECTION...]

With `--from` only some sections are built, and the rest is taken from an older file.

Metres. They look along +Y, which glTF export turns into Bevy's forward, -Z. The cloth is
simulated, and everything else is generated: no outside assets. A soldier is the collection
"Common", one "Look", "Plain Head" or "River Steel", and "Cape" or "Ford Plate". The file opens
with the others switched off.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
# Its own modules come first. `shapes`, `faces`, `hands` and `matter` are the Bridgeward's, and `cloth` the Fordwright's.
sys.path[:0] = [ART, HERE]
sys.path += [os.path.join(ART, "bridgeward"), os.path.join(ART, "fordwright")]
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import stance as S  # noqa: E402
import stuff  # noqa: E402
from kit import Part, say  # noqa: E402
from shapes import move  # noqa: E402

made = []  # Parts, what they are made of, and which collection they go in.
section = None
SMOOTH = {"Steel", "Dull", "Iron", "Point", "RiverSteel", "Plate", "Brass", "EnamelIvory", "Lead"}
OPEN = ("Common", "Look A", "Plain Head", "Cape")


def part(name, material, where="Common"):
    """`where` may be several collections, with the material that it has in each."""
    p = Part(name)
    made.append((p, where if isinstance(where, dict) else {where: material}, section))
    return p


def pair(name, material, where="Common"):
    return {s: part(name + S.SIDES[s], material, where) for s in S.SIDES}


def cloud(*names):
    """The points of parts, made now or in the older file."""
    found = []
    for name in names:
        new = [np.vstack(p.v) for p, *_ in made if p.name == name and p.v]
        if new:
            found += new
        elif name in bpy.data.objects:
            v = np.empty(len(bpy.data.objects[name].data.vertices) * 3, np.float32)
            bpy.data.objects[name].data.vertices.foreach_get("co", v)
            found.append(v.reshape(-1, 3).astype(float))
    return np.concatenate(found)


def in_place(first):
    """Moves what was made since then from the head's space to where the head is."""
    for p, *_ in made[first:]:
        move(p, S.HEAD_FRAME, S.HEAD)


def make_waders():
    import cloak
    import waders
    waders.build(pair("Foot", "Foot"), pair("Sole", "Sole"), pair("SoleNails", "Iron"), pair("Winding", "Linen"), pair("WindingCord", "Tarred"), pair("FootStrap", "Leather"), pair("FootBuckle", "Brass"))
    waders.legs(pair("Wader", "Wader"), pair("Garter", "Leather"), pair("GarterBuckle", "Brass"), cloak.solid_body())


def make_coat():
    import cloak
    solid = cloak.solid_body()
    under = cloak.skirts(part("Skirt", "Skirt"), [cloud("WaderRight"), cloud("WaderLeft")], part("SkirtPatch", "OldLinen"), part("SkirtThread", "Tarred"))
    cloak.coat(part("Scales", "Scale"), part("ScalesSteel", "Dull"), part("ScalesBrass", "Brass"), part("ScalesBase", "ScaleBase"), under)
    cloak.sleeves(pair("Sleeve", "Sleeve"), solid)
    cloak.arms(pair("ArmScales", "Scale"), pair("ArmScalesSteel", "Dull"), pair("ArmScalesBase", "ScaleBase"), solid)
    cloak.mantle(part("ShoulderScales", "Scale"), part("ShoulderScalesSteel", "Dull"), part("ShoulderScalesBase", "ScaleBase"), solid)
    cloak.collar(part("Collar", "Collar"), part("CollarLace", "Cord"))
    cloak.bracers(pair("Bracer", "Bracer"), pair("BracerLace", "Cord"), pair("BracerBrass", "Brass"))


def make_cape():
    import cloak
    cloak.cape(part("Cape", "Cape", "Cape"), part("CapeCollar", "Cowl", "Cape"), part("CapePins", "Brass", "Cape"), part("CapeCord", "Cord", "Cape"), part("CapePatch", "TealCloth", "Cape"), part("CapeThread", "Cord", "Cape"), cloak.solid_body())


def make_arms():
    import fists
    fists.build(pair("Hand", None, {"Look " + name: "Skin" + name for name in "ABCD"}))


def make_shield():
    import leafshield
    leafshield.build(*(part("Shield" + n, m) for n, m in (("Back", "Boards"), ("Brass", "Brass"), ("Iron", "Iron"), ("Leather", "Leather"), ("Pad", "PaleLeather"), ("Loop", "Cord"))))
    leafshield.face(part("ShieldFace", None, {"Look " + name: "Leaf " + name for name in "ABCD"}))


def make_pike():
    import pike
    pike.pole(part("Pole", "Ash"), part("PoleIron", "Iron"), part("PoleBrass", "Brass"), part("PoleWinding", "Bulrush"), part("PoleGrip", "Leather"), part("PoleCord", "Tarred"))
    pike.plain(part("PikeHead", "Point", "Plain Head"), part("PikeCollar", "Brass", "Plain Head"))
    pike.river(part("RiverHead", "RiverSteel", "River Steel"), part("RiverCollar", "Brass", "River Steel"))


def make_belt():
    import gear
    gear.belt(part("Belt", "Leather"), part("BeltBrass", "Brass"), part("Pouch", "PaleLeather"))
    a, b, c, d = ("Look " + x for x in "ABCD")
    gear.knife(part("ReedKnife", "Point", a), part("ReedKnifeHandle", "Ash", a), part("ReedKnifeLoop", "Leather", a), part("ReedKnifeBrass", "Brass", a))
    gear.lead(part("LeadLine", "Rope", b), part("LeadWeight", "Lead", b), part("LeadRags", "TealCloth", b), part("LeadLoop", "Leather", b))
    gear.pipes(part("Pipes", "Reed", c), part("PipesCord", "Tarred", c), part("PipesLoop", "Leather", c))
    gear.gourd(part("Gourd", "Gourd", d), part("GourdCork", "Cork", d), part("GourdNet", "Cord", d), part("GourdLoop", "Leather", d))


def make_plates():
    import fordplate
    where = "Ford Plate"
    fordplate.body(part("Breastplate", "Plate", where), part("BreastplateTrim", "Brass", where), part("BreastplateStraps", "Leather", where))
    fordplate.shoulders(pair("ShoulderPlate", "Plate", where), pair("ShoulderPlateTrim", "Brass", where))
    fordplate.thighs(pair("ThighPlate", "Plate", where), pair("ThighPlateTrim", "Brass", where), pair("ThighPlateStraps", "Leather", where), cloud("Skirt", "Scales", "ScalesBrass"))


def make_strap():
    import leafshield
    for where, over in (("Cape", ("Cape", "CapeCollar", "Scales", "ShoulderScales")), ("Ford Plate", ("Breastplate", "Scales", "ShoulderScales"))):
        leafshield.strap(part("ShieldStrap" + where.split()[-1], "Leather", where), part("ShieldStrapBrass" + where.split()[-1], "Brass", where), [cloud(*over)])


def make_heads():
    import heads
    first = len(made)
    for name, how in heads.LOOKS.items():
        where = "Look " + name
        face = heads.Veteran(**how)
        face.build(part("Head" + name, "Skin" + name, where), part("Eyes" + name, "Eye" + name, where), part("Hair" + name, "Hair" + name, where), part("EyePatch", "Black", where) if face.patch else None)
        say("face " + name)
    in_place(first)


def make_helm():
    import brim
    first = len(made)
    brim.build(part("Helmet", "Steel"), part("HelmetBrim", "EnamelIvory"), part("HelmetUnder", "Iron"), part("HelmetBrass", "Brass"), part("HelmetLining", "Cap"), part("ChinStrap", "Leather"))
    a, b, c, d = ("Look " + x for x in "ABCD")
    for where in (a, c):
        brim.band(part("HelmetBand" + where[-1], "Brass", where))
    brim.reeds(part("HelmetBadge", "Brass", a), part("HelmetBadgeDark", "BadgeDark", a))
    brim.wound(part("HelmetCloth", "TealCloth", b))
    brim.sprig(part("SprigStem", "Reed", c), part("SprigHead", "Bulrush", c), part("SprigLeaf", "ReedLeaf", c))
    brim.corded(part("HelmetCord", "Tarred", d), part("HelmetPatch", "Iron", d))
    in_place(first)
    say("helmet")


SECTIONS = {name[5:]: f for name, f in list(globals().items()) if name.startswith("make_")}


def main():
    global section
    words = sys.argv[sys.argv.index("--") + 1:]
    out, chosen = words[0], list(SECTIONS)
    if "--from" in words:
        i = words.index("--from")
        bpy.ops.wm.open_mainfile(filepath=words[i + 1])
        chosen = words[i + 2:]
        for ob in list(bpy.data.objects):
            if ob.get("section") in chosen or "section" not in ob:
                bpy.data.objects.remove(ob)
    else:
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)
    for m in list(bpy.data.materials):
        m.name = "old " + m.name
    for section in [name for name in SECTIONS if name in chosen]:
        SECTIONS[section]()
        say("made " + section)
    scene, materials = bpy.context.scene, {}

    def material(name):
        if name not in materials:
            materials[name] = stuff.make(name)
        return materials[name]

    for ob in list(bpy.data.objects):  # From the older file.
        ob.material_slots[0].material = material(ob["material"])
    for p, places, of in made:
        if not p.v:
            continue
        mesh = None
        for where, name in places.items():  # The same mesh, with another material in each.
            if mesh is None:
                ob = p.build(material(name))
                mesh = ob.data
                scene.collection.objects.unlink(ob)
            else:
                ob = bpy.data.objects.new(p.name, mesh)
            if len(places) > 1:
                ob.name = p.name + where[-1]
                ob.material_slots[0].link = "OBJECT"
                ob.material_slots[0].material = material(name)
            ob["section"], ob["material"] = of, name
            if name in SMOOTH:
                mesh.set_sharp_from_angle(angle=np.radians(40))
            if where not in bpy.data.collections:
                scene.collection.children.link(bpy.data.collections.new(where))
            bpy.data.collections[where].objects.link(ob)
    for c in [c for c in scene.collection.children if not c.objects]:
        bpy.data.collections.remove(c)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    for c in sorted(scene.collection.children, key=lambda c: c.name):
        say(f"{c.name}: {sum(len(o.data.polygons) for o in c.objects):,} faces")
    say(f"{sum(len(m.polygons) for m in bpy.data.meshes):,} faces in all")
    for layer in bpy.context.view_layer.layer_collection.children:  # The file opens on one plain soldier.
        layer.exclude = layer.name not in OPEN
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    say("saved")


main()
