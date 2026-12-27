"""Builds the high-detail Bridgeward and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend [--from OLD.blend SECTION...]

With `--from` only some sections are built, and the rest is taken from an older file.

Metres. They look along +Y, which glTF export turns into Bevy's forward, -Z. The cloth is
simulated, and everything else is generated: no outside assets. A soldier is the collection
"Common", one "Look", and "Sword" or "River Steel". "Ford Plate" can be added to any of them.
The file opens with the others switched off.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
sys.path.append(os.path.join(os.path.dirname(HERE), "fordwright"))  # For `cloth`.
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import matter  # noqa: E402
import stance as S  # noqa: E402
from kit import Part, say  # noqa: E402
from shapes import move  # noqa: E402

made = []  # Parts, what they are made of, and which collection they go in.
section = None
SMOOTH = {"Steel", "Iron", "Blade", "RiverSteel", "Plate", "Brass"}


def part(name, material, where="Common"):
    """`where` may be several collections, with the material that it has in each."""
    p = Part(name)
    made.append((p, where if isinstance(where, dict) else {where: material}, section))
    return p


def pair(name, material, where="Common"):
    return {s: part(name + S.SIDES[s], material, where) for s in S.SIDES}


def make_boots():
    import boots
    boots.build(pair("Boot", "Boot"), pair("Sole", "Sole"), pair("SoleNails", "Iron"), pair("BootBuckles", "Brass"))


def make_cloth():
    import coat
    solid = coat.solid_body()
    legs = coat.trousers(pair("Trouser", "Wool"), solid)
    coat.sleeves(pair("Sleeve", "Teal"), pair("Cuff", "Ivory"), solid)
    coat.skirts(part("Skirts", "Coat"), part("Shirt", "Linen"), legs)
    coat.body(part("Coat", "Coat"), part("CoatClasps", "Brass"))
    coat.collar(part("Collar", "Teal"), part("CollarEdge", "Ivory"))
    mail = [{0: part("Mantle" + name, material), **pair("MailSleeve" + name, material)} for name, material in (("Base", "MailBase"), ("", "Mail"), ("Edge", "MailBrass"))]
    coat.mail(*mail, solid)


def in_place(first):
    """Moves what was made since then from the head's space to where the head is."""
    for p, *_ in made[first:]:
        move(p, S.HEAD_FRAME, S.HEAD)


def make_arms():
    import hands
    hands.build(pair("Hand", None, {"Look " + name: "Skin" + name for name in "ABCD"}))


def make_shield():
    import shield
    parts = {n: part("Shield" + n, m) for n, m in (("Back", "Boards"), ("Iron", "Iron"), ("Brass", "Brass"), ("Leather", "Leather"), ("Pad", "PaleLeather"))}
    shield.build(parts)
    shield.face(part("ShieldFace", None, {"Look " + name: "ShieldFace" + name for name in "ABCD"}))


def make_swords():
    import sword
    sword.plain(part("Blade", "Blade", "Sword"), part("Hilt", "Iron", "Sword"), part("Grip", "Leather", "Sword"))
    sword.river(part("RiverBlade", "RiverSteel", "River Steel"), part("RiverHilt", "Brass", "River Steel"), part("RiverGrip", "Teal", "River Steel"), part("RiverWire", "Brass", "River Steel"))


def make_belt():
    import belt
    belt.build(part("Belt", "Leather"), part("BeltBrass", "Brass"), part("Scabbard", "PaleLeather"), part("Pouch", "PaleLeather"))
    belt.key(part("Key", "Iron", "Look A"), part("KeyRing", "Brass", "Look A"))
    belt.rope(part("ThrowLine", "Rope", "Look B"), part("ThrowLineStrap", "Leather", "Look B"))
    belt.horn(part("Horn", "Bone", "Look C"), part("HornBrass", "Brass", "Look C"))
    belt.scarf(part("Scarf", "Ivory", "Look D"))


def make_plates():
    import plates
    where = "Ford Plate"
    plates.body(part("Breastplate", "Plate", where), part("BreastplateTrim", "Brass", where), part("BreastplateStraps", "Leather", where))
    plates.shoulders(pair("ShoulderPlate", "Plate", where), pair("ShoulderPlateTrim", "Brass", where))
    plates.legs(pair("Greave", "Plate", where), pair("GreaveTrim", "Brass", where), pair("GreaveStraps", "Leather", where))


def make_heads():
    import faces
    first = len(made)
    for name, how in faces.LOOKS.items():
        where = "Look " + name
        face = faces.Face(**how)
        hair = part("Hair" + name, "Hair" + name, where)
        face.build(part("Head" + name, "Skin" + name, where), part("Eyes" + name, "Eye" + name, where), hair)
        say("face " + name)
    in_place(first)
    faces.braid(part("Braid", "HairB", "Look B"), .0155)


def make_helm():
    import helm
    first = len(made)
    steel, brass = part("Helmet", "Steel"), part("HelmetBrass", "Brass")
    helm.build(part("Cap", "Cap"), steel, brass, part("ChinStrap", "Leather"))
    for name, color, tall in (("A", "EnamelIvory", 1.22), ("B", "EnamelTeal", 1.22), ("C", "EnamelIvory", 1.22), ("D", "EnamelTeal", .78)):
        where = "Look " + name
        helm.Fin(tall).build(part("Crest" + name, color, where), part("CrestBrass" + name, "Brass", where), part("CrestTail", "Horsehair", where) if name == "C" else None)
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
    for section in chosen:
        SECTIONS[section]()
    scene, materials = bpy.context.scene, {}

    def material(name):
        if name not in materials:
            materials[name] = matter.make(name)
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
        layer.exclude = layer.name not in ("Common", "Look A", "Sword")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    say("saved")


main()
