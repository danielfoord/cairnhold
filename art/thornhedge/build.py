"""Builds the high-detail Thornhedge and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend [LOOK...]

Metres. It looks along +Y, which glTF export turns into Bevy's forward, -Z. Everything here is generated: no outside
assets. The file has a collection for each look, with a joint for whatever moves. Trunk, limbs, stake and armour are the
same meshes in all of them. `render.py` shows how to pick a look and its upgrades.

Joints, small shapes and some materials come from the Mossbound, and the rest of its materials from the Court.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.dirname(HERE)
sys.path[:0] = [HERE, ART, os.path.join(ART, "mossbound")]
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

import bark  # noqa: E402
import court  # noqa: E402
import head  # noqa: E402
import limbs  # noqa: E402
import relics  # noqa: E402
import stake  # noqa: E402
import stuff  # noqa: E402
import trunk  # noqa: E402
import woods  # noqa: E402
from hedge import berries, prickles, spine, sprays  # noqa: E402
from kit import Part, noise, rng, say, settle, slope, unit  # noqa: E402
from looks import LOOKS  # noqa: E402
from shapes import SIDES, at, begin, skin  # noqa: E402
from stance import stance  # noqa: E402

out, *wanted = sys.argv[sys.argv.index("--") + 1 :]
wanted = wanted or list(LOOKS)

# What each joint hangs from.
PARENTS = {"Hips": None, "Chest": "Hips", "Head": "Chest"} | {
    joint + side: parent if parent in ("Hips", "Chest") else parent + side
    for side in SIDES for joint, parent in (("Thigh", "Hips"), ("Shin", "Thigh"), ("Foot", "Shin"), ("UpperArm", "Chest"), ("Forearm", "UpperArm"), ("Hand", "Forearm"))} | {"Stake": "HandRight"}
SETS = ("BaseWeapon", "FlintEdges", "Ironbark")
SHARED = {}  # Name: joint, part, material, set.


def share(name, joint, material, only=""):
    """A part that all looks have. `only` is the set of gear it belongs to."""
    SHARED[name] = (joint, Part(name), material, only)
    return SHARED[name][1]


# --- Trunk and limbs --------------------------------------------------------

begin(100)
weave = share("Trunk", "Chest", "blackthorn")
stems = trunk.weave(weave)
young = trunk.crawlers(weave, 26) + trunk.binding(weave)
small = share("TrunkThorns", "Chest", "thorn")
prickles(small, stems, 420, .030, .115)
prickles(small, young, 210, .018, .045)
trunk.stubs(weave, share("Cuts", "Chest", "charred"), (
    ((-.36, .02, .66), (-.55, .35, .80), .11, .030), ((-.20, .08, .78), (-.20, .55, .75), .08, .036), ((.30, .12, .68), (.42, .60, .66), .10, .033), ((.46, -.12, .60), (.75, -.30, .62), .09, .028),
    ((.12, -.34, .74), (.10, -.80, .70), .10, .034), ((-.28, -.38, .60), (-.45, -.85, .40), .09, .030), ((.34, -.36, .42), (.60, -.85, .10), .08, .027), ((-.42, .16, .30), (-.75, .60, .10), .07, .026),
    ((.22, .26, .20), (.35, .90, -.05), .05, .024), ((-.08, .28, .36), (-.10, .95, .20), .05, .027)))
say("trunk")
begin(200)
pelvis = share("Hips", "Hips", "blackthorn")
small = share("HipThorns", "Hips", "thorn")
shape, stems = trunk.hips(pelvis, pelvis)
prickles(small, stems, 90, .025, .070)
trunk.fringe(share("Fringe", "Hips", "blackthorn"), small, shape)
say("hips")
for side, s in SIDES.items():
    for i, (joint, make) in enumerate((("UpperArm", limbs.upper_arm), ("Forearm", limbs.forearm), ("Hand", limbs.hand), ("Thigh", limbs.thigh), ("Shin", limbs.shin), ("Foot", limbs.foot))):
        begin(300 + i * 10 + s)
        make(share(joint + side, joint + side, "blackthorn"), share(f"{joint}Thorns{side}", joint + side, "thorn"), s)
begin(380)
for side in SIDES:  # Moss where it stays wet.
    for joint, count, much in (("Foot", 2600, lambda p: np.clip(noise(p, 14) - .45, 0, 1) * (p[:, 1] < .16)), ("Shin", 1500, lambda p: np.clip(noise(p, 10) - .42 - .9 * (p[:, 2] + .36), 0, 1))):
        p, n = skin(SHARED[joint + side][1])
        court.grow(share(f"Moss{joint}{side}", joint + side, "moss"), p, n, much, count, -.1, .008, .020, .0024, .8)
say("limbs")

# --- Stake and Ironbark -----------------------------------------------------

begin(400)
stake.shaft(share("Stake", "Stake", "briar"), share("StakeThorns", "Stake", "thorn"), share("StakeCord", "Stake", "bast"))
begin(410)
stake.hardened(share("HardenedPoint", "Stake", "charred", "BaseWeapon"), share("HardenedCord", "Stake", "bast", "BaseWeapon"))
begin(420)
stake.flint(share("Flint", "Stake", "flint", "FlintEdges"), share("FlintSplit", "Stake", "briar", "FlintEdges"), share("FlintPitch", "Stake", "earth", "FlintEdges"), share("FlintCord", "Stake", "bast", "FlintEdges"))
say("stake")
begin(500)
bark.wall(share("BarkWall", "Chest", "ironbark", "Ironbark"))
bark.breast(share("BarkBreast", "Chest", "ironbark", "Ironbark"))
for side, s in SIDES.items():
    begin(510 + s)
    bark.shoulder(share("BarkShoulder" + side, "Chest", "ironbark", "Ironbark"), s)
    bark.hip(share("BarkHip" + side, "Hips", "ironbark", "Ironbark"), s)
    bark.forearm(share("BarkForearm" + side, "Forearm" + side, "ironbark", "Ironbark"), share("BarkForearmCord" + side, "Forearm" + side, "bast", "Ironbark"), SHARED["Forearm" + side][1])
    bark.shin(share("BarkShin" + side, "Shin" + side, "ironbark", "Ironbark"), share("BarkShinCord" + side, "Shin" + side, "bast", "Ironbark"), SHARED["Shin" + side][1])
say("ironbark")

# --- What each look has of its own ------------------------------------------

SKIN = skin(weave)
MATERIAL = dict(Head="blackthorn", Bough="bough", HeadThorns="thorn", Bars="thorn", BoneBars="bone", Embers="ember", BackThorns="thorn", Bones="bone", BoneBriars="blackthorn", BlossomTwigs="blackthorn",
                BlossomThorns="thorn", Blossom="petals", Sloes="sloe", Haws="haw", Shoes="iron", Antler="horn", NestTwigs="bast", Eggs="egg",
                HeadTwigs="blackthorn", HeadTwigThorns="thorn", HeadBlossom="petals", **{f"Arm{what}{side}": of for side in SIDES for what, of in (("Twigs", "blackthorn"), ("TwigThorns", "thorn"), ("Blossom", "petals"))})
OWN = {}
for look_name in wanted:
    look = LOOKS[look_name]
    seed = look["seed"] * 1000
    joints = stance(**look["pose"])
    own = {}

    def put(name, joint="Chest", own=own):
        if name not in own:
            own[name] = (joint, Part(name), MATERIAL[name], "")
        return own[name][1]

    begin(seed)
    lines = head.skull(put("Head", "Head"))
    head.bough(put("Bough", "Head"), put("HeadThorns", "Head"), look)
    prickles(put("HeadThorns"), lines, 90, .018, .060)
    head.embers(put("Embers", "Head"), look["eyes"])
    if "bars" in look:
        head.bars_of_thorn(put("Bars", "Head"), put("Head"), look["bars"], look["across"])
    if "ribs_over" in look:
        head.bars_of_bone(put("BoneBars", "Head"), look["ribs_over"])
    if look.get("shut"):
        head.grown_shut(put("Head"), put("HeadThorns"))
    if look.get("crossed"):
        head.crossed(put("Head"), put("HeadThorns"))
    if "nest" in look:
        relics.nest(put("NestTwigs", "Head"), put("Eggs", "Head"), *look["nest"])
    for name in list(own):  # It is larger than its body calls for.
        own[name][1].v = [v * head.SIZE for v in own[name][1].v]
    p, n = skin(own["Head"][1])
    if look.get("beard"):  # Out of the crack, and down over its chin.
        on = np.flatnonzero((np.abs(p[:, 0]) < .13) & (p[:, 1] > .30) & (np.abs(p[:, 2] + .06) < .11) & (n[:, 1] > .2))
        sprays(put("HeadTwigs", "Head"), put("HeadTwigThorns", "Head"), put("HeadBlossom", "Head"), p[on], n[on], look["beard"], .05, .17, up=-.7)
    on = np.flatnonzero((p[:, 2] > .16) & (p[:, 1] < .22) & (n[:, 2] > .3) & (noise(p, 14) > .52))
    sprays(put("HeadTwigs", "Head"), put("HeadTwigThorns", "Head"), put("HeadBlossom", "Head"), p[on], n[on], look.get("crown", 24), .04, .11)
    begin(seed + 100)
    trunk.great_thorns(put("BackThorns"), trunk.fan(look.get("rays", 8), look.get("tilt", 0.)))
    begin(seed + 200)
    if "ribs" in look:
        relics.ribs(put("Bones"), put("BoneBriars"), *look["ribs"])
    held = []
    if "blade" in look:
        relics.shoulder_blade(put("Bones"), *look["blade"])
        p, way, up, size = look["blade"]
        held += relics.bound(put("BoneBriars"), at(*p) + unit(at(*way)) * .20 * size, up, .19, 4)
    if "skull" in look:
        relics.horse_skull(put("Bones"), *look["skull"])
        p, way, up, size = look["skull"]
        held += relics.bound(put("BoneBriars"), at(*p) + unit(at(*way)) * .17 * size, up, .17, 4)
    for a, b, r in look.get("bones", ()):
        relics.long_bone(put("Bones"), settle(trunk.body, at(*a), .06, 12), settle(trunk.body, at(*b), .06, 12), r)
    if "antler" in look:
        relics.cast_antler(put("Antler"), *look["antler"])
    for p, up in look.get("shoes", ()):
        p = settle(trunk.body, at(*p), .085, 12)
        away = slope(trunk.body, p[None])[0]  # Flat against the trunk.
        q = SKIN[0] - p
        high = q @ away
        p = p + away * max(0, high[(np.linalg.norm(q - high[:, None] * away, axis=1) < .070) & (np.abs(high) < .12)].max() - .002)  # On top of the stems there.
        relics.horseshoe(put("Shoes"), p, away, up)
        spine(put("BackThorns"), p - away * .06 + at(0, 0, .058), away + at(0, 0, .5), .12, .0085, bend=.1)
    if held:
        prickles(put("BlossomThorns"), held, 24, .018, .045)
    begin(seed + 300)
    p, n = SKIN
    much = np.zeros(len(p))
    for middle, reach in look["drifts"]:
        much = np.maximum(much, np.clip(1.15 - np.linalg.norm(p - at(*middle), axis=1) / reach, 0, 1))
    much = much * np.clip((noise(p, 11) - .30) * 4, .05, 1) * np.clip(n @ joints["Chest"][2, :3] * 1.6 + .5, 0, 1)
    i = rng.choice(len(p), 4000, p=much / much.sum())
    twigs, prickle, bloom = put("BlossomTwigs"), put("BlossomThorns"), put("Blossom")
    sprays(twigs, prickle, bloom, p[i], n[i], look["blossom"], .05, .15, full=1.)
    sprays(twigs, prickle, bloom, p[i], n[i], look["blossom"] // 4, .16, .32, full=.75)
    for side, count in look["arms"].items():
        q, m = skin(SHARED["UpperArm" + side][1])
        w = m @ joints["UpperArm" + side][:3, :3].T
        on = np.flatnonzero((w[:, 2] > .15) & (q[:, 2] > -.22) & (noise(q, 13) > .48))
        sprays(*[put(f"Arm{what}{side}", "UpperArm" + side) for what in ("Twigs", "TwigThorns", "Blossom")], q[on], m[on], count, .05, .15)
    say(look_name, "blossom")
    begin(seed + 400)
    if look.get("sloes"):
        away = (much < .05) & (n[:, 2] > -.4)
        berries(put("Sloes"), twigs, p[away], n[away], look["sloes"], 6, .0135)
    if look.get("haws"):
        away = (much < .3) & (n[:, 2] > -.2) & (noise(p, 9) > .5)
        berries(put("Haws"), twigs, p[away], n[away], look["haws"], 9, .0105, hang=.055, spread=.022)
    OWN[look_name] = (own, joints)
    say(look_name)

# --- Into Blender ----------------------------------------------------------

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
for group in list(bpy.data.collections):
    bpy.data.collections.remove(group)
MATERIALS = dict(blackthorn=woods.blackthorn(), briar=woods.briar(), thorn=woods.thorn(), petals=woods.petals(), sloe=woods.sloe(), haw=woods.haw(), charred=woods.charred(), horn=court.horn(), bough=woods.bough(), moss=woods.moss(), egg=woods.egg_blue(), iron=court.metal("Iron", (.130, .120, .115), (.062, .024, .012), .58), flint=woods.flint(), ironbark=woods.ironbark(),
                 bone=stuff.bone(), bast=stuff.bast(), earth=stuff.earth(), ember=stuff.ember())
scene = bpy.context.scene


def mesh_of(part, material, name):
    """Builds a part, and keeps only its mesh."""
    part.name = name
    ob = part.build(MATERIALS[material])
    mesh = ob.data
    bpy.data.objects.remove(ob)
    return mesh


meshes = {name: mesh_of(part, material, name) for name, (_, part, material, _) in SHARED.items() if part.count}
for n, look_name in enumerate(wanted):
    own, joints = OWN[look_name]
    whole = bpy.data.collections.new(look_name)
    scene.collection.children.link(whole)
    sets = {"": whole}
    for name in SETS:
        sets[name] = bpy.data.collections.new(f"{look_name}.{name}")
        whole.children.link(sets[name])
        sets[name].hide_render = sets[name].hide_viewport = name != "BaseWeapon"
    top = bpy.data.objects.new(look_name, None)
    whole.objects.link(top)
    empties = {}
    for joint, parent in PARENTS.items():
        empty = empties[joint] = bpy.data.objects.new(f"{look_name}.Joint.{joint}", None)
        empty.empty_display_size = .06
        empty.parent = empties[parent] if parent else top
        empty.matrix_local = Matrix((np.linalg.inv(joints[parent]) if parent else np.eye(4)) @ joints[joint])
        whole.objects.link(empty)
    for name, (joint, part, material, only) in [*SHARED.items(), *own.items()]:
        if part.count:
            mesh = meshes[name] if name in SHARED else mesh_of(part, material, f"{look_name}.{name}")
            ob = bpy.data.objects.new(f"{look_name}.{name}", mesh)
            ob.parent = empties[joint]
            sets[only].objects.link(ob)
    whole.hide_render = whole.hide_viewport = n > 0
for block in list(bpy.data.materials):
    if not block.users:
        bpy.data.materials.remove(block)
say(f"{sum(len(m.polygons) for m in bpy.data.meshes if m.users):,} faces in all")
for look_name in wanted:
    say(look_name, f"{sum(len(ob.data.polygons) for ob in bpy.data.collections[look_name].objects if ob.type == 'MESH'):,} faces, without gear")
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
say("saved")
