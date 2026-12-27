"""Builds the high-detail Mossbound and saves it as a .blend file.

Run: blender -b --factory-startup -P build.py -- OUT.blend [LOOK...]

Metres. It looks along +Y, which glTF export turns into Bevy's forward, -Z. Everything here is generated: no outside
assets. The file has a collection for each look, with a joint for whatever moves. Limbs, weapons and armour are the
same meshes in all of them. `render.py` shows how to pick a look and its upgrades.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

import court  # noqa: E402
import gear  # noqa: E402
import growth  # noqa: E402
import heads  # noqa: E402
import skeleton  # noqa: E402
import stuff  # noqa: E402
from cloth import Solid  # noqa: E402
from kit import TAU, Part, egg, noise, rng, rod, say, settle, smin, spline  # noqa: E402
from looks import LOOKS  # noqa: E402
from mantle import mantle  # noqa: E402
from pose import FORE, SHIN, THIGH, UPPER, back, move, pose  # noqa: E402
from shapes import SIDES, Limb, around, at, begin, pick, rope, skin, turned  # noqa: E402
from skull import HINGE  # noqa: E402

out, *wanted = sys.argv[sys.argv.index("--") + 1 :]
wanted = wanted or list(LOOKS)

# What each joint hangs from.
PARENTS = {"Hips": None, "Chest": "Hips", "Head": "Chest", "Jaw": "Head"} | {
    joint + side: parent if parent in ("Hips", "Chest") else parent + side
    for side in SIDES for joint, parent in (("Thigh", "Hips"), ("Shin", "Thigh"), ("Foot", "Shin"), ("UpperArm", "Chest"), ("Forearm", "UpperArm"), ("Hand", "Forearm"))} | {"Weapon": "HandRight"}
SHARED = {}  # Name: joint, part, material, set.
STOOD = pose()


def share(name, joint, material, only=""):
    """A part that all looks have. `only` is the set of gear it belongs to."""
    SHARED[name] = (joint, Part(name), material, only)
    return SHARED[name][1]


# --- Limbs -----------------------------------------------------------------

for side, s in SIDES.items():
    begin(1000 + s)
    outer = np.pi / 2 - s * np.pi / 2  # The angle that looks away from the body.
    behind = -np.pi / 2

    part = share("Thigh" + side, "Thigh" + side, "bone")
    skeleton.thigh(part, s)
    web = share("ThighRoots" + side, "Thigh" + side, "root")
    core = Limb([(s * .030, 0, -.01), (s * .036, .008, -.12), (s * .022, .012, -.25), (0, .004, -THIGH + .03)], [.030, .026, .024, .034], 12)
    growth.sinews(web, core, 7, .0105, .016, (behind, .9), turn=1.0)
    growth.sinews(web, core, 4, .0060, .004, turn=2.4)
    growth.tie(web, (0, -.006, -THIGH + .040), (0, 0, 1), (.045, .040), 3, .0052)

    part = share("Shin" + side, "Shin" + side, "bone")
    skeleton.shin(part, s)
    web = share("ShinRoots" + side, "Shin" + side, "root")
    core = Limb([(s * .010, -.008, -.02), (s * .012, -.008, -.12), (s * .010, -.006, -.25), (s * .008, -.004, -SHIN + .02)], [.040, .030, .024, .028], 12)
    growth.sinews(web, core, 6, .0092, .018, (behind, .7), turn=.8)
    growth.sinews(web, core, 3, .0052, .003, turn=2.6)
    growth.tie(web, (0, .004, -.030), (0, 0, 1), (.050, .040), 3, .0052)
    growth.tie(web, (s * .003, -.002, -SHIN + .012), (0, 0, 1), (.040, .030), 3, .0044)

    part = share("Foot" + side, "Foot" + side, "bone")
    skeleton.foot(part, s, (4,) if s < 0 else ())
    web = share("FootRoots" + side, "Foot" + side, "root")
    for x0, x1, y1 in ((.012, .030, .150), (.0, -.004, .160), (-.014, -.030, .150), (.022, .046, .115)):
        z = lambda y: np.interp(y, [-.03, .02, .07, .13, .17], [.004, .004, -.018, -.050, -.070])
        line = at(*[(x0 + (x1 - x0) * t + pick(-.004, .004), -.02 + (y1 + .02) * t, z(-.02 + (y1 + .02) * t) + .004) for t in np.linspace(0, 1, 7)])
        web.tube(line, np.array([.5, 1, 1, .9, .7, .15]) * pick(.0040, .0062), sides=12, step=.004, wobble=.008, k=pick(.2, .8))
    growth.tie(web, (0, .052, -.040), (0, 1, .4), (.040, .030), 2, .0040)
    for _ in range(9):  # They hang off its heels and trail on the ground.
        a = pick(np.pi * .9, np.pi * 2.1)
        p = at(np.cos(a) * .020, -.034 + np.sin(a) * .032, -.045)
        d = at(np.cos(a), np.sin(a), 0)
        web.tube([p, p + d * .014 + at(0, 0, -.018), p + d * .030 + at(0, 0, -.0345), p + d * pick(.045, .085) + at(pick(-.01, .01), 0, -.0355)], [.0042, .0036, .0024, .0006], sides=9,
                 step=.004, wobble=.004, k=pick(.3, .9))

    part = share("UpperArm" + side, "UpperArm" + side, "bone")
    skeleton.upper_arm(part, s)
    web = share("UpperArmRoots" + side, "UpperArm" + side, "root")
    core = Limb([(s * .006, 0, 0), (s * .004, 0, -.10), (0, 0, -.22), (0, 0, -UPPER + .03)], [.032, .022, .019, .026], 12)
    growth.sinews(web, core, 6, .0085, .014, (outer, 1.0), turn=1.2, ends=(-.04, .94))
    growth.sinews(web, core, 3, .0050, .003, turn=2.6)
    growth.tie(web, (0, 0, -UPPER + .030), (0, 0, 1), (.038, .028), 2, .0046)

    part = share("Forearm" + side, "Forearm" + side, "bone")
    skeleton.forearm(part, s)
    web = share("ForearmRoots" + side, "Forearm" + side, "root")
    core = Limb([(0, -.004, 0), (s * .004, -.002, -.09), (s * .004, 0, -.20), (0, 0, -FORE + .015)], [.028, .029, .026, .028], 12)
    growth.sinews(web, core, 5, .0070, .008, (behind, 1.0), turn=1.3)
    growth.sinews(web, core, 3, .0045, .002, turn=3.0)
    growth.tie(web, (0, 0, -FORE + .010), (0, 0, 1), (.034, .024), 3, .0042)

begin(1100)
hand = share("HandRight", "HandRight", "bone")
grip = skeleton.closed_hand(hand)
web = share("HandRootsRight", "HandRight", "root")
growth.tie(web, (0, 0, -.022), (0, 0, 1), (.034, .021), 3, .0038)
begin(1110)
hand = share("HandLeft", "HandLeft", "bone")
reach = skeleton.open_hand(hand)
web_left = share("HandRootsLeft", "HandLeft", "root")
growth.tie(web_left, (0, 0, -.022), (0, 0, 1), (.034, .021), 3, .0038)
for part, shape, m in ((web, grip, -1), (web_left, reach, 1)):  # Along the back of the hand, like tendons.
    for x, z, _, r in skeleton.FINGERS:
        line = settle(shape, at((x * .5 * m, .02, .008), (x * .62 * m, .02, -.036), (x * .85 * m, .02, -.072), (x * m, .02, z + .010), (x * m, .016, z - .012)), .0018, 12)
        part.tube(line, np.array([.6, 1, .9, .7, .2]) * pick(.0028, .0042), sides=10, step=.003, wobble=.005, k=pick(.2, .8))
say("limbs")

# --- Trunk -----------------------------------------------------------------

begin(1200)
skeleton.pelvis(share("Pelvis", "Hips", "bone"))
spine = share("Spine", "Chest", "bone")
skeleton.column(spine, skeleton.SPINE, 17, (1.12, .86), (.030, .018), .0012)
skeleton.collar(share("Collar", "Chest", "bone"))
begin(1210)
clod, net = share("GraveEarth", "Chest", "earth"), share("ChestRoots", "Chest", "root")
growth.heart(clod, net)
hips, chest = STOOD["Hips"], STOOD["Chest"]
begin(1220)
waist = share("Belly", "Hips", "root")
growth.belly(waist, move(hips, (0, -.030, .030)), move(chest, (0, .040, .045)))
growth.into(waist, hips)
begin(1230)
web = share("HipRoots", "Hips", "root")
for s in SIDES.values():
    growth.tie(web, at(s * .098, .012, -.040), (s, .2, -.3), (.046, .046), 4, .0060)
    for _ in range(7):  # From the rim of the pelvis up into the belly.
        a = pick(-.9, 1.1)
        p = at(s * (.128 - .03 * abs(a)), a * .062, .092 - .03 * max(a, 0))
        r = pick(.0045, .0090)
        web.tube([p + at(0, 0, -.05), p + at(s * .010, 0, .004), p * [.78, .80, 1] + at(0, 0, .050), p * [.52, .6, 1] + at(0, 0, .115)], [r * .4, r, r * 1.1, r * .4], sides=12, step=.004,
                 wobble=.010, k=pick(.1, .7))
say("trunk")

# --- Weapons ---------------------------------------------------------------

begin(1300)
cord = share("HandleCord", "Weapon", "bast")
gear.handle(share("Handle", "Weapon", "root"), cord)
gear.cleaver(share("Cleaver", "Weapon", "bone", "BaseWeapon"))
gear.lash(share("CleaverCord", "Weapon", "bast", "BaseWeapon"), share("CleaverRoots", "Weapon", "root", "BaseWeapon"), .128, .185, (.0300, .0340), 5)
begin(1310)
gear.toothed(share("FlintBlades", "Weapon", "flint", "FlintEdges"), share("FlintJaw", "Weapon", "bone", "FlintEdges"), share("FlintPitch", "Weapon", "earth", "FlintEdges"),
             share("FlintCord", "Weapon", "bast", "FlintEdges"))
gear.lash(SHARED["FlintCord"][1], share("FlintRoots", "Weapon", "root", "FlintEdges"), .118, .190, (.0290, .0330), 7)
say("weapons")

# --- Ironbark --------------------------------------------------------------

begin(1400)


def on_chest(p, *ways):
    """A place and directions in the world, seen from the chest."""
    return back(chest, p), *[np.array(way, float) @ chest[:3, :3] for way in ways]


plate = share("BarkChest", "Chest", "ironbark", "Ironbark")
front = [gear.slab(plate, (.012, .158, .315), (.05, .16, -1), (.10, 1, .10), .200, .080, .150, taper=.80, jag=.060),
         gear.slab(plate, (-.084, .150, .285), (-.10, .12, -1), (-.62, 1, .10), .175, .058, .120, taper=.72, jag=.060),
         gear.slab(plate, (.110, .138, .270), (.10, .10, -1), (.75, 1, .10), .160, .054, .120, taper=.70, jag=.060)]
strap = share("BarkCordsChest", "Chest", "bast", "Ironbark")
begin(1410)
over = lambda p: np.minimum(np.minimum.reduce([shape(p) for shape in front]), egg(p, (0, .040, .175), (.160, .112, .200)))
for z in (.250, .165):
    line = at(*[(np.sin(a) * .20, .040 + np.cos(a) * (.19 if np.cos(a) > 0 else .13), z - .02 * np.cos(a)) for a in np.linspace(0, TAU, 25)])
    rope(strap, settle(over, line, .006, 14), .0058, step=.0055, frays=60)
for s, side in ((1, "Right"), (-1, "Left")):
    begin(1420 + s)
    plate = share("BarkShoulder" + side, "Chest", "ironbark", "Ironbark")
    top = gear.slab(plate, *on_chest((s * .095, .060, 1.425), (s * .80, .16, -.56), (s * .52, .36, .78)), .270, .135, .150, taper=.86, jag=.090, hollow=.10)
    low = gear.slab(plate, *on_chest((s * .255, .095, 1.300), (s * .46, .14, -.88), (s * .84, .36, .42)), .215, .115, .130, taper=.80, jag=.085, hollow=.12)
    scale = gear.slab(plate, *on_chest((s * .070, -.070, 1.445), (s * .52, -.66, -.40), (s * .30, -.42, .86)), .230, .085, .140, taper=.78, jag=.080, hollow=.08)
    both = lambda p: np.minimum(np.minimum(top(p), low(p)), scale(p))
    for x, tilt in ((.180, 0), (.285, .02)):
        line = at((s * (x - .02), .220, 1.160), (s * x, .190, 1.310 - tilt * 2), (s * x, .050, 1.420 - tilt * 3), (s * x, -.060, 1.410 - tilt * 3), (s * x, -.160, 1.330 - tilt * 2),
                  (s * (x - .03), -.190, 1.190))
        line = back(chest, spline(line, 24))
        d = both(line)
        line = np.where((d < .05)[:, None], settle(both, line, .006, 12), line)
        rope(strap, line, .0056, step=.0055, frays=60)
    plate = share("BarkShin" + side, "Shin" + side, "ironbark", "Ironbark")
    gear.slab(plate, (0, .030, -.330), (0, .10, 1), (0, 1, 0), .395, .046, .052, taper=1.15, jag=.075, hollow=.06)
begin(1430)
for side in SIDES:
    strap = share("BarkCordsShin" + side, "Shin" + side, "bast", "Ironbark")
    for z, r in ((-.115, .052), (-.265, .048)):
        rope(strap, around((0, .010, z), (0, .12, 1), (r, r * 1.02), 2.1, 60, .018), .0046, frays=60)
say("ironbark")

# --- Moss and earth on the limbs --------------------------------------------

begin(1500)
moss, tress = {}, {}
WHERE = {"UpperArm": (0, 3_000, 1_700), "Forearm": (.62, 1_000, 500), "Thigh": (.62, 1_500, 800), "Shin": (.68, 700, 350), "Foot": (.60, 900, 500)}
for joint, (sparse, blades, rosettes) in WHERE.items():
    for side in SIDES:
        name = joint + side
        m = STOOD[name]
        green = share("Moss" + name, name, "moss")
        v, n = skin(SHARED[joint + "Roots" + side][1])
        w = v @ m[:3, :3].T + m[:3, 3]
        up = n @ m[:3, :3].T
        much = noise(w, 9) - sparse
        if joint == "UpperArm":  # More towards the shoulder, where it runs down from the mantle.
            much = noise(w, 11) - .86 + .62 * np.clip(1 + v[:, 2] / .26, 0, 1)
        patch = np.clip(much * 5, 0, 1) ** 1.5 * np.clip(noise(w, 40) * 4 - 1.5, 0, 1)
        growth.moss_on(green, w, up, lambda p, patch=patch: patch, blades, rosettes, up=-.2, length=(.006, .014))
        growth.into(green, m)
begin(1510)
growth.crumbs(clod, *skin(net), 300, .0030, .0095)
for name in ("FootRight", "FootLeft"):
    dirt = share("Dirt" + name, name, "earth")
    v, n = skin(SHARED[name][1])
    low = (v[:, 2] < -.045) & (n[:, 2] > -.2) & (v[:, 1] < .09)
    growth.crumbs(dirt, v[low], n[low], 60, .0012, .0036)
say("moss on limbs")

# --- What each look has of its own ------------------------------------------

OWN = {}
for look_name in wanted:
    look = LOOKS[look_name]
    seed = look["seed"]
    joints = pose(**look["pose"])
    own = {}

    def put(name, joint="Head", material=None, own=own):
        if name not in own:
            own[name] = (joint, Part(name), material or dict(Skull="bone", Jaw="bone", Antlers="horn", HeadRoots="root", HeadMoss="moss", HeadTresses="tress", MossFruit="fruit", Ember="ember",
                                                            ChinCloth="linen")[name], "")
        return own[name][1]

    head = heads.head(look, put)
    if "Jaw" in own:
        own["Jaw"] = ("Jaw", *own["Jaw"][1:])
        jaw = np.eye(4)
        jaw[:3, :3], jaw[:3, 3] = turned(*look["jaw"]), HINGE
        joints["Jaw"] = joints["Head"] @ jaw
    else:
        joints["Jaw"] = joints["Head"]
    begin(seed + 500)
    skeleton.ribs(put("Ribcage", "Chest", "bone"), look["broken"])
    begin(seed + 600)
    parts = [put("Mantle", "Chest", "moss"), put("MantleTresses", "Chest", "tress"), put("MantleFruit", "Chest", "fruit"), put("Flowers", "Chest", "petals")]
    mantle(*parts, joints, look)
    for part in parts:
        growth.into(part, joints["Chest"])
    say(look_name, "mantle")

    begin(seed + 700)  # Neck.
    neck = put("Neck", "Chest", "root")
    for _ in range(16):
        a, turn = pick(0, TAU), pick(-.6, .6)
        r = pick(.0050, .0105)
        p, q = at(np.sin(a) * .062, .012 + np.cos(a) * .046, .322), back(joints["Chest"], move(joints["Head"], (np.sin(a + turn) * .040, -.018 + np.cos(a + turn) * .040, -.004)))
        neck.tube([p + at(np.sin(a) * .02, np.cos(a) * .02, -.05), p, (p + q) / 2 + at(np.sin(a + turn / 2) * -.008, 0, 0), q], [r * .5, r * 1.1, r, r * .5], sides=12, step=.004, wobble=.012,
                  k=pick(.0, .6))

    begin(seed + 800)  # Shroud.
    hips = joints["Hips"]

    def under(p, joints=joints, hips=hips):
        d = egg(back(hips, p), (0, 0, .040), (.135, .098, .090))
        for side, s in SIDES.items():
            thigh, shin_ = joints["Thigh" + side], joints["Shin" + side]
            knee_ = shin_[:3, 3]
            d = smin(d, rod(p, move(thigh, (s * .03, 0, -.02)), knee_, .062, .050), .03)
            d = smin(d, rod(p, knee_, joints["Foot" + side][:3, 3], .048, .036), .01)
        return d

    solid = Solid(under, (-.50, -.62, .02), (.50, .62, 1.10))
    th = np.linspace(-np.pi, np.pi, 72) + .9
    ring = move(hips, np.stack([np.sin(th) * .141, np.cos(th) * .104, .062 - .012 * np.cos(th) + .006 * np.sin(th * 3)], 1))
    aim = rng.uniform(-.35, .35, 2)
    tongue = lambda a: np.clip(.20 + .95 * np.exp(-(((np.angle(np.exp(1j * (a - .25 - aim[0])))) / .62) ** 2)) + 1.0 * np.exp(-(((np.angle(np.exp(1j * (a - 3.0 - aim[1])))) / .78) ** 2)), 0, 1)
    shroud = put("Shroud", "Hips", "linen")
    gear.skirt(shroud, solid, ring, lambda t: tongue(np.linspace(-np.pi, np.pi, len(t)) + .9), .47, seed, 2 if look.get("fine") else 1)
    growth.into(shroud, hips)
    belt = put("Belt", "Hips", "bast")
    for z, r in ((.068, 1.05), (.056, 1.07)):
        rope(belt, at(*[(np.sin(a) * .143 * r, np.cos(a) * .106 * r, z - .012 * np.cos(a) + .005 * np.sin(a * 3)) for a in np.linspace(0, TAU, 33)]), .0058, frays=60)
    knot = at(.050, .104, .060)
    for d, long in ((-.010, .150), (.012, .105)):
        rope(belt, back(hips, move(hips, knot) + at((0, 0, .004), (d * .5, .016, -.02), (d, .024, -long * .5), (d * 1.4, .016, -long))), .0048, frays=90)
    rope(belt, around(knot + at(0, .006, 0), (1, .3, .2), .0095, 1.8, 30, .012), .0054, frays=0)

    begin(seed + 900)  # Beads around its neck, and the pin that held the shroud.
    ribs_ = lambda p: egg(p, (0, .040, .175), (.156, .108, .185))
    line = settle(ribs_, at((-.070, .060, .350), (-.066, .120, .290), (-.040, .150, .225), (.004, .160, .195), (.046, .150, .235), (.070, .118, .300), (.070, .060, .350)), .013, 10)
    gear.necklace(put("Beads", "Chest", "glass"), put("BeadString", "Chest", "bast"), line, look.get("beads", 11))
    side = look.get("pin", -1)
    gear.pin(put("Pin", "Chest", "bronze"), at(side * .098, .118, .318), (side * .35, .9, .45), (side * .3, -.3, 1), .026)
    OWN[look_name] = (own, joints)
    say(look_name)

# --- Into Blender ----------------------------------------------------------

for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
for group in list(bpy.data.collections):
    bpy.data.collections.remove(group)
MATERIALS = dict(bone=stuff.bone(), root=stuff.root(), moss=stuff.moss(), tress=stuff.tresses(), horn=court.horn(), linen=stuff.linen(), bast=stuff.bast(), earth=stuff.earth(), flint=stuff.flint(),
                 ironbark=stuff.ironbark(), glass=stuff.glass(), fruit=stuff.fruit(), petals=stuff.petals(), ember=stuff.ember(), bronze=court.metal("Bronze", (.560, .330, .110), (.110, .250, .185), .50))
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
    for name in ("BaseWeapon", "FlintEdges", "Ironbark"):
        sets[name] = bpy.data.collections.new(f"{look_name}.{name}")
        whole.children.link(sets[name])
        sets[name].hide_render = sets[name].hide_viewport = name != "BaseWeapon"
    top = bpy.data.objects.new(look_name, None)
    whole.objects.link(top)
    empties = {}
    for joint, parent in PARENTS.items():
        empty = empties[joint] = bpy.data.objects.new(f"{look_name}.Joint.{joint}", None)
        empty.empty_display_size = .04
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
