"""What a Thornhedge is made of. Bone, bark, earth and cord are the Court's or the Mossbound's: see `build.py`."""

import court
from kit import Shader


def blackthorn():
    """Nearly black, with purple in it, and a dull shine. `k` is how young the wood is: young shoots are red."""
    s = Shader("Blackthorn")
    flow, pos, k = s.attr("flow"), s.geometry("Position"), s.attr("k")
    grain = s.noise(flow, 85, 7, (1, 1, .10), .62)
    pores = s.noise(flow, 150, 3, (.30, .30, 1.))  # Its bark is marked across, not along.
    broad = s.noise(pos, 14, 5)
    c = s.ramp(grain, (.30, (.0075, .0045, .0065)), (.50, (.034, .021, .028)), (.70, (.100, .068, .080)))
    young = s.ramp(grain, (.30, (.030, .008, .010)), (.52, (.115, .032, .034)), (.72, (.240, .090, .075)))
    c = s.mix(s.ramp(k, (.35, 0.), (1., .92)), c, young)
    c = s.mix(s.ramp(pores, (.60, 0.), (.70, .55)), c, (.175, .125, .130))
    up = s.node("SeparateXYZ", {0: s.geometry("Normal")}).outputs[2]
    bloom = s.math("MULTIPLY", s.ramp(up, (.30, 0.), (.95, 1.)), s.ramp(broad, (.44, 0.), (.60, .55)))
    c = s.mix(bloom, c, (.090, .073, .086))  # Grey where the weather gets at it.
    spots = s.math("MULTIPLY", s.ramp(s.noise(pos, 60, 4), (.63, 0.), (.68, 1.)), s.ramp(s.noise(pos, 5, 3), (.52, 0.), (.60, .85)))
    c = s.mix(s.math("MULTIPLY", spots, s.ramp(up, (.0, .2), (.6, 1.))), c, (.420, .270, .035))  # Golden lichen.
    c = s.mix(s.ramp(s.cavity(.04), (.12, 1.), (.72, 0.)), c, (.0030, .0016, .0022))
    s.set(Base_Color=c, Roughness=s.ramp(broad, (.35, .36), (.65, .62)))
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", pores, .35)), .011)
    return s.m


def briar():
    """The stake: red-brown and weathered, so that it is seen against the body."""
    s = Shader("Briar")
    flow, k = s.attr("flow"), s.attr("k")
    grain = s.noise(flow, 110, 7, (1, 1, .08), .64)
    broad = s.noise(s.geometry("Position"), 11, 5)
    c = s.ramp(grain, (.30, (.034, .012, .008)), (.52, (.130, .054, .031)), (.72, (.285, .150, .092)))
    c = s.mix(1., c, s.ramp(k, (0., (.62, .60, .66)), (.5, (1., 1., 1.)), (1., (1.30, 1.05, .85))), "MULTIPLY")
    c = s.mix(s.ramp(broad, (.50, 0.), (.66, .55)), c, (.230, .190, .165))
    c = s.mix(s.ramp(s.cavity(.03), (.15, 1.), (.75, 0.)), c, (.012, .005, .004))
    s.set(Base_Color=c, Roughness=.55)
    s.bump(grain, .008)
    return s.m


def bough():
    """A dead limb without its bark, bleached grey-brown like an old antler. `k` is how near its end it is."""
    s = Shader("DeadBough")
    pos, k = s.geometry("Position"), s.attr("k")
    grain = s.noise(s.attr("flow"), 100, 7, (1, 1, .07), .64)
    broad = s.noise(pos, 17, 5)
    c = s.ramp(grain, (.30, (.080, .052, .034)), (.50, (.290, .220, .152)), (.72, (.540, .450, .335)))
    c = s.mix(s.ramp(broad, (.44, .75), (.58, 0.)), c, (.075, .042, .030))  # Bark that still holds on.
    c = s.mix(s.ramp(k, (.55, 0.), (1., .75)), c, (.720, .620, .460))
    c = s.mix(s.ramp(s.cavity(.03), (.2, .9), (.8, 0.)), c, (.016, .009, .006))
    s.set(Base_Color=c, Roughness=.62)
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", broad, .6)), .009)
    return s.m


def moss():
    """A little of it, dark, low down where the hedge stays wet."""
    return court.leafy("DarkMoss", (.018, .030, .006), (.060, .085, .016), (.150, .185, .040), .15)


def egg_blue():
    return court.plain("Egg", (.250, .500, .520), .45)


def thorn():
    """`k` runs from the wood to the tip, which is as pale as antler."""
    s = Shader("Thorn")
    k, grain = s.attr("k"), s.noise(s.attr("flow"), 130, 6, (1, 1, .08), .62)
    along = s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", grain, .5), .16))
    c = s.ramp(along, (.04, (.018, .010, .012)), (.42, (.052, .026, .026)), (.64, (.190, .098, .060)), (.84, (.560, .420, .260)), (1., (.780, .670, .480)))
    s.set(Base_Color=c, Roughness=.52, Subsurface_Weight=.05, Subsurface_Radius=(.01, .005, .003), Subsurface_Scale=.3)
    s.bump(grain, .004)
    return s.m


def petals():
    """Blossom: `k` is 0 at the anthers, a third in the green heart, and 1 out on the petals."""
    s = Shader("Blossom")
    c = s.ramp(s.attr("k"), (.05, (.620, .270, .025)), (.30, (.430, .500, .150)), (.66, (.700, .730, .520)), (.90, (.890, .885, .850)))
    c = s.mix(s.ramp(s.noise(s.geometry("Position"), 7, 3), (.56, 0.), (.74, .22)), c, (.880, .740, .720))
    s.set(Base_Color=c, Roughness=.60, Subsurface_Weight=.35, Subsurface_Radius=(.006, .006, .005), Subsurface_Scale=.5)
    return s.m


def sloe():
    """Nearly black, under a blue bloom that has been rubbed off here and there."""
    s = Shader("Sloe")
    pos = s.geometry("Position")
    dust = s.ramp(s.noise(pos, 70, 5), (.36, .10), (.56, 1.))
    c = s.mix(dust, (.014, .009, .030), s.ramp(s.attr("k"), (0., (.040, .056, .125)), (1., (.090, .115, .205))))
    s.set(Base_Color=c, Roughness=s.ramp(dust, (.1, .25), (.9, .70)), Coat_Weight=.15)
    return s.m


def haw():
    s = Shader("Haw")
    c = s.mix(s.ramp(s.noise(s.geometry("Position"), 140, 4), (.50, 0.), (.70, .6)), s.ramp(s.attr("k"), (0., (.300, .008, .008)), (1., (.480, .028, .010))), (.180, .020, .012))
    s.set(Base_Color=c, Roughness=.28, Coat_Weight=.5, Subsurface_Weight=.12, Subsurface_Radius=(.006, .002, .001), Subsurface_Scale=.5)
    return s.m


def charred():
    """Cut wood, orange inside as blackthorn is, and black where the fire was. `k` is how burnt."""
    s = Shader("CutWood")
    pos = s.geometry("Position")
    grain = s.noise(pos, 120, 6, (1, 1, .05), .6)
    c = s.ramp(grain, (.32, (.330, .150, .062)), (.55, (.620, .385, .190)), (.72, (.760, .560, .330)))
    burnt = s.math("ADD", s.attr("k"), s.math("MULTIPLY", s.math("SUBTRACT", s.noise(pos, 26, 5), .5), .45))
    c = s.mix(s.ramp(burnt, (.36, 0.), (.52, .75), (.70, 1.)), c, (.022, .013, .010))
    s.set(Base_Color=c, Roughness=s.ramp(burnt, (.4, .62), (.8, .38)))
    s.bump(grain, .002)
    return s.m


def flint():
    """Dark grey glass from the chalk, light enough to tell from bark at a distance, and paler where the edge is thin. `k` is
    0 at the edge and 1 inside."""
    s = Shader("DarkFlint")
    pos, k = s.geometry("Position"), s.attr("k")
    cloud = s.noise(pos, 20, 6)
    c = s.ramp(cloud, (.34, (.042, .045, .050)), (.52, (.072, .076, .082)), (.72, (.128, .131, .136)))
    c = s.mix(s.ramp(k, (.0, .75), (.17, 0.)), c, (.340, .328, .300))
    s.set(Base_Color=c, Roughness=s.ramp(cloud, (.3, .26), (.7, .42)), IOR=1.55, Coat_Weight=.20, Coat_Roughness=.16)
    s.bump(s.noise(pos, 70, 3), .0014)
    return s.m


def ironbark():
    """Slabs of old bark, rust-brown so that they differ from the stems beneath. `k` is how far up a ridge it is."""
    s = Shader("ThornhedgeIronbark")
    pos, k = s.geometry("Position"), s.attr("k")
    grain = s.noise(s.attr("flow"), 70, 9, (1, 1, .20), .72)
    broad = s.noise(pos, 13, 5)
    height = s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", grain, .5), .50))
    c = s.ramp(height, (.06, (.030, .008, .004)), (.28, (.062, .020, .010)), (.52, (.038, .021, .014)), (.78, (.062, .039, .027)), (1., (.150, .108, .080)))
    c = s.mix(s.ramp(broad, (.55, 0.), (.70, .45)), c, (.105, .098, .080))
    spots = s.math("MULTIPLY", s.ramp(s.noise(pos, 48, 4), (.60, 0.), (.66, 1.)), s.ramp(s.noise(pos, 6, 3), (.55, 0.), (.63, .9)))
    c = s.mix(spots, c, (.520, .330, .040))
    c = s.mix(s.ramp(s.cavity(.03), (.2, .9), (.8, 0.)), c, (.010, .005, .003))
    s.set(Base_Color=c, Roughness=.80)
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", broad, .3)), .020)
    return s.m
