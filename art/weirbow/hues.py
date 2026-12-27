"""What the Weirbow are made of. Many recipes are the Reedguard's `stuff.py` and the Bridgeward's
`matter.py` with other numbers; feathers, wicker, waxed cloth with a stripe, horn and fire are new."""

import matter
import stuff
from kit import Shader
from matter import between, leather, steel, timber
from stuff import GOLD, SILT, flat, shifted, skin, split, woven

TEAL, IVORY = matter.TEAL, matter.IVORY
DEEP = ((.0030, .044, .047), (.0072, .088, .090))  # Waxed teal is darker.


def netted(name, tones, thread, hem, line, wide=.050, seed=0., silt=.12, aged=.6, level=.70):
    """The skirts: as `stuff.woven`, with the meshes of a net on the hem."""
    s = Shader(name)
    x, y, edge = split(s, "flow")
    pos = s.geometry("Position")
    at = shifted(s, pos, seed)
    worn, fine = s.noise(at, 8, 6), s.noise(pos, 260, 6, rough=.7)
    sine = lambda v: s.math("SINE", s.math("MULTIPLY", v, 2100.))
    weave = s.math("ADD", sine(x), sine(y))
    c = s.mix(worn, *tones)
    c = s.mix(s.ramp(s.noise(at, 3.1, 4), (.40, 0.), (.70, .45)), c, tuple(t * 1.4 + .010 for t in tones[1]))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.noise(at, 5, 7, (1, 1, .55), .66), (.42, 0.), (.62, 1.)), aged), c, (.70, .60, .44), "MULTIPLY")
    c = s.mix(s.ramp(s.noise(pos, 90, 3, (.12, 1, 1)), (.55, 0.), (.75, .20)), c, thread)
    c = s.mix(s.math("LESS_THAN", edge, wide), c, s.mix(worn, *hem))
    # Threads that cross, and a knot where they do.
    size = (wide - .016) / 1.0
    u, v = s.math("DIVIDE", x, size), s.math("DIVIDE", s.math("SUBTRACT", edge, .0085), size)
    far = lambda w: s.math("ABSOLUTE", s.math("SUBTRACT", s.math("FRACT", w), .5))
    one, two = far(s.math("ADD", u, v)), far(s.math("SUBTRACT", u, v))
    near = s.math("MINIMUM", one, two)
    knot = s.math("LESS_THAN", s.math("ADD", one, two), .17)
    on = s.math("MULTIPLY", s.math("MAXIMUM", s.math("LESS_THAN", near, .055), knot), between(s, v, .0, 1.))
    c = s.mix(on, c, line)
    gold = s.math("MAXIMUM", between(s, edge, wide - .004, wide + .003), between(s, edge, .0018, .0062))
    c = s.mix(gold, c, GOLD)
    ridge = s.ramp(s.geometry("Pointiness"), (.512, 0.), (.58, .30))
    c = s.mix(s.math("MULTIPLY", ridge, s.ramp(fine, (.35, .3), (.65, 1.))), c, thread)
    c = matter.soaked(s, at, c, level, 1.2)
    lumps, runs = s.noise(at, 13, 8, rough=.68), s.noise(at, 26, 5, (1, 1, .12))
    up = s.math("SUBTRACT", s.math("DIVIDE", edge, silt), s.math("MULTIPLY", s.math("SUBTRACT", lumps, .5), 3.2))
    mud = s.math("MULTIPLY", s.ramp(up, (.05, 1.), (1.0, 0.)), s.ramp(fine, (.30, .55), (.60, 1.)))
    c = s.mix(s.math("MULTIPLY", mud, .50), c, s.mix(lumps, (.052, .041, .027), (.190, .155, .104)))
    c = s.mix(s.math("MULTIPLY", s.ramp(runs, (.52, 0.), (.70, .45)), s.ramp(s.math("DIVIDE", edge, silt), (.4, 1.), (3.6, 0.))), c, (.50, .42, .30), "MULTIPLY")
    c = s.mix(s.ramp(s.cavity(.030), (.10, .75), (.80, 0.)), c, tuple(t * .20 for t in tones[0]))
    s.set(Base_Color=c, Roughness=s.mix(gold, (.90,) * 3, (.45,) * 3), Specular_IOR_Level=.22, Sheen_Weight=.18, Sheen_Roughness=.5)
    s.bump(s.math("ADD", s.math("ADD", s.math("MULTIPLY", weave, .08), s.math("MULTIPLY", fine, 1.4)), s.math("MULTIPLY", s.math("MAXIMUM", gold, on), 1.1)), .0013)
    return s.m


def striped(name, rim=False, brow=0.):
    """Waxed teal cloth with an ivory stripe between gold cords, where `k` is above 0. With a `rim`, `flow`
    ends with how far it is to the edge, which is gold. A `brow` is a dark band beside the stripe, that wide."""
    s = Shader(name)
    x, y, edge = split(s, "flow")
    pos, k = s.geometry("Position"), s.attr("k")
    worn, fine = s.noise(pos, 8, 6), s.noise(pos, 260, 6, rough=.7)
    sine = lambda v: s.math("SINE", s.math("MULTIPLY", v, 2100.))
    weave = s.math("ADD", sine(x), sine(y))
    c = s.mix(worn, *DEEP)
    c = s.mix(s.ramp(s.noise(pos, 4.1, 5), (.42, 0.), (.70, .50)), c, (.0110, .115, .112))
    crack = s.ramp(s.noise(pos, 46, 8, (1, 1, .5), .72), (.565, 0.), (.60, .35), (.64, 0.))  # Wax goes pale where it folds.
    c = s.mix(crack, c, (.050, .180, .172))
    ivory = s.mix(worn, (.470, .410, .295), (.660, .595, .460))
    ivory = s.mix(s.ramp(s.noise(pos, 14, 7, rough=.68), (.50, 0.), (.70, .45)), ivory, (.300, .245, .155))
    c = s.mix(s.math("GREATER_THAN", k, 0.), c, ivory)
    if brow:
        c = s.mix(between(s, k, -brow, 0.), c, s.mix(worn, (.0085, .0115, .0150), (.022, .030, .037)))
    gold = between(s, k, -.0012, .0026)
    if rim:
        gold = s.math("MAXIMUM", gold, s.math("LESS_THAN", edge, .0045))
    c = s.mix(gold, c, GOLD)
    ridge = s.ramp(s.geometry("Pointiness"), (.512, 0.), (.58, .50))
    c = s.mix(s.math("MULTIPLY", ridge, s.ramp(fine, (.35, .3), (.65, 1.))), c, s.mix(s.math("GREATER_THAN", k, 0.), (.070, .220, .205), (.720, .670, .560)))
    c = s.mix(s.ramp(s.cavity(.030), (.10, .8), (.80, 0.)), c, (.0010, .012, .013))
    r = s.ramp(s.noise(pos, 14, 6), (.35, .42), (.70, .66))
    s.set(Base_Color=c, Roughness=r, Specular_IOR_Level=.38, Sheen_Weight=.05)
    s.bump(s.math("ADD", s.math("ADD", s.math("MULTIPLY", weave, .035), s.math("MULTIPLY", fine, .55)), s.math("ADD", s.math("MULTIPLY", gold, 1.2), s.math("MULTIPLY", crack, .8))), .0012)
    return s.m


def feather(name="Feather"):
    """`flow` is where on it a point is: across, along, and a number of its own. `k` is how dark it is,
    from white at 0 through blue-grey to slate at 1. It is -1 on a shaft, and -2 on one that is dyed teal."""
    s = Shader(name)
    x, y, own = split(s, "flow")
    k = s.attr("k")
    side = s.math("ABSOLUTE", x)
    grain = s.node("CombineXYZ", {0: s.math("MULTIPLY", s.math("SUBTRACT", y, s.math("MULTIPLY", side, .16)), 60.), 1: s.math("MULTIPLY", x, .9), 2: s.math("MULTIPLY", own, 40.)}).outputs[0]
    barbs = s.noise(grain, 1.6, 4, rough=.65)
    broad = s.noise(s.node("CombineXYZ", {0: y, 1: x, 2: s.math("MULTIPLY", own, 30.)}).outputs[0], 2.2, 3)
    tone = s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", own, .5), .14))
    c = s.ramp(s.math("MAXIMUM", tone, 0.), (.00, (.730, .690, .600)), (.16, (.560, .560, .530)), (.50, (.180, .235, .275)), (.72, (.095, .130, .160)), (1., (.020, .025, .032)))
    c = s.mix(s.math("LESS_THAN", k, -1.5), c, (.0060, .110, .108))
    c = s.mix(s.ramp(barbs, (.40, .42), (.58, 0.)), c, s.mix(.5, c, (.010, .012, .014)))
    c = s.mix(s.ramp(broad, (.45, 0.), (.75, .25)), c, (.230, .190, .130))
    pale = s.math("MULTIPLY", s.ramp(side, (.72, 0.), (.95, .42)), s.ramp(tone, (.2, 0.), (.45, 1.)))
    c = s.mix(pale, c, (.420, .450, .460))
    quill = s.math("MAXIMUM", s.ramp(side, (.035, 1.), (.075, 0.)), between(s, k, -1.4, -.6))
    c = s.mix(quill, c, s.mix(s.ramp(tone, (.4, 0.), (.7, 1.)), (.640, .560, .400), (.090, .080, .070)))
    c = s.mix(s.ramp(s.cavity(.020), (.10, .78), (.80, 0.)), c, s.mix(.12, (.010, .012, .014), c))
    s.set(Base_Color=c, Roughness=.62, Specular_IOR_Level=.32, Sheen_Weight=.22, Sheen_Roughness=.4)
    s.bump(s.math("ADD", s.math("MULTIPLY", barbs, .8), quill), .0010)
    return s.m


def withy(name, low, high):
    """Peeled willow rods. `k` is a tone for each, and `flow` runs along it."""
    s = Shader(name)
    pos, k = s.geometry("Position"), s.attr("k")
    streak, fine = s.noise(s.attr("flow"), 90, 4, (1, 1, .06)), s.noise(pos, 230, 4)
    c = s.mix(s.math("ADD", s.math("MULTIPLY", k, .65), s.math("MULTIPLY", streak, .40)), low, high)
    c = s.mix(s.ramp(s.noise(pos, 12, 6), (.52, 0.), (.75, .45)), c, tuple(v * .45 for v in low))
    c = s.mix(s.ramp(s.cavity(.012), (.10, .92), (.78, 0.)), c, tuple(v * .10 for v in low))
    s.set(Base_Color=c, Roughness=s.ramp(fine, (.3, .42), (.7, .62)), Specular_IOR_Level=.42)
    s.bump(s.math("ADD", streak, s.math("MULTIPLY", fine, .4)), .0009)
    return s.m


def horn(name, dark, light, rough=.26):
    """`k` goes from dark to light, with streaks along y of `flow`."""
    s = Shader(name)
    streak = s.noise(s.attr("flow"), 70, 5, (1, .06, 1))
    c = s.mix(s.math("MULTIPLY", s.math("ADD", s.attr("k"), s.ramp(streak, (.35, 0.), (.75, .7))), .62), dark, light)
    c = s.mix(s.ramp(s.cavity(.010), (.15, .8), (.8, 0.)), c, tuple(v * .2 for v in dark))
    s.set(Base_Color=c, Roughness=rough, Specular_IOR_Level=.5, Coat_Weight=.25, Coat_Roughness=.15)
    s.bump(streak, .0005)
    return s.m


def corky(name="CorkSole"):
    s = Shader(name)
    pos = s.geometry("Position")
    grain, holes, lumps = s.noise(pos, 130, 6, rough=.7), s.noise(pos, 210, 3), s.noise(pos, 30, 7, rough=.7)
    c = s.mix(grain, (.200, .125, .066), (.420, .290, .165))
    c = s.mix(s.ramp(holes, (.60, 0.), (.68, .8)), c, (.050, .030, .016))
    c = s.mix(s.ramp(lumps, (.42, 0.), (.66, .75)), c, (.090, .070, .046))
    c = s.mix(s.ramp(s.cavity(.012), (.15, .85), (.85, 0.)), c, (.028, .020, .012))
    s.set(Base_Color=c, Roughness=.88, Specular_IOR_Level=.25)
    s.bump(s.math("SUBTRACT", grain, holes), .0016)
    return s.m


def fleece():
    s = Shader("Fleece")
    pos = s.geometry("Position")
    curl = s.node("TexVoronoi", {"Vector": s.node("VectorMath", {0: pos, 1: s.node("CombineXYZ", {0: s.math("MULTIPLY", s.noise(pos, 70, 4), .02), 1: s.math("MULTIPLY", s.noise(pos, 55, 4), .02), 2: 0.}).outputs[0]}, operation="ADD").outputs[0], "Scale": 210.}).outputs["Distance"]
    fine = s.noise(pos, 480, 4)
    c = s.mix(s.noise(pos, 20, 5), (.430, .365, .250), (.660, .600, .470))
    c = s.mix(s.ramp(curl, (.10, 0.), (.75, .75)), c, (.180, .135, .080))
    c = s.mix(s.ramp(s.cavity(.014), (.15, .8), (.85, 0.)), c, (.060, .043, .024))
    s.set(Base_Color=c, Roughness=.95, Specular_IOR_Level=.15, Sheen_Weight=.5, Sheen_Roughness=.5)
    s.bump(s.math("ADD", s.math("MULTIPLY", s.math("SUBTRACT", 1., curl), 1.), s.math("MULTIPLY", fine, .35)), .0042)
    return s.m


def coals(name="Coals", much=1.):
    """Pitch that burns: black crusts with fire in the cracks. `k` is how hot it is."""
    s = Shader(name)
    pos, k = s.attr("flow"), s.attr("k")
    crack = s.node("TexVoronoi", {"Vector": pos, "Scale": 120.}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    lumps = s.noise(pos, 60, 5, rough=.7)
    heat = s.math("ADD", s.math("SUBTRACT", s.math("MULTIPLY", k, 1.05), s.math("MULTIPLY", crack, 1.5)), s.math("MULTIPLY", s.math("SUBTRACT", lumps, .5), .9))
    glow = s.ramp(heat, (.06, (.0, .0, .0)), (.24, (.60, .040, .001)), (.55, (1., .22, .008)), (.95, (1., .50, .060)))
    s.set(Base_Color=(.016, .012, .010, 1), Roughness=.9)
    s.put(s.p.inputs["Emission Color"], glow)
    s.put(s.p.inputs["Emission Strength"], s.math("MULTIPLY", s.ramp(heat, (.05, 0.), (.8, 1.)), 3.6 * much))
    s.bump(s.math("SUBTRACT", lumps, crack), .0020)
    return s.m


def flame():
    """Tongues of fire: clear at the edges and the tips. `k` goes from the root to the tip."""
    s = Shader("Flame")
    k, pos = s.attr("k"), s.geometry("Position")
    look = s.node("LayerWeight", {"Blend": .32}).outputs["Facing"]
    streak = s.noise(pos, 42, 4, (1, 1, .35))
    thick = s.math("MULTIPLY", s.ramp(look, (.10, 1.), (.85, 0.)), s.ramp(s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", streak, .5), .7)), (.10, 1.), (.95, 0.)))
    color = s.ramp(s.math("ADD", k, s.math("MULTIPLY", look, .55)), (.0, (1., .66, .14)), (.40, (1., .40, .022)), (1., (.95, .13, .002)))
    fire, clear, both = s.node("Emission", {"Color": color, "Strength": 1.9}), s.node("BsdfTransparent"), s.node("MixShader")
    s.t.links.new(s.math("MULTIPLY", thick, .85), both.inputs[0])
    s.t.links.new(clear.outputs[0], both.inputs[1])
    s.t.links.new(fire.outputs[0], both.inputs[2])
    s.t.links.new(both.outputs[0], s.t.nodes["Material Output"].inputs[0])
    return s.m


HIDE = ((.105, .060, .030), (.230, .142, .075))
MAKE = {
    "Hood": lambda: striped("Hood", brow=.0190),
    "HoodRim": lambda: woven("HoodRim", DEEP, (.060, .200, .190), None, wax=True, seed=4.),
    "Bill": lambda: striped("Bill", rim=True),
    "BillUnder": lambda: flat("BillUnder", (.230, .180, .110), (.400, .335, .225), .75, 30),
    "Feather": feather,
    "CapeBase": lambda: flat("CapeBase", (.030, .036, .040), (.075, .085, .090)),
    "CoatIvory": lambda: woven("CoatIvory", IVORY, (.700, .655, .550), None, seed=1., aged=.6),
    "CoatTeal": lambda: woven("CoatTeal", TEAL, (.050, .170, .155), None, IVORY, None, wide=.021, seed=3.),
    "SkirtIvory": lambda: netted("SkirtIvory", IVORY, (.700, .655, .550), TEAL, (.560, .500, .375), seed=1., aged=.75),
    "SkirtTeal": lambda: netted("SkirtTeal", TEAL, (.050, .170, .155), IVORY, (.0070, .095, .095), seed=3., aged=.25),
    "SleeveIvory": lambda: woven("SleeveIvory", ((.390, .340, .240), (.580, .520, .395)), (.680, .630, .520), None, seed=2., aged=.4),
    "SleeveTeal": lambda: woven("SleeveTeal", TEAL, (.050, .170, .155), None, seed=5.),
    **{"Trouser" + k: (lambda k=k, c=c: woven("Trouser" + k, c, tuple(v * 1.7 for v in c[1]), .52, seed=6.)) for k, c in dict(
        A=((.060, .050, .040), (.120, .102, .080)), B=((.120, .072, .030), (.210, .134, .062)), C=((.036, .046, .052), (.078, .094, .102)), D=((.082, .058, .038), (.150, .112, .076))).items()},
    **{"Hide" + k: (lambda k=k, c=c: leather("Hide" + k, *c, .235, (.60, .80))) for k, c in dict(
        A=HIDE, B=((.135, .068, .034), (.270, .150, .080)), C=((.070, .044, .028), (.160, .108, .068)), D=((.120, .080, .046), (.260, .185, .112))).items()},
    "Welt": lambda: leather("Welt", (.040, .024, .014), (.095, .058, .032), .12, (.6, .8)),
    "CorkSole": corky,
    "Fleece": fleece,
    "Tarred": lambda: flat("Tarred", (.034, .020, .011), (.090, .054, .028), .65, 60),
    "Belt": lambda: leather("Belt", (.046, .024, .012), (.112, .060, .030)),
    "Strap": lambda: leather("Strap", (.062, .031, .014), (.145, .080, .039)),
    "Bracer": lambda: leather("Bracer", (.038, .021, .012), (.095, .052, .028)),
    "Tab": lambda: leather("Tab", (.120, .062, .028), (.240, .140, .068)),
    "Thread": lambda: flat("Thread", (.400, .330, .210), (.640, .560, .400), .8, 60),
    "Cord": lambda: flat("Cord", (.230, .175, .105), (.480, .395, .265), .85, 60),
    "GoldCord": lambda: flat("GoldCord", (.420, .250, .060), (.660, .430, .130), .45, 60),
    "Gold": lambda: steel("Gold", (.790, .520, .185), (.20, .38), 0.),
    "Willow": lambda: timber("Willow", (.470, .360, .205), (.720, .610, .420)),
    "Horn": lambda: horn("Horn", (.014, .009, .006), (.120, .066, .034)),
    "PaleHorn": lambda: horn("PaleHorn", (.150, .100, .052), (.560, .460, .300), .30),
    "Silk": lambda: flat("Silk", (.0040, .085, .086), (.0120, .165, .160), .42, 50),
    "EelSkin": lambda: leather("EelSkin", (.050, .044, .034), (.150, .128, .096), None, (.30, .50)),
    "Bowstring": lambda: flat("Bowstring", (.520, .450, .320), (.740, .670, .520), .6, 60),
    "Serving": lambda: flat("Serving", (.050, .020, .012), (.120, .050, .026), .6, 60),
    "Shaft": lambda: flat("Shaft", (.380, .270, .145), (.600, .470, .290), .55, 24),
    "Point": lambda: steel("Point", (.62, .615, .60), (.28, .46), .25),
    "Wicker": lambda: withy("Wicker", (.330, .195, .066), (.700, .490, .205)),
    "WickerTeal": lambda: withy("WickerTeal", (.0040, .070, .070), (.014, .160, .150)),
    "Lining": lambda: flat("Lining", (.016, .011, .007), (.045, .030, .018)),
    "Plug": lambda: timber("Plug", (.140, .080, .038), (.310, .200, .105)),
    "Coals": coals,
    "Flame": flame,
    "Soot": lambda: steel("Soot", (.115, .105, .095), (.45, .65), .5),
    "Plate": lambda: steel("Plate", (.720, .705, .670), (.23, .40), .16),
    "CorkFloat": lambda: corky("CorkFloat"),
    "Duck": lambda: horn("Duck", (.060, .072, .075), (.620, .560, .440), .5),
    "Net": lambda: flat("Net", (.150, .115, .066), (.350, .280, .175), .85, 60),
    "SkinA": lambda: skin("SkinA", (.290, .160, .098), (.430, .262, .172), (.420, .130, .085), .45, .40),
    "SkinB": lambda: skin("SkinB", (.400, .245, .175), (.550, .372, .280), (.520, .175, .130), .60, .25),
    "SkinC": lambda: skin("SkinC", (.125, .062, .034), (.215, .118, .066), (.240, .070, .046), .20, .20),
    "SkinD": lambda: skin("SkinD", (.370, .205, .140), (.510, .325, .232), (.520, .140, .100), .55, .45),
    "EyeA": lambda: matter.eye("EyeA", (.090, .080, .040), (.105, .130, .085)),
    "EyeB": lambda: matter.eye("EyeB", (.110, .062, .024), (.120, .074, .034)),
    "EyeC": lambda: matter.eye("EyeC", (.050, .024, .010), (.052, .028, .013)),
    "EyeD": lambda: matter.eye("EyeD", (.120, .130, .110), (.140, .200, .230)),
    "HairA": lambda: matter.hair("HairA", (0., (.018, .012, .008)), (.45, (.070, .045, .029)), (.78, (.170, .125, .090)), (1., (.420, .380, .330))),
    "HairB": lambda: matter.hair("HairB", (0., (.060, .020, .007)), (.45, (.215, .078, .026)), (1., (.480, .230, .095))),
    "HairC": lambda: matter.hair("HairC", (0., (.004, .003, .0025)), (.5, (.013, .009, .007)), (1., (.050, .036, .028))),
    "HairD": lambda: matter.hair("HairD", (0., (.280, .260, .230)), (.45, (.520, .495, .450)), (1., (.760, .735, .690))),
}
del SILT


def make(name):
    return (MAKE.get(name) or stuff.MAKE[name])()
