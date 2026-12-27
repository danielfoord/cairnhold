"""What the Bridgeward is made of. The recipes started from the Fordwright's `looks.py` and
the Fordlance's, and are changed for wet stone, salt-stained steel and quilted cloth."""

import random
from math import cos, sin

from kit import TAU, Shader

TEAL = ((.0035, .056, .058), (.0080, .100, .100))
IVORY = ((.400, .345, .245), (.600, .535, .405))


def height(s, pos):
    return s.node("SeparateXYZ", {0: pos}).outputs[2]


def between(s, x, low, high):
    return s.math("MULTIPLY", s.math("GREATER_THAN", x, low), s.math("LESS_THAN", x, high))


def soaked(s, pos, c, level, much=1.):
    """River water has dried on it: darker below a wandering line, with silt along the line."""
    z = s.math("ADD", height(s, pos), s.math("MULTIPLY", s.math("SUBTRACT", s.noise(pos, 6, 7, rough=.65), .5), .24))
    patches = s.ramp(s.noise(pos, 9, 4), (.36, .15), (.66, 1.))
    wet = s.math("MULTIPLY", s.math("MULTIPLY", s.ramp(z, (level - .030, 1.), (level + .010, 0.)), patches), .40 * much)
    line = s.math("MULTIPLY", s.math("MULTIPLY", s.ramp(z, (level - .022, 0.), (level - .003, 1.), (level + .005, 0.)), patches), .34 * much)
    c = s.mix(wet, c, (.085, .070, .046), "MULTIPLY")
    c = s.mix(s.math("MULTIPLY", wet, .55), c, (.095, .080, .054))
    return s.mix(line, c, (.150, .125, .088))


def cloth(name, tones, thread, level=.60, much=1., banded=False, deep=.70):
    """Wool or linen. `flow` has metres across, down, and to the nearest edge. If it's `banded`,
    it has an ivory hem with a teal wave in it, under a gold cord."""
    s = Shader(name)
    x, y, edge = s.node("SeparateXYZ", {0: s.attr("flow")}).outputs[:3]
    pos = s.geometry("Position")
    worn, fine = s.noise(pos, 8, 6), s.noise(pos, 260, 6, rough=.7)
    sine = lambda v: s.math("SINE", s.math("MULTIPLY", v, 2600.))
    weave = s.math("ADD", sine(x), sine(y))
    c = s.mix(worn, *tones)
    c = s.mix(s.ramp(s.noise(pos, 3.1, 4), (.40, 0.), (.70, .40)), c, tuple(t * 1.55 + .012 for t in tones[1]))  # Faded by the sun.
    gold = 0.
    if banded:
        ivory = s.mix(worn, *IVORY)
        c = s.mix(s.math("LESS_THAN", edge, .050), c, ivory)
        line = s.math("ADD", .0235, s.math("MULTIPLY", s.math("SINE", s.math("MULTIPLY", x, TAU / .062)), .0085))
        on = s.math("LESS_THAN", s.math("ABSOLUTE", s.math("SUBTRACT", edge, line)), .0034)
        c = s.mix(on, c, tuple(t * 1.1 for t in TEAL[1]))
        gold = between(s, edge, .0475, .0545)
        c = s.mix(gold, c, (.560, .330, .085))
    ridge = s.ramp(s.geometry("Pointiness"), (.515, 0.), (.60, .22))  # Faded where it rubs.
    c = s.mix(s.math("MULTIPLY", ridge, s.ramp(fine, (.35, .2), (.65, 1.))), c, thread)
    c = soaked(s, pos, c, level, much)
    c = s.mix(s.ramp(s.cavity(.030), (.10, deep), (.80, 0.)), c, tuple(t * .20 for t in tones[0]))
    s.set(Base_Color=c, Roughness=.92 if not banded else s.mix(gold, (.92,) * 3, (.48,) * 3), Specular_IOR_Level=.25, Sheen_Weight=.20, Sheen_Roughness=.5)
    h = s.math("ADD", s.math("MULTIPLY", weave, .06), s.math("MULTIPLY", fine, 1.3))
    s.bump(s.math("ADD", h, s.math("MULTIPLY", gold, 1.2)) if banded else h, .0014)
    return s.m


def leather(name, low, high, wet=None, rough=(.48, .72)):
    """`k` is 1 on edges and straps, which are darker, and 2 on thread."""
    s = Shader(name)
    pos, k = s.geometry("Position"), s.attr("k")
    grain, broad, scratch = s.noise(pos, 190, 6), s.noise(pos, 10, 6), s.noise(pos, 38, 5, (1, .10, .35), .7)
    c = s.mix(broad, low, high)
    c = s.mix(s.ramp(scratch, (.60, 0.), (.70, .45)), c, tuple(min(x * 1.8, 1) for x in high))
    c = s.mix(s.math("MULTIPLY", s.math("MINIMUM", k, 1.), .60), c, tuple(x * .45 for x in low))
    c = s.mix(s.ramp(s.geometry("Pointiness"), (.515, 0.), (.58, .55)), c, tuple(min(x * 1.9, 1) for x in high))
    c = s.mix(s.math("GREATER_THAN", k, 1.5), c, (.330, .260, .160))
    r = s.ramp(grain, (.3, rough[0]), (.7, rough[1]))
    if wet:
        c = soaked(s, pos, c, wet, 1.3)
        z = height(s, pos)
        lumps, spots = s.noise(pos, 34, 8, rough=.7), s.noise(pos, 120, 4)
        mud = s.ramp(s.math("SUBTRACT", s.math("ADD", s.math("MULTIPLY", lumps, .100), s.math("MULTIPLY", spots, .03)), z), (.030, 0.), (.052, .9))
        c = s.mix(mud, c, s.mix(lumps, (.042, .033, .023), (.108, .087, .060)))
        r = s.math("ADD", r, s.math("MULTIPLY", mud, .2))
    c = s.mix(s.ramp(s.cavity(.018), (.15, .85), (.80, 0.)), c, tuple(x * .15 for x in low))
    s.set(Base_Color=c, Roughness=r, Specular_IOR_Level=.38)
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", scratch, .6)), .0013)
    return s.m


def steel(name="Steel", color=(.56, .58, .60), rough=(.24, .42), rust=.35, brushed=(1, .12, .05), along=False, river=False):
    """Used steel: scratched, stained in the corners, and a little rusty. On a blade it is polished
    `along` z of `flow`. If it's from the river,
    the metal has a pattern like flowing water, along z of `flow`."""
    s = Shader(name)
    pos = s.geometry("Position")
    broad, fine = s.noise(pos, 11, 6, rough=.65), s.noise(pos, 190, 5)
    scratch = s.noise(pos, 60, 3, brushed, .7)
    dirt = s.ramp(s.cavity(.014), (.20, 1.), (.80, 0.))
    spots = s.math("MULTIPLY", s.ramp(s.noise(pos, 42, 8, rough=.7), (.60, 0.), (.72, 1.)), rust)
    c = s.mix(s.ramp(broad, (.35, 0.), (.70, .55)), color, tuple(x * .60 for x in color))
    r = s.ramp(broad, (.3, rough[0]), (.7, rough[1]))
    h = s.math("ADD", s.math("MULTIPLY", fine, .35), scratch)
    if along:
        h = s.math("ADD", s.math("MULTIPLY", fine, .20), s.math("MULTIPLY", s.noise(s.attr("flow"), 140, 4, (1, 1, .015)), .35))
    if river:
        split = s.node("SeparateXYZ", {0: s.attr("flow")})
        bent = s.node("CombineXYZ", {0: split.outputs[0], 1: split.outputs[1], 2: s.math("MULTIPLY", split.outputs[2], .13)}).outputs[0]
        swirl = s.noise(bent, 30, 2, rough=.45)
        lines = s.math("SINE", s.math("ADD", s.math("MULTIPLY", swirl, 74.), s.math("MULTIPLY", split.outputs[0], 160.)))
        flow = s.ramp(lines, (-.55, 0.), (.70, 1.))
        c = s.mix(flow, (.330, .520, .570), (.900, .950, .965))
        r = s.mix(flow, (.34,) * 3, (.22,) * 3)
        h = s.math("ADD", s.math("MULTIPLY", h, .15), s.math("MULTIPLY", flow, .09))
    c = s.mix(s.math("MULTIPLY", spots, .75), c, (.115, .052, .024))
    c = s.mix(s.math("MULTIPLY", dirt, .85), c, (.034, .027, .020))
    s.set(Base_Color=c, Metallic=s.math("SUBTRACT", .74 if river else 1., s.math("MULTIPLY", s.math("MAXIMUM", spots, s.math("MULTIPLY", dirt, .6)), .7)),
          Roughness=s.math("ADD", r, s.math("MULTIPLY", s.math("MAXIMUM", dirt, spots), .35)))
    s.bump(h, .0008)
    return s.m


def mail_links():
    """`k` is a tone for each ring."""
    s = Shader("Mail")
    pos, k = s.geometry("Position"), s.attr("k")
    c = s.mix(k, (.250, .262, .275), (.430, .445, .460))
    c = s.mix(s.ramp(s.noise(pos, 13, 6), (.56, 0.), (.72, .55)), c, (.130, .082, .050))
    s.set(Base_Color=c, Metallic=1., Roughness=.36)
    return s.m


def mail_base():
    """What is behind the rings."""
    s = Shader("MailBase")
    s.set(Base_Color=(.022, .026, .028, 1), Metallic=.3, Roughness=.7)
    return s.m


def skin(name, dark, light, blood, spots=.35):
    """`flow` has how red it is, how much hair grows in it, and whether it's a nail. `k` has
    creases and tired skin."""
    s = Shader(name)
    pos, k = s.geometry("Position"), s.attr("k")
    red, hair, nail = s.node("SeparateXYZ", {0: s.attr("flow")}).outputs[:3]
    broad, patches, fine = s.noise(pos, 17, 5), s.noise(pos, 75, 5, rough=.7), s.noise(pos, 420, 5, rough=.7)
    pores = s.node("TexVoronoi", {"Vector": pos, "Scale": 1500.}).outputs["Distance"]
    pit = s.math("MULTIPLY", s.ramp(pores, (.05, 1.), (.38, 0.)), s.ramp(patches, (.35, .2), (.65, 1.)))
    shade = lambda much: tuple(x * much for x in dark)
    c = s.mix(broad, dark, light)
    c = s.mix(s.ramp(patches, (.36, .40), (.60, 0.)), c, tuple(a * .6 + b * .4 for a, b in zip(shade(.8), blood)))
    c = s.mix(s.math("MULTIPLY", s.math("MINIMUM", red, 1.), s.ramp(patches, (.30, .50), (.70, .85))), c, blood)
    c = s.mix(s.ramp(s.noise(pos, 150, 2), (.64, 0.), (.72, spots)), c, shade(.62))
    c = s.mix(s.math("MULTIPLY", hair, .72), c, tuple(x * .30 + .008 for x in dark))
    c = s.mix(s.math("MULTIPLY", k, .55), c, shade(.42))
    c = s.mix(s.math("MULTIPLY", pit, .07), c, shade(.40))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.cavity(.006), (.2, .75), (.9, 0.)), .6), c, shade(.32))
    c = s.mix(nail, c, tuple(x * .75 + .10 for x in light))
    s.set(Base_Color=c, Roughness=s.mix(nail, s.ramp(fine, (.3, .50), (.7, .72)), (.36,) * 3), Specular_IOR_Level=.32,
          Subsurface_Weight=.09, Subsurface_Radius=(1., .35, .18), Subsurface_Scale=.004)
    s.bump(s.math("SUBTRACT", s.math("ADD", fine, s.math("MULTIPLY", patches, .6)), s.math("MULTIPLY", pit, .38)), .0009)
    return s.m


def eye(name, inner, outer):
    """`k` is the angle from the middle of the pupil, and `flow` ends with the height."""
    s = Shader(name)
    k = s.attr("k")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    around = s.node("CombineXYZ", {0: split.outputs[0], 1: split.outputs[1], 2: s.math("MULTIPLY", k, .25)}).outputs[0]
    fibres = s.noise(around, 7, 4)
    iris = s.mix(fibres, tuple(x * .5 for x in outer), outer)
    iris = s.mix(s.ramp(k, (.20, .8), (.34, 0.)), iris, inner)
    white = s.mix(s.ramp(s.noise(s.geometry("Position"), 330, 5, (1, .2, 1)), (.50, 0.), (.66, .45)), (.330, .290, .250), (.270, .100, .076))
    white = s.mix(s.ramp(k, (.62, 0.), (1.15, .75)), white, (.260, .150, .115))
    c = s.mix(s.ramp(k, (.480, 0.), (.530, 1.)), iris, white)
    c = s.mix(s.ramp(k, (.430, 0.), (.485, .85), (.535, 0.)), c, (.012, .014, .013))
    c = s.mix(s.ramp(k, (.170, 1.), (.195, 0.)), c, (.002, .002, .002))
    c = s.mix(s.ramp(split.outputs[2], (.05, 0.), (.32, .80)), c, (.012, .008, .006))  # The shadow of the upper lid.
    s.set(Base_Color=c, Roughness=.10, Specular_IOR_Level=.5, Coat_Weight=.6, Coat_Roughness=.04)
    return s.m


def hair(name, *stops):
    """`k` goes from dark to pale."""
    s = Shader(name)
    s.set(Base_Color=s.ramp(s.attr("k"), *stops), Roughness=.50, Specular_IOR_Level=.35, Sheen_Weight=.1)
    return s.m


def bristle(name, low, high, tip):
    """Horsehair for a crest. `k` goes from its root to its tip, and `flow` has the strand."""
    s = Shader(name)
    k = s.attr("k")
    strand = s.noise(s.attr("flow"), 900, 3, (1, 1, .04))
    c = s.mix(strand, low, high)
    c = s.mix(s.ramp(k, (.70, 0.), (1., .7)), c, tip)
    c = s.mix(s.ramp(k, (0., .85), (.35, 0.)), c, tuple(x * .28 for x in low))
    s.set(Base_Color=c, Roughness=.55, Sheen_Weight=.3, Specular_IOR_Level=.35)
    s.bump(strand, .0012)
    return s.m


def shield_face(name, seed, scars):
    """Painted boards. `flow` has metres along, up, and out from the middle. The bridge and the
    waves are raised work: here is only the ground, its wear, and the cuts."""
    s = Shader(name)
    x, y, far = s.node("SeparateXYZ", {0: s.attr("flow")}).outputs[:3]
    k = s.attr("k")
    moved = s.node("CombineXYZ", {0: s.math("ADD", x, seed * 3.7), 1: s.math("ADD", y, seed * 1.9), 2: seed}).outputs[0]
    worn, grain = s.noise(moved, 7, 6), s.noise(moved, 60, 6, (.10, 1, 1))
    teal = s.mix(worn, (.0032, .058, .060), (.0085, .118, .116))
    ivory = s.mix(worn, *IVORY)
    c = s.mix(s.math("GREATER_THAN", k, .5), teal, ivory)
    c = s.mix(s.math("GREATER_THAN", k, 1.5), c, s.mix(worn, (.480, .290, .080), (.640, .410, .140)))
    c = s.mix(s.ramp(grain, (.35, .22), (.55, 0.)), c, (.004, .030, .030), "MULTIPLY")
    wood = s.mix(grain, (.120, .068, .034), (.300, .195, .105))
    chip = s.ramp(s.math("ADD", s.noise(moved, 21, 9, (.5, 1, 1), .68), s.math("MULTIPLY", s.ramp(far, (.80, 0.), (1., 1.)), .055)), (.640, 0.), (.655, 1.))
    own = random.Random(int(seed * 10))  # Cuts, mostly from above.
    cuts = 0.
    for _ in range(scars):
        a, away, turn = own.uniform(.5, 2.6), own.uniform(.05, .85) * .33, own.uniform(0, TAU)
        cx, cy, long, thin = cos(turn) * away, sin(turn) * away, own.uniform(.018, .062), own.uniform(.0010, .0022)
        dx, dy = s.math("SUBTRACT", x, cx), s.math("SUBTRACT", y, cy)
        along = s.math("ADD", s.math("MULTIPLY", dx, cos(a)), s.math("MULTIPLY", dy, sin(a)))
        across = s.math("ADD", s.math("MULTIPLY", dx, -sin(a)), s.math("MULTIPLY", dy, cos(a)))
        across = s.math("ADD", across, s.math("MULTIPLY", s.math("SUBTRACT", worn, .5), .02))
        width = s.math("MULTIPLY", s.math("SUBTRACT", 1., s.math("POWER", s.math("DIVIDE", s.math("ABSOLUTE", along), long), 2.)), thin)
        cuts = s.math("MAXIMUM", cuts, s.math("LESS_THAN", s.math("ABSOLUTE", across), width))
    bare = s.math("MAXIMUM", chip, cuts)
    c = s.mix(bare, c, wood)
    c = s.mix(s.ramp(s.cavity(.020), (.2, .80), (.8, 0.)), c, (.014, .012, .008))
    s.set(Base_Color=c, Roughness=s.mix(bare, (.46,) * 3, (.8,) * 3), Specular_IOR_Level=.4)
    s.bump(s.math("SUBTRACT", s.math("MULTIPLY", grain, .35), bare), .0016)
    return s.m


def enamel(name, tones):
    """Paint on steel, chipped along its edges."""
    s = Shader(name)
    pos = s.geometry("Position")
    worn = s.noise(pos, 24, 5)
    chip = s.ramp(s.math("ADD", s.noise(pos, 75, 7, rough=.68), s.math("MULTIPLY", s.ramp(s.geometry("Pointiness"), (.50, 0.), (.58, 1.)), .10)), (.650, 0.), (.665, 1.))
    c = s.mix(chip, s.mix(worn, *tones), (.30, .30, .30))
    c = s.mix(s.ramp(s.cavity(.012), (.2, .75), (.8, 0.)), c, (.020, .018, .012))
    s.set(Base_Color=c, Metallic=s.math("MULTIPLY", chip, .9), Roughness=s.mix(chip, s.mix(worn, (.34,) * 3, (.48,) * 3), (.40,) * 3), Coat_Weight=.2)
    s.bump(s.math("SUBTRACT", s.math("MULTIPLY", worn, .3), chip), .0007)
    return s.m


def bone():
    """`k` goes from the mouth of the horn to its dark tip."""
    s = Shader("Bone")
    streak = s.noise(s.attr("flow"), 60, 5, (1, 1, .12))
    c = s.mix(streak, (.340, .250, .140), (.600, .500, .340))
    c = s.mix(s.ramp(s.attr("k"), (.45, 0.), (1., .92)), c, (.028, .020, .014))
    s.set(Base_Color=c, Roughness=.34, Specular_IOR_Level=.5)
    s.bump(streak, .0008)
    return s.m


def timber(name, low, high):
    """Grain along y of `flow`."""
    s = Shader(name)
    flow, pos = s.attr("flow"), s.geometry("Position")
    rings, fine = s.noise(flow, 46, 5, (1, .045, 1)), s.noise(flow, 300, 5, (1, .045, 1))
    c = s.mix(s.ramp(rings, (.36, 0.), (.64, 1.)), low, high)
    c = s.mix(s.ramp(fine, (.42, .55), (.60, 0.)), c, tuple(x * .55 for x in low))
    c = s.mix(s.ramp(s.noise(pos, 7, 7), (.52, 0.), (.72, .45)), c, tuple(x * .45 + .01 for x in low))
    c = s.mix(s.ramp(s.cavity(.02), (.15, .85), (.80, 0.)), c, tuple(x * .16 for x in low))
    s.set(Base_Color=c, Roughness=s.ramp(fine, (.3, .56), (.7, .80)), Specular_IOR_Level=.35)
    s.bump(s.math("ADD", fine, rings), .0012)
    return s.m


def rope():
    s = Shader("Rope")
    fine = s.noise(s.attr("flow"), 700, 4, (1, .12, 1))
    c = s.mix(fine, (.200, .140, .078), (.430, .335, .210))
    c = s.mix(s.ramp(s.cavity(.012), (.15, .85), (.85, 0.)), c, (.030, .021, .012))
    s.set(Base_Color=c, Roughness=.85, Sheen_Weight=.25)
    s.bump(fine, .0010)
    return s.m


HIDE = ((.050, .024, .012), (.118, .060, .029))
MAKE = {
    "Teal": lambda: cloth("Teal", TEAL, (.050, .170, .155), .30),
    "Coat": lambda: cloth("Coat", TEAL, (.050, .170, .155), .630, 1., True),
    "Ivory": lambda: cloth("Ivory", IVORY, (.640, .590, .480), .30),
    "Linen": lambda: cloth("Linen", ((.170, .145, .105), (.270, .235, .175)), (.330, .300, .240), .30, deep=.15),
    "Wool": lambda: cloth("Wool", ((.042, .038, .034), (.082, .074, .064)), (.130, .118, .100), .40, 0.),
    "Boot": lambda: leather("Boot", (.030, .017, .010), (.078, .042, .023), .215, (.40, .66)),
    "Sole": lambda: leather("Sole", (.020, .013, .009), (.052, .034, .022), .12, (.62, .84)),
    "Leather": lambda: leather("Leather", *HIDE),
    "PaleLeather": lambda: leather("PaleLeather", (.085, .042, .018), (.190, .104, .050)),
    "Steel": steel,
    "Iron": lambda: steel("Iron", (.30, .30, .30), (.38, .58), .8),
    "Blade": lambda: steel("Blade", (.60, .62, .64), (.30, .46), .22, along=True),
    "RiverSteel": lambda: steel("RiverSteel", rust=0., river=True),
    "Plate": lambda: steel("Plate", (.66, .69, .71), (.27, .42), .12),
    "Brass": lambda: steel("Brass", (.72, .46, .160), (.24, .44), 0.),
    "Mail": mail_links,
    "MailBrass": lambda: steel("MailBrass", (.70, .45, .150), (.28, .42), 0.),
    "MailBase": mail_base,
    "Boards": lambda: timber("Boards", (.105, .062, .032), (.250, .165, .092)),
    "Rope": rope,
    "Cap": lambda: cloth("Cap", ((.330, .290, .215), (.480, .430, .330)), (.560, .520, .430), -5.),
    "EnamelIvory": lambda: enamel("EnamelIvory", ((.500, .440, .320), (.680, .615, .480))),
    "EnamelTeal": lambda: enamel("EnamelTeal", ((.0035, .062, .064), (.0085, .118, .114))),
    "Horsehair": lambda: bristle("Horsehair", (.480, .420, .305), (.700, .640, .510), (.760, .710, .590)),
    "Bone": bone,
    "ShieldFaceA": lambda: shield_face("ShieldFaceA", 1., 7),
    "ShieldFaceB": lambda: shield_face("ShieldFaceB", 2.3, 4),
    "ShieldFaceC": lambda: shield_face("ShieldFaceC", 4.1, 15),
    "ShieldFaceD": lambda: shield_face("ShieldFaceD", 5.6, 2),
    "EyeA": lambda: eye("EyeA", (.110, .062, .024), (.110, .070, .036)),
    "EyeB": lambda: eye("EyeB", (.050, .024, .010), (.045, .024, .012)),
    "EyeC": lambda: eye("EyeC", (.120, .130, .110), (.150, .205, .235)),
    "EyeD": lambda: eye("EyeD", (.090, .066, .024), (.090, .110, .062)),
    "HairA": lambda: hair("HairA", (0., (.012, .007, .004)), (.45, (.040, .023, .013)), (1., (.130, .080, .046))),
    "HairB": lambda: hair("HairB", (0., (.004, .003, .0025)), (.5, (.013, .009, .007)), (1., (.050, .036, .028))),
    "HairC": lambda: hair("HairC", (0., (.110, .096, .080)), (.45, (.330, .305, .270)), (1., (.620, .590, .540))),
    "HairD": lambda: hair("HairD", (0., (.007, .005, .004)), (.5, (.022, .014, .010)), (1., (.075, .050, .034))),
    "SkinA": lambda: skin("SkinA", (.265, .148, .092), (.390, .232, .152), (.370, .130, .090)),
    "SkinB": lambda: skin("SkinB", (.082, .041, .024), (.155, .083, .050), (.190, .056, .045), .2),
    "SkinC": lambda: skin("SkinC", (.360, .215, .150), (.500, .325, .240), (.480, .165, .125), .5),
    "SkinD": lambda: skin("SkinD", (.170, .090, .050), (.270, .152, .088), (.270, .090, .060), .3),
}


def make(name):
    return MAKE[name]()
