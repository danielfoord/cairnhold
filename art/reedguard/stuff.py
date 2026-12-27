"""What the Reedguard is made of: painted steel, waxed cloth and linen that have been in the river many
times. Some recipes are the Bridgeward's `matter.py` as they are, others started from them."""

import random
from math import cos, sin

import matter
from kit import Shader
from matter import between, height, leather, soaked, steel, timber

TEAL, IVORY = matter.TEAL, matter.IVORY
GOLD = (.560, .330, .085)
SILT, WET = (.150, .125, .088), (.095, .080, .054)


def split(s, name):
    return s.node("SeparateXYZ", {0: s.attr(name)}).outputs[:3]


def shifted(s, pos, seed):
    return s.node("VectorMath", {0: pos, 1: (seed * 3.7, seed * 1.9, seed)}, operation="ADD").outputs[0]


def woven(name, tones, thread, level, hem=None, line=None, wide=.058, wax=False, much=1.4, deep=.75, seed=0., silt=0., aged=0.):
    """Linen or wool. `flow` has metres across, down, and to the nearest edge. `hem` is what
    colours its border has, between gold cords, and `line` those of the reeds on it. `wax` keeps
    the water out: it shines a little, and turns pale where it has been folded. `silt` is how far
    up from its edge the river has left its mud, and `aged` how brown it has become in places."""
    s = Shader(name)
    x, y, edge = split(s, "flow")
    pos = s.geometry("Position")
    at = shifted(s, pos, seed)
    worn, fine = s.noise(at, 8, 6), s.noise(pos, 260, 6, rough=.7)
    sine = lambda v: s.math("SINE", s.math("MULTIPLY", v, 2100.))
    weave = s.math("ADD", sine(x), sine(y))
    c = s.mix(worn, *tones)
    c = s.mix(s.ramp(s.noise(at, 3.1, 4), (.40, 0.), (.70, .45)), c, tuple(t * 1.4 + .010 for t in tones[1]))
    c = s.mix(s.ramp(s.noise(at, 5.5, 7, rough=.68), (.50, 0.), (.66, .42)), c, tuple(a * .55 + b * .20 for a, b in zip(tones[0], SILT)))  # Old stains.
    if aged:
        c = s.mix(s.math("MULTIPLY", s.ramp(s.noise(at, 5, 7, (1, 1, .55), .66), (.42, 0.), (.62, 1.)), aged), c, (.66, .54, .38), "MULTIPLY")
    slub = s.noise(pos, 90, 3, (.12, 1, 1))
    c = s.mix(s.ramp(slub, (.55, 0.), (.75, .20)), c, thread)
    gold = 0.
    if hem:
        band = s.mix(worn, *hem)
        c = s.mix(s.math("LESS_THAN", edge, wide), c, band)
        if line:  # Reeds: leaves that lean both ways, side by side.
            u = s.math("DIVIDE", x, .040)
            u = s.math("SUBTRACT", s.math("FRACT", u), .5)
            v = s.math("DIVIDE", s.math("SUBTRACT", edge, .008), wide - .020)
            curve = s.math("MULTIPLY", s.math("POWER", s.math("MAXIMUM", v, 0.), 1.7), .30)
            thin = s.math("MULTIPLY", s.math("SINE", s.math("MULTIPLY", s.math("MINIMUM", s.math("MAXIMUM", v, 0.), 1.), 3.1416)), .085)
            on = 0.
            for lean, broad in ((1., 1.), (-1., 1.), (0., .8)):
                far = s.math("ABSOLUTE", s.math("SUBTRACT", u, s.math("MULTIPLY", curve, lean)))
                on = s.math("MAXIMUM", on, s.math("LESS_THAN", far, s.math("MULTIPLY", thin, broad)))
            on = s.math("MULTIPLY", on, between(s, v, .0, 1.))
            c = s.mix(on, c, line)
        gold = s.math("MAXIMUM", between(s, edge, wide - .004, wide + .003), between(s, edge, .0020, .0065))
        c = s.mix(gold, c, GOLD)
    ridge = s.ramp(s.geometry("Pointiness"), (.512, 0.), (.58, .30 if not wax else .55))
    c = s.mix(s.math("MULTIPLY", ridge, s.ramp(fine, (.35, .3), (.65, 1.))), c, thread)
    if level:
        c = soaked(s, at, c, level, much)
        c = soaked(s, shifted(s, pos, seed + 5), c, level + .09, much * .5)
    if silt:
        lumps, runs = s.noise(at, 13, 8, rough=.68), s.noise(at, 26, 5, (1, 1, .12))
        up = s.math("SUBTRACT", s.math("DIVIDE", edge, silt), s.math("MULTIPLY", s.math("SUBTRACT", lumps, .5), 3.2))
        mud = s.math("MULTIPLY", s.ramp(up, (.05, 1.), (1.1, 0.)), s.ramp(fine, (.30, .55), (.60, 1.)))
        c = s.mix(s.math("MULTIPLY", mud, .72), c, s.mix(lumps, (.052, .041, .027), (.190, .155, .104)))
        c = s.mix(s.math("MULTIPLY", s.ramp(runs, (.52, 0.), (.70, .55)), s.ramp(s.math("DIVIDE", edge, silt), (.4, 1.), (3.6, 0.))), c, (.42, .34, .23), "MULTIPLY")
    c = s.mix(s.ramp(s.cavity(.030), (.10, deep), (.80, 0.)), c, tuple(t * .20 for t in tones[0]))
    r = s.ramp(s.noise(at, 14, 6), (.35, .58), (.70, .80)) if wax else (.90, .90, .90)
    s.set(Base_Color=c, Roughness=s.mix(gold, r, (.45,) * 3) if hem else (r if wax else .90), Specular_IOR_Level=.30 if wax else .22, Sheen_Weight=.06 if wax else .18, Sheen_Roughness=.5)
    h = s.math("ADD", s.math("MULTIPLY", weave, .03 if wax else .08), s.math("MULTIPLY", fine, .5 if wax else 1.4))
    s.bump(s.math("ADD", h, s.math("MULTIPLY", gold, 1.2)), .0013)
    return s.m


def scale(name, low, high, step=None, wear=1.):
    """Leaf-shaped scales of steel, painted ivory. The paint has gone from their edges, tips and
    ribs. `k` is the tone of each, and `flow` is where on it a point is: across, down, and a
    number of its own. With a `step`, which is how far the next row is as a share of their length,
    only the edge right under the row above is dark. `wear` is how dirty and rusty they are."""
    s = Shader(name)
    x, y, own = split(s, "flow")
    pos, k = s.geometry("Position"), s.attr("k")
    moved = s.node("CombineXYZ", {0: x, 1: s.math("MULTIPLY", y, 1.9), 2: s.math("MULTIPLY", own, 60.)}).outputs[0]
    broad, fine, worn = s.noise(pos, 13, 5), s.noise(pos, 190, 5), s.noise(moved, 2.6, 7, rough=.70)
    c = s.mix(s.ramp(k, (.10, 0.), (.90, 1.)), low, high)
    c = s.mix(s.ramp(worn, (.45, 0.), (.72, .45 * wear)), c, tuple(v * .62 for v in low))
    down = s.math("MAXIMUM", s.math("DIVIDE", s.math("SUBTRACT", y, .28), .72), 0.)
    half = s.math("SUBTRACT", 1.01, s.math("POWER", down, 1.60))  # As `scales.leaf`.
    edge = s.math("SUBTRACT", half, s.math("ABSOLUTE", x))
    bite = s.math("MULTIPLY", s.math("SUBTRACT", worn, .42), .42)
    rim = s.ramp(s.math("SUBTRACT", edge, bite), (.055, 1.), (.095, 0.))
    rib = s.math("MULTIPLY", s.ramp(s.math("ABSOLUTE", x), (.022, 1.), (.050, 0.)), s.ramp(worn, (.44, 0.), (.52, .9)))
    chip = s.ramp(s.math("ADD", worn, s.math("MULTIPLY", s.math("SUBTRACT", own, .5), .10)), (.655, 0.), (.675, 1.))
    bare = s.math("MAXIMUM", s.math("MAXIMUM", rim, rib), chip)
    rust = s.ramp(s.math("SUBTRACT", edge, bite), (.10, .55 * wear), (.24, 0.))
    c = s.mix(rust, c, (.300, .205, .115), "MULTIPLY")
    metal = s.mix(fine, (.130, .115, .095), (.420, .400, .360))
    c = s.mix(bare, c, metal)
    if step is None:
        dark = s.math("MULTIPLY", s.ramp(y, (.25, 1.), (.62, 0.)), .72)  # Shaded by the row above.
    else:  # Two of that row meet over the middle of this one. Their edges are those of `scales.leaf`.
        above = s.math("MULTIPLY", s.math("POWER", s.math("ADD", s.math("ABSOLUTE", x), .115), .625), .72)
        dark = s.math("MULTIPLY", s.ramp(s.math("SUBTRACT", y, s.math("ADD", above, .28 - step)), (.015, 1.), (.085, 0.)), .85)
    c = s.mix(dark, c, (.060, .044, .026))
    c = s.mix(s.ramp(broad, (.55, 0.), (.75, .40 * wear)), c, (.170, .130, .080))
    c = s.mix(s.ramp(s.cavity(.012), (.15, .92), (.85, 0.)), c, (.030, .022, .013))
    s.set(Base_Color=c, Metallic=s.math("MULTIPLY", bare, .85), Roughness=s.mix(bare, s.mix(worn, (.34,) * 3, (.54,) * 3), (.42,) * 3), Specular_IOR_Level=.45)
    s.bump(s.math("SUBTRACT", s.math("ADD", s.math("MULTIPLY", worn, .35), s.math("MULTIPLY", fine, .10)), s.math("MULTIPLY", bare, .9)), .0008)
    return s.m


def enamel(name, tones):
    """Paint on steel that has been out in all weathers: chipped at the edges, scratched, and
    with rust that has run from the bare spots."""
    s = Shader(name)
    pos = s.geometry("Position")
    worn, fine = s.noise(pos, 19, 6), s.noise(pos, 170, 4)
    ridge = s.ramp(s.geometry("Pointiness"), (.505, 0.), (.560, 1.))
    chip = s.ramp(s.math("ADD", s.noise(pos, 62, 8, rough=.70), s.math("MULTIPLY", ridge, .12)), (.625, 0.), (.640, 1.))
    halo = s.ramp(s.math("ADD", s.noise(pos, 62, 8, rough=.70), s.math("MULTIPLY", ridge, .12)), (.565, 0.), (.625, .75))
    scratch = s.ramp(s.noise(pos, 42, 3, (1, .07, .3), .72), (.655, 0.), (.672, .8))
    bare = s.math("MAXIMUM", chip, scratch)
    c = s.mix(worn, *tones)
    c = s.mix(s.ramp(s.noise(pos, 6, 6), (.46, 0.), (.70, .45)), c, tuple(a * .62 * b for a, b in zip(tones[0], (1., .93, .80))))
    c = s.mix(halo, c, (.300, .190, .100))
    c = s.mix(bare, c, s.mix(fine, (.075, .050, .034), (.30, .29, .28)))
    c = s.mix(s.ramp(s.cavity(.016), (.2, .80), (.85, 0.)), c, (.045, .034, .020))
    s.set(Base_Color=c, Metallic=s.math("MULTIPLY", bare, .7), Roughness=s.mix(bare, s.mix(worn, (.36,) * 3, (.56,) * 3), (.55,) * 3), Specular_IOR_Level=.42)
    s.bump(s.math("SUBTRACT", s.math("ADD", s.math("MULTIPLY", worn, .25), s.math("MULTIPLY", fine, .08)), bare), .0008)
    return s.m


def leaf_face(name, seed, scars, tallies):
    """The painted face of the shield. `k` is 0 for ivory, 1 for teal and 2 for gold. `flow` has
    metres along, up, and to the nearest edge. `tallies` are the notches that they have cut
    near its top: one for each charge that broke on it."""
    s = Shader(name)
    x, y, edge = split(s, "flow")
    k = s.attr("k")
    moved = s.node("CombineXYZ", {0: s.math("ADD", x, seed * 3.7), 1: s.math("ADD", y, seed * 1.9), 2: seed}).outputs[0]
    worn, grain, fine = s.noise(moved, 7, 6), s.noise(moved, 60, 6, (1, .10, 1)), s.noise(moved, 210, 5)
    ivory = s.mix(worn, (.440, .385, .275), (.640, .575, .440))
    teal = s.mix(worn, (.0032, .054, .056), (.0085, .112, .110))
    c = s.mix(s.math("GREATER_THAN", k, .5), ivory, teal)
    gilt = s.math("GREATER_THAN", k, 1.5)
    c = s.mix(gilt, c, s.mix(worn, (.480, .280, .070), (.640, .400, .125)))
    c = s.mix(s.ramp(grain, (.36, .30), (.56, 0.)), c, (.40, .36, .30), "MULTIPLY")
    wood = s.mix(grain, (.110, .062, .031), (.300, .195, .105))
    tear = s.math("ADD", s.noise(moved, 19, 9, (1, .55, 1), .68), s.math("MULTIPLY", s.ramp(edge, (.0, 1.), (.045, 0.)), .075))
    chip, halo = s.ramp(tear, (.640, 0.), (.654, 1.)), s.ramp(tear, (.585, 0.), (.640, .55))
    c = s.mix(halo, c, (.330, .240, .140), "MULTIPLY")
    own = random.Random(int(seed * 10))
    cuts = 0.

    def cut(cx, cy, a, long, thin, bent=.02):
        dx, dy = s.math("SUBTRACT", x, cx), s.math("SUBTRACT", y, cy)
        along = s.math("ADD", s.math("MULTIPLY", dx, cos(a)), s.math("MULTIPLY", dy, sin(a)))
        across = s.math("ADD", s.math("MULTIPLY", dx, -sin(a)), s.math("MULTIPLY", dy, cos(a)))
        across = s.math("ADD", across, s.math("MULTIPLY", s.math("SUBTRACT", worn, .5), bent))
        width = s.math("MULTIPLY", s.math("SUBTRACT", 1., s.math("POWER", s.math("ABSOLUTE", s.math("DIVIDE", along, long)), 2.)), thin)
        return s.math("LESS_THAN", s.math("ABSOLUTE", across), width)

    for _ in range(scars):
        cuts = s.math("MAXIMUM", cuts, cut(own.uniform(-.17, .17), own.uniform(-.38, .42), own.uniform(.3, 2.8), own.uniform(.020, .085), own.uniform(.0010, .0024)))
    for i in range(tallies):
        row, place = divmod(i, 5)
        crossing = place == 4
        cx, cy = .105 - row * .0 + (place * .011 if not crossing else .0165), .235 - row * .046
        cuts = s.math("MAXIMUM", cuts, cut(cx, cy, 1.45 if not crossing else .45, .0160 if not crossing else .0300, .0020, .004))
    bare = s.math("MAXIMUM", chip, cuts)
    c = s.mix(bare, c, wood)
    c = s.mix(s.math("MULTIPLY", gilt, s.math("MULTIPLY", bare, .5)), c, (.480, .280, .070))
    # Its foot stands in the river: silt, weed and mud.
    z = s.math("ADD", y, s.math("MULTIPLY", s.math("SUBTRACT", s.noise(moved, 7, 7, rough=.65), .5), .30))
    wet = s.math("MULTIPLY", s.ramp(s.math("ADD", z, .6), (.24, 1.), (.31, 0.)), s.ramp(s.noise(moved, 11, 5), (.30, .35), (.62, 1.)))
    c = s.mix(s.math("MULTIPLY", wet, .55), c, (.120, .105, .062))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.math("ADD", z, .6), (.27, 0.), (.305, 1.), (.325, 0.)), .45), c, (.170, .140, .092))
    run = s.ramp(s.noise(moved, 34, 5, (1, .06, 1)), (.56, 0.), (.72, .32))
    c = s.mix(run, c, (.230, .190, .120), "MULTIPLY")
    c = s.mix(s.ramp(s.cavity(.020), (.2, .80), (.8, 0.)), c, (.034, .027, .016))
    s.set(Base_Color=c, Roughness=s.mix(bare, s.mix(worn, (.40,) * 3, (.60,) * 3), (.8,) * 3), Specular_IOR_Level=.4)
    s.bump(s.math("SUBTRACT", s.math("ADD", s.math("MULTIPLY", grain, .45), s.math("MULTIPLY", fine, .12)), s.math("MULTIPLY", bare, 1.3)), .0016)
    return s.m


def skin(name, dark, light, blood, spots=.35, tan=.3):
    """`flow` has how red it is, how much hair grows in it, and whether it's a nail. `k` has
    creases and tired skin above 0, and scars below."""
    s = Shader(name)
    pos, k = s.geometry("Position"), s.attr("k")
    red, hair, nail = split(s, "flow")
    up = s.node("SeparateXYZ", {0: s.geometry("Normal")}).outputs[2]
    broad, patches, fine = s.noise(pos, 15, 5), s.noise(pos, 62, 6, rough=.72), s.noise(pos, 420, 5, rough=.7)
    pores = s.node("TexVoronoi", {"Vector": pos, "Scale": 900.}).outputs["Distance"]
    mesh = s.node("TexVoronoi", {"Vector": s.node("Mapping", {"Vector": pos, "Scale": (1., 1., 1.7)}).outputs[0], "Scale": 1150.}, feature="DISTANCE_TO_EDGE").outputs["Distance"]
    pit = s.math("MULTIPLY", s.ramp(pores, (.05, 1.), (.36, 0.)), s.ramp(patches, (.35, .25), (.65, 1.)))
    line = s.math("MULTIPLY", s.ramp(mesh, (.0, 1.), (.12, 0.)), s.ramp(patches, (.40, .1), (.68, 1.)))  # The fine net of lines that all skin has.
    shade = lambda much: tuple(x * much for x in dark)
    c = s.mix(s.ramp(broad, (.30, 0.), (.70, 1.)), dark, light)
    c = s.mix(s.math("MULTIPLY", s.math("MAXIMUM", up, 0.), tan), c, shade(.80))  # The sun has been on it.
    c = s.mix(s.ramp(patches, (.34, .50), (.58, 0.)), c, tuple(a * .6 + b * .4 for a, b in zip(shade(.8), blood)))
    c = s.mix(s.math("MULTIPLY", s.math("MINIMUM", red, 1.), s.ramp(patches, (.30, .50), (.70, .95))), c, blood)
    thread = s.node("TexVoronoi", {"Vector": s.node("VectorMath", {0: pos, 1: s.node("CombineXYZ", {0: s.math("MULTIPLY", patches, .012), 1: 0., 2: s.math("MULTIPLY", broad, .010)}).outputs[0]}, operation="ADD").outputs[0], "Scale": 170.},
                    feature="DISTANCE_TO_EDGE").outputs["Distance"]
    c = s.mix(s.math("MULTIPLY", s.ramp(thread, (0., .55), (.035, 0.)), s.ramp(red, (.25, 0.), (.60, 1.))), c, tuple(x * .8 for x in blood))  # Burst veins on nose and cheeks.
    c = s.mix(s.ramp(s.noise(pos, 150, 2), (.62, 0.), (.70, spots)), c, shade(.55))
    c = s.mix(s.ramp(s.noise(pos, 48, 2), (.68, 0.), (.72, spots * .8)), c, shade(.62))  # Spots that come with age.
    c = s.mix(s.math("MULTIPLY", hair, .60), c, tuple(x * .34 + a for x, a in zip(dark, (.010, .012, .014))))
    c = s.mix(s.math("MULTIPLY", s.math("MAXIMUM", k, 0.), .62), c, shade(.38))
    c = s.mix(s.math("MULTIPLY", s.math("MAXIMUM", s.math("MULTIPLY", k, -1.), 0.), .75), c, tuple(min(a * .75 + b * .55, 1.) for a, b in zip(light, blood)))
    c = s.mix(s.math("MULTIPLY", s.math("MAXIMUM", pit, s.math("MULTIPLY", line, .3)), .13), c, shade(.40))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.cavity(.006), (.2, .85), (.9, 0.)), .75), c, shade(.26))
    c = s.mix(s.math("MULTIPLY", nail, .85), c, tuple(x * .70 + .06 for x in light))
    r = s.ramp(s.math("ADD", s.math("MULTIPLY", fine, .6), s.math("MULTIPLY", broad, .4)), (.34, .40), (.66, .72))
    s.set(Base_Color=c, Roughness=s.mix(nail, r, (.40,) * 3), Specular_IOR_Level=.36, Subsurface_Weight=.07, Subsurface_Radius=(1., .30, .15), Subsurface_Scale=.0030)
    h = s.math("ADD", s.math("MULTIPLY", fine, .55), s.math("MULTIPLY", patches, .75))
    s.bump(s.math("SUBTRACT", h, s.math("ADD", s.math("MULTIPLY", pit, .40), s.math("MULTIPLY", line, .10))), .0010)
    return s.m


def muddy_wraps():
    """Strips of linen that have been in the river for years: brown from its silt, darker and
    caked with mud towards the foot."""
    s = Shader("Linen")
    pos = s.geometry("Position")
    z = height(s, pos)
    broad, lumps, fine = s.noise(pos, 11, 6), s.noise(pos, 38, 8, rough=.7), s.noise(pos, 300, 5, rough=.7)
    c = s.mix(broad, (.150, .118, .072), (.330, .280, .195))
    c = s.mix(s.ramp(s.noise(pos, 24, 6, (1, 1, 3.), .7), (.48, 0.), (.68, .55)), c, (.105, .078, .046))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.geometry("Pointiness"), (.510, 0.), (.570, .55)), s.ramp(fine, (.3, .3), (.7, 1.))), c, (.470, .420, .320))
    wet = s.ramp(s.math("ADD", z, s.math("MULTIPLY", s.math("SUBTRACT", broad, .5), .26)), (.20, .85), (.37, 0.))
    c = s.mix(wet, c, (.062, .047, .030))
    mud = s.ramp(s.math("SUBTRACT", s.math("ADD", .10, s.math("MULTIPLY", lumps, .22)), z), (-.045, 0.), (.030, .95))
    c = s.mix(mud, c, s.mix(lumps, (.044, .034, .023), (.112, .090, .062)))
    c = s.mix(s.ramp(s.cavity(.020), (.10, .9), (.85, 0.)), c, (.022, .016, .010))
    s.set(Base_Color=c, Roughness=s.mix(wet, (.92,) * 3, (.62,) * 3), Specular_IOR_Level=.28, Sheen_Weight=.10)
    weave = s.noise(pos, 700, 2, (1, 1, .35))
    s.bump(s.math("ADD", s.math("MULTIPLY", fine, 1.2), s.math("ADD", s.math("MULTIPLY", weave, .7), s.math("MULTIPLY", mud, lumps))), .0018)
    return s.m


def bulrush():
    """Tarred hair, brown like a bulrush. `k` goes up it."""
    s = Shader("Bulrush")
    pos = s.geometry("Position")
    fine, broad = s.noise(pos, 420, 5, rough=.75), s.noise(pos, 24, 5)
    c = s.mix(broad, (.050, .022, .009), (.140, .066, .026))
    c = s.mix(s.ramp(fine, (.45, 0.), (.70, .8)), c, (.250, .135, .058))
    c = s.mix(s.ramp(s.cavity(.006), (.1, .8), (.8, 0.)), c, (.018, .009, .004))
    s.set(Base_Color=c, Roughness=.85, Specular_IOR_Level=.25, Sheen_Weight=.35, Sheen_Roughness=.4)
    s.bump(fine, .0022)
    return s.m


def flat(name, low, high, rough=.8, scale=40):
    s = Shader(name)
    pos = s.geometry("Position")
    c = s.mix(s.noise(pos, scale, 6), low, high)
    c = s.mix(s.ramp(s.cavity(.010), (.15, .85), (.85, 0.)), c, tuple(x * .15 for x in low))
    s.set(Base_Color=c, Roughness=rough, Specular_IOR_Level=.35)
    s.bump(s.noise(pos, scale * 6, 5), .0008)
    return s.m


LINEN = ((.330, .285, .200), (.520, .465, .350))
HIDE = ((.036, .021, .012), (.092, .052, .028))
MAKE = {
    **matter.MAKE,
    "Skirt": lambda: woven("Skirt", IVORY, (.700, .655, .550), .760, TEAL, (.560, .500, .375), wide=.062, much=2.4, seed=1., silt=.150, aged=.85),
    "Sleeve": lambda: woven("Sleeve", LINEN, (.640, .590, .480), None, seed=2., aged=.55),
    "OldLinen": lambda: woven("OldLinen", ((.180, .140, .085), (.300, .245, .160)), (.480, .420, .310), None, seed=8.),
    "Collar": lambda: woven("Collar", TEAL, (.050, .170, .155), None, seed=3.),
    "Cape": lambda: woven("Cape", ((.0030, .040, .043), (.0070, .080, .082)), (.060, .200, .190), 1.02, IVORY, None, wide=.026, wax=True, much=.8, seed=4., silt=.050),
    "Cowl": lambda: woven("Cowl", ((.0030, .040, .043), (.0070, .080, .082)), (.060, .200, .190), None, wax=True, seed=4.),
    "TealCloth": lambda: woven("TealCloth", TEAL, (.050, .170, .155), None, seed=6.),
    "Linen": lambda: muddy_wraps(),
    "Scale": lambda: scale("Scale", (.400, .340, .235), (.600, .535, .405)),
    "ScaleBase": lambda: flat("ScaleBase", (.030, .022, .014), (.070, .050, .030)),
    "EnamelIvory": lambda: enamel("EnamelIvory", ((.480, .420, .300), (.680, .615, .475))),
    "Wader": lambda: leather("Wader", *HIDE, .560, (.36, .62)),
    "Foot": lambda: leather("Foot", (.026, .016, .010), (.070, .041, .024), .230, (.40, .68)),
    "Sole": lambda: leather("Sole", (.020, .013, .009), (.052, .034, .022), .12, (.62, .84)),
    "Bracer": lambda: leather("Bracer", (.050, .025, .012), (.125, .066, .032)),
    "Black": lambda: leather("Black", (.010, .008, .007), (.032, .024, .018)),
    "Cord": lambda: flat("Cord", (.230, .175, .105), (.480, .395, .265), .85, 60),
    "Tarred": lambda: flat("Tarred", (.040, .024, .012), (.105, .064, .032), .7, 60),
    "Ash": lambda: timber("Ash", (.330, .235, .130), (.560, .430, .265)),
    "Bulrush": bulrush,
    "BadgeDark": lambda: flat("BadgeDark", (.050, .022, .010), (.120, .060, .026), .6),
    "Steel": lambda: steel("Steel", (.52, .54, .56), (.28, .50), .55),
    "Dull": lambda: steel("Dull", (.26, .255, .25), (.42, .62), .70),
    "Plate": lambda: steel("Plate", (.68, .71, .73), (.24, .42), .20),
    "Point": lambda: steel("Point", (.58, .60, .62), (.28, .46), .30, along=True),
    "Lead": lambda: steel("Lead", (.20, .21, .22), (.50, .70), 0.),
    "Reed": lambda: flat("Reed", (.330, .245, .105), (.560, .450, .230), .5, 30),
    "ReedLeaf": lambda: flat("ReedLeaf", (.105, .120, .035), (.260, .255, .085), .6, 30),
    "Gourd": lambda: flat("Gourd", (.230, .110, .034), (.430, .240, .085), .36, 16),
    "Cork": lambda: flat("Cork", (.200, .125, .066), (.370, .250, .145), .85),
    "Leaf A": lambda: leaf_face("Leaf A", 1.3, 9, 7),
    "Leaf B": lambda: leaf_face("Leaf B", 2.6, 5, 4),
    "Leaf C": lambda: leaf_face("Leaf C", 4.4, 15, 14),
    "Leaf D": lambda: leaf_face("Leaf D", 6.1, 10, 9),
    "SkinA": lambda: skin("SkinA", (.285, .155, .100), (.430, .262, .180), (.420, .125, .085), .55, .45),
    "SkinB": lambda: skin("SkinB", (.250, .135, .078), (.375, .222, .138), (.360, .115, .075), .40, .35),
    "SkinC": lambda: skin("SkinC", (.052, .026, .016), (.108, .057, .035), (.130, .036, .028), .30, .2),
    "SkinD": lambda: skin("SkinD", (.180, .094, .050), (.285, .158, .090), (.300, .092, .058), .45, .35),
    "EyeA": lambda: matter.eye("EyeA", (.120, .130, .110), (.130, .190, .215)),
    "EyeB": lambda: matter.eye("EyeB", (.100, .080, .030), (.100, .125, .070)),
    "EyeC": lambda: matter.eye("EyeC", (.050, .024, .010), (.045, .024, .012)),
    "EyeD": lambda: matter.eye("EyeD", (.110, .062, .024), (.110, .066, .032)),
    "HairA": lambda: matter.hair("HairA", (0., (.030, .022, .016)), (.45, (.120, .095, .075)), (.75, (.300, .270, .235)), (1., (.520, .490, .445))),
    "HairB": lambda: matter.hair("HairB", (0., (.014, .008, .005)), (.5, (.052, .028, .015)), (.80, (.120, .070, .040)), (1., (.360, .320, .275))),
    "HairC": lambda: matter.hair("HairC", (0., (.150, .140, .125)), (.45, (.390, .370, .340)), (1., (.680, .660, .620))),
    "HairD": lambda: matter.hair("HairD", (0., (.004, .003, .003)), (.55, (.017, .012, .010)), (.85, (.060, .046, .038)), (1., (.260, .240, .220))),
}


def make(name):
    return MAKE[name]()
