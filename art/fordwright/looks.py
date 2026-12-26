"""What the Fordwright's body is made of."""

from kit import Shader


def skin():
    """`flow` has how red it is, how much hair grows in it, and whether it's a nail. `k` has
    creases and tired skin."""
    s = Shader("Skin")
    pos, k = s.geometry("Position"), s.attr("k")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    red, hair, nail = split.outputs
    broad, patches, fine = s.noise(pos, 17, 5), s.noise(pos, 75, 5, rough=.7), s.noise(pos, 420, 5, rough=.7)
    pores = s.node("TexVoronoi", {"Vector": pos, "Scale": 1500.}).outputs["Distance"]
    pit = s.math("MULTIPLY", s.ramp(pores, (.05, 1.), (.38, 0.)), s.ramp(patches, (.35, .2), (.65, 1.)))
    c = s.mix(broad, (.300, .176, .118), (.430, .268, .186))
    c = s.mix(s.ramp(patches, (.36, .58), (.60, 0.)), c, (.250, .116, .074))
    c = s.mix(s.math("MULTIPLY", s.math("MINIMUM", red, 1.), s.ramp(patches, (.30, .50), (.70, .85))), c, (.400, .148, .108))
    c = s.mix(s.ramp(s.noise(pos, 150, 2), (.64, 0.), (.72, .50)), c, (.200, .098, .058))  # Freckles and spots.
    c = s.mix(s.math("MULTIPLY", hair, .72), c, (.120, .092, .078))
    c = s.mix(s.math("MULTIPLY", k, .62), c, (.150, .070, .050))
    c = s.mix(s.math("MULTIPLY", pit, .07), c, (.140, .060, .040))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.cavity(.006), (.2, .75), (.9, 0.)), .6), c, (.120, .048, .032))
    c = s.mix(nail, c, (.480, .320, .240))
    s.set(Base_Color=c, Roughness=s.mix(nail, s.ramp(fine, (.3, .56), (.7, .76)), (.36,) * 3), Specular_IOR_Level=.30,
          Subsurface_Weight=.09, Subsurface_Radius=(1., .35, .18), Subsurface_Scale=.004)
    s.bump(s.math("SUBTRACT", s.math("ADD", fine, s.math("MULTIPLY", patches, .6)), s.math("MULTIPLY", pit, .38)), .0009)
    return s.m


def eye():
    """`k` is the angle from the middle of the pupil, and `flow` ends with the height."""
    s = Shader("Eye")
    k = s.attr("k")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    around = s.node("CombineXYZ", {0: split.outputs[0], 1: split.outputs[1], 2: s.math("MULTIPLY", k, .25)}).outputs[0]
    fibres = s.noise(around, 7, 4)
    iris = s.mix(fibres, (.040, .062, .052), (.135, .165, .125))
    iris = s.mix(s.ramp(k, (.20, .8), (.32, 0.)), iris, (.130, .078, .032))
    white = s.mix(s.ramp(s.noise(s.geometry("Position"), 330, 5, (1, .2, 1)), (.50, 0.), (.66, .55)), (.300, .258, .218), (.270, .090, .066))
    white = s.mix(s.ramp(k, (.62, 0.), (1.15, .75)), white, (.260, .150, .115))
    c = s.mix(s.ramp(k, (.470, 0.), (.520, 1.)), iris, white)
    c = s.mix(s.ramp(k, (.420, 0.), (.475, .85), (.525, 0.)), c, (.014, .018, .016))
    c = s.mix(s.ramp(k, (.165, 1.), (.190, 0.)), c, (.002, .002, .002))
    c = s.mix(s.ramp(split.outputs[2], (.04, 0.), (.30, .82)), c, (.012, .008, .006))  # The shadow of the upper lid.
    s.set(Base_Color=c, Roughness=.10, Specular_IOR_Level=.5, Coat_Weight=.6, Coat_Roughness=.04)
    return s.m


def hair():
    """`k` goes from dark to grey."""
    s = Shader("Hair")
    k = s.attr("k")
    s.set(Base_Color=s.ramp(k, (0., (.026, .016, .010)), (.42, (.080, .054, .036)), (.75, (.210, .180, .150)), (1., (.420, .390, .345))),
          Roughness=.52, Specular_IOR_Level=.35, Sheen_Weight=.1)
    return s.m


def linen(name, low, high, thread):
    """Woven cloth. `flow` has metres across and down, for the threads."""
    s = Shader(name)
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    pos = s.geometry("Position")
    worn, fine = s.noise(pos, 8, 6), s.noise(pos, 260, 6, rough=.7)
    wave = lambda v: s.math("SINE", s.math("MULTIPLY", v, 3600))
    weave = s.math("ADD", wave(split.outputs[0]), wave(split.outputs[1]))
    slub = s.noise(s.attr("flow"), 60, 3, (12, 1, 1))
    c = s.mix(worn, low, high)
    c = s.mix(s.ramp(slub, (.55, 0.), (.80, .35)), c, thread)
    ridge = s.ramp(s.geometry("Pointiness"), (.52, 0.), (.64, .16))  # Faded where it rubs.
    c = s.mix(s.math("MULTIPLY", ridge, s.ramp(fine, (.35, .2), (.65, 1.))), c, thread)
    z = s.node("SeparateXYZ", {0: pos}).outputs[2]
    dust = s.math("MULTIPLY", s.ramp(z, (.30, .75), (.78, 0.)), s.ramp(worn, (.35, .1), (.62, 1.)))
    c = s.mix(dust, c, (.130, .098, .062))
    c = s.mix(s.ramp(s.cavity(.05), (.10, .72), (.80, 0.)), c, tuple(x * .22 for x in low))
    s.set(Base_Color=c, Roughness=.94, Specular_IOR_Level=.25, Sheen_Weight=.22, Sheen_Roughness=.5)
    s.bump(s.math("ADD", s.math("MULTIPLY", weave, .05), s.math("ADD", s.math("MULTIPLY", fine, 1.4), s.math("MULTIPLY", slub, .6))), .0014)
    return s.m


def leather(name, low, high):
    """`k` makes it darker: an edge, a patch, or a burnt mark."""
    s = Shader(name)
    pos, k = s.geometry("Position"), s.attr("k")
    grain, broad, scratch = s.noise(pos, 170, 6), s.noise(pos, 9, 6), s.noise(pos, 38, 5, (1, .10, .35), .7)
    c = s.mix(broad, low, high)
    c = s.mix(s.ramp(scratch, (.60, 0.), (.70, .55)), c, tuple(min(x * 1.8, 1) for x in high))
    c = s.mix(s.ramp(s.noise(pos, 13, 7), (.56, 0.), (.68, .60)), c, tuple(x * .40 for x in low))  # Oil and pitch.
    c = s.mix(s.math("MULTIPLY", s.math("MINIMUM", k, 1.), .85), c, tuple(x * .22 for x in low))
    c = s.mix(s.math("MULTIPLY", s.ramp(s.geometry("Pointiness"), (.52, 0.), (.60, .6)), .8), c, tuple(min(x * 1.5, 1) for x in high))
    c = s.mix(s.ramp(s.cavity(.025), (.15, .85), (.80, 0.)), c, tuple(x * .15 for x in low))
    s.set(Base_Color=c, Roughness=s.ramp(grain, (.3, .54), (.7, .76)), Specular_IOR_Level=.32)
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", scratch, .6)), .0014)
    return s.m


def muddy(s, pos, c, rough):
    """River mud, thicker near the ground."""
    z = s.node("SeparateXYZ", {0: pos}).outputs[2]
    lumps, spots = s.noise(pos, 34, 8, rough=.7), s.noise(pos, 120, 4)
    high = s.math("SUBTRACT", s.math("ADD", s.math("MULTIPLY", lumps, .17), s.math("MULTIPLY", spots, .03)), z)
    mud = s.ramp(high, (.020, 0.), (.040, 1.))
    splash = s.math("MULTIPLY", s.ramp(s.noise(pos, 85, 3), (.64, 0.), (.67, 1.)), s.ramp(z, (.08, 1.), (.34, 0.)))
    mud = s.math("MAXIMUM", mud, splash)
    tone = s.mix(lumps, (.050, .036, .022), (.150, .112, .072))
    return s.mix(mud, c, tone), s.mix(mud, rough, (.78,) * 3), mud


def boots():
    """`k` is 1 on straps and 2 on thread."""
    s = Shader("Boots")
    pos, k = s.geometry("Position"), s.attr("k")
    grain, broad = s.noise(pos, 170, 6), s.noise(pos, 12, 6)
    c = s.mix(broad, (.048, .023, .012), (.120, .062, .030))
    c = s.mix(s.ramp(s.geometry("Pointiness"), (.51, 0.), (.57, .75)), c, (.240, .145, .080))
    c = s.mix(s.ramp(k, (.4, 0.), (.6, .6)), c, (.030, .014, .008))
    c = s.mix(s.math("GREATER_THAN", k, 1.5), c, (.380, .290, .170))
    c = s.mix(s.ramp(s.cavity(.02), (.15, .85), (.80, 0.)), c, (.010, .006, .004))
    c, rough, mud = muddy(s, pos, c, s.ramp(grain, (.3, .56), (.7, .78)))
    s.set(Base_Color=c, Roughness=rough, Specular_IOR_Level=.3)
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", mud, s.math("MULTIPLY", s.noise(pos, 60, 6), 3))), .0016)
    return s.m


def soles():
    s = Shader("Soles")
    pos = s.geometry("Position")
    grain = s.noise(pos, 120, 5)
    c, rough, mud = muddy(s, pos, s.mix(grain, (.022, .012, .007), (.065, .036, .020)), (.7,) * 3)
    s.set(Base_Color=c, Roughness=rough)
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", mud, s.noise(pos, 60, 6))), .0020)
    return s.m


def embroidery():
    """Ivory, or gold thread where `k` is 1."""
    s = Shader("Embroidery")
    split = s.node("SeparateXYZ", {0: s.attr("flow")})
    k = s.attr("k")
    thread = s.math("SINE", s.math("ADD", s.math("MULTIPLY", split.outputs[1], 4200), s.math("MULTIPLY", split.outputs[0], 2600)))
    worn = s.noise(s.geometry("Position"), 11, 5)
    c = s.mix(k, s.mix(worn, (.420, .360, .250), (.680, .610, .470)), s.mix(worn, (.420, .230, .050), (.760, .480, .140)))
    c = s.mix(s.ramp(s.cavity(.02), (.2, .6), (.8, 0.)), c, (.030, .024, .016))
    s.set(Base_Color=c, Roughness=s.mix(k, (.80,) * 3, (.42,) * 3), Sheen_Weight=.3)
    s.bump(thread, .0006)
    return s.m


def timber(name, low, high, stretch=(1, .045, 1)):
    """Grain along y of `flow`, or as `stretch` says. `k` is the tone; from 1 it's end grain, from 2 a knot."""
    s = Shader(name)
    flow, k = s.attr("flow"), s.attr("k")
    pos = s.geometry("Position")
    rings = s.noise(flow, 46, 5, stretch)
    fine = s.noise(flow, 300, 5, stretch)
    c = s.mix(s.ramp(rings, (.36, 0.), (.64, 1.)), low, high)
    c = s.mix(s.ramp(fine, (.42, .55), (.60, 0.)), c, tuple(x * .55 for x in low))
    c = s.mix(s.math("MULTIPLY", s.math("MINIMUM", k, 1.), .35), c, tuple(x * .60 for x in high))
    c = s.mix(s.math("GREATER_THAN", k, 1.5), c, tuple(x * .25 for x in low))
    c = s.mix(s.ramp(s.noise(pos, 7, 7), (.52, 0.), (.72, .45)), c, tuple(x * .45 + .02 for x in low))
    c = s.mix(s.ramp(s.geometry("Pointiness"), (.52, 0.), (.60, .55)), c, tuple(min(x * 1.35, 1) for x in high))
    c = s.mix(s.ramp(s.cavity(.02), (.15, .85), (.80, 0.)), c, tuple(x * .16 for x in low))
    s.set(Base_Color=c, Roughness=s.ramp(fine, (.3, .52), (.7, .78)), Specular_IOR_Level=.35)
    s.bump(s.math("ADD", fine, rings), .0012)
    return s.m


def straw():
    s = Shader("Straw")
    k = s.attr("k")
    pos = s.geometry("Position")
    fibre = s.noise(s.attr("flow"), 900, 3, (1, .03, 1))
    c = s.ramp(k, (0., (.400, .270, .110)), (.5, (.640, .490, .250)), (1., (.800, .680, .420)))
    c = s.mix(s.ramp(fibre, (.35, .35), (.6, 0.)), c, (.280, .180, .070))
    c = s.mix(s.ramp(s.noise(pos, 10, 6), (.52, 0.), (.72, .45)), c, (.260, .175, .085))
    c = s.mix(s.ramp(s.cavity(.010), (.15, .85), (.80, 0.)), c, (.090, .055, .022))
    s.set(Base_Color=c, Roughness=.46, Specular_IOR_Level=.5, Sheen_Weight=.1)
    s.bump(fibre, .0005)
    return s.m


def fibre(name, low, high):
    s = Shader(name)
    pos = s.geometry("Position")
    fine = s.noise(s.attr("flow"), 700, 4, (1, .12, 1))
    c = s.mix(fine, low, high)
    c = s.mix(s.ramp(s.noise(pos, 14, 5), (.5, 0.), (.7, .45)), c, tuple(x * .5 for x in low))
    c = s.mix(s.ramp(s.cavity(.012), (.15, .85), (.85, 0.)), c, tuple(x * .15 for x in low))
    s.set(Base_Color=c, Roughness=.85, Sheen_Weight=.25)
    s.bump(fine, .0010)
    return s.m


def metal(name, bright, stain, rough):
    s = Shader(name)
    pos = s.geometry("Position")
    broad, fine = s.noise(pos, 26, 7, rough=.65), s.noise(pos, 210, 5)
    spots = s.math("MULTIPLY", s.ramp(broad, (.46, 0.), (.62, .9)), s.ramp(s.geometry("Pointiness"), (.50, 1.), (.56, .1)))
    dirt = s.ramp(s.cavity(.012), (.15, .9), (.80, 0.))
    c = s.mix(s.math("MAXIMUM", spots, dirt), bright, stain)
    s.set(Base_Color=c, Metallic=s.math("SUBTRACT", 1., s.math("MULTIPLY", spots, .75)), Roughness=s.math("ADD", s.math("MULTIPLY", spots, .32), s.math("MULTIPLY", s.math("ADD", fine, .5), rough)))
    s.bump(s.math("ADD", s.math("MULTIPLY", fine, .5), spots), .0010)
    return s.m


def plume():
    """A heron's feather: grey and blue, with a dark tip."""
    s = Shader("Feather")
    s.set(Base_Color=s.ramp(s.attr("k"), (.10, (.520, .540, .540)), (.35, (.180, .235, .270)), (.62, (.060, .090, .115)), (.80, (.012, .016, .022)), (.95, (.620, .580, .480))),
          Roughness=.55, Sheen_Weight=.3)
    return s.m


def shaving():
    s = Shader("Shaving")
    c = s.mix(s.noise(s.attr("flow"), 500, 4, (1, .05, 1)), (.480, .310, .160), (.760, .570, .340))
    s.set(Base_Color=c, Roughness=.6, Subsurface_Weight=.1, Subsurface_Scale=.004)
    return s.m
