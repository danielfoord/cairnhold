"""What a Mossbound is made of. Bark, bone, antler, moss and embers are the Court's, most of them paler here."""

import court
from kit import Shader


def reopen(material):
    """A shader of the Court's, to change it."""
    s = Shader.__new__(Shader)
    s.m, s.t = material, material.node_tree
    s.p = s.t.nodes["Principled BSDF"]
    return s, s.p.inputs["Base Color"].links[0].from_socket


def film(s, color, green, low=.55, high=.72, most=.8):
    """Green where rain lands."""
    up = s.node("SeparateXYZ", {0: s.geometry("Normal")}).outputs[2]
    much = s.math("MULTIPLY", s.ramp(up, (.35, 0.), (.95, 1.)), s.ramp(s.noise(s.geometry("Position"), 11), (low, 0.), (high, most)))
    return s.mix(much, color, green)


def bone():
    """`k` is how pale it is: it has bleached where it came out of the earth first."""
    s, color = reopen(court.old_bone())
    s.m.name = "PaleBone"
    k = s.attr("k")
    pale = s.mix(1., color, s.ramp(k, (0., (.95, .84, .70)), (.35, (1.42, 1.38, 1.28)), (.85, (1.72, 1.80, 1.84))), "MULTIPLY")
    pale = s.mix(s.ramp(k, (.25, 0.), (.85, .46)), pale, (.800, .745, .590))
    brown = s.noise(s.geometry("Position"), 21, 8, rough=.72)
    pale = s.mix(s.ramp(brown, (.40, .80), (.56, 0.)), pale, (.235, .135, .062))
    pale = s.mix(s.ramp(s.cavity(.030), (.25, .92), (.80, 0.)), pale, (.060, .034, .016))
    # Fine cracks and pits, on top of the Court's.
    pos = s.geometry("Position")
    line = s.math("ABSOLUTE", s.math("SUBTRACT", s.noise(pos, 62, 5, rough=.7), .5))
    crack = s.math("MULTIPLY", s.ramp(line, (0., 1.), (.016, 0.)), s.ramp(s.noise(pos, 19, 3), (.50, 0.), (.62, 1.)))
    grit = s.noise(pos, 520, 4)
    pale = s.mix(s.math("MULTIPLY", crack, .75), pale, (.110, .064, .032))
    old = s.p.inputs["Normal"].links[0].from_socket
    s.bump(s.math("SUBTRACT", s.math("MULTIPLY", grit, .5), crack), .0016)
    s.t.links.new(old, s.p.inputs["Normal"].links[0].from_node.inputs["Normal"])
    s.set(Base_Color=film(s, pale, (.230, .270, .075), .56, .74, .55))
    return s.m


def root():
    """Living root, redder and lighter than the bark of the big ones."""
    s, color = reopen(court.bark([]))
    s.m.name = "Root"
    tone = s.ramp(s.attr("k"), (0., (1.25, .95, .72)), (.5, (2.5, 1.95, 1.45)), (1., (4.0, 3.3, 2.5)))
    s.set(Base_Color=s.mix(1., color, tone, "MULTIPLY"))
    return s.m


def ironbark():
    """Hard dark bark: blue-black on its ridges, rust red down in its cracks. `k` is how far up a ridge it is."""
    s = Shader("Ironbark")
    pos, k = s.geometry("Position"), s.attr("k")
    grain = s.noise(s.attr("flow"), 120, 8, (1, 1, .12), .65)
    broad = s.noise(pos, 24, 5)
    height = s.math("ADD", k, s.math("MULTIPLY", s.math("SUBTRACT", grain, .5), .45))
    c = s.ramp(height, (.08, (.080, .024, .010)), (.28, (.030, .015, .010)), (.55, (.022, .019, .019)), (.80, (.052, .043, .036)), (1., (.125, .105, .084)))
    c = s.mix(s.ramp(broad, (.52, 0.), (.68, .35)), c, (.090, .095, .070))  # Grey lichen.
    c = s.mix(s.ramp(s.cavity(.025), (.2, .8), (.8, 0.)), c, (.006, .004, .003))
    s.set(Base_Color=c, Roughness=s.ramp(height, (.4, .90), (.9, .66)))
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", broad, .3)), .006)
    return s.m


def linen():
    """A shroud that was white once. `k` is how much earth is in it."""
    s = Shader("Shroud")
    flow, pos = s.attr("flow"), s.geometry("Position")
    x, y, _ = s.node("SeparateXYZ", {0: flow}).outputs
    warp = s.math("SINE", s.math("MULTIPLY", x, 1900))
    weft = s.math("SINE", s.math("MULTIPLY", y, 1900))
    weave = s.math("MULTIPLY", s.math("ADD", s.math("MULTIPLY", warp, weft), 1), .5)
    slubs = s.math("ADD", s.noise(flow, 300, 3, (1, .03, 1)), s.noise(flow, 300, 3, (.03, 1, 1)))  # Uneven threads.
    weave = s.math("ADD", s.math("MULTIPLY", weave, .5), s.math("MULTIPLY", s.math("SUBTRACT", slubs, .6), 1.1))
    dirt = s.math("ADD", s.attr("k"), s.math("MULTIPLY", s.math("SUBTRACT", s.noise(pos, 15, 7), .5), 1.1))
    c = s.ramp(dirt, (.05, (.430, .350, .225)), (.40, (.250, .180, .100)), (.75, (.105, .066, .034)), (1., (.036, .022, .012)))
    c = s.mix(s.math("MULTIPLY", s.math("SUBTRACT", 1, weave), .38), c, (.050, .034, .020))
    c = s.mix(s.ramp(s.cavity(.02), (.2, .7), (.8, 0.)), c, (.030, .020, .012))
    s.set(Base_Color=c, Roughness=.92, Sheen_Weight=.2)
    s.bump(s.math("ADD", weave, s.noise(pos, 210, 4)), .0022)
    return s.m


def flint():
    """Grey glass from the chalk, clear at its edges, with a white rind. `k` is 0 at the edge, 1 inside and 2 on the rind."""
    s = Shader("Flint")
    pos, k = s.geometry("Position"), s.math("MULTIPLY", s.attr("k"), .5)
    cloud = s.noise(pos, 38, 6)
    c = s.ramp(cloud, (.35, (.070, .095, .105)), (.52, (.180, .230, .235)), (.68, (.380, .440, .425)))
    c = s.mix(s.ramp(k, (.02, .85), (.26, 0.)), c, (.640, .770, .730))
    c = s.mix(s.ramp(k, (.62, 0.), (.80, 1.)), c, (.700, .665, .560))
    s.set(Base_Color=c, Roughness=s.ramp(k, (.60, .17), (.80, .80)), IOR=1.55, Coat_Weight=.35, Coat_Roughness=.08,
          Subsurface_Weight=.10, Subsurface_Radius=(.005, .007, .007), Subsurface_Scale=.6)
    s.bump(s.noise(pos, 90, 3), .0012)
    return s.m


def bast():
    s = Shader("Bast")
    fibre = s.noise(s.attr("flow"), 330, 5, (1, 1, .07), .6)
    c = s.ramp(fibre, (.30, (.105, .058, .028)), (.52, (.290, .185, .095)), (.72, (.500, .360, .210)))
    c = s.mix(s.ramp(s.cavity(.02), (.15, 1.), (.75, 0.)), c, (.022, .012, .006))
    s.set(Base_Color=c, Roughness=.85)
    s.bump(fibre, .002)
    return s.m


def earth():
    s = Shader("GraveEarth")
    n = s.noise(s.geometry("Position"), 140, 7)
    s.set(Base_Color=s.ramp(n, (.35, (.020, .012, .007)), (.65, (.115, .072, .042))), Roughness=.95)
    s.bump(n, .004)
    return s.m


def glass():
    """Beads: amber, blue and white. `k` says which."""
    s = Shader("Beads")
    k, mottle = s.attr("k"), s.noise(s.geometry("Position"), 160, 4)
    c = s.ramp(k, (.32, (.560, .190, .022)), (.34, (.020, .130, .190)), (.65, (.020, .130, .190)), (.67, (.620, .590, .490)))
    c.node.color_ramp.interpolation = "CONSTANT"
    c = s.mix(s.ramp(mottle, (.55, 0.), (.72, .6)), c, (.180, .140, .090))
    s.set(Base_Color=c, Roughness=.22, Subsurface_Weight=.2, Subsurface_Radius=(.006, .003, .002), Subsurface_Scale=.6, Coat_Weight=.5)
    return s.m


def fruit():
    """Moss in fruit: red stalks and brown caps."""
    s = Shader("MossFruit")
    s.set(Base_Color=s.ramp(s.attr("k"), (.10, (.300, .060, .018)), (.60, (.400, .130, .030)), (.90, (.560, .330, .090))), Roughness=.45)
    return s.m


def petals():
    s = Shader("Petals")
    s.set(Base_Color=s.ramp(s.attr("k"), (.0, (.700, .560, .080)), (.25, (.640, .660, .380)), (.45, (.830, .840, .780))), Roughness=.55,
          Subsurface_Weight=.4, Subsurface_Radius=(.006, .006, .005), Subsurface_Scale=.5)
    return s.m


def ember():
    """A coal that is nearly out: it glows in its cracks. `k` is how much of it is awake."""
    s = Shader("FaintEmber")
    pos = s.geometry("Position")
    cells = s.node("TexVoronoi", {"Vector": s.mix(.02, pos, s.node("TexNoise", {"Vector": pos, "Scale": 90}).outputs[1]), "Scale": 210}, feature="DISTANCE_TO_EDGE")
    glow = s.math("MULTIPLY", s.attr("k"), s.ramp(cells.outputs[0], (0., 1.), (.10, .55), (.30, .22)))
    s.set(Base_Color=(.020, .009, .005, 1), Roughness=.9, Emission_Color=s.ramp(glow, (0., (.7, .05, .002)), (.45, (1., .20, .008)), (1., (1., .52, .07))),
          Emission_Strength=s.math("MULTIPLY", glow, 3.4))
    return s.m


def moss():
    """Lighter than what grows on the others, so that a swarm stands out on grass. Some of it is yellow, some of it old."""
    s, color = reopen(court.leafy("BrightMoss", (.075, .125, .012), (.400, .475, .055), (.840, .850, .250), .22))
    patch = s.noise(s.geometry("Position"), 7, 5, rough=.65)
    tint = s.ramp(patch, (.34, (.62, .82, .95)), (.47, (1., 1., 1.)), (.58, (1.10, 1.02, .85)), (.70, (1.10, .78, .55)))
    s.set(Base_Color=s.mix(1., color, tint, "MULTIPLY"))
    return s.m


def tresses():
    return court.leafy("Tresses", (.030, .045, .010), (.095, .125, .028), (.270, .300, .085), .12)
