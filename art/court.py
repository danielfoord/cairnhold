"""What the Hollow Court's models are made of: bark, bone, antler, moss and old metal.

The Rootstag's script has its own copies of the materials, from before this file.
"""

import numpy as np

from kit import Shader, noise, rng, unit


def pick(low, high):
    return rng.uniform(low, high)


# --- Materials -------------------------------------------------------------

def bark(fires):
    """`fires` has where each fire is, and how far its light reaches into the cracks."""
    s = Shader("Bark")
    flow = s.attr("flow")
    grain = s.noise(flow, 95, 8, (1, 1, .10), .68)
    broad = s.noise(flow, 16, 4, (1, 1, .35))
    color = s.ramp(grain, (.30, (.010, .006, .004)), (.52, (.060, .036, .022)),
                   (.72, (.190, .130, .085)))
    color = s.mix(s.ramp(broad, (.40, 0.), (.72, .55)), color, (.105, .098, .080))
    color = s.mix(s.ramp(s.cavity(.05), (.15, 1.), (.75, 0.)), color, (.004, .0025, .002))
    # Green film where rain lands.
    up = s.node("SeparateXYZ", {0: s.geometry("Normal")}).outputs[2]
    film = s.math("MULTIPLY", s.ramp(up, (.35, 0.), (.95, 1.)),
                  s.ramp(s.noise(s.geometry("Position"), 9), (.45, 0.), (.62, .75)))
    s.set(Base_Color=s.mix(film, color, (.050, .070, .014)), Roughness=s.ramp(broad, (.35, .50), (.65, .88)))
    s.bump(s.math("ADD", grain, s.math("MULTIPLY", broad, .5)), .022)
    heat = 0.
    for at, reach in fires:
        near = s.node("VectorMath", {0: s.geometry("Position"), 1: tuple(at)},
                      operation="DISTANCE").outputs["Value"]
        heat = s.math("MAXIMUM", heat, s.ramp(near, (reach * .3, 1.), (reach, 0.)))
    heat = s.math("MULTIPLY", heat, s.ramp(grain, (.36, 1.), (.46, 0.)))
    s.set(Emission_Color=(1, .20, .018, 1), Emission_Strength=s.math("MULTIPLY", heat, 4))
    return s.m


def old_bone():
    s = Shader("Bone")
    pos = s.geometry("Position")
    stain = s.noise(pos, 13, 7)
    fine = s.noise(pos, 130, 5)
    color = s.ramp(stain, (.30, (.190, .110, .052)), (.50, (.440, .335, .205)),
                   (.68, (.660, .575, .420)))
    color = s.mix(s.ramp(fine, (.36, .7), (.50, 0.)), color, (.150, .085, .040))
    color = s.mix(s.ramp(s.cavity(.045), (.20, 1.), (.85, 0.)), color, (.030, .014, .006))
    s.set(Base_Color=color, Roughness=s.ramp(fine, (.3, .72), (.7, .48)),
          Subsurface_Weight=.12, Subsurface_Radius=(.02, .010, .005), Subsurface_Scale=.4)
    s.bump(s.math("ADD", fine, s.math("MULTIPLY", stain, .6)), .0035)
    return s.m


def horn():
    s = Shader("Antler")
    flow = s.attr("flow")
    grain = s.noise(flow, 120, 7, (1, 1, .06), .65)
    color = s.ramp(grain, (.32, (.030, .016, .008)), (.52, (.150, .088, .046)),
                   (.72, (.330, .225, .130)))
    tip = s.ramp(s.attr("k"), (.55, 0.), (1., .85))
    color = s.mix(tip, color, (.700, .610, .440))
    color = s.mix(s.ramp(s.cavity(.03), (.2, .9), (.8, 0.)), color, (.014, .008, .004))
    s.set(Base_Color=color, Roughness=.55)
    s.bump(grain, .006)
    return s.m


def leafy(name, low, mid, high, soft):
    s = Shader(name)
    s.set(Base_Color=s.ramp(s.attr("k"), (.15, low), (.5, mid), (.85, high)), Roughness=.85,
          Subsurface_Weight=soft, Subsurface_Radius=(.01, .012, .004), Subsurface_Scale=.5,
          Sheen_Weight=.25)
    return s.m


def metal(name, bright, crust, rusty):
    s = Shader(name)
    pos = s.geometry("Position")
    wear = s.ramp(s.noise(pos, 34, 8), (rusty, 1.), (rusty + .10, 0.))
    s.set(Base_Color=s.mix(wear, bright, crust), Metallic=s.math("SUBTRACT", 1, wear),
          Roughness=s.mix(wear, (.34, .34, .34), (.9, .9, .9)))
    s.bump(s.noise(pos, 120, 6), .004)
    return s.m


def fire():
    s = Shader("Ember")
    pos = s.geometry("Position")
    warp = s.mix(.10, pos, s.node("TexNoise", {"Vector": pos, "Scale": 14}).outputs[1])
    cells = s.node("TexVoronoi", {"Vector": warp, "Scale": 26}, feature="DISTANCE_TO_EDGE")
    cracks = s.ramp(cells.outputs[0], (0., 1.), (.045, .40), (.13, .015))
    glow = s.math("MAXIMUM", cracks, s.attr("k"))
    s.set(Base_Color=(.012, .006, .004, 1), Roughness=.9,
          Emission_Color=s.ramp(glow, (0., (.8, .03, .002)), (.5, (1., .16, .012)),
                                (1., (1., .42, .07))),
          Emission_Strength=s.math("MULTIPLY", glow, 13))
    return s.m


def plain(name, color, rough):
    s = Shader(name)
    s.set(Base_Color=(*color, 1), Roughness=rough)
    return s.m


# --- Growth ----------------------------------------------------------------

def grow(moss, points, normals, thick, count, up, low, high, width, spread):
    """Blades of moss on a surface. `thick` gives how much grows at each point."""
    w = thick(points) * np.clip((normals[:, 2] - up) * 2, 0, 1)
    chosen = rng.choice(len(points), count, p=w / w.sum())
    p, n = points[chosen], normals[chosen]
    p = p + rng.normal(size=p.shape) * .004
    way = unit(n + rng.normal(size=p.shape) * spread + [0, -.25, .35])
    side = unit(np.cross(way, rng.normal(size=p.shape)))
    clump = noise(p, 24)
    length = rng.uniform(low, high, count) * (.45 + 1.1 * clump)
    bend = np.cross(side, way)
    rows = []
    for t, wd in [(0, .8), (.45, 1), (.8, .7), (1, .12)]:
        mid = p + way * (length * t)[:, None] + (bend * .4 - [0, 0, .35]) * (length * t * t)[:, None]
        rows += [mid - side * width * wd, mid + side * width * wd]
    v = np.stack(rows, 1).reshape(-1, 3)
    b = np.arange(count)[:, None] * 8
    f = np.concatenate([b + [0, 1, 3, 2], b + [2, 3, 5, 4], b + [4, 5, 7, 6]])
    tint = np.clip(noise(p, 9) * .7 + rng.random(count) * .3, 0, 1)
    moss.add(v, f, v, np.repeat(tint, 8))


def tuft(lichen, p, count, low, high, spread, thick=.0022):
    """Strands of lichen that hang from a point."""
    t = np.linspace(0, 1, 7)[:, None]
    for _ in range(count):
        length = pick(low, high)
        push = rng.normal(size=3) * [.10, .10, 0] * length
        line = (np.asarray(p, float) + rng.normal(size=3) * spread + [0, 0, -length] * t
                + push * np.sin(t * pick(2, 5)) + rng.normal(size=(7, 3)) * .004)
        lichen.tube(line, [thick, thick, thick * .7, thick * .2], sides=4, step=.03, ridge=0, k=pick(0, 1))
