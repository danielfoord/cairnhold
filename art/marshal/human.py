"""The Marshal's own body: a man of about 40, tall, broad and weathered, from the MPFB base mesh.

MPFB and its meshes come from the MakeHuman community. The base mesh and its shapes are CC0.
"""

import importlib

import bpy
import numpy as np

from kit import Shader, noise, say, unit
from tools import mesh_object, mine, near_line, note, points, ramp, sculpt

# Age .5 is 25 years, and 1 is 90.
WHO = dict(gender=1., age=.58, muscle=.84, weight=.54, proportions=.72, height=.62)
RACE = dict(asian=0., caucasian=1., african=0.)
SHAPES = {
    "chin-jaw-drop-incr": .15, "chin-width-incr": .40, "chin-prominent-incr": .30, "chin-bones-incr": .50, "chin-cleft-incr": .25,
    "nose-hump-incr": .55, "nose-width1-incr": .30, "nose-scale-vert-incr": .10, "nose-trans-in": .12,
    "head-rectangular": .15, "head-scale-vert-incr": .12, "forehead-nubian-decr": .25, "forehead-temple-decr": .20,
    "eyebrows-trans-down": .55, "eyebrows-trans-forward": .60, "eyebrows-angle-up": .60,
    "mouth-scale-horiz-incr": .15, "mouth-upperlip-height-decr": .10, "mouth-angles-up": .10,
    "neck-scale-horiz-incr": .35, "neck-scale-depth-incr": .20,
    "*-cheek-bones-incr": .50, "*-cheek-volume-decr": .40, "*-cheek-inner-decr": .25,
    "*-eye-eyefold-angle-up": .50, "*-eye-eyefold-down": .15, "*-eye-bag-incr": .10, "*-eye-height2-incr": .10, "*-eye-corner2-up": .45, "*-eye-corner1-down": .25,
    "r-ear-rot-backward": .0,
}
BODY = 13380  # The first so many points are the body. Those after it are helpers.


def service(name):
    add_on = next(k for k in bpy.context.preferences.addons.keys() if k.endswith("mpfb"))
    module = importlib.import_module(f"{add_on}.services.{name.lower()}")
    return getattr(module, name)


class Base:
    """The base mesh in the shape of someone, the Marshal if nothing else is said: points, faces, UVs,
    groups and skeleton. Looks along +Y."""

    def __init__(self, who=WHO, shapes=SHAPES):
        human, target = service("HumanService"), service("TargetService")
        ob = human.create_human(macro_detail_dict=dict(target.get_default_macro_info_dict(), **who, race=RACE))
        for name, much in shapes.items():
            if not much:
                continue
            for one in ([name.replace("*", s) for s in "lr"] if "*" in name else [name]):
                target.load_target(ob, target.target_full_path(one), weight=much, name=one)
        rig = human.add_builtin_rig(ob, "game_engine")
        mesh = ob.data
        mix = ob.shape_key_add(name="Mix", from_mix=True)
        v = np.empty(len(mesh.vertices) * 3, np.float32)
        mix.data.foreach_get("co", v)
        turn = np.array([-1, -1, 1.])
        self.v = v.reshape(-1, 3).astype(float) * turn
        f = np.empty(len(mesh.loops), np.int32)
        mesh.loops.foreach_get("vertex_index", f)
        self.f = f.reshape(-1, 4)
        uv = np.empty(len(mesh.loops) * 2, np.float32)
        mesh.uv_layers[0].uv.foreach_get("vector", uv)
        self.uv = uv.reshape(-1, 4, 2).astype(float)
        names = {g.index: g.name for g in ob.vertex_groups}
        bones = {b.name for b in rig.data.bones}
        self.groups, self.weights = {}, {b.name: np.zeros(len(self.v)) for b in rig.data.bones}
        for p in mesh.vertices:
            for g in p.groups:
                name = names[g.group]
                if name in bones:
                    self.weights[name][p.index] = g.weight
                else:
                    self.groups.setdefault(name, []).append(p.index)
        self.bones = {b.name: (b.parent.name if b.parent else None, np.array(rig.matrix_world @ b.head_local) * turn, np.array(rig.matrix_world @ b.tail_local) * turn) for b in rig.data.bones}
        for o in (ob, rig):
            data = o.data
            bpy.data.objects.remove(o)
            (bpy.data.meshes if data.bl_rna.identifier == "Mesh" else bpy.data.armatures).remove(data)
        self._landmarks()
        self._islands()
        say(f"base: {self.v[:BODY, 2].max():.3f} m tall, {len(self.bones)} bones")

    def middle(self, group):
        return self.v[self.groups[group]].mean(0)

    def _landmarks(self):
        self.eyes = {}
        for side in "lr":
            p = self.v[self.groups[f"helper-{side}-eye"]]
            self.eyes[side] = p.mean(0), np.ptp(p[:, 2]) / 2
        self.between = (self.eyes["l"][0] + self.eyes["r"][0]) / 2
        lips = self.v[self.groups["lips"]]
        self.mouth = np.array([0, lips[:, 1].max(), (lips[:, 2].max() + lips[:, 2].min()) / 2])
        self.mouth_wide = np.ptp(lips[:, 0]) / 2
        face = self.v[:BODY]
        middle = face[(np.abs(face[:, 0]) < .004) & (face[:, 2] > self.mouth[2] + .01) & (face[:, 2] < self.between[2])]
        self.nose = middle[middle[:, 1].argmax()]
        chin = face[(np.abs(face[:, 0]) < .01) & (face[:, 2] < self.mouth[2] - .015) & (face[:, 2] > self.mouth[2] - .09) & (face[:, 1] > self.mouth[1] - .03)]
        self.chin = chin[chin[:, 2].argmin()]
        self.top = face[:, 2].max()

    def _islands(self):
        """Which faces are the head, down to the collar, and which the rest."""
        body = np.flatnonzero((self.f < BODY).all(1))
        c = self.v[self.f[body]].mean(1)
        neck = self.bones["neck_01"][1]
        # A plane that leans forward: lower in front than at the nape.
        above = c[:, 2] - (neck[2] + .012 - .55 * (c[:, 1] - neck[1])) > 0
        head = above & (np.abs(c[:, 0]) < .125)
        self.head, self.rest = body[head], body[~head]

    def part(self, faces):
        """The points, faces and UVs of some faces, and which points those were."""
        used, f = np.unique(self.f[faces], return_inverse=True)
        return self.v[used], f.reshape(-1, 4), self.uv[faces], used


def fill(uv, margin=.01):
    """Scales UVs so that they fill the square."""
    low, high = uv.reshape(-1, 2).min(0), uv.reshape(-1, 2).max(0)
    return margin + (uv - low) / (high - low).max() * (1 - 2 * margin)


def bind(ob, base, used):
    """The weights that MPFB has for its own points."""
    for name, w in base.weights.items():
        w = w[used]
        if w.max() > 0:
            g = ob.vertex_groups.new(name=name)
            for i in np.flatnonzero(w > .001):
                g.add([int(i)], float(w[i]), "REPLACE")


# --- What years outdoors did to the face ---------------------------------------------------

def scar(base):
    """From above the left brow, past the eye, to the cheek. As seen from the front: x and z."""
    eye = base.eyes["l"][0]
    return np.array([(eye[0] + .010, eye[2] + .042), (eye[0] + .003, eye[2] + .026), (eye[0] - .004, eye[2] + .012), (eye[0] - .0135, eye[2] - .010), (eye[0] - .0165, eye[2] - .024), (eye[0] - .0155, eye[2] - .043)])


def creases(base):
    """Lines in the face, as seen from the front: points in x and z, how deep, how wide, in mm."""
    out = []
    z = base.between[2]
    for s in (-1, 1):
        eye = base.eyes["l" if s < 0 else "r"][0]
        x = abs(eye[0])
        put = lambda *p: [(s * a, b) for a, b in p]
        nose, mouth, wide = base.nose[2], base.mouth[2], base.mouth_wide
        # From the nose to the corners of the mouth, and down from there.
        out.append((put((.0195, nose + .010), (.0270, nose - .004), (.0330, (nose + mouth) / 2 - .002), (wide + .010, mouth + .002), (wide + .011, mouth - .010)), 1.0, 2.6))
        out.append((put((wide + .003, mouth - .004), (wide + .005, mouth - .014), (wide + .002, mouth - .026)), .45, 2.2))
        # Crow's feet, and below the eye.
        for a, b, c in ((.007, .016, .9), (.0015, .019, 1.), (-.005, .017, .8), (-.011, .013, .55)):
            out.append((put((x + .0200, eye[2] + a * .35), (x + .0200 + b * .55, eye[2] + a * .9), (x + .0200 + b, eye[2] + a * 1.5)), c * .34, .8))
        out.append((put((x - .015, eye[2] - .012), (x - .004, eye[2] - .0185), (x + .010, eye[2] - .0170), (x + .019, eye[2] - .0100)), .30, 1.3))
        out.append((put((x - .013, eye[2] - .018), (x - .001, eye[2] - .0255), (x + .012, eye[2] - .0240)), .18, 1.5))
        # A frown.
        out.append((put((.0060, z + .010), (.0070, z + .020), (.0055, z + .031)), .8, 1.0))
        out.append((put((.0105, z + .015), (.0115, z + .023), (.0105, z + .030)), .45, 1.1))
    for h, wide, deep in ((.049, .036, .30), (.0610, .043, .42), (.0730, .036, .28)):
        t = np.linspace(-1, 1, 15)
        out.append((np.c_[t * wide, z + h + .0030 * np.cos(t * 5.2) - .0055 * t**2 + .0008 * np.sin(t * 17 + h * 900)], deep, 1.1))
    for a, b in ((.0000, .0135), (-.0045, .0120)):  # Across the top of the nose.
        t = np.linspace(-1, 1, 7)
        out.append((np.c_[t * b, z - .001 + a + .0018 * t**2], .32, .8))
    t = np.linspace(-1, 1, 9)
    out.append((np.c_[t * .017, base.mouth[2] - .0195 + .0035 * t**2], .9, 2.6))
    return out


def weather(base, p, n, mesh):
    """How far each of the finest points of the head moves out, in metres."""
    front = ramp(n[:, 1], .05, .45)
    q = p[:, [0, 2]]
    d = np.zeros(len(p))
    face = (p[:, 2] > base.chin[2] - .01) & (p[:, 1] > base.between[1] - .075)
    i = np.flatnonzero(face)
    wander = (np.stack([noise(p[i] + k, 190) for k in (3., 8.)], 1) - .5) * .0014
    for line, deep, wide in creases(base):
        far, along = near_line(q[i] + wander, line)
        deep, wide = deep * .001, wide * .001
        ends = np.sqrt(np.clip(np.sin(np.pi * np.clip(along, .03, .97)), 0, 1))
        d[i] += deep * ends * front[i] * (-np.exp(-(far / wide) ** 2) + .42 * np.exp(-((far - wide * 2.3) / (wide * 1.3)) ** 2))
    far, along = near_line(q[i] + wander * .7, scar(base))
    lid = np.exp(-((p[i, 2] - base.between[2]) / .0085) ** 2)  # It jumps over the eye.
    much = np.sin(np.pi * np.clip(along, .04, .96)) ** .5 * (1 - lid) * front[i]
    d[i] += much * (-.00115 * np.exp(-(far / .0011) ** 2) + .00060 * np.exp(-((far - .0026) / .0013) ** 2)) + much * .0003 * np.sin(along * 95) * np.exp(-(far / .0022) ** 2)
    # Cords of the neck, a hollow below the cheekbones, and hard temples.
    for s in (-1, 1):
        a, b = np.array([s * .066, base.between[1] - .108, base.between[2] - .050]), np.array([s * .016, base.bones["neck_01"][1][1] + .060, base.bones["neck_01"][1][2] - .060])
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        d += .0042 * np.exp(-(np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) / .0125) ** 2) * ramp(t, .1, .4)
        hollow = np.array([s * .052, base.between[1] - .012, base.mouth[2] + .012])
        d -= .0026 * np.exp(-(np.linalg.norm((p - hollow) / [1, 1.3, 1.5], axis=1) / .017) ** 2)
        temple = np.array([s * .068, base.between[1] - .022, base.between[2] + .030])
        d -= .0018 * np.exp(-(np.linalg.norm(p - temple, axis=1) / .017) ** 2)
    # Lips have small upright lines.
    lips = np.exp(-(((p[:, 0]) / (base.mouth_wide * .95)) ** 4 + ((p[:, 2] - base.mouth[2]) / .0085) ** 4)) * ramp(p[:, 1], base.mouth[1] - .016, base.mouth[1] - .006)
    d += lips * .00008 * (np.sin(p[:, 0] * 4300 + 4 * noise(p, 300)) - .6)
    # Skin: cells, pores and small unevenness. Not on the inside of the mouth.
    out = ramp(p[:, 1], base.between[1] - .2, base.between[1] - .19) * (1 - .6 * lips)
    cheek = np.exp(-(((np.abs(p[:, 0]) - .030) / .024) ** 2 + ((p[:, 2] - base.nose[2] - .006) / .030) ** 2)) * front
    pores = np.clip(noise(p + 5., 900) - .60, 0, 1) + .8 * np.clip(noise(p + 9., 1300) - .62, 0, 1)
    d += out * (-.00042 * pores * (.55 + 1.2 * cheek) + .00022 * (noise(p, 620) - .5) + .00060 * (noise(p, 130) - .5) + .0011 * (noise(p, 46) - .5))
    return d


# --- Skin, eyes and teeth ---------------------------------------------------------------------

def skin(base):
    s = Shader("Marshal Skin")
    mine(s.m)
    rest = s.node("Attribute", attribute_name="rest").outputs["Vector"]
    zone = lambda name: s.node("Attribute", attribute_name=name).outputs["Fac"]
    fine, patches, veins = s.noise(rest, 420, 4), s.noise(rest, 38, 5), s.noise(rest, 150, 5)
    c = s.mix(s.ramp(patches, (.30, 0.), (.72, 1.)), (.300, .158, .096), (.425, .245, .156))
    c = s.mix(s.math("MULTIPLY", zone("blush"), .34), c, (.430, .150, .098))
    c = s.mix(s.math("MULTIPLY", s.ramp(veins, (.55, 0.), (.75, 1.)), s.math("MULTIPLY", zone("blush"), .22)), c, (.36, .09, .06))
    c = s.mix(s.math("MULTIPLY", zone("pale"), .50), c, (.520, .335, .235))
    c = s.mix(s.math("MULTIPLY", s.ramp(fine, (.60, 0.), (.72, 1.)), .30), c, (.27, .125, .070))
    c = s.mix(s.math("MULTIPLY", zone("stubble"), .80), c, (.085, .052, .038))
    c = s.mix(s.math("MULTIPLY", zone("lips"), .75), c, (.345, .120, .098))
    c = s.mix(s.math("MULTIPLY", zone("scar"), .75), c, (.610, .360, .290))
    c = s.mix(s.ramp(s.cavity(.006), (.15, .55), (.75, 0.)), c, (.155, .050, .030))
    rough = s.mix(zone("oil"), (.56,) * 3, (.40,) * 3)
    s.set(Base_Color=c, Roughness=rough, Subsurface_Weight=.16, Subsurface_Radius=(1., .30, .14), Subsurface_Scale=.0075, Specular_IOR_Level=.42, Coat_Weight=.03, Coat_Roughness=.35)
    s.bump(s.noise(rest, 2600, 3), .00011, .8)
    return s.m


def zones(base, p):
    """Where the skin is redder, paler, unshaven and so on, for each point of the head."""
    z, out = base.between[2], {}
    x = np.abs(p[:, 0])
    blob = lambda c, r: np.exp(-(np.linalg.norm((np.c_[x, p[:, 1:]] - c) / r, axis=1)) ** 2)
    nose, chin, mouth = base.nose, base.chin, base.mouth
    ear = np.array([.082, base.between[1] - .095, z - .012])
    out["blush"] = np.clip(.95 * blob([.040, nose[1] - .038, nose[2] + .010], [.022, .03, .018]) + .95 * blob([.004, nose[1], nose[2] + .003], [.017, .018, .017]) + .8 * blob(ear, [.02, .03, .034]) + .35 * blob([0, mouth[1], chin[2] + .012], [.02, .03, .012]) + .30 * blob([.0, nose[1] - .01, z + .055], [.05, .05, .018]), 0, 1)
    out["pale"] = np.clip(blob([.034, base.between[1] + .02, z - .016], [.016, .03, .010]) + .6 * blob([0, base.between[1] + .03, z + .085], [.05, .05, .03]), 0, 1)
    out["stubble"] = beard(base, p, soft=True)
    lips = ((x / base.mouth_wide) ** 2 + ((p[:, 2] - mouth[2]) / .0098) ** 2)
    out["lips"] = np.clip(1.5 - 1.2 * lips, 0, 1) * ramp(p[:, 1], mouth[1] - .022, mouth[1] - .010)
    far, along = near_line(p[:, [0, 2]], scar(base))
    out["scar"] = np.exp(-(far / .0030) ** 2) * ramp(p[:, 1], base.between[1] - .03, base.between[1] - .01)
    out["oil"] = np.clip(blob([0, nose[1], nose[2] + .015], [.014, .03, .03]) + .8 * blob([0, base.between[1] + .03, z + .05], [.045, .05, .025]), 0, 1)
    return out


def beard(base, p, soft=False):
    """From 0 to 1: how thick the beard is. Jaw, chin, sideburns and moustache."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    nose, mouth, chin = base.nose, base.mouth, base.chin
    ear = base.between[1] - .088
    # The upper edge goes from the sideburns in a curve to below the corners of the mouth.
    back = np.clip((mouth[1] - y) / (mouth[1] - ear), 0, 1)
    edge = np.interp(back, [0, .22, .42, .62, .80, 1.], [mouth[2] - .006, mouth[2] + .004, mouth[2] + .002, mouth[2] + .012, nose[2] + .030, base.between[2] + .006])
    s = .010 if soft else .0055
    d = ramp(edge - z, -s, s)
    under = chin[2] - .016 - .22 * np.clip(mouth[1] - y, 0, 1)  # And on to the throat.
    d = d * ramp(z - under, -.010, .012) * ramp(y, ear - .006, ear + .008)
    lip = np.exp(-((z - (nose[2] - .0125 - .10 * x)) / .0062) ** 4) * ramp(base.mouth_wide + .010 - x, 0, .006) * ramp(y, mouth[1] - .03, mouth[1] - .015)
    side = np.exp(-(((x - base.mouth_wide - .006) / .0065) ** 2)) * ramp(nose[2] - .012 - z, 0, .006) * ramp(z - mouth[2], -.02, -.01) * ramp(y, mouth[1] - .035, mouth[1] - .02)
    bare = np.exp(-((x / (base.mouth_wide * 1.02)) ** 4 + ((z - mouth[2] + .0005) / .0098) ** 4))  # The lips,
    below = np.exp(-((x - .013) / .007) ** 2 - ((z - mouth[2] + .0165) / .0055) ** 2) * .8  # and beside the tuft below them.
    return np.clip(np.maximum(np.maximum(d, lip), side) * (1 - bare) * (1 - below), 0, 1)


def eyes(base):
    """Balls with a dish for the iris, and a clear shell with the bulge of the cornea over each."""
    rings, turns = 26, 32
    t = np.pi * (np.arange(rings + 1) / rings) ** 1.25  # From the front to the back, denser in front.
    a = np.arange(turns) / turns * 2 * np.pi
    balls, shells, faces, uv, look = [], [], [], [], []
    for k, side in enumerate("lr"):
        c, r = base.eyes[side]
        r = r * .985
        gaze = unit(np.array([.02 * (1 if side == "l" else -1), 1., -.03]))
        right = unit(np.cross(gaze, [0, 0, 1.]))
        up = np.cross(right, gaze)
        ring = lambda far, along: c + r * (along[:, None, None] * gaze + far[:, None, None] * (np.cos(a)[None, :, None] * right + np.sin(a)[None, :, None] * up))
        tt = np.maximum(t, .002)
        iris = .50  # Radians from the middle to its edge.
        dish = np.where(t < iris, np.cos(iris) - .050 * (1 - (t / iris) ** 2), np.cos(t))
        bulge = np.cos(t) + .105 * np.clip(1 - (t / (iris * 1.12)) ** 2, 0, 1) ** 1.3
        balls.append(ring(np.sin(tt), dish).reshape(-1, 3))
        shells.append(ring(np.sin(tt) * 1.004, bulge * 1.004).reshape(-1, 3))
        look.append(np.repeat(t, turns))
        i, j = np.arange(rings)[:, None] * turns, np.arange(turns)[None]
        j2 = (j + 1) % turns
        f = np.stack([i + j, i + j2, i + turns + j2, i + turns + j], -1).reshape(-1, 4)
        faces.append(f + k * (rings + 1) * turns)
        g = np.stack(np.broadcast_arrays(i // turns, j), -1).reshape(-1, 2)
        square = np.stack([g, g + [0, 1], g + [1, 1], g + [1, 0]], 1) / [rings, turns]
        uv.append(np.stack([.01 + .48 * square[..., 1] + .5 * k, .01 + .98 * square[..., 0]], -1))
    f = np.concatenate(faces)
    s = Shader("Marshal Eye")
    mine(s.m)
    off = s.node("Attribute", attribute_name="gaze").outputs["Fac"]
    rest = s.node("UVMap").outputs[0]
    spokes = s.noise(rest, 60, 5, (9, .5, 1))
    c = s.mix(spokes, (.045, .075, .085), (.200, .270, .270))
    c = s.mix(s.ramp(off, (.20, 1.), (.31, 0.)), c, (.190, .125, .055))
    c = s.mix(s.ramp(off, (.170, 1.), (.200, 0.)), c, (.002, .002, .002))
    c = s.mix(s.ramp(off, (.40, 0.), (.49, 1.)), c, (.012, .020, .024))
    white = s.mix(s.ramp(s.noise(rest, 30, 8, (3, 1, 1)), (.56, 0.), (.70, .55)), (.66, .60, .54), (.52, .16, .11))
    white = s.mix(s.ramp(off, (.50, 0.), (1., 1.)), (.68, .64, .59), white)
    c = s.mix(s.ramp(off, (.488, 0.), (.525, 1.)), c, white)
    s.set(Base_Color=c, Roughness=.35, Subsurface_Weight=.08, Subsurface_Radius=(1, .4, .2), Subsurface_Scale=.003)
    ball = mesh_object("Marshal_Eyes", np.concatenate(balls), f, material=s.m, uv=np.concatenate(uv))
    note(ball.data, "gaze", np.concatenate(look) / 1.0)
    w = Shader("Marshal Cornea")
    mine(w.m)
    w.set(Base_Color=(1, 1, 1, 1), Roughness=.02, IOR=1.376, Transmission_Weight=1.)
    path = w.node("LightPath").outputs["Is Shadow Ray"]
    clear = w.node("BsdfTransparent").outputs[0]
    out = next(n for n in w.t.nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"]
    both = w.node("MixShader", {0: path, 1: w.p.outputs[0], 2: clear})
    w.t.links.new(both.outputs[0], out)
    shell = mesh_object("Marshal_Corneas", np.concatenate(shells), f, material=w.m, uv=np.concatenate(uv))
    for ob in (ball, shell):
        g = ob.vertex_groups.new(name="head")
        g.add(list(range(len(ob.data.vertices))), 1., "REPLACE")
        sub = ob.modifiers.new("Subdivision", "SUBSURF")
        sub.levels, sub.render_levels = 1, 2
    return ball, shell


def teeth(base):
    """Upper and lower teeth, with gums, and the tongue."""
    keep = np.zeros(len(base.v), bool)
    for g in ("helper-upper-teeth", "helper-lower-teeth", "helper-tongue"):
        keep[base.groups[g]] = True
    faces = np.flatnonzero(keep[base.f].all(1))
    v, f, uv, used = base.part(faces)
    s = Shader("Marshal Teeth")
    mine(s.m)
    gum = s.node("Attribute", attribute_name="gum").outputs["Fac"]
    s.set(Base_Color=s.mix(gum, (.62, .52, .38), (.36, .085, .070)), Roughness=.25, Subsurface_Weight=.1, Subsurface_Scale=.002)
    ob = mesh_object("Marshal_Teeth", v, f, material=s.m, uv=fill(uv))
    tongue = np.isin(used, base.groups["helper-tongue"])
    upper = np.isin(used, base.groups["helper-upper-teeth"])
    root = np.where(upper, v[:, 2] - v[upper, 2].mean(), v[~upper & ~tongue, 2].mean() - v[:, 2])
    note(ob.data, "gum", np.where(tongue, 1., ramp(root, .001, .004)))
    bind(ob, base, used) if base.weights["head"][used].max() > 0 else None
    for g in list(ob.vertex_groups):
        ob.vertex_groups.remove(g)
    ob.vertex_groups.new(name="head").add(list(range(len(v))), 1., "REPLACE")
    gaps = lambda p, n, mesh: np.where(np.abs(n[:, 2]) < .8, -.0009 * np.abs(np.cos(np.arctan2(p[:, 0], p[:, 1] - base.mouth[1] + .045) * 13)) ** 14, 0)
    sculpt(ob, 3, gaps)
    return ob


def head(base):
    v, f, uv, used = base.part(base.head)
    ob = mesh_object("Marshal_Head", v, f, material=skin(base), uv=fill(uv))
    note(ob.data, "rest", v)
    for name, values in zones(base, v).items():
        note(ob.data, name, values)
    bind(ob, base, used)
    sculpt(ob, 4, lambda p, n, mesh: weather(base, p, n, mesh))
    say("head")
    return ob
