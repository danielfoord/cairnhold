"""What the parts of the Marshal's source model share: objects that are safe to make again, and
sculpting into a live Multires modifier."""

import bpy
import numpy as np

MADE_BY = "cairnhold marshal"
NAMES = "SOURCE_HIGH", "GAME_LOW", "HAIR", "RIG"
UP = np.array([0., 0, 1])


def start_again():
    """Removes what an earlier run made, and nothing else. Returns the four collections."""
    for store in (bpy.data.objects, bpy.data.meshes, bpy.data.hair_curves, bpy.data.materials, bpy.data.armatures, bpy.data.images):
        for thing in [t for t in store if t.get("made_by") == MADE_BY]:
            store.remove(thing)
    found = {}
    for name in NAMES:
        found[name] = bpy.data.collections.get(name) or bpy.data.collections.new(name)
        if name not in bpy.context.scene.collection.children:
            bpy.context.scene.collection.children.link(found[name])
    return found


def mine(thing):
    thing["made_by"] = MADE_BY
    return thing


def mesh_object(name, v, f, where="SOURCE_HIGH", material=None, uv=None):
    """`uv` has a point for each corner of each face."""
    mesh = mine(bpy.data.meshes.new(name))
    mesh.from_pydata(np.asarray(v, float).tolist(), [], [[int(i) for i in q] for q in f])
    if uv is not None:
        mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", np.asarray(uv, np.float32).ravel())
    mesh.shade_smooth()
    ob = mine(bpy.data.objects.new(name, mesh))
    bpy.data.collections[where].objects.link(ob)
    if material:
        mesh.materials.append(material)
    return ob


def points(mesh):
    v = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", v)
    return v.reshape(-1, 3).astype(float)


def normals(mesh):
    n = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertex_normals.foreach_get("vector", n)
    return n.reshape(-1, 3).astype(float)


def uv_of_points(mesh):
    """One UV point for each vertex. Only for meshes without seams."""
    at = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", at)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers[0].uv.foreach_get("vector", uv)
    out = np.zeros((len(mesh.vertices), 2))
    out[at] = uv.reshape(-1, 2)
    return out


def note(mesh, name, values):
    """Stores a number, or a vector, for each vertex."""
    values = np.asarray(values, np.float32)
    flat = values.ndim == 1
    a = mesh.attributes.new(name, "FLOAT" if flat else "FLOAT_VECTOR", "POINT")
    a.data.foreach_set("value" if flat else "vector", values.ravel())


def sculpt(ob, levels, shape, view=2):
    """Adds a Multires modifier, and moves its finest points by what `shape(points, normals, mesh)`
    says: metres along the normal, or vectors. The base mesh and the modifier stay as they are."""
    m = ob.modifiers.new("Multires", "MULTIRES")
    m.boundary_smooth = "PRESERVE_CORNERS"
    active = dict(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob])
    with bpy.context.temp_override(**active):
        for _ in range(levels):
            bpy.ops.object.multires_subdivide(modifier=m.name, mode="CATMULL_CLARK")
    m.levels = m.sculpt_levels = m.render_levels = levels
    bpy.context.view_layer.update()
    fine = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    p, n = points(fine), normals(fine)
    d = np.asarray(shape(p, n, fine))
    p = p + (d if d.ndim == 2 else d[:, None] * n)
    fine.vertices.foreach_set("co", p.astype(np.float32).ravel())
    fine.update()
    other = bpy.data.objects.new("Sculpt", fine)
    bpy.context.scene.collection.objects.link(other)
    both = [ob, other]
    with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=both, selected_editable_objects=both):
        done = bpy.ops.object.multires_reshape(modifier=m.name)
    assert done == {"FINISHED"}, f"{ob.name}: {done}"
    bpy.data.objects.remove(other)
    bpy.data.meshes.remove(fine)
    m.levels = min(view, levels)
    return m


def ramp(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def near_line(q, line):
    """How far points are from a line through other points, and how far along it, from 0 to 1."""
    line = np.asarray(line, float)
    a, b = line[:-1], line[1:]
    length = np.linalg.norm(b - a, axis=1)
    start = np.r_[0, np.cumsum(length)[:-1]] / length.sum()
    best, along = np.full(len(q), 9.), np.zeros(len(q))
    for i in range(len(a)):
        t = np.clip((q - a[i]) @ (b[i] - a[i]) / length[i] ** 2, 0, 1)
        d = np.linalg.norm(q - a[i] - t[:, None] * (b[i] - a[i]), axis=1)
        closer = d < best
        best[closer], along[closer] = d[closer], (start[i] + t * length[i] / length.sum())[closer]
    return best, along
