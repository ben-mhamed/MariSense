"""bpy helpers: collections, NumPy -> mesh, point clouds, rotations."""
from __future__ import annotations

import numpy as np

import bpy
from mathutils import Matrix


# --------------------------------------------------------------------------- collections

def _find_layer_collection(lc, coll):
    if lc.collection == coll:
        return lc
    for child in lc.children:
        found = _find_layer_collection(child, coll)
        if found is not None:
            return found
    return None


def set_excluded(scene, coll, value: bool = True):
    for vl in scene.view_layers:
        lc = _find_layer_collection(vl.layer_collection, coll)
        if lc is not None:
            lc.exclude = value


def get_collection(name: str, parent=None, scene=None):
    """Collection `name` linked under `parent` (default: the scene's master collection)."""
    scene = scene or bpy.context.scene
    coll = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    parent = parent if parent is not None else scene.collection
    if parent.children.get(coll.name) is None:
        parent.children.link(coll)
    return coll


def _remove_data(data):
    if data is None or data.users > 0:
        return
    for store, typ in ((bpy.data.meshes, bpy.types.Mesh), (bpy.data.cameras, bpy.types.Camera),
                       (bpy.data.lights, bpy.types.Light), (bpy.data.curves, bpy.types.Curve)):
        if isinstance(data, typ):
            store.remove(data)
            return


def remove_collection(name: str):
    """Delete a collection, its children and their objects (and orphaned object data)."""
    coll = bpy.data.collections.get(name)
    if coll is None:
        return
    for child in list(coll.children):
        remove_collection(child.name)
    for ob in list(coll.objects):
        data = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        _remove_data(data)
    bpy.data.collections.remove(coll)


def link_object(ob, coll):
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    coll.objects.link(ob)
    return ob


def new_object(name: str, data, coll):
    old = bpy.data.objects.get(name)
    if old is not None:
        old_data = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        _remove_data(old_data)
    ob = bpy.data.objects.new(name, data)
    coll.objects.link(ob)
    return ob


# --------------------------------------------------------------------------- meshes

def mesh_from_arrays(name: str, V: np.ndarray, F: np.ndarray, mat_idx: np.ndarray | None = None,
                     smooth: bool = True, me=None):
    """Triangle mesh from arrays; reuses `me` (clearing it) when given."""
    if me is None:
        me = bpy.data.meshes.new(name)
    else:
        me.clear_geometry()
    V = np.ascontiguousarray(V, dtype=np.float32).reshape(-1, 3)
    F = np.ascontiguousarray(F, dtype=np.int32).reshape(-1, 3)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.ravel())
    if len(F):
        me.loops.add(3 * len(F))
        me.loops.foreach_set("vertex_index", F.ravel())
        me.polygons.add(len(F))
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(F), 3, dtype=np.int32))
        if mat_idx is not None:
            me.polygons.foreach_set("material_index", np.ascontiguousarray(mat_idx, dtype=np.int32))
    me.update(calc_edges=True)
    if smooth and len(F):
        me.shade_smooth()
    return me


def box_arrays(center, half) -> tuple[np.ndarray, np.ndarray]:
    c = np.asarray(center, float)
    h = np.asarray(half, float)
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                  [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int32)
    return c + s * h, F


def set_points(me, P: np.ndarray, attrs: dict[str, tuple[str, np.ndarray]]):
    """Vertex-only mesh with point attributes {name: (type, array)}."""
    P = np.ascontiguousarray(P, dtype=np.float32).reshape(-1, 3)
    if len(me.vertices) != len(P):
        me.clear_geometry()
        me.vertices.add(len(P))
    if len(P):
        me.vertices.foreach_set("co", P.ravel())
    for name, (typ, arr) in attrs.items():
        a = me.attributes.get(name)
        if a is None or a.data_type != typ:
            if a is not None:
                me.attributes.remove(a)
            a = me.attributes.new(name, typ, "POINT")
        if len(P):
            dt = np.int32 if typ == "INT" else np.float32
            a.data.foreach_set("value", np.ascontiguousarray(arr, dtype=dt).ravel())
    me.update()


def set_vertex_z(me, idx: np.ndarray, z: np.ndarray):
    co = np.empty(3 * len(me.vertices), np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    co[idx, 2] = z
    me.vertices.foreach_set("co", co.ravel())
    me.update()


# --------------------------------------------------------------------------- rotations

def heading_matrices(e: np.ndarray) -> np.ndarray:
    """(n,3,3) rotations whose columns are (heading, left, up') for unit headings e."""
    e = np.asarray(e, dtype=np.float64).reshape(-1, 3)
    y = np.cross(np.array([0.0, 0.0, 1.0]), e)
    n = np.linalg.norm(y, axis=1, keepdims=True)
    y = np.where(n > 1e-6, y / np.maximum(n, 1e-12), np.array([0.0, 1.0, 0.0]))
    z = np.cross(e, y)
    return np.stack([e, y, z], axis=2)


def heading_quats(e: np.ndarray) -> np.ndarray:
    """Quaternions (w, x, y, z) of heading_matrices(e) without building matrices:
    yaw psi about z, then pitch theta about the local y (q = q_z(psi) * q_y(-theta))."""
    e = np.asarray(e, dtype=np.float32).reshape(-1, 3)
    psi = np.arctan2(e[:, 1], e[:, 0])
    theta = np.arcsin(np.clip(e[:, 2], -1.0, 1.0))
    w1, z1 = np.cos(0.5 * psi), np.sin(0.5 * psi)
    w2, y2 = np.cos(-0.5 * theta), np.sin(-0.5 * theta)
    return np.stack([w1 * w2, -z1 * y2, w1 * y2, w2 * z1], axis=1).astype(np.float32)


def roll_quats(q: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """q * q_x(roll): turn each body about its own heading first."""
    w, x, y, z = np.asarray(q, dtype=np.float32).T
    c, s = np.cos(0.5 * roll), np.sin(0.5 * roll)
    return np.stack([w * c - x * s, x * c + w * s, y * c + z * s, z * c - y * s], axis=1).astype(np.float32)


def roll_matrices(roll: np.ndarray) -> np.ndarray:
    """(n,3,3) rotations about +x."""
    c, s = np.cos(roll), np.sin(roll)
    o, i = np.zeros_like(c), np.ones_like(c)
    return np.stack([np.stack([i, o, o], 1), np.stack([o, c, -s], 1), np.stack([o, s, c], 1)], axis=1)


def matrices_to_quats(R: np.ndarray) -> np.ndarray:
    """(n,3,3) rotation matrices -> (n,4) quaternions (w, x, y, z), Blender order."""
    R = np.asarray(R, dtype=np.float64)
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    w = 0.5 * np.sqrt(np.maximum(0.0, 1.0 + m00 + m11 + m22))
    x = 0.5 * np.sqrt(np.maximum(0.0, 1.0 + m00 - m11 - m22))
    y = 0.5 * np.sqrt(np.maximum(0.0, 1.0 - m00 + m11 - m22))
    z = 0.5 * np.sqrt(np.maximum(0.0, 1.0 - m00 - m11 + m22))
    x = np.copysign(x, R[:, 2, 1] - R[:, 1, 2])
    y = np.copysign(y, R[:, 0, 2] - R[:, 2, 0])
    z = np.copysign(z, R[:, 1, 0] - R[:, 0, 1])
    q = np.stack([w, x, y, z], axis=1)
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def quats_to_matrices(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], axis=1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], axis=1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], axis=1),
    ], axis=1)


def to_matrix(M: np.ndarray) -> Matrix:
    return Matrix([list(map(float, row)) for row in np.asarray(M)])


def pose_matrix(origin, yaw: float) -> Matrix:
    c, s = np.cos(yaw), np.sin(yaw)
    M = np.eye(4)
    M[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    M[:3, 3] = origin
    return to_matrix(M)
