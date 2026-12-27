"""Convert the Shrimp_Simulator pose bank into the shrimp mesh file used here.

    blender -b <Shrimp_Simulator>/assets/larvae/zoea_III_pose_bank.blend \
            -P scripts/import_shrimp.py -- [--length-mm 2.5] [--out assets/shrimp/protozoea_III.npz]

The end caps of the limb tubes are separate pieces in the source, which leaves the surface open and
breaks refraction: they are welded to their tube. Every piece becomes a closed, outward-oriented
triangle mesh. Vertices are stored in body lengths (1 = --length-mm), +x = rostrum, +z = dorsal.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import bpy

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from marisense_sim.core.larva_geom import (  # noqa: E402
    PART_EYE, PART_SHRIMP_BODY, PART_SHRIMP_GUT, PART_SHRIMP_LIMB, PART_SHRIMP_SETA, PART_SHRIMP_SHELL)
from marisense_sim.core.tank import signed_volume  # noqa: E402

PARTS = {"LarvalTissue": PART_SHRIMP_BODY, "LarvalCarapace": PART_SHRIMP_SHELL, "LarvalEyes": PART_EYE,
         "DigestiveTract": PART_SHRIMP_GUT, "LarvalAppendages": PART_SHRIMP_LIMB}
SETA_VERTS = 30            # tubes with a single span: the hairs at the limb tips


def pieces(n_verts: int, polys: list[list[int]]) -> np.ndarray:
    """Connected-component id (smallest vertex index) of every vertex."""
    root = np.arange(n_verts)

    def find(a):
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a
    for p in polys:
        for b in p[1:]:
            ra, rb = find(p[0]), find(b)
            root[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n_verts)])


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="import_shrimp")
    ap.add_argument("--length-mm", type=float, default=2.5, help="body length of the source mesh")
    ap.add_argument("--out", default=str(REPO / "assets/shrimp/protozoea_III.npz"))
    a = ap.parse_args(argv)

    obs = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
    me = obs[0].data
    polys = [list(p.vertices) for p in me.polygons]
    V = []
    for o in obs:
        if [list(p.vertices) for p in o.data.polygons] != polys:
            raise SystemExit(f"{o.name}: poses must share one topology")
        co = np.empty(3 * len(o.data.vertices), np.float32)
        o.data.vertices.foreach_get("co", co)
        V.append(co.reshape(-1, 3))
    V = np.stack(V).astype(np.float64)                                   # (poses, verts, 3), metres

    # weld each 6-vertex cap to the tube that follows it
    comp = pieces(V.shape[1], polys)
    ids, counts = np.unique(comp, return_counts=True)
    size = dict(zip(ids.tolist(), counts.tolist()))
    target = np.arange(V.shape[1])
    for k, c in enumerate(ids):
        if size[c] != 6:
            continue
        tube = next(d for d in ids[k + 1:] if size[d] != 6)
        cap, ring = np.flatnonzero(comp == c), np.flatnonzero(comp == tube)
        d = np.linalg.norm(V[0][cap][:, None] - V[0][ring][None], axis=2)
        j = ring[d.argmin(axis=1)]
        if len(set(j.tolist())) != 6 or np.abs(V[:, cap] - V[:, j]).max() > 1e-8:
            raise SystemExit(f"cap at vertex {c} does not coincide with a tube end")
        target[cap] = j

    F, parts = [], []
    for p, poly in zip(polys, me.polygons):
        name = me.materials[poly.material_index].name
        part = PARTS[name]
        if part == PART_SHRIMP_LIMB and size[comp[target[p[0]]]] == SETA_VERTS:
            part = PART_SHRIMP_SETA
        q = target[p]
        for i in range(1, len(q) - 1):
            F.append((q[0], q[i], q[i + 1]))
            parts.append(part)
    F, parts = np.array(F, np.int32), np.array(parts, np.uint8)
    used, inv = np.unique(F, return_inverse=True)
    F, V = inv.reshape(-1, 3).astype(np.int32), V[:, used] / (a.length_mm * 1e-3)

    # closed and outward oriented, piece by piece
    comp = pieces(V.shape[1], F.tolist())
    for c in np.unique(comp):
        sel = comp[F[:, 0]] == c
        f = F[sel]
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        if not np.all(np.unique(e, axis=0, return_counts=True)[1] == 2):
            raise SystemExit(f"piece at vertex {c} is still open")
        if signed_volume(V[0] - V[0, f[0, 0]], f) < 0:
            F[sel] = f[:, ::-1]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, verts=V.astype(np.float32), faces=F, parts=parts)
    print(f"{len(V)} poses, {V.shape[1]} vertices, {len(F)} triangles, {len(np.unique(comp))} closed pieces -> {out}")


main()
