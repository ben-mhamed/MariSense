"""Bounding boxes of larvae in the probe image, computed from the rendered meshes.

The probe camera is orthographic, so a point (x, y, z) of the probe frame (metres) lands at

    u = W/2 - y / px,    v = H/2 - z / px        pixels, origin = top-left corner of the image

and is visible only inside the image and between the windows (|x| <= gap/2). Each box encloses
the part of the larva's mesh inside that volume. Boxes are amodal: a larva hidden behind another
one keeps its full box. Defocus (at most NA * gap / px, ~2.5 px diameter) is not added.

A large image can also be cut into overlapping tiles. Their boxes follow the same rules, with the
tile in place of the image, so a larva cut by a tile edge gets a tight box around the part in view.

Outputs: COCO JSON (all metadata) and YOLO txt next to each image. No Blender here.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .larva_geom import (PART_BODY, PART_NYLON, PART_SHRIMP_BODY, PART_SHRIMP_SETA, PART_SHRIMP_SHELL, PART_YOLK,
                         MeshData)

CATEGORY = {"id": 1, "name": "larva", "supercategory": "larva"}


@dataclass
class LarvaBox:
    larva: int           # index in the simulated population (stable during a run)
    box: tuple[float, float, float, float]     # u0, v0, u1, v1 in pixels, inside the image
    visible: float       # visible fraction of the projected body area, 0..1
    x: float             # position along the optical axis, m (0 = focal plane)


def clipped_bounds(P: np.ndarray, F: np.ndarray, lo, hi) -> tuple[np.ndarray, np.ndarray] | None:
    """Bounds of the mesh surface inside the axis-aligned box [lo, hi]; None if nothing is inside.

    Every edge is clipped (Liang-Barsky), so a larva cut by a corner gets the bounds of the part
    that remains, not its full bounds cut to the image."""
    P = np.asarray(P, np.float64)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    pmin, pmax = P.min(axis=0), P.max(axis=0)
    if np.any(pmax < lo) or np.any(pmin > hi):
        return None
    if np.all(pmin >= lo) and np.all(pmax <= hi):
        return pmin, pmax
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = P[E[:, 0]]
    d = P[E[:, 1]] - a
    flat = d == 0.0
    s = np.where(flat, 1.0, d)
    t1, t2 = (lo - a) / s, (hi - a) / s
    inside = (a >= lo) & (a <= hi)
    near = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2)).max(axis=1)
    far = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2)).min(axis=1)
    near, far = np.maximum(near, 0.0), np.minimum(far, 1.0)
    ok = near <= far
    if not ok.any():
        return None
    Q = np.concatenate([a[ok] + near[ok, None] * d[ok], a[ok] + far[ok, None] * d[ok]])
    return np.clip(Q.min(axis=0), lo, hi), np.clip(Q.max(axis=0), lo, hi)


def larva_box(larva: int, md: MeshData, x: float, gap: float, pixel_size: float, resolution: tuple[int, int],
              origin: tuple[int, int] = (0, 0), size: tuple[int, int] | None = None) -> LarvaBox | None:
    """Box of one larva mesh given in the probe frame; None if no part of it is in view.

    `origin` and `size` select a tile of the image; the box is then in pixels of that tile."""
    W, H = resolution
    V = md.verts.astype(np.float64)
    P = np.stack([0.5 * W - V[:, 1] / pixel_size - origin[0], 0.5 * H - V[:, 2] / pixel_size - origin[1],
                  V[:, 0]], axis=1)
    lo, hi = np.array([0.0, 0.0, -0.5 * gap]), np.array([*(size or resolution), 0.5 * gap])
    keep = md.parts != PART_SHRIMP_SETA          # hairs of 0.2 px: rendered, but too thin to see
    if keep.all():
        b = clipped_bounds(P, md.faces, lo, hi)
    else:
        used, F = np.unique(md.faces[keep], return_inverse=True)
        b = clipped_bounds(P[used], F.reshape(-1, 3), lo, hi)
    if b is None:
        return None
    (u0, v0, _), (u1, v1, _) = b
    if u1 <= u0 or v1 <= v0:
        return None
    T = P[md.faces[np.isin(md.parts, (PART_BODY, PART_YOLK, PART_NYLON, PART_SHRIMP_BODY, PART_SHRIMP_SHELL))]]
    e1, e2 = T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2]
    area = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    c = T.mean(axis=1)
    seen = np.all((c >= lo) & (c <= hi), axis=1)
    visible = float(area[seen].sum() / max(area.sum(), 1e-12))
    return LarvaBox(int(larva), (float(u0), float(v0), float(u1), float(v1)), visible, float(x))


@dataclass(frozen=True)
class Tile:
    row: int
    col: int
    origin: tuple[int, int]      # top-left corner in the full image, px


def tile_grid(resolution: tuple[int, int], size: tuple[int, int], overlap: int) -> list[Tile]:
    """Fewest evenly spaced tiles that cover the image and overlap by at least `overlap` pixels."""
    def starts(full, part):
        if part > full:
            raise ValueError(f"tile {tuple(size)} is larger than the image {tuple(resolution)}")
        n = 1 + math.ceil((full - part) / (part - overlap))
        return [k * (full - part) // max(n - 1, 1) for k in range(n)]
    us, vs = starts(resolution[0], size[0]), starts(resolution[1], size[1])
    return [Tile(r, c, (u, v)) for r, v in enumerate(vs) for c, u in enumerate(us)]


def random_tiles(resolution: tuple[int, int], size: tuple[int, int], count: int, rng) -> list[Tile]:
    """`count` tiles that do not overlap: cells of a grid placed at a random offset in the image."""
    nu, nv = resolution[0] // size[0], resolution[1] // size[1]
    du, dv = (int(rng.integers(0, full - n * part + 1)) for full, n, part in zip(resolution, (nu, nv), size))
    cells = sorted(int(k) for k in rng.choice(nu * nv, count, replace=False))
    return [Tile(k // nu, k % nu, (du + k % nu * size[0], dv + k // nu * size[1])) for k in cells]


def tile_boxes(full: LarvaBox, md: MeshData, gap: float, pixel_size: float, resolution: tuple[int, int],
               tiles: list[Tile], size: tuple[int, int]) -> list[tuple[Tile, LarvaBox]]:
    """Boxes of one larva in every tile that shows a part of it. `full` is its box in the whole image."""
    u0, v0, u1, v1 = full.box
    out = []
    for t in tiles:
        a, b = t.origin
        if u1 <= a or v1 <= b or u0 >= a + size[0] or v0 >= b + size[1]:
            continue
        if u0 >= a and v0 >= b and u1 <= a + size[0] and v1 <= b + size[1]:
            box = replace(full, box=(u0 - a, v0 - b, u1 - a, v1 - b))       # not cut by the tile
        else:
            box = larva_box(full.larva, md, full.x, gap, pixel_size, resolution, t.origin, size)
        if box is not None:
            out.append((t, box))
    return out


def yolo_lines(boxes: list[LarvaBox], resolution: tuple[int, int]) -> str:
    """One 'class xc yc w h' line per box, normalised to the image size (class 0 = larva)."""
    W, H = resolution
    out = []
    for b in boxes:
        u0, v0, u1, v1 = b.box
        out.append(f"0 {(u0 + u1) / (2 * W):.6f} {(v0 + v1) / (2 * H):.6f} {(u1 - u0) / W:.6f} {(v1 - v0) / H:.6f}\n")
    return "".join(out)


def draw_boxes(img: np.ndarray, boxes: list[LarvaBox], min_visible: float, line: int = 4) -> np.ndarray:
    """8-bit RGB copy of a 16-bit grey probe image: green = labelled, red = below min_visible.

    The frame is drawn just outside the box, so it does not cover the larva; at the image border,
    where there is no room outside, it is drawn inside."""
    rgb = np.repeat((img >> 8).astype(np.uint8)[..., None], 3, axis=2)
    h, w = img.shape
    for b in boxes:
        u0, v0, u1, v1 = b.box
        x0, y0 = max(int(np.floor(u0)) - line, 0), max(int(np.floor(v0)) - line, 0)
        x1, y1 = min(int(np.ceil(u1)) + line, w), min(int(np.ceil(v1)) + line, h)
        col = (0, 230, 0) if b.visible >= min_visible else (255, 40, 40)
        rgb[y0:y0 + line, x0:x1] = rgb[y1 - line:y1, x0:x1] = col
        rgb[y0:y1, x0:x0 + line] = rgb[y0:y1, x1 - line:x1] = col
    return rgb


class ProbeAnnotations:
    """Collects the labels of a run: YOLO txt per image, one COCO file for all images (or all tiles)."""

    def __init__(self, out: Path, sim, min_visible: float, resolution=None, file: str = "annotations.json"):
        self.out, self.sim, self.min_visible = Path(out), sim, float(min_visible)
        self.resolution = tuple(resolution or sim.probe.cfg.resolution)
        self.path = self.out / file
        self.images: list[dict] = []
        self.annotations: list[dict] = []

    def add(self, rel: str, boxes: list[LarvaBox], frame: dict) -> int:
        """Register image `rel` (path relative to the run folder). Returns the number of labels."""
        keep = [b for b in boxes if b.visible >= self.min_visible]
        W, H = self.resolution
        image_id = len(self.images) + 1
        self.images.append({"id": image_id, "file_name": rel, "width": W, "height": H,
                            "larvae": len(keep), "larvae_cut": len(boxes) - len(keep),
                            **{k: frame[k] for k in ("t", "index", "phase", "position", "pass_index", "depth", "larvae_inside",
                                                      "source", "tile_origin") if k in frame}})
        pop, tr = self.sim.pop, self.sim.pop.traits
        for b in keep:
            u0, v0, u1, v1 = b.box
            w, h = round(u1 - u0, 2), round(v1 - v0, 2)
            self.annotations.append({
                "id": len(self.annotations) + 1, "image_id": image_id, "category_id": CATEGORY["id"],
                "bbox": [round(u0, 2), round(v0, 2), w, h], "area": round(w * h, 2), "iscrowd": 0,
                "larva_id": b.larva, "species": self.sim.species_names[int(pop.species[b.larva])],
                "dph": round(float(tr["dph"][b.larva]), 2), "length_mm": round(float(tr["length"][b.larva]) * 1e3, 3),
                "alive": bool(pop.alive[b.larva]), "visible": round(b.visible, 3),
                "focus_offset_mm": round(b.x * 1e3, 2),
            })
        (self.out / rel).with_suffix(".txt").write_text(yolo_lines(keep, self.resolution))
        return len(keep)

    def save(self):
        rc = self.sim.sc.run
        data = {"info": {"description": f"MariSense synthetic probe images, run '{rc.name}'", "run": rc.name,
                         "seed": rc.seed, "min_visible": self.min_visible},
                "licenses": [], "categories": [CATEGORY], "images": self.images, "annotations": self.annotations}
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path)           # a stopped job never leaves a half-written file
