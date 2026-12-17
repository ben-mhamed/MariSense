"""Tank geometry: analytic distance to the walls, volume, sampling and meshes.

Coordinates: metres, z up, z = 0 at the lowest point of the tank, the tank axis
(round tanks) or centre (rectangular tanks) at x = y = 0. The water surface is
the plane z = water_level.
"""
from __future__ import annotations

import math

import numpy as np

from .config import TankConfig

SHAPE_CODES = {"cylindrical": 0, "cylindroconical": 1, "rectangular": 2}


class Tank:
    def __init__(self, cfg: TankConfig):
        self.cfg = cfg
        self.shape = SHAPE_CODES[cfg.shape]
        self.water_level = cfg.water_level
        self.R = cfg.radius
        self.hx = 0.5 * cfg.length
        self.hy = 0.5 * cfg.width
        self.cone_h = cfg.cone_height if self.shape == 1 else 0.0
        self.drain_r = cfg.drain_radius
        self.screen_r = cfg.screen_radius if self.shape != 2 else 0.0
        self.screen_h = cfg.screen_height

    # ------------------------------------------------------------------ queries
    @property
    def is_round(self) -> bool:
        return self.shape != 2

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        if self.is_round:
            lo = np.array([-self.R, -self.R, 0.0])
            hi = np.array([self.R, self.R, self.cfg.wall_height])
        else:
            lo = np.array([-self.hx, -self.hy, 0.0])
            hi = np.array([self.hx, self.hy, self.cfg.wall_height])
        return lo, hi

    def floor_z(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if self.shape == 1:
            r = np.hypot(x, y)
            return np.clip(self.cone_h * (r - self.drain_r) / (self.R - self.drain_r), 0.0, None)
        return np.zeros(np.broadcast(x, y).shape)

    def volume_m3(self) -> float:
        h = self.water_level
        if self.shape == 0:
            return math.pi * self.R ** 2 * h
        if self.shape == 1:
            r0, R, hc = self.drain_r, self.R, self.cone_h
            frustum = math.pi * hc / 3.0 * (r0 * r0 + r0 * R + R * R)
            return frustum + math.pi * R * R * (h - hc)
        return 4.0 * self.hx * self.hy * h

    def boundary(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the nearest wall (positive inside) and inward unit normal.

        The water surface is not a wall (see `water_level`). Mirrors
        kernels.tank_boundary so the two can be cross-checked in tests.
        """
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        n = np.zeros_like(p)
        if self.shape == 2:
            cands = [
                (x + self.hx, (1, 0, 0)), (self.hx - x, (-1, 0, 0)),
                (y + self.hy, (0, 1, 0)), (self.hy - y, (0, -1, 0)),
                (z, (0, 0, 1)),
            ]
            d = np.full(len(p), np.inf)
            for dist, nn in cands:
                m = dist < d
                d[m] = dist[m]
                n[m] = nn
            return d, n
        r = np.hypot(x, y)
        safe = np.maximum(r, 1e-9)
        rad = np.stack([np.where(r > 1e-9, x / safe, 1.0), np.where(r > 1e-9, y / safe, 0.0)], axis=1)
        d = self.R - r
        n[:, 0], n[:, 1] = -rad[:, 0], -rad[:, 1]
        db = z.copy()
        m = db < d
        d[m] = db[m]
        n[m] = (0.0, 0.0, 1.0)
        if self.shape == 1:
            dr = self.R - self.drain_r
            Lc = math.hypot(dr, self.cone_h)
            nr, nz = -self.cone_h / Lc, dr / Lc
            dc = (r - self.drain_r) * nr + z * nz
            m = dc < d
            d[m] = dc[m]
            n[m, 0] = rad[m, 0] * nr
            n[m, 1] = rad[m, 1] * nr
            n[m, 2] = nz
        if self.screen_r > 0:
            ds = np.where(z < self.screen_h, r - self.screen_r, np.inf)
            m = ds < d
            d[m] = ds[m]
            n[m, 0] = rad[m, 0]
            n[m, 1] = rad[m, 1]
            n[m, 2] = 0.0
        return d, n

    def contains(self, p: np.ndarray, margin: float = 0.0) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        d, _ = self.boundary(p)
        return (d > margin) & (p[:, 2] < self.water_level - margin)

    def sample_uniform(self, n: int, rng: np.random.Generator, margin: float = 0.005) -> np.ndarray:
        lo, hi = self.bbox()
        hi = hi.copy()
        hi[2] = self.water_level
        out = []
        need = n
        while need > 0:
            m = max(int(need * 1.6) + 16, 64)
            c = lo + (hi - lo) * rng.random((m, 3))
            c = c[self.contains(c, margin)]
            out.append(c[:need])
            need -= len(out[-1])
        return np.concatenate(out, axis=0) if out else np.zeros((0, 3))

    # ------------------------------------------------------------------ meshes
    def _profile(self, inset: float = 0.0) -> list[tuple[float, float]]:
        """(r, z) profile of the inner wall from the axis outward and up to the rim."""
        e = inset
        R = self.R - e
        top = self.cfg.wall_height
        if self.shape == 0:
            return [(0.0, e), (R, e), (R, top)]
        r0 = max(self.drain_r - e, 0.0)
        return [(0.0, e), (r0, e), (R, self.cone_h + e), (R, top)]

    @staticmethod
    def _revolve(profile, n_seg: int) -> tuple[np.ndarray, np.ndarray]:
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        verts = [np.array([[0.0, 0.0, profile[0][1]]])]
        for r, z in profile[1:]:
            verts.append(np.stack([r * ca, r * sa, np.full(n_seg, z)], axis=1))
        V = np.concatenate(verts, axis=0)
        F = []
        j = np.arange(n_seg)
        jn = (j + 1) % n_seg
        F.append(np.stack([np.zeros(n_seg, int), 1 + j, 1 + jn], axis=1))
        for k in range(len(profile) - 2):
            a = 1 + k * n_seg
            b = a + n_seg
            F.append(np.stack([a + j, b + j, b + jn], axis=1))
            F.append(np.stack([a + j, b + jn, a + jn], axis=1))
        return V, np.concatenate(F, axis=0)

    def shell_mesh(self, n_seg: int = 128) -> tuple[np.ndarray, np.ndarray]:
        """Tank walls + floor, normals pointing into the water (for see-through cutaways)."""
        if self.is_round:
            V, F = self._revolve(self._profile(0.0), n_seg)
            # make the side-wall normal point to the axis
            f = F[-1]
            nrm = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
            c = V[f].mean(axis=0)
            if np.dot(nrm[:2], c[:2]) > 0:
                F = F[:, ::-1]
            return V.astype(np.float32), F.astype(np.int32)
        hx, hy, H = self.hx, self.hy, self.cfg.wall_height
        V = np.array([[-hx, -hy, 0], [hx, -hy, 0], [hx, hy, 0], [-hx, hy, 0],
                      [-hx, -hy, H], [hx, -hy, H], [hx, hy, H], [-hx, hy, H]], dtype=np.float64)
        quads = [(0, 1, 2, 3), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
        F = []
        for a, b, c, d in quads:
            F += [(a, b, c), (a, c, d)]
        return V.astype(np.float32), np.array(F, dtype=np.int32)

    def water_mesh(self, n_seg: int = 128, n_rings: int = 32, grid: float = 0.01,
                   inset: float = 0.001) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closed water body (outward normals). Returns verts, tris, indices of the surface verts."""
        h = self.water_level
        if self.is_round:
            prof = self._profile(inset)[:-1] + [(self.R - inset, h)]
            V, F = self._revolve(prof, n_seg)
            outer0 = len(V) - n_seg
            Rt = self.R - inset
            rings = []
            for k in range(n_rings - 1, 0, -1):
                r = Rt * k / n_rings
                ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
                rings.append(np.stack([r * np.cos(ang), r * np.sin(ang), np.full(n_seg, h)], axis=1))
            centre = np.array([[0.0, 0.0, h]])
            base = len(V)
            V = np.concatenate([V] + rings + [centre], axis=0)
            j = np.arange(n_seg)
            jn = (j + 1) % n_seg
            Fs = [F]
            prev = outer0
            # same winding pattern as _revolve: the cap continues the profile inward
            for k in range(n_rings - 1):
                cur = base + k * n_seg
                Fs.append(np.stack([prev + j, cur + j, cur + jn], axis=1))
                Fs.append(np.stack([prev + j, cur + jn, prev + jn], axis=1))
                prev = cur
            c = len(V) - 1
            Fs.append(np.stack([prev + j, np.full(n_seg, c), prev + jn], axis=1))
            F = np.concatenate(Fs, axis=0)
            top = np.concatenate([np.arange(outer0, outer0 + n_seg), np.arange(base, len(V))])
        else:
            hx, hy = self.hx - inset, self.hy - inset
            nx = max(int(round(2 * hx / grid)), 2)
            ny = max(int(round(2 * hy / grid)), 2)
            gx, gy = np.meshgrid(np.linspace(-hx, hx, nx + 1), np.linspace(-hy, hy, ny + 1), indexing="ij")
            top_v = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, h)], axis=1)
            idx = np.arange(top_v.shape[0]).reshape(nx + 1, ny + 1)
            F = []
            a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
            c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
            F.append(np.stack([a, b, c], axis=1))
            F.append(np.stack([a, c, d], axis=1))
            border = np.concatenate([idx[:, 0], idx[-1, 1:], idx[-2::-1, -1], idx[0, -2:0:-1]])
            nb = len(border)
            bot = top_v[border].copy()
            bot[:, 2] = inset
            base = len(top_v)
            V = np.concatenate([top_v, bot, [[0.0, 0.0, inset]]], axis=0)
            k = np.arange(nb)
            kn = (k + 1) % nb
            F.append(np.stack([border[k], base + k, base + kn], axis=1))
            F.append(np.stack([border[k], base + kn, border[kn]], axis=1))
            F.append(np.stack([base + k, np.full(nb, len(V) - 1), base + kn], axis=1))
            F = np.concatenate(F, axis=0)
            top = np.arange(top_v.shape[0])
        F = orient_outward(V, F)
        return V.astype(np.float32), F.astype(np.int32), top.astype(np.int64)


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def orient_outward(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Flip a closed, consistently wound triangle mesh so its normals point outward."""
    return F[:, ::-1].copy() if signed_volume(V, F) < 0 else F
