"""Procedural larva, phantom and particle meshes (NumPy only, no Blender).

Larva local frame: +x = snout direction, +y = left, +z = dorsal. The origin sits on the
midline at s = S0 (s = 0 snout, s = 1 tail tip), roughly the centre of mass.

Midline (inextensible, bending in the horizontal plane):
    theta(s) = amp * A_tail * (0.12 + 0.88 s^2) * sin(2 pi s / lambda - phase)    travelling wave
             + bend_c * 1.25 pi (s - S0)                                          C-start
             + bend_s * 0.55 pi sin(2 pi (s - S0))                                S-strike
    P(s) = -L * integral_{S0}^{s} (cos theta, sin theta) ds

Every part is a closed, outward-oriented triangle mesh tagged with a part id that the
renderer maps to a material.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tank import orient_outward

PART_NAMES = ("body", "eye", "yolk", "oil", "swim_bladder", "gut", "notochord", "pigment",
              "nylon", "rotifer", "artemia", "debris", "bubble",
              "shrimp_body", "shrimp_shell", "shrimp_limb", "shrimp_seta", "shrimp_gut")
(PART_BODY, PART_EYE, PART_YOLK, PART_OIL, PART_SWIMBLADDER, PART_GUT, PART_NOTOCHORD,
 PART_PIGMENT, PART_NYLON, PART_ROTIFER, PART_ARTEMIA, PART_DEBRIS, PART_BUBBLE,
 PART_SHRIMP_BODY, PART_SHRIMP_SHELL, PART_SHRIMP_LIMB, PART_SHRIMP_SETA, PART_SHRIMP_GUT) = range(18)

S0 = 0.35

LODS = {
    "low": dict(n_s=18, n_t=8, sph=(8, 5), tube_s=8, tube_t=6, pigments=False),
    "high": dict(n_s=64, n_t=22, sph=(16, 10), tube_s=28, tube_t=10, pigments=True),
}

BANK_PHASES = 12
BANK_STRAIGHT = BANK_PHASES
BANK_C_POS, BANK_C_NEG, BANK_S_POS, BANK_S_NEG = range(BANK_PHASES + 1, BANK_PHASES + 5)
BANK_POSES = BANK_PHASES + 5


# --------------------------------------------------------------------------- containers

@dataclass
class MeshData:
    verts: np.ndarray   # (V, 3) float32
    faces: np.ndarray   # (F, 3) int32
    parts: np.ndarray   # (F,) uint8

    @staticmethod
    def empty() -> "MeshData":
        return MeshData(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros(0, np.uint8))

    def transformed(self, R: np.ndarray, t, scale: float = 1.0) -> "MeshData":
        v = (self.verts.astype(np.float64) * scale) @ np.asarray(R).T + np.asarray(t)
        return MeshData(v.astype(np.float32), self.faces, self.parts)

    @staticmethod
    def merge(meshes: list["MeshData"]) -> "MeshData":
        meshes = [m for m in meshes if len(m.faces)]
        if not meshes:
            return MeshData.empty()
        offs = np.cumsum([0] + [len(m.verts) for m in meshes[:-1]])
        return MeshData(
            np.concatenate([m.verts for m in meshes]).astype(np.float32),
            np.concatenate([m.faces + o for m, o in zip(meshes, offs)]).astype(np.int32),
            np.concatenate([m.parts for m in meshes]).astype(np.uint8),
        )


@dataclass
class Morph:
    length: float
    body_depth: float = 0.12        # relative to L
    eye_diameter: float = 0.08      # relative to L
    eye_pigmented: bool = True
    yolk_length: float = 0.0        # relative to L
    yolk_depth: float = 0.0         # relative to L
    oil_diameter: float = 0.0       # m
    fin_fold: float = 0.05          # relative to L
    swim_bladder: bool = False
    gut: bool = True
    pigment_spots: int = 12
    kind: int = 0                   # 0 larva, 1 rod (nylon phantom), 2 shrimp
    rod_diameter: float = 0.0       # m
    mesh_id: int = 0                # shrimp: index from shrimp_mesh_id()
    seed: int = 0

    @classmethod
    def from_traits(cls, tr: dict, i: int, seed: int = 0) -> "Morph":
        return cls(
            length=float(tr["length"][i]), body_depth=float(tr["body_depth"][i]),
            eye_diameter=float(tr["eye_diameter"][i]), eye_pigmented=bool(tr["eye_pigmented"][i]),
            yolk_length=float(tr["yolk_length"][i]), yolk_depth=float(tr["yolk_depth"][i]),
            oil_diameter=float(tr["oil_diameter"][i]), fin_fold=float(tr["fin_fold"][i]),
            swim_bladder=bool(tr["swim_bladder"][i]), gut=bool(tr["mouth_open"][i]),
            pigment_spots=int(tr["pigment_spots"][i]), kind=int(tr["kind"][i]),
            rod_diameter=float(tr["rod_diameter"][i]), mesh_id=int(tr["mesh_id"][i]), seed=int(seed),
        )


@dataclass
class Pose:
    phase: float = 0.0
    amp: float = 0.0
    tail_amp: float = 0.5      # rad, midline angle at the tail when amp = 1
    wavelength: float = 0.9    # body lengths
    bend_c: float = 0.0        # -1..1
    bend_s: float = 0.0        # -1..1


# --------------------------------------------------------------------------- primitives

def _close_rings(rings: np.ndarray, tip0: np.ndarray, tip1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed mesh from (n, m, 3) rings capped by two tip vertices; outward oriented."""
    n, m, _ = rings.shape
    V = np.concatenate([tip0[None], rings.reshape(-1, 3), tip1[None]])
    j = np.arange(m)
    jn = (j + 1) % m
    F = [np.stack([np.zeros(m, int), 1 + j, 1 + jn], axis=1)]
    for k in range(n - 1):
        a, b = 1 + k * m, 1 + (k + 1) * m
        F.append(np.stack([a + j, b + j, b + jn], axis=1))
        F.append(np.stack([a + j, b + jn, a + jn], axis=1))
    last = 1 + (n - 1) * m
    F.append(np.stack([last + j, np.full(m, len(V) - 1), last + jn], axis=1))
    F = np.concatenate(F)
    return V, orient_outward(V, F)


def _ellipsoid(c, U, radii, nu: int, nv: int) -> tuple[np.ndarray, np.ndarray]:
    """Ellipsoid centred at c; rows of U are its axes (poles along U[0])."""
    c = np.asarray(c, float)
    U = np.asarray(U, float)
    ra, rb, rc = radii
    th = np.linspace(0.0, math.pi, nv + 1)[1:-1]
    ph = 2.0 * math.pi * np.arange(nu) / nu
    rings = (c + np.cos(th)[:, None, None] * ra * U[0]
             + np.sin(th)[:, None, None] * (np.cos(ph)[None, :, None] * rb * U[1]
                                           + np.sin(ph)[None, :, None] * rc * U[2]))
    return _close_rings(rings, c + ra * U[0], c - ra * U[0])


def _frame(T, N, Z):
    return np.stack([T, N, Z])


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smooth(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# --------------------------------------------------------------------------- body profile

def half_height(s, depth_rel):
    s = np.asarray(s, float)
    head = np.sqrt(np.clip(s / 0.10, 0.0, 1.0))
    taper = 1.0 - 0.82 * np.clip((s - 0.22) / 0.78, 0.0, None) ** 1.1
    return 0.5 * depth_rel * np.maximum(head * taper, 0.02)


def half_width(s, depth_rel):
    s = np.asarray(s, float)
    ratio = 0.62 + 0.40 * np.exp(-((s - 0.08) / 0.09) ** 2)
    return half_height(s, depth_rel) * ratio


def fin_profiles(s):
    s = np.asarray(s, float)
    end = 1.0 - _smooth(0.985, 1.0, s)
    dorsal = _smooth(0.24, 0.40, s) * end
    ventral = _smooth(0.52, 0.64, s) * end
    return dorsal, ventral


class Midline:
    def __init__(self, length: float, pose: Pose, n: int = 257):
        s = np.linspace(0.0, 1.0, n)
        th = (pose.amp * pose.tail_amp * (0.12 + 0.88 * s * s) * np.sin(2.0 * math.pi * s / pose.wavelength - pose.phase)
              + pose.bend_c * 1.25 * math.pi * (s - S0)
              + pose.bend_s * 0.55 * math.pi * np.sin(2.0 * math.pi * (s - S0)))
        t2 = np.stack([np.cos(th), np.sin(th)], axis=1)
        C = np.zeros((n, 2))
        C[1:] = np.cumsum(0.5 * (t2[1:] + t2[:-1]) * np.diff(s)[:, None], axis=0)
        c0 = np.array([np.interp(S0, s, C[:, 0]), np.interp(S0, s, C[:, 1])])
        self.s, self.th, self.P, self.L = s, th, -length * (C - c0), length

    def at(self, sq):
        sq = np.atleast_1d(np.asarray(sq, float))
        x = np.interp(sq, self.s, self.P[:, 0])
        y = np.interp(sq, self.s, self.P[:, 1])
        th = np.interp(sq, self.s, self.th)
        z = np.zeros_like(sq)
        P = np.stack([x, y, z], axis=1)
        T = np.stack([np.cos(th), np.sin(th), z], axis=1)
        N = np.stack([-np.sin(th), np.cos(th), z], axis=1)
        return P, T, N


def _tube_along(ml: Midline, s0: float, s1: float, n_s: int, n_t: int, radius_fn, z_off_fn,
                flat_ends: bool = False) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(s0, s1, n_s)
    if not flat_ends:
        s_r = s[1:-1]
    else:
        s_r = s
    P, T, N = ml.at(s_r)
    Z = np.array([0.0, 0.0, 1.0])
    r = radius_fn(s_r)
    P = P + Z * z_off_fn(s_r)[:, None]
    ang = 2.0 * math.pi * np.arange(n_t) / n_t
    rings = (P[:, None, :] + N[:, None, :] * (r[:, None] * np.cos(ang)[None, :])[..., None]
             + Z[None, None, :] * (r[:, None] * np.sin(ang)[None, :])[..., None])
    if flat_ends:
        tip0, tip1 = P[0], P[-1]
    else:
        Pe, _, _ = ml.at([s0, s1])
        tip0 = Pe[0] + Z * z_off_fn(np.array([s0]))[0]
        tip1 = Pe[1] + Z * z_off_fn(np.array([s1]))[0]
    return _close_rings(rings, tip0, tip1)


# --------------------------------------------------------------------------- larva

def larva_mesh(m: Morph, pose: Pose, lod: str = "high") -> MeshData:
    if m.kind == 1:
        return rod_mesh(m, pose, lod)
    if m.kind == 2:
        return shrimp_mesh(m, pose)
    cfg = LODS[lod]
    L = m.length
    ml = Midline(L, pose)
    Z = np.array([0.0, 0.0, 1.0])
    out: list[MeshData] = []

    def add(V, F, part):
        out.append(MeshData(V.astype(np.float32), F.astype(np.int32), np.full(len(F), part, np.uint8)))

    # body with dorsal/ventral fin fold
    u = np.linspace(0.0, 1.0, cfg["n_s"])
    s = u ** 1.2
    s_in = s[1:-1]
    P, T, N = ml.at(s_in)
    hh = half_height(s_in, m.body_depth) * L
    hw = half_width(s_in, m.body_depth) * L
    fd, fv = fin_profiles(s_in)
    fd, fv = fd * m.fin_fold * L, fv * m.fin_fold * L
    n_t = cfg["n_t"]
    ang = 2.0 * math.pi * np.arange(n_t) / n_t
    sig = 0.55 * 2.0 * math.pi / n_t
    gd = np.exp(-(_wrap(ang - 0.5 * math.pi) / sig) ** 2)
    gv = np.exp(-(_wrap(ang - 1.5 * math.pi) / sig) ** 2)
    zoff = hh[:, None] * np.sin(ang)[None] + fd[:, None] * gd[None] - fv[:, None] * gv[None]
    rings = (P[:, None, :] + N[:, None, :] * (hw[:, None] * np.cos(ang)[None])[..., None]
             + Z[None, None, :] * zoff[..., None])
    ends, _, _ = ml.at([0.0, 1.0])
    add(*_close_rings(rings, ends[0], ends[1]), PART_BODY)

    nu, nv = cfg["sph"]
    # eyes
    se = 0.075
    Pe, Te, Ne = ml.at(se)
    he = float(half_height(se, m.body_depth)) * L
    we = float(half_width(se, m.body_depth)) * L
    re = 0.5 * m.eye_diameter * L
    for side in (1.0, -1.0):
        c = Pe[0] + Ne[0] * side * 0.72 * we + Z * 0.15 * he
        V, F = _ellipsoid(c, _frame(Te[0], Ne[0], Z), (re, 0.85 * re, re), nu, nv)
        add(V, F, PART_EYE if m.eye_pigmented else PART_BODY)

    # yolk sac and oil globule
    has_yolk = m.yolk_length > 0.01 and m.yolk_depth > 0.005
    if has_yolk:
        al, ah, aw = 0.5 * m.yolk_length * L, 0.5 * m.yolk_depth * L, 0.42 * m.yolk_depth * L
        syc = 0.10 + 0.5 * m.yolk_length
        Py, Ty, Ny = ml.at(syc)
        hy = float(half_height(syc, m.body_depth)) * L
        cy = Py[0] - Z * (0.35 * hy + 0.35 * ah)
        add(*_ellipsoid(cy, _frame(Ty[0], Ny[0], Z), (al, aw, ah), nu, nv), PART_YOLK)
        if m.oil_diameter > 0:
            ro = 0.5 * m.oil_diameter
            co = cy - Ty[0] * max(al - 1.3 * ro, 0.0)
            add(*_ellipsoid(co, _frame(Ty[0], Ny[0], Z), (ro, ro, ro), max(nu // 2, 6), max(nv // 2, 4)), PART_OIL)
    elif m.oil_diameter > 0:
        so = 0.22
        Po, To, No = ml.at(so)
        ho = float(half_height(so, m.body_depth)) * L
        ro = 0.5 * m.oil_diameter
        add(*_ellipsoid(Po[0] - Z * 0.4 * ho, _frame(To[0], No[0], Z), (ro, ro, ro),
                        max(nu // 2, 6), max(nv // 2, 4)), PART_OIL)

    # swim bladder (gas)
    if m.swim_bladder:
        ssb = 0.31
        Ps, Ts, Ns = ml.at(ssb)
        hs = float(half_height(ssb, m.body_depth)) * L
        ws = float(half_width(ssb, m.body_depth)) * L
        add(*_ellipsoid(Ps[0] + Z * 0.12 * hs, _frame(Ts[0], Ns[0], Z),
                        (0.055 * L, 0.55 * ws, 0.45 * hs), nu, nv), PART_SWIMBLADDER)

    ts, tt = cfg["tube_s"], cfg["tube_t"]
    # gut (after mouth opening)
    if m.gut:
        add(*_tube_along(ml, 0.20, 0.56, ts, tt,
                         lambda q: 0.30 * half_height(q, m.body_depth) * L,
                         lambda q: -0.42 * half_height(q, m.body_depth) * L), PART_GUT)
    # notochord
    add(*_tube_along(ml, 0.12, 0.985, ts, tt,
                     lambda q: 0.12 * half_height(q, m.body_depth) * L + 0.002 * L,
                     lambda q: 0.10 * half_height(q, m.body_depth) * L), PART_NOTOCHORD)

    # melanophores
    if cfg["pigments"] and m.pigment_spots > 0:
        rng = np.random.default_rng(m.seed)
        k = m.pigment_spots
        sk = rng.uniform(0.15, 0.95, k)
        side = rng.random(k)
        tk = np.where(side < 0.5, 0.5 * math.pi, np.where(side < 0.85, 1.5 * math.pi,
                                                            np.where(rng.random(k) < 0.5, 0.0, math.pi)))
        Pk, Tk, Nk = ml.at(sk)
        hk = half_height(sk, m.body_depth) * L
        wk = half_width(sk, m.body_depth) * L
        for i in range(k):
            ct, st = math.cos(tk[i]), math.sin(tk[i])
            c = Pk[i] + Nk[i] * wk[i] * ct + Z * hk[i] * st
            nrm = Nk[i] * ct / max(wk[i], 1e-9) + Z * st / max(hk[i], 1e-9)
            nrm /= np.linalg.norm(nrm)
            b = np.cross(nrm, Tk[i])
            r = 0.010 * L * rng.uniform(0.7, 1.3)
            add(*_ellipsoid(c, _frame(Tk[i], b, nrm), (r, r, 0.35 * r), 8, 5), PART_PIGMENT)
    return MeshData.merge(out)


def rod_mesh(m: Morph, pose: Pose, lod: str = "high") -> MeshData:
    """Nylon fishing-line phantom: a (slightly curved) cylinder with flat ends."""
    cfg = LODS[lod]
    ml = Midline(m.length, Pose(bend_c=pose.bend_c))
    r = 0.5 * m.rod_diameter
    V, F = _tube_along(ml, 0.0, 1.0, max(cfg["n_s"] // 3, 4), max(cfg["n_t"] // 2, 8),
                       lambda q: np.full_like(q, r), lambda q: np.zeros_like(q), flat_ends=True)
    return MeshData(V.astype(np.float32), F.astype(np.int32), np.full(len(F), PART_NYLON, np.uint8))


# --------------------------------------------------------------------------- shrimp (imported poses)

SHRIMP_DIR = Path(__file__).resolve().parents[2] / "assets" / "shrimp"
_SHRIMP_NAMES: list[str] = []
_SHRIMP_DATA: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []


def shrimp_mesh_id(name: str) -> int:
    """Load assets/shrimp/<name>.npz (written by scripts/import_shrimp.py) once; returns its index."""
    if name not in _SHRIMP_NAMES:
        with np.load(SHRIMP_DIR / f"{name}.npz") as z:
            _SHRIMP_DATA.append((z["verts"], z["faces"], z["parts"]))
        _SHRIMP_NAMES.append(name)
    return _SHRIMP_NAMES.index(name)


def shrimp_mesh(m: Morph, pose: Pose) -> MeshData:
    """Pose of the swimming cycle nearest to pose.phase, scaled to the larva's body length."""
    V, F, parts = _SHRIMP_DATA[m.mesh_id]
    k = int(pose.phase / (2.0 * math.pi) * len(V)) % len(V)
    return MeshData(V[k] * np.float32(m.length), F, parts)


# --------------------------------------------------------------------------- pose bank

def bank_poses(tail_amp: float, wavelength: float = 0.9) -> list[Pose]:
    poses = [Pose(phase=2.0 * math.pi * k / BANK_PHASES, amp=1.0, tail_amp=tail_amp, wavelength=wavelength)
             for k in range(BANK_PHASES)]
    poses.append(Pose(amp=0.12, tail_amp=tail_amp, wavelength=wavelength))
    poses += [Pose(bend_c=0.8), Pose(bend_c=-0.8), Pose(bend_s=0.8), Pose(bend_s=-0.8)]
    return poses


def shrimp_bank_poses() -> list[Pose]:
    """BANK_POSES poses spread over the swimming cycle."""
    return [Pose(phase=2.0 * math.pi * (k + 0.5) / BANK_POSES) for k in range(BANK_POSES)]


def shrimp_bank_pose_index(phase) -> np.ndarray:
    return np.floor(np.asarray(phase) / (2.0 * math.pi) * BANK_POSES).astype(np.int64) % BANK_POSES


def bank_pose_index(amp, phase, bend_c, bend_s) -> np.ndarray:
    idx = (np.floor(np.asarray(phase) / (2.0 * math.pi) * BANK_PHASES).astype(np.int64)) % BANK_PHASES
    idx = np.where(np.asarray(amp) < 0.35, BANK_STRAIGHT, idx)
    idx = np.where(bend_c > 0.3, BANK_C_POS, np.where(bend_c < -0.3, BANK_C_NEG, idx))
    idx = np.where(bend_s > 0.3, BANK_S_POS, np.where(bend_s < -0.3, BANK_S_NEG, idx))
    return idx


# --------------------------------------------------------------------------- particles (unit length)

def particle_mesh(kind: int, seed: int = 0, lod: str = "high") -> MeshData:
    """Meshes with characteristic length 1 (scale by the particle size)."""
    nu, nv = LODS[lod]["sph"]
    out: list[MeshData] = []
    I = np.eye(3)

    def add(V, F, part):
        out.append(MeshData(V.astype(np.float32), F.astype(np.int32), np.full(len(F), part, np.uint8)))

    def rot_z(a):
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    if kind == 0:      # rotifer: lorica, corona, posterior spines
        add(*_ellipsoid((0, 0, 0), I, (0.5, 0.34, 0.30), nu, nv), PART_ROTIFER)
        add(*_ellipsoid((0.42, 0, 0), I, (0.12, 0.27, 0.24), nu, nv), PART_ROTIFER)
        for sgn in (1, -1):
            add(*_ellipsoid((-0.48, 0.13 * sgn, 0), rot_z(math.radians(15 * sgn)), (0.17, 0.03, 0.03), 8, 5),
                PART_ROTIFER)
    elif kind == 1:    # Artemia nauplius: body, naupliar eye, three pairs of limbs
        add(*_ellipsoid((0, 0, 0), I, (0.5, 0.24, 0.22), nu, nv), PART_ARTEMIA)
        add(*_ellipsoid((0.40, 0, 0.05), I, (0.07, 0.07, 0.07), 8, 5), PART_EYE)
        for x, a in ((0.30, 55.0), (0.17, 75.0), (0.04, 95.0)):
            for sgn in (1, -1):
                ang = math.radians(a) * sgn
                c = np.array([x + 0.25 * math.cos(ang), 0.25 * math.sin(ang) + 0.18 * sgn, 0.0])
                add(*_ellipsoid(c, rot_z(ang), (0.27, 0.035, 0.035), 8, 5), PART_ARTEMIA)
    elif kind == 2:    # debris: lumpy blob
        V, F = _ellipsoid((0, 0, 0), I, (0.5, 0.5, 0.5), nu, nv)
        rng = np.random.default_rng(seed)
        dirs = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-9)
        bump = np.ones(len(V))
        for _ in range(5):
            k = rng.standard_normal(3) * 3.0
            bump += 0.12 * np.cos(dirs @ k + rng.uniform(0, 2 * math.pi))
        add(V * bump[:, None] * np.array([1.0, 0.8, 0.6]), F, PART_DEBRIS)
    else:              # bubble
        add(*_ellipsoid((0, 0, 0), I, (0.5, 0.5, 0.5), nu, nv), PART_BUBBLE)
    return MeshData.merge(out)
