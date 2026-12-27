"""Initial population: counts, ages, traits and patchy 3D positions."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import PatchinessConfig
from .species import Species
from .tank import Tank


@dataclass
class Population:
    n: int
    pos: np.ndarray                 # (N, 3)
    head: np.ndarray                # (N, 3) unit heading
    species: np.ndarray             # (N,) index into the species list
    alive: np.ndarray               # (N,) bool
    seed: np.ndarray                # (N,) per-larva geometry seed
    traits: dict[str, np.ndarray] = field(default_factory=dict)
    cohort_counts: list[int] = field(default_factory=list)


class PatchField:
    """Gaussian random field G(x) (random Fourier features, squared-exponential covariance)."""

    def __init__(self, sigma: float, length: float, rng: np.random.Generator, n_features: int = 64):
        self.sigma = sigma
        self.omega = rng.standard_normal((n_features, 3)) / max(length, 1e-6)
        self.phase = rng.uniform(0.0, 2.0 * math.pi, n_features)
        self.norm = math.sqrt(2.0 / n_features)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        if self.sigma <= 0:
            return np.zeros(len(p))
        return self.sigma * self.norm * np.cos(p @ self.omega.T + self.phase).sum(axis=1)


def _concat_traits(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not parts:
        return {}
    keys = parts[0].keys()          # Species.traits returns the same keys for every kind
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def spawn_population(tank: Tank, species: list[Species],
                     cohorts: list[tuple[int, tuple[float, float], float]],
                     patchiness: PatchinessConfig, dead_fraction: float,
                     rng: np.random.Generator, max_larvae: int = 2_000_000) -> Population:
    """N_c ~ Poisson(density x volume) per cohort; positions from a log-Gaussian Cox process
    lambda(x) = f_z(z) * exp(G(x) - sigma^2/2), with f_z the cohort's preferred depth band."""
    vol_l = tank.volume_m3() * 1000.0
    field_g = PatchField(patchiness.sigma, patchiness.length_m, rng)
    sig = patchiness.sigma
    bound = math.exp(2.5 * sig - 0.5 * sig * sig) if sig > 0 else 1.0
    hw = tank.water_level

    pos_parts, sp_parts, trait_parts, counts = [], [], [], []
    for sp_idx, (dmin, dmax), density in cohorts:
        n = int(rng.poisson(density * vol_l))
        if sum(counts) + n > max_larvae:
            raise ValueError(f"population would exceed max_larvae={max_larvae} "
                             f"({density} /L x {vol_l:.0f} L); lower the density or raise sim.max_larvae")
        counts.append(n)
        if n == 0:
            continue
        dph = rng.uniform(dmin, dmax, n)
        tr = species[sp_idx].traits(dph, rng)
        z_target = hw * (1.0 - tr["depth_preference"])
        z_spread = np.maximum(tr["depth_spread"] * hw, 0.02)
        pos = np.zeros((n, 3))
        pending = np.arange(n)
        for _ in range(400):
            if len(pending) == 0:
                break
            c = tank.sample_uniform(len(pending), rng)
            fz = np.exp(-0.5 * ((c[:, 2] - z_target[pending]) / z_spread[pending]) ** 2)
            fz = 0.03 + 0.97 * fz
            lam = fz * np.exp(field_g(c) - 0.5 * sig * sig) / bound
            ok = rng.random(len(pending)) < np.minimum(lam, 1.0)
            pos[pending[ok]] = c[ok]
            pending = pending[~ok]
        if len(pending):
            pos[pending] = tank.sample_uniform(len(pending), rng)
        tr["z_target"] = z_target
        tr["z_spread"] = z_spread
        pos_parts.append(pos)
        sp_parts.append(np.full(n, sp_idx, dtype=np.int32))
        trait_parts.append(tr)

    n_total = int(sum(counts))
    if n_total == 0:
        return Population(0, np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, np.int32),
                          np.zeros(0, bool), np.zeros(0, np.int64), {}, counts)
    pos = np.concatenate(pos_parts)
    yaw = rng.uniform(0.0, 2.0 * math.pi, n_total)
    pitch = np.clip(rng.normal(0.0, math.radians(15.0), n_total), -1.0, 1.0)
    head = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)], axis=1)
    alive = rng.random(n_total) >= dead_fraction
    return Population(
        n=n_total, pos=pos, head=head, species=np.concatenate(sp_parts), alive=alive,
        seed=rng.integers(0, 2 ** 31 - 1, n_total), traits=_concat_traits(trait_parts),
        cohort_counts=counts,
    )
