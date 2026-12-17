"""Free-surface ripples for cameras looking through the water surface.

eta(x, y, t) = sum_k a_k cos(k_k . x - w_k t + phi_k) + aeration boils
w_k^2 = (g k + (sigma / rho) k^3) tanh(k h)      capillary-gravity dispersion
"""
from __future__ import annotations

import math

import numpy as np

G, SIGMA, RHO = 9.81, 0.073, 1025.0


class SurfaceWaves:
    def __init__(self, tank, seed: int, n_waves: int = 24):
        rng = np.random.default_rng(seed + 17)
        rms = tank.cfg.surface_ripple_mm * 1e-3
        lam = np.exp(rng.uniform(math.log(0.01), math.log(0.15), n_waves))
        k = 2.0 * math.pi / lam
        th = rng.uniform(0.0, 2.0 * math.pi, n_waves)
        self.kx, self.ky = k * np.cos(th), k * np.sin(th)
        self.w = np.sqrt((G * k + SIGMA / RHO * k ** 3) * np.tanh(k * tank.water_level))
        amp = np.sqrt(lam)
        self.a = amp * rms / math.sqrt(0.5 * float(np.sum(amp ** 2))) if rms > 0 else np.zeros(n_waves)
        self.phi = rng.uniform(0.0, 2.0 * math.pi, n_waves)
        stones = np.asarray(tank.cfg.air_stones, dtype=float).reshape(-1, 3)
        self.boils = stones[:, :2]
        self.boil_amp = 3.0 * rms
        self.boil_w = 2.0 * math.pi * rng.uniform(1.5, 3.0, len(self.boils))

    def height(self, x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        eta = np.zeros_like(x)
        for kx, ky, w, a, ph in zip(self.kx, self.ky, self.w, self.a, self.phi):
            eta += a * np.cos(kx * x + ky * y - w * t + ph)
        for (bx, by), bw in zip(self.boils, self.boil_w):
            r2 = (x - bx) ** 2 + (y - by) ** 2
            eta += self.boil_amp * np.exp(-r2 / (2 * 0.04 ** 2)) * (0.6 + 0.4 * math.sin(bw * t))
        return eta
