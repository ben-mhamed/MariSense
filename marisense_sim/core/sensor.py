"""Camera sensor model: linear radiance -> digital numbers.

e   = Poisson(eta * Phi) + N(0, sigma_read^2)      electrons
DN  = clip(round(OETF(e / full_well) * (2^bits - 1)))
Phi is set so that `reference` (e.g. the unobstructed backlight) lands at
`background_level` of full scale, times PRNU, vignetting and a per-frame gain jitter.
"""
from __future__ import annotations

import numpy as np

from .config import SensorConfig


def srgb_oetf(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


class SensorModel:
    def __init__(self, cfg: SensorConfig, shape: tuple[int, int], seed: int):
        self.cfg = cfg
        self.encoding = cfg.encoding
        rng = np.random.default_rng(seed + 991)
        h, w = shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - 0.5 * (w - 1)) / (0.5 * w)) ** 2 + ((yy - 0.5 * (h - 1)) / (0.5 * h)) ** 2
        vig = 1.0 - cfg.vignetting * r2 / 2.0
        prnu = 1.0 + cfg.prnu * rng.standard_normal((h, w)).astype(np.float32)
        self.gain_map = (vig * prnu).astype(np.float32)

    def __call__(self, linear: np.ndarray, reference: float, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        x = linear.astype(np.float32) / max(reference, 1e-12) * c.background_level
        gm = self.gain_map if linear.ndim == 2 else self.gain_map[..., None]
        x = x * gm * (1.0 + c.gain_jitter * rng.standard_normal())
        e = np.clip(x, 0.0, None) * c.full_well_e
        e = rng.poisson(e).astype(np.float32) + rng.normal(0.0, c.read_noise_e, e.shape).astype(np.float32)
        v = e / c.full_well_e
        if self.encoding == "srgb":
            v = srgb_oetf(v)
        full = 2 ** c.bit_depth - 1
        dn = np.clip(np.round(v * full), 0, full)
        if c.bit_depth <= 8:
            return dn.astype(np.uint8)
        return dn.astype(np.uint16) << np.uint16(16 - c.bit_depth)
