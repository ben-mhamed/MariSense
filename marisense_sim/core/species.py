"""Species profiles: DPH-indexed tables -> per-larva traits (vectorised)."""
from __future__ import annotations

import math

import numpy as np

from .config import SPECIES_TABLES, SpeciesConfig
from .larva_geom import shrimp_mesh_id

KIND_LARVA = 0
KIND_ROD = 1
KIND_SHRIMP = 2
KINDS = {"larva": KIND_LARVA, "rod": KIND_ROD, "shrimp": KIND_SHRIMP}


def _passive_traits(n: int) -> dict[str, np.ndarray]:
    """Fish traits of a body without fish anatomy or behaviour."""
    zeros = np.zeros(n)
    return dict(
        body_depth=zeros, eye_diameter=zeros, yolk_length=zeros, yolk_depth=zeros,
        oil_diameter=zeros, fin_fold=zeros, pigment_spots=zeros.astype(np.int32),
        eye_pigmented=np.zeros(n, bool), mouth_open=np.zeros(n, bool),
        swim_bladder=np.zeros(n, bool), flexion=zeros, schooling=zeros,
        v_bout=zeros, bout_duration=np.full(n, 0.1), bout_interval=np.full(n, 1e6),
        bout_interval_cv=np.full(n, 0.5), coast_tau=np.full(n, 0.1),
        turn_sigma=zeros, stride=np.full(n, 0.5), tail_amplitude=zeros,
        v_escape=zeros, buoyancy=zeros,
        depth_preference=np.full(n, 0.5), depth_spread=np.full(n, 10.0),
        phototaxis=zeros, rheotaxis=zeros, startle_threshold=np.full(n, 1e9),
        startle_rate=zeros, strike_rate=zeros, rod_diameter=zeros,
    )


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class Species:
    def __init__(self, cfg: SpeciesConfig):
        self.cfg = cfg
        self.name = cfg.name
        self.kind = KINDS[cfg.kind]
        self.mesh_id = shrimp_mesh_id(cfg.mesh) if self.kind == KIND_SHRIMP else 0
        self._dph = np.asarray(cfg.dph, dtype=np.float64)
        self._tables = {"length_mm": np.asarray(cfg.length_mm, dtype=np.float64)}
        for name in SPECIES_TABLES:
            tab = getattr(cfg, name)
            self._tables[name] = (np.zeros_like(self._dph) if tab is None
                                  else np.asarray(tab, dtype=np.float64))

    def table(self, name: str, dph) -> np.ndarray:
        """Piecewise-linear interpolation of a table at `dph` (clamped at the ends)."""
        return np.interp(np.asarray(dph, dtype=np.float64), self._dph, self._tables[name])

    def mean_length(self, dph) -> np.ndarray:
        return self.table("length_mm", dph) * 1e-3

    def traits(self, dph: np.ndarray, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Per-larva traits for larvae of age `dph`. rng=None gives the population mean (no noise)."""
        c = self.cfg
        dph = np.asarray(dph, dtype=np.float64)
        n = dph.shape[0]
        T = lambda name: self.table(name, dph)  # noqa: E731
        if rng is None:
            z = np.zeros(n)
            u = np.full(n, 0.5)
        else:
            z = rng.standard_normal(n)
            u = rng.random(n)
        sig = math.sqrt(math.log(1.0 + c.length_cv ** 2))
        length = self.mean_length(dph) * np.exp(sig * z - 0.5 * sig * sig)

        out: dict[str, np.ndarray] = {"dph": dph, "length": length,
                                      "kind": np.full(n, self.kind, dtype=np.int32),
                                      "mesh_id": np.full(n, self.mesh_id, dtype=np.int32),
                                      "swim_speed": np.zeros(n), "limb_rate": np.zeros(n), "roll": np.zeros(n)}
        if self.kind == KIND_ROD:
            out.update(_passive_traits(n), buoyancy=np.full(n, -c.rod_sink_mm_s * 1e-3),
                       rod_diameter=np.full(n, c.rod_diameter_mm * 1e-3))
            return out
        if self.kind == KIND_SHRIMP:
            s = c.swim
            speed, rate, roll = np.full(n, s.speed_mm_s), np.ones(n), np.zeros(n)
            if rng is not None:
                speed = np.clip(rng.normal(s.speed_mm_s, s.speed_std_mm_s, n), *s.speed_range_mm_s)
                rate = np.clip(rng.normal(1.0, s.limb_cycle_cv, n), 0.5, 1.5)
                roll = rng.uniform(-math.pi, math.pi, n)
            out.update(_passive_traits(n), swim_speed=speed * 1e-3, limb_rate=rate / s.limb_cycle_s, roll=roll,
                       buoyancy=np.full(n, s.vertical_drift_mm_s * 1e-3))
            return out

        sb_window = _smoothstep(c.swim_bladder_dph[0], c.swim_bladder_dph[1], dph)
        out.update(
            body_depth=T("body_depth"),
            eye_diameter=T("eye_diameter"),
            yolk_length=np.maximum(T("yolk_length"), 0.0),
            yolk_depth=np.maximum(T("yolk_depth"), 0.0),
            oil_diameter=np.maximum(T("oil_diameter_mm"), 0.0) * 1e-3,
            fin_fold=T("fin_fold"),
            pigment_spots=np.round(T("pigment_spots")).astype(np.int32),
            eye_pigmented=dph >= c.eye_pigmentation_dph,
            mouth_open=dph >= c.mouth_opening_dph,
            # inflation happens across the window; a fraction of fish never inflate
            swim_bladder=(u < sb_window * c.swim_bladder_success),
            flexion=_smoothstep(c.flexion_dph[0], c.flexion_dph[1], dph),
            schooling=_smoothstep(c.schooling_dph - 5.0, c.schooling_dph + 5.0, dph),
            v_bout=T("bout_speed_bl") * length,
            bout_duration=np.maximum(T("bout_duration_s"), 0.02),
            bout_interval=np.maximum(T("bout_interval_s"), 0.05),
            bout_interval_cv=np.full(n, c.bout_interval_cv),
            coast_tau=np.maximum(T("coast_tau_s"), 0.01),
            turn_sigma=np.radians(T("turn_sigma_deg")),
            stride=np.maximum(T("stride"), 0.05),
            tail_amplitude=np.radians(T("tail_amplitude_deg")),
            v_escape=T("escape_speed_bl") * length,
            buoyancy=T("buoyancy_mm_s") * 1e-3,
            depth_preference=np.clip(T("depth_preference"), 0.0, 1.0),
            depth_spread=np.maximum(T("depth_spread"), 0.02),
            phototaxis=T("phototaxis"),
            rheotaxis=T("rheotaxis"),
            startle_threshold=np.maximum(T("startle_threshold"), 1e-3),
            startle_rate=np.full(n, c.startle_rate),
            strike_rate=np.where(dph >= c.mouth_opening_dph, T("strike_rate"), 0.0),
            rod_diameter=np.zeros(n),
        )
        return out
