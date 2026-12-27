"""Push the simulation state into the main scene (viewport and colour-camera renders)."""
from __future__ import annotations

import numpy as np

from ..core import larva_geom as LG
from ..core.species import KIND_SHRIMP
from .util import heading_quats, pose_matrix, roll_quats, set_points, set_vertex_z

STATE_FIELDS = ("pos", "head", "wave_phase", "wave_amp", "bend_kind", "bend_timer", "bend_sign")


class LiveView:
    """Larvae -> instancer points (display cap with priority near the probe), probe transform,
    near-field particles, water-surface ripples, HUD statistics."""

    def __init__(self, builder, sim, display_cap: int = 40000, display_scale: float = 1.0,
                 near_radius: float = 0.15, show_particles: bool = True):
        self.b = builder
        self.sim = sim
        self.display_cap = display_cap
        self.display_scale = display_scale
        self.near_radius = near_radius
        self.show_particles = show_particles
        rng = np.random.default_rng(sim.seed + 5)
        self.prio = rng.random(sim.n).astype(np.float32)
        self.length = sim.pop.traits["length"].astype(np.float32) if sim.n else np.zeros(0, np.float32)
        self.shrimp = sim.pop.traits["kind"] == KIND_SHRIMP if sim.n else np.zeros(0, bool)
        self.roll = sim.pop.traits["roll"].astype(np.float32) if sim.n else np.zeros(0, np.float32)
        self.stats: dict[str, object] = {}

    def _select(self, pos: np.ndarray, pose, cap: int) -> np.ndarray:
        n = len(pos)
        if cap <= 0 or n <= cap:
            return np.arange(n)
        prio = self.prio
        if pose is not None:
            d = pos - pose.origin.astype(np.float32)
            near = np.einsum("ij,ij->i", d, d) < self.near_radius ** 2
            prio = np.where(near, prio - 2.0, prio)
        return np.argpartition(prio, cap)[:cap]

    def push(self, cap: int | None = None, scale: float | None = None, waves: bool = False):
        sim, b = self.sim, self.b
        cap = self.display_cap if cap is None else cap
        scale = self.display_scale if scale is None else scale
        pose = sim.probe_pose()
        in_slab = 0
        shown = 0
        if sim.n:
            st = sim.state(STATE_FIELDS)
            idx = self._select(st["pos"], pose, cap)
            wc, ws = sim.bend_weights(st["bend_kind"][idx], st["bend_timer"][idx], st["bend_sign"][idx])
            pidx = LG.bank_pose_index(st["wave_amp"][idx], st["wave_phase"][idx], wc, ws)
            pidx = np.where(self.shrimp[idx], LG.shrimp_bank_pose_index(st["wave_phase"][idx]), pidx)
            g = b.group_id[idx]
            set_points(b.larva_points.data, st["pos"][idx], {
                "bank_idx": ("INT", g * LG.BANK_POSES + pidx),
                "rot": ("QUATERNION", roll_quats(heading_quats(st["head"][idx]), self.roll[idx])),
                "scale": ("FLOAT", self.length[idx] / b.bank_len[g] * scale),
            })
            shown = len(idx)
            if pose is not None and pose.imaging:
                in_slab = int(sim.in_slab(st["pos"], pose).sum())
        if b.probe_empty is not None and pose is not None:
            b.probe_empty.matrix_world = pose_matrix(pose.origin, pose.yaw)
        self._push_particles(pose, scale)
        if waves:
            self.update_waves()
        self.stats = dict(t=sim.t, larvae=sim.n, shown=shown, in_slab=in_slab, **sim.counters_dict())
        if pose is not None:
            self.stats.update(phase=pose.kind, position=pose.position + 1, pass_index=pose.pass_index + 1,
                              depth=sim.tank.water_level - float(pose.origin[2]),
                              protocol_t=sim.protocol_time)

    def _push_particles(self, pose, scale: float):
        sim, b = self.sim, self.b
        ps = sim.particles_state()
        P = ps["pos"]
        keep = np.zeros(len(P), bool)
        if self.show_particles and len(P) and pose is not None:
            keep = P[:, 2] < sim.tank.water_level
        k = np.flatnonzero(keep)
        set_points(b.particle_points.data, P[k], {
            "bank_idx": ("INT", ps["kind"][k]),
            "rot": ("QUATERNION", ps["rot"][k]),
            "scale": ("FLOAT", ps["size"][k] * scale),
        })

    def update_waves(self, t: float | None = None):
        b, sim = self.b, self.sim
        t = sim.t if t is None else t
        xy = b.water_top_xy
        z = sim.tank.water_level + sim.waves.height(xy[:, 0], xy[:, 1], t)
        set_vertex_z(b.water.data, b.water_top, z.astype(np.float32))

    def flatten_waves(self):
        b, sim = self.b, self.sim
        set_vertex_z(b.water.data, b.water_top, np.full(len(b.water_top), sim.tank.water_level, np.float32))
