"""Simulation driver: owns the Warp state, the probe kinematics and the near-field particles.

Fixed time step (default 5 ms): the trajectory depends only on the seed and the
simulated time, not on how fast the viewport or the renderer consumes it.
"""
from __future__ import annotations

import math

import numpy as np

from .config import Scenario
from .population import spawn_population
from .rig import CameraRig, ChamberRig, ProbePose, make_rig
from .species import KIND_SHRIMP, Species
from .tank import Tank
from .waves import SurfaceWaves

BEHAVIOUR_DEFAULTS = dict(
    wall_gain=3.0, wall_range_bl=1.5, surface_gain=1.0, probe_gain=3.0, depth_gain=0.6,
    neigh_rep_gain=1.5, school_gain=1.0, r_rep_bl=0.8, r_ori_bl=3.0, r_att_bl=6.0,
    desire_gain=0.8, steer_rate=2.0, rot_diffusion=0.15, max_pitch_deg=45.0,
    amp_coast=0.12, amp_tau=0.04, f_max=60.0, c_duration=0.06, s_duration=0.15,
)

PARTICLE_KINDS = ("rotifer", "artemia", "debris", "bubble")
RHO_W, MU_W, G = 1025.0, 1.08e-3, 9.81   # seawater ~20 C


def _terminal_velocity(d: np.ndarray, delta_rho: float) -> np.ndarray:
    """Settling/rise speed of spheres (Schiller-Naumann drag), m/s, positive along buoyancy."""
    w = abs(delta_rho) * G * d * d / (18.0 * MU_W)
    for _ in range(40):
        re = np.maximum(RHO_W * w * d / MU_W, 1e-9)
        cd = 24.0 / re * (1.0 + 0.15 * re ** 0.687)
        w = np.sqrt(4.0 * G * d * abs(delta_rho) / (3.0 * cd * RHO_W))
    return w


def _random_quaternions(n: int, rng: np.random.Generator) -> np.ndarray:
    q = rng.standard_normal((n, 4))
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def pick_device(wp, want: str) -> str:
    if want in ("auto", "cuda"):
        if wp.is_cuda_available():
            return "cuda:0"
        if want == "cuda":
            raise RuntimeError("sim.device = cuda but no CUDA device is available")
        return "cpu"
    return want


class Simulation:
    def __init__(self, scenario: Scenario, device: str | None = None, behaviour: dict | None = None):
        import warp as wp
        from . import kernels as K
        wp.config.quiet = True
        wp.init()
        self.wp, self.K = wp, K
        self.sc = scenario
        rc = scenario.run
        self.device = pick_device(wp, device or rc.sim.device)
        self.dt = rc.sim.dt
        self.seed = rc.seed
        self.rng = np.random.default_rng(rc.seed)
        self.tank = Tank(scenario.tank)
        self.species_names = list(scenario.species)
        self.species = [Species(scenario.species[n]) for n in self.species_names]
        self.beh = dict(BEHAVIOUR_DEFAULTS, **(behaviour or {}))

        cohorts = [(self.species_names.index(c.species), c.dph, c.density_per_l) for c in rc.cohorts]
        self.pop = spawn_population(self.tank, self.species, cohorts, rc.patchiness,
                                    rc.dead_fraction, self.rng, rc.sim.max_larvae)
        self.n = self.pop.n

        probe = scenario.probe
        self.probe_name = probe[0] if probe else None
        self.probe = make_rig(probe[1], self.tank) if probe else None      # dip probe or fixed chamber
        self.cameras = {name: CameraRig(cfg, self.tank) for name, cfg in scenario.cameras.items()}
        self.waves = SurfaceWaves(self.tank, rc.seed)

        self.t = 0.0
        self.step_count = 0
        self.protocol_t0: float | None = None
        self.manual: tuple[int, float] | None = None
        self._origin_prev = None

        self._init_warp_params()
        self._init_larvae()
        self._init_particles()

    # ------------------------------------------------------------------ setup
    def _init_warp_params(self):
        wp, K, tc = self.wp, self.K, self.sc.tank
        tp = K.TankParams()
        tp.shape = self.tank.shape
        tp.radius = self.tank.R
        tp.half_x = self.tank.hx
        tp.half_y = self.tank.hy
        tp.cone_h = self.tank.cone_h
        tp.drain_r = self.tank.drain_r
        tp.water_level = self.tank.water_level
        tp.screen_r = self.tank.screen_r
        tp.screen_h = self.tank.screen_h
        self.tank_params = tp

        fp = K.FlowParams()
        fp.circulation = tc.circulation
        fp.turbulence = tc.turbulence
        fp.turb_length = tc.turbulence_length
        fp.turb_time = tc.turbulence_time
        fp.turb_seed = int(self.seed % 100003)
        fp.plume_w = tc.plume_velocity
        fp.plume_b0 = tc.plume_radius
        fp.plume_alpha = tc.plume_spread
        fp.light = wp.vec3(*tc.light_position)
        self.flow_params = fp
        stones = np.asarray(tc.air_stones, dtype=np.float32).reshape(-1, 3)
        self.stones = wp.array(stones, dtype=wp.vec3, device=self.device)

        bp = K.BehaviourParams()
        for k, v in self.beh.items():
            if k == "max_pitch_deg":
                bp.max_pitch = math.radians(v)
            else:
                setattr(bp, k, float(v))
        self.beh_params = bp

        self.probe_params = K.ProbeParams()
        self.probe_params.active = 0
        self._set_probe_params(self._pose_at(0.0))

    def _init_larvae(self):
        wp, tr, n = self.wp, self.pop.traits, self.n
        dev = self.device
        if n == 0:
            self.params = None
            return
        cv = tr["bout_interval_cv"]
        sig = np.sqrt(np.log1p(cv * cv))
        mu = np.log(tr["bout_interval"]) - 0.5 * sig * sig
        dead = ~self.pop.alive
        dead_sink = np.array([s.cfg.dead_sink_mm_s * 1e-3 for s in self.species])[self.pop.species]
        buoy = np.where(dead, -dead_sink, tr["buoyancy"])
        cols = {
            self.K.P_LENGTH: tr["length"], self.K.P_ALIVE: self.pop.alive.astype(float),
            self.K.P_VBOUT: tr["v_bout"], self.K.P_BOUTDUR: tr["bout_duration"],
            self.K.P_BIMU: mu, self.K.P_BISIG: sig, self.K.P_COAST: tr["coast_tau"],
            self.K.P_TURN: tr["turn_sigma"], self.K.P_STRIDE: tr["stride"],
            self.K.P_VESC: tr["v_escape"], self.K.P_BUOY: buoy,
            self.K.P_ZTARGET: tr["z_target"], self.K.P_ZSPREAD: tr["z_spread"],
            self.K.P_PHOTO: tr["phototaxis"], self.K.P_RHEO: tr["rheotaxis"],
            self.K.P_SCHOOL: tr["schooling"], self.K.P_STARTLE_TH: tr["startle_threshold"],
            self.K.P_STARTLE_RATE: tr["startle_rate"], self.K.P_STRIKE: tr["strike_rate"],
        }
        P = np.zeros((n, self.K.N_PARAMS), dtype=np.float32)
        for c, v in cols.items():
            P[:, int(c)] = v
        shrimp = tr["kind"] == KIND_SHRIMP
        self.has_shrimp, self.has_fish = bool(shrimp.any()), not bool(shrimp.all())
        for k in np.unique(self.pop.species[shrimp]):
            sel, s = self.pop.species == k, self.species[k].cfg.swim
            P[sel, int(self.K.P_SHRIMP)] = 1.0
            for c, v in ((self.K.S_SPEED, tr["swim_speed"][sel]), (self.K.S_LIMB_RATE, tr["limb_rate"][sel]),
                         (self.K.S_ACTIVE_DRIFT, s.active_to_drift), (self.K.S_DRIFT_ACTIVE, s.drift_to_active),
                         (self.K.S_ACTIVE_BURST, s.active_to_burst), (self.K.S_BURST_ACTIVE, s.burst_to_active),
                         (self.K.S_DRIFT_FACTOR, s.drift_speed_factor), (self.K.S_BURST_FACTOR, s.burst_speed_factor),
                         (self.K.S_NOISE, s.directional_noise), (self.K.P_PHOTO, s.phototaxis)):
                P[sel, int(c)] = v
        self.params = wp.array(P, dtype=float, device=dev)

        f32 = lambda a: wp.array(np.asarray(a, dtype=np.float32), dtype=float, device=dev)  # noqa: E731
        self.pos = [wp.array(self.pop.pos.astype(np.float32), dtype=wp.vec3, device=dev),
                    wp.zeros(n, dtype=wp.vec3, device=dev)]
        self.head = [wp.array(self.pop.head.astype(np.float32), dtype=wp.vec3, device=dev),
                     wp.zeros(n, dtype=wp.vec3, device=dev)]
        self.cur = 0
        rng = self.rng
        self.speed = f32(np.zeros(n))
        self.v_target = f32(tr["v_bout"])
        self.bout_timer = f32(rng.random(n) * tr["bout_interval"])
        self.thrust_timer = f32(np.zeros(n))
        self.wave_phase = f32(rng.uniform(0, 2 * math.pi, n))
        self.wave_amp = f32(np.full(n, self.beh["amp_coast"]))
        self.bend_kind = wp.zeros(n, dtype=int, device=dev)
        self.swim_state = wp.zeros(n, dtype=int, device=dev)       # shrimp: active / drift / burst
        self.bend_timer = f32(np.zeros(n))
        self.bend_sign = f32(np.ones(n))
        self.refractory = f32(np.zeros(n))
        self.counters = wp.zeros(4, dtype=int, device=dev)
        zone = self.beh["r_att_bl"] if np.any(tr["schooling"] > 0) else self.beh["r_rep_bl"]
        self.query_radius = float(zone * tr["length"].max())   # hash-grid cell = largest search radius
        self.grid = wp.HashGrid(128, 128, 128, device=dev)

    def _init_particles(self):
        wp = self.wp
        self.n_particles = 0
        if self.probe is None:
            return
        cfg = self.sc.run.particles
        pr = self.probe
        rng = self.rng
        half = np.array([0.5 * pr.gap - 0.0005, 0.5 * pr.win_w + 0.012, 0.5 * pr.win_h + 0.025])
        if isinstance(pr, ChamberRig):          # closed at the sides
            half = np.array([0.5 * pr.gap - 0.0005, 0.5 * pr.win_w, 0.5 * pr.win_h + 0.005])
        self.particle_half = half
        vol_ml = 8.0 * half.prod() * 1e6
        kind, size, swim, vert, diff = [], [], [], [], []
        for k, dens in enumerate((cfg.rotifer_per_ml, cfg.artemia_per_ml, cfg.debris_per_ml, cfg.bubble_per_ml)):
            m = int(rng.poisson(dens * vol_ml))
            if m == 0:
                continue
            if k == 0:      # rotifer (Brachionus): ~230 um, ~0.8 mm/s
                s = np.clip(rng.normal(230e-6, 30e-6, m), 150e-6, 320e-6)
                sw, vv, dd = 0.8e-3 * rng.uniform(0.6, 1.4, m), np.zeros(m), np.full(m, 1.0)
            elif k == 1:    # Artemia nauplius: ~480 um, ~2.5 mm/s, jerky
                s = np.clip(rng.normal(480e-6, 50e-6, m), 350e-6, 650e-6)
                sw, vv, dd = 2.5e-3 * rng.uniform(0.6, 1.4, m), np.zeros(m), np.full(m, 2.5)
            elif k == 2:    # debris: lognormal size, slowly sinking
                s = np.clip(rng.lognormal(np.log(120e-6), 0.5, m), 40e-6, 400e-6)
                sw, vv, dd = np.zeros(m), -_terminal_velocity(0.6 * s, 60.0), np.zeros(m)
            else:           # bubbles from fine diffusers
                s = np.clip(rng.lognormal(np.log(0.35e-3), 0.45, m), 0.06e-3, 2.0e-3)
                sw, vv, dd = np.zeros(m), _terminal_velocity(s, RHO_W), np.zeros(m)
            kind.append(np.full(m, k, np.int32))
            size += [s]
            swim += [sw]
            vert += [vv]
            diff += [dd]
        if not kind:
            return
        self.p_kind = np.concatenate(kind)
        self.p_size = np.concatenate(size).astype(np.float32)
        self.p_rot = _random_quaternions(len(self.p_kind), rng)
        m = len(self.p_kind)
        q = (rng.random((m, 3)) * 2.0 - 1.0) * half
        pose = self._pose_at(self.t)
        p0 = pose.to_world(q)
        d0 = rng.standard_normal((m, 3))
        d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        dev = self.device
        self.ppos = wp.array(p0.astype(np.float32), dtype=wp.vec3, device=dev)
        self.pdir = wp.array(d0.astype(np.float32), dtype=wp.vec3, device=dev)
        self.pswim = wp.array(np.concatenate(swim).astype(np.float32), dtype=float, device=dev)
        self.pvert = wp.array(np.concatenate(vert).astype(np.float32), dtype=float, device=dev)
        self.pdiff = wp.array(np.concatenate(diff).astype(np.float32), dtype=float, device=dev)
        self.n_particles = m

    # ------------------------------------------------------------------ probe
    def _pose_at(self, t: float) -> ProbePose | None:
        if self.probe is None:
            return None
        if self.manual is not None:
            return self.probe.manual_pose(*self.manual)
        if self.protocol_t0 is not None and self.probe.segments:
            return self.probe.pose(t - self.protocol_t0)
        return self.probe.park_pose()

    def _set_probe_params(self, pose: ProbePose | None):
        wp, pp = self.wp, self.probe_params
        if pose is None:
            pp.active = 0
            return
        pr = self.probe
        A = pose.axes
        origin = pose.origin.astype(np.float32)
        prev = origin if self._origin_prev is None else self._origin_prev
        pp.active = 1
        pp.origin = wp.vec3(*origin)
        pp.origin_prev = wp.vec3(*prev)
        pp.ax, pp.ay, pp.az = wp.vec3(*A[:, 0]), wp.vec3(*A[:, 1]), wp.vec3(*A[:, 2])
        pp.vel = wp.vec3(*pose.velocity.astype(np.float32))
        pp.gap, pp.win_w, pp.win_h = pr.gap, pr.win_w, pr.win_h
        if isinstance(pr, ChamberRig):
            pp.chamber, pp.wall, pp.through_flow = 1, pr.wall, pr.cfg.through_flow_mm_s * 1e-3
        else:
            pp.prong_t, pp.prong_d, pp.prong_h = pr.prong_t, pr.prong_d, pr.prong_h
            pp.prong_bottom, pp.cap_w, pp.cap_h = pr.prong_bottom, pr.cap_w, pr.cap_h
            pp.dipole_a = pr.cfg.dipole_radius
        pp.water_level = self.tank.water_level
        self._origin_prev = origin

    def probe_pose(self) -> ProbePose | None:
        return self._pose_at(self.t)

    def start_protocol(self):
        self.manual = None
        self.protocol_t0 = self.t
        if self.n:
            self.counters.zero_()

    @property
    def protocol_time(self) -> float:
        return 0.0 if self.protocol_t0 is None else self.t - self.protocol_t0

    @property
    def protocol_done(self) -> bool:
        if self.probe is None or self.protocol_t0 is None or not self.probe.segments:
            return False
        return (not self.probe.cfg.protocol.loop) and self.protocol_time >= self.probe.duration

    def set_manual_probe(self, position: int, depth: float):
        self.manual = (position, depth)

    # ------------------------------------------------------------------ stepping
    def step(self):
        wp, K = self.wp, self.K
        self._set_probe_params(self._pose_at(self.t))
        seed = int((self.seed * 1_000_003 + self.step_count * 7_919) % 2_147_483_647)
        if self.n:
            src, dst = self.cur, 1 - self.cur
            if self.has_fish:
                self.grid.build(points=self.pos[src], radius=self.query_radius)
                wp.launch(K.larvae_step, dim=self.n, device=self.device, inputs=[
                    self.pos[src], self.head[src], self.pos[dst], self.head[dst],
                    self.speed, self.v_target, self.bout_timer, self.thrust_timer,
                    self.wave_phase, self.wave_amp, self.bend_kind, self.bend_timer, self.bend_sign,
                    self.refractory, self.params, self.grid.id, self.query_radius,
                    self.tank_params, self.flow_params, self.probe_params, self.beh_params,
                    self.stones, float(self.t), float(self.dt), seed, self.counters])
            if self.has_shrimp:
                wp.launch(K.shrimp_step, dim=self.n, device=self.device, inputs=[
                    self.pos[src], self.head[src], self.pos[dst], self.head[dst],
                    self.speed, self.wave_phase, self.swim_state, self.params,
                    self.tank_params, self.flow_params, self.probe_params, self.stones,
                    float(self.t), float(self.dt), seed, self.counters])
            self.cur = dst
        if self.n_particles:
            wp.launch(K.particles_step, dim=self.n_particles, device=self.device, inputs=[
                self.ppos, self.pdir, self.pswim, self.pvert, self.pdiff,
                self.tank_params, self.flow_params, self.probe_params, self.stones,
                float(self.t), float(self.dt), seed + 1, wp.vec3(*self.particle_half)])
        self.t += self.dt
        self.step_count += 1

    def advance(self, seconds: float):
        for _ in range(max(int(round(seconds / self.dt)), 0)):
            self.step()

    def advance_to(self, t: float):
        while self.t < t - 0.5 * self.dt:
            self.step()

    def warmup(self, seconds: float):
        """Let behaviour and the spatial distribution settle (probe parked out of the water)."""
        saved = self.manual
        self.manual = None
        self.advance(seconds)
        self.manual = saved
        if self.n:
            self.counters.zero_()

    # ------------------------------------------------------------------ outputs
    def state(self, fields=("pos", "head", "speed", "wave_phase", "wave_amp",
                            "bend_kind", "bend_timer", "bend_sign")) -> dict[str, np.ndarray]:
        if self.n == 0:
            return {f: np.zeros((0, 3) if f in ("pos", "head") else 0) for f in fields}
        self.wp.synchronize_device(self.device)
        out = {}
        for f in fields:
            if f == "pos":
                out[f] = self.pos[self.cur].numpy()
            elif f == "head":
                out[f] = self.head[self.cur].numpy()
            else:
                out[f] = getattr(self, f).numpy()
        return out

    def bend_weights(self, kind, timer, sign) -> tuple[np.ndarray, np.ndarray]:
        wc = np.where(kind == 1, np.sin(np.pi * np.clip(timer / self.beh["c_duration"], 0, 1)), 0.0) * sign
        ws = np.where(kind == 2, np.sin(np.pi * np.clip(timer / self.beh["s_duration"], 0, 1)), 0.0) * sign
        return wc, ws

    def particles_state(self) -> dict[str, np.ndarray]:
        if not self.n_particles:
            return {"pos": np.zeros((0, 3)), "kind": np.zeros(0, np.int32), "size": np.zeros(0),
                    "rot": np.zeros((0, 4))}
        return {"pos": self.ppos.numpy(), "kind": self.p_kind, "size": self.p_size, "rot": self.p_rot}

    def counters_dict(self) -> dict[str, int]:
        if not self.n:
            return {"crossings": 0, "startles": 0}
        c = self.counters.numpy()
        return {"crossings": int(c[0]), "startles": int(c[1])}

    def in_slab(self, pos: np.ndarray, pose: ProbePose | None = None) -> np.ndarray:
        """Boolean mask of larvae whose centre is inside the imaged slab."""
        pose = pose or self.probe_pose()
        if pose is None or len(pos) == 0:
            return np.zeros(len(pos), bool)
        q = pose.to_probe(pos)
        pr = self.probe
        return ((np.abs(q[:, 0]) <= 0.5 * pr.gap) & (np.abs(q[:, 1]) <= 0.5 * pr.win_w)
                & (np.abs(q[:, 2]) <= 0.5 * pr.win_h))

    def describe(self) -> str:
        tc = self.sc.tank
        lines = [f"tank '{tc.name}': {self.tank.volume_m3() * 1000:.0f} L, water level {tc.water_level:.2f} m",
                 f"larvae: {self.n} ({', '.join(f'{c.species} {c.dph[0]:g}-{c.dph[1]:g} DPH @ {c.density_per_l:g}/L' for c in self.sc.run.cohorts)})",
                 f"device: {self.device}, dt = {self.dt * 1000:.1f} ms"]
        if self.probe is not None:
            lines.append(f"{self.probe.folder} '{self.probe_name}': particles in window box: {self.n_particles}")
            lines.append(self.probe.summary())
        return "\n".join(lines)
