"""Sensor rigs: the Diapason dip-probe (kinematics + geometry), the fixed chamber and perspective cameras.

Probe frame, also used for the chamber (right-handed, metres), origin at the centre of the imaged window:
    x = optical axis, from the camera side (x < 0) to the light side (x > 0)
    y = window width
    z = up
The sampled slab is |x| <= gap/2, |y| <= window_w/2, |z| <= window_h/2.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

import numpy as np

from .config import CameraRigConfig, ChamberRigConfig, ConfigError, ProbeRigConfig, ShadowRigConfig
from .tank import Tank

IMAGING_KINDS = ("descent", "ascent", "pause")


@dataclass
class ProbePose:
    origin: np.ndarray          # window centre, world (3,)
    yaw: float                  # optical-axis azimuth, rad
    velocity: np.ndarray        # world (3,)
    kind: str = "park"
    position: int = 0           # 0-based sampling position
    pass_index: int = -1        # 0-based pass counter (-1 outside passes)
    imaging: bool = False

    @property
    def axes(self) -> np.ndarray:
        """3x3 matrix whose columns are the probe x, y, z axes in world coordinates."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def to_probe(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) - self.origin) @ self.axes

    def to_world(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q) @ self.axes.T + self.origin


@dataclass
class Segment:
    kind: str
    t0: float
    t1: float
    z0: float
    z1: float
    angle0: float      # arm angle (or position blend 0..1 when positions are explicit)
    angle1: float
    position0: int
    position1: int
    pass_index: int = -1


def _trapezoid(distance: float, vmax: float, accel: float) -> float:
    """Duration of a rest-to-rest move with a trapezoidal velocity profile."""
    d = abs(distance)
    if d <= vmax * vmax / accel:
        return 2.0 * math.sqrt(d / accel)
    return d / vmax + vmax / accel


def _trapezoid_s(tau: float, T: float, vmax: float, accel: float, distance: float) -> tuple[float, float]:
    """Fraction travelled and speed (signed, m/s) at time tau of a trapezoidal move."""
    d = abs(distance)
    if d < 1e-12 or T <= 0:
        return 1.0, 0.0
    sgn = 1.0 if distance >= 0 else -1.0
    tau = min(max(tau, 0.0), T)
    if d <= vmax * vmax / accel:            # triangular profile
        th = T / 2.0
        if tau <= th:
            s, v = 0.5 * accel * tau * tau, accel * tau
        else:
            r = T - tau
            s, v = d - 0.5 * accel * r * r, accel * r
    else:
        ta = vmax / accel
        if tau <= ta:
            s, v = 0.5 * accel * tau * tau, accel * tau
        elif tau <= T - ta:
            s, v = 0.5 * vmax * ta + vmax * (tau - ta), vmax
        else:
            r = T - tau
            s, v = d - 0.5 * accel * r * r, accel * r
    return s / d, sgn * v


class ProbeRig:
    """Diapason geometry, sampling positions and the measuring cycle."""

    folder = "probe"          # output folder of its images

    def __init__(self, cfg: ProbeRigConfig, tank: Tank):
        self.cfg = cfg
        self.tank = tank
        self.gap = cfg.gap
        self.win_w, self.win_h = cfg.window
        self.prong_t, self.prong_d, self.prong_h = cfg.prong
        self.cap_w, self.cap_d, self.cap_h = cfg.cap
        self.prong_bottom = -cfg.window_center_height     # z of the prong bottoms, probe frame
        self.warnings: list[str] = []
        self._setup_positions()
        p = cfg.protocol
        hw = tank.water_level
        self.z_park = hw + p.park_height
        self.z_top = hw - p.top_depth
        self.z_bottom = []
        for k, xy in enumerate(self.positions):
            zb = float(tank.floor_z(xy[0], xy[1])) + p.bottom_clearance + cfg.window_center_height
            if zb > self.z_top - 0.02:
                raise ConfigError(f"probe position {k + 1}: tank too shallow for the probe "
                                  f"(bottom stop {zb:.3f} m above top stop {self.z_top:.3f} m)")
            self.z_bottom.append(zb)
        self.segments = self._build_segments() if p.enabled else []
        self._t0s = [s.t0 for s in self.segments]
        self.duration = self.segments[-1].t1 if self.segments else 0.0

    # ------------------------------------------------------------------ positions
    def _setup_positions(self):
        m = self.cfg.mount
        clearance = 0.5 * math.hypot(self.cap_w, self.cap_d) + 0.03
        self.pivot = None
        if m.positions:
            self.positions = [np.array(p, dtype=float) for p in m.positions]
            self.arm_angles = None
            self.yaws = [math.radians(m.head_yaw_offset_deg)] * len(self.positions)
        else:
            phi = math.radians(m.rim_angle_deg)
            if self.tank.is_round:
                pivot = self.tank.R * np.array([math.cos(phi), math.sin(phi)])
                inward = -np.array([math.cos(phi), math.sin(phi)])
            else:
                # clamp on the side whose outward normal is closest to the rim angle
                sides = [(np.array([1.0, 0.0]), self.tank.hx), (np.array([-1.0, 0.0]), self.tank.hx),
                         (np.array([0.0, 1.0]), self.tank.hy), (np.array([0.0, -1.0]), self.tank.hy)]
                d = np.array([math.cos(phi), math.sin(phi)])
                nrm, half = max(sides, key=lambda s: float(np.dot(s[0], d)))
                pivot, inward = nrm * half, -nrm
            self.pivot = pivot
            base = math.atan2(inward[1], inward[0])
            self.arm_angles = [base + math.radians(a) for a in m.arm_angles_deg]
            self.arm_lengths = []
            self.positions = []
            for k, ang in enumerate(self.arm_angles):
                direction = np.array([math.cos(ang), math.sin(ang)])
                L = m.arm_length
                while L > 0.05 and not self._xy_ok(pivot + L * direction, clearance):
                    L -= 0.01
                if L < m.arm_length:
                    self.warnings.append(f"probe position {k + 1}: arm shortened to {L:.2f} m to fit the tank")
                self.arm_lengths.append(L)
                self.positions.append(pivot + L * direction)
            self.yaws = [a + math.radians(m.head_yaw_offset_deg) for a in self.arm_angles]
        for k, xy in enumerate(self.positions):
            if not self._xy_ok(xy, clearance):
                raise ConfigError(f"probe position {k + 1} {tuple(np.round(xy, 3))} is too close to the tank wall")

    def _xy_ok(self, xy, clearance) -> bool:
        p = np.array([[xy[0], xy[1], self.tank.water_level * 0.5]])
        d, _ = self.tank.boundary(p)
        if self.tank.is_round:
            return math.hypot(xy[0], xy[1]) < self.tank.R - clearance
        return bool(d[0] > clearance)

    def _xy_yaw(self, a: float, k0: int, k1: int) -> tuple[np.ndarray, float]:
        """xy and yaw along a swing; `a` is an arm angle (arm mount) or a 0..1 blend."""
        if self.arm_angles is None:
            w = a
            xy = (1 - w) * self.positions[k0] + w * self.positions[k1]
            return xy, self.yaws[k0]
        if k0 == k1:
            return self.positions[k0], self.yaws[k0]
        a0, a1 = self.arm_angles[k0], self.arm_angles[k1]
        w = 0.0 if abs(a1 - a0) < 1e-12 else (a - a0) / (a1 - a0)
        L = (1 - w) * self.arm_lengths[k0] + w * self.arm_lengths[k1]
        xy = self.pivot + L * np.array([math.cos(a), math.sin(a)])
        yaw = a + math.radians(self.cfg.mount.head_yaw_offset_deg)
        return xy, yaw

    # ------------------------------------------------------------------ protocol
    def _build_segments(self) -> list[Segment]:
        p = self.cfg.protocol
        segs: list[Segment] = []
        t = 0.0

        def ang(k):
            return self.arm_angles[k] if self.arm_angles is not None else 0.0

        def move(kind, z0, z1, k, pass_index=-1):
            nonlocal t
            T = _trapezoid(z1 - z0, p.speed, p.accel)
            segs.append(Segment(kind, t, t + T, z0, z1, ang(k), ang(k), k, k, pass_index))
            t += T

        def hold(kind, z, k, dur, pass_index=-1):
            nonlocal t
            segs.append(Segment(kind, t, t + dur, z, z, ang(k), ang(k), k, k, pass_index))
            t += dur

        hold("park", self.z_park, 0, max(p.start_delay_s, 0.0))
        move("enter", self.z_park, self.z_top, 0)
        pass_index = 0
        for k in range(len(self.positions)):
            if k > 0:
                a0 = ang(k - 1) if self.arm_angles is not None else 0.0
                a1 = ang(k) if self.arm_angles is not None else 1.0
                segs.append(Segment("swing", t, t + p.swing_time_s, self.z_top, self.z_top, a0, a1, k - 1, k))
                t += p.swing_time_s
            zt, zb = self.z_top, self.z_bottom[k]
            at_bottom = False
            for j in range(p.passes_per_position):
                if not at_bottom:
                    if k == 0 and j == 0 and p.pause_depth_frac > 0 and p.pause_s > 0:
                        zp = zt - p.pause_depth_frac * (zt - zb)
                        move("descent", zt, zp, k, pass_index)
                        hold("pause", zp, k, p.pause_s, pass_index)
                        move("descent", zp, zb, k, pass_index)
                    else:
                        move("descent", zt, zb, k, pass_index)
                else:
                    move("ascent", zb, zt, k, pass_index)
                at_bottom = not at_bottom
                pass_index += 1
            if at_bottom:
                move("return", zb, zt, k)
        move("exit", self.z_top, self.z_park, len(self.positions) - 1)
        return segs

    def park_pose(self) -> ProbePose:
        xy = self.positions[0]
        return ProbePose(np.array([xy[0], xy[1], self.z_park]), self.yaws[0], np.zeros(3))

    def manual_pose(self, position: int, depth: float) -> ProbePose:
        k = int(np.clip(position, 0, len(self.positions) - 1))
        z = float(np.clip(self.tank.water_level - depth, self.z_bottom[k], self.z_park))
        xy = self.positions[k]
        under = z < self.tank.water_level - 0.5 * self.win_h
        return ProbePose(np.array([xy[0], xy[1], z]), self.yaws[k], np.zeros(3), "manual", k, -1, under)

    def pose(self, t: float) -> ProbePose:
        """Probe pose at protocol time t (seconds since the start of the cycle)."""
        if not self.segments:
            return self.park_pose()
        if self.cfg.protocol.loop and self.duration > 0:
            t = t % self.duration
        if t >= self.duration:
            pose = self.park_pose()
            xy = self.positions[-1]
            pose.origin = np.array([xy[0], xy[1], self.z_park])
            pose.yaw = self.yaws[-1]
            pose.kind = "done"
            pose.position = len(self.positions) - 1
            return pose
        i = max(bisect.bisect_right(self._t0s, t) - 1, 0)
        s = self.segments[i]
        tau = t - s.t0
        T = s.t1 - s.t0
        vel = np.zeros(3)
        if s.kind == "swing":
            w = 0.5 - 0.5 * math.cos(math.pi * min(max(tau / max(T, 1e-9), 0.0), 1.0))
            a = s.angle0 + w * (s.angle1 - s.angle0)
            xy, yaw = self._xy_yaw(a, s.position0, s.position1)
            dt = 1e-3
            w2 = 0.5 - 0.5 * math.cos(math.pi * min((tau + dt) / max(T, 1e-9), 1.0))
            xy2, _ = self._xy_yaw(s.angle0 + w2 * (s.angle1 - s.angle0), s.position0, s.position1)
            vel[:2] = (xy2 - xy) / dt
            z = s.z0
            pos = s.position1 if w > 0.5 else s.position0
        else:
            frac, v = _trapezoid_s(tau, T, self.cfg.protocol.speed, self.cfg.protocol.accel, s.z1 - s.z0)
            z = s.z0 + frac * (s.z1 - s.z0)
            vel[2] = v
            pos = s.position0
            xy, yaw = self.positions[pos], self.yaws[pos]
        imaging = s.kind in IMAGING_KINDS and z < self.tank.water_level - 0.5 * self.win_h
        return ProbePose(np.array([xy[0], xy[1], z]), yaw, vel, s.kind, pos, s.pass_index, imaging)

    def summary(self) -> str:
        lines = [f"positions: {[tuple(round(float(v), 3) for v in p) for p in self.positions]}",
                 f"stops: top z={self.z_top:.3f} m, bottom z={[round(float(z), 3) for z in self.z_bottom]}",
                 f"cycle duration: {self.duration:.1f} s"]
        return "\n".join(lines + self.warnings)


class ChamberRig:
    """Fixed open chamber. Same interface as ProbeRig, but it never moves and always images."""

    folder = "chamber"
    segments: list[Segment] = []
    duration = 0.0

    def __init__(self, cfg: ChamberRigConfig, tank: Tank):
        self.cfg = cfg
        self.tank = tank
        self.gap = cfg.gap
        self.win_w, self.win_h = cfg.window
        self.wall = cfg.wall_thickness
        self.warnings: list[str] = []
        self._pose = ProbePose(np.array(cfg.center, dtype=float), math.radians(cfg.yaw_deg), np.zeros(3),
                               "fixed", 0, -1, True)
        hx, hy, hz = 0.5 * self.gap + self.wall, 0.5 * self.win_w + self.wall, 0.5 * self.win_h
        corners = self._pose.to_world(np.array([[sx * hx, sy * hy, sz * hz]
                                                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]))
        if not np.all(tank.contains(corners)):
            raise ConfigError(f"chamber at {tuple(cfg.center)}: it must be completely under water, inside the tank")

    @property
    def volume_l(self) -> float:
        return self.gap * self.win_w * self.win_h * 1e3

    def walls(self) -> list[tuple[str, tuple, tuple]]:
        """(name, centre, half size) of the four walls in the probe frame."""
        t, hx, hy, hz = 0.5 * self.wall, 0.5 * self.gap, 0.5 * self.win_w, 0.5 * self.win_h
        return [("CameraWindow", (-hx - t, 0.0, 0.0), (t, hy + 2 * t, hz)),
                ("LightPanel", (hx + t, 0.0, 0.0), (t, hy + 2 * t, hz)),
                ("SideA", (0.0, -hy - t, 0.0), (hx, t, hz)),
                ("SideB", (0.0, hy + t, 0.0), (hx, t, hz))]

    def pose(self, t: float) -> ProbePose:
        return self._pose

    def park_pose(self) -> ProbePose:
        return self._pose

    def manual_pose(self, position: int, depth: float) -> ProbePose:
        return self._pose

    def summary(self) -> str:
        c = self.cfg.center
        return (f"chamber: {self.volume_l:.2f} L, {self.win_w * 1e3:.0f} x {self.gap * 1e3:.0f} x "
                f"{self.win_h * 1e3:.0f} mm at ({c[0]:g}, {c[1]:g}, {c[2]:g}) m, fixed")


def make_rig(cfg: ShadowRigConfig, tank: Tank) -> ProbeRig | ChamberRig:
    return ChamberRig(cfg, tank) if isinstance(cfg, ChamberRigConfig) else ProbeRig(cfg, tank)


def look_at(position, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 camera-to-world matrix (Blender convention: camera looks along -Z, +Y is up)."""
    pos = np.asarray(position, dtype=float)
    f = np.asarray(target, dtype=float) - pos
    f /= np.linalg.norm(f)
    upv = np.asarray(up, dtype=float)
    if abs(np.dot(f, upv)) > 0.999:
        upv = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, upv)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = r, u, -f, pos
    return M


class CameraRig:
    """A perspective camera above the water (top) or inside it (inwater)."""

    def __init__(self, cfg: CameraRigConfig, tank: Tank):
        self.cfg = cfg
        hw = tank.water_level
        if cfg.placement == "top":
            pos = np.array([cfg.xy[0], cfg.xy[1], hw + cfg.height_above_surface])
            target = np.array(cfg.look_at) if cfg.look_at else np.array([cfg.xy[0], cfg.xy[1], 0.0])
            up = (0.0, 1.0, 0.0)
        else:
            pos = np.array(cfg.position, dtype=float)
            if not tank.contains(pos[None], 0.005)[0]:
                raise ConfigError(f"in-water camera position {tuple(pos)} is not inside the water")
            target = np.array(cfg.look_at) if cfg.look_at else np.array([0.0, 0.0, pos[2]])
            up = (0.0, 0.0, 1.0)
        self.matrix = look_at(pos, target, up)
        self.position = pos

    @property
    def hfov(self) -> float:
        return 2.0 * math.atan(0.5 * self.cfg.sensor_width_mm / self.cfg.lens_mm)
