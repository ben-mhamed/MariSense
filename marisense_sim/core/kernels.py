"""Warp kernels: water flow, larva behaviour, near-field particles.

Equations (see README for the derivations):
  flow     u = u_circ + sum_k u_plume,k + u_turb + u_probe
           u_plume: w = W exp(-r^2/b^2), b = b0 + alpha dz,
                    u_r = -W alpha (b/r) (1 - exp(-s)(1 + s)), s = r^2/b^2  (divergence-free)
           u_turb  = A * curlnoise(x/l, t/T)                                 (divergence-free)
           u_probe = a^3/(2 r^3) (3 (U.r^) r^ - U)                            (dipole at the leading end)
           fixed chamber: inside, only vertical flow w = (W + Uz) 1.5 (1 - (2x/gap)^2), W = its through-flow;
                    everything else passes around it (divergence-free, so larvae do not pile up)
  heading  e <- normalize(e + dt k_s d_perp + sqrt(2 D_r dt) xi_perp); turns at bout onset
  speed    bout: v -> v_b ; coast: dv/dt = -v / tau_c
  startle  P = 1 - exp(-rate (S - S_th)+ dt), S = 3|U| a^3 / r^4
  tail     f = v / (stride L), phase += 2 pi f dt
  shrimp   states active / drift / burst with exponential waiting times, v = factor(state) * v_i,
           e <- normalize(e + s sqrt(dt) xi_perp), reflection at every wall
"""
from __future__ import annotations

import warp as wp

# ---------------------------------------------------------------- per-larva parameter columns
P_LENGTH = wp.constant(0)
P_ALIVE = wp.constant(1)
P_VBOUT = wp.constant(2)
P_BOUTDUR = wp.constant(3)
P_BIMU = wp.constant(4)
P_BISIG = wp.constant(5)
P_COAST = wp.constant(6)
P_TURN = wp.constant(7)
P_STRIDE = wp.constant(8)
P_VESC = wp.constant(9)
P_BUOY = wp.constant(10)
P_ZTARGET = wp.constant(11)
P_ZSPREAD = wp.constant(12)
P_PHOTO = wp.constant(13)
P_RHEO = wp.constant(14)
P_SCHOOL = wp.constant(15)
P_STARTLE_TH = wp.constant(16)
P_STARTLE_RATE = wp.constant(17)
P_STRIKE = wp.constant(18)
P_SHRIMP = wp.constant(19)          # 1 = moved by shrimp_step, 0 = by larvae_step
N_PARAMS = 20

# rows of shrimp use their own columns; LENGTH, ALIVE, BUOY, PHOTO and SHRIMP keep their place
S_SPEED = wp.constant(2)
S_ACTIVE_DRIFT = wp.constant(3)
S_DRIFT_ACTIVE = wp.constant(4)
S_ACTIVE_BURST = wp.constant(5)
S_BURST_ACTIVE = wp.constant(6)
S_DRIFT_FACTOR = wp.constant(7)
S_BURST_FACTOR = wp.constant(8)
S_NOISE = wp.constant(9)
S_LIMB_RATE = wp.constant(11)

SHRIMP_ACTIVE = wp.constant(0)
SHRIMP_DRIFT = wp.constant(1)
SHRIMP_BURST = wp.constant(2)
SHRIMP_CLEARANCE = wp.constant(0.7)     # body lengths from the centre to a wall: no antenna crosses it

TWO_PI = wp.constant(6.283185307179586)
CHAMBER_WAKE = wp.constant(0.05)        # m, reach of the flow disturbance around the fixed chamber


@wp.struct
class TankParams:
    shape: int          # 0 cylindrical, 1 cylindroconical, 2 rectangular
    radius: float
    half_x: float
    half_y: float
    cone_h: float
    drain_r: float
    water_level: float
    screen_r: float
    screen_h: float


@wp.struct
class FlowParams:
    circulation: float
    turbulence: float
    turb_length: float
    turb_time: float
    turb_seed: int
    plume_w: float
    plume_b0: float
    plume_alpha: float
    light: wp.vec3


@wp.struct
class ProbeParams:
    active: int
    chamber: int        # 0 dip probe, 1 fixed chamber
    wall: float         # chamber wall thickness
    through_flow: float
    origin: wp.vec3
    origin_prev: wp.vec3
    ax: wp.vec3
    ay: wp.vec3
    az: wp.vec3
    vel: wp.vec3
    gap: float
    prong_t: float
    prong_d: float
    prong_h: float
    prong_bottom: float
    cap_w: float
    cap_h: float
    win_w: float
    win_h: float
    dipole_a: float
    water_level: float


@wp.struct
class BehaviourParams:
    wall_gain: float
    wall_range_bl: float
    surface_gain: float
    probe_gain: float
    depth_gain: float
    neigh_rep_gain: float
    school_gain: float
    r_rep_bl: float
    r_ori_bl: float
    r_att_bl: float
    desire_gain: float
    steer_rate: float
    rot_diffusion: float
    max_pitch: float
    amp_coast: float
    amp_tau: float
    f_max: float
    c_duration: float
    s_duration: float


# ---------------------------------------------------------------- small helpers

@wp.func
def safe_normalize(v: wp.vec3) -> wp.vec3:
    n = wp.length(v)
    if n < 1.0e-12:
        return wp.vec3(1.0, 0.0, 0.0)
    return v / n


@wp.func
def rot_z(v: wp.vec3, a: float) -> wp.vec3:
    c = wp.cos(a)
    s = wp.sin(a)
    return wp.vec3(c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


@wp.func
def clamp_pitch(e: wp.vec3, max_pitch: float) -> wp.vec3:
    sm = wp.sin(max_pitch)
    ez = wp.clamp(e[2], -sm, sm)
    hl = wp.sqrt(e[0] * e[0] + e[1] * e[1])
    k = wp.sqrt(wp.max(1.0 - ez * ez, 0.0))
    if hl < 1.0e-6:
        return wp.vec3(k, 0.0, ez)
    return wp.vec3(e[0] / hl * k, e[1] / hl * k, ez)


@wp.func
def to_probe(v: wp.vec3, pr: ProbeParams) -> wp.vec3:
    return wp.vec3(wp.dot(v, pr.ax), wp.dot(v, pr.ay), wp.dot(v, pr.az))


# ---------------------------------------------------------------- geometry

@wp.func
def tank_boundary_rect(p: wp.vec3, tk: TankParams) -> wp.vec4:
    d = p[0] + tk.half_x
    n = wp.vec3(1.0, 0.0, 0.0)
    d2 = tk.half_x - p[0]
    if d2 < d:
        d = d2
        n = wp.vec3(-1.0, 0.0, 0.0)
    d2 = p[1] + tk.half_y
    if d2 < d:
        d = d2
        n = wp.vec3(0.0, 1.0, 0.0)
    d2 = tk.half_y - p[1]
    if d2 < d:
        d = d2
        n = wp.vec3(0.0, -1.0, 0.0)
    d2 = p[2]
    if d2 < d:
        d = d2
        n = wp.vec3(0.0, 0.0, 1.0)
    return wp.vec4(n[0], n[1], n[2], d)


@wp.func
def tank_boundary(p: wp.vec3, tk: TankParams) -> wp.vec4:
    """(inward normal, distance) of the nearest wall; the water surface is not a wall."""
    if tk.shape == 2:
        return tank_boundary_rect(p, tk)
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    rx = float(1.0)
    ry = float(0.0)
    if r > 1.0e-9:
        rx = p[0] / r
        ry = p[1] / r
    d = tk.radius - r
    n = wp.vec3(-rx, -ry, 0.0)
    if p[2] < d:
        d = p[2]
        n = wp.vec3(0.0, 0.0, 1.0)
    if tk.shape == 1:
        dr = tk.radius - tk.drain_r
        lc = wp.sqrt(dr * dr + tk.cone_h * tk.cone_h)
        nr = -tk.cone_h / lc
        nz = dr / lc
        dc = (r - tk.drain_r) * nr + p[2] * nz
        if dc < d:
            d = dc
            n = wp.vec3(rx * nr, ry * nr, nz)
    if tk.screen_r > 0.0 and p[2] < tk.screen_h:
        dsr = r - tk.screen_r
        if dsr < d:
            d = dsr
            n = wp.vec3(rx, ry, 0.0)
    return wp.vec4(n[0], n[1], n[2], d)


@wp.func
def box_sdf(q: wp.vec3, c: wp.vec3, h: wp.vec3) -> wp.vec4:
    """(outward normal, signed distance) of an axis-aligned box, positive outside."""
    d = q - c
    a = wp.vec3(wp.abs(d[0]) - h[0], wp.abs(d[1]) - h[1], wp.abs(d[2]) - h[2])
    mx = wp.max(a[0], wp.max(a[1], a[2]))
    n = wp.vec3(0.0, 0.0, 0.0)
    dist = mx
    if mx > 0.0:
        o = wp.vec3(wp.max(a[0], 0.0), wp.max(a[1], 0.0), wp.max(a[2], 0.0))
        dist = wp.length(o)
        g = wp.vec3(o[0] * wp.sign(d[0]), o[1] * wp.sign(d[1]), o[2] * wp.sign(d[2]))
        n = g / wp.max(dist, 1.0e-12)
    else:
        if a[0] >= a[1] and a[0] >= a[2]:
            n = wp.vec3(wp.sign(d[0]), 0.0, 0.0)
        elif a[1] >= a[2]:
            n = wp.vec3(0.0, wp.sign(d[1]), 0.0)
        else:
            n = wp.vec3(0.0, 0.0, wp.sign(d[2]))
    return wp.vec4(n[0], n[1], n[2], dist)


@wp.func
def chamber_boundary(q: wp.vec3, pr: ProbeParams) -> wp.vec4:
    """(outward normal, distance) of the nearest of the four chamber walls, probe frame."""
    t = 0.5 * pr.wall
    hx = 0.5 * pr.gap
    hy = 0.5 * pr.win_w
    hz = 0.5 * pr.win_h
    front = wp.vec3(t, hy + 2.0 * t, hz)
    side = wp.vec3(hx, t, hz)
    b = box_sdf(q, wp.vec3(-hx - t, 0.0, 0.0), front)
    b2 = box_sdf(q, wp.vec3(hx + t, 0.0, 0.0), front)
    if b2[3] < b[3]:
        b = b2
    b2 = box_sdf(q, wp.vec3(0.0, -hy - t, 0.0), side)
    if b2[3] < b[3]:
        b = b2
    b2 = box_sdf(q, wp.vec3(0.0, hy + t, 0.0), side)
    if b2[3] < b[3]:
        b = b2
    return b


@wp.func
def probe_boundary(p: wp.vec3, pr: ProbeParams) -> wp.vec4:
    """(outward normal in world, distance) to the probe head (two prongs + cap) or the chamber."""
    q = to_probe(p - pr.origin, pr)
    if pr.chamber == 1:
        c = chamber_boundary(q, pr)
        nc = pr.ax * c[0] + pr.ay * c[1] + pr.az * c[2]
        return wp.vec4(nc[0], nc[1], nc[2], c[3])
    zc = pr.prong_bottom + 0.5 * pr.prong_h
    xo = 0.5 * pr.gap + 0.5 * pr.prong_t
    hp = wp.vec3(0.5 * pr.prong_t, 0.5 * pr.prong_d, 0.5 * pr.prong_h)
    b1 = box_sdf(q, wp.vec3(-xo, 0.0, zc), hp)
    b2 = box_sdf(q, wp.vec3(xo, 0.0, zc), hp)
    b3 = box_sdf(q, wp.vec3(0.0, 0.0, pr.prong_bottom + pr.prong_h + 0.5 * pr.cap_h),
                 wp.vec3(0.5 * pr.cap_w, 0.5 * pr.prong_d, 0.5 * pr.cap_h))
    b = b1
    if b2[3] < b[3]:
        b = b2
    if b3[3] < b[3]:
        b = b3
    nw = pr.ax * b[0] + pr.ay * b[1] + pr.az * b[2]
    return wp.vec4(nw[0], nw[1], nw[2], b[3])


@wp.func
def confine(p: wp.vec3, tk: TankParams, pr: ProbeParams, margin: float) -> wp.vec3:
    q = p
    for k in range(2):
        bt = tank_boundary(q, tk)
        if bt[3] < margin:
            q = q + wp.vec3(bt[0], bt[1], bt[2]) * (margin - bt[3])
    top = tk.water_level - 0.5 * margin
    if q[2] > top:
        q = wp.vec3(q[0], q[1], top)
    if pr.active == 1:
        for k in range(1 + pr.chamber):         # chamber: twice, for the corners between two walls
            bp = probe_boundary(q, pr)
            if bp[3] < margin:
                q = q + wp.vec3(bp[0], bp[1], bp[2]) * (margin - bp[3])
    return q


# ---------------------------------------------------------------- flow

@wp.func
def circulation(p: wp.vec3, tk: TankParams, fl: FlowParams) -> wp.vec3:
    vf = 0.5 + 0.5 * wp.clamp(p[2] / tk.water_level, 0.0, 1.0)
    if tk.shape == 2:
        X = (p[0] + tk.half_x) / (2.0 * tk.half_x)
        Y = (p[1] + tk.half_y) / (2.0 * tk.half_y)
        pi = 3.14159265
        ux = fl.circulation * wp.sin(pi * X) * wp.cos(pi * Y)
        uy = -fl.circulation * (tk.half_y / tk.half_x) * wp.cos(pi * X) * wp.sin(pi * Y)
        return wp.vec3(ux, uy, 0.0) * vf
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    if r < 1.0e-6:
        return wp.vec3(0.0, 0.0, 0.0)
    ut = fl.circulation * wp.sin(3.14159265 * wp.min(r / tk.radius, 1.0))
    return wp.vec3(-p[1] / r * ut, p[0] / r * ut, 0.0) * vf


@wp.func
def circulation_stream(p: wp.vec3, tk: TankParams, fl: FlowParams) -> float:
    """Stream function of circulation(): u = (d chi / dy, -d chi / dx, 0)."""
    vf = 0.5 + 0.5 * wp.clamp(p[2] / tk.water_level, 0.0, 1.0)
    pi = 3.14159265
    if tk.shape == 2:
        X = (p[0] + tk.half_x) / (2.0 * tk.half_x)
        Y = (p[1] + tk.half_y) / (2.0 * tk.half_y)
        return fl.circulation * 2.0 * tk.half_y / pi * wp.sin(pi * X) * wp.sin(pi * Y) * vf
    r = wp.min(wp.sqrt(p[0] * p[0] + p[1] * p[1]) / tk.radius, 1.0)
    return fl.circulation * tk.radius / pi * wp.cos(pi * r) * vf

@wp.func
def plumes(p: wp.vec3, tk: TankParams, fl: FlowParams, stones: wp.array(dtype=wp.vec3)) -> wp.vec3:
    u = wp.vec3(0.0, 0.0, 0.0)
    taper = 1.0 - wp.exp(-wp.max(tk.water_level - p[2], 0.0) / 0.05)
    for k in range(stones.shape[0]):
        s = stones[k]
        dz = p[2] - s[2]
        if dz > 0.0:
            b = fl.plume_b0 + fl.plume_alpha * dz
            dx = p[0] - s[0]
            dy = p[1] - s[1]
            r2 = dx * dx + dy * dy
            ss = r2 / (b * b)
            ex = wp.exp(-ss)
            u = u + wp.vec3(0.0, 0.0, fl.plume_w * ex * taper)
            r = wp.sqrt(r2)
            if r > 1.0e-5:
                ur = -fl.plume_w * fl.plume_alpha * (b / r) * (1.0 - ex * (1.0 + ss)) * taper
                u = u + wp.vec3(dx / r * ur, dy / r * ur, 0.0)
    return u


@wp.func
def dipole(r: wp.vec3, U: wp.vec3, a: float) -> wp.vec3:
    rl = wp.length(r)
    if rl < a:
        return U
    rh = r / rl
    k = a * a * a / (2.0 * rl * rl * rl)
    return (rh * (3.0 * wp.dot(U, rh)) - U) * k


@wp.func
def seg_closest(p: wp.vec3, a: wp.vec3, d: wp.vec3, length: float) -> wp.vec3:
    return a + d * wp.clamp(wp.dot(p - a, d), 0.0, length)


@wp.func
def probe_flow(p: wp.vec3, pr: ProbeParams) -> wp.vec3:
    """Displacement flow of the submerged head: axial motion -> dipoles at the ends,
    lateral motion -> dipoles at the closest point of each submerged member axis."""
    u = wp.vec3(0.0, 0.0, 0.0)
    if pr.active == 0:
        return u
    U = pr.vel
    if wp.length(U) < 1.0e-5:
        return u
    a = pr.dipole_a
    xo = 0.5 * pr.gap + 0.5 * pr.prong_t
    ua = pr.az * wp.dot(U, pr.az)
    ul = U - ua
    z_cap = pr.prong_bottom + pr.prong_h
    z_top = z_cap + pr.cap_h
    z_w = pr.water_level - pr.origin[2]        # probe is vertical: local z of the water surface
    top = wp.min(z_top, z_w)
    if top <= pr.prong_bottom:
        return u
    lp = wp.min(top, z_cap) - pr.prong_bottom
    for k in range(2):
        sx = float(2 * k - 1) * xo
        base = pr.origin + pr.ax * sx + pr.az * pr.prong_bottom
        u = u + dipole(p - base, ua, a) + dipole(p - seg_closest(p, base, pr.az, lp), ul, a)
    if top > z_cap:
        cb = pr.origin + pr.az * z_cap
        u = u + dipole(p - seg_closest(p, cb, pr.az, top - z_cap), ul, 1.4 * a)
        if z_top < z_w:
            u = u + dipole(p - (pr.origin + pr.az * z_top), ua, 1.4 * a)
    return u


@wp.func
def probe_strain(p: wp.vec3, pr: ProbeParams) -> float:
    """Deformation-rate proxy (1/s) of the probe's displacement flow at p: S = 3 |U| a^3 / r^4."""
    if pr.active == 0:
        return 0.0
    U = pr.vel
    if wp.length(U) < 1.0e-5:
        return 0.0
    a = pr.dipole_a
    xo = 0.5 * pr.gap + 0.5 * pr.prong_t
    uan = wp.abs(wp.dot(U, pr.az))
    uln = wp.length(U - pr.az * wp.dot(U, pr.az))
    z_cap = pr.prong_bottom + pr.prong_h
    z_top = z_cap + pr.cap_h
    z_w = pr.water_level - pr.origin[2]
    top = wp.min(z_top, z_w)
    if top <= pr.prong_bottom:
        return 0.0
    lp = wp.min(top, z_cap) - pr.prong_bottom
    a3 = a * a * a
    S = float(0.0)
    for k in range(2):
        sx = float(2 * k - 1) * xo
        base = pr.origin + pr.ax * sx + pr.az * pr.prong_bottom
        re = wp.max(wp.length(p - base), a)
        rl = wp.max(wp.length(p - seg_closest(p, base, pr.az, lp)), a)
        S = wp.max(S, 3.0 * a3 * (uan / (re * re * re * re) + uln / (rl * rl * rl * rl)))
    if top > z_cap:
        ac = 1.4 * a
        rl = wp.max(wp.length(p - seg_closest(p, pr.origin + pr.az * z_cap, pr.az, top - z_cap)), ac)
        Sc = 3.0 * ac * ac * ac * uln / (rl * rl * rl * rl)
        if z_top < z_w:
            re = wp.max(wp.length(p - (pr.origin + pr.az * z_top)), ac)
            Sc = Sc + 3.0 * ac * ac * ac * uan / (re * re * re * re)
        S = wp.max(S, Sc)
    return S


@wp.func
def add_turbulence(u: wp.vec3, p: wp.vec3, t: float, fl: FlowParams) -> wp.vec3:
    if fl.turbulence > 0.0:
        x = wp.vec4(p[0] / fl.turb_length, p[1] / fl.turb_length, p[2] / fl.turb_length, t / fl.turb_time)
        return u + wp.curlnoise(wp.uint32(fl.turb_seed), x, wp.uint32(2), 2.0, 0.5) * fl.turbulence
    return u


@wp.func
def eddies(p: wp.vec3, t: float, tk: TankParams, fl: FlowParams, stones: wp.array(dtype=wp.vec3)) -> wp.vec3:
    """Plumes and turbulence."""
    return add_turbulence(plumes(p, tk, fl, stones), p, t, fl)


@wp.func
def chamber_flow(p: wp.vec3, t: float, tk: TankParams, fl: FlowParams, pr: ProbeParams,
                 stones: wp.array(dtype=wp.vec3)) -> wp.vec3:
    """Water around and through the fixed chamber.

    R = 0 inside and at the walls, 1 far away.  With U = eddies at the chamber centre:
      circulation   stream function (chi - chi_c) R                   exactly divergence-free
      U horizontal  stream function (Ux y - Uy x) R                   exactly divergence-free
      vertical      stream function Uz x - k(z) G(x) in the x-z plane exactly divergence-free
      eddies - U    multiplied by R                                   small, random remainder
    """
    q = to_probe(p - pr.origin, pr)
    hx = 0.5 * pr.gap
    hy = 0.5 * pr.win_w
    out = wp.max(wp.abs(q[2]) - 0.5 * pr.win_h, 0.0)                    # above / below the open ends
    ex = wp.max(wp.abs(q[0]) - hx - pr.wall, 0.0)
    ey = wp.max(wp.abs(q[1]) - hy - pr.wall, 0.0)
    d = wp.sqrt(ex * ex + ey * ey)                                      # horizontal distance to the walls
    uc = circulation(p, tk, fl)
    ue = eddies(p, t, tk, fl, stones)
    if d > 6.0 * CHAMBER_WAKE or out > 8.0 * hx:
        return uc + ue
    U = to_probe(eddies(pr.origin, t, tk, fl, stones), pr)
    k = wp.exp(-out / hx)
    f = wp.exp(-d / CHAMBER_WAKE)
    R = 1.0 - k * f
    # ---- horizontal: u = R u0 + (chi0 dR/dy, -chi0 dR/dx)
    centre = wp.vec3(pr.origin[0], pr.origin[1], p[2])
    chi = U[0] * q[1] - U[1] * q[0] + circulation_stream(p, tk, fl) - circulation_stream(centre, tk, fl)
    dR = float(0.0)
    if d > 0.0:
        dR = k * f / (CHAMBER_WAKE * d)
    v = (to_probe(uc, pr) + to_probe(ue, pr) - wp.vec3(0.0, 0.0, U[2])) * R
    v = v + wp.vec3(chi * dR * ey * wp.sign(q[1]), -chi * dR * ex * wp.sign(q[0]), U[2])
    # ---- vertical: Poiseuille profile inside, return flow in front and behind
    if wp.abs(q[1]) < hy + pr.wall:
        W = 1.5 * (U[2] + pr.through_flow)
        s = q[0] / hx
        g = U[2] * q[0] - W * q[0] * (1.0 - s * s / 3.0)
        dg = U[2] - W * (1.0 - s * s)
        if wp.abs(q[0]) > hx:
            e = -hx * pr.through_flow * wp.exp(-(wp.abs(q[0]) - hx) / CHAMBER_WAKE)
            g = wp.sign(q[0]) * e
            dg = -e / CHAMBER_WAKE
        v = v - wp.vec3(0.0, 0.0, k * dg)
        if out > 0.0:
            v = v - wp.vec3(k / hx * g * wp.sign(q[2]), 0.0, 0.0)
    return pr.ax * v[0] + pr.ay * v[1] + pr.az * v[2]


@wp.func
def flow_velocity(p: wp.vec3, t: float, tk: TankParams, fl: FlowParams, pr: ProbeParams,
                  stones: wp.array(dtype=wp.vec3)) -> wp.vec3:
    if pr.active == 1 and pr.chamber == 1:
        return chamber_flow(p, t, tk, fl, pr, stones)
    return add_turbulence(circulation(p, tk, fl) + plumes(p, tk, fl, stones) + probe_flow(p, pr), p, t, fl)


# ---------------------------------------------------------------- kernels

@wp.kernel
def larvae_step(
    pos_in: wp.array(dtype=wp.vec3), head_in: wp.array(dtype=wp.vec3),
    pos_out: wp.array(dtype=wp.vec3), head_out: wp.array(dtype=wp.vec3),
    speed: wp.array(dtype=float), v_target: wp.array(dtype=float),
    bout_timer: wp.array(dtype=float), thrust_timer: wp.array(dtype=float),
    wave_phase: wp.array(dtype=float), wave_amp: wp.array(dtype=float),
    bend_kind: wp.array(dtype=int), bend_timer: wp.array(dtype=float), bend_sign: wp.array(dtype=float),
    refractory: wp.array(dtype=float),
    params: wp.array2d(dtype=float),
    grid: wp.uint64, query_radius: float,
    tk: TankParams, fl: FlowParams, pr: ProbeParams, beh: BehaviourParams,
    stones: wp.array(dtype=wp.vec3),
    t: float, dt: float, seed: int,
    counters: wp.array(dtype=int),
):
    i = wp.tid()
    if params[i, P_SHRIMP] > 0.5:
        return
    p = pos_in[i]
    e = head_in[i]
    L = params[i, P_LENGTH]
    rng = wp.rand_init(seed, i)
    u = flow_velocity(p, t, tk, fl, pr, stones)
    margin = wp.max(0.3 * L, 0.0005)

    if params[i, P_ALIVE] < 0.5:
        pn = confine(p + (u + wp.vec3(0.0, 0.0, params[i, P_BUOY])) * dt, tk, pr, margin)
        pos_out[i] = pn
        head_out[i] = e
        speed[i] = 0.0
        wave_amp[i] = 0.0
        return

    # ---- steering desire
    lw = wp.max(beh.wall_range_bl * L, 0.004)
    bw = tank_boundary(p, tk)
    nw = wp.vec3(bw[0], bw[1], bw[2])
    dw = bw[3]
    desire = nw * (beh.wall_gain * wp.exp(-dw / lw))
    ds = tk.water_level - p[2]
    desire = desire + wp.vec3(0.0, 0.0, -beh.surface_gain * wp.exp(-ds / lw))
    if pr.active == 1:
        pb = probe_boundary(p, pr)
        desire = desire + wp.vec3(pb[0], pb[1], pb[2]) * (beh.probe_gain * wp.exp(-wp.max(pb[3], 0.0) / lw))
    g = wp.clamp((params[i, P_ZTARGET] - p[2]) / params[i, P_ZSPREAD], -1.0, 1.0)
    desire = desire + wp.vec3(0.0, 0.0, beh.depth_gain * g * wp.abs(g))
    tl = fl.light - p
    tll = wp.length(tl)
    if tll > 1.0e-6:
        desire = desire + tl * (params[i, P_PHOTO] / tll)
    ul = wp.length(u)
    if ul > 0.002:
        desire = desire - u * (params[i, P_RHEO] / ul)

    # ---- neighbours (Couzin zones, in body lengths)
    rr = beh.r_rep_bl * L
    ro = beh.r_ori_bl * L
    ra = beh.r_att_bl * L
    rep = wp.vec3(0.0, 0.0, 0.0)
    ori = wp.vec3(0.0, 0.0, 0.0)
    att = wp.vec3(0.0, 0.0, 0.0)
    nrep = int(0)
    nori = int(0)
    natt = int(0)
    j = int(0)
    ws = params[i, P_SCHOOL] * beh.school_gain
    qr = wp.min(rr, query_radius)
    if ws > 0.0:
        qr = wp.min(ra, query_radius)
    query = wp.hash_grid_query(grid, p, qr)
    while wp.hash_grid_query_next(query, j):
        if j != i:
            dv = pos_in[j] - p
            dist = wp.length(dv)
            if dist > 1.0e-7:
                if dist < rr:
                    rep = rep - dv / dist
                    nrep += 1
                elif dist < ro:
                    ori = ori + head_in[j]
                    nori += 1
                elif dist < ra:
                    att = att + dv / dist
                    natt += 1
    if nrep > 0:
        desire = desire + safe_normalize(rep) * beh.neigh_rep_gain
    else:
        if ws > 0.0:
            if nori > 0:
                desire = desire + safe_normalize(ori) * ws
            if natt > 0:
                desire = desire + safe_normalize(att) * ws

    # ---- events: startle (probe), feeding strike, bout onset
    rt = refractory[i] - dt
    bk = bend_kind[i]
    bt = bend_timer[i]
    bs = bend_sign[i]
    btimer = bout_timer[i] - dt
    thr = thrust_timer[i] - dt
    v = speed[i]
    vt = v_target[i]
    vb = params[i, P_VBOUT]

    if pr.active == 1 and rt <= 0.0:
        S = probe_strain(p, pr)
        th = params[i, P_STARTLE_TH]
        if S > th:
            pesc = 1.0 - wp.exp(-params[i, P_STARTLE_RATE] * (S - th) * dt)
            if wp.randf(rng) < pesc:
                left = safe_normalize(wp.cross(wp.vec3(0.0, 0.0, 1.0), e))
                sgn = float(1.0)
                if wp.dot(left, pr.origin - p) > 0.0:
                    sgn = -1.0
                e = rot_z(e, (1.6 + 1.0 * wp.randf(rng)) * sgn)
                bk = 1
                bt = 0.0
                bs = sgn
                vt = params[i, P_VESC]
                v = vt
                thr = 0.04
                rt = 1.5
                btimer = wp.exp(params[i, P_BIMU] + params[i, P_BISIG] * wp.randn(rng))
                wp.atomic_add(counters, 1, 1)

    sr = params[i, P_STRIKE]
    if sr > 0.0 and bk == 0 and thr <= 0.0:
        if wp.randf(rng) < sr * dt:
            bk = 2
            bt = 0.0
            bs = 1.0
            if wp.randf(rng) < 0.5:
                bs = -1.0

    if btimer <= 0.0 and vb > 0.0:
        e = rot_z(e, wp.randn(rng) * params[i, P_TURN])
        e = clamp_pitch(safe_normalize(e + desire * beh.desire_gain), beh.max_pitch)
        vt = vb * wp.max(1.0 + 0.25 * wp.randn(rng), 0.3)
        thr = params[i, P_BOUTDUR] * (0.7 + 0.6 * wp.randf(rng))
        btimer = wp.exp(params[i, P_BIMU] + params[i, P_BISIG] * wp.randn(rng))

    amp_t = float(0.0)
    if thr > 0.0:
        v = v + (vt - v) * wp.min(dt / 0.02, 1.0)
        amp_t = 1.0
    else:
        v = v * wp.exp(-dt / params[i, P_COAST])
        amp_t = beh.amp_coast

    # ---- continuous steering + rotational diffusion
    dperp = desire - e * wp.dot(desire, e)
    xi = wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng))
    xperp = xi - e * wp.dot(xi, e)
    e = safe_normalize(e + dperp * (beh.steer_rate * dt) + xperp * wp.sqrt(2.0 * beh.rot_diffusion * dt))
    e = clamp_pitch(e, beh.max_pitch)
    if dw < 0.6 * L and wp.dot(e, nw) < 0.0:
        e = safe_normalize(e - nw * (2.0 * wp.dot(e, nw)))

    # ---- integrate position
    vel = e * v + u + wp.vec3(0.0, 0.0, params[i, P_BUOY])
    pn = confine(p + vel * dt, tk, pr, margin)

    # ---- tail beat and bends
    f = wp.min(v / wp.max(params[i, P_STRIDE] * L, 1.0e-6), beh.f_max)
    ph = wave_phase[i] + TWO_PI * f * dt
    ph = ph - TWO_PI * wp.floor(ph / TWO_PI)
    a = wave_amp[i]
    a = a + (amp_t - a) * wp.min(dt / beh.amp_tau, 1.0)
    if bk > 0:
        bt = bt + dt
        if bk == 1 and bt > beh.c_duration:
            bk = 0
        elif bk == 2 and bt > beh.s_duration:
            bk = 0
            if vb > 0.0:
                vt = 0.8 * vb
                thr = 0.05

    # ---- line crossings through the imaged window (counted both ways)
    if pr.active == 1:
        q0 = to_probe(p - pr.origin_prev, pr)
        q1 = to_probe(pn - pr.origin, pr)
        if wp.abs(q1[0]) < 0.5 * pr.gap and wp.abs(q1[1]) < 0.5 * pr.win_w:
            if (q0[2] > 0.0 and q1[2] <= 0.0) or (q0[2] <= 0.0 and q1[2] > 0.0):
                wp.atomic_add(counters, 0, 1)

    pos_out[i] = pn
    head_out[i] = e
    speed[i] = v
    v_target[i] = vt
    bout_timer[i] = btimer
    thrust_timer[i] = thr
    wave_phase[i] = ph
    wave_amp[i] = a
    bend_kind[i] = bk
    bend_timer[i] = bt
    bend_sign[i] = bs
    refractory[i] = rt


@wp.func
def bounce(e: wp.vec3, n: wp.vec3) -> wp.vec3:
    """Reflect the heading if it points against the normal n."""
    en = wp.dot(e, n)
    if en < 0.0:
        return e - n * (2.0 * en)
    return e


@wp.kernel
def shrimp_step(
    pos_in: wp.array(dtype=wp.vec3), head_in: wp.array(dtype=wp.vec3),
    pos_out: wp.array(dtype=wp.vec3), head_out: wp.array(dtype=wp.vec3),
    speed: wp.array(dtype=float), wave_phase: wp.array(dtype=float), swim_state: wp.array(dtype=int),
    params: wp.array2d(dtype=float),
    tk: TankParams, fl: FlowParams, pr: ProbeParams, stones: wp.array(dtype=wp.vec3),
    t: float, dt: float, seed: int,
    counters: wp.array(dtype=int),
):
    """Shrimp larvae: three swimming states, random turning, advection by the water."""
    i = wp.tid()
    if params[i, P_SHRIMP] < 0.5:
        return
    p = pos_in[i]
    e = head_in[i]
    rng = wp.rand_init(seed, i)
    margin = SHRIMP_CLEARANCE * params[i, P_LENGTH]
    v = float(0.0)

    if params[i, P_ALIVE] > 0.5:
        # ---- state changes
        s = swim_state[i]
        r = wp.randf(rng)
        if s == SHRIMP_ACTIVE:
            kd = params[i, S_ACTIVE_DRIFT]
            kb = params[i, S_ACTIVE_BURST]
            pl = 1.0 - wp.exp(-(kd + kb) * dt)
            if r < pl:
                s = SHRIMP_BURST
                if r * (kd + kb) < pl * kd:
                    s = SHRIMP_DRIFT
        elif s == SHRIMP_DRIFT:
            if r < 1.0 - wp.exp(-params[i, S_DRIFT_ACTIVE] * dt):
                s = SHRIMP_ACTIVE
        elif r < 1.0 - wp.exp(-params[i, S_BURST_ACTIVE] * dt):
            s = SHRIMP_ACTIVE
        swim_state[i] = s
        v = params[i, S_SPEED]
        if s == SHRIMP_DRIFT:
            v = v * params[i, S_DRIFT_FACTOR]
        elif s == SHRIMP_BURST:
            v = v * params[i, S_BURST_FACTOR]

        # ---- turning
        xi = wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng)) * (params[i, S_NOISE] * wp.sqrt(dt))
        if params[i, P_PHOTO] != 0.0:
            xi = xi + safe_normalize(fl.light - p) * (params[i, P_PHOTO] * dt)
        e = safe_normalize(e + xi - e * wp.dot(xi, e))

        # ---- limb beat
        ph = wave_phase[i] + TWO_PI * params[i, S_LIMB_RATE] * dt
        wave_phase[i] = ph - TWO_PI * wp.floor(ph / TWO_PI)

    u = flow_velocity(p, t, tk, fl, pr, stones)
    pn = confine(p + (e * v + u + wp.vec3(0.0, 0.0, params[i, P_BUOY])) * dt, tk, pr, margin)

    if v > 0.0:
        near = 1.05 * margin
        bt = tank_boundary(pn, tk)
        if bt[3] < near:
            e = bounce(e, wp.vec3(bt[0], bt[1], bt[2]))
        if tk.water_level - pn[2] < 0.6 * margin:           # confine keeps margin / 2 to the surface
            e = bounce(e, wp.vec3(0.0, 0.0, -1.0))
        if pr.active == 1:
            bp = probe_boundary(pn, pr)
            if bp[3] < near:
                e = bounce(e, wp.vec3(bp[0], bp[1], bp[2]))

    if pr.active == 1:
        q0 = to_probe(p - pr.origin_prev, pr)
        q1 = to_probe(pn - pr.origin, pr)
        if wp.abs(q1[0]) < 0.5 * pr.gap and wp.abs(q1[1]) < 0.5 * pr.win_w:
            if (q0[2] > 0.0 and q1[2] <= 0.0) or (q0[2] <= 0.0 and q1[2] > 0.0):
                wp.atomic_add(counters, 0, 1)
    pos_out[i] = pn
    head_out[i] = e
    speed[i] = v


@wp.kernel
def particles_step(
    ppos: wp.array(dtype=wp.vec3), pdir: wp.array(dtype=wp.vec3),
    pswim: wp.array(dtype=float), pvert: wp.array(dtype=float), pdiff: wp.array(dtype=float),
    tk: TankParams, fl: FlowParams, pr: ProbeParams, stones: wp.array(dtype=wp.vec3),
    t: float, dt: float, seed: int, half: wp.vec3,
):
    """Prey, debris and bubbles live in a periodic box that travels with the probe window.

    Particles above the water (probe parked or entering) stand still and are never drawn. They keep
    the box evenly filled, so the window meets the configured density as soon as it is submerged."""
    i = wp.tid()
    p = ppos[i]
    rng = wp.rand_init(seed, i)
    u = flow_velocity(p, t, tk, fl, pr, stones)
    d = pdir[i]
    D = pdiff[i]
    if D > 0.0:
        xi = wp.vec3(wp.randn(rng), wp.randn(rng), wp.randn(rng))
        d = safe_normalize(d + (xi - d * wp.dot(xi, d)) * wp.sqrt(2.0 * D * dt))
    pn = p
    if p[2] < tk.water_level:
        pn = p + (u + d * pswim[i] + wp.vec3(0.0, 0.0, pvert[i])) * dt
    q = to_probe(pn - pr.origin, pr)
    qx = q[0]
    qy = q[1]
    qz = q[2]
    if wp.abs(qz) > half[2]:
        qz = qz - wp.sign(qz) * 2.0 * half[2]
        qx = wp.randf(rng, -half[0], half[0])
        qy = wp.randf(rng, -half[1], half[1])
    if wp.abs(qx) > half[0]:
        qx = qx - wp.sign(qx) * 2.0 * half[0]
    if wp.abs(qy) > half[1]:
        qy = qy - wp.sign(qy) * 2.0 * half[1]
    pn = pr.origin + pr.ax * qx + pr.ay * qy + pr.az * qz
    ppos[i] = pn
    pdir[i] = d


@wp.kernel
def sample_flow(points: wp.array(dtype=wp.vec3), t: float, tk: TankParams, fl: FlowParams,
                pr: ProbeParams, stones: wp.array(dtype=wp.vec3), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = flow_velocity(points[i], t, tk, fl, pr, stones)


@wp.kernel
def sample_boundary(points: wp.array(dtype=wp.vec3), tk: TankParams, out: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    out[i] = tank_boundary(points[i], tk)
