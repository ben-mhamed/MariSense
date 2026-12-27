"""Scenario configuration: YAML files -> validated dataclasses.

Layout of the config directory (default: <repo>/configs, override with
MARISENSE_CONFIG_DIR):

    species/<name>.yaml   biology tables per species, indexed by DPH
    tanks/<name>.yaml     tank geometry, aeration, circulation, lighting
    rigs/<name>.yaml      sensor rigs: `type: probe` (Diapason), `type: chamber` (fixed) or `type: camera`
    runs/<name>.yaml      a scenario: tank + rigs + cohorts + densities + render settings

Unknown keys are rejected so that typos fail loudly instead of being ignored.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import types
import math
import typing
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return Path(os.environ.get("MARISENSE_CONFIG_DIR", REPO_ROOT / "configs"))


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------- loader

def _convert(value, tp, where):
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return from_dict(tp, value, where)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        inner = [a for a in args if a is not type(None)]
        return _convert(value, inner[0], where)
    if tp is typing.Any:
        return value
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where}: expected true/false, got {value!r}")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"{where}: expected a string, got {value!r}")
        return value
    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
            return tuple(_convert(v, a, f"{where}[{i}]") for i, (v, a) in enumerate(zip(value, args)))
        conv = [_convert(v, args[0], f"{where}[{i}]") for i, v in enumerate(value)]
        return tuple(conv) if origin is tuple else conv
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a mapping, got {value!r}")
        return {str(k): _convert(v, args[1], f"{where}.{k}") for k, v in value.items()}
    raise ConfigError(f"{where}: unsupported type {tp}")


def from_dict(cls, data: dict, where: str):
    hints = typing.get_type_hints(cls)
    fields = [f for f in dataclasses.fields(cls) if f.init]
    names = {f.name for f in fields}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(names)}")
    kwargs = {}
    for f in fields:
        if f.name in data:
            kwargs[f.name] = _convert(data[f.name], hints[f.name], f"{where}.{f.name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{where}: missing required key '{f.name}'")
    obj = cls(**kwargs)
    validate = getattr(obj, "validate", None)
    if validate is not None:
        validate(where)
    return obj


def to_dict(obj) -> dict:
    """Dataclass -> plain dict (tuples become lists) for YAML/JSON output."""
    def conv(v):
        if dataclasses.is_dataclass(v):
            return {f.name: conv(getattr(v, f.name)) for f in dataclasses.fields(v)}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        return v
    return conv(obj)


def _require(cond: bool, where: str, msg: str):
    if not cond:
        raise ConfigError(f"{where}: {msg}")


# --------------------------------------------------------------------------- tanks

TANK_SHAPES = ("cylindrical", "cylindroconical", "rectangular")


@dataclass
class TankConfig:
    name: str
    shape: str
    wall_height: float
    water_level: float                      # m above the lowest point of the tank
    radius: float = 0.0                     # cylindrical / cylindroconical
    length: float = 0.0                     # rectangular, along x
    width: float = 0.0                      # rectangular, along y
    cone_height: float = 0.0                # cylindroconical: cone from drain to wall
    drain_radius: float = 0.03
    screen_radius: float = 0.0              # central outlet screen (0 = none)
    screen_height: float = 0.0
    wall_color: tuple[float, float, float] = (0.05, 0.05, 0.06)
    air_stones: list[tuple[float, float, float]] = field(default_factory=list)
    plume_velocity: float = 0.12            # m/s, bubble-plume centreline
    plume_radius: float = 0.02              # m, plume width at the stone
    plume_spread: float = 0.10              # entrainment coefficient (width growth per m)
    circulation: float = 0.01               # m/s, peak horizontal circulation
    turbulence: float = 0.003               # m/s, curl-noise amplitude
    turbulence_length: float = 0.08         # m
    turbulence_time: float = 4.0            # s
    light_position: tuple[float, float, float] = (0.0, 0.0, 2.5)
    light_power: float = 400.0              # W (Blender area light)
    light_size: float = 1.0                 # m
    water_tint: tuple[float, float, float] = (0.80, 0.93, 0.85)  # RGB transmittance over 1 m
    water_scattering: float = 0.3           # 1/m (visible light, top cameras)
    surface_ripple_mm: float = 0.6          # rms ripple height

    def validate(self, where):
        _require(self.shape in TANK_SHAPES, where, f"shape must be one of {TANK_SHAPES}")
        _require(0 < self.water_level <= self.wall_height, where, "need 0 < water_level <= wall_height")
        if self.shape == "rectangular":
            _require(self.length > 0 and self.width > 0, where, "rectangular tank needs length and width")
        else:
            _require(self.radius > 0, where, "round tank needs radius")
        if self.shape == "cylindroconical":
            _require(0 < self.cone_height < self.water_level, where, "need 0 < cone_height < water_level")
            _require(0 <= self.drain_radius < self.radius, where, "need drain_radius < radius")
        for i, s in enumerate(self.air_stones):
            _require(0 <= s[2] < self.water_level, f"{where}.air_stones[{i}]", "stone must be under water")


# --------------------------------------------------------------------------- species

SPECIES_KINDS = ("larva", "rod", "shrimp")

# Tables indexed by `dph`; required for kind=larva, optional (zeros) for the other kinds.
SPECIES_TABLES = (
    "body_depth", "eye_diameter", "yolk_length", "yolk_depth", "oil_diameter_mm",
    "fin_fold", "pigment_spots",
    "bout_speed_bl", "bout_duration_s", "bout_interval_s", "coast_tau_s", "turn_sigma_deg",
    "stride", "tail_amplitude_deg", "escape_speed_bl", "buoyancy_mm_s",
    "depth_preference", "depth_spread", "phototaxis", "rheotaxis", "startle_threshold",
    "strike_rate",
)


@dataclass
class ShrimpSwimConfig:
    """Three-state swimming of shrimp larvae (active, drift, burst), from Shrimp_Simulator."""
    speed_mm_s: float = 5.0                 # active swimming: normal distribution over the larvae
    speed_std_mm_s: float = 1.5
    speed_range_mm_s: tuple[float, float] = (1.0, 10.0)
    drift_speed_factor: float = 0.1         # speed relative to active swimming
    burst_speed_factor: float = 3.0
    active_to_drift: float = 0.4            # transition rates, 1/s
    drift_to_active: float = 0.8
    active_to_burst: float = 0.05
    burst_to_active: float = 2.0
    directional_noise: float = 0.7          # rad / sqrt(s)
    phototaxis: float = 0.0                 # 1/s, turning towards the lamp
    vertical_drift_mm_s: float = 0.0
    limb_cycle_s: float = 1.0               # duration of the stored pose cycle
    limb_cycle_cv: float = 0.10

    def validate(self, where):
        _require(0 <= self.speed_range_mm_s[0] <= self.speed_range_mm_s[1], where, "speed_range_mm_s: [min, max]")
        _require(min(self.active_to_drift, self.drift_to_active, self.active_to_burst, self.burst_to_active) >= 0,
                 where, "transition rates must be >= 0")
        _require(self.limb_cycle_s > 0, where, "limb_cycle_s > 0")


@dataclass
class SpeciesConfig:
    name: str
    dph: list[float]
    length_mm: list[float]
    latin: str = ""
    kind: str = "larva"
    length_cv: float = 0.08
    # morphology (relative to total length unless noted)
    body_depth: list[float] | None = None
    eye_diameter: list[float] | None = None
    yolk_length: list[float] | None = None
    yolk_depth: list[float] | None = None
    oil_diameter_mm: list[float] | None = None
    fin_fold: list[float] | None = None
    pigment_spots: list[float] | None = None
    # swimming
    bout_speed_bl: list[float] | None = None
    bout_duration_s: list[float] | None = None
    bout_interval_s: list[float] | None = None
    bout_interval_cv: float = 0.6
    coast_tau_s: list[float] | None = None
    turn_sigma_deg: list[float] | None = None
    stride: list[float] | None = None
    tail_amplitude_deg: list[float] | None = None
    escape_speed_bl: list[float] | None = None
    buoyancy_mm_s: list[float] | None = None
    # behaviour
    depth_preference: list[float] | None = None   # 0 = surface, 1 = bottom
    depth_spread: list[float] | None = None
    phototaxis: list[float] | None = None
    rheotaxis: list[float] | None = None
    startle_threshold: list[float] | None = None  # 1/s fluid deformation rate
    startle_rate: float = 30.0
    strike_rate: list[float] | None = None        # S-strikes per second
    # developmental events
    eye_pigmentation_dph: float = 3.0
    mouth_opening_dph: float = 3.0
    swim_bladder_dph: tuple[float, float] = (5.0, 12.0)
    swim_bladder_success: float = 0.85
    flexion_dph: tuple[float, float] = (16.0, 25.0)
    schooling_dph: float = 35.0
    dead_sink_mm_s: float = 1.0
    # kind = rod (nylon phantoms)
    rod_diameter_mm: float = 0.25
    rod_sink_mm_s: float = 0.5
    # kind = shrimp (one imported body per developmental stage)
    mesh: str = ""                                # assets/shrimp/<mesh>.npz
    swim: ShrimpSwimConfig = field(default_factory=ShrimpSwimConfig)

    def validate(self, where):
        _require(self.kind in SPECIES_KINDS, where, f"kind must be one of {SPECIES_KINDS}")
        n = len(self.dph)
        _require(n >= 1, where, "dph table is empty")
        _require(all(b > a for a, b in zip(self.dph, self.dph[1:])), where, "dph must be strictly increasing")
        _require(len(self.length_mm) == n, where, "length_mm must have the same length as dph")
        _require(self.kind != "shrimp" or bool(self.mesh), where, "kind shrimp needs `mesh`")
        for name in SPECIES_TABLES:
            tab = getattr(self, name)
            if tab is None:
                _require(self.kind != "larva", where, f"missing table '{name}' (required for larvae)")
            else:
                _require(len(tab) == n, where, f"table '{name}' has {len(tab)} values, dph has {n}")


# --------------------------------------------------------------------------- rigs

@dataclass
class SensorConfig:
    bit_depth: int = 10
    full_well_e: float = 10000.0
    read_noise_e: float = 3.0
    background_level: float = 0.8      # unobstructed background as fraction of full scale
    prnu: float = 0.005                # pixel response non-uniformity (fraction)
    vignetting: float = 0.04           # brightness loss in the corners (fraction)
    gain_jitter: float = 0.02          # frame-to-frame illumination jitter (fraction)
    encoding: str = "linear"           # linear | srgb (8-bit colour cameras)

    def validate(self, where):
        _require(self.encoding in ("linear", "srgb"), where, "encoding must be linear or srgb")
        _require(1 <= self.bit_depth <= 16, where, "bit_depth in 1..16")


@dataclass
class ProbeMountConfig:
    rim_angle_deg: float = 90.0        # where the rim clamp sits (round tanks); side for rectangles
    arm_length: float = 0.45
    arm_angles_deg: list[float] = field(default_factory=lambda: [-35.0, 0.0, 35.0])
    head_yaw_offset_deg: float = 90.0  # optical axis relative to the arm direction
    positions: list[tuple[float, float]] | None = None   # explicit xy positions (overrides the arm)


@dataclass
class ProtocolConfig:
    enabled: bool = True
    speed: float = 0.03                # m/s carriage speed
    accel: float = 0.2                 # m/s^2
    top_depth: float = 0.05            # window-centre depth at the top of a pass
    bottom_clearance: float = 0.10     # prong bottom above the tank floor
    passes_per_position: int = 2       # 2 = down + up
    swing_time_s: float = 4.0
    pause_depth_frac: float = 0.5      # behaviour pause on the first descent (0 = none)
    pause_s: float = 10.0
    start_delay_s: float = 2.0
    park_height: float = 0.10          # window centre above the water when parked
    loop: bool = False

    def validate(self, where):
        _require(self.speed > 0 and self.accel > 0, where, "speed and accel must be > 0")
        _require(self.passes_per_position >= 1, where, "passes_per_position >= 1")


@dataclass
class ShadowRigConfig:
    """Shadowgraph optics and sensor, shared by the dip probe and the fixed chamber."""
    type: str
    name: str
    gap: float = 0.040                                   # optical path through the water
    window: tuple[float, float] = (0.060, 0.030)        # width (y), height (z)
    pixel_size: float = 41.0e-6
    resolution: tuple[int, int] = (1456, 728)
    numerical_aperture: float = 0.0026
    source_divergence: float = 0.012                     # rad, Gaussian angular profile
    fps: float = 20.0
    strobe_s: float = 50.0e-6
    wavelength_nm: float = 850.0
    water_absorption_per_m: float = 4.3
    turbidity_per_m: float = 0.0
    window_fouling: float = 0.0                          # 0..1 coverage of absorbing specks
    sensor: SensorConfig = field(default_factory=SensorConfig)

    def validate(self, where):
        _require(self.gap > 0 and self.window[0] > 0 and self.window[1] > 0, where, "bad window/gap")
        fov = (self.resolution[0] * self.pixel_size, self.resolution[1] * self.pixel_size)
        for k in (0, 1):
            _require(abs(fov[k] - self.window[k]) / self.window[k] < 0.15, where,
                     f"resolution x pixel_size ({fov[k]*1e3:.1f} mm) does not match window ({self.window[k]*1e3:.1f} mm)")


@dataclass
class ProbeRigConfig(ShadowRigConfig):
    prong: tuple[float, float, float] = (0.035, 0.080, 0.200)   # thickness, depth, height
    cap: tuple[float, float, float] = (0.110, 0.080, 0.060)     # width, depth, height
    window_center_height: float = 0.045                 # above the prong bottom
    dipole_radius: float = 0.03
    mount: ProbeMountConfig = field(default_factory=ProbeMountConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)

    def validate(self, where):
        _require(self.type == "probe", where, "type must be 'probe'")
        super().validate(where)


@dataclass
class ChamberRigConfig(ShadowRigConfig):
    """Fixed chamber: camera window in front, light panel behind, open at the top and the bottom.
    The inner volume is gap x window; the camera looks along the horizontal direction `yaw_deg`."""
    center: tuple[float, float, float] = (0.5, 0.0, 0.3)        # tank coordinates
    yaw_deg: float = 90.0
    wall_thickness: float = 0.003
    through_flow_mm_s: float = 5.0     # mean upward speed of the water inside (renews the sample)

    def validate(self, where):
        _require(self.type == "chamber", where, "type must be 'chamber'")
        _require(self.wall_thickness > 0, where, "wall_thickness > 0")
        super().validate(where)


@dataclass
class CameraRigConfig:
    type: str
    name: str
    placement: str = "top"                               # top | inwater
    height_above_surface: float = 1.0                    # placement=top
    xy: tuple[float, float] = (0.0, 0.0)                 # placement=top
    position: tuple[float, float, float] | None = None   # placement=inwater (tank coordinates)
    look_at: tuple[float, float, float] | None = None
    lens_mm: float = 6.0
    sensor_width_mm: float = 7.2
    resolution: tuple[int, int] = (1920, 1200)
    fps: float = 2.0
    exposure_s: float = 0.004
    sensor: SensorConfig = field(default_factory=lambda: SensorConfig(bit_depth=8, full_well_e=6000.0,
                                                                         encoding="srgb"))

    def validate(self, where):
        _require(self.type == "camera", where, "type must be 'camera'")
        _require(self.placement in ("top", "inwater"), where, "placement must be top or inwater")
        if self.placement == "inwater":
            _require(self.position is not None, where, "inwater camera needs position")


RigConfig = ProbeRigConfig | ChamberRigConfig | CameraRigConfig


# --------------------------------------------------------------------------- runs

@dataclass
class CohortConfig:
    species: str
    dph: tuple[float, float]
    density_per_l: float

    def validate(self, where):
        _require(self.dph[0] <= self.dph[1], where, "dph must be [min, max]")
        _require(self.density_per_l >= 0, where, "density_per_l >= 0")


@dataclass
class PatchinessConfig:
    sigma: float = 0.5           # std of the log-density field
    length_m: float = 0.25       # correlation length


@dataclass
class ParticlesConfig:
    rotifer_per_ml: float = 10.0
    artemia_per_ml: float = 0.0
    debris_per_ml: float = 0.2
    bubble_per_ml: float = 0.05


@dataclass
class SimConfig:
    dt: float = 0.005
    warmup_s: float = 20.0
    device: str = "auto"          # auto | cuda | cpu
    max_larvae: int = 2_000_000


@dataclass
class RenderConfig:
    output: str = "output"
    duration_s: float = 0.0       # 0 = full probe protocol (or 10 s without a probe)
    probe_every: int = 1          # render every n-th probe frame
    probe_samples: int = 32
    camera_samples: int = 64
    camera_denoise: bool = False
    max_frames: int = 0           # 0 = no limit (per rig)
    only_imaging: bool = True     # probe: render only while descending/ascending/pausing under water
    min_visible: float = 0.3      # probe labels: larvae with a smaller visible fraction get no box
    tile: tuple[int, int] = (0, 0)     # also cut every probe image into tiles of this width x height, px (0, 0 = no)
    tile_overlap: int = 120       # least overlap of neighbouring tiles, px: more than the largest larva
    tile_count: int = 0           # > 0: save only this many tiles of each image, at random places that do not
                                  # overlap, as the probe images of the run; the full image is not kept

    def validate(self, where):
        _require(0.0 <= self.min_visible <= 1.0, where, "min_visible in [0, 1]")
        _require(tuple(self.tile) == (0, 0) or 0 <= self.tile_overlap < min(self.tile), where,
                 "tile sizes > tile_overlap >= 0 (or tile [0, 0])")
        _require(self.tile_count >= 0 and (self.tile_count == 0 or min(self.tile) > 0), where,
                 "tile_count >= 0, and a tile size with it")


@dataclass
class RunConfig:
    seed: int
    tank: str
    rigs: list[str]
    cohorts: list[CohortConfig]
    name: str = ""
    dead_fraction: float = 0.02
    patchiness: PatchinessConfig = field(default_factory=PatchinessConfig)
    particles: ParticlesConfig = field(default_factory=ParticlesConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    protocol: dict[str, typing.Any] | None = None   # overrides of the probe protocol
    mount: dict[str, typing.Any] | None = None      # overrides of the probe mount
    render: RenderConfig = field(default_factory=RenderConfig)

    def validate(self, where):
        _require(len(self.rigs) >= 1, where, "at least one rig")
        _require(len(self.cohorts) >= 1, where, "at least one cohort")
        _require(0.0 <= self.dead_fraction < 1.0, where, "dead_fraction in [0, 1)")


@dataclass
class Scenario:
    """A run with every referenced file resolved."""
    run: RunConfig
    tank: TankConfig
    species: dict[str, SpeciesConfig]
    rigs: dict[str, RigConfig]

    @property
    def probe(self) -> tuple[str, ShadowRigConfig] | None:
        """The shadowgraph device of the run: the dip probe or the fixed chamber."""
        for name, rig in self.rigs.items():
            if isinstance(rig, ShadowRigConfig):
                return name, rig
        return None

    @property
    def cameras(self) -> dict[str, CameraRigConfig]:
        return {n: r for n, r in self.rigs.items() if isinstance(r, CameraRigConfig)}


# --------------------------------------------------------------------------- file access

def _read_yaml(path: Path) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def list_presets(kind: str, root: Path | None = None) -> list[str]:
    folder = (root or config_dir()) / kind
    return sorted(p.stem for p in folder.glob("*.yaml"))


def preset_path(kind: str, name: str, root: Path | None = None) -> Path:
    return (root or config_dir()) / kind / f"{name}.yaml"


def load_tank(name: str, root: Path | None = None) -> TankConfig:
    path = preset_path("tanks", name, root)
    return from_dict(TankConfig, _read_yaml(path), str(path))


def load_species(name: str, root: Path | None = None) -> SpeciesConfig:
    path = preset_path("species", name, root)
    return from_dict(SpeciesConfig, _read_yaml(path), str(path))


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_rig(name: str, root: Path | None = None, overrides: dict | None = None) -> RigConfig:
    path = preset_path("rigs", name, root)
    data = _read_yaml(path)
    if overrides:
        data = _merge(data, overrides)
    kind = data.get("type")
    if kind == "probe":
        return from_dict(ProbeRigConfig, data, str(path))
    if kind == "chamber":
        return from_dict(ChamberRigConfig, data, str(path))
    if kind == "camera":
        return from_dict(CameraRigConfig, data, str(path))
    raise ConfigError(f"{path}: type must be 'probe', 'chamber' or 'camera', got {kind!r}")


def load_run_dict(name_or_path: str | Path, root: Path | None = None) -> dict:
    p = Path(name_or_path)
    if p.suffix not in (".yaml", ".yml"):
        p = preset_path("runs", str(name_or_path), root)
    return _read_yaml(p)


def load_scenario(run: str | Path | dict, root: Path | None = None) -> Scenario:
    """Load a run preset (name), a run file (path) or a run dict and resolve its references."""
    if isinstance(run, dict):
        data, where = run, "run"
    else:
        data = load_run_dict(run, root)
        where = str(run)
    rc = from_dict(RunConfig, data, where)
    tank = load_tank(rc.tank, root)
    species = {}
    for c in rc.cohorts:
        if c.species not in species:
            species[c.species] = load_species(c.species, root)
    rigs = {}
    for r in rc.rigs:
        over = {}
        if rc.protocol:
            over["protocol"] = rc.protocol
        if rc.mount:
            over["mount"] = rc.mount
        rig = load_rig(r, root)
        if isinstance(rig, ProbeRigConfig) and over:
            rig = load_rig(r, root, over)
        rigs[r] = rig
    n_probes = sum(isinstance(r, ShadowRigConfig) for r in rigs.values())
    _require(n_probes <= 1, where, "at most one probe or chamber rig per run")
    for r in rigs.values():
        if isinstance(r, ShadowRigConfig):
            _require(all(t <= n for t, n in zip(rc.render.tile, r.resolution)), where,
                     f"render.tile not larger than the image {tuple(r.resolution)}")
            if rc.render.tile_count:
                fit = math.prod(n // t for t, n in zip(rc.render.tile, r.resolution))
                _require(rc.render.tile_count <= fit, where, f"render.tile_count at most {fit} for this image")
    return Scenario(run=rc, tank=tank, species=species, rigs=rigs)
