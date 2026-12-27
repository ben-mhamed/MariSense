"""Settings shown in the MariSense sidebar (window-manager properties, not saved in the .blend)."""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

from ..core import config

_ENUM_CACHE: dict[str, list] = {}       # Blender needs the enum item lists kept alive


def _items(kind: str):
    def fn(self, context):
        names = config.list_presets(kind)
        _ENUM_CACHE[kind] = [(n, n.replace("_", " "), "") for n in names] or [("", "(none)", "")]
        return _ENUM_CACHE[kind]
    return fn


def _run_changed(self, context):
    """Load the preset's tank / cohort / protocol values into the override fields."""
    try:
        d = config.load_run_dict(self.run_preset)
    except Exception:          # noqa: BLE001 - a broken preset must not break the UI
        return
    self.tank = d.get("tank", self.tank)
    if d.get("cohorts"):
        c = d["cohorts"][0]
        self.species = c["species"]
        self.dph_min, self.dph_max = float(c["dph"][0]), float(c["dph"][1])
        self.density = float(c["density_per_l"])
    self.seed = int(d.get("seed", 0))
    try:
        sc = config.load_scenario(d)
    except Exception:          # noqa: BLE001
        return
    if sc.probe and isinstance(sc.probe[1], config.ProbeRigConfig):
        pc = sc.probe[1].protocol
        self.speed_cm_s = pc.speed * 100.0
        self.passes = pc.passes_per_position
    pt = sc.run.particles
    self.rotifer_per_ml, self.artemia_per_ml = pt.rotifer_per_ml, pt.artemia_per_ml
    self.debris_per_ml, self.bubble_per_ml = pt.debris_per_ml, pt.bubble_per_ml
    self.probe_samples, self.camera_samples = sc.run.render.probe_samples, sc.run.render.camera_samples


class MS_Props(bpy.types.PropertyGroup):
    run_preset: EnumProperty(name="Run", items=_items("runs"), update=_run_changed,
                             description="Run preset (configs/runs)")
    use_overrides: BoolProperty(name="Override preset", default=False,
                                description="Use the tank, cohort and seed below instead of the preset's")
    tank: EnumProperty(name="Tank", items=_items("tanks"))
    species: EnumProperty(name="Species", items=_items("species"))
    dph_min: FloatProperty(name="DPH min", default=8.0, min=0.0, max=120.0, step=100)
    dph_max: FloatProperty(name="DPH max", default=12.0, min=0.0, max=120.0, step=100)
    density: FloatProperty(name="Density (/L)", default=50.0, min=0.0, soft_max=500.0)
    seed: IntProperty(name="Seed", default=42, min=0)

    protocol_enabled: BoolProperty(name="Measuring cycle", default=True,
                                   description="Run the Diapason protocol (otherwise manual position/depth)")
    loop_protocol: BoolProperty(name="Loop", default=True)
    speed_cm_s: FloatProperty(name="Speed (cm/s)", default=3.0, min=0.1, max=20.0)
    passes: IntProperty(name="Passes / position", default=2, min=1, max=50)
    manual_position: IntProperty(name="Position", default=1, min=1, max=10)
    manual_depth: FloatProperty(name="Depth (m)", default=0.3, min=0.0, max=5.0, step=1)

    time_scale: FloatProperty(name="Time scale", default=1.0, min=0.05, max=20.0,
                              description="Simulated seconds per wall-clock second")
    display_cap: IntProperty(name="Displayed larvae", default=40000, min=0, soft_max=500000,
                             description="0 = all; larvae near the probe are always shown")
    display_scale: FloatProperty(name="Display scale", default=1.0, min=0.1, max=50.0,
                                 description="Enlarge larvae in the viewport (renders always use 1)")
    show_particles: BoolProperty(name="Prey / debris / bubbles", default=True)

    use_particle_overrides: BoolProperty(name="Override particles", default=False)
    rotifer_per_ml: FloatProperty(name="Rotifers /mL", default=10.0, min=0.0, soft_max=100.0)
    artemia_per_ml: FloatProperty(name="Artemia /mL", default=0.0, min=0.0, soft_max=20.0)
    debris_per_ml: FloatProperty(name="Debris /mL", default=0.2, min=0.0, soft_max=20.0)
    bubble_per_ml: FloatProperty(name="Bubbles /mL", default=0.05, min=0.0, soft_max=10.0)

    probe_samples: IntProperty(name="Probe samples", default=32, min=1, max=4096)
    camera_samples: IntProperty(name="Camera samples", default=64, min=1, max=4096)
    output_dir: StringProperty(name="Output", default="//marisense_output", subtype="DIR_PATH")
    batch_seconds: FloatProperty(name="Duration (s)", default=0.0, min=0.0,
                                 description="0 = one full measuring cycle")
    batch_max_frames: IntProperty(name="Max frames", default=0, min=0, description="0 = no limit")


def register():
    # on the window manager: the settings follow the user when Build switches to the "MariSense" scene
    bpy.utils.register_class(MS_Props)
    bpy.types.WindowManager.marisense = bpy.props.PointerProperty(type=MS_Props)


def unregister():
    del bpy.types.WindowManager.marisense
    bpy.utils.unregister_class(MS_Props)
