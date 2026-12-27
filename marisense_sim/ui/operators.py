"""Operators: build, run (modal, live viewport), views, single-frame renders, batch jobs."""
from __future__ import annotations

import copy
import subprocess
import time
from datetime import datetime
from pathlib import Path

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from .. import REPO_ROOT
from ..core import config
from .state import STATE

STEP_BUDGET_S = 0.025          # wall time spent stepping per viewport tick


def props(context):
    return context.window_manager.marisense


def output_root(p) -> Path:
    path = p.output_dir
    if path.startswith("//") and not bpy.data.filepath:
        return REPO_ROOT / "output"
    return Path(bpy.path.abspath(path))


def scenario_dict(p) -> dict:
    """Run preset + sidebar overrides -> run dict (what Build and Batch use)."""
    d = copy.deepcopy(config.load_run_dict(p.run_preset))
    if p.use_overrides:
        d["tank"] = p.tank
        d["cohorts"] = [{"species": p.species, "dph": [min(p.dph_min, p.dph_max), max(p.dph_min, p.dph_max)],
                         "density_per_l": p.density}]
        d["seed"] = p.seed
    proto = dict(d.get("protocol") or {})
    # segments are always built; the sidebar switches protocol <-> manual at run time
    proto.update(enabled=True, loop=p.loop_protocol, speed=p.speed_cm_s / 100.0, passes_per_position=p.passes)
    d["protocol"] = proto
    if p.use_particle_overrides:
        d["particles"] = {"rotifer_per_ml": p.rotifer_per_ml, "artemia_per_ml": p.artemia_per_ml,
                          "debris_per_ml": p.debris_per_ml, "bubble_per_ml": p.bubble_per_ml}
    r = dict(d.get("render") or {})
    r.update(probe_samples=p.probe_samples, camera_samples=p.camera_samples)
    d["render"] = r
    return d


def redraw_views(context):
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in ("VIEW_3D", "IMAGE_EDITOR"):
                area.tag_redraw()


def apply_display(p):
    live = STATE.live
    live.display_cap = p.display_cap
    live.display_scale = p.display_scale
    live.show_particles = p.show_particles


def apply_probe_mode(p):
    sim = STATE.sim
    if sim.probe is None:
        return
    if p.protocol_enabled:
        if sim.manual is not None or sim.protocol_t0 is None:
            sim.start_protocol()
    else:
        sim.set_manual_probe(p.manual_position - 1, p.manual_depth)


def show_image(context, path: Path):
    name = path.name
    img = bpy.data.images.get(name)
    if img is not None and img.filepath == str(path):
        img.reload()
    else:
        img = bpy.data.images.load(str(path), check_existing=False)
        img.name = name
    for area in context.screen.areas:
        if area.type == "IMAGE_EDITOR":
            area.spaces.active.image = img
            break
    return img


class MS_OT_build(Operator):
    bl_idname = "marisense.build"
    bl_label = "Build"
    bl_description = "Create the tank, larvae, probe and cameras from the selected run and overrides"

    def execute(self, context):
        from ..bridge.live import LiveView
        from ..bridge.scene import SceneBuilder
        from ..core.sim import Simulation
        p = props(context)
        STATE.running = False
        try:
            d = scenario_dict(p)
            sc = config.load_scenario(d)
        except config.ConfigError as e:
            self.report({"ERROR"}, f"Config: {e}")
            return {"CANCELLED"}
        t0 = time.perf_counter()
        sim = Simulation(sc)
        if sc.run.sim.warmup_s > 0:
            sim.warmup(sc.run.sim.warmup_s)
        builder = SceneBuilder(sim).build()
        STATE.reset()
        STATE.sim, STATE.builder, STATE.scenario = sim, builder, d
        STATE.live = LiveView(builder, sim)
        apply_display(p)
        apply_probe_mode(p)
        STATE.live.push()
        context.window.scene = builder.scene
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.clip_start = 0.0002
                space.clip_end = 200.0
                space.shading.type = "SOLID"
                space.shading.color_type = "MATERIAL"
                space.shading.show_backface_culling = True     # tank walls: see-through cutaway
        bpy.ops.marisense.view(mode="OVERVIEW")
        dt = time.perf_counter() - t0
        warn = sim.probe.warnings if sim.probe is not None else []
        self.report({"WARNING" if warn else "INFO"},
                    f"{sim.n} larvae in '{sc.tank.name}' ({dt:.1f} s)" + (f" | {'; '.join(warn)}" if warn else ""))
        return {"FINISHED"}


class MS_OT_run(Operator):
    bl_idname = "marisense.run"
    bl_label = "Run / Pause"
    bl_description = "Run the simulation live in the viewport (Esc or the button again to pause)"

    def invoke(self, context, event):
        if STATE.running:
            STATE.running = False
            return {"CANCELLED"}
        if not STATE.ready:
            if bpy.ops.marisense.build() != {"FINISHED"}:
                return {"CANCELLED"}
        STATE.running = True
        apply_probe_mode(props(context))
        self._last = time.perf_counter()
        self._fps_t, self._frames, self._sim_t0 = self._last, 0, STATE.sim.t
        wm = context.window_manager
        self._timer = wm.event_timer_add(1.0 / 30.0, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC" or not STATE.running or not STATE.ready:
            return self._finish(context)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        p = props(context)
        sim = STATE.sim
        now = time.perf_counter()
        target = sim.t + min(now - self._last, 0.1) * p.time_scale
        self._last = now
        apply_probe_mode(p)
        t_end = now + STEP_BUDGET_S
        while sim.t < target - 0.5 * sim.dt and time.perf_counter() < t_end:
            sim.step()
        apply_display(p)
        STATE.live.push()
        self._frames += 1
        if now - self._fps_t > 1.0:
            STATE.wall_fps = self._frames / (now - self._fps_t)
            STATE.realtime = (sim.t - self._sim_t0) / (now - self._fps_t)
            self._fps_t, self._frames, self._sim_t0 = now, 0, sim.t
        redraw_views(context)
        return {"PASS_THROUGH"}

    def _finish(self, context):
        STATE.running = False
        context.window_manager.event_timer_remove(self._timer)
        redraw_views(context)
        return {"CANCELLED"}


class MS_OT_reset(Operator):
    bl_idname = "marisense.reset"
    bl_label = "Reset"
    bl_description = "Rebuild with the current settings (same seed = same initial state)"

    def execute(self, context):
        return bpy.ops.marisense.build()


class MS_OT_restart_cycle(Operator):
    bl_idname = "marisense.restart_cycle"
    bl_label = "Restart cycle"
    bl_description = "Start the measuring cycle again from the parked position"

    @classmethod
    def poll(cls, context):
        return STATE.ready and STATE.sim.probe is not None

    def execute(self, context):
        STATE.sim.start_protocol()
        STATE.live.push()
        return {"FINISHED"}


class MS_OT_view(Operator):
    bl_idname = "marisense.view"
    bl_label = "View"
    mode: EnumProperty(items=[("OVERVIEW", "Overview", "Whole tank"), ("TOP", "Top camera", "Colour camera"),
                              ("PROBE", "Probe / chamber", "Through the Diapason gap or the chamber (orthographic, as the sensor)")])

    @classmethod
    def poll(cls, context):
        return STATE.ready

    def execute(self, context):
        b = STATE.builder
        cam = {"OVERVIEW": b.overview, "TOP": next(iter(b.cam_objects.values()), None),
               "PROBE": getattr(b, "probe_view", None)}[self.mode]
        if cam is None:
            self.report({"WARNING"}, "This run has no such camera")
            return {"CANCELLED"}
        b.scene.camera = cam
        if self.mode == "PROBE":
            cfg = STATE.sim.probe.cfg
            b.scene.render.resolution_x, b.scene.render.resolution_y = cfg.resolution
        elif self.mode == "TOP":
            cfg = next(iter(STATE.sim.cameras.values())).cfg
            b.scene.render.resolution_x, b.scene.render.resolution_y = cfg.resolution
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.region_3d.view_perspective = "CAMERA"
                area.tag_redraw()
        return {"FINISHED"}


class MS_OT_render_probe(Operator):
    bl_idname = "marisense.render_probe"
    bl_label = "Probe / chamber frame"
    bl_description = "Render the current shadow image (Cycles shadowgraph + sensor model)"

    @classmethod
    def poll(cls, context):
        return STATE.ready and STATE.sim.probe is not None

    def execute(self, context):
        from ..bridge.render import ProbeRenderer, configure_cycles
        p = props(context)
        if STATE.probe_renderer is None:
            STATE.probe_renderer = ProbeRenderer(STATE.builder, STATE.sim, samples=p.probe_samples)
        else:
            configure_cycles(STATE.builder.probe_scene, p.probe_samples)
        out = output_root(p) / "snapshots"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{STATE.sim.probe.folder}_t{STATE.sim.t:09.3f}.png"
        STATE.probe_renderer.render(str(path))
        show_image(context, path)
        self.report({"INFO"}, f"{STATE.probe_renderer.visible} larvae in view -> {path}")
        return {"FINISHED"}


class MS_OT_render_camera(Operator):
    bl_idname = "marisense.render_camera"
    bl_label = "Camera frame"
    bl_description = "Render the current colour-camera image (Cycles + sensor model)"

    @classmethod
    def poll(cls, context):
        return STATE.ready and bool(STATE.sim.cameras)

    def execute(self, context):
        from ..bridge.render import CameraRenderer
        p = props(context)
        out = output_root(p) / "snapshots"
        out.mkdir(parents=True, exist_ok=True)
        last = None
        for name in STATE.sim.cameras:
            r = STATE.cam_renderers.get(name)
            if r is None:
                r = STATE.cam_renderers[name] = CameraRenderer(STATE.builder, STATE.live, STATE.sim, name,
                                                               samples=p.camera_samples)
            r.samples = p.camera_samples
            last = out / f"{name}_t{STATE.sim.t:09.3f}.png"
            r.render(str(last))
        show_image(context, last)
        self.report({"INFO"}, f"-> {last}")
        return {"FINISHED"}


class MS_OT_batch(Operator):
    bl_idname = "marisense.batch"
    bl_label = "Batch render"
    bl_description = "Render a full sequence in a background Blender process (output folder + job.log)"

    def execute(self, context):
        import yaml
        p = props(context)
        if STATE.batch is not None and STATE.batch.poll() is None:
            self.report({"WARNING"}, "A batch job is already running")
            return {"CANCELLED"}
        try:
            d = scenario_dict(p)
            config.load_scenario(d)
        except config.ConfigError as e:
            self.report({"ERROR"}, f"Config: {e}")
            return {"CANCELLED"}
        out = output_root(p) / f"{d.get('name', 'run')}_{datetime.now():%Y%m%d_%H%M%S}"
        out.mkdir(parents=True, exist_ok=True)
        run_file = out / "run.yaml"
        run_file.write_text(yaml.safe_dump(d, sort_keys=False))
        cmd = [bpy.app.binary_path, "-b", "--factory-startup", "-P", str(REPO_ROOT / "jobs" / "render_job.py"),
               "--", "--run", str(run_file), "--out", str(out)]
        if p.batch_seconds > 0:
            cmd += ["--seconds", f"{p.batch_seconds:g}"]
        if p.batch_max_frames > 0:
            cmd += ["--max-frames", str(p.batch_max_frames)]
        log = open(out / "job.log", "w")
        STATE.batch = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
        STATE.batch_out = str(out)
        self.report({"INFO"}, f"Batch job started (pid {STATE.batch.pid}) -> {out}")
        return {"FINISHED"}


class MS_OT_batch_stop(Operator):
    bl_idname = "marisense.batch_stop"
    bl_label = "Stop batch"

    @classmethod
    def poll(cls, context):
        return STATE.batch is not None and STATE.batch.poll() is None

    def execute(self, context):
        STATE.batch.terminate()
        self.report({"INFO"}, "Batch job stopped")
        return {"FINISHED"}


CLASSES = (MS_OT_build, MS_OT_run, MS_OT_reset, MS_OT_restart_cycle, MS_OT_view, MS_OT_render_probe,
           MS_OT_render_camera, MS_OT_batch, MS_OT_batch_stop)
