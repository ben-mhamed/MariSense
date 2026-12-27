"""Sidebar panel (3D Viewport > N > MariSense) and the viewport HUD."""
from __future__ import annotations

import blf
import bpy
from bpy.types import Panel

from .state import STATE


def status_lines() -> list[str]:
    if not STATE.ready or STATE.live is None:
        return []
    st = STATE.live.stats
    lines = [f"t = {st.get('t', 0.0):7.2f} s   larvae {st.get('larvae', 0):,} (shown {st.get('shown', 0):,})"]
    if "phase" in st:
        if st["phase"] == "fixed":
            lines.append(f"chamber: fixed, centre at depth {st['depth'] * 100:5.1f} cm")
        else:
            lines.append(f"probe: {st['phase']}  position {st['position']}  pass {max(st['pass_index'], 0)}  "
                         f"depth {st['depth'] * 100:5.1f} cm")
        lines.append(f"in window {st['in_slab']}   crossings {st['crossings']}   startles {st['startles']}")
    if STATE.running:
        lines.append(f"{STATE.wall_fps:4.1f} fps   x{STATE.realtime:.2f} realtime")
    return lines


class MS_PT_main(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MariSense"
    bl_label = "MariSense simulator"

    def draw(self, context):
        p = context.window_manager.marisense
        lay = self.layout
        lay.prop(p, "run_preset")
        box = lay.box()
        box.prop(p, "use_overrides")
        col = box.column(align=True)
        col.enabled = p.use_overrides
        col.prop(p, "tank")
        col.prop(p, "species")
        row = col.row(align=True)
        row.prop(p, "dph_min")
        row.prop(p, "dph_max")
        col.prop(p, "density")
        col.prop(p, "seed")
        row = lay.row(align=True)
        row.scale_y = 1.4
        row.operator("marisense.build", icon="SCENE_DATA")
        row.operator("marisense.run", text="Pause" if STATE.running else "Run",
                     icon="PAUSE" if STATE.running else "PLAY")
        row.operator("marisense.reset", text="", icon="FILE_REFRESH")
        if not STATE.ready:
            lay.label(text="First build compiles GPU kernels (~30 s)", icon="INFO")
        for line in status_lines():
            lay.label(text=line)


class MS_PT_probe(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MariSense"
    bl_label = "Diapason probe"
    bl_parent_id = "MS_PT_main"

    @classmethod
    def poll(cls, context):          # the fixed chamber has nothing to set
        return not (STATE.ready and STATE.sim.probe is not None and STATE.sim.probe.folder == "chamber")

    def draw(self, context):
        p = context.window_manager.marisense
        lay = self.layout
        row = lay.row(align=True)
        row.prop(p, "protocol_enabled")
        row.prop(p, "loop_protocol")
        col = lay.column(align=True)
        col.prop(p, "speed_cm_s")
        col.prop(p, "passes")
        col.label(text="Speed / passes / loop apply at Build", icon="INFO")
        lay.operator("marisense.restart_cycle", icon="LOOP_BACK")
        col = lay.column(align=True)
        col.enabled = not p.protocol_enabled
        col.prop(p, "manual_position")
        col.prop(p, "manual_depth")


class MS_PT_display(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MariSense"
    bl_label = "Display"
    bl_parent_id = "MS_PT_main"

    def draw(self, context):
        p = context.window_manager.marisense
        lay = self.layout
        col = lay.column(align=True)
        col.prop(p, "time_scale")
        col.prop(p, "display_cap")
        col.prop(p, "display_scale")
        col.prop(p, "show_particles")
        row = lay.row(align=True)
        for mode, label in (("OVERVIEW", "Tank"), ("TOP", "Top cam"), ("PROBE", "Probe / chamber")):
            row.operator("marisense.view", text=label).mode = mode


class MS_PT_render(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MariSense"
    bl_label = "Render"
    bl_parent_id = "MS_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        p = context.window_manager.marisense
        lay = self.layout
        box = lay.box()
        box.prop(p, "use_particle_overrides")
        col = box.column(align=True)
        col.enabled = p.use_particle_overrides
        for name in ("rotifer_per_ml", "artemia_per_ml", "debris_per_ml", "bubble_per_ml"):
            col.prop(p, name)
        col = lay.column(align=True)
        col.prop(p, "probe_samples")
        col.prop(p, "camera_samples")
        row = lay.row(align=True)
        row.operator("marisense.render_probe", icon="RENDER_STILL")
        row.operator("marisense.render_camera", icon="CAMERA_DATA")
        lay.separator()
        lay.prop(p, "output_dir")
        row = lay.row(align=True)
        row.prop(p, "batch_seconds")
        row.prop(p, "batch_max_frames")
        row = lay.row(align=True)
        row.operator("marisense.batch", icon="RENDER_ANIMATION")
        row.operator("marisense.batch_stop", text="", icon="CANCEL")
        if STATE.batch is not None:
            code = STATE.batch.poll()
            lay.label(text="batch: running" if code is None else f"batch: finished (exit {code})")
            lay.label(text=STATE.batch_out)


_HUD = None


def _draw_hud():
    if not STATE.ready or STATE.live is None or bpy.context.window_manager is None:
        return
    lines = status_lines()
    if not lines:
        return
    region = bpy.context.region
    font = 0
    blf.size(font, 13)
    blf.color(font, 1.0, 1.0, 1.0, 0.9)
    blf.enable(font, blf.SHADOW)
    blf.shadow(font, 3, 0.0, 0.0, 0.0, 0.8)
    y = 20 + 18 * (len(lines) - 1)          # bottom-left corner, clear of the header overlays
    for line in lines:
        blf.position(font, 20, y, 0)
        blf.draw(font, line)
        y -= 18
    blf.disable(font, blf.SHADOW)


def add_hud():
    global _HUD
    if _HUD is None:
        _HUD = bpy.types.SpaceView3D.draw_handler_add(_draw_hud, (), "WINDOW", "POST_PIXEL")


def remove_hud():
    global _HUD
    if _HUD is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_HUD, "WINDOW")
        _HUD = None


CLASSES = (MS_PT_main, MS_PT_probe, MS_PT_display, MS_PT_render)
