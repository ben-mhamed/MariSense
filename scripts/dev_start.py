"""Blender startup script: load the MariSense add-on from this repository (no install needed).

    blender --python scripts/dev_start.py
"""
import sys
from pathlib import Path

import bpy

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import marisense_sim  # noqa: E402

marisense_sim.register()


def _open_sidebar():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.show_region_ui = True
                space.clip_start = 0.0002
                for region in area.regions:
                    if region.type == "UI":
                        try:
                            region.active_panel_category = "MariSense"
                        except (AttributeError, TypeError):
                            pass
    return None


bpy.app.timers.register(_open_sidebar, first_interval=0.5)
