"""MariSense larva simulator: Blender add-on + standalone simulation core.

    core/    simulation, geometry and configuration (NumPy + NVIDIA Warp, no Blender)
    bridge/  Blender scene building, live viewport updates and Cycles rendering
    ui/      sidebar panel, operators and HUD
"""
import sys
import warnings
from pathlib import Path

# Blender runs with flush-to-zero enabled; NumPy then warns about float subnormals on import
warnings.filterwarnings("ignore", message="The value of the smallest subnormal")

bl_info = {
    "name": "MariSense larva simulator",
    "author": "MariSense",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar > MariSense",
    "description": "3D fish-larva simulator and synthetic image renderer",
    "category": "3D View",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
_VENDOR = REPO_ROOT / "vendor"
# appended, not prepended: Blender's own NumPy must win over anything in vendor/
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.append(str(_VENDOR))


def register():
    from .ui import register as _register
    _register()


def unregister():
    from .ui import unregister as _unregister
    _unregister()
