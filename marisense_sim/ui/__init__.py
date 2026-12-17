"""Blender UI: sidebar panel, operators, viewport HUD."""
import bpy
from bpy.app.handlers import persistent

from . import operators, panel, props
from .state import STATE


@persistent
def _on_load(_dummy):
    STATE.running = False
    STATE.reset()


def register():
    props.register()
    for cls in operators.CLASSES + panel.CLASSES:
        bpy.utils.register_class(cls)
    panel.add_hud()
    if _on_load not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load)


def unregister():
    STATE.running = False
    if _on_load in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load)
    panel.remove_hud()
    for cls in reversed(operators.CLASSES + panel.CLASSES):
        bpy.utils.unregister_class(cls)
    props.unregister()
