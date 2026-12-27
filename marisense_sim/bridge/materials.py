"""Cycles materials.

Every object that sits in the water uses its refractive index relative to sea water
(Cycles has no nested dielectrics): n_rel = n / n_water, n_water = 1.339 (seawater).
Water volumes: absorption colour = transmitted colour; coefficient = density * (1 - colour), 1/m.

IR set  : 850 nm shadowgraph inside the Diapason gap (grey, pure refraction + absorption).
RGB set : top / in-water colour cameras. Shadow rays see the surfaces as transparent, so
          lights reach the tank floor through the water surface and through larvae.
"""
from __future__ import annotations

import math

import bpy

from ..core.larva_geom import PART_NAMES

GAS_REL = 1.0 / 1.339       # gas bubble / swim bladder in water

# Organs are surface-only (no nested volumes: Cycles' volume stack overflows with dozens of
# overlapping organ volumes). Glass colour c gives transmission c^2 through a closed part;
# roughness spreads the refracted rays like the granular scattering of yolk / gut.

# part: (relative IOR, transmission through the part, roughness)
IR_PARTS = {
    "body": (1.012, 0.97, 0.0),
    "eye": (1.050, 0.004, 0.0),
    "yolk": (1.025, 0.45, 0.25),
    "oil": (1.100, 1.0, 0.0),
    "swim_bladder": (GAS_REL, 1.0, 0.0),
    "gut": (1.020, 0.65, 0.12),
    "notochord": (1.022, 0.96, 0.03),
    "pigment": (1.050, 0.02, 0.0),
    "nylon": (1.143, 0.99, 0.0),
    "rotifer": (1.030, 0.80, 0.06),
    "artemia": (1.030, 0.70, 0.06),
    "debris": (1.100, 0.10, 0.30),
    "bubble": (GAS_REL, 1.0, 0.0),
    # shrimp: provisional, to be fitted to real 850 nm images
    "shrimp_body": (1.012, 0.88, 0.0),
    "shrimp_shell": (1.008, 0.94, 0.0),
    "shrimp_limb": (1.020, 0.80, 0.0),
    "shrimp_seta": (1.020, 0.85, 0.0),
    "shrimp_gut": (1.025, 0.30, 0.12),
}

# part: (relative IOR, transmitted colour, roughness, viewport colour)
RGB_PARTS = {
    "body": (1.012, (0.96, 0.94, 0.88), 0.0, (0.86, 0.82, 0.72)),
    "eye": (1.050, (0.01, 0.01, 0.012), 0.0, (0.02, 0.02, 0.03)),
    "yolk": (1.025, (0.85, 0.62, 0.20), 0.25, (0.95, 0.78, 0.30)),
    "oil": (1.100, (1.0, 0.80, 0.25), 0.0, (1.00, 0.80, 0.15)),
    "swim_bladder": (GAS_REL, (1.0, 1.0, 1.0), 0.0, (0.75, 0.82, 0.92)),
    "gut": (1.020, (0.50, 0.40, 0.18), 0.12, (0.50, 0.38, 0.18)),
    "notochord": (1.022, (0.95, 0.95, 0.90), 0.03, (0.92, 0.92, 0.85)),
    "pigment": (1.050, (0.04, 0.025, 0.02), 0.0, (0.05, 0.04, 0.03)),
    "nylon": (1.143, (0.92, 0.96, 1.00), 0.0, (0.60, 0.80, 1.00)),
    "rotifer": (1.030, (0.85, 0.80, 0.55), 0.06, (0.85, 0.80, 0.50)),
    "artemia": (1.030, (0.95, 0.45, 0.15), 0.06, (0.95, 0.50, 0.15)),
    "debris": (1.100, (0.30, 0.24, 0.16), 0.30, (0.40, 0.32, 0.22)),
    "bubble": (GAS_REL, (1.0, 1.0, 1.0), 0.0, (0.85, 0.90, 1.00)),
    "shrimp_body": (1.012, (0.92, 0.88, 0.78), 0.0, (0.90, 0.62, 0.42)),
    "shrimp_shell": (1.008, (0.96, 0.93, 0.86), 0.0, (0.95, 0.70, 0.50)),
    "shrimp_limb": (1.020, (0.90, 0.86, 0.76), 0.0, (0.92, 0.68, 0.50)),
    "shrimp_seta": (1.020, (0.92, 0.88, 0.80), 0.0, (0.92, 0.72, 0.55)),
    "shrimp_gut": (1.025, (0.35, 0.28, 0.10), 0.12, (0.35, 0.25, 0.08)),
}


def _new(name: str):
    old = bpy.data.materials.get(name)
    if old is not None:
        bpy.data.materials.remove(old)
    m = bpy.data.materials.new(name)
    if m.node_tree is None:            # Blender < 5 needs use_nodes
        m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree


def _volume(nt, out, color, absorb: float, scatter: float, anisotropy: float = 0.9):
    """Homogeneous medium: absorption coefficient density * (1 - colour), grey scattering, 1/m.

    One Volume Coefficients closure (Blender >= 5.0): Add(Absorption, Scatter) behind glass
    overflows Cycles' closure budget ("Maximum number of closures exceeded").
    """
    if absorb <= 0 and scatter <= 0:
        return
    sig_a = [absorb * (1.0 - c) for c in color]
    if hasattr(bpy.types, "ShaderNodeVolumeCoefficients"):
        vc = nt.nodes.new("ShaderNodeVolumeCoefficients")
        vc.inputs["Absorption Coefficients"].default_value = sig_a
        vc.inputs["Scatter Coefficients"].default_value = (scatter, scatter, scatter)
        vc.inputs["Anisotropy"].default_value = anisotropy
        nt.links.new(vc.outputs[0], out.inputs["Volume"])
        return
    va = nt.nodes.new("ShaderNodeVolumeAbsorption")          # older Blender: absorption only
    va.inputs["Color"].default_value = (*color, 1.0)
    va.inputs["Density"].default_value = absorb
    nt.links.new(va.outputs[0], out.inputs["Volume"])


def _glass(nt, ior: float, shadow_transparent: bool, color=(1.0, 1.0, 1.0), roughness: float = 0.0):
    gl = nt.nodes.new("ShaderNodeBsdfGlass")
    gl.distribution = "BECKMANN" if roughness == 0 else "GGX"
    gl.inputs["Color"].default_value = (*color, 1.0)
    gl.inputs["IOR"].default_value = ior
    gl.inputs["Roughness"].default_value = roughness
    if not shadow_transparent:
        return gl.outputs[0]
    lp = nt.nodes.new("ShaderNodeLightPath")
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (*color, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])
    nt.links.new(gl.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    return mix.outputs[0]


def part_material(part: str, mode: str):
    """Material for a larva/particle part; mode 'ir' (probe) or 'rgb' (cameras)."""
    m, nt = _new(f"MS_{mode.upper()}_{part}")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    if mode == "ir":
        ior, trans, rough = IR_PARTS[part]
        c = trans ** 0.5
        nt.links.new(_glass(nt, ior, False, (c, c, c), rough), out.inputs["Surface"])
        view = RGB_PARTS[part][3]
    else:
        ior, color, rough, view = RGB_PARTS[part]
        c = tuple(v ** 0.5 for v in color)
        nt.links.new(_glass(nt, ior, True, c, rough), out.inputs["Surface"])
    m.diffuse_color = (*view, 1.0)
    m.roughness = 0.5
    return m


def part_materials(mode: str) -> list:
    """Materials in PART order (index = part id = material index)."""
    return [bpy.data.materials.get(f"MS_{mode.upper()}_{p}") or part_material(p, mode) for p in PART_NAMES]


def backlight_material(strength: float, theta_src: float):
    """Collimated source: emission ~ exp(-theta^2 / theta_src^2), theta = angle to the normal.

    exp(-2 (1 - cos theta) / theta_src^2) with cos theta = Incoming . N.
    """
    m, nt = _new("MS_IR_backlight")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(geo.outputs["Incoming"], dot.inputs[0])
    nt.links.new(geo.outputs["Normal"], dot.inputs[1])
    k = 2.0 / (theta_src * theta_src)
    ma = nt.nodes.new("ShaderNodeMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = k
    ma.inputs[2].default_value = -k
    nt.links.new(dot.outputs["Value"], ma.inputs[0])
    ex = nt.nodes.new("ShaderNodeMath")
    ex.operation = "EXPONENT"
    nt.links.new(ma.outputs[0], ex.inputs[0])
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = strength
    nt.links.new(ex.outputs[0], mul.inputs[0])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(mul.outputs[0], em.inputs["Strength"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    m.cycles.emission_sampling = "NONE"
    m.diffuse_color = (1.0, 1.0, 1.0, 1.0)
    return m


def backlight_mean_gain(numerical_aperture: float, theta_src: float) -> float:
    """Mean of exp(-theta^2/theta_src^2) over the aperture cone (uniform disk in angle)."""
    a = (numerical_aperture / theta_src) ** 2
    return (1.0 - math.exp(-a)) / a if a > 1e-9 else 1.0


def water_volume_material(absorb: float, scatter: float):
    """Volume-only water between the probe windows (850 nm absorption + turbidity)."""
    m, nt = _new("MS_IR_water")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    _volume(nt, out, (0.0, 0.0, 0.0), absorb, scatter, anisotropy=0.85)
    m.diffuse_color = (0.6, 0.8, 0.9, 0.2)
    return m


def water_body_material(tint, scattering: float):
    m, nt = _new("MS_RGB_water")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(_glass(nt, 1.339, True), out.inputs["Surface"])
    _volume(nt, out, tuple(tint), 1.0, scattering, anisotropy=0.8)
    m.diffuse_color = (0.55, 0.75, 0.85, 0.25)
    return m


def diffuse_material(name: str, color, roughness: float = 0.6, backface_culling: bool = False):
    m, nt = _new(name)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bs.inputs["Base Color"].default_value = (*color, 1.0)
    bs.inputs["Roughness"].default_value = roughness
    nt.links.new(bs.outputs[0], out.inputs["Surface"])
    m.diffuse_color = (*color, 1.0)
    m.roughness = roughness
    m.use_backface_culling = backface_culling
    return m


def set_world(scene, color=(0.05, 0.05, 0.05), strength: float = 1.0):
    w = bpy.data.worlds.get("MS_World") or bpy.data.worlds.new("MS_World")
    if w.node_tree is None:
        w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs[0], out.inputs["Surface"])
    w.color = color
    scene.world = w
    return w
