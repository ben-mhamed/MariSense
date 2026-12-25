
import bpy


def create_diffuser(config):

    settings = config[
        "environment_particles"
    ]["bubbles"]["diffuser"]

    x, y, z = settings["position_m"]

    height = settings["height_m"]

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=48,
        radius=settings["radius_m"],
        depth=height,
        location=(
            x,
            y,
            z + height / 2
        )
    )

    diffuser = bpy.context.object

    diffuser.name = "AerationDiffuser"

    material = bpy.data.materials.new(
        "DiffuserMaterial"
    )

    material.use_nodes = True

    bsdf = material.node_tree.nodes.get(
        "Principled BSDF"
    )

    bsdf.inputs[
        "Base Color"
    ].default_value = (
        0.12, 0.12, 0.13, 1.0
    )

    bsdf.inputs[
        "Roughness"
    ].default_value = 0.85

    diffuser.data.materials.append(
        material
    )

    material.diffuse_color = (
        0.12, 0.12, 0.13, 1.0
    )

    bevel = diffuser.modifiers.new(
        "RoundedEdges",
        "BEVEL"
    )

    bevel.width = 0.002
    bevel.segments = 3

    return diffuser
