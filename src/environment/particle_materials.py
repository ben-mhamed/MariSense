
import bpy


def create_bubble_material():

    material = bpy.data.materials.new(
        "AerationBubble"
    )

    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    nodes.clear()

    output = nodes.new(
        "ShaderNodeOutputMaterial"
    )

    glass = nodes.new(
        "ShaderNodeBsdfGlass"
    )

    glass.inputs["Color"].default_value = (
        1.0, 1.0, 1.0, 1.0
    )

    glass.inputs["Roughness"].default_value = (
        0.02
    )

    glass.inputs["IOR"].default_value = (
        1.0 / 1.33
    )

    links.new(
        glass.outputs["BSDF"],
        output.inputs["Surface"]
    )

    material.diffuse_color = (
        0.7, 0.9, 1.0, 1.0
    )

    return material


def create_solid_particle_material(
    name,
    color,
    roughness
):

    material = bpy.data.materials.new(
        name
    )

    material.use_nodes = True

    bsdf = material.node_tree.nodes.get(
        "Principled BSDF"
    )

    bsdf.inputs[
        "Base Color"
    ].default_value = (*color, 1.0)

    bsdf.inputs[
        "Roughness"
    ].default_value = roughness

    material.diffuse_color = (
        *color, 1.0
    )

    return material


def create_particle_materials():

    return {
        "bubbles": create_bubble_material(),

        "microalgae":
            create_solid_particle_material(
                "MicroalgaeMaterial",
                (0.15, 0.35, 0.04),
                0.7
            ),

        "food":
            create_solid_particle_material(
                "FoodMaterial",
                (0.35, 0.20, 0.06),
                0.8
            ),

        "debris":
            create_solid_particle_material(
                "DebrisMaterial",
                (0.18, 0.14, 0.10),
                0.9
            )
    }
