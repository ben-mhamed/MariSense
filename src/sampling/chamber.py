
import bpy
import math

from src.sampling.chamber_geometry import (
    ChamberGeometry
)


def create_acrylic_material(config):

    material = bpy.data.materials.new(
        "SamplingChamberAcrylic"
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
        config["roughness"]
    )

    # Approximate relative IOR for
    # acrylic surrounded by water.
    glass.inputs["IOR"].default_value = (
        config["ior"] / 1.33
    )

    links.new(
        glass.outputs["BSDF"],
        output.inputs["Surface"]
    )

    material.diffuse_color = (
        0.65, 0.85, 0.95, 0.2
    )

    return material



def create_wall(
    wall,
    geometry,
    material,
    parent
):

    world_center = geometry.local_to_world(
        wall.center
    )

    bpy.ops.mesh.primitive_cube_add(
        size=1.0,
        location=tuple(world_center)
    )

    obj = bpy.context.object

    obj.name = (
        f"SamplingChamber_{wall.name}"
    )

    obj.dimensions = tuple(
        wall.dimensions
    )

    bpy.ops.object.transform_apply(
        location=False,
        rotation=False,
        scale=True
    )

    obj.rotation_euler[2] = (
        geometry.angle
    )

    obj.data.materials.append(
        material
    )

    bpy.context.view_layer.update()

    world_matrix = obj.matrix_world.copy()

    obj.parent = parent

    obj.matrix_world = world_matrix

    return obj



def create_support(config, geometry, parent):

    radius = config["sampling"][
        "support"
    ]["radius_m"]

    water_depth = config["tank"][
        "water_depth"
    ]

    w, d, h = geometry.dimensions

    top = geometry.center[2] + h / 2

    upper = water_depth + 0.05

    length = upper - top

    if length <= 0:
        return None

    local_position = (
        w / 2 + geometry.thickness,
        0.0,
        0.0
    )

    position = geometry.local_to_world(
        local_position
    )

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=32,
        radius=radius,
        depth=length,
        location=(
            position[0],
            position[1],
            (upper + top) / 2
        )
    )

    rod = bpy.context.object

    rod.name = "SamplingChamber_Support"

    material = bpy.data.materials.new(
        "ChamberSupportMaterial"
    )

    material.diffuse_color = (
        0.15, 0.15, 0.17, 1.0
    )

    rod.data.materials.append(material)

    bpy.context.view_layer.update()

    matrix = rod.matrix_world.copy()

    rod.parent = parent
    rod.matrix_world = matrix

    return rod



def create_sampling_chamber(config):

    settings = config["sampling"]

    geometry = ChamberGeometry(
        settings
    )

    root = bpy.data.objects.new(
        "SamplingChamber",
        None
    )

    bpy.context.collection.objects.link(
        root
    )

    root.location = tuple(
        geometry.center
    )

    root.empty_display_type = "PLAIN_AXES"

    root.empty_display_size = 0.03

    material = create_acrylic_material(
        settings["material"]
    )

    bpy.context.view_layer.update()

    for wall in geometry.walls:

        create_wall(
            wall,
            geometry,
            material,
            root
        )

    if settings["support"]["enabled"]:

        create_support(
            config,
            geometry,
            root
        )

    root["volume_liters"] = (
        geometry.volume_liters
    )

    root["internal_width_m"] = (
        geometry.dimensions[0]
    )

    root["internal_depth_m"] = (
        geometry.dimensions[1]
    )

    root["internal_height_m"] = (
        geometry.dimensions[2]
    )

    return root
