
import bpy
import numpy as np

from mathutils import Vector


def create_emission_material(
    name,
    color,
    strength
):

    material = bpy.data.materials.new(
        name
    )

    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    nodes.clear()

    output = nodes.new(
        "ShaderNodeOutputMaterial"
    )

    emission = nodes.new(
        "ShaderNodeEmission"
    )

    emission.inputs[
        "Color"
    ].default_value = (*color, 1.0)

    emission.inputs[
        "Strength"
    ].default_value = strength

    links.new(
        emission.outputs["Emission"],
        output.inputs["Surface"]
    )

    return material


def create_optical_plane(
    name,
    position,
    target,
    width,
    height,
    material
):

    bpy.ops.mesh.primitive_plane_add(
        size=1.0,
        location=tuple(position)
    )

    obj = bpy.context.object

    obj.name = name

    obj.scale = (
        width,
        height,
        1.0
    )

    direction = (
        Vector(target)
        - obj.location
    )

    obj.rotation_euler = (
        direction.to_track_quat(
            "Z",
            "Y"
        ).to_euler()
    )

    bpy.ops.object.transform_apply(
        location=False,
        rotation=False,
        scale=True
    )

    obj.data.materials.append(
        material
    )

    return obj



def create_backlight_panel(
    config,
    geometry
):

    illumination = config["optics"][
        "illumination"
    ]

    settings = illumination["backlight"]

    _, depth, _ = geometry.dimensions

    distance = (
        depth / 2
        + geometry.thickness
        + settings["distance_from_wall_m"]
    )

    position = geometry.local_to_world(
        np.array([
            0.0,
            distance,
            0.0
        ])
    )

    material = create_emission_material(
        name="BacklightDiffuserMaterial",
        color=illumination["color_rgb"],
        strength=settings.get(
            "emission_strength",
            3.0
        )
    )

    panel = create_optical_plane(
        name="Optics_BacklightPanel",
        position=position,
        target=geometry.center,
        width=settings["panel_width_m"],
        height=settings["panel_height_m"],
        material=material
    )

    return panel



def create_frontlights(
    config,
    geometry
):

    illumination = config["optics"][
        "illumination"
    ]

    settings = illumination["frontlight"]

    lights = []

    for side in [-1, 1]:

        local_position = np.array([
            side * settings[
                "lateral_offset_m"
            ],
            -settings["distance_m"],
            0.0
        ])

        position = geometry.local_to_world(
            local_position
        )

        light = create_area_light(
            name=f"Optics_Frontlight_{side}",
            position=position,
            target=geometry.center,
            power=settings[
                "power_per_light_w"
            ],
            width=settings["light_size_m"],
            height=settings["light_size_m"],
            color=illumination["color_rgb"]
        )

        lights.append(light)

    return lights



def create_darkfield_lights(
    config,
    geometry
):

    illumination = config["optics"][
        "illumination"
    ]

    settings = illumination["darkfield"]

    width, _, _ = geometry.dimensions

    distance = (
        width / 2
        + geometry.thickness
        + settings["distance_m"]
    )

    lights = []

    for side in [-1, 1]:

        local_position = np.array([
            side * distance,
            0.0,
            0.0
        ])

        position = geometry.local_to_world(
            local_position
        )

        light = create_area_light(
            name=f"Optics_Darkfield_{side}",
            position=position,
            target=geometry.center,
            power=settings[
                "power_per_light_w"
            ],
            width=0.025,
            height=settings["light_size_m"],
            color=illumination["color_rgb"]
        )

        lights.append(light)

    return lights



def create_background(
    config,
    geometry
):

    settings = config["optics"][
        "background"
    ]

    w, d, h = geometry.dimensions

    distance = (
        d / 2
        + geometry.thickness
        + settings["distance_from_wall_m"]
    )

    position = geometry.local_to_world(
        np.array([
            0.0,
            distance,
            0.0
        ])
    )

    material = bpy.data.materials.new(
        "OpticalDarkBackground"
    )

    material.use_nodes = True

    bsdf = material.node_tree.nodes.get(
        "Principled BSDF"
    )

    bsdf.inputs[
        "Base Color"
    ].default_value = (
        *settings["color_rgb"],
        1.0
    )

    bsdf.inputs[
        "Roughness"
    ].default_value = 1.0

    material.diffuse_color = (
        *settings["color_rgb"],
        1.0
    )

    return create_optical_plane(
        name="Optics_DarkBackground",
        position=position,
        target=geometry.center,
        width=w + 0.04,
        height=h + 0.04,
        material=material
    )
