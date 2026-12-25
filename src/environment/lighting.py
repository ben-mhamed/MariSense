
import bpy
import numpy as np

from mathutils import Vector


def point_towards(obj, target):
    """
    Orient a light towards a world-space target.
    """

    direction = Vector(target) - obj.location

    obj.rotation_euler = (
        direction.to_track_quat(
            "-Z", "Y"
        ).to_euler()
    )


def create_area_light(
    name,
    position,
    target,
    power,
    width,
    height,
    color
):
    """
    Create a rectangular area light.
    """

    data = bpy.data.lights.new(
        name=name,
        type="AREA"
    )

    data.energy = power
    data.shape = "RECTANGLE"
    data.size = width
    data.size_y = height
    data.color = tuple(color)

    obj = bpy.data.objects.new(
        name,
        data
    )

    bpy.context.collection.objects.link(obj)

    obj.location = tuple(position)

    point_towards(obj, target)

    return obj


def create_backlight(config, geometry):
    """
    Create illumination behind the sampling chamber.
    """

    illumination = config["optics"]["illumination"]
    settings = illumination["backlight"]

    _, depth, _ = geometry.dimensions

    distance = (
        depth / 2
        + geometry.thickness
        + settings["distance_from_wall_m"]
    )

    local_position = np.array([
        0.0,
        distance,
        0.0
    ])

    position = geometry.local_to_world(
        local_position
    )

    light = create_area_light(
        name="Optics_Backlight",
        position=position,
        target=geometry.center,
        power=settings["power_w"],
        width=settings["panel_width_m"],
        height=settings["panel_height_m"],
        color=illumination["color_rgb"]
    )

    return [light]


def create_frontlights(config, geometry):
    """
    Create two oblique lights on the camera side
    of the sampling chamber.
    """

    illumination = config["optics"]["illumination"]
    settings = illumination["frontlight"]

    lights = []

    for side in [-1, 1]:

        local_position = np.array([
            side * settings["lateral_offset_m"],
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
            power=settings["power_per_light_w"],
            width=settings["light_size_m"],
            height=settings["light_size_m"],
            color=illumination["color_rgb"]
        )

        lights.append(light)

    return lights


def create_darkfield_lights(config, geometry):
    """
    Create two lateral lights for dark-field-inspired
    illumination without blocking the chamber openings.
    """

    illumination = config["optics"]["illumination"]
    settings = illumination["darkfield"]

    width, depth, _ = geometry.dimensions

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
            power=settings["power_per_light_w"],
            width=depth,
            height=settings["light_size_m"],
            color=illumination["color_rgb"]
        )

        lights.append(light)

    return lights
