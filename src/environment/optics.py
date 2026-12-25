
import bpy

from src.sampling.chamber_geometry import (
    ChamberGeometry
)

from src.environment.lighting import (
    create_backlight,
    create_frontlights,
    create_darkfield_lights
)

from src.environment.optical_panels import (
    create_backlight_panel,
    create_background
)

from src.environment.water_optics import (
    configure_water_optics
)

from src.rendering.optical_settings import (
    configure_rendering,
    configure_ambient_light
)


def clear_previous_optics():

    for obj in list(bpy.data.objects):

        if obj.name.startswith("Optics_"):

            bpy.data.objects.remove(
                obj,
                do_unlink=True
            )


def disable_existing_lights():

    for obj in bpy.context.scene.objects:

        if obj.type == "LIGHT":

            obj.hide_render = True

            obj.hide_set(True)


def build_optical_environment(config):

    settings = config["optics"]

    if not settings["enabled"]:
        return []

    clear_previous_optics()

    disable_existing_lights()

    geometry = ChamberGeometry(
        config["sampling"]
    )

    illumination = settings[
        "illumination"
    ]

    mode = illumination["mode"].upper()

    objects = []

    if mode == "BACKLIGHT":

        if illumination["backlight"][
            "diffuser_enabled"
        ]:

            objects.append(
                create_backlight_panel(
                    config,
                    geometry
                )
            )

        else:

            objects.extend(
                create_backlight(
                    config,
                    geometry
                )
            )

    elif mode == "FRONTLIGHT":

        objects.extend(
            create_frontlights(
                config,
                geometry
            )
        )

    elif mode == "DARKFIELD":

        objects.extend(
            create_darkfield_lights(
                config,
                geometry
            )
        )

    else:

        raise ValueError(
            f"Unknown illumination mode: {mode}"
        )

    if (
        mode != "BACKLIGHT"
        and settings["background"]["enabled"]
    ):

        objects.append(
            create_background(
                config,
                geometry
            )
        )

    water = bpy.data.objects.get(
        "WaterVolume"
    )

    if water is None:

        raise RuntimeError(
            "WaterVolume object not found."
        )

    configure_water_optics(
        water,
        config
    )

    configure_rendering(config)

    configure_ambient_light(config)

    bpy.context.scene[
        "illumination_mode"
    ] = mode

    bpy.context.view_layer.update()

    return objects
