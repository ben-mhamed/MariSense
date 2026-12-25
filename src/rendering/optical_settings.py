
import bpy


def configure_rendering(config):

    settings = config["optics"][
        "rendering"
    ]

    scene = bpy.context.scene

    scene.render.engine = settings[
        "engine"
    ]

    if scene.render.engine == "CYCLES":

        scene.cycles.samples = settings[
            "samples"
        ]

        scene.cycles.max_bounces = settings[
            "max_bounces"
        ]

        scene.cycles.transmission_bounces = (
            settings["transmission_bounces"]
        )

        scene.cycles.volume_bounces = (
            settings["volume_bounces"]
        )

        scene.cycles.use_denoising = settings[
            "denoising"
        ]

    scene.view_settings.exposure = settings[
        "exposure"
    ]

    scene.view_settings.view_transform = (
        "Standard"
    )

    return scene


def configure_ambient_light(config):

    scene = bpy.context.scene

    if scene.world is None:

        scene.world = bpy.data.worlds.new(
            "AquacultureWorld"
        )

    world = scene.world

    world.use_nodes = True

    nodes = world.node_tree.nodes
    links = world.node_tree.links

    nodes.clear()

    background = nodes.new(
        "ShaderNodeBackground"
    )

    output = nodes.new(
        "ShaderNodeOutputWorld"
    )

    background.inputs[
        "Color"
    ].default_value = (
        1.0, 1.0, 1.0, 1.0
    )

    background.inputs[
        "Strength"
    ].default_value = config[
        "optics"
    ]["illumination"]["ambient_strength"]

    links.new(
        background.outputs["Background"],
        output.inputs["Surface"]
    )
