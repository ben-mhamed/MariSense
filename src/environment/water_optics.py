
import bpy


def configure_water_optics(
    water_object,
    config
):

    settings = config["optics"][
        "water_optics"
    ]

    if not water_object.data.materials:

        raise RuntimeError(
            "Water object has no material."
        )

    material = (
        water_object.data.materials[0]
    )

    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    output = next(
        node for node in nodes
        if node.type == "OUTPUT_MATERIAL"
        and node.is_active_output
    )

    # Remove optical nodes from a
    # previous execution.
    for node in list(nodes):

        if node.name.startswith(
            "WaterOptics_"
        ):

            nodes.remove(node)

    # Disconnect the previous volume.
    for link in list(
        output.inputs["Volume"].links
    ):

        links.remove(link)

    if not settings["enabled"]:
        return material

    absorption = nodes.new(
        "ShaderNodeVolumeAbsorption"
    )

    absorption.name = (
        "WaterOptics_Absorption"
    )

    absorption.label = "Water absorption"

    absorption.location = (-450, -250)

    absorption.inputs[
        "Color"
    ].default_value = (
        1.0, 1.0, 1.0, 1.0
    )

    absorption.inputs[
        "Density"
    ].default_value = settings[
        "absorption_coefficient_m_inv"
    ]

    scattering = nodes.new(
        "ShaderNodeVolumeScatter"
    )

    scattering.name = (
        "WaterOptics_Scattering"
    )

    scattering.label = "Water scattering"

    scattering.location = (-450, -450)

    scattering.inputs[
        "Color"
    ].default_value = (
        1.0, 1.0, 1.0, 1.0
    )

    scattering.inputs[
        "Density"
    ].default_value = settings[
        "scattering_coefficient_m_inv"
    ]

    scattering.inputs[
        "Anisotropy"
    ].default_value = settings[
        "scattering_anisotropy"
    ]

    combined = nodes.new(
        "ShaderNodeAddShader"
    )

    combined.name = (
        "WaterOptics_Combined"
    )

    combined.location = (-100, -300)

    links.new(
        absorption.outputs["Volume"],
        combined.inputs[0]
    )

    links.new(
        scattering.outputs["Volume"],
        combined.inputs[1]
    )

    links.new(
        combined.outputs[0],
        output.inputs["Volume"]
    )

    return material
