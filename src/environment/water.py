
import bpy


def create_water(
    diameter=3.0,
    depth=0.6,
    margin=0.0001,
    segments=128
):
    """
    Create a closed cylindrical water volume.

    All dimensions are expressed in metres.
    """

    radius = diameter / 2 - margin

    bottom = margin
    top = depth

    water_height = top - bottom

    center_z = (top + bottom) / 2

    bpy.ops.mesh.primitive_cylinder_add(
        vertices=segments,
        radius=radius,
        depth=water_height,
        end_fill_type="NGON",
        location=(0, 0, center_z)
    )

    water = bpy.context.object

    water.name = "WaterVolume"

    # Smooth the cylindrical walls only.
    for polygon in water.data.polygons:

        polygon.use_smooth = (
            abs(polygon.normal.z) < 0.5
        )

    return water



def create_water_material(config):
    """
    Create a transmissive water material with
    volumetric absorption and scattering.
    """

    material = bpy.data.materials.new(
        name="AquacultureWater"
    )

    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links

    nodes.clear()

    # 1. Material output
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (500, 100)

    # 2. Water surface shader
    surface = nodes.new("ShaderNodeBsdfPrincipled")
    surface.location = (-500, 350)

    surface.inputs["Base Color"].default_value = (
        1.0, 1.0, 1.0, 1.0
    )

    surface.inputs["Metallic"].default_value = 0.0

    surface.inputs["Roughness"].default_value = (
        config["surface_roughness"]
    )

    surface.inputs["IOR"].default_value = (
        config["refractive_index"]
    )

    surface.inputs["Transmission Weight"].default_value = 1.0

    # 3. Volume absorption
    absorption = nodes.new("ShaderNodeVolumeAbsorption")
    absorption.location = (-500, -100)

    absorption.inputs["Color"].default_value = (
        *config["absorption_color"], 1.0
    )

    absorption.inputs["Density"].default_value = (
        config["absorption_density"]
    )

    # 4. Volume scattering
    scattering = nodes.new("ShaderNodeVolumeScatter")
    scattering.location = (-500, -350)

    scattering.inputs["Color"].default_value = (
        *config["scattering_color"], 1.0
    )

    scattering.inputs["Density"].default_value = (
        config["scattering_density"]
    )

    scattering.inputs["Anisotropy"].default_value = (
        config["scattering_anisotropy"]
    )

    # 5. Combine the two volume effects
    volume = nodes.new("ShaderNodeAddShader")
    volume.location = (100, -150)

    links.new(
        absorption.outputs["Volume"],
        volume.inputs[0]
    )

    links.new(
        scattering.outputs["Volume"],
        volume.inputs[1]
    )

    # 6. Connect surface and volume shaders
    links.new(
        surface.outputs["BSDF"],
        output.inputs["Surface"]
    )

    links.new(
        volume.outputs["Shader"],
        output.inputs["Volume"]
    )

    material.diffuse_color = (
        0.2, 0.6, 0.8, 0.25
    )

    return material
