
import bpy


def create_biological_material(
    name,
    color,
    transmission=0.0,
    roughness=0.3,
    ior=1.38
):
    """
    Create a reusable biological material.
    """

    material = bpy.data.materials.new(name)

    material.use_nodes = True

    bsdf = material.node_tree.nodes.get(
        "Principled BSDF"
    )

    bsdf.inputs["Base Color"].default_value = (
        *color, 1.0
    )

    bsdf.inputs["Transmission Weight"].default_value = (
        transmission
    )

    bsdf.inputs["Roughness"].default_value = (
        roughness
    )

    bsdf.inputs["IOR"].default_value = ior

    bsdf.inputs["Metallic"].default_value = 0.0

    material.diffuse_color = (*color, 1.0)

    return material


def create_larval_materials(config):

    tissue = create_biological_material(
        name="LarvalTissue",
        color=(0.82, 0.88, 0.78),
        transmission=config["tissue_transmission"],
        roughness=config["tissue_roughness"],
        ior=config["tissue_ior"]
    )

    carapace = create_biological_material(
        name="LarvalCarapace",
        color=(0.90, 0.94, 0.88),
        transmission=0.90,
        roughness=0.12,
        ior=config["tissue_ior"]
    )

    eyes = create_biological_material(
        name="LarvalEyes",
        color=(0.012, 0.018, 0.010),
        transmission=0.0,
        roughness=config["eye_roughness"]
    )

    digestive = create_biological_material(
        name="DigestiveTract",
        color=(0.32, 0.25, 0.07),
        transmission=0.15,
        roughness=0.45
    )

    appendages = create_biological_material(
        name="LarvalAppendages",
        color=(0.86, 0.88, 0.78),
        transmission=0.65,
        roughness=0.25
    )

    return {
        "tissue": tissue,
        "carapace": carapace,
        "eyes": eyes,
        "digestive": digestive,
        "appendages": appendages
    }
