
import bpy

from mathutils import Vector


def look_at(obj, target):
    """
    Orient an object towards a target position.
    """

    direction = Vector(target) - obj.location

    obj.rotation_euler = (
        direction.to_track_quat("-Z", "Y").to_euler()
    )


def create_preview_setup():

    scene = bpy.context.scene

    # Temporary inspection camera.
    bpy.ops.object.camera_add(
        location=(3.5, -3.5, 3.0)
    )

    camera = bpy.context.object
    camera.name = "PreviewCamera"

    look_at(camera, (0, 0, 0.35))

    camera.data.lens = 40
    camera.data.clip_start = 0.001

    scene.camera = camera

    # Large overhead light.
    bpy.ops.object.light_add(
        type="AREA",
        location=(0, 0, 3.0)
    )

    light = bpy.context.object
    light.name = "PreviewLight"

    light.data.energy = 1000
    light.data.shape = "DISK"
    light.data.size = 3.0

    look_at(light, (0, 0, 0))

    # Ambient illumination.
    if scene.world is None:
        scene.world = bpy.data.worlds.new(
            "PreviewWorld"
        )

    scene.world.use_nodes = True

    background = scene.world.node_tree.nodes.get(
        "Background"
    )

    background.inputs["Color"].default_value = (
        0.7, 0.7, 0.7, 1.0
    )

    background.inputs["Strength"].default_value = 0.3

    # Allow sufficient transmission and volume bounces.
    scene.cycles.max_bounces = 12
    scene.cycles.transmission_bounces = 8
    scene.cycles.volume_bounces = 4

    scene.cycles.use_denoising = True

    return camera, light



def create_test_objects():

    material = bpy.data.materials.new(
        "CalibrationWhite"
    )

    material.use_nodes = True

    bsdf = material.node_tree.nodes.get(
        "Principled BSDF"
    )

    bsdf.inputs["Base Color"].default_value = (
        0.8, 0.8, 0.8, 1.0
    )

    bsdf.inputs["Roughness"].default_value = 0.5

    positions = [
        (-0.6, 0, 0.5),
        (0.0, 0, 0.3),
        (0.6, 0, 0.1)
    ]

    objects = []

    for index, position in enumerate(positions):

        bpy.ops.mesh.primitive_uv_sphere_add(
            radius=0.04,
            location=position
        )

        sphere = bpy.context.object

        sphere.name = f"CalibrationSphere_{index}"

        sphere.data.materials.append(material)

        for polygon in sphere.data.polygons:
            polygon.use_smooth = True

        objects.append(sphere)

    return objects
