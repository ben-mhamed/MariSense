
import bpy
import sys
import json

from pathlib import Path
from mathutils import Vector


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


from src.biology.anatomy import (
    create_zoea_larva
)


def look_at(obj, target):

    direction = Vector(target) - obj.location

    obj.rotation_euler = (
        direction.to_track_quat("-Z", "Y")
        .to_euler()
    )


def create_light(name, location, power, size):

    bpy.ops.object.light_add(
        type="AREA",
        location=location
    )

    light = bpy.context.object

    light.name = name

    light.data.energy = power
    light.data.shape = "DISK"
    light.data.size = size

    look_at(light, (0, 0, 0))

    return light


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    # Clear the inspection scene.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    scene = bpy.context.scene

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "MILLIMETERS"

    scene.render.engine = "CYCLES"
    scene.cycles.samples = 128
    scene.cycles.use_denoising = True

    scene.cycles.max_bounces = 16
    scene.cycles.transmission_bounces = 12

    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1200
    scene.render.resolution_percentage = 100

    # Create the larva.
    root, parts = create_zoea_larva(
        config["biology"]
    )

    # Create an inspection camera.
    bpy.ops.object.camera_add(
        location=(0.003, -0.006, 0.004)
    )

    camera = bpy.context.object
    camera.name = "LarvaInspectionCamera"

    look_at(camera, (0, 0, 0))

    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 0.0045

    camera.data.clip_start = 0.00001
    camera.data.clip_end = 1.0

    camera.data.dof.use_dof = False

    scene.camera = camera

    # Small-scale inspection lighting.
    create_light(
        name="KeyLight",
        location=(0.002, -0.003, 0.004),
        power=0.003,
        size=0.004
    )

    create_light(
        name="FillLight",
        location=(-0.003, 0.002, 0.001),
        power=0.0015,
        size=0.003
    )

    create_light(
        name="BackLight",
        location=(0.0, 0.003, 0.002),
        power=0.002,
        size=0.003
    )

    # Dark inspection background.
    if scene.world is None:
        scene.world = bpy.data.worlds.new(
            "LarvaInspectionWorld"
        )

    scene.world.use_nodes = True

    background = scene.world.node_tree.nodes.get(
        "Background"
    )

    background.inputs["Color"].default_value = (
        0.025, 0.04, 0.045, 1.0
    )

    background.inputs["Strength"].default_value = 0.3

    # Select the larval root.
    bpy.ops.object.select_all(action="DESELECT")

    bpy.context.view_layer.objects.active = root
    root.select_set(True)

    # Save the biological asset scene.
    output = (
        ROOT / "assets" / "larvae"
        / "zoea_III.blend"
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Zoea larva created successfully.")
    print(f"Anatomical objects: {len(parts)}")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
