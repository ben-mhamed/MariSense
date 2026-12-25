
import bpy
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


from src.environment.tank import (
    create_tank,
    create_tank_material
)

from src.environment.water import (
    create_water,
    create_water_material
)

from src.rendering.preview import (
    create_preview_setup,
    create_test_objects
)


def load_config():

    config_path = ROOT / "configs" / "simulation.json"

    with open(config_path, "r") as file:
        return json.load(file)


def clear_scene():

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def configure_scene(config):

    scene = bpy.context.scene

    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "METERS"

    scene.render.engine = config["rendering"]["engine"]
    scene.cycles.samples = config["rendering"]["samples"]

    scene.render.fps = config["simulation"]["fps"]

    scene.frame_start = 1

    scene.frame_end = (
        config["simulation"]["duration_seconds"]
        * config["simulation"]["fps"]
    )

    scene.render.resolution_x = (
        config["camera"]["resolution_x"]
    )

    scene.render.resolution_y = (
        config["camera"]["resolution_y"]
    )

    scene.render.resolution_percentage = 100


def main():

    config = load_config()

    clear_scene()
    configure_scene(config)

    # Component 2: Tank
    tank_config = config["tank"]

    tank = create_tank(
        diameter=tank_config["diameter"],
        height=tank_config["wall_height"],
        wall_thickness=tank_config["wall_thickness"],
        floor_thickness=tank_config["floor_thickness"]
    )

    tank.data.materials.append(
        create_tank_material()
    )

    # Component 3: Water
    water_config = config["water"]

    water = create_water(
        diameter=tank_config["diameter"],
        depth=tank_config["water_depth"],
        margin=water_config["boundary_margin"],
        segments=water_config["mesh_segments"]
    )

    water.data.materials.append(
        create_water_material(water_config)
    )

    # Temporary validation setup
    create_preview_setup()
    create_test_objects()

    # Select the tank.
    bpy.ops.object.select_all(action="DESELECT")

    bpy.context.view_layer.objects.active = tank
    tank.select_set(True)

    # Save the Blender scene.
    output = ROOT / "scenes" / "aquaculture.blend"

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Tank and water created successfully.")
    print(f"Scene saved to: {output}")


if __name__ == "__main__":
    main()
