
import bpy
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


from src.sampling.chamber import (
    create_sampling_chamber
)


def main():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    source = (
        ROOT / "scenes"
        / "aquaculture_environment.blend"
    )

    bpy.ops.wm.open_mainfile(
        filepath=str(source)
    )

    chamber = create_sampling_chamber(
        config
    )

    bpy.ops.object.select_all(
        action="DESELECT"
    )

    chamber.select_set(True)

    bpy.context.view_layer.objects.active = (
        chamber
    )

    output = (
        ROOT / "scenes"
        / "aquaculture_sampling.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Sampling chamber created.")

    print(
        "Internal volume:",
        chamber["volume_liters"],
        "litres"
    )

    print("Saved to:", output)


if __name__ == "__main__":

    main()
