
import bpy
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


from src.environment.optics import (
    build_optical_environment
)


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    source = (
        ROOT / "scenes"
        / "aquaculture_sampling.blend"
    )

    bpy.ops.wm.open_mainfile(
        filepath=str(source)
    )

    objects = build_optical_environment(
        config
    )

    output = (
        ROOT / "scenes"
        / "aquaculture_optics.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Optical environment created.")

    print(
        "Illumination:",
        config["optics"]
        ["illumination"]["mode"]
    )

    print(
        "Optical objects:",
        len(objects)
    )

    print("Saved to:", output)


if __name__ == "__main__":

    main()
