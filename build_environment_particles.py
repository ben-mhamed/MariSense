
import bpy
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from src.environment.aeration import (
    create_diffuser
)

from src.environment.particle_materials import (
    create_particle_materials
)

from src.rendering.particle_loader import (
    ParticleLoader
)

from src.rendering.particle_instances import (
    create_particle_object,
    update_particle_object,
    create_particle_nodes
)


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    source = (
        ROOT / "scenes"
        / "aquaculture_population.blend"
    )

    bpy.ops.wm.open_mainfile(
        filepath=str(source)
    )

    settings = config[
        "environment_particles"
    ]

    loader = ParticleLoader(
        ROOT / "outputs" / "particles"
    )

    snapshot = loader.load(0)

    materials = create_particle_materials()

    if (
        settings["enabled"]
        and settings["bubbles"]["enabled"]
    ):

        create_diffuser(config)

    for name in [
        "bubbles",
        "microalgae",
        "food",
        "debris"
    ]:

        key = f"{name}_positions"

        if key not in snapshot:
            continue

        obj = create_particle_object(
            f"Environment_{name}"
        )

        update_particle_object(
            obj,
            positions=snapshot[key],
            diameters=snapshot[
                f"{name}_diameters"
            ],
            ids=snapshot[
                f"{name}_ids"
            ]
        )

        subdivisions = (
            3 if name == "bubbles"
            else 1
        )

        create_particle_nodes(
            obj,
            materials[name],
            subdivisions=subdivisions
        )

        obj["particle_category"] = name

        print(
            f"Created {name}: "
            f"{len(obj.data.vertices)} particles"
        )

    output = (
        ROOT / "scenes"
        / "aquaculture_environment.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
