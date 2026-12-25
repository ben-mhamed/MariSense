
import bpy
import sys
import json

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


from src.rendering.trajectory_loader import (
    TrajectoryLoader
)

from src.rendering.orientation import (
    directions_to_rotations,
    generate_roll_angles
)

from src.rendering.instances import (
    append_pose_collection,
    create_population_mesh,
    create_instancing_nodes,
    update_population_mesh,
    calculate_pose_indices
)


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    # Load the existing tank environment.
    tank_scene = (
        ROOT / "scenes"
        / "aquaculture.blend"
    )

    bpy.ops.wm.open_mainfile(
        filepath=str(tank_scene)
    )

    # Remove temporary calibration spheres.
    for obj in list(bpy.data.objects):

        if obj.name.startswith(
            "CalibrationSphere_"
        ):

            bpy.data.objects.remove(
                obj,
                do_unlink=True
            )

    # Load the numerical simulation.
    loader = TrajectoryLoader(
        ROOT / "outputs" / "trajectories"
    )

    snapshot = loader.load(0)

    metadata = loader.metadata

    rendering = config[
        "population_rendering"
    ]

    # Load reusable larval poses.
    collection = append_pose_collection(
        ROOT / "assets" / "larvae"
        / "zoea_III_pose_bank.blend"
    )

    pose_count = len(collection.objects)

    if pose_count != rendering[
        "pose_bank_size"
    ]:

        raise ValueError(
            "Unexpected pose bank size."
        )

    # Select a reproducible preview subset.
    count = min(
        rendering["preview_population"],
        loader.population_size
    )

    rng = np.random.default_rng(
        config["seed"]
    )

    indices = np.sort(
        rng.choice(
            loader.population_size,
            size=count,
            replace=False
        )
    )

    # Preserve individual roll angles.
    roll_angles = generate_roll_angles(
        loader.population_size
    )

    if not rendering[
        "enable_random_roll"
    ]:

        roll_angles[:] = 0.0

    rotations = directions_to_rotations(
        snapshot["directions"][indices],
        roll_angles[indices]
    )

    scales = metadata["sizes"][indices]

    if not rendering[
        "enable_size_variation"
    ]:

        scales = np.ones(count)

    pose_indices = calculate_pose_indices(
        time=float(snapshot["time"]),
        offsets=metadata[
            "animation_offsets"
        ][indices],
        speeds=metadata[
            "animation_speeds"
        ][indices],
        pose_count=pose_count,
        cycle_seconds=rendering[
            "animation_cycle_seconds"
        ]
    )

    population = create_population_mesh(
        count
    )

    update_population_mesh(
        obj=population,
        positions=snapshot[
            "positions"
        ][indices],
        rotations=rotations,
        scales=scales,
        ids=metadata["ids"][indices],
        pose_indices=pose_indices,
        states=snapshot["states"][indices]
    )

    create_instancing_nodes(
        population,
        collection
    )

    population["population_size"] = count

    population["snapshot_time_s"] = float(
        snapshot["time"]
    )

    # Save selected rows for later updates.
    np.save(
        ROOT / "outputs" / "trajectories"
        / "render_indices.npy",
        indices
    )

    # Select the population object.
    bpy.ops.object.select_all(
        action="DESELECT"
    )

    population.select_set(True)

    bpy.context.view_layer.objects.active = (
        population
    )

    output = (
        ROOT / "scenes"
        / "aquaculture_population.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Population scene generated.")

    print(
        f"Numerical population: "
        f"{loader.population_size}"
    )

    print(
        f"Rendered population: {count}"
    )

    print(f"Pose bank size: {pose_count}")

    print(f"Saved to: {output}")


if __name__ == "__main__":

    main()
