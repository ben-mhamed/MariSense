import bpy
import sys
import json

from pathlib import Path

import numpy as np


# Resolve the project root from the saved Blender file.
ROOT = Path(bpy.data.filepath).resolve().parent.parent

# Verify that the project directory is correct.
if not (ROOT / "src").is_dir():
    raise RuntimeError(
        f"Project root not found: {ROOT}"
    )

# Make project modules available to Python.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.rendering.trajectory_loader import (
    TrajectoryLoader
)

from src.rendering.population_controller import (
    PopulationController
)

from src.rendering.particle_loader import (
    ParticleLoader
)

from src.rendering.particle_controller import (
    ParticleController
)


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    loader = TrajectoryLoader(
        ROOT / "outputs" / "trajectories"
    )

    indices = np.load(
        ROOT / "outputs" / "trajectories"
        / "render_indices.npy"
    )

    population = bpy.data.objects[
        "LarvalPopulation"
    ]

    controller = PopulationController(
        population,
        loader,
        indices,
        config
    )

    particle_loader = ParticleLoader(
        ROOT / "outputs" / "particles"
    )

    particle_controller = ParticleController(
        particle_loader
    )

    scene = bpy.context.scene

    fps = config["simulation"]["fps"]

    scene.render.fps = fps
    scene.render.fps_base = 1.0

    scene.frame_start = 1

    scene.frame_end = (
        round(loader.times[-1] * fps)
        + 1
    )

    def update_population(scene):

        time = (
            scene.frame_current - 1
        ) / fps

        controller.update_at_time(time)

        particle_controller.update_at_time(
            time
        )

    update_population.__name__ = (
        "update_larval_population"
    )

    handlers = (
        bpy.app.handlers.frame_change_pre
    )

    # Prevent duplicate handlers when
    # executing this script multiple times.
    for handler in list(handlers):

        if handler.__name__ == (
            "update_larval_population"
        ):

            handlers.remove(handler)

    handlers.append(
        update_population
    )

    scene.frame_set(1)

    print(
        "Population playback initialized."
    )


if __name__ == "__main__":

    main()
