
import json
import time

from pathlib import Path

import numpy as np

from src.simulation.population import (
    initialize_population
)

from src.simulation.movement import (
    MovementSimulator
)

from src.environment.currents import (
    WaterVelocityField
)

from src.simulation.particles import (
    EnvironmentalParticleSimulator
)

ROOT = Path(__file__).resolve().parent


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    rng = np.random.default_rng(
        config["seed"]
    )

    population = initialize_population(
        config,
        rng
    )

    current_field = WaterVelocityField(config)
    particle_simulator = EnvironmentalParticleSimulator(
        config,
        current_field
    )
    simulator = MovementSimulator(
        population,
        config,
        rng,
        current_field=current_field
    )

    fps = config["simulation"]["fps"]

    duration = config["simulation"][
        "duration_seconds"
    ]

    interval = config["camera"][
        "snapshot_interval_seconds"
    ]

    total_steps = round(duration * fps)

    snapshot_steps = round(interval * fps)

    if snapshot_steps < 1:

        raise ValueError(
            "Snapshot interval is too small."
        )

    if not np.isclose(
        interval * fps,
        snapshot_steps
    ):

        raise ValueError(
            "Snapshot interval must align "
            "with the simulation time step."
        )

    output_dir = (
        ROOT / "outputs" / "trajectories"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )
    particle_output = (
        ROOT / "outputs" / "particles"
    )

    particle_output.mkdir(
        parents=True,
        exist_ok=True
    )

    # Store properties that do not change.
    np.savez_compressed(
        output_dir / "population_metadata.npz",
        ids=population.ids,
        sizes=population.sizes,
        nominal_speeds=population.speeds,
        animation_offsets=population.animation_offsets,
        animation_speeds=population.animation_speeds
    )

    start_time = time.perf_counter()

    snapshot_index = 0

    for step in range(total_steps):

        # Capture the state at the current time.
        if step % snapshot_steps == 0:

            snapshot_path = (
                output_dir
                / f"snapshot_{snapshot_index:06d}.npz"
            )

            np.savez_compressed(
                snapshot_path,
                time=step / fps,
                positions=population.positions.astype(
                    np.float32
                ),
                directions=population.directions.astype(
                    np.float32
                ),
                velocities=simulator.velocities.astype(
                    np.float32
                ),
                states=population.states
            )

            counts = np.bincount(
                population.states,
                minlength=3
            )

            print(
                f"t={step / fps:6.2f}s | "
                f"active={counts[0]} | "
                f"drift={counts[1]} | "
                f"burst={counts[2]}"
            )
            particle_path = (
                particle_output
                / f"particles_{snapshot_index:06d}.npz"
            )
            np.savez_compressed(
                particle_path,
                time=step / fps,
                **particle_simulator.snapshot()
            )

            snapshot_index += 1

        particle_simulator.step(
            simulator.dt,
            simulator.time
        )
        simulator.step()

    elapsed = time.perf_counter() - start_time

    print("\nSimulation completed.")
    print(f"Population: {population.count}")
    print(f"Snapshots: {snapshot_index}")
    print(f"Simulated duration: {duration}s")
    print(f"Execution time: {elapsed:.2f}s")


if __name__ == "__main__":

    main()
