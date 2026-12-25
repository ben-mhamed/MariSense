
import csv
import json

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

from src.simulation.mixing import (
    TankPartition
)

from src.sampling.occupancy import (
    SamplingRegion
)

from src.sampling.residence import (
    ResidenceTracker
)

from src.sampling.water_exchange import (
    region_flux,
    nominal_exchange_time
)


ROOT = Path(__file__).resolve().parent


def main():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    rng = np.random.default_rng(
        config["seed"]
    )

    population = initialize_population(
        config,
        rng
    )

    field = WaterVelocityField(config)

    simulator = MovementSimulator(
        population,
        config,
        rng,
        current_field=field
    )

    sampling = config["sampling"]

    region = SamplingRegion(
        sampling["center_m"],
        sampling["dimensions_m"]
    )

    tank = config["tank"]

    margin = (
        config["movement"]
        ["boundary_margin_mm"] * 0.001
    )

    partition = TankPartition(
        radius=tank["diameter"] / 2,
        depth=tank["water_depth"],
        margin=margin
    )

    tracker = ResidenceTracker(
        population.count
    )

    experiment = config["experiment"]

    fps = config["simulation"]["fps"]

    warmup_steps = round(
        experiment["warmup_seconds"] * fps
    )

    total_steps = round(
        experiment["duration_seconds"] * fps
    )

    interval_steps = round(
        experiment["statistics_interval_seconds"]
        * fps
    )

    if interval_steps < 1:
        raise ValueError(
            "Invalid statistics interval."
        )

    print("Running warm-up...")

    simulator.run(warmup_steps)

    print("Collecting statistics...")

    tracker.update(
        region.contains(population.positions),
        0.0
    )

    rows = []

    cumulative_count = 0

    # Accessible volume for larval centres.
    accessible_volume = (
        np.pi
        * (tank["diameter"] / 2 - margin)**2
        * (tank["water_depth"] - 2 * margin)
    )

    for step in range(total_steps):

        time = step / fps

        inside = region.contains(
            population.positions
        )

        if step % interval_steps == 0:

            occupancy = int(inside.sum())

            cumulative_count += occupancy

            mean_occupancy = (
                cumulative_count
                / (len(rows) + 1)
            )

            estimate = (
                accessible_volume
                / region.volume_m3
                * mean_occupancy
            )

            cv = (
                partition
                .coefficient_of_variation(
                    population.positions
                )
            )

            inflow, outflow = region_flux(
                region,
                field,
                simulator.time
            )

            exchange_time = (
                nominal_exchange_time(
                    region,
                    inflow
                )
            )

            rows.append({
                "time_s": time,
                "occupancy": occupancy,
                "population_estimate": estimate,
                "spatial_cv": cv,
                "inflow_l_s": inflow * 1000,
                "outflow_l_s": outflow * 1000,
                "exchange_time_s": exchange_time,
                "entries": tracker.total_entries,
                "exits": tracker.total_exits
            })

        simulator.step()

        tracker.update(
            region.contains(
                population.positions
            ),
            (step + 1) / fps
        )

    output = (
        ROOT / "outputs" / "experiments"
    )

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output / "hydrodynamics.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    summary = tracker.summary()

    summary["actual_population"] = (
        population.count
    )

    summary["estimated_population"] = (
        rows[-1]["population_estimate"]
    )

    summary["relative_error_percent"] = (
        100.0
        * (
            summary["estimated_population"]
            - population.count
        )
        / population.count
    )

    with open(
        output / "summary.json",
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    with open(
        output / "experiment_config.json",
        "w"
    ) as file:

        json.dump(
            config,
            file,
            indent=4
        )

    print(json.dumps(summary, indent=4))


if __name__ == "__main__":
    main()
