
import json

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.sampling.occupancy import (
    SamplingRegion
)


ROOT = Path(__file__).resolve().parent


def main():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    sampling = config["sampling"]

    region = SamplingRegion(
        sampling["center_m"],
        sampling["dimensions_m"]
    )

    tank = config["tank"]

    radius = tank["diameter"] / 2

    tank_volume = (
        np.pi * radius**2
        * tank["water_depth"]
    )

    files = sorted(
        (
            ROOT / "outputs" / "trajectories"
        ).glob("snapshot_*.npz")
    )

    if not files:

        raise RuntimeError(
            "No snapshots found."
        )

    counts = []
    times = []
    overlaps = []

    previous_ids = None

    for path in files:

        with np.load(path) as data:

            positions = data["positions"]

            ids = np.arange(len(positions))

            occupants = region.occupant_ids(
                positions,
                ids
            )

            counts.append(len(occupants))

            times.append(float(data["time"]))

            if previous_ids is not None:

                shared = np.intersect1d(
                    previous_ids,
                    occupants
                )

                if len(previous_ids) > 0:

                    overlaps.append(
                        len(shared)
                        / len(previous_ids)
                    )

            previous_ids = occupants

    counts = np.asarray(counts)

    estimates = (
        tank_volume / region.volume_m3
        * np.cumsum(counts)
        / np.arange(1, len(counts) + 1)
    )

    actual = config["biology"]["population"]

    estimated = estimates[-1]

    error = (
        100.0
        * (estimated - actual)
        / actual
    )

    print(
        f"Sampling volume: "
        f"{region.volume_liters:.3f} L"
    )

    print(
        f"Mean occupancy: "
        f"{counts.mean():.2f}"
    )

    print(f"Actual population: {actual}")

    print(
        f"Estimated population: "
        f"{estimated:.0f}"
    )

    print(f"Signed relative error: {error:.2f}%")

    if overlaps:

        print(
            f"Mean consecutive retention: "
            f"{100 * np.mean(overlaps):.2f}%"
        )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(times, counts)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Larvae in sampling region")
    ax.set_title("Sampling region occupancy")

    fig.tight_layout()

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        times,
        estimates,
        label="Estimated population"
    )

    ax.axhline(
        actual,
        linestyle="--",
        label="Actual population"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Estimated population")
    ax.legend()

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":

    main()
