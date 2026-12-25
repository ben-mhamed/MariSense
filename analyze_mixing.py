
import json

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.simulation.mixing import (
    TankPartition,
    first_sustained_threshold
)


ROOT = Path(__file__).resolve().parent


def main():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    tank = config["tank"]

    partition = TankPartition(
        radius=tank["diameter"] / 2,
        depth=tank["water_depth"],
        margin=(
            config["movement"]
            ["boundary_margin_mm"] * 0.001
        )
    )

    files = sorted(
        (
            ROOT / "outputs" / "trajectories"
        ).glob("snapshot_*.npz")
    )

    if not files:
        raise RuntimeError(
            "No simulation snapshots found."
        )

    times = []
    heterogeneity = []

    for path in files:

        with np.load(path) as data:

            positions = data["positions"]

            times.append(float(data["time"]))

            heterogeneity.append(
                partition.coefficient_of_variation(
                    positions
                )
            )

    times = np.asarray(times)

    heterogeneity = np.asarray(heterogeneity)

    reference = partition.uniform_reference(
        config["biology"]["population"]
    )

    threshold = 2.0 * reference

    mixing_time = first_sustained_threshold(
        times,
        heterogeneity,
        threshold=threshold,
        hold_seconds=10.0
    )

    print(
        f"Uniform reference CV: "
        f"{reference:.4f}"
    )

    print(
        f"Initial CV: "
        f"{heterogeneity[0]:.4f}"
    )

    print(
        f"Final CV: "
        f"{heterogeneity[-1]:.4f}"
    )

    if mixing_time is None:

        print(
            "Mixing threshold not reached."
        )

    else:

        print(
            f"Estimated mixing time: "
            f"{mixing_time:.2f} seconds"
        )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        times,
        heterogeneity,
        label="Observed CV"
    )

    ax.axhline(
        reference,
        linestyle="--",
        label="Uniform reference"
    )

    ax.axhline(
        threshold,
        linestyle=":",
        label="Mixing threshold"
    )

    ax.set_xlabel("Time (s)")

    ax.set_ylabel(
        "Spatial coefficient of variation"
    )

    ax.legend()

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
