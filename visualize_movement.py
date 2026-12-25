
import json

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def main():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    folder = ROOT / "outputs" / "trajectories"

    files = sorted(
        folder.glob("snapshot_*.npz")
    )

    if not files:

        raise RuntimeError(
            "No simulation snapshots found."
        )

    radius = config["tank"]["diameter"] / 2

    depth = config["tank"]["water_depth"]

    rng = np.random.default_rng(42)

    with np.load(files[0]) as first:

        population = len(first["positions"])

    selected = rng.choice(
        population,
        size=min(1000, population),
        replace=False
    )

    trajectories = []
    state_history = []
    times = []

    for path in files:

        with np.load(path) as data:

            trajectories.append(
                data["positions"][selected]
            )

            state_history.append(
                np.bincount(
                    data["states"],
                    minlength=3
                )
            )

            times.append(float(data["time"]))

    trajectories = np.asarray(trajectories)

    state_history = np.asarray(state_history)

    # Figure 1: final population distribution.
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.add_patch(
        plt.Circle(
            (0, 0),
            radius,
            fill=False
        )
    )

    final = trajectories[-1]

    ax.scatter(
        final[:, 0],
        final[:, 1],
        s=3,
        alpha=0.5
    )

    ax.set_aspect("equal")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("Larval spatial distribution")

    fig.tight_layout()

    # Figure 2: selected trajectories.
    fig, ax = plt.subplots(figsize=(7, 7))

    ax.add_patch(
        plt.Circle(
            (0, 0),
            radius,
            fill=False
        )
    )

    for i in range(min(20, len(selected))):

        ax.plot(
            trajectories[:, i, 0],
            trajectories[:, i, 1],
            linewidth=1
        )

    ax.set_aspect("equal")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("Selected larval trajectories")

    fig.tight_layout()

    # Figure 3: vertical distribution.
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        final[:, 2],
        bins=20,
        range=(0, depth)
    )

    ax.set_xlabel("Height above tank floor (m)")
    ax.set_ylabel("Larval count")
    ax.set_title("Vertical population distribution")

    fig.tight_layout()

    # Figure 4: behavioural state evolution.
    fig, ax = plt.subplots(figsize=(8, 4))

    for state, name in enumerate(
        ["Active", "Drift", "Burst"]
    ):

        ax.plot(
            times,
            state_history[:, state] / population,
            label=name
        )

    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Population fraction")
    ax.set_title("Behavioural state evolution")
    ax.legend()

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":

    main()
