
import json

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from src.environment.currents import (
    WaterVelocityField
)


ROOT = Path(__file__).resolve().parent


def main():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    field = WaterVelocityField(config)

    radius = config["tank"]["diameter"] / 2

    depth = config["tank"]["water_depth"]

    # Horizontal cross-section.
    x = np.linspace(-radius, radius, 41)
    y = np.linspace(-radius, radius, 41)

    X, Y = np.meshgrid(x, y)

    positions = np.column_stack([
        X.ravel(),
        Y.ravel(),
        np.full(X.size, depth / 2)
    ])

    velocity = field(
        positions,
        time=0.0
    ) * 1000.0

    U = velocity[:, 0].reshape(X.shape)
    V = velocity[:, 1].reshape(Y.shape)

    outside = X**2 + Y**2 > radius**2

    U[outside] = np.nan
    V[outside] = np.nan

    speed = np.sqrt(U**2 + V**2)

    fig, ax = plt.subplots(figsize=(8, 8))

    stream = ax.streamplot(
        x,
        y,
        U,
        V,
        color=speed,
        density=1.5
    )

    ax.add_patch(
        plt.Circle(
            (0, 0),
            radius,
            fill=False
        )
    )

    fig.colorbar(
        stream.lines,
        ax=ax,
        label="Horizontal speed (mm/s)"
    )

    ax.set_aspect("equal")

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")

    ax.set_title(
        "Horizontal water circulation"
    )

    fig.tight_layout()

    # Vertical cross-section.
    x = np.linspace(-radius, radius, 61)

    z = np.linspace(0, depth, 31)

    X, Z = np.meshgrid(x, z)

    positions = np.column_stack([
        X.ravel(),
        np.zeros(X.size),
        Z.ravel()
    ])

    velocity = field(
        positions,
        time=0.0
    ) * 1000.0

    U = velocity[:, 0].reshape(X.shape)
    W = velocity[:, 2].reshape(Z.shape)

    speed = np.sqrt(U**2 + W**2)

    fig, ax = plt.subplots(figsize=(10, 4))

    stream = ax.streamplot(
        x,
        z,
        U,
        W,
        color=speed,
        density=1.5
    )

    fig.colorbar(
        stream.lines,
        ax=ax,
        label="In-plane speed (mm/s)"
    )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Height (m)")

    ax.set_title(
        "Vertical water circulation"
    )

    ax.set_aspect("equal")

    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
