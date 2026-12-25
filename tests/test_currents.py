
import json

from pathlib import Path

import numpy as np

from src.environment.currents import (
    rotational_velocity,
    recirculation_velocity,
    WaterVelocityField
)

from src.sampling.occupancy import (
    SamplingRegion
)

from src.sampling.water_exchange import (
    region_flux
)


ROOT = Path(__file__).resolve().parents[1]


def load_config():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        return json.load(file)


def test_rotation_at_center():

    positions = np.array([
        [0.0, 0.0, 0.3]
    ])

    velocity = rotational_velocity(
        positions,
        radius=1.5,
        depth=0.6,
        max_speed=0.02
    )

    assert np.allclose(velocity, 0.0)


def test_rotation_maximum():

    radius = 1.5

    positions = np.array([
        [radius / np.sqrt(3), 0.0, 0.3]
    ])

    velocity = rotational_velocity(
        positions,
        radius=radius,
        depth=0.6,
        max_speed=0.02
    )

    assert np.isclose(
        np.linalg.norm(velocity),
        0.02
    )


def test_central_upward_velocity():

    positions = np.array([
        [0.0, 0.0, 0.3]
    ])

    velocity = recirculation_velocity(
        positions,
        radius=1.5,
        depth=0.6,
        upward_speed=0.015
    )

    assert np.isclose(
        velocity[0, 2],
        0.015
    )


def test_tank_boundaries():

    config = load_config()

    field = WaterVelocityField(config)

    radius = config["tank"]["diameter"] / 2

    depth = config["tank"]["water_depth"]

    positions = np.array([
        [radius, 0.0, depth / 2],
        [-radius, 0.0, depth / 2],
        [0.5, 0.0, 0.0],
        [0.5, 0.0, depth]
    ])

    velocities = field(
        positions,
        time=3.0
    )

    assert np.allclose(
        velocities,
        0.0,
        atol=1e-10
    )


def test_numerical_divergence():

    config = load_config()

    field = WaterVelocityField(config)

    rng = np.random.default_rng(42)

    positions = rng.uniform(
        low=[-0.5, -0.5, 0.1],
        high=[0.5, 0.5, 0.5],
        size=(100, 3)
    )

    epsilon = 1e-5

    divergence = np.zeros(
        len(positions)
    )

    for axis in range(3):

        displacement = np.zeros(3)

        displacement[axis] = epsilon

        plus = field(
            positions + displacement,
            time=2.0
        )

        minus = field(
            positions - displacement,
            time=2.0
        )

        divergence += (
            plus[:, axis] - minus[:, axis]
        ) / (2.0 * epsilon)

    assert np.max(
        np.abs(divergence)
    ) < 1e-5


def test_flux_balance():

    config = load_config()

    field = WaterVelocityField(config)

    region = SamplingRegion(
        center=[0.5, 0.0, 0.3],
        dimensions=[0.20, 0.025, 0.20]
    )

    inflow, outflow = region_flux(
        region,
        field,
        time=0.0,
        resolution=80
    )

    scale = max(
        inflow,
        outflow,
        1e-12
    )

    relative_error = (
        abs(inflow - outflow) / scale
    )

    assert relative_error < 0.01
