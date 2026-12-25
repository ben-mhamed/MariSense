
import json

from pathlib import Path

import numpy as np
import pytest

from src.simulation.population import (
    initialize_population,
    uniform_positions
)

from src.simulation.movement import (
    MovementSimulator
)

from src.sampling.occupancy import (
    SamplingRegion
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    config["biology"]["population"] = 1000

    return config


def test_population_conservation(config):

    rng = np.random.default_rng(42)

    population = initialize_population(
        config, rng
    )

    original_ids = population.ids.copy()

    simulator = MovementSimulator(
        population, config, rng
    )

    simulator.run(600)

    assert population.count == 1000

    assert np.array_equal(
        population.ids,
        original_ids
    )


def test_unit_directions(config):

    rng = np.random.default_rng(42)

    population = initialize_population(
        config, rng
    )

    simulator = MovementSimulator(
        population, config, rng
    )

    simulator.run(600)

    norms = np.linalg.norm(
        population.directions,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-8
    )


def test_boundaries(config):

    rng = np.random.default_rng(42)

    population = initialize_population(
        config, rng
    )

    simulator = MovementSimulator(
        population, config, rng
    )

    radius = config["tank"]["diameter"] / 2

    depth = config["tank"]["water_depth"]

    margin = (
        config["movement"]["boundary_margin_mm"]
        * 0.001
    )

    for _ in range(600):

        simulator.step()

        positions = population.positions

        radial = np.linalg.norm(
            positions[:, :2],
            axis=1
        )

        assert np.all(
            radial <= radius - margin + 1e-10
        )

        assert np.all(
            positions[:, 2] >= margin - 1e-10
        )

        assert np.all(
            positions[:, 2]
            <= depth - margin + 1e-10
        )


def test_uniform_radial_distribution():

    rng = np.random.default_rng(42)

    positions = uniform_positions(
        rng,
        count=100000,
        radius=1.5,
        depth=0.6,
        margin=0.0
    )

    radial_squared = np.sum(
        positions[:, :2] ** 2,
        axis=1
    )

    expected = 1.5**2 / 2.0

    assert np.isclose(
        radial_squared.mean(),
        expected,
        rtol=0.02
    )


def test_sampling_region():

    region = SamplingRegion(
        center=[0.0, 0.0, 0.3],
        dimensions=[0.20, 0.025, 0.20]
    )

    positions = np.array([
        [0.0, 0.0, 0.3],
        [0.05, 0.0, 0.35],
        [0.5, 0.0, 0.3]
    ])

    assert region.count(positions) == 2

    assert np.isclose(
        region.volume_liters,
        1.0
    )


def test_reproducibility(config):

    rng1 = np.random.default_rng(42)

    rng2 = np.random.default_rng(42)

    p1 = initialize_population(config, rng1)

    p2 = initialize_population(config, rng2)

    s1 = MovementSimulator(p1, config, rng1)

    s2 = MovementSimulator(p2, config, rng2)

    s1.run(100)

    s2.run(100)

    assert np.array_equal(
        p1.positions,
        p2.positions
    )
