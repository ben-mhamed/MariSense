
import json

from pathlib import Path

import numpy as np

from src.simulation.particles import (
    BubbleSystem,
    SuspendedParticleSystem
)


ROOT = Path(__file__).resolve().parents[1]


def load_config():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        return json.load(file)


def still_water(positions, time):

    return np.zeros_like(positions)


def test_emission_rate():

    config = load_config()[
        "environment_particles"
    ]["bubbles"]

    rng = np.random.default_rng(42)

    system = BubbleSystem(
        config,
        rng
    )

    for _ in range(60):

        system.emit(1.0 / 60.0)

    assert system.cloud.count == min(
        config["emission_rate_per_second"],
        config["max_population"]
    )


def test_bubble_population_limit():

    config = load_config()[
        "environment_particles"
    ]["bubbles"]

    rng = np.random.default_rng(42)

    system = BubbleSystem(
        config,
        rng
    )

    system.emit(100.0)

    assert (
        system.cloud.count
        <= config["max_population"]
    )


def test_bubble_rise():

    config = load_config()[
        "environment_particles"
    ]["bubbles"]

    rng = np.random.default_rng(42)

    system = BubbleSystem(
        config,
        rng
    )

    system.emit(0.1)

    original_z = (
        system.cloud.positions[:, 2].copy()
    )

    count = system.cloud.count

    system.step(
        dt=0.01,
        time=0.0,
        current_field=still_water,
        tank_radius=1.5,
        water_depth=0.6
    )

    assert np.all(
        system.cloud.positions[:count, 2]
        > original_z
    )


def test_unique_bubble_ids():

    config = load_config()[
        "environment_particles"
    ]["bubbles"]

    rng = np.random.default_rng(42)

    system = BubbleSystem(
        config,
        rng
    )

    for _ in range(10):

        system.emit(0.1)

    ids = system.cloud.ids

    assert len(np.unique(ids)) == len(ids)


def test_suspended_population():

    config = load_config()[
        "environment_particles"
    ]["food"]

    rng = np.random.default_rng(42)

    system = SuspendedParticleSystem(
        config,
        rng,
        tank_radius=1.5,
        water_depth=0.6
    )

    original_count = system.cloud.count

    for step in range(100):

        system.step(
            dt=1.0 / 60,
            time=step / 60,
            current_field=still_water
        )

    assert system.cloud.count == original_count

    assert np.all(
        system.cloud.positions[:, 2] >= 0
    )

    assert np.all(
        system.cloud.positions[:, 2] <= 0.6
    )


def test_surface_removal():

    config = load_config()[
        "environment_particles"
    ]["bubbles"].copy()

    rng = np.random.default_rng(42)

    system = BubbleSystem(
        config,
        rng
    )

    system.emit(0.1)

    system.cloud.positions[:, 2] = 0.5999

    system.config["emission_rate_per_second"] = 0

    system.step(
        dt=0.1,
        time=0.0,
        current_field=still_water,
        tank_radius=1.5,
        water_depth=0.6
    )

    assert system.cloud.count == 0
