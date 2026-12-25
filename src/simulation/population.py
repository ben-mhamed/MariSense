
from dataclasses import dataclass

import numpy as np

from src.sampling.chamber_geometry import (
    ChamberGeometry
)

from src.sampling.collisions import (
    inside_solid_walls
)


ACTIVE = 0
DRIFT = 1
BURST = 2

MM = 0.001


@dataclass
class Population:

    ids: np.ndarray
    positions: np.ndarray
    directions: np.ndarray
    speeds: np.ndarray
    states: np.ndarray
    sizes: np.ndarray
    animation_offsets: np.ndarray
    animation_speeds: np.ndarray

    @property
    def count(self):

        return len(self.ids)


def normalize(vectors):

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    return vectors / np.maximum(
        norms, 1e-12
    )


def random_directions(rng, count):

    vectors = rng.normal(
        size=(count, 3)
    )

    return normalize(vectors)


def uniform_positions(
    rng,
    count,
    radius,
    depth,
    margin
):

    r = (radius - margin) * np.sqrt(
        rng.random(count)
    )

    theta = rng.uniform(
        0.0, 2.0 * np.pi, count
    )

    x = r * np.cos(theta)

    y = r * np.sin(theta)

    z = rng.uniform(
        margin,
        depth - margin,
        count
    )

    return np.column_stack((x, y, z))


def clustered_positions(
    rng,
    count,
    radius,
    depth,
    margin,
    center,
    std
):

    accepted = []
    remaining = count

    while remaining > 0:

        candidates = rng.normal(
            loc=center,
            scale=std,
            size=(max(remaining * 2, 100), 3)
        )

        radial_distance = np.linalg.norm(
            candidates[:, :2],
            axis=1
        )

        valid = (
            (radial_distance <= radius - margin)
            & (candidates[:, 2] >= margin)
            & (candidates[:, 2] <= depth - margin)
        )

        selected = candidates[valid][:remaining]

        accepted.append(selected)

        remaining -= len(selected)

    return np.concatenate(accepted, axis=0)


def initialize_population(config, rng):

    biology = config["biology"]
    tank = config["tank"]
    movement = config["movement"]

    count = biology["population"]

    radius = tank["diameter"] / 2

    depth = tank["water_depth"]

    margin = (
        movement["boundary_margin_mm"] * MM
    )

    distribution = movement[
        "initial_distribution"
    ]

    if distribution == "uniform":

        positions = uniform_positions(
            rng,
            count,
            radius,
            depth,
            margin
        )

    elif distribution == "clustered":

        positions = clustered_positions(
            rng,
            count,
            radius,
            depth,
            margin,
            movement["cluster_center_m"],
            movement["cluster_std_m"]
        )

    else:

        raise ValueError(
            f"Unknown distribution: {distribution}"
        )



    sampling = config.get("sampling", {})

    if (
        sampling.get("enabled", False)
        and sampling.get("collision", {}).get(
            "enabled", False
        )
    ):

        geometry = ChamberGeometry(sampling)

        clearance = (
            sampling["collision"]
            ["larval_clearance_mm"] * MM
        )

        for attempt in range(100):

            blocked = inside_solid_walls(
                positions,
                geometry,
                clearance
            )

            number = int(blocked.sum())

            if number == 0:
                break

            if distribution == "uniform":

                replacements = uniform_positions(
                    rng,
                    number,
                    radius,
                    depth,
                    margin
                )

            else:

                replacements = clustered_positions(
                    rng,
                    number,
                    radius,
                    depth,
                    margin,
                    movement["cluster_center_m"],
                    movement["cluster_std_m"]
                )

            positions[blocked] = replacements

        if inside_solid_walls(
            positions,
            geometry,
            clearance
        ).any():

            raise RuntimeError(
                "Could not initialize larvae "
                "outside chamber walls."
            )



    directions = random_directions(
        rng, count
    )

    speeds = rng.normal(
        movement["mean_speed_mm_s"],
        movement["speed_std_mm_s"],
        count
    )

    speeds = np.clip(
        speeds,
        movement["min_speed_mm_s"],
        movement["max_speed_mm_s"]
    ) * MM

    states = np.full(
        count,
        ACTIVE,
        dtype=np.int8
    )

    variation = biology["length_variation"]

    sizes = rng.uniform(
        1.0 - variation,
        1.0 + variation,
        count
    )

    animation_offsets = rng.uniform(
        0.0,
        movement["animation_cycle_seconds"],
        count
    )

    animation_speeds = rng.normal(
        1.0,
        movement["animation_speed_std"],
        count
    )

    animation_speeds = np.clip(
        animation_speeds,
        0.5,
        1.5
    )

    return Population(
        ids=np.arange(count, dtype=np.int32),
        positions=positions,
        directions=directions,
        speeds=speeds,
        states=states,
        sizes=sizes,
        animation_offsets=animation_offsets,
        animation_speeds=animation_speeds
    )
