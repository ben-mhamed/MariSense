
import numpy as np

from src.simulation.population import (
    normalize,
    MM
)

from src.biology.behaviour import (
    update_behaviour
)

from src.simulation.boundaries import (
    enforce_boundaries
)

from src.sampling.chamber_geometry import (
    ChamberGeometry
)

from src.sampling.collisions import (
    ChamberCollisionHandler
)


def perpendicular_component(
    vectors,
    directions
):

    projection = np.sum(
        vectors * directions,
        axis=1,
        keepdims=True
    )

    return (
        vectors
        - projection * directions
    )


def update_directions(
    population,
    config,
    rng,
    dt
):

    directions = population.directions

    # Random rotational perturbation.
    noise = rng.normal(
        size=directions.shape
    )

    noise = perpendicular_component(
        noise,
        directions
    )

    perturbation = (
        config["directional_noise"]
        * np.sqrt(dt)
        * noise
    )

    # Optional phototaxis.
    strength = config[
        "phototaxis_strength"
    ]

    if strength != 0.0:

        light_position = np.asarray(
            config["light_position_m"]
        )

        light_directions = normalize(
            light_position
            - population.positions
        )

        attraction = perpendicular_component(
            light_directions,
            directions
        )

        perturbation += (
            strength * dt * attraction
        )

    population.directions[:] = normalize(
        directions + perturbation
    )


def still_water(positions, time):

    return np.zeros_like(positions)


class MovementSimulator:

    def __init__(
        self,
        population,
        config,
        rng,
        current_field=None
    ):

        self.population = population

        self.config = config

        self.rng = rng

        self.time = 0.0

        self.dt = (
            1.0 / config["simulation"]["fps"]
        )

        self.current_field = (
            current_field
            if current_field is not None
            else still_water
        )

        self.velocities = np.zeros_like(
            population.positions
        )



        self.chamber_collision = None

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
                ["larval_clearance_mm"] * 0.001
            )

            self.chamber_collision = (
                ChamberCollisionHandler(
                    geometry,
                    clearance=clearance
                )
            )


    def step(self):

        population = self.population

        movement = self.config["movement"]

        tank = self.config["tank"]

        # 1. Update behavioural states.
        update_behaviour(
            population,
            movement,
            self.rng,
            self.dt
        )

        # 2. Update swimming directions.
        update_directions(
            population,
            movement,
            self.rng,
            self.dt
        )

        # 3. Calculate active swimming speed.
        multipliers = np.asarray(
            movement["state_speed_multipliers"]
        )

        active_speeds = (
            population.speeds
            * multipliers[population.states]
        )

        swimming_velocity = (
            active_speeds[:, None]
            * population.directions
        )

        # 4. Evaluate the local water current.
        water_velocity = self.current_field(
            population.positions,
            self.time
        )

        # 5. Combine swimming and water movement.
        velocity = (
            swimming_velocity
            + water_velocity
        )

        velocity[:, 2] += (
            movement["vertical_drift_mm_s"] * MM
        )

        previous_positions = (
            population.positions.copy()
        )

        # 6. Integrate the position.
        population.positions += (
            velocity * self.dt
        )

        if self.chamber_collision is not None:

            self.chamber_collision.resolve(
                previous=previous_positions,
                proposed=population.positions,
                directions=population.directions
            )

        # 7. Enforce tank boundaries.
        enforce_boundaries(
            population,
            radius=tank["diameter"] / 2,
            depth=tank["water_depth"],
            margin=(
                movement["boundary_margin_mm"] * MM
            )
        )

        # 8. Record actual numerical displacement.
        self.velocities[:] = (
            population.positions
            - previous_positions
        ) / self.dt

        self.time += self.dt

    def run(self, steps):

        for _ in range(steps):

            self.step()
