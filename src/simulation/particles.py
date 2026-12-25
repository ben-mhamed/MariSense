
from dataclasses import dataclass

import numpy as np

from src.simulation.population import (
    uniform_positions
)

from src.sampling.chamber_geometry import (
    ChamberGeometry
)

from src.sampling.collisions import (
    ChamberCollisionHandler,
    inside_solid_walls
)


MM = 0.001

BUBBLE = 0
MICROALGAE = 1
FOOD = 2
DEBRIS = 3


@dataclass
class ParticleCloud:

    ids: np.ndarray
    positions: np.ndarray
    diameters: np.ndarray
    phases: np.ndarray

    @property
    def count(self):

        return len(self.ids)



class BubbleSystem:

    def __init__(self, config, rng):

        self.config = config
        self.rng = rng

        self.emission_remainder = 0.0
        self.next_id = 0

        self.cloud = ParticleCloud(
            ids=np.empty(0, dtype=np.int64),
            positions=np.empty((0, 3)),
            diameters=np.empty(0),
            phases=np.empty(0)
        )
        self.chamber_collision = None

    def emit(self, dt):

        config = self.config

        expected = (
            config["emission_rate_per_second"]
            * dt
            + self.emission_remainder
        )

        count = int(expected)

        self.emission_remainder = (
            expected - count
        )

        available = max(
            0,
            config["max_population"]
            - self.cloud.count
        )

        count = min(count, available)

        if count == 0:
            return

        diffuser = config["diffuser"]

        center = np.asarray(
            diffuser["position_m"]
        )

        r = (
            diffuser["radius_m"]
            * np.sqrt(self.rng.random(count))
        )

        theta = self.rng.uniform(
            0.0,
            2.0 * np.pi,
            count
        )

        diameters = self.rng.uniform(
            config["min_diameter_mm"],
            config["max_diameter_mm"],
            count
        ) * MM

        positions = np.column_stack([
            center[0] + r * np.cos(theta),
            center[1] + r * np.sin(theta),
            center[2]
            + diffuser["height_m"]
            + diameters / 2
        ])

        ids = np.arange(
            self.next_id,
            self.next_id + count,
            dtype=np.int64
        )

        self.next_id += count

        phases = self.rng.uniform(
            0.0,
            2.0 * np.pi,
            count
        )

        self.cloud.ids = np.concatenate([
            self.cloud.ids,
            ids
        ])

        self.cloud.positions = np.concatenate([
            self.cloud.positions,
            positions
        ])

        self.cloud.diameters = np.concatenate([
            self.cloud.diameters,
            diameters
        ])

        self.cloud.phases = np.concatenate([
            self.cloud.phases,
            phases
        ])


    def step(
        self,
        dt,
        time,
        current_field,
        tank_radius,
        water_depth
    ):

        self.emit(dt)

        cloud = self.cloud

        if cloud.count == 0:
            return

        config = self.config

        velocity = current_field(
            cloud.positions,
            time
        )

        reference_diameter = (
            config["reference_diameter_mm"]
            * MM
        )

        rise_speed = (
            config["reference_rise_speed_mm_s"]
            * MM
            * (
                cloud.diameters
                / reference_diameter
            ) ** config["rise_speed_exponent"]
        )

        velocity[:, 2] += rise_speed

        phase = (
            2.0 * np.pi
            * config["wobble_frequency_hz"]
            * time
            + cloud.phases
        )

        wobble = (
            config["wobble_speed_mm_s"] * MM
        )

        velocity[:, 0] += (
            wobble * np.sin(phase)
        )

        velocity[:, 1] += (
            wobble * np.cos(phase)
        )

        previous_positions = cloud.positions.copy()

        cloud.positions += velocity * dt

        if self.chamber_collision is not None:

            self.chamber_collision.resolve(
                previous=previous_positions,
                proposed=cloud.positions
            )


        # Keep bubbles inside the side wall.
        radial = np.linalg.norm(
            cloud.positions[:, :2],
            axis=1
        )

        maximum = (
            tank_radius
            - cloud.diameters / 2
        )

        outside = radial > maximum

        cloud.positions[outside, :2] *= (
            maximum[outside]
            / radial[outside]
        )[:, None]

        # Prevent bubbles from going below
        # the tank floor.
        cloud.positions[:, 2] = np.maximum(
            cloud.positions[:, 2],
            cloud.diameters / 2
        )

        # Remove bubbles touching the surface.
        alive = (
            cloud.positions[:, 2]
            + cloud.diameters / 2
            < water_depth
        )

        cloud.ids = cloud.ids[alive]

        cloud.positions = (
            cloud.positions[alive]
        )

        cloud.diameters = (
            cloud.diameters[alive]
        )

        cloud.phases = cloud.phases[alive]



class SuspendedParticleSystem:

    def __init__(
        self,
        config,
        rng,
        tank_radius,
        water_depth
    ):

        self.config = config
        self.rng = rng

        self.tank_radius = tank_radius
        self.water_depth = water_depth

        self.chamber_collision = None

        count = config["population"]

        diameters = rng.uniform(
            config["min_diameter_mm"],
            config["max_diameter_mm"],
            count
        ) * MM

        margin = (
            config["max_diameter_mm"]
            * MM / 2
        )

        positions = uniform_positions(
            rng,
            count,
            tank_radius,
            water_depth,
            margin
        )

        self.cloud = ParticleCloud(
            ids=np.arange(
                count,
                dtype=np.int64
            ),
            positions=positions,
            diameters=diameters,
            phases=rng.uniform(
                0.0,
                2.0 * np.pi,
                count
            )
        )

    def step(
        self,
        dt,
        time,
        current_field
    ):

        cloud = self.cloud

        velocity = current_field(
            cloud.positions,
            time
        )

        velocity[:, 2] -= (
            self.config[
                "settling_speed_mm_s"
            ] * MM
        )


        previous_positions = cloud.positions.copy()

        cloud.positions += velocity * dt

        if self.chamber_collision is not None:

            self.chamber_collision.resolve(
                previous=previous_positions,
                proposed=cloud.positions
            )


        # Side-wall boundary.
        radial = np.linalg.norm(
            cloud.positions[:, :2],
            axis=1
        )

        maximum = (
            self.tank_radius
            - cloud.diameters / 2
        )

        outside = radial > maximum

        cloud.positions[outside, :2] *= (
            maximum[outside]
            / radial[outside]
        )[:, None]

        # Floor and surface boundaries.
        radius = cloud.diameters / 2

        cloud.positions[:, 2] = np.clip(
            cloud.positions[:, 2],
            radius,
            self.water_depth - radius
        )



class EnvironmentalParticleSimulator:

    def __init__(
        self,
        config,
        current_field
    ):

        self.config = config[
            "environment_particles"
        ]

        self.current_field = current_field

        self.rng = np.random.default_rng(
            self.config["seed"]
        )

        self.radius = (
            config["tank"]["diameter"] / 2
        )

        self.depth = (
            config["tank"]["water_depth"]
        )

        self.bubbles = None

        self.suspended = {}

        if not self.config["enabled"]:
            return

        if self.config["bubbles"]["enabled"]:

            self.bubbles = BubbleSystem(
                self.config["bubbles"],
                self.rng
            )

        for name in [
            "microalgae",
            "food",
            "debris"
        ]:

            settings = self.config[name]

            if settings["enabled"]:

                self.suspended[name] = (
                    SuspendedParticleSystem(
                        settings,
                        self.rng,
                        self.radius,
                        self.depth
                    )
                )


        sampling = config.get("sampling", {})

        if (
            sampling.get("enabled", False)
            and sampling.get("collision", {}).get(
                "enabled", False
            )
        ):

            geometry = ChamberGeometry(sampling)

            systems = dict(self.suspended)

            if self.bubbles is not None:

                systems["bubbles"] = self.bubbles

            for name, system in systems.items():

                clearance = (
                    self.config[name]
                    ["max_diameter_mm"] * MM / 2
                )

                system.chamber_collision = (
                    ChamberCollisionHandler(
                        geometry,
                        clearance=clearance
                    )
                )

                cloud = system.cloud

                for attempt in range(100):

                    blocked = inside_solid_walls(
                        cloud.positions,
                        geometry,
                        clearance
                    )

                    if not blocked.any():
                        break

                    cloud.positions[blocked] = (
                        uniform_positions(
                            self.rng,
                            int(blocked.sum()),
                            self.radius,
                            self.depth,
                            clearance
                        )
                    )

                if inside_solid_walls(
                    cloud.positions,
                    geometry,
                    clearance
                ).any():

                    raise RuntimeError(
                        "Particle initialization failed."
                    )


    def step(self, dt, time):

        if self.bubbles is not None:

            self.bubbles.step(
                dt,
                time,
                self.current_field,
                self.radius,
                self.depth
            )

        for system in self.suspended.values():

            system.step(
                dt,
                time,
                self.current_field
            )

    def snapshot(self):

        result = {}

        systems = dict(self.suspended)

        if self.bubbles is not None:

            systems["bubbles"] = self.bubbles

        for name, system in systems.items():

            cloud = system.cloud

            result[f"{name}_ids"] = (
                cloud.ids.copy()
            )

            result[f"{name}_positions"] = (
                cloud.positions.astype(
                    np.float32
                )
            )

            result[f"{name}_diameters"] = (
                cloud.diameters.astype(
                    np.float32
                )
            )

        return result
