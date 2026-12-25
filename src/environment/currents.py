import numpy as np


MM = 0.001


def rotational_velocity(
    positions,
    radius,
    depth,
    max_speed,
    direction=1
):
    """
    Axisymmetric horizontal circulation.

    Positions: metres.
    Velocities: metres per second.
    """

    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]

    r_squared = x**2 + y**2

    radial_profile = np.clip(
        1.0 - r_squared / radius**2,
        0.0,
        1.0
    )

    vertical_profile = np.sin(
        np.pi * z / depth
    )

    coefficient = (
        direction
        * max_speed
        * 3.0 * np.sqrt(3.0)
        / (2.0 * radius)
        * radial_profile
        * vertical_profile
    )

    velocity = np.zeros_like(
        positions,
        dtype=float
    )

    velocity[:, 0] = -coefficient * y

    velocity[:, 1] = coefficient * x

    return velocity


def recirculation_velocity(
    positions,
    radius,
    depth,
    upward_speed
):
    """
    Divergence-free axisymmetric
    vertical recirculation.
    """

    x = positions[:, 0]
    y = positions[:, 1]
    z = positions[:, 2]

    q = (x**2 + y**2) / radius**2

    envelope = np.clip(
        1.0 - q,
        0.0,
        1.0
    )

    radial_coefficient = (
        -upward_speed
        * np.pi
        / (2.0 * depth)
        * envelope**2
        * np.sin(
            2.0 * np.pi * z / depth
        )
    )

    vertical_velocity = (
        upward_speed
        * envelope
        * (1.0 - 3.0 * q)
        * np.sin(
            np.pi * z / depth
        )**2
    )

    velocity = np.zeros_like(
        positions,
        dtype=float
    )

    velocity[:, 0] = (
        radial_coefficient * x
    )

    velocity[:, 1] = (
        radial_coefficient * y
    )

    velocity[:, 2] = vertical_velocity

    return velocity


class SyntheticEddies:

    def __init__(self, config, radius, depth):

        self.radius = radius
        self.depth = depth

        self.velocity_scale = (
            config["velocity_scale_mm_s"] * MM
        )

        self.num_modes = config["num_modes"]

        if self.num_modes < 1:
            raise ValueError(
                "At least one mode is required."
            )

        rng = np.random.default_rng(
            config["seed"]
        )

        wavelengths = rng.uniform(
            config["min_wavelength_m"],
            config["max_wavelength_m"],
            self.num_modes
        )

        angles = rng.uniform(
            0.0,
            2.0 * np.pi,
            self.num_modes
        )

        wave_numbers = (
            2.0 * np.pi / wavelengths
        )

        self.kx = (
            wave_numbers * np.cos(angles)
        )

        self.ky = (
            wave_numbers * np.sin(angles)
        )

        periods = rng.uniform(
            config["min_period_s"],
            config["max_period_s"],
            self.num_modes
        )

        self.omega = (
            2.0 * np.pi / periods
        )

        self.spatial_phases = rng.uniform(
            0.0,
            2.0 * np.pi,
            self.num_modes
        )

        self.temporal_phases = rng.uniform(
            0.0,
            2.0 * np.pi,
            self.num_modes
        )

        self.amplitudes = (
            self.velocity_scale
            / (
                np.sqrt(self.num_modes)
                * wave_numbers
            )
        )

    def __call__(self, positions, time):

        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]

        radius = self.radius
        depth = self.depth

        q = (x**2 + y**2) / radius**2

        boundary = np.clip(
            1.0 - q,
            0.0,
            1.0
        )

        vertical = np.sin(
            np.pi * z / depth
        )**2

        envelope = (
            boundary**2 * vertical
        )

        envelope_dx = (
            -4.0 * x
            / radius**2
            * boundary
            * vertical
        )

        envelope_dy = (
            -4.0 * y
            / radius**2
            * boundary
            * vertical
        )

        velocity = np.zeros_like(
            positions,
            dtype=float
        )

        for m in range(self.num_modes):

            spatial_phase = (
                self.kx[m] * x
                + self.ky[m] * y
                + self.spatial_phases[m]
            )

            amplitude = (
                self.amplitudes[m]
                * np.cos(
                    self.omega[m] * time
                    + self.temporal_phases[m]
                )
            )

            sine = np.sin(spatial_phase)

            cosine = np.cos(spatial_phase)

            velocity[:, 0] += amplitude * (
                envelope_dy * sine
                + envelope * self.ky[m] * cosine
            )

            velocity[:, 1] -= amplitude * (
                envelope_dx * sine
                + envelope * self.kx[m] * cosine
            )

        return velocity



class WaterVelocityField:

    def __init__(self, config):

        self.config = config["hydrodynamics"]

        self.radius = (
            config["tank"]["diameter"] / 2.0
        )

        self.depth = (
            config["tank"]["water_depth"]
        )

        fluctuations = self.config[
            "fluctuations"
        ]

        self.eddies = None

        if (
            self.config["enabled"]
            and fluctuations["enabled"]
        ):

            self.eddies = SyntheticEddies(
                fluctuations,
                self.radius,
                self.depth
            )

    def __call__(self, positions, time):

        velocity = np.zeros_like(
            positions,
            dtype=float
        )

        if not self.config["enabled"]:
            return velocity

        rotation = self.config["rotation"]

        if rotation["enabled"]:

            velocity += rotational_velocity(
                positions,
                self.radius,
                self.depth,
                rotation["max_speed_mm_s"] * MM,
                rotation["direction"]
            )

        aeration = self.config["aeration"]

        if aeration["enabled"]:

            velocity += recirculation_velocity(
                positions,
                self.radius,
                self.depth,
                aeration["upward_speed_mm_s"] * MM
            )

        if self.eddies is not None:

            velocity += self.eddies(
                positions,
                time
            )

        return velocity
