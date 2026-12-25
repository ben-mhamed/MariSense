
import numpy as np


def region_flux(
    region,
    velocity_field,
    time,
    resolution=20,
    open_axes=(0, 1, 2)
):
    """
    Estimate inward and outward water flux
    through selected faces of a rectangular
    virtual region.

    Returns cubic metres per second.
    """

    inflow = 0.0
    outflow = 0.0

    for axis in open_axes:

        other_axes = [
            a for a in range(3)
            if a != axis
        ]

        a, b = other_axes

        # Midpoint quadrature.
        fractions = (
            np.arange(resolution) + 0.5
        ) / resolution

        A, B = np.meshgrid(
            fractions,
            fractions
        )

        area = (
            region.dimensions[a]
            * region.dimensions[b]
        )

        element_area = (
            area / resolution**2
        )

        for side in [-1, 1]:

            points = np.zeros(
                (resolution**2, 3)
            )

            points[:, axis] = (
                region.center[axis]
                + side
                * region.dimensions[axis] / 2
            )

            points[:, a] = (
                region.minimum[a]
                + A.ravel()
                * region.dimensions[a]
            )

            points[:, b] = (
                region.minimum[b]
                + B.ravel()
                * region.dimensions[b]
            )

            velocities = velocity_field(
                points,
                time
            )

            normal_velocity = (
                side * velocities[:, axis]
            )

            outflow += (
                np.maximum(
                    normal_velocity, 0.0
                ).sum()
                * element_area
            )

            inflow += (
                np.maximum(
                    -normal_velocity, 0.0
                ).sum()
                * element_area
            )

    return inflow, outflow


def nominal_exchange_time(
    region,
    inflow
):

    if inflow <= 0.0:
        return np.inf

    return region.volume_m3 / inflow
