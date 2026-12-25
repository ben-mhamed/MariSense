
import numpy as np


def enforce_boundaries(
    population,
    radius,
    depth,
    margin
):

    positions = population.positions

    directions = population.directions

    max_radius = radius - margin

    # Cylindrical side wall.
    radial_distance = np.linalg.norm(
        positions[:, :2],
        axis=1
    )

    outside = radial_distance > max_radius

    if np.any(outside):

        indices = np.flatnonzero(outside)

        normals = (
            positions[indices, :2]
            / radial_distance[indices, None]
        )

        # Reflect the radial overshoot.
        reflected_radius = (
            2.0 * max_radius
            - radial_distance[indices]
        )

        reflected_radius = np.clip(
            reflected_radius,
            0.0,
            max_radius
        )

        positions[indices, :2] = (
            normals
            * reflected_radius[:, None]
        )

        # Reflect outward swimming directions.
        dot = np.sum(
            directions[indices, :2] * normals,
            axis=1
        )

        outward = dot > 0.0

        selected = indices[outward]

        directions[selected, :2] -= (
            2.0
            * dot[outward, None]
            * normals[outward]
        )

    # Tank floor.
    below = positions[:, 2] < margin

    positions[below, 2] = (
        2.0 * margin
        - positions[below, 2]
    )

    directions[below, 2] = np.abs(
        directions[below, 2]
    )

    # Water surface.
    upper = depth - margin

    above = positions[:, 2] > upper

    positions[above, 2] = (
        2.0 * upper
        - positions[above, 2]
    )

    directions[above, 2] = -np.abs(
        directions[above, 2]
    )

    # Final numerical safeguard.
    positions[:, 2] = np.clip(
        positions[:, 2],
        margin,
        upper
    )
