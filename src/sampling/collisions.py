
import numpy as np


def segment_box_intersection(
    starts,
    ends,
    minimum,
    maximum
):

    delta = ends - starts

    count = len(starts)

    near = np.full(
        (count, 3), -np.inf
    )

    far = np.full(
        (count, 3), np.inf
    )

    valid = np.ones(
        count, dtype=bool
    )

    for axis in range(3):

        moving = (
            np.abs(delta[:, axis]) > 1e-12
        )

        stationary = ~moving

        valid &= ~(
            stationary
            & (
                (starts[:, axis] < minimum[axis])
                | (starts[:, axis] > maximum[axis])
            )
        )

        a = (
            minimum[axis]
            - starts[moving, axis]
        ) / delta[moving, axis]

        b = (
            maximum[axis]
            - starts[moving, axis]
        ) / delta[moving, axis]

        near[moving, axis] = np.minimum(a, b)

        far[moving, axis] = np.maximum(a, b)

    entry = near.max(axis=1)

    exit_time = far.min(axis=1)

    hit = (
        valid
        & (entry <= exit_time)
        & (entry >= 0.0)
        & (entry <= 1.0)
    )

    axis = near.argmax(axis=1)

    return hit, entry, axis



class ChamberCollisionHandler:

    def __init__(
        self,
        geometry,
        clearance=0.002
    ):

        self.geometry = geometry

        self.clearance = clearance

    def resolve(
        self,
        previous,
        proposed,
        directions=None
    ):

        geometry = self.geometry

        starts = geometry.world_to_local(
            previous
        )

        ends = geometry.world_to_local(
            proposed
        )

        delta = ends - starts

        # Broad-phase filtering.
        # Ignore agents far from the chamber.
        half = geometry.dimensions / 2

        extent = (
            half
            + geometry.thickness
            + self.clearance
        )

        candidates = np.all(
            (
                np.maximum(starts, ends)
                >= -extent
            )
            & (
                np.minimum(starts, ends)
                <= extent
            ),
            axis=1
        )

        indices = np.flatnonzero(
            candidates
        )

        if len(indices) == 0:
            return 0

        a = starts[indices]
        b = ends[indices]

        best_time = np.full(
            len(indices), np.inf
        )

        best_axis = np.zeros(
            len(indices), dtype=int
        )

        for wall in geometry.walls:

            hit, entry, axis = (
                segment_box_intersection(
                    a,
                    b,
                    wall.minimum - self.clearance,
                    wall.maximum + self.clearance
                )
            )

            better = (
                hit & (entry < best_time)
            )

            best_time[better] = entry[better]

            best_axis[better] = axis[better]

        collided = np.isfinite(best_time)

        selected = indices[collided]

        if len(selected) == 0:
            return 0

        fraction = np.maximum(
            best_time[collided] - 1e-5,
            0.0
        )

        # Stop just before the first wall.
        corrected = (
            starts[selected]
            + fraction[:, None]
            * delta[selected]
        )

        proposed[selected] = (
            geometry.local_to_world(
                corrected
            )
        )

        # Reflect outward swimming direction.
        if directions is not None:

            local_directions = (
                directions[selected]
                @ geometry.rotation
            )

            axes = best_axis[collided]

            rows = np.arange(
                len(selected)
            )

            outward = (
                local_directions[rows, axes]
                * delta[selected, axes]
                > 0
            )

            local_directions[
                rows[outward],
                axes[outward]
            ] *= -1

            directions[selected] = (
                local_directions
                @ geometry.rotation.T
            )

        return len(selected)



def inside_solid_walls(
    positions,
    geometry,
    clearance=0.0
):

    local = geometry.world_to_local(
        positions
    )

    blocked = np.zeros(
        len(positions),
        dtype=bool
    )

    for wall in geometry.walls:

        blocked |= np.all(
            (
                local
                >= wall.minimum - clearance
            )
            & (
                local
                <= wall.maximum + clearance
            ),
            axis=1
        )

    return blocked
