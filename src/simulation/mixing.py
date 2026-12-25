
import numpy as np


class TankPartition:

    def __init__(
        self,
        radius,
        depth,
        margin=0.0,
        radial_bins=4,
        angular_bins=8,
        vertical_bins=3
    ):

        self.radius = radius - margin

        self.z_min = margin

        self.z_max = depth - margin

        self.radial_bins = radial_bins
        self.angular_bins = angular_bins
        self.vertical_bins = vertical_bins

        self.num_cells = (
            radial_bins
            * angular_bins
            * vertical_bins
        )

    def cell_ids(self, positions):

        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]

        radial_fraction = (
            (x**2 + y**2)
            / self.radius**2
        )

        angular_fraction = (
            np.arctan2(y, x)
            % (2.0 * np.pi)
        ) / (2.0 * np.pi)

        vertical_fraction = (
            (z - self.z_min)
            / (self.z_max - self.z_min)
        )

        radial = np.clip(
            (radial_fraction
             * self.radial_bins).astype(int),
            0,
            self.radial_bins - 1
        )

        angular = np.clip(
            (angular_fraction
             * self.angular_bins).astype(int),
            0,
            self.angular_bins - 1
        )

        vertical = np.clip(
            (vertical_fraction
             * self.vertical_bins).astype(int),
            0,
            self.vertical_bins - 1
        )

        return (
            vertical
            * self.radial_bins
            * self.angular_bins
            + radial * self.angular_bins
            + angular
        )

    def counts(self, positions):

        return np.bincount(
            self.cell_ids(positions),
            minlength=self.num_cells
        )

    def coefficient_of_variation(
        self,
        positions
    ):

        counts = self.counts(positions)

        return (
            counts.std() / counts.mean()
        )

    def uniform_reference(self, population):

        return np.sqrt(
            (self.num_cells - 1)
            / population
        )


def first_sustained_threshold(
    times,
    values,
    threshold,
    hold_seconds
):
    """
    First observed time at which the metric
    remains below the threshold for the
    requested duration.
    """

    start = None

    for t, value in zip(times, values):

        if value <= threshold:

            if start is None:
                start = t

            if t - start >= hold_seconds:
                return float(start)

        else:
            start = None

    return None
