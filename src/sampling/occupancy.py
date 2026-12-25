
import numpy as np


class SamplingRegion:

    def __init__(self, center, dimensions):

        self.center = np.asarray(
            center,
            dtype=float
        )

        self.dimensions = np.asarray(
            dimensions,
            dtype=float
        )

        if np.any(self.dimensions <= 0):

            raise ValueError(
                "Dimensions must be positive."
            )

        self.minimum = (
            self.center
            - self.dimensions / 2
        )

        self.maximum = (
            self.center
            + self.dimensions / 2
        )

    @property
    def volume_m3(self):

        return float(
            np.prod(self.dimensions)
        )

    @property
    def volume_liters(self):

        return self.volume_m3 * 1000.0

    def contains(self, positions):

        return np.all(
            (positions >= self.minimum)
            & (positions < self.maximum),
            axis=1
        )

    def count(self, positions):

        return int(
            np.count_nonzero(
                self.contains(positions)
            )
        )

    def occupant_ids(self, positions, ids):

        return ids[
            self.contains(positions)
        ]
