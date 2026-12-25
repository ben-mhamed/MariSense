
import numpy as np

from src.sampling.chamber_geometry import (
    ChamberGeometry
)


class ChamberOccupancy:

    def __init__(self, config):

        self.geometry = ChamberGeometry(
            config["sampling"]
        )

    def contains(self, positions):

        return self.geometry.contains(
            positions
        )

    def count(self, positions):

        return int(
            self.contains(positions).sum()
        )

    def occupant_ids(self, positions, ids):

        return ids[
            self.contains(positions)
        ]

    @property
    def volume_liters(self):

        return self.geometry.volume_liters

    @property
    def volume_m3(self):

        return self.geometry.volume_m3
