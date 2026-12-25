
from dataclasses import dataclass

import numpy as np


@dataclass
class Wall:

    name: str
    center: np.ndarray
    dimensions: np.ndarray

    @property
    def minimum(self):
        return self.center - self.dimensions / 2

    @property
    def maximum(self):
        return self.center + self.dimensions / 2


class ChamberGeometry:

    def __init__(self, config):

        self.center = np.asarray(
            config["center_m"],
            dtype=float
        )

        self.dimensions = np.asarray(
            config["dimensions_m"],
            dtype=float
        )

        self.thickness = config[
            "wall_thickness_m"
        ]

        self.angle = np.radians(
            config["rotation_z_deg"]
        )

        if np.any(self.dimensions <= 0):
            raise ValueError(
                "Invalid chamber dimensions."
            )

        if self.thickness <= 0:
            raise ValueError(
                "Wall thickness must be positive."
            )

        c = np.cos(self.angle)
        s = np.sin(self.angle)

        self.rotation = np.array([
            [c, -s, 0],
            [s,  c, 0],
            [0,  0, 1]
        ])

        self.walls = self.create_walls()

    @property
    def volume_m3(self):

        return float(
            np.prod(self.dimensions)
        )

    @property
    def volume_liters(self):

        return self.volume_m3 * 1000

    def world_to_local(self, positions):

        return (
            positions - self.center
        ) @ self.rotation

    def local_to_world(self, positions):

        return (
            positions @ self.rotation.T
            + self.center
        )

    def contains(self, positions):

        local = self.world_to_local(
            positions
        )

        half = self.dimensions / 2

        return np.all(
            (local >= -half)
            & (local < half),
            axis=1
        )

    def create_walls(self):

        w, d, h = self.dimensions
        e = self.thickness

        return [
            Wall(
                "Front",
                np.array([
                    0, -(d + e) / 2, 0
                ]),
                np.array([
                    w + 2 * e, e, h
                ])
            ),

            Wall(
                "Rear",
                np.array([
                    0, (d + e) / 2, 0
                ]),
                np.array([
                    w + 2 * e, e, h
                ])
            ),

            Wall(
                "Left",
                np.array([
                    -(w + e) / 2, 0, 0
                ]),
                np.array([
                    e, d, h
                ])
            ),

            Wall(
                "Right",
                np.array([
                    (w + e) / 2, 0, 0
                ]),
                np.array([
                    e, d, h
                ])
            )
        ]
