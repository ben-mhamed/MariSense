
from pathlib import Path

import numpy as np


class ParticleLoader:

    def __init__(self, directory):

        self.directory = Path(directory)

        self.files = sorted(
            self.directory.glob(
                "particles_*.npz"
            )
        )

        if not self.files:

            raise RuntimeError(
                "No particle snapshots found."
            )

        self.times = []

        for path in self.files:

            with np.load(path) as data:

                self.times.append(
                    float(data["time"])
                )

        self.times = np.asarray(
            self.times
        )

        if np.any(
            np.diff(self.times) <= 0
        ):

            raise ValueError(
                "Particle times must increase."
            )

    def load(self, index):

        with np.load(
            self.files[index]
        ) as data:

            return {
                key: data[key].copy()
                for key in data.files
            }

    def nearest_index(self, time):

        return int(
            np.argmin(
                np.abs(self.times - time)
            )
        )

    def __len__(self):

        return len(self.files)
