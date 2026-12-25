
from pathlib import Path

import numpy as np


class TrajectoryLoader:

    def __init__(self, directory):

        self.directory = Path(directory)

        self.files = sorted(
            self.directory.glob(
                "snapshot_*.npz"
            )
        )

        if not self.files:

            raise RuntimeError(
                "No trajectory snapshots found."
            )

        metadata_path = (
            self.directory
            / "population_metadata.npz"
        )

        with np.load(metadata_path) as data:

            self.metadata = {
                key: data[key].copy()
                for key in data.files
            }

        self.population_size = len(
            self.metadata["ids"]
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
                "Snapshot times must increase."
            )

    def load(self, index):

        with np.load(
            self.files[index]
        ) as data:

            snapshot = {
                key: data[key].copy()
                for key in data.files
            }

        if len(snapshot["positions"]) != (
            self.population_size
        ):

            raise ValueError(
                "Inconsistent population size."
            )

        return snapshot

    def __len__(self):

        return len(self.files)


    def at_time(self, time):

        if time <= self.times[0]:
            return self.load(0)

        if time >= self.times[-1]:
            return self.load(
                len(self.files) - 1
            )

        right = np.searchsorted(
            self.times,
            time,
            side="right"
        )

        left = right - 1

        a = self.load(left)
        b = self.load(right)

        fraction = (
            (time - self.times[left])
            / (
                self.times[right]
                - self.times[left]
            )
        )

        positions = (
            (1.0 - fraction)
            * a["positions"]
            + fraction
            * b["positions"]
        )

        directions = (
            (1.0 - fraction)
            * a["directions"]
            + fraction
            * b["directions"]
        )

        norms = np.linalg.norm(
            directions,
            axis=1,
            keepdims=True
        )

        valid = norms[:, 0] > 1e-8

        directions[valid] /= norms[valid]

        directions[~valid] = (
            a["directions"][~valid]
        )

        velocities = (
            (1.0 - fraction)
            * a["velocities"]
            + fraction
            * b["velocities"]
        )

        return {
            "time": time,
            "positions": positions,
            "directions": directions,
            "velocities": velocities,
            "states": a["states"]
        }

