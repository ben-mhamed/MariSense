
import numpy as np

from src.rendering.orientation import (
    directions_to_rotations,
    generate_roll_angles
)

from src.rendering.instances import (
    update_population_mesh,
    calculate_pose_indices
)


class PopulationController:

    def __init__(
        self,
        obj,
        loader,
        indices,
        config
    ):

        self.obj = obj

        self.loader = loader

        self.indices = indices

        self.config = config

        self.rendering = config[
            "population_rendering"
        ]

        self.metadata = loader.metadata

        self.roll_angles = (
            generate_roll_angles(
                loader.population_size
            )
        )

        if not self.rendering[
            "enable_random_roll"
        ]:

            self.roll_angles[:] = 0.0

        self.scales = self.metadata[
            "sizes"
        ][indices]

        if not self.rendering[
            "enable_size_variation"
        ]:

            self.scales = np.ones(
                len(indices)
            )

    def apply_snapshot(self, snapshot):

        indices = self.indices

        time = float(snapshot["time"])

        rotations = directions_to_rotations(
            snapshot["directions"][indices],
            self.roll_angles[indices]
        )

        pose_indices = calculate_pose_indices(
            time=time,
            offsets=self.metadata[
                "animation_offsets"
            ][indices],
            speeds=self.metadata[
                "animation_speeds"
            ][indices],
            pose_count=self.rendering[
                "pose_bank_size"
            ],
            cycle_seconds=self.rendering[
                "animation_cycle_seconds"
            ]
        )

        update_population_mesh(
            obj=self.obj,
            positions=snapshot[
                "positions"
            ][indices],
            rotations=rotations,
            scales=self.scales,
            ids=self.metadata[
                "ids"
            ][indices],
            pose_indices=pose_indices,
            states=snapshot["states"][indices]
        )

        self.obj["snapshot_time_s"] = time

    def update_at_time(self, time):

        snapshot = self.loader.at_time(time)

        self.apply_snapshot(snapshot)

    def update_at_index(self, index):

        snapshot = self.loader.load(index)

        self.apply_snapshot(snapshot)
