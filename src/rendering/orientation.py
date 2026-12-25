
import numpy as np

from mathutils import Vector, Quaternion


def directions_to_rotations(
    directions,
    roll_angles=None
):

    count = len(directions)

    rotations = np.zeros(
        (count, 3),
        dtype=np.float32
    )

    if roll_angles is None:

        roll_angles = np.zeros(count)

    forward = Vector(
        (1.0, 0.0, 0.0)
    )

    for i in range(count):

        direction = Vector(
            directions[i]
        )

        if direction.length < 1e-8:

            direction = forward.copy()

        else:

            direction.normalize()

        alignment = forward.rotation_difference(
            direction
        )

        roll = Quaternion(
            (1.0, 0.0, 0.0),
            float(roll_angles[i])
        )

        orientation = alignment @ roll

        rotations[i] = tuple(
            orientation.to_euler("XYZ")
        )

    return rotations


def generate_roll_angles(
    population_size,
    seed=456
):

    rng = np.random.default_rng(seed)

    return rng.uniform(
        -np.pi,
        np.pi,
        population_size
    ).astype(np.float32)
