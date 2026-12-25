
import numpy as np

from src.sampling.chamber_geometry import (
    ChamberGeometry
)

from src.sampling.collisions import (
    ChamberCollisionHandler,
    inside_solid_walls
)


def make_geometry(angle=0.0):

    return ChamberGeometry({
        "center_m": [0.5, 0.0, 0.3],
        "dimensions_m": [0.20, 0.025, 0.20],
        "wall_thickness_m": 0.003,
        "rotation_z_deg": angle
    })


def test_volume():

    geometry = make_geometry()

    assert np.isclose(
        geometry.volume_liters,
        1.0
    )


def test_four_walls():

    geometry = make_geometry()

    assert len(geometry.walls) == 4


def test_coordinate_transformation():

    geometry = make_geometry(45.0)

    local = np.array([
        [0.02, 0.01, 0.05]
    ])

    world = geometry.local_to_world(
        local
    )

    recovered = geometry.world_to_local(
        world
    )

    assert np.allclose(
        recovered,
        local
    )


def test_occupancy():

    geometry = make_geometry()

    positions = np.array([
        [0.5, 0.0, 0.3],
        [0.55, 0.0, 0.35],
        [0.8, 0.0, 0.3]
    ])

    assert geometry.contains(
        positions
    ).sum() == 2


def test_wall_collision():

    geometry = make_geometry()

    handler = ChamberCollisionHandler(
        geometry,
        clearance=0.002
    )

    previous = np.array([
        [0.5, -0.03, 0.3]
    ])

    proposed = np.array([
        [0.5, 0.0, 0.3]
    ])

    directions = np.array([
        [0.0, 1.0, 0.0]
    ])

    hits = handler.resolve(
        previous,
        proposed,
        directions
    )

    assert hits == 1

    assert proposed[0, 1] < -0.0175

    assert directions[0, 1] < 0


def test_open_entrance():

    geometry = make_geometry()

    handler = ChamberCollisionHandler(
        geometry
    )

    previous = np.array([
        [0.5, 0.0, 0.45]
    ])

    proposed = np.array([
        [0.5, 0.0, 0.35]
    ])

    hits = handler.resolve(
        previous,
        proposed
    )

    assert hits == 0

    assert geometry.contains(
        proposed
    )[0]


def test_solid_wall_membership():

    geometry = make_geometry()

    positions = np.array([
        [0.5, -0.014, 0.3],
        [0.5, 0.0, 0.3]
    ])

    blocked = inside_solid_walls(
        positions,
        geometry
    )

    assert blocked[0]

    assert not blocked[1]


def test_rotated_wall_collision():

    geometry = make_geometry(45.0)

    handler = ChamberCollisionHandler(
        geometry
    )

    previous = geometry.local_to_world(
        np.array([[0.0, -0.03, 0.0]])
    )

    proposed = geometry.local_to_world(
        np.array([[0.0, 0.0, 0.0]])
    )

    hits = handler.resolve(
        previous,
        proposed
    )

    assert hits == 1
