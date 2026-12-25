
import bpy
import sys
import json
import math

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.biology.animation import (
    oscillation,
    pose_larva
)


def test_oscillation():

    angle = oscillation(
        time=0.0,
        frequency=5.0,
        amplitude_deg=30.0
    )

    assert abs(angle) < 1e-9

    angle = oscillation(
        time=0.05,
        frequency=5.0,
        amplitude_deg=30.0
    )

    assert math.isclose(
        angle,
        math.radians(30.0),
        abs_tol=1e-9
    )


def test_rig(rig):

    assert len(rig.data.bones) == 22

    for i in range(6):

        name = f"Abdomen_{i + 1:02d}"

        assert name in rig.pose.bones

    for i in range(5):

        for side in ["L", "R"]:

            name = (
                f"Appendage_{i + 1:02d}_{side}"
            )

            assert name in rig.pose.bones


def test_periodicity(rig, config):

    pose_larva(
        rig,
        time=0.0,
        config=config
    )

    first_pose = {
        bone.name: tuple(bone.rotation_euler)
        for bone in rig.pose.bones
    }

    pose_larva(
        rig,
        time=2.0,
        config=config
    )

    for bone in rig.pose.bones:

        initial = first_pose[bone.name]

        final = tuple(bone.rotation_euler)

        for a, b in zip(initial, final):

            assert math.isclose(
                a,
                b,
                abs_tol=1e-6
            )


def main():

    asset = (
        ROOT / "assets" / "larvae"
        / "zoea_III_animated.blend"
    )

    bpy.ops.wm.open_mainfile(
        filepath=str(asset)
    )

    with open(
        ROOT / "configs" / "simulation.json"
    ) as file:

        config = json.load(file)

    rig = bpy.data.objects["ZoeaRig"]

    # Disable the baked action so it cannot
    # override the procedural test poses.
    rig.animation_data_clear()

    test_oscillation()

    test_rig(rig)

    test_periodicity(
        rig,
        config["animation"]
    )

    print("All animation tests passed.")


if __name__ == "__main__":

    main()
