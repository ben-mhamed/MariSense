
import bpy
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))

from src.rendering.pose_bank import (
    build_pose_bank
)


def main():

    with open(
        ROOT / "configs" / "simulation.json",
        "r"
    ) as file:

        config = json.load(file)

    source = (
        ROOT / "assets" / "larvae"
        / "zoea_III_animated.blend"
    )

    bpy.ops.wm.open_mainfile(
        filepath=str(source)
    )

    root = bpy.data.objects[
        "Zoea_III_Root"
    ]

    rendering = config[
        "population_rendering"
    ]

    collection, poses = build_pose_bank(
        root=root,
        pose_count=rendering[
            "pose_bank_size"
        ],
        cycle_seconds=rendering[
            "animation_cycle_seconds"
        ],
        fps=bpy.context.scene.render.fps
    )

    # Preserve the collection as an asset.
    collection.use_fake_user = True

    # Remove everything except baked poses.
    keep = set(poses)

    for obj in list(bpy.data.objects):

        if obj not in keep:

            bpy.data.objects.remove(
                obj,
                do_unlink=True
            )

    output = (
        ROOT / "assets" / "larvae"
        / "zoea_III_pose_bank.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Pose bank completed.")

    print(
        f"Number of poses: {len(poses)}"
    )

    print(
        f"Vertices in first pose: "
        f"{len(poses[0].data.vertices)}"
    )

    print(f"Saved to: {output}")


if __name__ == "__main__":

    main()
