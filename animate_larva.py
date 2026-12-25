
import bpy
import sys
import json

from pathlib import Path


ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


from src.biology.rigging import (
    rig_zoea_larva
)

from src.biology.animation import (
    bake_animation
)


def main():

    config_path = (
        ROOT / "configs" / "simulation.json"
    )

    with open(config_path, "r") as file:

        config = json.load(file)

    asset_path = (
        ROOT / "assets" / "larvae"
        / "zoea_III.blend"
    )

    # Load the existing static asset.
    bpy.ops.wm.open_mainfile(
        filepath=str(asset_path)
    )

    root = bpy.data.objects.get(
        "Zoea_III_Root"
    )

    if root is None:

        raise RuntimeError(
            "Larval root object not found."
        )

    parts = list(root.children)

    # Create and attach the skeleton.
    rig = rig_zoea_larva(
        root,
        parts
    )

    animation_config = config["animation"]

    fps = config["simulation"]["fps"]

    duration = animation_config[
        "preview_duration_seconds"
    ]

    # Bake the procedural animation.
    last_frame = bake_animation(
        rig,
        animation_config,
        fps=fps,
        duration=duration
    )

    scene = bpy.context.scene

    scene.render.fps = fps
    scene.render.fps_base = 1.0

    scene.frame_start = 1

    # Exclude the duplicate endpoint
    # from the playback loop.
    scene.frame_end = last_frame - 1

    scene.frame_set(1)

    # Select the rig for inspection.
    bpy.ops.object.select_all(
        action="DESELECT"
    )

    rig.select_set(True)

    bpy.context.view_layer.objects.active = rig

    output = (
        ROOT / "assets" / "larvae"
        / "zoea_III_animated.blend"
    )

    bpy.ops.wm.save_as_mainfile(
        filepath=str(output)
    )

    print("Larval animation created.")
    print(f"Number of bones: {len(rig.data.bones)}")
    print(f"Keyframed poses: {last_frame}")
    print(f"Saved to: {output}")


if __name__ == "__main__":

    main()
