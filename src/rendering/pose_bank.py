
import bpy


def create_collection(name):

    collection = bpy.data.collections.new(name)

    bpy.context.scene.collection.children.link(
        collection
    )

    return collection


def get_anatomical_objects(root):

    return [
        obj
        for obj in root.children_recursive
        if obj.type in {"MESH", "CURVE"}
    ]


def bake_anatomical_mesh(
    root,
    anatomical_objects,
    name,
    collection
):

    depsgraph = (
        bpy.context.evaluated_depsgraph_get()
    )

    # Remove root translation and rotation,
    # while preserving its physical scale.
    root_transform = (
        root.matrix_world
        .to_translation()
    )

    root_rotation = (
        root.matrix_world
        .to_quaternion()
    )

    from mathutils import Matrix

    rigid_transform = (
        Matrix.Translation(root_transform)
        @ root_rotation.to_matrix().to_4x4()
    )

    inverse_transform = (
        rigid_transform.inverted()
    )

    temporary_objects = []

    for obj in anatomical_objects:

        evaluated = obj.evaluated_get(
            depsgraph
        )

        mesh = bpy.data.meshes.new_from_object(
            evaluated,
            preserve_all_data_layers=True,
            depsgraph=depsgraph
        )

        mesh.transform(
            inverse_transform
            @ evaluated.matrix_world
        )

        temporary = bpy.data.objects.new(
            f"Temporary_{obj.name}",
            mesh
        )

        collection.objects.link(temporary)

        temporary_objects.append(temporary)

    if not temporary_objects:
        raise RuntimeError(
            "No anatomical geometry found."
        )

    bpy.ops.object.select_all(
        action="DESELECT"
    )

    for obj in temporary_objects:
        obj.select_set(True)

    active = temporary_objects[0]

    bpy.context.view_layer.objects.active = active

    bpy.ops.object.join()

    active.name = name
    active.data.name = f"{name}_Mesh"

    return active



def build_pose_bank(
    root,
    pose_count=60,
    cycle_seconds=1.0,
    fps=60
):

    scene = bpy.context.scene

    original_frame = scene.frame_current

    collection = create_collection(
        "ZoeaPoseBank"
    )

    anatomy = get_anatomical_objects(root)

    poses = []

    for index in range(pose_count):

        time = (
            cycle_seconds
            * index
            / pose_count
        )

        frame = 1.0 + time * fps

        integer_frame = int(frame)

        subframe = frame - integer_frame

        scene.frame_set(
            integer_frame,
            subframe=subframe
        )

        bpy.context.view_layer.update()

        pose = bake_anatomical_mesh(
            root=root,
            anatomical_objects=anatomy,
            name=f"ZoeaPose_{index:03d}",
            collection=collection
        )

        pose["pose_index"] = index
        pose["animation_time_s"] = time

        poses.append(pose)

        print(
            f"Generated pose "
            f"{index + 1}/{pose_count}"
        )

    scene.frame_set(original_frame)

    return collection, poses
