
import bpy

from mathutils import Vector

from src.biology.geometry import MM


def create_armature(root):

    armature_data = bpy.data.armatures.new(
        "ZoeaSkeleton"
    )

    rig = bpy.data.objects.new(
        "ZoeaRig",
        armature_data
    )

    bpy.context.collection.objects.link(rig)

    rig.parent = root

    rig.show_in_front = True

    armature_data.display_type = "OCTAHEDRAL"

    bpy.ops.object.select_all(action="DESELECT")

    rig.select_set(True)

    bpy.context.view_layer.objects.active = rig

    return rig



def add_bone(
    rig,
    name,
    head_mm,
    tail_mm,
    parent=None,
    connected=False
):

    bones = rig.data.edit_bones

    bone = bones.new(name)

    bone.head = Vector(head_mm) * MM

    bone.tail = Vector(tail_mm) * MM

    if parent is not None:

        bone.parent = bones[parent]

        bone.use_connect = connected

    return bone



def create_body_bones(rig):

    add_bone(
        rig,
        name="Body",
        head_mm=(0.0, 0.0, 0.0),
        tail_mm=(0.85, 0.0, 0.0)
    )

    parent = "Body"

    for i in range(6):

        name = f"Abdomen_{i + 1:02d}"

        head_x = 0.03 - i * 0.22
        tail_x = head_x - 0.22

        head_z = -0.019 - i * 0.012
        tail_z = head_z - 0.012

        add_bone(
            rig,
            name=name,
            head_mm=(head_x, 0.0, head_z),
            tail_mm=(tail_x, 0.0, tail_z),
            parent=parent,
            connected=(i > 0)
        )

        parent = name

    add_bone(
        rig,
        name="Tail",
        head_mm=(-1.29, 0.0, -0.091),
        tail_mm=(-1.50, 0.0, -0.10),
        parent=parent,
        connected=True
    )


def create_antenna_bones(rig):

    for side, sign in [
        ("L", 1),
        ("R", -1)
    ]:

        add_bone(
            rig,
            name=f"Antenna_{side}",
            head_mm=(0.72, sign * 0.13, 0.04),
            tail_mm=(1.65, sign * 0.65, 0.20),
            parent="Body"
        )

        add_bone(
            rig,
            name=f"Antennule_{side}",
            head_mm=(0.80, sign * 0.08, 0.09),
            tail_mm=(1.26, sign * 0.20, 0.20),
            parent="Body"
        )


def create_appendage_bones(rig):

    for i in range(5):

        x = 0.65 - i * 0.13

        length = 0.30 + i * 0.025

        for side, sign in [
            ("L", 1),
            ("R", -1)
        ]:

            name = f"Appendage_{i + 1:02d}_{side}"

            add_bone(
                rig,
                name=name,
                head_mm=(
                    x,
                    sign * 0.13,
                    -0.12
                ),
                tail_mm=(
                    x - 0.12,
                    sign * (0.25 + length),
                    -0.32
                ),
                parent="Body"
            )



def parent_to_bone(obj, rig, bone_name):

    # Preserve the original world transformation.
    bpy.context.view_layer.update()

    world_matrix = obj.matrix_world.copy()

    obj.parent = rig

    obj.parent_type = "BONE"

    obj.parent_bone = bone_name

    # Prevent the object from jumping
    # when its parent changes.
    obj.matrix_world = world_matrix

    bpy.context.view_layer.update()



def attach_anatomy(rig, parts):

    for obj in parts:

        name = obj.name

        if name.startswith("Abdomen_"):

            bone_name = name

        elif name.startswith("Appendage_"):

            # Example:
            # Appendage_01_L_Seta_0
            # becomes Appendage_01_L

            bone_name = "_".join(
                name.split("_")[:3]
            )

        elif name.startswith("Antenna_"):

            bone_name = name

        elif name.startswith("Antennule_"):

            bone_name = name

        elif name.startswith(
            ("Telson", "Uropod_")
        ):

            bone_name = "Tail"

        else:

            bone_name = "Body"

        if bone_name not in rig.pose.bones:

            raise ValueError(
                f"Missing bone: {bone_name}"
            )

        parent_to_bone(
            obj,
            rig,
            bone_name
        )



def rig_zoea_larva(root, parts):

    rig = create_armature(root)

    bpy.ops.object.mode_set(mode="EDIT")

    create_body_bones(rig)

    create_antenna_bones(rig)

    create_appendage_bones(rig)

    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.context.view_layer.update()

    attach_anatomy(rig, parts)

    for bone in rig.pose.bones:

        bone.rotation_mode = "XYZ"

    return rig
