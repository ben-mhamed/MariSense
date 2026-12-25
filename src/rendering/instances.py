
import bpy
import numpy as np


def create_population_mesh(count):

    mesh = bpy.data.meshes.new(
        "LarvalPointMesh"
    )

    mesh.vertices.add(count)

    mesh.update()

    obj = bpy.data.objects.new(
        "LarvalPopulation",
        mesh
    )

    bpy.context.collection.objects.link(
        obj
    )

    return obj


def ensure_attribute(
    mesh,
    name,
    data_type
):

    attribute = mesh.attributes.get(name)

    if attribute is None:

        attribute = mesh.attributes.new(
            name=name,
            type=data_type,
            domain="POINT"
        )

    return attribute


def set_integer_attribute(
    mesh,
    name,
    values
):

    attribute = ensure_attribute(
        mesh,
        name,
        "INT"
    )

    attribute.data.foreach_set(
        "value",
        np.asarray(
            values,
            dtype=np.int32
        )
    )


def set_float_attribute(
    mesh,
    name,
    values
):

    attribute = ensure_attribute(
        mesh,
        name,
        "FLOAT"
    )

    attribute.data.foreach_set(
        "value",
        np.asarray(
            values,
            dtype=np.float32
        )
    )


def set_vector_attribute(
    mesh,
    name,
    values
):

    attribute = ensure_attribute(
        mesh,
        name,
        "FLOAT_VECTOR"
    )

    attribute.data.foreach_set(
        "vector",
        np.asarray(
            values,
            dtype=np.float32
        ).ravel()
    )


def calculate_pose_indices(
    time,
    offsets,
    speeds,
    pose_count,
    cycle_seconds
):

    phase = (
        (time * speeds + offsets)
        / cycle_seconds
    ) % 1.0

    indices = np.floor(
        phase * pose_count
    ).astype(np.int32)

    return np.clip(
        indices,
        0,
        pose_count - 1
    )


def update_population_mesh(
    obj,
    positions,
    rotations,
    scales,
    ids,
    pose_indices,
    states
):

    mesh = obj.data

    count = len(positions)

    if len(mesh.vertices) != count:

        raise ValueError(
            "Population mesh size mismatch."
        )

    mesh.vertices.foreach_set(
        "co",
        np.asarray(
            positions,
            dtype=np.float32
        ).ravel()
    )

    set_integer_attribute(
        mesh,
        "larva_id",
        ids
    )

    set_vector_attribute(
        mesh,
        "larva_rotation",
        rotations
    )

    set_float_attribute(
        mesh,
        "larva_scale",
        scales
    )

    set_integer_attribute(
        mesh,
        "pose_index",
        pose_indices
    )

    set_integer_attribute(
        mesh,
        "behaviour_state",
        states
    )

    mesh.update()

    obj.update_tag()


def create_named_attribute_node(
    nodes,
    name,
    data_type,
    location
):

    node = nodes.new(
        "GeometryNodeInputNamedAttribute"
    )

    node.data_type = data_type

    node.inputs["Name"].default_value = name

    node.location = location

    return node


def create_instancing_nodes(
    population_obj,
    pose_collection
):

    group = bpy.data.node_groups.new(
        "LarvalPopulationGeometry",
        "GeometryNodeTree"
    )

    group.interface.new_socket(
        name="Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry"
    )

    group.interface.new_socket(
        name="Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry"
    )

    nodes = group.nodes
    links = group.links

    group_input = nodes.new(
        "NodeGroupInput"
    )

    group_input.location = (-600, 300)

    group_output = nodes.new(
        "NodeGroupOutput"
    )

    group_output.location = (500, 300)

    collection = nodes.new(
        "GeometryNodeCollectionInfo"
    )

    collection.location = (-600, 50)

    collection.inputs[
        "Collection"
    ].default_value = pose_collection

    collection.inputs[
        "Separate Children"
    ].default_value = True

    collection.inputs[
        "Reset Children"
    ].default_value = True

    pose_index = create_named_attribute_node(
        nodes,
        "pose_index",
        "INT",
        (-600, -150)
    )

    rotation = create_named_attribute_node(
        nodes,
        "larva_rotation",
        "FLOAT_VECTOR",
        (-600, -350)
    )

    scale = create_named_attribute_node(
        nodes,
        "larva_scale",
        "FLOAT",
        (-600, -550)
    )

    instance = nodes.new(
        "GeometryNodeInstanceOnPoints"
    )

    instance.location = (100, 300)

    instance.inputs[
        "Pick Instance"
    ].default_value = True

    links.new(
        group_input.outputs["Geometry"],
        instance.inputs["Points"]
    )

    links.new(
        collection.outputs["Instances"],
        instance.inputs["Instance"]
    )

    links.new(
        pose_index.outputs["Attribute"],
        instance.inputs["Instance Index"]
    )

    links.new(
        rotation.outputs["Attribute"],
        instance.inputs["Rotation"]
    )

    links.new(
        scale.outputs["Attribute"],
        instance.inputs["Scale"]
    )

    links.new(
        instance.outputs["Instances"],
        group_output.inputs["Geometry"]
    )

    modifier = population_obj.modifiers.new(
        name="LarvalInstancing",
        type="NODES"
    )

    modifier.node_group = group

    return group



def append_pose_collection(filepath):

    with bpy.data.libraries.load(
        str(filepath),
        link=False
    ) as (source, destination):

        if "ZoeaPoseBank" not in (
            source.collections
        ):

            raise RuntimeError(
                "Pose collection not found."
            )

        destination.collections = [
            "ZoeaPoseBank"
        ]

    collection = destination.collections[0]

    if collection is None:

        raise RuntimeError(
            "Could not load pose collection."
        )

    collection.use_fake_user = True

    # Keep source geometry outside the
    # visible scene hierarchy.
    # Geometry Nodes references the collection
    # directly.

    return collection



def create_debug_geometry(
    population_obj,
    radius=0.005
):

    group = bpy.data.node_groups.new(
        "LarvalDebugGeometry",
        "GeometryNodeTree"
    )

    group.interface.new_socket(
        name="Geometry",
        in_out="INPUT",
        socket_type="NodeSocketGeometry"
    )

    group.interface.new_socket(
        name="Geometry",
        in_out="OUTPUT",
        socket_type="NodeSocketGeometry"
    )

    nodes = group.nodes
    links = group.links

    source = nodes.new(
        "NodeGroupInput"
    )

    output = nodes.new(
        "NodeGroupOutput"
    )

    sphere = nodes.new(
        "GeometryNodeMeshIcoSphere"
    )

    sphere.inputs[
        "Radius"
    ].default_value = radius

    sphere.inputs[
        "Subdivisions"
    ].default_value = 1

    instance = nodes.new(
        "GeometryNodeInstanceOnPoints"
    )

    links.new(
        source.outputs["Geometry"],
        instance.inputs["Points"]
    )

    links.new(
        sphere.outputs["Mesh"],
        instance.inputs["Instance"]
    )

    links.new(
        instance.outputs["Instances"],
        output.inputs["Geometry"]
    )

    modifier = population_obj.modifiers.new(
        name="DebugPopulation",
        type="NODES"
    )

    modifier.node_group = group

    modifier.show_render = False

    return modifier
