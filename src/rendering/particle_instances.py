
import bpy
import numpy as np

from src.rendering.instances import (
    set_float_attribute,
    set_integer_attribute
)


def create_particle_object(name):

    mesh = bpy.data.meshes.new(
        f"{name}_Points"
    )

    obj = bpy.data.objects.new(
        name,
        mesh
    )

    bpy.context.collection.objects.link(
        obj
    )

    return obj


def update_particle_object(
    obj,
    positions,
    diameters,
    ids
):

    count = len(positions)

    mesh = obj.data

    # Bubble populations can change size.
    if len(mesh.vertices) != count:

        new_mesh = bpy.data.meshes.new(
            f"{obj.name}_Points"
        )

        new_mesh.vertices.add(count)

        obj.data = new_mesh

        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)

        mesh = new_mesh

    if count > 0:

        mesh.vertices.foreach_set(
            "co",
            np.asarray(
                positions,
                dtype=np.float32
            ).ravel()
        )

    set_float_attribute(
        mesh,
        "particle_radius",
        diameters / 2
    )

    set_integer_attribute(
        mesh,
        "particle_id",
        ids
    )

    mesh.update()

    obj.update_tag()



def create_particle_nodes(
    obj,
    material,
    subdivisions=1
):

    group = bpy.data.node_groups.new(
        f"{obj.name}_Geometry",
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

    source.location = (-600, 250)

    output = nodes.new(
        "NodeGroupOutput"
    )

    output.location = (500, 250)

    sphere = nodes.new(
        "GeometryNodeMeshIcoSphere"
    )

    sphere.location = (-600, 0)

    # Unit-radius source geometry.
    sphere.inputs[
        "Radius"
    ].default_value = 1.0

    sphere.inputs[
        "Subdivisions"
    ].default_value = subdivisions

    radius = nodes.new(
        "GeometryNodeInputNamedAttribute"
    )

    radius.data_type = "FLOAT"

    radius.inputs[
        "Name"
    ].default_value = "particle_radius"

    radius.location = (-600, -250)

    set_material = nodes.new(
        "GeometryNodeSetMaterial"
    )

    set_material.location = (-300, 0)

    set_material.inputs[
        "Material"
    ].default_value = material

    instance = nodes.new(
        "GeometryNodeInstanceOnPoints"
    )

    instance.location = (100, 250)

    links.new(
        source.outputs["Geometry"],
        instance.inputs["Points"]
    )

    links.new(
        sphere.outputs["Mesh"],
        set_material.inputs["Geometry"]
    )

    links.new(
        set_material.outputs["Geometry"],
        instance.inputs["Instance"]
    )

    links.new(
        radius.outputs["Attribute"],
        instance.inputs["Scale"]
    )

    links.new(
        instance.outputs["Instances"],
        output.inputs["Geometry"]
    )

    modifier = obj.modifiers.new(
        "ParticleInstancing",
        "NODES"
    )

    modifier.node_group = group

    return modifier


