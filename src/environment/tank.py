
import bpy
import math


def create_tank(
    diameter=3.0,
    height=0.8,
    wall_thickness=0.02,
    floor_thickness=0.03,
    segments=128
):
    """
    Create an open cylindrical aquaculture tank.

    All dimensions are expressed in metres.
    The internal floor is located at z = 0.
    """

    inner_radius = diameter / 2
    outer_radius = inner_radius + wall_thickness

    vertices = []
    faces = []

    # Four circular rings defining the tank cross-section.
    rings = [
        (outer_radius, -floor_thickness),
        (outer_radius, height),
        (inner_radius, height),
        (inner_radius, 0.0)
    ]

    # Generate vertices for every circular ring.
    for radius, z in rings:

        for i in range(segments):

            angle = 2 * math.pi * i / segments

            x = radius * math.cos(angle)
            y = radius * math.sin(angle)

            vertices.append((x, y, z))

    # Connect consecutive rings with quadrilateral faces.
    for ring in range(3):

        for i in range(segments):

            j = (i + 1) % segments

            a = ring * segments + i
            b = ring * segments + j
            c = (ring + 1) * segments + j
            d = (ring + 1) * segments + i

            faces.append((a, b, c, d))

    # Close the external bottom.
    faces.append(
        tuple(reversed(range(segments)))
    )

    # Close the internal floor.
    faces.append(
        tuple(range(3 * segments, 4 * segments))
    )

    # Create the Blender mesh.
    mesh = bpy.data.meshes.new("TankMesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()

    # Create and register the Blender object.
    tank = bpy.data.objects.new(
        "AquacultureTank",
        mesh
    )

    bpy.context.collection.objects.link(tank)

    # Smooth the curved walls, but not the floor or rim.
    for polygon in mesh.polygons:
        polygon.use_smooth = (
            polygon.index < segments
            or 2 * segments <= polygon.index < 3 * segments
        )

    return tank



def create_tank_material():

    material = bpy.data.materials.new(
        name="BlueFiberglass"
    )

    material.use_nodes = True

    bsdf = material.node_tree.nodes.get(
        "Principled BSDF"
    )

    bsdf.inputs["Base Color"].default_value = (
        0.025,
        0.22,
        0.42,
        1.0
    )

    bsdf.inputs["Roughness"].default_value = 0.35
    bsdf.inputs["Metallic"].default_value = 0.0

    material.diffuse_color = (
        0.025, 0.22, 0.42, 1.0
    )

    return material
