
import bpy


MM = 0.001


def mm_vector(values):
    """
    Convert a sequence of millimetre values
    into metres.
    """

    return tuple(value * MM for value in values)


def create_ellipsoid(
    name,
    location_mm,
    radii_mm,
    material,
    segments=16,
    rings=8
):
    """
    Create an ellipsoid with dimensions
    expressed in millimetres.
    """

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=segments,
        ring_count=rings,
        radius=1.0,
        location=mm_vector(location_mm)
    )

    obj = bpy.context.object
    obj.name = name

    obj.scale = mm_vector(radii_mm)

    bpy.ops.object.transform_apply(
        location=False,
        rotation=False,
        scale=True
    )

    obj.data.materials.append(material)

    for polygon in obj.data.polygons:
        polygon.use_smooth = True

    return obj


def create_tube(
    name,
    points_mm,
    radius_mm,
    material,
    resolution=4,
    bevel_resolution=1,
    taper=0.15
):
    """
    Create a curved, tapered tubular structure.
    """

    curve = bpy.data.curves.new(
        name=f"{name}_Curve",
        type="CURVE"
    )

    curve.dimensions = "3D"
    curve.resolution_u = resolution

    curve.bevel_depth = radius_mm * MM
    curve.bevel_resolution = bevel_resolution
    curve.use_fill_caps = True

    spline = curve.splines.new("BEZIER")

    spline.bezier_points.add(
        len(points_mm) - 1
    )

    for i, point in enumerate(
        spline.bezier_points
    ):

        point.co = mm_vector(points_mm[i])

        point.handle_left_type = "AUTO"
        point.handle_right_type = "AUTO"

        fraction = i / (len(points_mm) - 1)

        point.radius = (
            1.0 - fraction * (1.0 - taper)
        )

    obj = bpy.data.objects.new(name, curve)

    bpy.context.collection.objects.link(obj)

    obj.data.materials.append(material)

    return obj


def create_flat_mesh(
    name,
    vertices_mm,
    faces,
    material,
    thickness_mm=0.015
):
    """
    Create a thin biological structure.
    """

    vertices = [
        mm_vector(vertex)
        for vertex in vertices_mm
    ]

    mesh = bpy.data.meshes.new(
        f"{name}_Mesh"
    )

    mesh.from_pydata(vertices, [], faces)
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)

    bpy.context.collection.objects.link(obj)

    obj.data.materials.append(material)

    solidify = obj.modifiers.new(
        name="TissueThickness",
        type="SOLIDIFY"
    )

    solidify.thickness = thickness_mm * MM

    return obj
