import bpy

from src.biology.geometry import (
    create_ellipsoid,
    create_tube,
    create_flat_mesh
)

from src.biology.materials import (
    create_larval_materials
)


def create_cephalothorax(materials):

    body = create_ellipsoid(
        name="Cephalothorax",
        location_mm=(0.45, 0.0, 0.0),
        radii_mm=(0.45, 0.20, 0.23),
        material=materials["tissue"]
    )

    return [body]


def create_carapace(materials):

    carapace = create_ellipsoid(
        name="Carapace",
        location_mm=(0.43, 0.0, 0.04),
        radii_mm=(0.48, 0.225, 0.25),
        material=materials["carapace"]
    )

    return [carapace]


def create_abdomen(materials):

    objects = []

    num_segments = 6

    for i in range(num_segments):

        fraction = i / (num_segments - 1)

        x = -0.08 - i * 0.22

        z = -0.025 - i * 0.012

        radius_x = 0.145 - 0.025 * fraction

        radius_y = 0.165 - 0.095 * fraction

        radius_z = 0.175 - 0.095 * fraction

        segment = create_ellipsoid(
            name=f"Abdomen_{i + 1:02d}",
            location_mm=(x, 0.0, z),
            radii_mm=(
                radius_x,
                radius_y,
                radius_z
            ),
            material=materials["tissue"]
        )

        objects.append(segment)

    return objects



def create_eyes(materials):

    objects = []

    for side, sign in [
        ("L", 1),
        ("R", -1)
    ]:

        stalk = create_tube(
            name=f"EyeStalk_{side}",
            points_mm=[
                (0.65, sign * 0.13, 0.10),
                (0.76, sign * 0.22, 0.15),
                (0.81, sign * 0.27, 0.17)
            ],
            radius_mm=0.035,
            material=materials["tissue"],
            taper=0.85
        )

        eye = create_ellipsoid(
            name=f"Eye_{side}",
            location_mm=(
                0.83,
                sign * 0.28,
                0.17
            ),
            radii_mm=(0.075, 0.065, 0.07),
            material=materials["eyes"]
        )

        objects.extend([stalk, eye])

    return objects


def create_antennae(materials):

    objects = []

    for side, sign in [
        ("L", 1),
        ("R", -1)
    ]:

        antenna = create_tube(
            name=f"Antenna_{side}",
            points_mm=[
                (0.72, sign * 0.13, 0.04),
                (1.00, sign * 0.30, 0.10),
                (1.30, sign * 0.48, 0.16),
                (1.65, sign * 0.65, 0.20)
            ],
            radius_mm=0.018,
            material=materials["appendages"],
            taper=0.10
        )

        antennule = create_tube(
            name=f"Antennule_{side}",
            points_mm=[
                (0.80, sign * 0.08, 0.09),
                (1.03, sign * 0.13, 0.16),
                (1.26, sign * 0.20, 0.20)
            ],
            radius_mm=0.014,
            material=materials["appendages"],
            taper=0.10
        )

        objects.extend([
            antenna,
            antennule
        ])

    return objects


def create_feeding_appendages(materials):

    objects = []

    for i in range(5):

        x = 0.65 - i * 0.13

        length = 0.30 + i * 0.025

        for side, sign in [
            ("L", 1),
            ("R", -1)
        ]:

            name = f"Appendage_{i + 1:02d}_{side}"

            points = [
                (x, sign * 0.13, -0.12),
                (
                    x - 0.04,
                    sign * 0.25,
                    -0.22
                ),
                (
                    x - 0.12,
                    sign * (0.25 + length),
                    -0.32
                )
            ]

            appendage = create_tube(
                name=name,
                points_mm=points,
                radius_mm=0.018,
                material=materials["appendages"],
                taper=0.25
            )

            objects.append(appendage)

            # Add three simplified setae.
            tip = points[-1]

            for j in range(3):

                seta = create_tube(
                    name=f"{name}_Seta_{j}",
                    points_mm=[
                        tip,
                        (
                            tip[0] - 0.04 * j,
                            tip[1] + sign * 0.08,
                            tip[2] - 0.05
                        )
                    ],
                    radius_mm=0.004,
                    material=materials["appendages"],
                    taper=0.10
                )

                objects.append(seta)

    return objects



def create_rostrum(materials):

    rostrum = create_tube(
        name="Rostrum",
        points_mm=[
            (0.78, 0.0, 0.16),
            (0.99, 0.0, 0.22),
            (1.16, 0.0, 0.25)
        ],
        radius_mm=0.045,
        material=materials["carapace"],
        taper=0.02
    )

    return [rostrum]



def create_tail(materials):

    objects = []

    telson = create_flat_mesh(
        name="Telson",
        vertices_mm=[
            (-1.22, -0.05, -0.08),
            (-1.22, 0.05, -0.08),
            (-1.50, 0.12, -0.10),
            (-1.43, 0.0, -0.10),
            (-1.50, -0.12, -0.10)
        ],
        faces=[
            (0, 1, 2, 3, 4)
        ],
        material=materials["carapace"],
        thickness_mm=0.025
    )

    objects.append(telson)

    for side, sign in [
        ("L", 1),
        ("R", -1)
    ]:

        uropod = create_flat_mesh(
            name=f"Uropod_{side}",
            vertices_mm=[
                (-1.17, sign * 0.04, -0.08),
                (-1.28, sign * 0.16, -0.08),
                (-1.47, sign * 0.22, -0.10),
                (-1.40, sign * 0.09, -0.10)
            ],
            faces=[
                (0, 1, 2, 3)
            ],
            material=materials["tissue"],
            thickness_mm=0.018
        )

        objects.append(uropod)

    return objects



def create_digestive_tract(materials):

    tract = create_tube(
        name="DigestiveTract",
        points_mm=[
            (0.65, 0.0, -0.03),
            (0.40, 0.0, -0.06),
            (0.10, 0.0, -0.04),
            (-0.25, 0.0, -0.03),
            (-0.60, 0.0, -0.05),
            (-0.95, 0.0, -0.07),
            (-1.22, 0.0, -0.09)
        ],
        radius_mm=0.035,
        material=materials["digestive"],
        taper=0.35
    )

    return [tract]



def create_zoea_larva(config):

    materials = create_larval_materials(
        config["materials"]
    )

    parts = []

    parts.extend(create_cephalothorax(materials))
    parts.extend(create_carapace(materials))
    parts.extend(create_abdomen(materials))
    parts.extend(create_eyes(materials))
    parts.extend(create_antennae(materials))
    parts.extend(create_feeding_appendages(materials))
    parts.extend(create_rostrum(materials))
    parts.extend(create_tail(materials))
    parts.extend(create_digestive_tract(materials))

    # Create a common parent object.
    root = bpy.data.objects.new(
        "Zoea_III_Root",
        None
    )

    bpy.context.collection.objects.link(root)

    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.0003

    # Attach every anatomical structure
    # to the common parent.
    for part in parts:
        part.parent = root

    # Nominal core-body length of the template,
    # excluding antennae and rostrum.
    template_length_mm = 2.4

    scale = (
        config["body_length_mm"]
        / template_length_mm
    )

    root.scale = (scale, scale, scale)

    root["species"] = config["species"]
    root["stage"] = config["substage"]
    root["body_length_mm"] = config["body_length_mm"]

    root["anatomical_parts"] = len(parts)

    return root, parts
