
import math


def oscillation(
    time,
    frequency,
    amplitude_deg,
    phase_deg=0.0
):

    amplitude = math.radians(
        amplitude_deg
    )

    phase = math.radians(
        phase_deg
    )

    return amplitude * math.sin(
        2.0 * math.pi * frequency * time
        + phase
    )



def animate_appendages(
    rig,
    time,
    config,
    phase_deg=0.0
):

    frequency = config[
        "appendage_frequency_hz"
    ]

    amplitude = config[
        "appendage_amplitude_deg"
    ]

    phase_offset = config[
        "appendage_phase_offset_deg"
    ]

    for i in range(5):

        angle = oscillation(
            time=time,
            frequency=frequency,
            amplitude_deg=amplitude,
            phase_deg=(
                phase_deg + i * phase_offset
            )
        )

        for side, sign in [
            ("L", 1),
            ("R", -1)
        ]:

            name = f"Appendage_{i + 1:02d}_{side}"

            bone = rig.pose.bones[name]

            bone.rotation_euler = (
                0.0,
                0.0,
                sign * angle
            )



def animate_antennae(
    rig,
    time,
    config,
    phase_deg=0.0
):

    antenna_angle = oscillation(
        time=time,
        frequency=config[
            "antenna_frequency_hz"
        ],
        amplitude_deg=config[
            "antenna_amplitude_deg"
        ],
        phase_deg=phase_deg
    )

    antennule_angle = oscillation(
        time=time,
        frequency=config[
            "antennule_frequency_hz"
        ],
        amplitude_deg=config[
            "antennule_amplitude_deg"
        ],
        phase_deg=phase_deg + 30.0
    )

    for side, sign in [
        ("L", 1),
        ("R", -1)
    ]:

        rig.pose.bones[
            f"Antenna_{side}"
        ].rotation_euler = (
            antenna_angle * 0.3,
            0.0,
            sign * antenna_angle
        )

        rig.pose.bones[
            f"Antennule_{side}"
        ].rotation_euler = (
            antennule_angle * 0.3,
            0.0,
            sign * antennule_angle
        )



def animate_abdomen(
    rig,
    time,
    config,
    phase_deg=0.0
):

    frequency = config[
        "abdomen_frequency_hz"
    ]

    amplitude = config[
        "abdomen_amplitude_deg"
    ]

    phase_offset = config[
        "abdomen_phase_offset_deg"
    ]

    for i in range(6):

        fraction = (i + 1) / 6.0

        angle = oscillation(
            time=time,
            frequency=frequency,
            amplitude_deg=(
                amplitude * fraction
            ),
            phase_deg=(
                phase_deg - i * phase_offset
            )
        )

        bone = rig.pose.bones[
            f"Abdomen_{i + 1:02d}"
        ]

        bone.rotation_euler = (
            angle,
            0.0,
            0.0
        )



def animate_tail(
    rig,
    time,
    config,
    phase_deg=0.0
):

    angle = oscillation(
        time=time,
        frequency=config[
            "tail_frequency_hz"
        ],
        amplitude_deg=config[
            "tail_amplitude_deg"
        ],
        phase_deg=phase_deg - 120.0
    )

    rig.pose.bones[
        "Tail"
    ].rotation_euler = (
        angle,
        0.0,
        0.0
    )



def pose_larva(
    rig,
    time,
    config,
    phase_deg=0.0
):

    animate_appendages(
        rig, time, config, phase_deg
    )

    animate_antennae(
        rig, time, config, phase_deg
    )

    animate_abdomen(
        rig, time, config, phase_deg
    )

    animate_tail(
        rig, time, config, phase_deg
    )



def bake_animation(
    rig,
    config,
    fps=60,
    duration=2.0
):

    rig.animation_data_clear()

    total_steps = round(
        duration * fps
    )

    for step in range(total_steps + 1):

        frame = step + 1

        time = step / fps

        pose_larva(
            rig,
            time,
            config
        )

        for bone in rig.pose.bones:

            bone.keyframe_insert(
                data_path="rotation_euler",
                frame=frame,
                group=bone.name
            )

    return total_steps + 1
