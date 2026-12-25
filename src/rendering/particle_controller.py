
import bpy

from src.rendering.particle_instances import (
    update_particle_object
)


class ParticleController:

    def __init__(self, loader):

        self.loader = loader

        self.objects = {}

        self.current_index = None

        for name in [
            "bubbles",
            "microalgae",
            "food",
            "debris"
        ]:

            obj = bpy.data.objects.get(
                f"Environment_{name}"
            )

            if obj is not None:

                self.objects[name] = obj

    def update_at_index(self, index):

        if index == self.current_index:
            return

        snapshot = self.loader.load(index)

        for name, obj in self.objects.items():

            update_particle_object(
                obj,
                positions=snapshot[
                    f"{name}_positions"
                ],
                diameters=snapshot[
                    f"{name}_diameters"
                ],
                ids=snapshot[
                    f"{name}_ids"
                ]
            )

        self.current_index = index

    def update_at_time(self, time):

        index = self.loader.nearest_index(
            time
        )

        self.update_at_index(index)
