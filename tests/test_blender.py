"""Blender-side tests (scene build, instancing, probe + camera renders).

    blender -b --factory-startup -P tests/test_blender.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import marisense_sim  # noqa: E402,F401
import numpy as np  # noqa: E402

import bpy  # noqa: E402

from marisense_sim.core import config  # noqa: E402


class TestBlender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from marisense_sim.bridge.live import LiveView
        from marisense_sim.bridge.scene import SceneBuilder
        from marisense_sim.core.sim import Simulation
        d = config.load_run_dict("quick_test")
        d["sim"] = dict(d.get("sim", {}), warmup_s=1.0)
        cls.sim = Simulation(config.load_scenario(d))
        cls.sim.start_protocol()
        cls.sim.advance(12.0)                 # descending through the first pass
        cls.b = SceneBuilder(cls.sim).build()
        cls.live = LiveView(cls.b, cls.sim, display_cap=0)
        cls.live.push()
        cls.tmp = tempfile.mkdtemp(prefix="ms_test_")

    def test_scene_isolated(self):
        self.assertEqual(self.b.scene.name, "MariSense")
        self.assertNotIn("Cube", self.b.scene.objects)
        self.assertIsNotNone(bpy.data.scenes.get("MS_ProbeRender"))

    def test_instances(self):
        dg = self.b.scene.view_layers[0].depsgraph
        dg.update()
        n = sum(1 for inst in dg.object_instances
                if inst.is_instance and inst.parent and inst.parent.original == self.b.larva_points)
        self.assertEqual(n, self.sim.n)
        self.assertEqual(len(self.b.larva_points.data.vertices), self.sim.n)

    def test_rebuild_is_clean(self):
        from marisense_sim.bridge.scene import SceneBuilder
        n_obj = len(bpy.data.objects)
        n_mesh = len(bpy.data.meshes)
        b2 = SceneBuilder(self.sim).build()
        self.assertEqual(len(bpy.data.objects), n_obj)
        self.assertEqual(len(bpy.data.meshes), n_mesh)
        type(self).b = b2
        self.live.b = b2
        self.live.push()

    def test_probe_render(self):
        from marisense_sim.bridge.render import ProbeRenderer
        pr = ProbeRenderer(self.b, self.sim, samples=8, tmp_dir=self.tmp)
        cfg = self.sim.probe.cfg
        self.b.probe_scene.render.resolution_percentage = 100
        dn, lin = pr.render(str(Path(self.tmp) / "probe.png"))
        self.assertEqual(dn.shape, (cfg.resolution[1], cfg.resolution[0]))
        self.assertEqual(dn.dtype, np.uint16)
        bg = np.median(dn >> 6) / 1023.0
        self.assertAlmostEqual(bg, cfg.sensor.background_level, delta=0.06)
        self.assertGreater(pr.visible, 0)
        self.assertLess(np.percentile(dn >> 6, 0.1), 0.5 * 1023 * bg)     # something dark in view

    def test_camera_render(self):
        from marisense_sim.bridge.render import CameraRenderer
        name = next(iter(self.sim.cameras))
        cr = CameraRenderer(self.b, self.live, self.sim, name, samples=4, denoise=False, tmp_dir=self.tmp)
        dn, lin = cr.render(str(Path(self.tmp) / "cam.png"))
        W, H = self.sim.cameras[name].cfg.resolution
        self.assertEqual(dn.shape, (H, W, 3))
        self.assertEqual(dn.dtype, np.uint8)
        self.assertGreater(dn.mean(), 20)
        # display settings restored after the full-population render
        self.assertEqual(len(self.b.larva_points.data.vertices), min(self.sim.n, self.live.display_cap or self.sim.n))


if __name__ == "__main__":
    res = unittest.main(argv=["test_blender"], exit=False, verbosity=2).result
    sys.exit(0 if res.wasSuccessful() else 1)
