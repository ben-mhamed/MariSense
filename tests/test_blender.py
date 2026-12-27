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

    def test_boxes_match_pixels(self):
        """Larvae only (no prey, no sensor noise): every dark pixel is in a box, every box is tight."""
        from marisense_sim.bridge.render import ProbeRenderer, _render, read_exr
        from marisense_sim.core import larva_geom as LG
        pr = ProbeRenderer(self.b, self.sim, samples=32, tmp_dir=self.tmp)
        pr._particles_mesh = lambda pose: LG.MeshData.empty()
        exr = str(Path(self.tmp) / "boxes.exr")
        pose = self.sim.probe_pose()
        W, H = self.sim.probe.cfg.resolution
        checked = 0
        for dy in (-0.10, -0.05, 0.0, 0.05, 0.10):              # look at several places of the tank
            pose.origin[1] = dy
            pr.update_scene(pose)
            _render(pr.scene, exr)
            img = read_exr(exr)[..., 0]
            dark = img < 0.8 * np.median(img)
            covered = np.zeros_like(dark)
            for b in pr.boxes:
                u0, v0, u1, v1 = b.box
                m = 4
                win = (slice(max(int(v0) - m, 0), int(v1) + m + 1), slice(max(int(u0) - m, 0), int(u1) + m + 1))
                covered[win] = True
                alone = all(o is b or o.box[2] < u0 - 2 * m or o.box[0] > u1 + 2 * m
                            or o.box[3] < v0 - 2 * m or o.box[1] > v1 + 2 * m for o in pr.boxes)
                if b.visible < 0.3 or not alone:
                    continue
                vv, uu = np.nonzero(dark[win])
                self.assertGreater(len(uu), 0, b)
                got = (uu.min() + win[1].start, vv.min() + win[0].start,
                       uu.max() + win[1].start + 1, vv.max() + win[0].start + 1)
                np.testing.assert_allclose(got, b.box, atol=3.0)       # defocus + pixel rounding
                checked += 1
            self.assertEqual(int((dark & ~covered).sum()), 0)
        self.assertGreater(checked, 3)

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


class TestChamber(unittest.TestCase):
    """Shrimp in a small fixed chamber (50 mm window, aquarium)."""

    @classmethod
    def setUpClass(cls):
        from marisense_sim.bridge.live import LiveView
        from marisense_sim.bridge.scene import SceneBuilder
        from marisense_sim.core.sim import Simulation
        from tests.test_core import chamber_run, small_chamber
        d = chamber_run()
        d["cohorts"][0]["density_per_l"] = 500
        cls.sim = Simulation(small_chamber(d))
        cls.sim.advance(3.0)
        cls.b = SceneBuilder(cls.sim).build()
        cls.live = LiveView(cls.b, cls.sim, display_cap=2000)
        cls.live.push()
        cls.tmp = tempfile.mkdtemp(prefix="ms_test_")

    def test_live_view(self):
        self.assertEqual(self.live.stats["phase"], "fixed")
        self.assertGreater(self.live.stats["in_slab"], 5)
        self.assertEqual(len(self.b.larva_points.data.vertices), 2000)

    def test_boxes_match_pixels(self):
        from marisense_sim.bridge.render import ProbeRenderer, _render, read_exr
        from marisense_sim.core import larva_geom as LG
        pr = ProbeRenderer(self.b, self.sim, samples=32, tmp_dir=self.tmp)
        pr._particles_mesh = lambda pose: LG.MeshData.empty()
        pr.update_scene()
        exr = str(Path(self.tmp) / "chamber.exr")
        _render(pr.scene, exr)
        img = read_exr(exr)[..., 0]
        self.assertEqual(img.shape, (1220, 1220))
        dark = img < 0.7 * np.median(img)
        covered = np.zeros_like(dark)
        self.assertGreater(len(pr.boxes), 5)
        for b in pr.boxes:
            u0, v0, u1, v1 = b.box
            win = (slice(max(int(v0) - 3, 0), int(v1) + 4), slice(max(int(u0) - 3, 0), int(u1) + 4))
            covered[win] = True
            if b.visible >= 0.3:
                self.assertGreater(dark[win].sum(), 20, b)
        self.assertEqual(int((dark & ~covered).sum()), 0)
        self.assertLessEqual(abs(pr.inside - len(pr.boxes)), max(5, 0.2 * pr.inside))


if __name__ == "__main__":
    res = unittest.main(argv=["test_blender"], exit=False, verbosity=2).result
    sys.exit(0 if res.wasSuccessful() else 1)
