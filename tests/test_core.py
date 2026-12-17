"""Core tests (no Blender). Run with Blender's Python:

    PYTHONPATH=.:vendor /snap/blender/current/5.3/python/bin/python3.13 -m unittest tests.test_core -v
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from marisense_sim.core import config, larva_geom as LG
from marisense_sim.core.population import spawn_population
from marisense_sim.core.rig import IMAGING_KINDS, ProbeRig
from marisense_sim.core.sensor import SensorModel
from marisense_sim.core.species import Species
from marisense_sim.core.tank import Tank, signed_volume


def edge_check(F: np.ndarray) -> tuple[bool, bool]:
    """(closed: every undirected edge used twice, oriented: every directed edge used once)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, cu = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    _, cd = np.unique(e, axis=0, return_counts=True)
    return bool(np.all(cu == 2)), bool(np.all(cd == 1))


class TestConfig(unittest.TestCase):
    def test_all_runs_load(self):
        runs = config.list_presets("runs")
        self.assertIn("default", runs)
        for r in runs:
            sc = config.load_scenario(r)
            self.assertTrue(sc.rigs)
            self.assertTrue(sc.run.cohorts)

    def test_unknown_key_rejected(self):
        d = config.load_run_dict("quick_test")
        d["not_a_field"] = 1
        with self.assertRaises(config.ConfigError):
            config.load_scenario(d)

    def test_overrides(self):
        d = config.load_run_dict("quick_test")
        d["protocol"] = {"speed": 0.05}
        sc = config.load_scenario(d)
        self.assertAlmostEqual(sc.probe[1].protocol.speed, 0.05)


class TestTank(unittest.TestCase):
    def test_volume_and_boundary(self):
        rng = np.random.default_rng(0)
        for name in config.list_presets("tanks"):
            tank = Tank(config.load_tank(name))
            lo, hi = tank.bbox()
            hi = hi.copy()
            hi[2] = tank.water_level
            p = lo + (hi - lo) * rng.random((200_000, 3))
            frac = tank.contains(p).mean()
            v_mc = frac * np.prod(hi - lo)
            v_scr = math.pi * tank.screen_r ** 2 * min(tank.screen_h, tank.water_level)
            self.assertAlmostEqual(v_mc, tank.volume_m3() - v_scr, delta=0.02 * tank.volume_m3(), msg=name)
            q = tank.sample_uniform(5000, rng)
            d, n = tank.boundary(q)
            self.assertTrue(np.all(d > 0), name)
            self.assertTrue(np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-6), name)

    def test_meshes_closed(self):
        for name in config.list_presets("tanks"):
            tank = Tank(config.load_tank(name))
            V, F, top = tank.water_mesh(n_seg=48, n_rings=8, grid=0.05)
            closed, oriented = edge_check(F)
            self.assertTrue(closed and oriented, name)
            vol = signed_volume(V.astype(np.float64), F)
            self.assertGreater(vol, 0.0)
            self.assertAlmostEqual(vol, tank.volume_m3(), delta=0.03 * tank.volume_m3(), msg=name)
            self.assertTrue(np.allclose(V[top, 2], tank.water_level))

    def test_warp_matches_numpy(self):
        import warp as wp
        from marisense_sim.core import kernels as K
        from marisense_sim.core.sim import Simulation
        wp.config.quiet = True
        rng = np.random.default_rng(1)
        for run in ("default", "quick_test", "early_larvae"):
            sc = config.load_scenario(run)
            d = config.to_dict(sc.run)
            d["cohorts"] = [dict(d["cohorts"][0], density_per_l=0.01)]
            sim = Simulation(config.load_scenario(d), device="cpu")
            p = sim.tank.sample_uniform(2000, rng, margin=0.002)
            pa = wp.array(p.astype(np.float32), dtype=wp.vec3, device="cpu")
            out = wp.zeros(len(p), dtype=wp.vec4, device="cpu")
            wp.launch(K.sample_boundary, dim=len(p), inputs=[pa, sim.tank_params, out], device="cpu")
            o = out.numpy()
            dn, nn = sim.tank.boundary(p)
            self.assertLess(np.abs(o[:, 3] - dn).max(), 1e-4, run)
            agree = np.einsum("ij,ij->i", o[:, :3], nn) > 0.99
            self.assertGreater(agree.mean(), 0.995, run)


class TestPopulation(unittest.TestCase):
    def test_spawn(self):
        sc = config.load_scenario("default")
        tank = Tank(sc.tank)
        sp = [Species(sc.species["sea_bream"])]
        rng = np.random.default_rng(3)
        pop = spawn_population(tank, sp, [(0, (8, 12), 5.0)], sc.run.patchiness, 0.02, rng, 10**6)
        expect = 5.0 * tank.volume_m3() * 1000.0
        self.assertLess(abs(pop.n - expect), 5 * math.sqrt(expect))
        self.assertTrue(np.all(tank.contains(pop.pos)))
        self.assertTrue(np.allclose(np.linalg.norm(pop.head, axis=1), 1.0, atol=1e-5))
        dph = pop.traits["dph"]
        self.assertTrue(np.all((dph >= 8) & (dph <= 12)))
        L = pop.traits["length"]
        m = float(Species(sc.species["sea_bream"]).mean_length(10.0))
        self.assertAlmostEqual(np.median(L), m, delta=0.1 * m)


class TestSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from marisense_sim.core.sim import Simulation
        cls.Simulation = Simulation

    def _sim(self, **sim):
        d = config.load_run_dict("quick_test")
        d["sim"] = dict(d.get("sim", {}), **sim)
        return self.Simulation(config.load_scenario(d))

    def test_stays_inside_and_deterministic(self):
        a, b = self._sim(), self._sim()
        a.advance(3.0)
        b.advance(3.0)
        pa, pb = a.state(("pos",))["pos"], b.state(("pos",))["pos"]
        self.assertTrue(np.array_equal(pa, pb))
        a.start_protocol()
        a.advance(25.0)
        st = a.state()
        d, _ = a.tank.boundary(st["pos"])
        self.assertFalse(np.isnan(st["pos"]).any())
        self.assertTrue(np.all(d > 0))
        self.assertTrue(np.all(st["pos"][:, 2] < a.tank.water_level))
        self.assertTrue(np.allclose(np.linalg.norm(st["head"], axis=1), 1.0, atol=1e-4))
        self.assertLess(float(st["speed"].max()), 0.5)
        c = a.counters_dict()
        self.assertGreater(c["crossings"], 0)

    def test_particles_follow_probe(self):
        s = self._sim()
        s.start_protocol()
        s.advance(12.0)
        pose = s.probe_pose()
        q = pose.to_probe(s.particles_state()["pos"])
        self.assertTrue(np.all(np.abs(q) <= s.particle_half * 1.05 + 1e-4))


class TestProtocol(unittest.TestCase):
    def test_kinematics(self):
        for run in ("default", "quick_test", "sea_bass_artemia", "mvp_phantoms"):
            sc = config.load_scenario(run)
            tank = Tank(sc.tank)
            rig = ProbeRig(sc.probe[1], tank)
            pc = sc.probe[1].protocol
            dt = 0.01
            ts = np.arange(0.0, rig.duration, dt)
            poses = [rig.pose(t) for t in ts]
            O = np.array([p.origin for p in poses])
            v = np.linalg.norm(np.diff(O, axis=0), axis=1) / dt
            self.assertLess(v.max(), 3.0 * pc.speed + 0.05, run)          # swings may be faster than passes
            img = np.array([p.imaging for p in poses])
            vz = np.abs(np.diff(O[:, 2])) / dt
            self.assertLess(vz[img[1:]].max(), pc.speed * 1.02, run)
            self.assertTrue(all(p.kind in IMAGING_KINDS for p, m in zip(poses, img) if m))
            passes = {p.pass_index for p in poses if p.imaging}
            self.assertEqual(len(passes), pc.passes_per_position * len(rig.positions), run)
            bottom = O[img, 2].min() + rig.prong_bottom
            self.assertGreater(bottom - float(tank.floor_z(*O[img][np.argmin(O[img, 2]), :2])),
                               pc.bottom_clearance - 1e-6, run)


class TestMeshes(unittest.TestCase):
    def _morphs(self):
        sc = config.load_scenario("early_larvae")
        rng = np.random.default_rng(5)
        out = []
        for spn in ("sea_bream", "sea_bass", "meagre", "nylon_phantom"):
            sp = Species(config.load_species(spn))
            dph = np.array([0.0, 4.0, 10.0, 20.0, 30.0])
            tr = sp.traits(dph, rng)
            tr["swim_bladder"][:] = True
            out += [LG.Morph.from_traits(tr, i, seed=i) for i in range(len(dph))]
        return out

    def test_closed_and_positive(self):
        for m in self._morphs():
            for lod in ("low", "high"):
                for pose in LG.bank_poses(0.5) + [LG.Pose(phase=1.0, amp=1.0, bend_c=0.5, bend_s=0.3)]:
                    md = LG.larva_mesh(m, pose, lod)
                    closed, oriented = edge_check(md.faces)
                    self.assertTrue(closed and oriented, (m.kind, lod))
                    for part in np.unique(md.parts):
                        sel = md.parts == part
                        self.assertGreater(signed_volume(md.verts.astype(np.float64), md.faces[sel]), 0.0,
                                           (m.kind, lod, part))

    def test_length_preserved(self):
        for pose in (LG.Pose(), LG.Pose(phase=2.0, amp=1.0, tail_amp=0.6), LG.Pose(bend_c=0.9)):
            ml = LG.Midline(0.005, pose)
            arc = np.sum(np.linalg.norm(np.diff(ml.P, axis=0), axis=1))
            self.assertAlmostEqual(arc, 0.005, delta=1e-6)

    def test_particles(self):
        for k in range(4):
            md = LG.particle_mesh(k, seed=3)
            closed, oriented = edge_check(md.faces)
            self.assertTrue(closed and oriented, k)
            self.assertLess(np.abs(md.verts).max(), 1.0)


class TestSensor(unittest.TestCase):
    def test_levels_and_png(self):
        from marisense_sim.core.pngio import write_png
        cfg = config.SensorConfig(bit_depth=10, full_well_e=10000, read_noise_e=3, background_level=0.8)
        sm = SensorModel(cfg, (64, 128), seed=1)
        img = np.ones((64, 128), np.float32) * 2.5
        img[20:40, 50:70] = 0.0
        dn = sm(img, 2.5, np.random.default_rng(0))
        self.assertEqual(dn.dtype, np.uint16)
        bg = (dn[:10, :10] >> 6).mean() / 1023.0
        self.assertAlmostEqual(bg, 0.8, delta=0.05)
        self.assertLess((dn[25:35, 55:65] >> 6).mean(), 10)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            write_png(p, dn)
            self.assertGreater(p.stat().st_size, 100)
            try:
                import OpenImageIO as oiio
            except ImportError:
                return
            back = oiio.ImageInput.open(str(p))
            arr = back.read_image(format=oiio.UINT16)
            back.close()
            self.assertTrue(np.array_equal(np.asarray(arr)[..., 0], dn))


if __name__ == "__main__":
    unittest.main()
