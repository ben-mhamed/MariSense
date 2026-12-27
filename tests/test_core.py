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
from marisense_sim.core.rig import IMAGING_KINDS, ProbeRig, make_rig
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

    def test_food_fills_the_window(self):
        """Prey density in the window is near the configured one from the first image on."""
        s = self._sim()
        s.warmup(5.0)
        s.start_protocol()
        pr, ratio = s.probe, []
        sel = s.p_kind == 0
        expected = s.sc.run.particles.rotifer_per_ml * pr.gap * pr.win_w * pr.win_h * 1e6
        for _ in range(40):
            s.advance(0.5)
            pose = s.probe_pose()
            if pose.imaging:
                q = pose.to_probe(s.particles_state()["pos"][sel])
                inside = np.all(np.abs(q) < [0.5 * pr.gap, 0.5 * pr.win_w, 0.5 * pr.win_h], axis=1)
                ratio.append(inside.sum() / expected)
        self.assertGreater(len(ratio), 10)
        self.assertGreater(min(ratio), 0.5)
        self.assertLess(max(ratio), 1.6)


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


def chamber_run(**over) -> dict:
    """Small chamber (50 mm window) in the aquarium."""
    d = config.load_run_dict("shrimp_chamber")
    d.update(tank="mvp_aquarium", dead_fraction=0.0, patchiness={"sigma": 0.0, "length_m": 0.25},
             particles={"rotifer_per_ml": 1, "debris_per_ml": 0, "bubble_per_ml": 0}, **over)
    return d


def small_chamber(d: dict):
    sc = config.load_scenario(d)
    cfg = sc.rigs["shrimp_chamber"]
    cfg.window, cfg.resolution, cfg.center = (0.05, 0.05), (1220, 1220), (0.1, 0.0, 0.2)
    return sc


class TestChamber(unittest.TestCase):
    def _sim(self, density=300.0):
        from marisense_sim.core.sim import Simulation
        d = chamber_run()
        d["cohorts"][0]["density_per_l"] = density
        return Simulation(small_chamber(d))

    def test_volume_and_placement(self):
        sc = config.load_scenario("shrimp_chamber")
        rig = make_rig(sc.probe[1], Tank(sc.tank))
        self.assertAlmostEqual(rig.volume_l, 1.0)
        self.assertTrue(rig.pose(0.0).imaging)
        np.testing.assert_allclose(rig.pose(5.0).axes[:, 0], (0, 1, 0), atol=1e-12)       # looks along +y
        sc.probe[1].center = (0.5, 0.0, 0.55)                                             # sticks out of the water
        with self.assertRaises(config.ConfigError):
            make_rig(sc.probe[1], Tank(sc.tank))

    def test_shrimp_swim_and_stay_out_of_the_walls(self):
        a, b = self._sim(), self._sim()
        p0 = a.state(("pos",))["pos"].copy()
        a.advance(20.0)
        b.advance(20.0)
        st = a.state(("pos", "head", "speed"))
        self.assertTrue(np.array_equal(st["pos"], b.state(("pos",))["pos"]))
        self.assertFalse(np.isnan(st["pos"]).any())
        self.assertGreater(np.median(np.linalg.norm(st["pos"] - p0, axis=1)), 0.005)
        self.assertLessEqual(float(st["speed"].max()), 0.0301)                 # burst: 3 x 10 mm/s
        np.testing.assert_allclose(np.linalg.norm(st["head"], axis=1), 1.0, atol=1e-4)
        self.assertTrue(np.all(a.tank.boundary(st["pos"])[0] > 0.0009))
        q = np.abs(a.probe_pose().to_probe(st["pos"]))
        for _, c, h in a.probe.walls():
            r = a.probe_pose().to_probe(st["pos"]) - np.array(c)
            gap = np.linalg.norm(np.maximum(np.abs(r) - np.array(h), 0.0), axis=1)
            self.assertGreater(gap.min(), 0.0012)
        self.assertGreater(int(np.all(q < [0.0125, 0.025, 0.025], axis=1).sum()), 3)
        share = np.bincount(a.swim_state.numpy(), minlength=3) / a.n           # stationary state shares
        np.testing.assert_allclose(share, np.array([1.0, 0.5, 0.025]) / 1.525, atol=0.02)

    def test_flow_conserves_water(self):
        """No flow through the walls, and what enters a box around an open end leaves it again."""
        import warp as wp
        from marisense_sim.core import kernels as K
        s = self._sim(0.01)
        s.flow_params.turbulence = 0.0
        pose = s.probe_pose()

        def flow(q):
            o = wp.zeros(len(q), dtype=wp.vec3, device=s.device)
            pts = wp.array(pose.to_world(q).astype(np.float32), dtype=wp.vec3, device=s.device)
            wp.launch(K.sample_flow, dim=len(q), device=s.device, inputs=[
                pts, 0.0, s.tank_params, s.flow_params, s.probe_params, s.stones, o])
            return o.numpy().astype(np.float64) @ pose.axes

        rng = np.random.default_rng(0)
        inside = flow(rng.uniform(-1, 1, (20000, 3)) * [0.0124, 0.0249, 0.0249])
        self.assertLess(np.abs(inside[:, :2]).max(), 1e-6)
        self.assertGreater(inside[:, 2].mean(), 0.003)
        for lo, hi in (((-0.012, -0.02, -0.05), (0.012, 0.02, -0.01)), ((-0.012, -0.02, 0.01), (0.012, 0.02, 0.05))):
            lo, hi, n, net, gross = np.array(lo), np.array(hi), 200, 0.0, 0.0
            g = np.stack(np.meshgrid(*[(np.arange(n) + 0.5) / n] * 2), axis=-1).reshape(-1, 2)
            for ax in range(3):
                o = [i for i in range(3) if i != ax]
                for sign, v in ((-1, lo[ax]), (1, hi[ax])):
                    q = np.full((n * n, 3), v)
                    q[:, o] = lo[o] + (hi - lo)[o] * g
                    f = sign * flow(q)[:, ax].mean() * np.prod((hi - lo)[o])
                    net, gross = net + f, gross + abs(f)
            self.assertLess(abs(net), 0.01 * gross)

    def test_mixed_with_fish(self):
        from marisense_sim.core.sim import Simulation
        d = chamber_run()
        d["cohorts"] = [{"species": "shrimp", "dph": [5, 5], "density_per_l": 20},
                        {"species": "sea_bream", "dph": [8, 10], "density_per_l": 20}]
        s = Simulation(small_chamber(d))
        s.advance(5.0)
        self.assertFalse(np.isnan(s.state(("pos",))["pos"]).any())


class TestMeshes(unittest.TestCase):
    def test_shrimp_poses(self):
        k = LG.shrimp_mesh_id("protozoea_III")
        for phase in np.linspace(0.0, 2 * math.pi, 60, endpoint=False) + 0.01:
            md = LG.larva_mesh(LG.Morph(length=0.0025, kind=2, mesh_id=k), LG.Pose(phase=phase))
            closed, oriented = edge_check(md.faces)
            self.assertTrue(closed and oriented)
            self.assertLess(np.linalg.norm(md.verts, axis=1).max(), 0.0025 * 0.8)
            for part in np.unique(md.parts):
                self.assertGreater(signed_volume(md.verts.astype(np.float64), md.faces[md.parts == part]), 0.0, part)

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


class TestAnnotate(unittest.TestCase):
    PX, RES, GAP = 41e-6, (1456, 728), 0.040

    def _box(self, md, t):
        from marisense_sim.core.annotate import larva_box
        return larva_box(7, md.transformed(np.eye(3), t), t[0], self.GAP, self.PX, self.RES)

    def _rod(self, length=0.004, diameter=0.0004):
        """Straight rod along the probe y axis (horizontal in the image)."""
        md = LG.rod_mesh(LG.Morph(length=length, kind=1, rod_diameter=diameter), LG.Pose())
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        v = md.verts - 0.5 * (md.verts.min(0) + md.verts.max(0))
        return LG.MeshData(v, md.faces, md.parts).transformed(R, (0, 0, 0))

    def test_projection(self):
        rod = self._rod()
        b = self._box(rod, (0.003, 0.010, 0.005))       # +y = image left, +z = image up
        u, v = 728 - 0.010 / self.PX, 364 - 0.005 / self.PX
        hu, hv = 0.002 / self.PX, 0.0002 / self.PX
        np.testing.assert_allclose(b.box, (u - hu, v - hv, u + hu, v + hv), atol=0.3)
        self.assertEqual((b.larva, b.visible), (7, 1.0))

    def test_cut_and_hidden(self):
        rod = self._rod()
        edge = 728 * self.PX
        b = self._box(rod, (0.0, edge, 0.0))            # half of it beyond the left image edge
        self.assertEqual(b.box[0], 0.0)
        self.assertAlmostEqual(b.box[2], 0.002 / self.PX, delta=0.3)
        self.assertAlmostEqual(b.visible, 0.5, delta=0.06)
        self.assertIsNone(self._box(rod, (0.0, edge + 0.0021, 0.0)))
        self.assertIsNone(self._box(rod, (0.021, 0.0, 0.0)))     # behind the backlight window
        self.assertIsNone(self._box(rod, (-0.021, 0.0, 0.0)))    # behind the camera window

    def test_corner_cut_is_tight(self):
        """A diagonal larva over a corner: the box encloses the visible part only."""
        c = math.sqrt(0.5)
        rod = self._rod(0.008).transformed(np.array([[1, 0, 0], [0, c, c], [0, -c, c]]), (0, 0, 0))
        b = self._box(rod, (0.0, 728 * self.PX - 0.001, 364 * self.PX - 0.001))
        full = self._box(rod, (0.0, 0.0, 0.0)).box
        # rod along the anti-diagonal, 2 mm (both axes) from the corner: it crosses both borders
        P = rod.verts[:, 1:] + np.array([728 * self.PX - 0.001, 364 * self.PX - 0.001])
        self.assertGreater(P[:, 0].max(), 728 * self.PX)
        self.assertEqual(b.box[:2], (0.0, 0.0))
        self.assertLess(b.box[2], full[2] - full[0])
        want = (0.002 + 0.0002 * math.sqrt(2)) / self.PX          # where the rod leaves the image
        self.assertAlmostEqual(b.box[2], want, delta=0.5)
        self.assertAlmostEqual(b.box[3], want, delta=0.5)

    def test_tiles(self):
        from marisense_sim.core.annotate import larva_box, tile_boxes, tile_grid
        res, size, overlap = (4878, 4878), (1456, 728), 120
        grid = tile_grid(res, size, overlap)
        self.assertEqual(len(grid), 4 * 8)
        for axis in (0, 1):
            s = sorted({t.origin[axis] for t in grid})
            self.assertEqual((s[0], s[-1] + size[axis]), (0, res[axis]))
            self.assertLessEqual(max(np.diff(s)), size[axis] - overlap)
        self.assertEqual([t.origin for t in tile_grid(size, size, overlap)], [(0, 0)])
        with self.assertRaises(ValueError):
            tile_grid(self.RES, (2000, 728), overlap)

        rod, half = self._rod(), 0.002 / self.PX
        def boxes(u, v):
            md = rod.transformed(np.eye(3), (0.0, (2439 - u) * self.PX, (2439 - v) * self.PX))
            full = larva_box(3, md, 0.0, 0.025, self.PX, res)
            return full, tile_boxes(full, md, 0.025, self.PX, res, grid, size)
        full, b = boxes(300, 300)                       # inside the first tile only
        self.assertEqual([(t.row, t.col) for t, _ in b], [(0, 0)])
        np.testing.assert_allclose(b[0][1].box, full.box)
        full, b = boxes(1456, 300)                      # centre on the right edge of the first tile
        b = {(t.row, t.col): (t, x) for t, x in b}
        self.assertEqual(set(b), {(0, 0), (0, 1)})
        t, cut = b[0, 0]
        self.assertEqual(cut.box[2], 1456.0)
        self.assertAlmostEqual(cut.box[0], 1456 - half, delta=0.5)
        self.assertAlmostEqual(cut.visible, 0.5, delta=0.06)
        t, whole = b[0, 1]
        self.assertEqual(whole.visible, 1.0)
        np.testing.assert_allclose(np.add(whole.box, (*t.origin, *t.origin)), full.box, atol=1e-6)
        for u in range(60, 4820, 170):                  # a larva is never cut in all of its tiles
            for v in range(10, 4870, 90):
                self.assertEqual(max(x.visible for _, x in boxes(u, v)[1]), 1.0, (u, v))

    def test_random_tiles(self):
        from marisense_sim.core.annotate import random_tiles
        rng, seen = np.random.default_rng(0), set()
        for _ in range(50):
            o = np.array([t.origin for t in random_tiles((4878, 4878), (1456, 728), 10, rng)])
            self.assertEqual(len(o), 10)
            self.assertTrue(np.all(o >= 0) and np.all(o + (1456, 728) <= 4878))
            d = np.abs(o[:, None] - o[None])
            apart = (d[..., 0] >= 1456) | (d[..., 1] >= 728) | np.eye(10, dtype=bool)
            self.assertTrue(apart.all())
            seen.add(tuple(o[0]))
        self.assertGreater(len(seen), 45)
        d = config.load_run_dict("shrimp_chamber")
        d["render"]["tile_count"] = 18
        self.assertEqual(config.load_scenario(d).run.render.tile_count, 18)
        d["render"]["tile_count"] = 19
        with self.assertRaises(config.ConfigError):
            config.load_scenario(d)

    def test_yolo(self):
        from marisense_sim.core.annotate import LarvaBox, yolo_lines
        line = yolo_lines([LarvaBox(0, (0.0, 0.0, 728.0, 364.0), 1.0, 0.0)], self.RES)
        self.assertEqual(line, "0 0.250000 0.250000 0.500000 0.500000\n")

    def test_draw_boxes(self):
        from marisense_sim.core.annotate import LarvaBox, draw_boxes
        img = np.full((60, 80), 200 << 8, np.uint16)
        rgb = draw_boxes(img, [LarvaBox(0, (20.0, 20.0, 40.0, 30.0), 1.0, 0.0),
                               LarvaBox(1, (70.0, 50.0, 80.0, 60.0), 0.1, 0.0)], 0.3, line=4)
        self.assertTrue(np.all(rgb[20:30, 20:40] == 200))                     # larva not covered
        self.assertTrue(np.all(rgb[16:20, 16:44] == (0, 230, 0)))
        self.assertTrue(np.all(rgb[50:60, 76:80] == (255, 40, 40)))           # border: drawn inside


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
