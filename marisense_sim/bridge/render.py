"""Cycles rendering: Diapason shadowgraph (probe scene) and colour cameras (main scene).

Renders go to linear float EXR; the sensor model (core.sensor) turns them into digital
numbers: 10-bit linear grey for the probe (stored in 16-bit PNG), 8-bit sRGB for cameras.
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np

import bpy

from ..core import larva_geom as LG
from ..core.annotate import LarvaBox, Tile, larva_box, tile_boxes, tile_grid
from ..core.pngio import write_png
from ..core.sensor import SensorModel
from ..core.species import KIND_ROD
from .util import heading_matrices, mesh_from_arrays, quats_to_matrices, roll_matrices

_GPU = None


def enable_gpu() -> str | None:
    """Enable the best available Cycles GPU backend; returns its name or None (CPU)."""
    global _GPU
    if _GPU is not None:
        return _GPU or None
    _GPU = ""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except (KeyError, AttributeError):
        return None
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == backend for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == backend
            _GPU = backend
            return backend
    return None


def configure_cycles(scene, samples: int, denoise: bool = False, device: str = "GPU"):
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    cy.device = "GPU" if device == "GPU" and enable_gpu() else "CPU"
    cy.samples = int(samples)
    cy.use_adaptive_sampling = False
    cy.use_denoising = bool(denoise)
    if denoise:
        cy.denoiser = "OPENIMAGEDENOISE"
    cy.max_bounces = 32
    cy.transmission_bounces = 32
    cy.transparent_max_bounces = 16
    cy.glossy_bounces = 4
    cy.diffuse_bounces = 2
    cy.volume_bounces = 0            # in-medium scattering acts as extinction
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    # light reaches diffuse surfaces through water and larvae via shadow-transparent surfaces
    # (see materials._glass); diffuse -> refraction -> lamp caustic paths would count it twice
    cy.caustics_refractive = False
    cy.caustics_reflective = False
    scene.render.use_persistent_data = True
    scene.render.film_transparent = False
    im = scene.render.image_settings
    im.file_format = "OPEN_EXR"
    im.color_depth = "32"
    try:
        im.exr_codec = "NONE"
    except TypeError:
        pass


def read_exr(path: str) -> np.ndarray:
    """(H, W, C) float32, top row first."""
    try:
        import OpenImageIO as oiio
        buf = oiio.ImageBuf(path)
        return np.asarray(buf.get_pixels(oiio.FLOAT), dtype=np.float32)
    except ImportError:
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        return px.reshape(h, w, 4)[::-1].copy()


def read_probe_png(path: str) -> np.ndarray:
    """(H, W) uint16 pixel values of a probe image."""
    import OpenImageIO as oiio
    return np.asarray(oiio.ImageBuf(str(path)).get_pixels(oiio.UINT16))[..., 0]


def _render(scene, path: str):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=scene.name)


class ProbeRenderer:
    """Exact high-LOD larvae and particles inside the gap -> Cycles shadowgraph -> sensor."""

    def __init__(self, builder, sim, samples: int = 32, tmp_dir: str | None = None,
                 tile: tuple[int, int] = (0, 0), tile_overlap: int = 0):
        self.b, self.sim = builder, sim
        self.scene = builder.probe_scene
        cfg = sim.probe.cfg
        self.cfg = cfg
        configure_cycles(self.scene, samples, denoise=False)
        self.scene.render.image_settings.color_mode = "BW"
        self.tmp = tmp_dir or tempfile.mkdtemp(prefix="ms_probe_")
        W, H = cfg.resolution
        self.sensor = SensorModel(cfg.sensor, (H, W), sim.seed)
        self.rng = np.random.default_rng(sim.seed + 77)
        self.fouling = (self._fouling_map((H, W), cfg.window_fouling, sim.seed, W * cfg.pixel_size)
                        if cfg.window_fouling > 0 else None)
        tr = sim.pop.traits
        self.length = tr["length"] if sim.n else np.zeros(0)
        self._morphs: dict[int, tuple] = {}
        self._pmesh = {k: LG.particle_mesh(k, seed=k, lod="high") for k in range(4)}
        self.visible = 0
        self.inside = 0                       # larvae with their centre in the imaged volume
        self.boxes: list[LarvaBox] = []       # larvae in the last updated scene
        self.tile = tuple(tile)
        self.tiles: list[Tile] = tile_grid(cfg.resolution, tile, tile_overlap) if any(tile) else []
        self.tile_boxes: dict[Tile, list[LarvaBox]] = {}      # the same larvae, tile by tile

    @staticmethod
    def _fouling_map(shape, amount: float, seed: int, width: float) -> np.ndarray:
        """Static smudges on the window: smooth random field, transmission 1 - amount * f.
        The smudges have the same physical size on every window (`width` in metres)."""
        rng = np.random.default_rng(seed + 4242)
        h, w = shape
        x, y = np.arange(w) / float(max(h, w)), np.arange(h) / float(max(h, w))
        f = np.zeros(shape)
        for _ in range(24):
            k = rng.normal(0.0, 12.0 * width / 0.059696, 2)         # 12 cycles over the 60 mm probe window
            a = 2 * math.pi * k[0] * x + rng.uniform(0, 2 * math.pi)
            b = 2 * math.pi * k[1] * y
            f += np.outer(np.cos(b), np.cos(a)) - np.outer(np.sin(b), np.sin(a))          # cos(a + b)
        f = (f - f.min()) / max(np.ptp(f), 1e-9)
        return (1.0 - amount * f ** 2).astype(np.float32)

    def _morph(self, i: int):
        if i not in self._morphs:
            tr = self.sim.pop.traits
            seed = int(self.sim.pop.seed[i])
            m = LG.Morph.from_traits(tr, i, seed=seed)
            bend = float(np.random.default_rng(seed).uniform(-0.15, 0.15))
            self._morphs[i] = (m, float(tr["tail_amplitude"][i]), bend)
        return self._morphs[i]

    def update_scene(self, pose=None):
        sim, pr = self.sim, self.sim.probe
        pose = pose or sim.probe_pose()
        A = pose.axes
        meshes = []
        self.visible = self.inside = 0
        self.boxes = []
        self.tile_boxes = {t: [] for t in self.tiles}
        if sim.n:
            st = sim.state(("pos", "head", "wave_phase", "wave_amp", "bend_kind", "bend_timer", "bend_sign"))
            q = pose.to_probe(st["pos"])
            L = self.length
            sel = ((np.abs(q[:, 0]) < 0.5 * pr.gap + L) & (np.abs(q[:, 1]) < 0.5 * pr.win_w + L)
                   & (np.abs(q[:, 2]) < 0.5 * pr.win_h + L))
            idx = np.flatnonzero(sel)
            self.inside = int(sim.in_slab(st["pos"], pose).sum())
            if len(idx):
                wc, ws = sim.bend_weights(st["bend_kind"][idx], st["bend_timer"][idx], st["bend_sign"][idx])
                Rp = np.einsum("ji,njk->nik", A, heading_matrices(st["head"][idx]))
                Rp = Rp @ roll_matrices(sim.pop.traits["roll"][idx])
                for j, i in enumerate(idx):
                    morph, tail_amp, rod_bend = self._morph(int(i))
                    if morph.kind == KIND_ROD:
                        lp = LG.Pose(bend_c=rod_bend)
                    else:
                        lp = LG.Pose(phase=float(st["wave_phase"][i]), amp=float(st["wave_amp"][i]),
                                     tail_amp=tail_amp, bend_c=float(wc[j]), bend_s=float(ws[j]))
                    md = LG.larva_mesh(morph, lp, "high").transformed(Rp[j], q[i])
                    meshes.append(md)
                    box = larva_box(i, md, q[i, 0], pr.gap, self.cfg.pixel_size, self.cfg.resolution)
                    if box is not None:
                        self.boxes.append(box)
                        for t, b in tile_boxes(box, md, pr.gap, self.cfg.pixel_size, self.cfg.resolution,
                                               self.tiles, self.tile):
                            self.tile_boxes[t].append(b)
                self.visible = len(idx)
        md = LG.MeshData.merge(meshes)
        mesh_from_arrays("MS_PR_Larvae", md.verts, md.faces, md.parts, me=self.b.pr_larvae.data)
        md = self._particles_mesh(pose)
        mesh_from_arrays("MS_PR_Particles", md.verts, md.faces, md.parts, me=self.b.pr_particles.data)

    def _particles_mesh(self, pose) -> LG.MeshData:
        sim, pr = self.sim, self.sim.probe
        ps = sim.particles_state()
        if len(ps["pos"]) == 0:
            return LG.MeshData.empty()
        q = pose.to_probe(ps["pos"])
        s = ps["size"]
        sel = ((np.abs(q[:, 1]) < 0.5 * pr.win_w + s) & (np.abs(q[:, 2]) < 0.5 * pr.win_h + s)
               & (ps["pos"][:, 2] < sim.tank.water_level))
        out = []
        A = pose.axes
        for kind, base in self._pmesh.items():
            k = np.flatnonzero(sel & (ps["kind"] == kind))
            if len(k) == 0:
                continue
            R = np.einsum("ji,njk->nik", A, quats_to_matrices(ps["rot"][k]))
            V = np.einsum("nij,vj->nvi", R, base.verts.astype(np.float64)) * s[k, None, None] + q[k, None, :]
            nv = len(base.verts)
            F = (base.faces[None] + (np.arange(len(k)) * nv)[:, None, None]).reshape(-1, 3)
            out.append(LG.MeshData(V.reshape(-1, 3).astype(np.float32), F.astype(np.int32),
                                   np.tile(base.parts, len(k))))
        return LG.MeshData.merge(out)

    def render(self, path: str | None = None):
        """Render the current state. Returns (digital numbers, linear image)."""
        self.update_scene()
        exr = os.path.join(self.tmp, "probe.exr")
        _render(self.scene, exr)
        img = read_exr(exr)[..., 0]
        if self.fouling is not None:
            img = img * self.fouling
        dn = self.sensor(img, self.b.probe_reference, self.rng)
        if path:
            write_png(path, dn)
        return dn, img


def auto_exposure(img: np.ndarray) -> float:
    """Reference radiance for the sensor: the lit part of the frame (pixels above 5 % of the
    99.5th percentile) gets its median at background_level / 2.5 of full scale."""
    lum = img.mean(axis=2) if img.ndim == 3 else img
    lit = lum[lum > 0.05 * np.percentile(lum, 99.5)]
    return max(2.5 * float(np.median(lit)) if lit.size else float(lum.max()), 1e-6)


class CameraRenderer:
    """Colour camera of the main scene; exposure locked on the first frame (auto_exposure)."""

    def __init__(self, builder, live, sim, name: str, samples: int = 64, denoise: bool = True,
                 tmp_dir: str | None = None):
        self.b, self.live, self.sim = builder, live, sim
        self.name = name
        self.cfg = sim.cameras[name].cfg
        self.cam = builder.cam_objects[name]
        self.samples, self.denoise = samples, denoise
        W, H = self.cfg.resolution
        self.sensor = SensorModel(self.cfg.sensor, (H, W), sim.seed + 31 * (1 + len(name)))
        self.rng = np.random.default_rng(sim.seed + 1234)
        self.reference: float | None = None
        self.tmp = tmp_dir or tempfile.mkdtemp(prefix="ms_cam_")

    def render(self, path: str | None = None):
        sc = self.b.scene
        configure_cycles(sc, self.samples, self.denoise)
        sc.render.image_settings.color_mode = "RGB"
        sc.camera = self.cam
        sc.render.resolution_x, sc.render.resolution_y = self.cfg.resolution
        sc.render.resolution_percentage = 100
        self.live.push(cap=0, scale=1.0, waves=True)
        exr = os.path.join(self.tmp, f"{self.name}.exr")
        try:
            _render(sc, exr)
        finally:
            self.live.push()
        img = read_exr(exr)[..., :3]
        if self.reference is None:
            self.reference = auto_exposure(img)
        dn = self.sensor(img, self.reference, self.rng)
        if path:
            write_png(path, dn)
        return dn, img
