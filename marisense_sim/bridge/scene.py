"""Scene construction.

Main scene  (collection "MariSense"): tank, water body, light, larva + particle instancers
            (Geometry Nodes, pose banks), Diapason probe or chamber model, colour cameras.
Probe scene ("MS_ProbeRender"): static, in probe coordinates. Orthographic camera on
            window A, collimated backlight on window B, water slab, and two meshes rebuilt
            every frame with the exact larvae and particles inside the gap.
"""
from __future__ import annotations

import math

import numpy as np

import bpy
from mathutils import Matrix

from ..core import larva_geom as LG
from ..core.rig import ChamberRig
from ..core.species import KIND_LARVA, KIND_ROD, KIND_SHRIMP
from . import materials as M
from .util import box_arrays, get_collection, mesh_from_arrays, new_object, remove_collection, to_matrix

MAIN_SCENE = "MariSense"
ROOT = "MariSense"
PROBE_SCENE = "MS_ProbeRender"
NODE_GROUPS = ("MS_LarvaInstancer", "MS_ParticleInstancer")
BANKS = ("MS_LarvaBank", "MS_ParticleBank")     # not linked to any scene: used only by the instancers


def instancer_group(name: str, bank):
    """Points (bank_idx INT, rot QUATERNION, scale FLOAT) -> instances picked from `bank`."""
    old = bpy.data.node_groups.get(name)
    if old is not None:
        bpy.data.node_groups.remove(old)
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    ci = ng.nodes.new("GeometryNodeCollectionInfo")
    ci.inputs["Collection"].default_value = bank
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True
    attrs = {}
    for aname, dtype in (("bank_idx", "INT"), ("rot", "QUATERNION"), ("scale", "FLOAT")):
        na = ng.nodes.new("GeometryNodeInputNamedAttribute")
        na.data_type = dtype
        na.inputs["Name"].default_value = aname
        attrs[aname] = na
    L = ng.links.new
    L(gi.outputs[0], iop.inputs["Points"])
    L(ci.outputs[0], iop.inputs["Instance"])
    L(attrs["bank_idx"].outputs["Attribute"], iop.inputs["Instance Index"])
    L(attrs["rot"].outputs["Attribute"], iop.inputs["Rotation"])
    L(attrs["scale"].outputs["Attribute"], iop.inputs["Scale"])
    L(iop.outputs[0], go.inputs[0])
    return ng


def _smooth_by_angle(me, deg: float = 35.0):
    if hasattr(me, "set_sharp_from_angle"):
        me.set_sharp_from_angle(angle=math.radians(deg))


def probe_camera_matrix(x: float) -> Matrix:
    """Camera at probe-frame x looking along +x, image up = +z (columns -y, +z, -x)."""
    return Matrix(((0.0, 0.0, -1.0, x), (-1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))


class SceneBuilder:
    def __init__(self, sim, scene=None):
        """Builds into its own scene (default "MariSense"), never into the user's scenes."""
        self.sim = sim
        self.scene = scene or bpy.data.scenes.get(MAIN_SCENE) or bpy.data.scenes.new(MAIN_SCENE)
        self.probe_scene = None
        self.probe_empty = None
        self.cam_objects: dict[str, object] = {}

    # ------------------------------------------------------------------ public
    @staticmethod
    def clear():
        remove_collection(ROOT)
        for name in BANKS:
            remove_collection(name)
        ps = bpy.data.scenes.get(PROBE_SCENE)
        if ps is not None:
            remove_collection("MS_PR")
            bpy.data.scenes.remove(ps)
        for n in NODE_GROUPS:
            ng = bpy.data.node_groups.get(n)
            if ng is not None:
                bpy.data.node_groups.remove(ng)
        for store in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
            for block in list(store):
                if block.name.startswith("MS_") and block.users == 0:
                    store.remove(block)

    def build(self):
        self.clear()
        sc = self.scene
        sc.unit_settings.system = "METRIC"
        sc.display.shading.show_backface_culling = True       # Workbench: tank walls as cutaway
        sc.display.shading.color_type = "MATERIAL"
        self.root = get_collection(ROOT, scene=sc)
        self.c_env = get_collection("MS_Environment", self.root, sc)
        self.c_life = get_collection("MS_Life", self.root, sc)
        self.c_probe = get_collection("MS_ProbeRig", self.root, sc)
        self.c_cams = get_collection("MS_Cameras", self.root, sc)
        self._build_environment()
        self._build_banks()
        self._build_instancers()
        self._build_probe()
        self._build_cameras()
        if self.sim.probe is not None:
            self._build_probe_scene()
        return self

    # ------------------------------------------------------------------ environment
    def _build_environment(self):
        tank, tc = self.sim.tank, self.sim.sc.tank
        V, F = tank.shell_mesh(160)
        me = mesh_from_arrays("MS_TankShell", V, F)
        _smooth_by_angle(me)
        me.materials.append(M.diffuse_material("MS_Wall", tc.wall_color, 0.7, backface_culling=True))
        self.shell = new_object("MS_TankShell", me, self.c_env)

        if tank.is_round:
            n_rings = int(np.clip(math.ceil(tank.R / 0.008), 16, 140))
            V, F, top = tank.water_mesh(n_seg=256, n_rings=n_rings)
        else:
            V, F, top = tank.water_mesh(grid=0.008)
        me = mesh_from_arrays("MS_Water", V, F)
        _smooth_by_angle(me, 25.0)
        me.materials.append(M.water_body_material(tc.water_tint, tc.water_scattering))
        self.water = new_object("MS_Water", me, self.c_env)
        self.water.hide_viewport = True          # rendered, not drawn in the viewport
        self.water_top = top
        self.water_top_xy = V[top, :2].astype(np.float64)

        ld = bpy.data.lights.new("MS_Light", "AREA")
        ld.shape = "DISK"
        ld.size = tc.light_size
        ld.energy = tc.light_power
        self.light = new_object("MS_Light", ld, self.c_env)
        self.light.location = tc.light_position
        # The lamp reaches surfaces only by direct light through shadow-transparent water and
        # larvae (materials._glass). Paths that hit it after a delta reflection/refraction
        # (lamp mirrored in the surface, diffuse -> refraction -> lamp) are only reachable by
        # BSDF sampling: fireflies and double counting. 64 spp: 23 % -> 0.8 % pixel noise.
        self.light.visible_glossy = False
        self.light.visible_transmission = False
        M.set_world(self.scene, (0.04, 0.04, 0.045), 1.0)

    # ------------------------------------------------------------------ pose banks
    def _build_banks(self):
        """One bank group per (species, DPH bin, swim bladder); BANK_POSES meshes per group."""
        sim = self.sim
        tr = sim.pop.traits
        rgb = M.part_materials("rgb")
        self.c_lbank = bpy.data.collections.new(BANKS[0])
        self.c_lbank.use_fake_user = True
        self.group_id = np.zeros(sim.n, np.int64)
        lengths = []
        k = 0
        for s_idx, sp in enumerate(sim.species):
            sel = np.flatnonzero(sim.pop.species == s_idx)
            if len(sel) == 0:
                continue
            dph = tr["dph"][sel]
            lo, hi = float(dph.min()), float(dph.max())
            nb = 1 if sp.kind != KIND_LARVA else int(np.clip(math.ceil((hi - lo) / 3.0) + 1, 1, 6))
            centres = np.linspace(lo, hi, nb) if nb > 1 else np.array([0.5 * (lo + hi)])
            b = np.abs(dph[:, None] - centres[None]).argmin(axis=1)
            sb = tr["swim_bladder"][sel].astype(np.int64)
            for bi in range(nb):
                for sbv in (0, 1):
                    members = sel[(b == bi) & (sb == sbv)]
                    if len(members) == 0:
                        continue
                    t0 = sp.traits(np.array([centres[bi]]))
                    morph = LG.Morph.from_traits(t0, 0, seed=1000 + k)
                    morph.swim_bladder = bool(sbv)
                    self._make_bank_group(k, morph, float(t0["tail_amplitude"][0]), rgb)
                    self.group_id[members] = k
                    lengths.append(morph.length)
                    k += 1
        self.bank_len = np.array(lengths if lengths else [1.0])

        pbank = bpy.data.collections.new(BANKS[1])
        pbank.use_fake_user = True
        self.c_pbank = pbank
        for kind in range(4):
            md = LG.particle_mesh(kind, seed=kind, lod="low")
            me = mesh_from_arrays(f"MS_PP_{kind:04d}", md.verts, md.faces, md.parts)
            for m in rgb:
                me.materials.append(m)
            new_object(f"MS_PP_{kind:04d}", me, pbank)

    def _make_bank_group(self, k: int, morph, tail_amp: float, mats):
        rod, shrimp = morph.kind == KIND_ROD, morph.kind == KIND_SHRIMP
        poses = LG.shrimp_bank_poses() if shrimp else LG.bank_poses(tail_amp)
        shared = None
        for j, pose in enumerate(poses):
            name = f"MS_PB_{k * LG.BANK_POSES + j:05d}"
            if rod and shared is not None:
                me = shared
            else:
                md = LG.larva_mesh(morph, LG.Pose() if rod else pose, "low")
                me = mesh_from_arrays(name, md.verts, md.faces, md.parts)
                for m in mats:
                    me.materials.append(m)
                shared = me
            ob = new_object(name, me, self.c_lbank)
            if shrimp:                      # tens of thousands are drawn: the probe view keeps full detail
                ob.modifiers.new("MS_LowDetail", "DECIMATE").ratio = 0.1

    # ------------------------------------------------------------------ instancers
    def _build_instancers(self):
        self.larva_points = new_object("MS_LarvaePoints", bpy.data.meshes.new("MS_LarvaePoints"), self.c_life)
        mod = self.larva_points.modifiers.new("MS_Instancer", "NODES")
        mod.node_group = instancer_group("MS_LarvaInstancer", self.c_lbank)
        self.particle_points = new_object("MS_ParticlePoints", bpy.data.meshes.new("MS_ParticlePoints"),
                                          self.c_life)
        mod = self.particle_points.modifiers.new("MS_Instancer", "NODES")
        mod.node_group = instancer_group("MS_ParticleInstancer", self.c_pbank)

    # ------------------------------------------------------------------ probe model
    def _build_probe(self):
        pr = self.sim.probe
        if pr is None:
            return
        self.probe_empty = bpy.data.objects.new("MS_Probe", None)
        self.c_probe.objects.link(self.probe_empty)
        self.probe_empty.empty_display_size = 0.02
        if isinstance(pr, ChamberRig):
            self._build_chamber(pr)
            return
        plastic = M.diffuse_material("MS_ProbePlastic", (0.86, 0.87, 0.89), 0.35)
        window = M.diffuse_material("MS_ProbeWindow", (0.04, 0.06, 0.08), 0.6)
        metal = M.diffuse_material("MS_ProbeRod", (0.55, 0.57, 0.60), 0.3)
        xo = 0.5 * pr.gap + 0.5 * pr.prong_t
        zc = pr.prong_bottom + 0.5 * pr.prong_h
        z_cap_top = pr.prong_bottom + pr.prong_h + pr.cap_h
        rod_len = (pr.z_park - min(pr.z_bottom)) + 0.25
        wx = 0.5 * pr.gap
        parts = [
            ("MS_ProngA", (-xo, 0.0, zc), (0.5 * pr.prong_t, 0.5 * pr.prong_d, 0.5 * pr.prong_h), plastic),
            ("MS_ProngB", (xo, 0.0, zc), (0.5 * pr.prong_t, 0.5 * pr.prong_d, 0.5 * pr.prong_h), plastic),
            ("MS_Cap", (0.0, 0.0, z_cap_top - 0.5 * pr.cap_h), (0.5 * pr.cap_w, 0.5 * pr.cap_d, 0.5 * pr.cap_h), plastic),
            ("MS_Rod", (0.0, 0.0, z_cap_top + 0.5 * rod_len), (0.008, 0.008, 0.5 * rod_len), metal),
            ("MS_WindowA", (-wx + 0.00005, 0.0, 0.0), (0.00025, 0.5 * pr.win_w, 0.5 * pr.win_h), window),
            ("MS_WindowB", (wx - 0.00005, 0.0, 0.0), (0.00025, 0.5 * pr.win_w, 0.5 * pr.win_h), window),
        ]
        for name, c, h, mat in parts:
            V, F = box_arrays(c, h)
            me = mesh_from_arrays(name, V, F, smooth=False)
            me.materials.append(mat)
            ob = new_object(name, me, self.c_probe)
            ob.parent = self.probe_empty
        V, F = box_arrays((0.0, 0.0, 0.0), (0.5 * pr.gap, 0.5 * pr.win_w, 0.5 * pr.win_h))
        slab = new_object("MS_Slab", mesh_from_arrays("MS_Slab", V, F, smooth=False), self.c_probe)
        slab.parent = self.probe_empty
        slab.display_type = "WIRE"
        slab.hide_render = True

    def _build_chamber(self, pr):
        """Four walls (window and light panel dark / bright, sides clear) and a support rod."""
        mats = {"CameraWindow": M.diffuse_material("MS_ProbeWindow", (0.04, 0.06, 0.08), 0.6),
                "LightPanel": M.diffuse_material("MS_ChamberLight", (0.95, 0.95, 0.90), 0.6)}
        clear = M.diffuse_material("MS_ChamberWall", (0.55, 0.75, 0.85), 0.3)
        parts = [(name, c, h, mats.get(name, clear)) for name, c, h in pr.walls()]
        r, top = 0.005, self.sim.tank.cfg.wall_height
        z0, z1 = 0.5 * pr.win_h, max(top - pr.cfg.center[2], 0.5 * pr.win_h + 0.02)
        parts.append(("Rod", (0.0, -0.5 * pr.win_w - 0.5 * pr.wall, 0.5 * (z0 + z1)), (r, r, 0.5 * (z1 - z0)),
                      M.diffuse_material("MS_ProbeRod", (0.55, 0.57, 0.60), 0.3)))
        for name, c, h, mat in parts:
            V, F = box_arrays(c, h)
            me = mesh_from_arrays(f"MS_{name}", V, F, smooth=False)
            me.materials.append(mat)
            ob = new_object(f"MS_{name}", me, self.c_probe)
            ob.parent = self.probe_empty
            if name != "Rod":
                ob.display_type = "WIRE"          # the larvae inside stay visible

    # ------------------------------------------------------------------ cameras
    def _build_cameras(self):
        tank = self.sim.tank
        for name, cr in self.sim.cameras.items():
            cd = bpy.data.cameras.new(f"MS_Cam_{name}")
            cd.lens = cr.cfg.lens_mm
            cd.sensor_width = cr.cfg.sensor_width_mm
            cd.sensor_fit = "HORIZONTAL"
            cd.clip_start = 0.002
            cd.clip_end = 50.0
            ob = new_object(f"MS_Cam_{name}", cd, self.c_cams)
            ob.matrix_world = to_matrix(cr.matrix)
            self.cam_objects[name] = ob
        lo, hi = tank.bbox()
        span = float(np.max(hi - lo))
        cd = bpy.data.cameras.new("MS_Overview")
        cd.lens = 35.0
        cd.clip_start = 0.002
        cd.clip_end = 100.0
        ov = new_object("MS_Overview", cd, self.c_cams)
        from ..core.rig import look_at
        target = np.array([0.0, 0.0, 0.45 * tank.water_level])
        ov.matrix_world = to_matrix(look_at(target + np.array([1.6, -1.9, 1.5]) * span, target))
        self.overview = ov
        pr = self.sim.probe
        if pr is not None:
            cd = bpy.data.cameras.new("MS_ProbeView")
            cd.type = "ORTHO"
            cd.ortho_scale = pr.cfg.resolution[0] * pr.cfg.pixel_size
            cd.sensor_fit = "HORIZONTAL"
            cd.clip_start = 0.0002
            cd.clip_end = pr.gap
            pv = new_object("MS_ProbeView", cd, self.c_cams)
            pv.parent = self.probe_empty
            pv.matrix_basis = probe_camera_matrix(-0.5 * pr.gap + 0.0004)
            self.probe_view = pv
        first = next(iter(self.cam_objects.values()), None)
        self.scene.camera = first or ov
        if self.sim.cameras:
            cfg = next(iter(self.sim.cameras.values())).cfg
            self.scene.render.resolution_x, self.scene.render.resolution_y = cfg.resolution

    # ------------------------------------------------------------------ probe render scene
    def _build_probe_scene(self):
        pr = self.sim.probe
        cfg = pr.cfg
        ps = bpy.data.scenes.new(PROBE_SCENE)
        self.probe_scene = ps
        coll = bpy.data.collections.new("MS_PR")
        ps.collection.children.link(coll)
        W, H = cfg.resolution
        px = cfg.pixel_size
        cd = bpy.data.cameras.new("MS_PR_Camera")
        cd.type = "ORTHO"
        cd.ortho_scale = W * px
        cd.sensor_fit = "HORIZONTAL"
        cd.clip_start = 1e-5
        cd.clip_end = 1.0
        focus = 0.5 * pr.gap
        cd.dof.use_dof = True
        cd.dof.focus_distance = focus
        # Cycles ortho DOF: aperture radius = 1 / (2 fstop) -> ray half-angle = radius / focus = NA
        cd.dof.aperture_fstop = 1.0 / (2.0 * cfg.numerical_aperture * focus)
        cam = new_object("MS_PR_Camera", cd, coll)
        cam.matrix_world = probe_camera_matrix(-0.5 * pr.gap)
        ps.camera = cam

        s = 0.75 * W * px
        xg = 0.5 * pr.gap
        V = np.array([[xg, -s, -s], [xg, -s, s], [xg, s, s], [xg, s, -s]])
        F = np.array([[0, 1, 2], [0, 2, 3]])
        me = mesh_from_arrays("MS_PR_Backlight", V, F, smooth=False)
        me.materials.append(M.backlight_material(1.0, cfg.source_divergence))
        new_object("MS_PR_Backlight", me, coll)

        absorb, scatter = cfg.water_absorption_per_m, cfg.turbidity_per_m
        eps = 1e-4
        self.probe_water_path = pr.gap - 2 * eps
        if absorb + scatter > 0:
            V, F = box_arrays((0.0, 0.0, 0.0), (xg - eps, s, s))
            me = mesh_from_arrays("MS_PR_Water", V, F, smooth=False)
            me.materials.append(M.water_volume_material(absorb, scatter))
            new_object("MS_PR_Water", me, coll)
        self.probe_reference = (M.backlight_mean_gain(cfg.numerical_aperture, cfg.source_divergence)
                                * math.exp(-(absorb + scatter) * self.probe_water_path))

        ir = M.part_materials("ir")
        for name in ("MS_PR_Larvae", "MS_PR_Particles"):
            me = bpy.data.meshes.new(name)
            for m in ir:
                me.materials.append(m)
            new_object(name, me, coll)
        self.pr_larvae = bpy.data.objects["MS_PR_Larvae"]
        self.pr_particles = bpy.data.objects["MS_PR_Particles"]

        w = bpy.data.worlds.get("MS_PR_World") or bpy.data.worlds.new("MS_PR_World")
        w.color = (0.0, 0.0, 0.0)
        if w.node_tree is None:
            w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        if bg is not None:
            bg.inputs["Strength"].default_value = 0.0
        ps.world = w
        ps.render.resolution_x, ps.render.resolution_y = W, H
        ps.render.resolution_percentage = 100
