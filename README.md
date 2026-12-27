# MariSense 3D larva simulator

Blender add-on and GPU simulation core that generates synthetic images of fish and shrimp larvae in
hatchery tanks:

- **Diapason probe**: an 850 nm telecentric shadowgraph between two fork windows. The probe moves
  through its measuring cycle.
- **Fixed 1 L chamber**: the same optics on a chamber of 200 x 200 x 25 mm that never moves. Made for
  shrimp larvae (see *Shrimp chamber*).
- **Colour cameras**: above the water surface or inside the water.

## Install

- Blender ≥ 5.0. Tested with 5.3.1 (snap) on an RTX 4060 using OptiX and CUDA. Without an NVIDIA GPU
  everything falls back to the CPU, which is slow.
- `scripts/install_deps.sh` installs NVIDIA Warp and PyYAML into `vendor/` for Blender's Python.
  This machine already has them.
- Optional: `scripts/install_addon.sh` symlinks the add-on into Blender. Then enable
  *MariSense larva simulator* in Preferences → Add-ons.

## Use

| what | how |
|---|---|
| Live 3D | `scripts/launch_gui.sh`, then 3D Viewport → sidebar (N) → **MariSense** → choose run → **Build** → **Run** |
| Views | *Tank* (cut-away overview), *Top cam*, *Probe* (the gap, orthographic, as the sensor sees it) |
| One image | Render panel → *Probe frame* / *Camera frame* → `output/snapshots/` |
| Sequence | Render panel → *Batch render* (background Blender, `job.log`), or `scripts/render_batch.sh default --seconds 60` |
| Tests | `scripts/run_tests.sh` (27 core + 8 Blender tests) |

The sidebar overrides tank, species, DPH range, density, seed, probe speed, passes and particle
densities. With *Measuring cycle* off, the probe holds the manual position and depth.

The first Build compiles the GPU kernels, which can take up to 90 s. Later builds use the cache.

## Output (batch)

```
<out>/probe/NNNNNN.png     16-bit grey PNG: 10-bit sensor values << 6, 1456 x 728, 41 um/px
<out>/probe/NNNNNN.txt     YOLO labels of that image
<out>/annotations.json     COCO labels of all probe images
<out>/<camera>/NNNNNN.png  8-bit sRGB (no labels)
<out>/run.json             resolved configs, larva count, counters; per frame: time, phase,
                           position, pass, depth, probe pose
```

NNNNNN is the frame index at the rig fps. Probe frames are only written during passes, unless you
pass `--all-phases`.

With the chamber, the folder is `<out>/chamber/`, images are 4878 x 4878 (about 21 MB each), and NNNNNN
is the time in seconds.

## Shrimp chamber

`scripts/render_batch.sh shrimp_chamber --show_labels` renders 5 labelled images, 30 s apart, into
`output/shrimp_chamber/`. Live view: `scripts/launch_gui.sh`, run `shrimp_chamber`.

- **Larva**: whiteleg shrimp, Protozoea III, 2.5 mm, with the 60 body poses and the swimming model
  (active, drift, burst) of `Shrimp_Simulator`. One stage only: `dph` has no effect.
- **Tank**: `shrimp_3m`, with the chamber centred at (0.5, 0, 0.3) m. The camera looks along +y.
- **Water**: the chamber is open at the top and bottom. A slow flow (`through_flow_mm_s`) renews the
  sample in about 40 s, so about four larvae out of five are new after 30 s.
- **Count**: `larvae_inside` (in `run.json` and in the COCO images) is the true number of larvae in the
  chamber. Larvae do not touch the walls, so on average it is 84 to 90 % of density x 1 L. With
  `patchiness`, single images vary much more.
- **Labels**: the thin setae are left out of the boxes.
- `protocol:` and `mount:` overrides are ignored: nothing moves.

**Tiles, for training.** A larva is only about 70 px long in an image of 4878 px, so a detector that shrinks
the whole image loses it. Each image is therefore also cut into 32 overlapping tiles of 1456 x 728, the size
of the Diapason probe images:

```
<out>/tiles/NNNNNN_rR_cC.png     16-bit tile (row R, column C), with its YOLO .txt
<out>/annotations_tiles.json     COCO labels of all tiles; `source` = full image, `tile_origin` = [x, y] in it
<out>/overlays/tiles/            tiles with the boxes drawn (with --show_labels)
```

- The overlap is larger than a larva, so each larva is whole in at least one tile. Copies cut by a tile edge
  follow the usual rule (below 30 % visible: no box).
- Do not add up the tile counts: larvae in an overlap appear twice. Use the full image, or merge the
  detections with `tile_origin`.
- Settings in the run file: `render: {tile: [W, H], tile_overlap: px}`; `tile: [0, 0]` turns it off.
- `scripts/render_batch.sh shrimp_chamber --labels-only` cuts images that are already rendered.

**Training set.** `bash scripts/render_shrimp_dataset.sh` renders 1000 images for training (100 runs of 10, in
`output/train/train_NNN/`) and 200 for validation (20 other runs, in `output/val/val_NNN/`). Folders, files and
image size (1456 x 728) are those of the fish set: `probe/`, `overlays/`, `annotations.json`, `run.json`.

- The images of a run are parts of the chamber image, at random places that do not overlap
  (`render: {tile: [W, H], tile_count: N}`). The full chamber image is not saved. `tile_origin` tells where the
  part was.
- Density (80 to 200 larvae/L), optics, food, debris and bubbles change from run to run.
- Two runs are rendered at a time (about 4 GB of memory each); `JOBS=1` in front of the command for one.
- Finished runs are skipped, so the script can be stopped and started again. A failed run keeps a `render.log`.
- The fish set (`scripts/render_dataset.sh`) uses the same folder names: move this set away before rendering
  the fish set in this project.
- `python3 scripts/make_shrimp_dataset.py --train 100 --val 20 --seed 2026` rewrites the run files
  (`configs/dataset_shrimp/`) and the script.

`scripts/import_shrimp.py` rebuilds `assets/shrimp/protozoea_III.npz` from the pose bank of
`Shrimp_Simulator`.

## Labels (probe images)

Every batch render writes one bounding box per larva, computed from the same meshes that are rendered.

- One class, `larva` (also used for the nylon phantoms). Prey, debris and bubbles are not labelled.
- A larva cut by the image border or a window gets a box around the part in view. Below 30 % visible
  (`render: {min_visible: 0.3}` in the run file) it gets no box, and the image's `larvae_cut` counts it.
- A larva hidden behind another one keeps its full box.
- Extra COCO fields per box: `larva_id` (constant during a run, so the same larva can be followed
  across frames), `species`, `dph`, `length_mm`, `alive`, `visible`, `focus_offset_mm` (distance from
  the focal plane).

| option of `scripts/render_batch.sh` | effect |
|---|---|
| `--show_labels` | also saves every probe image with the boxes drawn on it, in `<out>/overlays/` (green = labelled, red = below `min_visible`). The original images stay clean. Works with `--labels-only` too |
| `--overlay-every N` | same, but only every N-th probe image |
| `--labels-only --out DIR` | labels the probe PNGs already in DIR by replaying the run, without rendering. The run file, seed and simulator code must be the ones used for the render |

Consecutive frames show the same larvae, so split train and validation by run, not by frame.

## Training set

`bash scripts/render_dataset.sh` renders 100 short runs (85 in `output/train/`, 15 in `output/val/`), about
50 labelled probe images each, one per second. Species, age, density, tank, food and optics change from run
to run. Finished runs are skipped, so the script can be stopped and started again.

`python3 scripts/make_dataset.py --train 85 --val 15 --seed 2026` rewrites the run files
(`configs/dataset/`) and the script. Use another seed to get other runs.

## Configs (`configs/`, SI units, YAML)

| folder | content |
|---|---|
| `species/` | `sea_bream`, `sea_bass`, `meagre` (tables vs DPH: length, morphology, swimming, behaviour), `nylon_phantom` (MVP rods), `shrimp` (Protozoea III) |
| `tanks/` | `cylindroconical_3m3`, `cylindrical_1m3`, `raceway_rect`, `mvp_aquarium`, `shrimp_3m` (geometry, air stones, flow, light) |
| `rigs/` | `diapason_probe` (optics, sensor, mount, protocol), its training variants `diapason_soft`, `diapason_sharp`, `diapason_dirty`, `shrimp_chamber` and its variants `_soft`, `_sharp`, `_dirty`, `top_camera`, `inwater_camera` |
| `runs/` | `default`, `early_larvae`, `sea_bass_artemia`, `mvp_phantoms`, `quick_test`, `shrimp_chamber` |
| `dataset/`, `dataset_shrimp/` | the runs of the fish and shrimp training sets (generated) |

A run combines a tank, rigs, cohorts (`species`, `dph: [min, max]`, `density_per_l`), particle
densities, and optional `protocol:` / `mount:` overrides for the probe. Unknown keys are errors.

Calibration knobs with the largest effect:

| knob | controls |
|---|---|
| `source_divergence` | how translucent larvae look in the shadowgraph |
| `numerical_aperture` | defocus across the 40 mm gap |
| `startle_threshold` and `dipole_radius` | how strongly larvae avoid the probe |
| species swimming tables | fit these to your tracked videos |
| `patchiness` | spatial clustering of larvae |

## Layout

```
marisense_sim/core/    no Blender: config, species, tank, population, rig (probe cycle),
                       kernels (Warp), sim, larva_geom, waves, sensor, pngio,
                       annotate (probe bounding boxes)
marisense_sim/bridge/  scene (tank, banks, instancers, probe, cameras, probe-render scene),
                       live (viewport push), render (Cycles + sensor), materials
marisense_sim/ui/      sidebar, operators, HUD
jobs/render_job.py     headless sequence renderer
```

The simulator builds into its own scenes, `MariSense` and `MS_ProbeRender`, and never touches your
scenes.

## Models

- **Population.** Count per cohort is N ~ Poisson(ρV). Positions follow a log-Gaussian Cox process,
  λ(x) ∝ exp(σG(x) − σ²/2) · f_z(z), with G built from random Fourier features (correlation length
  ℓ) and a depth band f_z per species and age. Ages are uniform in [DPH min, DPH max]. Traits are
  interpolated per larva, and length is lognormal (CV).
- **Swimming** (dt = 5 ms, deterministic for a given seed).
  - Burst and coast: bout interval is lognormal; during a burst v → v_b; during a coast
    dv/dt = −v/τ_c.
  - Heading: turn at bout onset, plus steering from walls, surface, probe, depth band, light,
    rheotaxis and Couzin neighbour zones (repulsion always; orientation and attraction once larvae
    school), plus rotational diffusion and a pitch clamp.
  - Tail-beat frequency is f = v/(stride · L). Dead larvae sink.
- **Flow.**
  - Tank circulation: u_θ = U sin(πr/R) in round tanks, a stream-function gyre in rectangular ones.
  - Air-stone plumes: w = W e^{−s}, s = r²/b², b = b₀ + α Δz, u_r = −Wα(b/r)(1 − e^{−s}(1+s)),
    which is divergence-free.
  - Curl-noise turbulence.
  - Probe displacement: dipoles a³/(2r³)(3(U·r̂)r̂ − U) at the prong tips (axial motion) and along
    the submerged members (lateral motion).
  - Chamber: the water goes around the walls and through the open ends (stream functions, no net
    source), so larvae do not pile up inside.
- **Startle.** S = 3|U|a³/r⁴ and P = 1 − exp(−k(S − S_th)₊ dt). The response is a C-start away from
  the probe, then a refractory period.
- **Probe cycle.** Park → enter → at each position: descent (10 s pause at mid-depth on the first
  pass), ascent, swing → exit. Trapezoidal speed profile, at most 3 cm/s, stopping 10 cm above the
  floor. Positions come from a rim pivot and arm angles, or are listed explicitly.
- **Body.** Inextensible midline θ(s) = A(s) sin(2πs/λ − φ) + C-start/S-strike templates, with
  P(s) = −L∫(cos θ, sin θ) ds. Organs are closed meshes: eyes, yolk, oil globule, swim bladder, gut,
  notochord, melanophores and fin fold.
  - Top camera: all larvae are instanced from a pose bank (17 poses per species × DPH bin × swim
    bladder).
  - Probe: exact high-detail mesh per larva in view.
- **Shadowgraph.**
  - Orthographic camera at window A. Depth of field uses Cycles' orthographic aperture radius
    1/(2·fstop) = NA · f_focus.
  - Collimated backlight at window B: E ∝ exp(−θ²/θ_src²).
  - Parts are glass with IOR relative to seawater: tissue 1.012, gas 0.747, oil 1.10, nylon 1.143.
    Transmission and roughness are set per part.
  - The water slab absorbs at 850 nm (4.3 /m). Turbidity and window fouling are optional.
- **Colour cameras.** Glass water body with tinted absorption and scattering. Capillary-gravity
  ripples ω² = (gk + σk³/ρ) tanh(kh) plus boils above the air stones. Larvae and water are
  transparent to shadow rays, so the lamp lights the tank through the surface without caustic noise.
- **Sensor.** e = Poisson(η Φ) + N(0, σ_read²), with PRNU, vignetting and gain jitter.
  DN = round(OETF(e / full well) · (2^bits − 1)). The probe is linear 10-bit; cameras are 8-bit sRGB.
  Camera exposure is locked on the first frame.

## Limits

- The infrared look of the shrimp (transmission of shell, limbs and organs) is an estimate. Adjust it in
  `bridge/materials.py` when real 850 nm photos are available.
- The slow overturning current of `Shrimp_Simulator` is not included in the tank flow.
- Organs have constant transmission, not thickness-dependent absorption. Nested organ volumes
  overflow Cycles' closure budget.
- No caustics on the tank floor, and no lamp reflection on the water surface (both would add strong
  sampling noise).
- Kinematic flow, not CFD: larvae do not act on the water.
- Prey, debris and bubbles exist only in a periodic box around the probe window. They are not
  spread through the whole tank.
