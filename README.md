# MariSense 3D larva simulator

Blender add-on and GPU simulation core that generates synthetic images of fish larvae in hatchery
tanks:

- **Diapason probe**: an 850 nm telecentric shadowgraph between two fork windows. The probe moves
  through its measuring cycle.
- **Colour cameras**: above the water surface or inside the water.

Scope for now: 3D simulation and rendering only. There are no annotations, no sim-to-real work and
no ML.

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
| Tests | `scripts/run_tests.sh` (14 core + 5 Blender tests) |

The sidebar overrides tank, species, DPH range, density, seed, probe speed, passes and particle
densities. With *Measuring cycle* off, the probe holds the manual position and depth.

The first Build compiles the GPU kernels, which takes about 30 s. Later builds use the cache.

## Output (batch)

```
<out>/probe/NNNNNN.png     16-bit grey PNG: 10-bit sensor values << 6, 1456 x 728, 41 um/px
<out>/<camera>/NNNNNN.png  8-bit sRGB
<out>/run.json             resolved configs, larva count, counters; per frame: time, phase,
                           position, pass, depth, probe pose
```

NNNNNN is the frame index at the rig fps. Probe frames are only written during passes, unless you
pass `--all-phases`.

## Configs (`configs/`, SI units, YAML)

| folder | content |
|---|---|
| `species/` | `sea_bream`, `sea_bass`, `meagre` (tables vs DPH: length, morphology, swimming, behaviour), `nylon_phantom` (MVP rods) |
| `tanks/` | `cylindroconical_3m3`, `cylindrical_1m3`, `raceway_rect`, `mvp_aquarium` (geometry, air stones, flow, light) |
| `rigs/` | `diapason_probe` (optics, sensor, mount, protocol), `top_camera`, `inwater_camera` |
| `runs/` | `default`, `early_larvae`, `sea_bass_artemia`, `mvp_phantoms`, `quick_test` |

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
                       kernels (Warp), sim, larva_geom, waves, sensor, pngio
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

- Organs have constant transmission, not thickness-dependent absorption. Nested organ volumes
  overflow Cycles' closure budget.
- No caustics on the tank floor, and no lamp reflection on the water surface (both would add strong
  sampling noise).
- Kinematic flow, not CFD: larvae do not act on the water.
- Prey, debris and bubbles exist only in a periodic box around the probe window. They are not
  spread through the whole tank.
