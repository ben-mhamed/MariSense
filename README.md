# MariSense — Shrimp Aquaculture Simulator

A modular Python and Blender simulation platform for developing non-invasive, camera-based shrimp larvae counting and tank population estimation systems.

> **Development status:** Research prototype. Numerical movement, instanced rendering, environmental particles, sampling chamber geometry and visible-light optics have been developed. Infrared imaging, realistic distributed aeration, multi-stage biology, dataset generation and population estimation validation remain future work. This is not a validated hatchery monitoring product.

## Table of contents

- [Overview](#overview)
- [System architecture](#system-architecture)
- [Implemented and planned features](#implemented-and-planned-features)
- [Installation](#installation)
- [Repository structure](#repository-structure)
- [Configuration](#configuration)
- [Quick start](#quick-start)
- [Complete build pipeline](#complete-build-pipeline)
- [Interactive Blender playback](#interactive-blender-playback)
- [Sampling chamber and population estimation](#sampling-chamber-and-population-estimation)
- [Optical environment](#optical-environment)
- [Simulation data formats](#simulation-data-formats)
- [Machine learning dataset roadmap](#machine-learning-dataset-roadmap)
- [Larval development roadmap](#larval-development-roadmap)
- [Aeration roadmap](#aeration-roadmap)
- [Testing and validation](#testing-and-validation)
- [Troubleshooting](#troubleshooting)
- [Performance and reproducibility](#performance-and-reproducibility)
- [Scientific limitations](#scientific-limitations)
- [Development roadmap](#development-roadmap)
- [Contributing](#contributing)

## Overview

Traditional hatchery population estimation commonly involves collecting water samples, counting larvae in each sample and extrapolating the measured concentration to the tank. MariSense investigates an alternative: an open-ended submerged optical chamber of known volume, observed periodically by a camera without repeatedly extracting water.

The simulator provides a controlled environment in which the true population, individual positions and chamber occupancy are known. It is intended to support engineering design, synthetic computer vision data generation, sampling strategy evaluation and eventual physical prototype validation.

The reference scenario is a cylindrical tank of diameter 3 m and water depth 0.6 m, containing 50,000 simulated Protozoea III larvae. These are exploratory defaults, not husbandry recommendations or measured hatchery conditions.

## System architecture

```mermaid
flowchart TD
    C[JSON configuration] --> N[NumPy numerical simulation]
    C --> G[Blender environment geometry]
    N --> T[Larval and particle snapshots]
    A[Animated anatomical assets] --> P[Reusable pose bank]
    T --> I[Geometry Nodes instancing]
    P --> I
    G --> S[Sampling and optical scene]
    I --> S
    S -. planned .-> D[Camera images and annotations]
    D -. planned .-> M[Computer vision model]
    M -. planned .-> E[Population estimate and uncertainty]
    T --> O[Ground-truth chamber occupancy]
    O -. validation .-> E
```

Numerical movement is computed outside Blender using NumPy. Blender consumes recorded states rather than acting as the biological or hydrodynamic solver. This separation permits reproducible experiments and avoids creating a separate armature for every individual.

## Implemented and planned features

| Component | Status |
|---|---|
| Cylindrical tank and water geometry | Implemented in guide |
| Protozoea III anatomical model and skeletal animation | Implemented in guide |
| Numerical larval movement and analytical currents | Implemented in guide |
| Geometry Nodes population instancing and playback | Playback previously confirmed |
| Bubbles, algae proxies, food and debris | Initial implementation |
| Open-ended sampling chamber and occupancy | Initial implementation |
| Segment-based wall collision handling | Initial implementation; validation required |
| Backlight, frontlight and dark-field-inspired illumination | Optical scene build confirmed |
| Water absorption and scattering | Approximate RGB shaders |
| Temporary optical inspection camera | Diagnostic implementation |
| Distributed airflow-based aeration | Planned |
| Pulsed near-infrared imaging | Planned |
| Permanent calibrated camera and optical housing | Planned |
| Automated images and ground-truth masks | Planned |
| Multi-stage anatomical assets | Planned |
| ML detection and real-world validation | Planned |

Successful scene generation does not establish optical or biological validity. The earlier larval visibility issue in the environmental scene has not been confirmed resolved.

## Installation

### Prerequisites

- Python 3 with a virtual environment (use the version supported by the repository dependencies).
- Blender with Geometry Nodes and Cycles support. Blender 5.3.1 was used successfully for the optical scene build in the development environment; other versions require compatibility testing.
- NumPy, pytest and Pillow for numerical simulation, tests and image analysis.
- Sufficient RAM and disk space for trajectory caches and rendered images. A supported GPU is helpful but not required.

Clone the repository using the URL supplied by its maintainer, then enter its root directory:

```bash
cd shrimp-aquaculture-simulator
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

If a maintained requirements file exists:

```bash
python -m pip install -r requirements.txt
```

Otherwise, the known core dependencies can be installed with:

```bash
python -m pip install numpy pytest pillow
```

Additional dependencies used by earlier visualization scripts may need installation according to their imports. Blender uses its own embedded Python environment; installing packages into `.venv` does not automatically make them available inside Blender.

### Blender executable

On macOS:

```bash
export BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
"$BLENDER" --version
```

On Linux, if Blender is on PATH:

```bash
export BLENDER=blender
```

On Windows PowerShell, set `$BLENDER` to the installed executable path and invoke it with `& $BLENDER`. Activate the virtual environment using `.venv\Scripts\Activate.ps1`. The remaining shell examples use macOS/Linux syntax.

Run all terminal commands from the repository root unless stated otherwise.

## Repository structure

The following is the expected layout based on the development guide; a checkout may differ.

```text
shrimp-aquaculture-simulator/
├── README.md
├── configs/
│   └── simulation.json
├── assets/larvae/
│   ├── zoea_III.blend
│   ├── zoea_III_animated.blend
│   └── zoea_III_pose_bank.blend
├── scenes/
│   ├── aquaculture.blend
│   ├── aquaculture_population.blend
│   ├── aquaculture_environment.blend
│   ├── aquaculture_sampling.blend
│   └── aquaculture_optics.blend
├── src/
│   ├── environment/   # Tank, water, currents, aeration, materials, optics
│   ├── biology/       # Anatomy, rigging, animation, behaviour
│   ├── simulation/    # Population, movement, boundaries, mixing, particles
│   ├── sampling/      # Occupancy, residence, chamber geometry, collisions
│   └── rendering/     # Pose bank, loaders, instances, controllers, metrics
├── tests/
├── outputs/
│   ├── trajectories/
│   ├── particles/
│   ├── experiments/
│   └── images/
├── main.py
├── inspect_larva.py
├── animate_larva.py
├── simulate_movement.py
├── visualize_movement.py
├── visualize_currents.py
├── analyze_sampling.py
├── analyze_mixing.py
├── run_hydrodynamic_experiment.py
├── build_pose_bank.py
├── build_population_scene.py
├── build_environment_particles.py
├── build_sampling_chamber.py
├── build_optical_environment.py
├── play_population.py
├── inspect_chamber.py
└── preview_optics.py
```

### Module responsibilities

| Module | Responsibility |
|---|---|
| `src/environment/currents.py` | Analytical water velocity field |
| `src/simulation/population.py` | Initial larval states |
| `src/simulation/movement.py` | Biological movement and integration |
| `src/simulation/particles.py` | Bubble emission and suspended particle transport |
| `src/sampling/chamber_geometry.py` | Shared local/world chamber geometry |
| `src/sampling/collisions.py` | Swept segment–box collision approximation |
| `src/sampling/chamber_occupancy.py` | Centre-based occupancy and IDs |
| `src/rendering/pose_bank.py` | Bake animated anatomy into reusable meshes |
| `src/rendering/instances.py` | Larval Geometry Nodes instancing |
| `src/rendering/trajectory_loader.py` | Load and interpolate larval snapshots |
| `src/rendering/population_controller.py` | Update larval mesh attributes |
| `src/rendering/particle_loader.py` | Load environmental snapshots |
| `src/rendering/particle_instances.py` | Environmental point meshes and instances |
| `src/rendering/particle_controller.py` | Update environmental geometry |
| `src/environment/lighting.py` | Area-light configurations |
| `src/environment/optical_panels.py` | Emissive and dark backgrounds |
| `src/environment/water_optics.py` | Volume absorption and scattering |
| `src/environment/optics.py` | Assemble optical environment |
| `src/rendering/optical_settings.py` | Cycles and ambient light settings |
| `src/rendering/image_metrics.py` | Image intensity and contrast metrics |

## Configuration

`configs/simulation.json` is the primary configuration source. Preserve existing keys when changing settings. Do not replace the complete file with a partial example.

| Section | Purpose |
|---|---|
| `seed` | Reproducible randomness |
| `tank`, `water` | Physical geometry and water settings |
| `biology`, `movement` | Anatomy and swimming behaviour |
| `simulation` | Time step, duration and recording settings |
| `hydrodynamics` | Analytical circulation and turbulence |
| `population_rendering` | Pose bank and preview population |
| `environment_particles` | Bubble and suspended particle settings |
| `sampling` | Chamber geometry and collision settings |
| `optics` | Lighting, water optics and rendering |

### Reference parameters

| Parameter | Default/reference | Units |
|---|---:|---|
| Tank diameter | 3 | m |
| Water depth | 0.6 | m |
| Nominal tank volume | 4241.15 | L |
| Numerical population | 50000 | larvae |
| Nominal Zoea body length | 2.5 | mm |
| Numerical integration rate | 60 | Hz |
| Snapshot recording rate | 1 | Hz |
| Pose bank size | 60 | poses |
| Anatomical cycle | 1 | s |
| Development preview population | 1000 | larvae |
| Bubble emission | 150 | bubbles/s |
| Bubble diameter | 0.5–3 | mm |
| Bubble population cap | 3000 | bubbles |
| Algae proxy population | 20000 | particles |
| Food proxy population | 5000 | particles |
| Debris proxy population | 2000 | particles |
| Chamber internal dimensions (X,Y,Z) | 0.20, 0.025, 0.20 | m |
| Chamber centre | 0.5, 0, 0.3 | m |
| Wall thickness | 0.003 | m |
| Larval collision clearance | 2 | mm |
| Water absorption parameter | 0.5 | m⁻¹ (target) |
| Water scattering parameter | 4 | m⁻¹ (target) |
| Cycles render samples | 128 | samples/pixel |

All numerical defaults are provisional. Verify the actual JSON values before running experiments. Use metres and seconds internally; convert millimetres explicitly. One Blender unit is intended to represent one metre.

Validate JSON syntax and top-level keys:

```bash
python -m json.tool configs/simulation.json > /dev/null
python -c 'import json; print(json.load(open("configs/simulation.json")).keys())'
```

## Quick start

If the base tank and animated larva assets already exist, and the configuration includes all required sections, run:

```bash
source .venv/bin/activate
export BLENDER=/Applications/Blender.app/Contents/MacOS/Blender
python simulate_movement.py
"$BLENDER" --background --python-exit-code 1 --python build_pose_bank.py
"$BLENDER" --background --python-exit-code 1 --python build_population_scene.py
"$BLENDER" --background --python-exit-code 1 --python build_environment_particles.py
"$BLENDER" --background --python-exit-code 1 --python build_sampling_chamber.py
"$BLENDER" --background --python-exit-code 1 --python build_optical_environment.py
```

Open `scenes/aquaculture_optics.blend` in Blender. Run `play_population.py` from the Scripting workspace, return to Layout and press Spacebar in the viewport. Stop playback before rendering.

## Complete build pipeline

### 1. Prepare the base assets

Required inputs are `scenes/aquaculture.blend` and `assets/larvae/zoea_III_animated.blend`. If missing, consult the tank/anatomy construction scripts (`main.py`, `inspect_larva.py`, `animate_larva.py`) and the repository's earlier component guides. Their exact invocation and output contracts must be checked in the checkout; the downstream pipeline does not create these inputs automatically.

### 2. Generate numerical trajectories

Archive previous `outputs/trajectories` and `outputs/particles` directories before a new run to avoid stale snapshots. Preserve any experimental results you need.

```bash
python simulate_movement.py
```

Expected outputs: `population_metadata.npz`, `snapshot_*.npz` and synchronized `particles_*.npz` files. Chamber collisions require the sampling configuration to be enabled before this run.

### 3. Bake anatomical poses

```bash
"$BLENDER" --background --python-exit-code 1 --python build_pose_bank.py
```

Output: `assets/larvae/zoea_III_pose_bank.blend`. Rebuild only when the source anatomy, animation or pose-bank settings change. Verify physical size and pose ordering.

### 4. Build larval population

```bash
"$BLENDER" --background --python-exit-code 1 --python build_population_scene.py
```

Output: `scenes/aquaculture_population.blend` and `outputs/trajectories/render_indices.npy`. The point mesh stores per-agent positions, IDs, rotations, scale and pose indices. Geometry Nodes instances shared meshes instead of duplicating skeletons.

### 5. Add environmental particles

```bash
"$BLENDER" --background --python-exit-code 1 --python build_environment_particles.py
```

Output: `scenes/aquaculture_environment.blend`. The initial bubble snapshot may be empty; bubbles are emitted after simulation begins.

### 6. Build the sampling chamber

```bash
"$BLENDER" --background --python-exit-code 1 --python build_sampling_chamber.py
```

Output: `scenes/aquaculture_sampling.blend`. The chamber has four walls and open top/bottom ends. Changing its dimensions or position requires regenerating numerical trajectories as well as rebuilding the scene.

### 7. Build optical environment

```bash
"$BLENDER" --background --python-exit-code 1 --python build_optical_environment.py
```

Output: `scenes/aquaculture_optics.blend`. Expected default mode: `BACKLIGHT`, with one emissive panel. Lighting-only changes do not require new trajectories unless biological responses to light are introduced.

### Rebuild dependencies

| Change | Required rebuild |
|---|---|
| Population, movement, currents, particle dynamics | Numerical trajectories and downstream scenes |
| Chamber dimensions, position, collisions | Numerical trajectories and downstream scenes |
| Anatomy or animation | Pose bank and downstream population scenes; numerical run if biological parameters change |
| Preview population size | Population scene and all downstream scenes |
| Lighting or optical shader settings | Optical scene |
| Playback script only | Rerun script in Blender |

## Interactive Blender playback

1. Open the desired generated `.blend` scene.
2. Switch to the **Scripting** workspace.
3. Open the external `play_population.py` file in the Text Editor.
4. Click **Run Script**.
5. Return to **Layout** and place the mouse over the 3D Viewport.
6. Press Spacebar or click Play in the Timeline.
7. Confirm the frame number advances.

The script registers a frame-change handler; it does not start playback automatically. Rerun it after reopening a scene. The updated particle controller requires particle snapshots to exist.

For scripts executed inside Blender's Text Editor, resolve the repository root using the saved scene path:

```python
ROOT = Path(bpy.data.filepath).resolve().parent.parent
sys.path.insert(0, str(ROOT))
```

This assumes the `.blend` file is directly inside `scenes/`. Terminal build scripts instead use `Path(__file__).resolve().parent`.

At 60 FPS, frame 1 corresponds to time zero, frame 61 to one second and frame 601 to ten seconds. With 60 snapshots at times 0–59 s, the last frame is 3541. Actual duration depends on recorded data.

Use Solid mode for playback. Rendered Cycles mode is much slower. Hide `WaterVolume` temporarily in the viewport if it obscures the organisms; restore it before optical validation.

## Sampling chamber and population estimation

The chamber's internal volume is `0.20 × 0.025 × 0.20 = 0.001 m³ = 1 L`. The camera observes along local +Y, with the observation face in the X–Z plane. The top and bottom remain open for exchange.

`inspect_chamber.py`, executed inside Blender, displays numerical occupancy in a popup. It uses the complete numerical population, not just the rendered preview subset. Intermediate frames may use interpolated positions; scientific measurements should use exact stored snapshots.

The basic estimator is:

$$\widehat N = \frac{V_T}{V_S}\frac{1}{K}\sum_{k=1}^{K} n_k$$

where `V_T` is tank water volume, `V_S` is sampling volume, and `n_k` is instantaneous occupancy at capture `k`.

For 50,000 uniformly distributed point agents in the nominal 4241.15 L tank, expected one-litre occupancy is about 11.79. This is a reference calculation, not an observed simulation result.

The estimator requires representative sampling. Wall clearance changes accessible centre volume; solid hardware displaces water; flow, phototaxis and spatial clustering can introduce bias. Repeated images are temporally correlated and must not be treated automatically as independent samples. Estimate effective sample size and uncertainty using appropriate time-series or block-resampling methods after validation.

Keep three quantities separate: actual chamber occupancy, optically visible larvae and detector-predicted count. A perfect image detector does not guarantee an unbiased tank population estimate.

## Optical environment

Supported initial modes: `BACKLIGHT`, `FRONTLIGHT`, `DARKFIELD`. The last is dark-field-inspired rather than a calibrated microscope configuration. The default backlight uses an emissive panel instead of simultaneously enabling a full-power area light.

To inspect optics:

1. Open `aquaculture_optics.blend`.
2. Run `play_population.py` and select a desired frame, then stop playback.
3. Run `preview_optics.py` in the Scripting workspace.
4. Return to Layout and choose View → Cameras → Active Camera.
5. Press F12 (or Fn+F12 on macOS) to render.

The diagnostic camera is orthographic, with a 0.24 m view width and 1024 × 1024 resolution. It is not the final calibrated camera.

For scientific previews, set `population_rendering.preview_population` to the full numerical population and rebuild the downstream scenes. A 1000-agent preview contains only about 0.24 expected chamber occupants under uniform sampling.

### Planned NIR imaging

Evaluate pulsed 850 nm and 940 nm illumination using a monochrome NIR-sensitive camera, matching lens/filter and sealed optical path. Infrared may reduce disturbance, but stage-specific behavioural neutrality must be tested. Water absorption, sensor sensitivity, heating and exposure must be calibrated. Thermal infrared is not a substitute for imaging through water.

Cycles is RGB-based: a red light or grayscale image is not a physically accurate infrared simulation. The planned approximation requires measured wavelength-specific optical properties and real-image calibration. A spectral renderer may be investigated if necessary.

## Simulation data formats

All caches use NumPy `.npz` files. Load with `numpy.load` and keep `allow_pickle=False` for numeric data.

### Larval snapshots

`outputs/trajectories/snapshot_XXXXXX.npz`

| Key | Expected shape | Meaning |
|---|---|---|
| `positions` | (N,3) | World positions in metres |
| `directions` | (N,3) | Biological swimming direction |
| `velocities` | (N,3) | Velocity in m/s |
| `states` | (N,) | Behaviour codes |
| `time` | scalar | Simulation time in seconds |

`population_metadata.npz` contains `ids`, `sizes`, `nominal_speeds`, `animation_offsets`, `animation_speeds`. Sizes are multipliers; verify the units of nominal speeds against the implementation. Row identity must remain consistent across snapshots. `render_indices.npy` selects the rows represented in the Blender scene.

### Environmental snapshots

`outputs/particles/particles_XXXXXX.npz` contains `time` and, for each enabled category (`bubbles`, `microalgae`, `food`, `debris`), keys `<category>_ids`, `<category>_positions`, `<category>_diameters`. Positions and diameters are in metres. Bubble populations vary in size; IDs are category-local.

```python
import numpy as np
with np.load('outputs/trajectories/snapshot_000000.npz') as data:
    print(data.files)
    print(data['positions'].shape, float(data['time']))
```

Larval playback interpolates positions and directions. Environmental playback uses nearest snapshots, so fast bubbles may appear to jump. Neither method substitutes for fine-resolution trajectories when simulating motion blur or precise wall interactions.

## Machine learning dataset roadmap

Automatic dataset generation is not yet implemented. The intended pipeline will load exact snapshots, update geometry, render camera images and export labels together with physical and optical metadata.

Proposed output structure:

```text
outputs/datasets/<experiment_id>/
├── images/{train,val,test}/
├── labels/{train,val,test}/
├── masks/{train,val,test}/
├── metadata.jsonl
├── splits.json
└── manifest.json
```

Each image should record simulation run, timestamp, seed, species/stage, camera calibration, chamber volume, illumination, aeration, true occupancy, visible count and per-instance IDs. Export bounding boxes, instance masks and centre points as appropriate. Distinguish geometric projection from actual optical visibility, especially for transparent and occluded organisms. Annotation passes require explicit validation; ordinary RGB rendering does not automatically provide reliable instance masks.

Suggested dataset categories: background (0), shrimp larva (1), bubble (2), algae (3), food (4), debris (5). Extend for live feed and shed exoskeletons. Map these explicitly to the internal simulation codes and the selected ML framework's class indexing.

Start with approximately 500 synthetic images to validate the pipeline. Larger planning targets are 20,000 synthetic training, 4,000 validation and 4,000 test images, plus 2,000 real training, 500 real validation and 1,000 independent real test images. These are not established sample-size requirements.

Randomize density, morphology, orientation, turbidity, aeration, feeding, optical settings, focus, noise and window fouling. Split by simulation run and real tank/batch/session, never by randomly distributing adjacent frames across splits. Preserve a locked independent real test set.

Compare object detection (e.g. YOLO or RT-DETR), instance segmentation and point/density counting. Use synthetic pretraining and real fine-tuning, comparing against real-only and synthetic-only baselines. Evaluate count MAE/RMSE, signed bias, precision/recall, latency and final population estimation error. Report results by stage, density and optical difficulty.

## Larval development roadmap

The current asset represents Protozoea III only. Growth cannot be simulated merely by scaling this mesh: morphology, appendages, locomotion and optical appearance change across stages.

| Stage | Illustrative body length | Projected length at 3840 px / 200 mm FOV |
|---|---:|---:|
| Nauplius | 0.4 mm | 7.7 px |
| Protozoea III | 2.5 mm | 48 px |
| Mysis | 4 mm | 76.8 px |
| Postlarva | 10 mm | 192 px |

These are illustrative lengths and ideal side-on projections, not species-specific calibration. Develop representative stage assets, stage-specific behaviour and size distributions, then refine substages using biological references. Start with independent stage scenarios instead of simulating weeks of development at 60 Hz.

Investigate interchangeable chambers (25 mL, 200 mL, 1 L), multiple cameras or variable magnification. Smaller fields improve spatial resolution but reduce sampling volume and may increase statistical uncertainty. Compare universal and stage-specific detectors.

## Aeration roadmap

The current single diffuser and 150 bubbles/s are development defaults, not realistic calibrated hatchery aeration. The planned replacement uses distributed outlets, measured airflow, calibrated bubble diameter distributions, plume dispersion and surface disturbance.

For monodisperse spherical bubbles, `emission_rate = airflow / (π d³/6)` in consistent units. For a number-weighted diameter distribution, use expected bubble volume, not the cube of mean diameter. An illustrative 5 L/min airflow with 1.5 mm bubbles corresponds to roughly 47,000 bubbles/s at the specified gas volume conditions. This is not a husbandry recommendation.

Use explicit bubbles near the observation chamber and a validated reduced-order representation elsewhere. Do not arbitrarily enlarge bubbles or reduce their local density in scientific images. Improve surface ripples, bubble deformation, live feed and irregular debris. Couple aeration changes to the water velocity model rather than treating them solely as cosmetic changes.

## Testing and validation

Run numerical tests using the virtual environment:

```bash
python -m pytest tests/test_movement.py tests/test_currents.py tests/test_particles.py tests/test_chamber.py -v
```

Run Blender-dependent tests using Blender's Python:

```bash
"$BLENDER" --background --python-exit-code 1 --python tests/test_population_rendering.py
"$BLENDER" --background --python-exit-code 1 --python tests/test_optics.py
```

Run `tests/test_animation.py` using the runner specified in that file; inspect imports to determine whether it requires Blender. Do not assume ordinary pytest can import `bpy`.

### Acceptance criteria

- Numerical positions are finite, IDs are unique and stable, and timestamps increase.
- Larvae remain within tank boundaries and cannot tunnel through chamber walls.
- Agents can enter and exit open ends; no initial states intersect solid walls.
- Bubble births and surface removals are consistent with configured rates.
- Larval asset dimensions are millimetre-scale; pose indices select correct meshes.
- Rendered population corresponds to selected numerical IDs.
- Full-population exact chamber occupancy agrees with independent geometry checks.
- Optical scene builds successfully and the camera resolves actual occupants.
- Calibration renders verify attenuation and exposure rather than relying on shader settings alone.

Unit tests verify software properties, not biological or optical realism. Long-run, corner-contact, flow, rendering and real-world tests remain necessary.

## Troubleshooting

### `ModuleNotFoundError: No module named 'src'`

When running inside Blender, use the saved `.blend` path to locate the project root as described above. Check that `ROOT / 'src'` exists and that the correct external script is open.

### `ImportError: cannot import name 'create_frontlights'`

Ensure `src/environment/lighting.py` contains top-level definitions for `point_towards`, `create_area_light`, `create_backlight`, `create_frontlights`, and `create_darkfield_lights`.

```bash
grep '^def ' src/environment/lighting.py
```

Save the file and rerun the optical builder.

### `KeyError: 'optics'`

Ensure the `optics` section exists at the top level of `configs/simulation.json`, with `illumination`, `water_optics`, `background` and `rendering` subsections. If the previously supplied `update_optics_config.py` helper exists, run it to merge missing defaults while preserving existing settings. Otherwise restore the complete optics configuration from the component guide.

### Script runs but nothing moves

Run `play_population.py`, return to Layout and press Spacebar in the viewport. Verify the timeline advances. Launch Blender from a terminal to see Python print output and exceptions.

### Bubbles visible but larvae missing

In Blender's Python Console (Shift+F4):

```python
obj = bpy.data.objects.get('LarvalPopulation')
print(obj)
print(len(obj.data.vertices) if obj else 0)
print(list(obj.modifiers.keys()) if obj else [])
bank = bpy.data.collections.get('ZoeaPoseBank')
print(len(bank.objects) if bank else 0)
```

Check object and modifier viewport visibility, pose-bank reference, water occlusion and physical scale. Temporarily hide environmental objects and zoom to an individual. Do not manually link all source poses into the scene. Verify movement independently by comparing vertex coordinates at different frames.

### No larvae inside camera image

Check exact occupancy using `inspect_chamber.py`, then confirm full-population rendering, focus, framing, clipping and optical contrast. Empty samples can be legitimate. Do not discard them from datasets.

### Bubbles jump or playback is slow

The current one-second particle cache is too coarse for smooth bubble motion. A higher-frequency bubble-only cache is planned. Reduce preview population and use Solid mode for development; never reduce final scientific density silently.

### Image is white, dark or cloudy

Check panel emission, exposure, water scattering and active camera. Verify the neutral absorption shader uses the corrected black absorption colour and white scattering colour. Restore physical water geometry after diagnostic hiding. Calibration is still required.

## Performance and reproducibility

Use instancing rather than realizing every mesh. Start with 100–1000 larvae for viewport debugging, then scale progressively. Preserve the full numerical population for scientific analysis. Camera-aware spatial rendering is planned and must preserve all optically relevant objects.

Archive configuration, code revision, random seeds, Blender/Python versions, asset versions and output manifests for each experiment. Keep numerical runs and image splits independent. Avoid mixing old and new caches. Save raw linear EXR images for optical calibration when appropriate and separate them from display-transformed ML inputs.

Recommended generated-file exclusions for version control (adapt to repository policy): `.venv/`, `__pycache__/`, `.pytest_cache/`, `outputs/`, and Blender backup files (`*.blend1`). Do not ignore essential source assets without providing a reproducible asset distribution mechanism.

## Scientific limitations

- Analytical water circulation is not validated CFD and does not yet enforce obstacle-aware flow around the chamber.
- Collision handling uses expanded rectangular boxes and simplified stopping/reflection; contact and residence-time artefacts are possible.
- Larval behaviour, sizes and animation frequencies are provisional and not fully species/stage calibrated.
- Current bubble population and suspended particle proxies do not reproduce measured hatchery concentrations.
- RGB water and acrylic shaders are approximations; nested dielectric interfaces and attenuation require calibration.
- Camera housing, effective observation volume, sensor response and NIR imaging are not yet implemented.
- Mounting support and optical panels are not fully represented in collision or hydrodynamic models.
- Preview subsampling and interpolation are visualization conveniences, not scientific ground truth.
- No trained detector, independent real test set or validated population estimator is currently established by the guide.

## Development roadmap

| Component | Deliverable |
|---|---|
| 9B | Distributed airflow-based aeration and realistic environmental dynamics |
| 11B | Pulsed NIR optical approximation and calibration plan |
| 12 | Permanent camera, sealed optical path, FOV and depth-of-field calibration |
| 13 | Automated exact-time snapshot acquisition |
| 14 | Dataset generation and validated annotations |
| 15 | Multi-stage anatomical and behavioural asset library |
| 16 | ML detection, segmentation and counting baselines |
| 17 | Real data acquisition and sim-to-real adaptation |
| 18 | Statistical population estimation and uncertainty |
| 19 | Chamber geometry, placement and sampling strategy optimization |
| 20 | Physical prototype and independent scientific validation |

Priority inputs from the target hatchery: species and stages, actual tank dimensions, stocking density, airflow and diffuser layout, underwater videos, microscope images, water optical measurements and reference manual counts.

## Contributing

Keep numerical simulation independent of Blender wherever possible. Use shared configuration and geometry definitions, SI units, deterministic seeds, explicit input validation and tests. Document changes to data formats and rebuild dependencies. Clearly distinguish measured parameters, assumptions and illustrative defaults. Never claim physical realism based solely on visual appearance.

When reporting a bug, include the command, complete traceback, Blender/Python versions, relevant configuration, scene name and reproduction steps. For visual issues include a screenshot and numerical occupancy where applicable.

### License and attribution

Consult the repository's actual license and maintainer guidance before redistribution or commercial use. No license, author list, external asset permissions or citation metadata have been inferred here. Add these once confirmed by the project owner.
