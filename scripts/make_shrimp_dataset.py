#!/usr/bin/env python3
"""Write the run files of the shrimp training set and the script that renders them.

    python3 scripts/make_shrimp_dataset.py [--train 100] [--val 20] [--images 10] [--seed 2026]

-> configs/dataset_shrimp/<name>.yaml     one short run each: density, optics, food, debris, bubbles
-> scripts/render_shrimp_dataset.sh       renders all runs
Same folders and image size as the fish set. The images of a run are parts of the chamber image, at random
places that do not overlap, so no larva is in two images.
"""
import argparse
import math
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RIGS = [("shrimp_chamber", 0.40), ("shrimp_chamber_soft", 0.20), ("shrimp_chamber_sharp", 0.15),
        ("shrimp_chamber_dirty", 0.25)]
DENSITY = (80, 200)         # larvae per litre, log-uniform: about 3 to 8 larvae per image


SCRIPT = r"""#!/bin/bash
# Shrimp training set: output/train and output/val (written by scripts/make_shrimp_dataset.py).
#   bash scripts/render_shrimp_dataset.sh       two runs at a time (about 4 GB of memory each)
#   JOBS=1 bash scripts/render_shrimp_dataset.sh
# Stopped? Run it again: finished runs are skipped.
cd "$(dirname "$0")/.." || exit 1
render() {
    out="output/$1"
    [ -f "$out/run.json" ] && exit 0
    if [ "$(df --output=avail -BG . | tail -1 | tr -dc 0-9)" -lt 10 ]; then
        echo "stopped: less than 10 GB of free disk"; exit 255          # 255: xargs starts no more runs
    fi
    mkdir -p "$out"
    log="$out/render.log"
    if scripts/render_batch.sh "configs/dataset_shrimp/${1#*/}.yaml" --show_labels > "$log" 2>&1 \
            && [ -f "$out/run.json" ]; then
        rm "$log"
        echo "$(date +%T) done $1"
    else
        echo "$(date +%T) FAILED $1, see $log"
    fi
}
export -f render
xargs -P "${JOBS:-2}" -I{} bash -c 'render {}' <<'RUNS'
@RUNS@
RUNS
"""


def make_run(split, k, images, rng):
    density = round(math.exp(rng.uniform(*map(math.log, DENSITY))))
    rig = rng.choices([r for r, _ in RIGS], [w for _, w in RIGS])[0]
    rot, debris = round(rng.uniform(0, 5), 1), round(rng.uniform(0.05, 1.0), 2)
    bubble = round(math.exp(rng.uniform(math.log(0.005), math.log(0.1))), 3)
    name = f"{split}_{k:03d}"
    note, seed = f"{density}/L, {rig}, rotifer {rot}/mL", rng.randint(1000, 999_999)
    return name, seed, "\n".join([
        f"# {note}", f"name: {name}", f"seed: {seed}", "tank: shrimp_3m", f"rigs: [{rig}]",
        "cohorts:", f"  - {{species: shrimp, dph: [5, 5], density_per_l: {density}}}",
        f"dead_fraction: {round(rng.uniform(0, 0.05), 3)}",
        f"patchiness: {{sigma: {rng.uniform(0.2, 0.8):.2f}, length_m: {rng.uniform(0.10, 0.30):.2f}}}",
        f"particles: {{rotifer_per_ml: {rot}, artemia_per_ml: 0, debris_per_ml: {debris}, bubble_per_ml: {bubble}}}",
        "sim: {dt: 0.01, warmup_s: 20}",
        f"render: {{output: output/{split}, duration_s: 1, probe_every: 30, tile: [1456, 728], tile_count: {images}}}",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=100, help="training runs")
    ap.add_argument("--val", type=int, default=20, help="validation runs")
    ap.add_argument("--images", type=int, default=10, help="images per run (at most 18)")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    if not 1 <= a.images <= 18:
        ap.error("--images must be 1 to 18")
    rng = random.Random(a.seed)
    folder = REPO / "configs" / "dataset_shrimp"
    folder.mkdir(exist_ok=True)
    for old in [*folder.glob("*train_*.yaml"), *folder.glob("*val_*.yaml")]:
        old.unlink()
    seeds, runs = set(), []
    for split, n in (("train", a.train), ("val", a.val)):
        for k in range(1, n + 1):
            name, seed, text = make_run(split, k, a.images, rng)
            assert seed not in seeds, "two runs with the same seed: choose another --seed"
            seeds.add(seed)
            (folder / f"{name}.yaml").write_text(text)
            runs.append(f"{split}/{name}")
    sh = REPO / "scripts" / "render_shrimp_dataset.sh"
    sh.write_text(SCRIPT.replace("@RUNS@", "\n".join(runs)))
    sh.chmod(0o755)
    print(f"{a.train + a.val} runs x {a.images} images -> {folder}, {sh}")


if __name__ == "__main__":
    main()
