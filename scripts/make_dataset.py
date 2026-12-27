#!/usr/bin/env python3
"""Write the run files of a training set and the script that renders them.

    python3 scripts/make_dataset.py [--train 85] [--val 15] [--seed 2026]

-> configs/dataset/<name>.yaml   one short run each: species, age, density, tank, food, optics
-> scripts/render_dataset.sh     one render command per run
Each run gives about 50 probe images, one per second, so nearly every image shows new larvae.
"""
import argparse
import math
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SPECIES = [("sea_bream", 0.38), ("sea_bass", 0.28), ("meagre", 0.22), ("nylon_phantom", 0.12)]
# litres, probe mount, measuring cycle
AQUARIUM = "{positions: [[-0.15, 0.0], [0.0, 0.0], [0.15, 0.0]], head_yaw_offset_deg: 0}"
SHORT = "{passes_per_position: 6, pause_depth_frac: 0.0, swing_time_s: 3.0}"
TANKS = {
    "cylindroconical_3m3": (2800, None, None),
    "cylindrical_1m3": (1020, "{arm_length: 0.30}", None),
    "raceway_rect": (800, "{rim_angle_deg: 90, arm_length: 0.30, arm_angles_deg: [-50, 0, 50]}", None),
    "mvp_aquarium": (95, AQUARIUM, SHORT),
}
RIGS = [("diapason_probe", 0.40), ("diapason_soft", 0.20), ("diapason_sharp", 0.15), ("diapason_dirty", 0.25)]
MAX_LARVAE = 200_000        # keeps the simulation fast


def pick(rng, table):
    return rng.choices([t[0] for t in table], [t[1] for t in table])[0]


def make_run(split, k, species, rng):
    phantom = species == "nylon_phantom"
    density = round(math.exp(rng.uniform(math.log(10), math.log(200))))
    tank = "mvp_aquarium" if phantom else rng.choice([t for t in TANKS if density * TANKS[t][0] <= MAX_LARVAE])
    d0 = 0 if phantom else round(2 + 26 * rng.random() ** 1.4)      # more young larvae: they are harder
    d1 = 0 if phantom else d0 + rng.randint(1, 4)
    rig = pick(rng, RIGS)
    if phantom:
        rot, art = rng.choice([0, 0, 5]), rng.choice([0, 0, 0.5])
    else:                                                           # rotifers first, then Artemia
        rot = round(rng.uniform(3, 20) if d0 < 18 else rng.uniform(0, 4), 1)
        art = round(rng.uniform(0.3, 2.0), 2) if d0 >= 14 else 0
    debris, bubble = round(rng.uniform(0.05, 1.0), 2), round(math.exp(rng.uniform(math.log(0.01), math.log(0.2))), 3)
    name = f"{split}_{k:03d}"
    what = "phantoms" if phantom else f"{species} {d0}-{d1} DPH"
    note = f"{what}, {density}/L, {tank}, {rig}, rotifer {rot}/mL, artemia {art}/mL"
    _, mount, protocol = TANKS[tank]
    lines = [f"# {note}", f"name: {name}", f"seed: {rng.randint(1000, 999_999)}", f"tank: {tank}", f"rigs: [{rig}]",
             "cohorts:", f"  - {{species: {species}, dph: [{d0}, {d1}], density_per_l: {density}}}",
             f"dead_fraction: {0 if phantom else round(rng.uniform(0, 0.05), 3)}",
             f"patchiness: {{sigma: {rng.uniform(0.2, 0.8):.2f}, length_m: {rng.uniform(0.10, 0.30):.2f}}}",
             f"particles: {{rotifer_per_ml: {rot}, artemia_per_ml: {art}, debris_per_ml: {debris}, bubble_per_ml: {bubble}}}"]
    if mount:
        lines.append(f"mount: {mount}")
    if protocol:
        lines.append(f"protocol: {protocol}")
    lines.append(f"render: {{output: output/{split}, duration_s: 60, probe_every: 20}}")
    return name, note, "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=85)
    ap.add_argument("--val", type=int, default=15)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    folder = REPO / "configs" / "dataset"
    folder.mkdir(exist_ok=True)
    for old in [*folder.glob("train_*.yaml"), *folder.glob("val_*.yaml")]:
        old.unlink()
    out = ["#!/bin/bash",
           "# Training set (written by scripts/make_dataset.py). Run:  bash scripts/render_dataset.sh",
           "# Stopped? Run it again: finished runs are skipped.",
           'cd "$(dirname "$0")/.." || exit 1', "trap 'exit 1' INT TERM", ""]
    for split, n in (("train", a.train), ("val", a.val)):
        counts = [int(n * w) for _, w in SPECIES]                   # exact species shares in both splits
        counts[0] += n - sum(counts)
        order = [s for (s, _), c in zip(SPECIES, counts) for _ in range(c)]
        rng.shuffle(order)
        for k, species in enumerate(order, 1):
            name, note, text = make_run(split, k, species, rng)
            (folder / f"{name}.yaml").write_text(text)
            out += [f"# {note}", f"[ -f output/{split}/{name}/run.json ] || "
                                 f"scripts/render_batch.sh configs/dataset/{name}.yaml --show_labels"]
        out.append("")
    sh = REPO / "scripts" / "render_dataset.sh"
    sh.write_text("\n".join(out))
    sh.chmod(0o755)
    print(f"{a.train + a.val} runs -> {folder}, {sh}")


if __name__ == "__main__":
    main()
