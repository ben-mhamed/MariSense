#!/usr/bin/env bash
# Headless sequence render.
#   scripts/render_batch.sh RUN [--out DIR] [--seconds S] [--max-frames N] [--no-probe] [--no-cameras]
#                           [--show_labels] [--overlay-every N] [--labels-only]
# RUN = preset name (configs/runs) or path to a run YAML.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-blender}"
RUN="${1:?usage: render_batch.sh RUN [options]}"; shift
exec "$BLENDER" -b --factory-startup -P "$REPO/jobs/render_job.py" -- --run "$RUN" "$@"
