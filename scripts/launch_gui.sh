#!/usr/bin/env bash
# Start Blender with the MariSense add-on loaded from this repository.
#   scripts/launch_gui.sh            (BLENDER=/path/to/blender to override)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-blender}"
exec "$BLENDER" --python "$REPO/scripts/dev_start.py" "$@"
