#!/usr/bin/env bash
# Core tests (Blender's Python, no UI) + Blender tests (background Blender).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-blender}"
PY="$("$BLENDER" -b --factory-startup --python-expr "import sys; print('PYEXE=' + sys.executable)" 2>/dev/null \
      | sed -n 's/^PYEXE=//p' | head -n1)"
cd "$REPO"
PYTHONPATH="$REPO:$REPO/vendor" "$PY" -m unittest tests.test_core -v
"$BLENDER" -b --factory-startup -P tests/test_blender.py
