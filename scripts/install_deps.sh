#!/usr/bin/env bash
# Install NVIDIA Warp + PyYAML into ./vendor for Blender's bundled Python.
# Blender's own NumPy is kept (no numpy copy in vendor/).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-blender}"
PY="$("$BLENDER" -b --factory-startup --python-expr "import sys; print('PYEXE=' + sys.executable)" 2>/dev/null \
      | sed -n 's/^PYEXE=//p' | head -n1)"
if [ -z "$PY" ]; then echo "could not locate Blender's Python" >&2; exit 1; fi
echo "Blender Python: $PY"
"$PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
"$PY" -m pip install --upgrade --no-deps --target "$REPO/vendor" warp-lang pyyaml
"$PY" -c "import sys; sys.path.append('$REPO/vendor'); import warp, yaml, numpy; warp.init(); print('warp', warp.__version__, '| numpy', numpy.__version__)"
