#!/usr/bin/env bash
# Permanent install: symlink the add-on into Blender's user add-on folder, then enable
# "MariSense larva simulator" in Edit > Preferences > Add-ons.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
BLENDER="${BLENDER:-blender}"
DIR="$("$BLENDER" -b --factory-startup --python-expr \
  "import bpy; print('ADDONS=' + bpy.utils.user_resource('SCRIPTS', path='addons', create=True))" 2>/dev/null \
  | sed -n 's/^ADDONS=//p' | head -n1)"
if [ -z "$DIR" ]; then echo "could not locate Blender's add-on folder" >&2; exit 1; fi
ln -sfn "$REPO/marisense_sim" "$DIR/marisense_sim"
echo "linked $DIR/marisense_sim -> $REPO/marisense_sim"
