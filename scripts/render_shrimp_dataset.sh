#!/bin/bash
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
train/train_001
train/train_002
train/train_003
train/train_004
train/train_005
train/train_006
train/train_007
train/train_008
train/train_009
train/train_010
train/train_011
train/train_012
train/train_013
train/train_014
train/train_015
train/train_016
train/train_017
train/train_018
train/train_019
train/train_020
train/train_021
train/train_022
train/train_023
train/train_024
train/train_025
train/train_026
train/train_027
train/train_028
train/train_029
train/train_030
train/train_031
train/train_032
train/train_033
train/train_034
train/train_035
train/train_036
train/train_037
train/train_038
train/train_039
train/train_040
train/train_041
train/train_042
train/train_043
train/train_044
train/train_045
train/train_046
train/train_047
train/train_048
train/train_049
train/train_050
train/train_051
train/train_052
train/train_053
train/train_054
train/train_055
train/train_056
train/train_057
train/train_058
train/train_059
train/train_060
train/train_061
train/train_062
train/train_063
train/train_064
train/train_065
train/train_066
train/train_067
train/train_068
train/train_069
train/train_070
train/train_071
train/train_072
train/train_073
train/train_074
train/train_075
train/train_076
train/train_077
train/train_078
train/train_079
train/train_080
train/train_081
train/train_082
train/train_083
train/train_084
train/train_085
train/train_086
train/train_087
train/train_088
train/train_089
train/train_090
train/train_091
train/train_092
train/train_093
train/train_094
train/train_095
train/train_096
train/train_097
train/train_098
train/train_099
train/train_100
val/val_001
val/val_002
val/val_003
val/val_004
val/val_005
val/val_006
val/val_007
val/val_008
val/val_009
val/val_010
val/val_011
val/val_012
val/val_013
val/val_014
val/val_015
val/val_016
val/val_017
val/val_018
val/val_019
val/val_020
RUNS
