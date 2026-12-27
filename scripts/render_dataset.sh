#!/bin/bash
# Training set (written by scripts/make_dataset.py). Run:  bash scripts/render_dataset.sh
# Stopped? Run it again: finished runs are skipped.
cd "$(dirname "$0")/.." || exit 1
trap 'exit 1' INT TERM

# sea_bream 25-28 DPH, 75/L, mvp_aquarium, diapason_soft, rotifer 2.7/mL, artemia 0.82/mL
[ -f output/train/train_001/run.json ] || scripts/render_batch.sh configs/dataset/train_001.yaml --show_labels
# sea_bass 2-6 DPH, 121/L, cylindrical_1m3, diapason_dirty, rotifer 18.8/mL, artemia 0/mL
[ -f output/train/train_002/run.json ] || scripts/render_batch.sh configs/dataset/train_002.yaml --show_labels
# meagre 17-18 DPH, 113/L, mvp_aquarium, diapason_dirty, rotifer 8.4/mL, artemia 1.86/mL
[ -f output/train/train_003/run.json ] || scripts/render_batch.sh configs/dataset/train_003.yaml --show_labels
# sea_bream 22-26 DPH, 17/L, mvp_aquarium, diapason_dirty, rotifer 2.6/mL, artemia 1.84/mL
[ -f output/train/train_004/run.json ] || scripts/render_batch.sh configs/dataset/train_004.yaml --show_labels
# sea_bream 15-17 DPH, 10/L, cylindroconical_3m3, diapason_probe, rotifer 13.6/mL, artemia 1.58/mL
[ -f output/train/train_005/run.json ] || scripts/render_batch.sh configs/dataset/train_005.yaml --show_labels
# meagre 17-19 DPH, 56/L, mvp_aquarium, diapason_soft, rotifer 11.0/mL, artemia 0.52/mL
[ -f output/train/train_006/run.json ] || scripts/render_batch.sh configs/dataset/train_006.yaml --show_labels
# sea_bream 7-11 DPH, 105/L, mvp_aquarium, diapason_probe, rotifer 5.5/mL, artemia 0/mL
[ -f output/train/train_007/run.json ] || scripts/render_batch.sh configs/dataset/train_007.yaml --show_labels
# sea_bream 2-6 DPH, 69/L, cylindroconical_3m3, diapason_probe, rotifer 8.2/mL, artemia 0/mL
[ -f output/train/train_008/run.json ] || scripts/render_batch.sh configs/dataset/train_008.yaml --show_labels
# sea_bass 10-13 DPH, 59/L, cylindrical_1m3, diapason_soft, rotifer 7.0/mL, artemia 0/mL
[ -f output/train/train_009/run.json ] || scripts/render_batch.sh configs/dataset/train_009.yaml --show_labels
# meagre 11-13 DPH, 51/L, cylindroconical_3m3, diapason_soft, rotifer 14.5/mL, artemia 0/mL
[ -f output/train/train_010/run.json ] || scripts/render_batch.sh configs/dataset/train_010.yaml --show_labels
# sea_bream 9-13 DPH, 16/L, cylindrical_1m3, diapason_soft, rotifer 17.8/mL, artemia 0/mL
[ -f output/train/train_011/run.json ] || scripts/render_batch.sh configs/dataset/train_011.yaml --show_labels
# sea_bream 4-8 DPH, 35/L, mvp_aquarium, diapason_soft, rotifer 12.0/mL, artemia 0/mL
[ -f output/train/train_012/run.json ] || scripts/render_batch.sh configs/dataset/train_012.yaml --show_labels
# meagre 8-10 DPH, 139/L, mvp_aquarium, diapason_dirty, rotifer 9.0/mL, artemia 0/mL
[ -f output/train/train_013/run.json ] || scripts/render_batch.sh configs/dataset/train_013.yaml --show_labels
# sea_bass 14-17 DPH, 23/L, cylindrical_1m3, diapason_sharp, rotifer 5.3/mL, artemia 1.63/mL
[ -f output/train/train_014/run.json ] || scripts/render_batch.sh configs/dataset/train_014.yaml --show_labels
# sea_bass 12-15 DPH, 17/L, cylindroconical_3m3, diapason_soft, rotifer 4.1/mL, artemia 0/mL
[ -f output/train/train_015/run.json ] || scripts/render_batch.sh configs/dataset/train_015.yaml --show_labels
# meagre 27-28 DPH, 102/L, raceway_rect, diapason_probe, rotifer 0.1/mL, artemia 0.51/mL
[ -f output/train/train_016/run.json ] || scripts/render_batch.sh configs/dataset/train_016.yaml --show_labels
# sea_bass 25-28 DPH, 65/L, cylindroconical_3m3, diapason_sharp, rotifer 2.4/mL, artemia 1.02/mL
[ -f output/train/train_017/run.json ] || scripts/render_batch.sh configs/dataset/train_017.yaml --show_labels
# sea_bass 2-6 DPH, 32/L, raceway_rect, diapason_dirty, rotifer 7.8/mL, artemia 0/mL
[ -f output/train/train_018/run.json ] || scripts/render_batch.sh configs/dataset/train_018.yaml --show_labels
# meagre 13-16 DPH, 26/L, cylindroconical_3m3, diapason_probe, rotifer 4.0/mL, artemia 0/mL
[ -f output/train/train_019/run.json ] || scripts/render_batch.sh configs/dataset/train_019.yaml --show_labels
# phantoms, 70/L, mvp_aquarium, diapason_sharp, rotifer 0/mL, artemia 0/mL
[ -f output/train/train_020/run.json ] || scripts/render_batch.sh configs/dataset/train_020.yaml --show_labels
# sea_bream 4-5 DPH, 73/L, cylindrical_1m3, diapason_sharp, rotifer 18.9/mL, artemia 0/mL
[ -f output/train/train_021/run.json ] || scripts/render_batch.sh configs/dataset/train_021.yaml --show_labels
# phantoms, 51/L, mvp_aquarium, diapason_soft, rotifer 0/mL, artemia 0/mL
[ -f output/train/train_022/run.json ] || scripts/render_batch.sh configs/dataset/train_022.yaml --show_labels
# meagre 22-25 DPH, 134/L, mvp_aquarium, diapason_sharp, rotifer 3.0/mL, artemia 0.84/mL
[ -f output/train/train_023/run.json ] || scripts/render_batch.sh configs/dataset/train_023.yaml --show_labels
# phantoms, 132/L, mvp_aquarium, diapason_dirty, rotifer 0/mL, artemia 0.5/mL
[ -f output/train/train_024/run.json ] || scripts/render_batch.sh configs/dataset/train_024.yaml --show_labels
# sea_bass 8-12 DPH, 132/L, raceway_rect, diapason_soft, rotifer 11.1/mL, artemia 0/mL
[ -f output/train/train_025/run.json ] || scripts/render_batch.sh configs/dataset/train_025.yaml --show_labels
# sea_bass 21-25 DPH, 10/L, raceway_rect, diapason_dirty, rotifer 2.6/mL, artemia 0.44/mL
[ -f output/train/train_026/run.json ] || scripts/render_batch.sh configs/dataset/train_026.yaml --show_labels
# sea_bass 14-18 DPH, 49/L, raceway_rect, diapason_probe, rotifer 19.4/mL, artemia 1.18/mL
[ -f output/train/train_027/run.json ] || scripts/render_batch.sh configs/dataset/train_027.yaml --show_labels
# meagre 2-4 DPH, 52/L, raceway_rect, diapason_probe, rotifer 8.0/mL, artemia 0/mL
[ -f output/train/train_028/run.json ] || scripts/render_batch.sh configs/dataset/train_028.yaml --show_labels
# meagre 26-29 DPH, 61/L, mvp_aquarium, diapason_dirty, rotifer 3.6/mL, artemia 1.96/mL
[ -f output/train/train_029/run.json ] || scripts/render_batch.sh configs/dataset/train_029.yaml --show_labels
# sea_bream 12-13 DPH, 11/L, cylindroconical_3m3, diapason_dirty, rotifer 4.1/mL, artemia 0/mL
[ -f output/train/train_030/run.json ] || scripts/render_batch.sh configs/dataset/train_030.yaml --show_labels
# sea_bass 9-12 DPH, 43/L, cylindroconical_3m3, diapason_sharp, rotifer 8.9/mL, artemia 0/mL
[ -f output/train/train_031/run.json ] || scripts/render_batch.sh configs/dataset/train_031.yaml --show_labels
# sea_bream 3-4 DPH, 156/L, raceway_rect, diapason_dirty, rotifer 16.2/mL, artemia 0/mL
[ -f output/train/train_032/run.json ] || scripts/render_batch.sh configs/dataset/train_032.yaml --show_labels
# meagre 16-20 DPH, 151/L, mvp_aquarium, diapason_soft, rotifer 6.0/mL, artemia 1.67/mL
[ -f output/train/train_033/run.json ] || scripts/render_batch.sh configs/dataset/train_033.yaml --show_labels
# phantoms, 59/L, mvp_aquarium, diapason_probe, rotifer 0/mL, artemia 0.5/mL
[ -f output/train/train_034/run.json ] || scripts/render_batch.sh configs/dataset/train_034.yaml --show_labels
# sea_bream 6-9 DPH, 26/L, mvp_aquarium, diapason_probe, rotifer 19.5/mL, artemia 0/mL
[ -f output/train/train_035/run.json ] || scripts/render_batch.sh configs/dataset/train_035.yaml --show_labels
# sea_bass 17-20 DPH, 52/L, raceway_rect, diapason_probe, rotifer 16.0/mL, artemia 1.14/mL
[ -f output/train/train_036/run.json ] || scripts/render_batch.sh configs/dataset/train_036.yaml --show_labels
# sea_bass 3-7 DPH, 29/L, raceway_rect, diapason_sharp, rotifer 3.2/mL, artemia 0/mL
[ -f output/train/train_037/run.json ] || scripts/render_batch.sh configs/dataset/train_037.yaml --show_labels
# sea_bream 8-9 DPH, 111/L, raceway_rect, diapason_dirty, rotifer 13.8/mL, artemia 0/mL
[ -f output/train/train_038/run.json ] || scripts/render_batch.sh configs/dataset/train_038.yaml --show_labels
# phantoms, 23/L, mvp_aquarium, diapason_sharp, rotifer 0/mL, artemia 0.5/mL
[ -f output/train/train_039/run.json ] || scripts/render_batch.sh configs/dataset/train_039.yaml --show_labels
# sea_bream 5-7 DPH, 184/L, raceway_rect, diapason_sharp, rotifer 4.4/mL, artemia 0/mL
[ -f output/train/train_040/run.json ] || scripts/render_batch.sh configs/dataset/train_040.yaml --show_labels
# meagre 13-15 DPH, 35/L, cylindrical_1m3, diapason_dirty, rotifer 18.5/mL, artemia 0/mL
[ -f output/train/train_041/run.json ] || scripts/render_batch.sh configs/dataset/train_041.yaml --show_labels
# sea_bream 2-6 DPH, 27/L, raceway_rect, diapason_probe, rotifer 11.2/mL, artemia 0/mL
[ -f output/train/train_042/run.json ] || scripts/render_batch.sh configs/dataset/train_042.yaml --show_labels
# sea_bream 14-18 DPH, 33/L, cylindrical_1m3, diapason_dirty, rotifer 15.3/mL, artemia 1.4/mL
[ -f output/train/train_043/run.json ] || scripts/render_batch.sh configs/dataset/train_043.yaml --show_labels
# sea_bass 12-15 DPH, 46/L, raceway_rect, diapason_probe, rotifer 4.3/mL, artemia 0/mL
[ -f output/train/train_044/run.json ] || scripts/render_batch.sh configs/dataset/train_044.yaml --show_labels
# sea_bream 16-18 DPH, 48/L, mvp_aquarium, diapason_probe, rotifer 7.1/mL, artemia 1.03/mL
[ -f output/train/train_045/run.json ] || scripts/render_batch.sh configs/dataset/train_045.yaml --show_labels
# sea_bass 8-12 DPH, 43/L, raceway_rect, diapason_soft, rotifer 15.3/mL, artemia 0/mL
[ -f output/train/train_046/run.json ] || scripts/render_batch.sh configs/dataset/train_046.yaml --show_labels
# sea_bass 14-15 DPH, 115/L, mvp_aquarium, diapason_probe, rotifer 8.1/mL, artemia 1.69/mL
[ -f output/train/train_047/run.json ] || scripts/render_batch.sh configs/dataset/train_047.yaml --show_labels
# sea_bream 17-21 DPH, 12/L, cylindrical_1m3, diapason_sharp, rotifer 11.3/mL, artemia 1.23/mL
[ -f output/train/train_048/run.json ] || scripts/render_batch.sh configs/dataset/train_048.yaml --show_labels
# sea_bream 4-5 DPH, 34/L, raceway_rect, diapason_soft, rotifer 4.0/mL, artemia 0/mL
[ -f output/train/train_049/run.json ] || scripts/render_batch.sh configs/dataset/train_049.yaml --show_labels
# sea_bass 23-24 DPH, 16/L, cylindrical_1m3, diapason_soft, rotifer 1.7/mL, artemia 1.72/mL
[ -f output/train/train_050/run.json ] || scripts/render_batch.sh configs/dataset/train_050.yaml --show_labels
# sea_bream 11-14 DPH, 35/L, mvp_aquarium, diapason_sharp, rotifer 19.5/mL, artemia 0/mL
[ -f output/train/train_051/run.json ] || scripts/render_batch.sh configs/dataset/train_051.yaml --show_labels
# phantoms, 19/L, mvp_aquarium, diapason_probe, rotifer 0/mL, artemia 0/mL
[ -f output/train/train_052/run.json ] || scripts/render_batch.sh configs/dataset/train_052.yaml --show_labels
# sea_bream 2-4 DPH, 37/L, mvp_aquarium, diapason_sharp, rotifer 18.5/mL, artemia 0/mL
[ -f output/train/train_053/run.json ] || scripts/render_batch.sh configs/dataset/train_053.yaml --show_labels
# sea_bass 12-14 DPH, 23/L, raceway_rect, diapason_probe, rotifer 5.4/mL, artemia 0/mL
[ -f output/train/train_054/run.json ] || scripts/render_batch.sh configs/dataset/train_054.yaml --show_labels
# sea_bream 20-21 DPH, 74/L, raceway_rect, diapason_soft, rotifer 1.4/mL, artemia 1.7/mL
[ -f output/train/train_055/run.json ] || scripts/render_batch.sh configs/dataset/train_055.yaml --show_labels
# sea_bass 14-18 DPH, 11/L, mvp_aquarium, diapason_dirty, rotifer 16.6/mL, artemia 1.93/mL
[ -f output/train/train_056/run.json ] || scripts/render_batch.sh configs/dataset/train_056.yaml --show_labels
# phantoms, 13/L, mvp_aquarium, diapason_soft, rotifer 0/mL, artemia 0/mL
[ -f output/train/train_057/run.json ] || scripts/render_batch.sh configs/dataset/train_057.yaml --show_labels
# sea_bream 18-21 DPH, 90/L, raceway_rect, diapason_dirty, rotifer 1.0/mL, artemia 1.52/mL
[ -f output/train/train_058/run.json ] || scripts/render_batch.sh configs/dataset/train_058.yaml --show_labels
# sea_bream 10-11 DPH, 43/L, cylindrical_1m3, diapason_soft, rotifer 13.0/mL, artemia 0/mL
[ -f output/train/train_059/run.json ] || scripts/render_batch.sh configs/dataset/train_059.yaml --show_labels
# sea_bream 6-9 DPH, 105/L, raceway_rect, diapason_probe, rotifer 10.3/mL, artemia 0/mL
[ -f output/train/train_060/run.json ] || scripts/render_batch.sh configs/dataset/train_060.yaml --show_labels
# phantoms, 54/L, mvp_aquarium, diapason_dirty, rotifer 5/mL, artemia 0/mL
[ -f output/train/train_061/run.json ] || scripts/render_batch.sh configs/dataset/train_061.yaml --show_labels
# sea_bream 27-29 DPH, 194/L, raceway_rect, diapason_probe, rotifer 1.1/mL, artemia 1.66/mL
[ -f output/train/train_062/run.json ] || scripts/render_batch.sh configs/dataset/train_062.yaml --show_labels
# sea_bass 21-22 DPH, 83/L, mvp_aquarium, diapason_dirty, rotifer 2.2/mL, artemia 0.36/mL
[ -f output/train/train_063/run.json ] || scripts/render_batch.sh configs/dataset/train_063.yaml --show_labels
# phantoms, 11/L, mvp_aquarium, diapason_dirty, rotifer 0/mL, artemia 0.5/mL
[ -f output/train/train_064/run.json ] || scripts/render_batch.sh configs/dataset/train_064.yaml --show_labels
# sea_bream 7-8 DPH, 23/L, cylindroconical_3m3, diapason_soft, rotifer 7.4/mL, artemia 0/mL
[ -f output/train/train_065/run.json ] || scripts/render_batch.sh configs/dataset/train_065.yaml --show_labels
# meagre 13-15 DPH, 44/L, cylindroconical_3m3, diapason_soft, rotifer 10.9/mL, artemia 0/mL
[ -f output/train/train_066/run.json ] || scripts/render_batch.sh configs/dataset/train_066.yaml --show_labels
# sea_bream 14-17 DPH, 17/L, cylindrical_1m3, diapason_probe, rotifer 19.7/mL, artemia 1.41/mL
[ -f output/train/train_067/run.json ] || scripts/render_batch.sh configs/dataset/train_067.yaml --show_labels
# sea_bass 22-26 DPH, 133/L, cylindrical_1m3, diapason_dirty, rotifer 0.6/mL, artemia 1.66/mL
[ -f output/train/train_068/run.json ] || scripts/render_batch.sh configs/dataset/train_068.yaml --show_labels
# sea_bream 17-20 DPH, 44/L, mvp_aquarium, diapason_soft, rotifer 9.1/mL, artemia 1.56/mL
[ -f output/train/train_069/run.json ] || scripts/render_batch.sh configs/dataset/train_069.yaml --show_labels
# sea_bream 7-8 DPH, 59/L, cylindrical_1m3, diapason_dirty, rotifer 8.8/mL, artemia 0/mL
[ -f output/train/train_070/run.json ] || scripts/render_batch.sh configs/dataset/train_070.yaml --show_labels
# sea_bream 3-5 DPH, 16/L, mvp_aquarium, diapason_probe, rotifer 12.0/mL, artemia 0/mL
[ -f output/train/train_071/run.json ] || scripts/render_batch.sh configs/dataset/train_071.yaml --show_labels
# sea_bream 10-11 DPH, 67/L, cylindroconical_3m3, diapason_probe, rotifer 17.1/mL, artemia 0/mL
[ -f output/train/train_072/run.json ] || scripts/render_batch.sh configs/dataset/train_072.yaml --show_labels
# sea_bass 6-10 DPH, 167/L, raceway_rect, diapason_soft, rotifer 17.6/mL, artemia 0/mL
[ -f output/train/train_073/run.json ] || scripts/render_batch.sh configs/dataset/train_073.yaml --show_labels
# meagre 5-8 DPH, 85/L, raceway_rect, diapason_probe, rotifer 4.7/mL, artemia 0/mL
[ -f output/train/train_074/run.json ] || scripts/render_batch.sh configs/dataset/train_074.yaml --show_labels
# meagre 27-30 DPH, 154/L, mvp_aquarium, diapason_probe, rotifer 3.7/mL, artemia 0.71/mL
[ -f output/train/train_075/run.json ] || scripts/render_batch.sh configs/dataset/train_075.yaml --show_labels
# meagre 10-14 DPH, 74/L, cylindrical_1m3, diapason_sharp, rotifer 14.6/mL, artemia 0/mL
[ -f output/train/train_076/run.json ] || scripts/render_batch.sh configs/dataset/train_076.yaml --show_labels
# sea_bass 21-24 DPH, 35/L, raceway_rect, diapason_dirty, rotifer 1.4/mL, artemia 0.96/mL
[ -f output/train/train_077/run.json ] || scripts/render_batch.sh configs/dataset/train_077.yaml --show_labels
# meagre 14-18 DPH, 170/L, cylindrical_1m3, diapason_probe, rotifer 15.6/mL, artemia 1.78/mL
[ -f output/train/train_078/run.json ] || scripts/render_batch.sh configs/dataset/train_078.yaml --show_labels
# phantoms, 37/L, mvp_aquarium, diapason_probe, rotifer 0/mL, artemia 0.5/mL
[ -f output/train/train_079/run.json ] || scripts/render_batch.sh configs/dataset/train_079.yaml --show_labels
# sea_bream 10-13 DPH, 28/L, cylindroconical_3m3, diapason_probe, rotifer 3.1/mL, artemia 0/mL
[ -f output/train/train_080/run.json ] || scripts/render_batch.sh configs/dataset/train_080.yaml --show_labels
# sea_bream 24-28 DPH, 14/L, cylindrical_1m3, diapason_probe, rotifer 0.7/mL, artemia 0.45/mL
[ -f output/train/train_081/run.json ] || scripts/render_batch.sh configs/dataset/train_081.yaml --show_labels
# meagre 19-21 DPH, 108/L, raceway_rect, diapason_probe, rotifer 2.7/mL, artemia 1.02/mL
[ -f output/train/train_082/run.json ] || scripts/render_batch.sh configs/dataset/train_082.yaml --show_labels
# meagre 10-11 DPH, 12/L, cylindrical_1m3, diapason_probe, rotifer 12.3/mL, artemia 0/mL
[ -f output/train/train_083/run.json ] || scripts/render_batch.sh configs/dataset/train_083.yaml --show_labels
# sea_bass 20-24 DPH, 107/L, raceway_rect, diapason_dirty, rotifer 2.8/mL, artemia 0.92/mL
[ -f output/train/train_084/run.json ] || scripts/render_batch.sh configs/dataset/train_084.yaml --show_labels
# sea_bream 5-7 DPH, 36/L, raceway_rect, diapason_soft, rotifer 7.3/mL, artemia 0/mL
[ -f output/train/train_085/run.json ] || scripts/render_batch.sh configs/dataset/train_085.yaml --show_labels

# phantoms, 136/L, mvp_aquarium, diapason_probe, rotifer 0/mL, artemia 0.5/mL
[ -f output/val/val_001/run.json ] || scripts/render_batch.sh configs/dataset/val_001.yaml --show_labels
# sea_bream 16-20 DPH, 72/L, raceway_rect, diapason_sharp, rotifer 14.5/mL, artemia 1.96/mL
[ -f output/val/val_002/run.json ] || scripts/render_batch.sh configs/dataset/val_002.yaml --show_labels
# sea_bream 9-12 DPH, 29/L, raceway_rect, diapason_dirty, rotifer 16.3/mL, artemia 0/mL
[ -f output/val/val_003/run.json ] || scripts/render_batch.sh configs/dataset/val_003.yaml --show_labels
# sea_bass 3-6 DPH, 186/L, cylindrical_1m3, diapason_soft, rotifer 9.5/mL, artemia 0/mL
[ -f output/val/val_004/run.json ] || scripts/render_batch.sh configs/dataset/val_004.yaml --show_labels
# sea_bass 26-30 DPH, 17/L, raceway_rect, diapason_probe, rotifer 2.5/mL, artemia 1.18/mL
[ -f output/val/val_005/run.json ] || scripts/render_batch.sh configs/dataset/val_005.yaml --show_labels
# sea_bream 21-22 DPH, 12/L, cylindroconical_3m3, diapason_dirty, rotifer 3.5/mL, artemia 1.53/mL
[ -f output/val/val_006/run.json ] || scripts/render_batch.sh configs/dataset/val_006.yaml --show_labels
# sea_bream 13-17 DPH, 24/L, raceway_rect, diapason_probe, rotifer 3.9/mL, artemia 0/mL
[ -f output/val/val_007/run.json ] || scripts/render_batch.sh configs/dataset/val_007.yaml --show_labels
# sea_bream 27-31 DPH, 12/L, mvp_aquarium, diapason_dirty, rotifer 1.8/mL, artemia 1.38/mL
[ -f output/val/val_008/run.json ] || scripts/render_batch.sh configs/dataset/val_008.yaml --show_labels
# sea_bream 13-15 DPH, 179/L, raceway_rect, diapason_probe, rotifer 5.7/mL, artemia 0/mL
[ -f output/val/val_009/run.json ] || scripts/render_batch.sh configs/dataset/val_009.yaml --show_labels
# sea_bass 23-24 DPH, 32/L, cylindroconical_3m3, diapason_probe, rotifer 2.7/mL, artemia 0.77/mL
[ -f output/val/val_010/run.json ] || scripts/render_batch.sh configs/dataset/val_010.yaml --show_labels
# sea_bass 11-14 DPH, 12/L, cylindrical_1m3, diapason_dirty, rotifer 17.8/mL, artemia 0/mL
[ -f output/val/val_011/run.json ] || scripts/render_batch.sh configs/dataset/val_011.yaml --show_labels
# meagre 4-6 DPH, 41/L, cylindrical_1m3, diapason_dirty, rotifer 11.1/mL, artemia 0/mL
[ -f output/val/val_012/run.json ] || scripts/render_batch.sh configs/dataset/val_012.yaml --show_labels
# meagre 23-25 DPH, 12/L, raceway_rect, diapason_sharp, rotifer 1.9/mL, artemia 1.87/mL
[ -f output/val/val_013/run.json ] || scripts/render_batch.sh configs/dataset/val_013.yaml --show_labels
# meagre 3-7 DPH, 14/L, raceway_rect, diapason_probe, rotifer 8.4/mL, artemia 0/mL
[ -f output/val/val_014/run.json ] || scripts/render_batch.sh configs/dataset/val_014.yaml --show_labels
# sea_bream 24-26 DPH, 96/L, cylindrical_1m3, diapason_dirty, rotifer 0.0/mL, artemia 1.97/mL
[ -f output/val/val_015/run.json ] || scripts/render_batch.sh configs/dataset/val_015.yaml --show_labels
