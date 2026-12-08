#!/bin/bash
# Slice encodings (Fused-7 signed 7-bit, Fused-8 balanced 8-bit), slice choice,
# kernel shapes and ablations, host-device copies.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozstudy -t 55 bash script/run_study.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/study
mkdir -p $OUT
make -C src
bin/ozgemm check > $OUT/check.txt
tail -1 $OUT/check.txt
# Accuracy versus S at n = 4096: signed 7-bit (Levelwise), balanced 8-bit
# (Fused-8) and u8 slices (Fused-8, tune 64).
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices 3,4,5,6,7,8,9,10,11,12 --variant 2 > $OUT/acc_v2.csv
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices 3,4,5,6,7,8,9,10 --variant 4 > $OUT/acc_v4.csv
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices 3,4,5,6,7,8,9,10 --variant 4 --tune 64 > $OUT/acc_v4u8.csv
# Time versus S at n = 8192, then the kernel shapes for S >= 9
# (default: 8 warps, BK = 32, one stage; tune 16: BK = 16, two stages;
# tune 128: 16 warps) and 8 warps for S <= 8 (tune 256).
bin/ozgemm perf --sizes 8192 --slices 4,5,6,7,8,9,10 --variants 2,3,4 > $OUT/perf_slices.csv
for t in 16 128 144; do
  bin/ozgemm perf --sizes 8192 --slices 9,10 --variants 3,4 --tune $t --dgemm 0
done | grep -v "^#" | awk 'NR == 1 || !/^method/' > $OUT/perf_shapes.csv
bin/ozgemm perf --sizes 4096,8192 --slices 6,7,8 --variants 3,4 --tune 256 --dgemm 0 > $OUT/perf_warps.csv
bin/ozgemm perf --sizes 1024,2048,4096,8192,16384 --slices 7,8 --variants 2,3,4 > $OUT/perf_sizes.csv
for k in 256 512 1024 2048 4096; do
  bin/ozgemm perf --sizes 8192 --k $k --slices 8 --variants 2,3,4
done | grep -v "^#" | awk 'NR == 1 || !/^method/' > $OUT/perf_k.csv
# Fused-7 ablations at S = 8 (see oz_tune in src/ozaki.h); u8 versus balanced
# Fused-8. (data/step4plus was measured when the default stride was padded by
# 64 B and tune 8 removed the padding; now the default is unpadded and tune 8
# pads.)
for t in 0 1 2 4 8 12; do
  bin/ozgemm perf --sizes 4096,8192 --slices 8 --variants 3 --tune $t --dgemm 0
done | grep -v "^#" | awk 'NR == 1 || !/^method/' > $OUT/ablation.csv
bin/ozgemm perf --sizes 4096,8192 --slices 7,8 --variants 4 --tune 64 --dgemm 0 > $OUT/perf_u8.csv
# Slice choice: FP16 lower bound (default), INT8 leading-bit bound (tune 32),
# u8 slices (tune 64).
bin/ozgemm auto --n 4096 --phi 0.5,1,2,4 > $OUT/auto_n4096.csv
bin/ozgemm auto --n 4096 --phi 0.5,1,2,4 --tune 32 > $OUT/auto_lead_n4096.csv
bin/ozgemm auto --n 4096 --phi 0.5,1,2,4 --tune 64 > $OUT/auto_u8_n4096.csv
bin/ozgemm xfer > $OUT/xfer.csv
