#!/bin/bash
# Timing of native DGEMM and the three emulation variants.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozperf -t 60 bash script/run_perf.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p results
make -C src
# Square sizes, S = 8.
bin/ozgemm perf --sizes 1024,2048,4096,8192,16384 --slices 8 --variants 1,2,3 \
    | tee results/perf_sizes.csv
# Number of slices at n = 8192.
bin/ozgemm perf --sizes 8192 --slices 4,5,6,7,9,10 --variants 2,3 --dgemm 0 \
    | tee results/perf_slices.csv
# Inner dimension at m = n = 8192 (shape of blocked-solver updates).
for k in 256 512 1024 2048 4096; do
  bin/ozgemm perf --sizes 8192 --k $k --slices 8 --variants 2,3
done | grep -v "^#" | awk 'NR == 1 || !/^method/' | tee results/perf_k.csv
