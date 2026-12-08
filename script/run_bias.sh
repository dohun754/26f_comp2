#!/bin/bash
# Error versus inner dimension k (m = n = 1024, phi = 0.5) for the three slice
# encodings: unbiased digits give errors growing like sqrt(k), truncated u8
# digits like k.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozbias -t 20 bash script/run_bias.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/study
mkdir -p $OUT
make -C src
for k in 1024 4096 16384 65536; do
  bin/ozgemm acc --n 1024 --k $k --phi 0.5 --slices 6 --variant 2 | sed -E 's/^(oz_v2|levelwise)/s7/'
  bin/ozgemm acc --n 1024 --k $k --phi 0.5 --slices 5,6 --variant 4 | grep -v "^dgemm" | sed -E 's/^(oz_v4|fused-8)/b8/'
  bin/ozgemm acc --n 1024 --k $k --phi 0.5 --slices 5,6 --variant 4 --tune 64 | grep -v "^dgemm" | sed -E 's/^(oz_v4|fused-8)/u8/'
done | grep -v "^#" | awk 'NR == 1 || !/^method/' > $OUT/bias_k.csv
cat $OUT/bias_k.csv
