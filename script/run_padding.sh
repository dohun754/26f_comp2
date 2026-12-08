#!/bin/bash
# Row stride of the slice buffers: unpadded (tune 0) versus padded by 64 B
# (tune 8), five interleaved runs. S = 8 makes the unpadded stride a power
# of two for power-of-two k. (The run in data/step5 predates the switch of
# the default: there, tune 0 was padded and tune 8 unpadded.)
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozpad -t 40 bash script/run_padding.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/final
mkdir -p $OUT
make -C src
F=$OUT/padding.csv
echo "method,m,n,k,S,seconds,tflops,split_s,products_s,gemm_s,tune,run" > $F
# Appends the CSV rows of one ozgemm call ($1: file, $2: run index).
rows() { grep -v -e "^#" -e "^method" | sed "s/\$/,$2/" >> "$1"; }
for r in 1 2 3 4 5; do
  for t in 0 8; do
    bin/ozgemm perf --sizes 2048,4096,8192,16384 --slices 8 --variants 2,3,4 --tune $t \
      --dgemm 0 --parts 0 | rows $F $r
    bin/ozgemm perf --sizes 2048,4096,8192,16384 --slices 8 --variants 2 --enc 2 --tune $t \
      --dgemm 0 --parts 0 | rows $F $r
  done
done
