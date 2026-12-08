#!/bin/bash
# Profiles one emulated DGEMM (n = 8192, S = 8) with Nsight Systems and
# Nsight Compute. Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozprof -t 60 bash script/run_profile.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/${1:-prof}
mkdir -p $OUT
make -C src
CU=/usr/local/cuda/bin
for v in 1 2 3; do
  $CU/nsys profile -o $OUT/nsys_v$v --force-overwrite true \
      bin/ozgemm once --n 8192 --slices 8 --variant $v > /dev/null
  $CU/nsys stats -q --force-export=true --report cuda_gpu_kern_sum --format csv \
      $OUT/nsys_v$v.nsys-rep > $OUT/kern_v$v.csv
done
# Kernel-level metrics: fused kernel and the slicing / accumulation kernels.
$CU/ncu --set full -k regex:fused_kernel -c 1 -o $OUT/ncu_v3 --force-overwrite \
    bin/ozgemm once --n 4096 --slices 8 --variant 3 > /dev/null
$CU/ncu --set detailed -k regex:"split|exp|accumulate" -c 6 -o $OUT/ncu_aux --force-overwrite \
    bin/ozgemm once --n 4096 --slices 8 --variant 2 > /dev/null
$CU/ncu --import $OUT/ncu_v3.ncu-rep --page details --csv > $OUT/ncu_v3.csv
$CU/ncu --import $OUT/ncu_aux.ncu-rep --page details --csv > $OUT/ncu_aux.csv
