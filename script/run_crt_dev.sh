#!/bin/bash
# Development runs of Fused-CRT (Ozaki-II with the CRT in the epilogue,
# src/ozaki_mod.cu).
# PARTS selects the measurements:
#   check  self-tests of ozgemm (all) and of extcmp with Fused-CRT
#   quick  Fused-8 S = 8, Fused-CRT N = 13, 14 and GEMMul8 N = 14 at
#          m = n = 8192, k = 512 and 8192 (one run)
#   acc    error versus N at n = 4096, phi = 0.5, 1, 2, 4
#   parts  Fused-CRT N = 14: slicing and products apart (ozgemm perf), k = 512,
#          8192
#   ncu    Fused-CRT N = 14 kernel: throughput, warp stalls, memory (Nsight
#          Compute)
#   sweep  m = n = 8192 with k = 256 ... 8192, and n = 1024 ... 16384 (one run),
#          v6:auto included
#   chol   blocked Cholesky, n = 8192 and 16384 (one run)
#   probe  cost of the automatic choices: m = n = 8192, k = 2048, and nsys
#          kernel and API times of one Hybrid call
#   pad    Fused-CRT row stride padding (oz_tune bits 9-11: 128 B units) against
#          N, m = n = 8192, k = 512 and 2048
# Usage: PARTS="check quick" srun -p class2 -N 1 --gres=gpu:1 -c 4 --mem=32G \
#          -J extrun -t 25 bash script/run_crt_dev.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/step10
mkdir -p $OUT
make -C src
make -C src ext
PARTS=${PARTS:-check quick}
NCU=${NCU:-/usr/local/cuda/bin/ncu}
NSYS=${NSYS:-/usr/local/cuda/bin/nsys}
for p in $PARTS; do
  case $p in
  check)
    bin/ozgemm check > $OUT/check_ozgemm.txt || true
    bin/extcmp_orig check --methods v4:9,v5:14,v5:auto,gemmul8f:16 > $OUT/check_extcmp.txt || true;;
  quick)
    for k in 512 8192; do
      bin/extcmp_orig perf --sizes 8192 --k $k --methods dgemm,v4:8,v5:13,v5:14,gemmul8f:14 \
        >> $OUT/quick.csv
    done;;
  acc)
    bin/extcmp_orig acc --n 4096 --methods dgemm,v5:8-20,v5:auto,v6:auto,gemmul8f:14 > $OUT/acc.csv;;
  parts)
    for k in 512 8192; do
      bin/ozgemm perf --sizes 8192 --k $k --slices 14 --variants 5 --dgemm 0 >> $OUT/parts.csv
    done;;
  ncu)
    for k in 512 8192; do
      $NCU --kernel-name regex:mod_kernel --launch-skip 1 --launch-count 1 \
        --section SpeedOfLight --section WarpStateStats --section MemoryWorkloadAnalysis \
        bin/ozgemm once --n 8192 --k $k --slices 14 --variant 5 > $OUT/ncu_k$k.txt 2>&1 || true
    done;;
  sweep)
    M=dgemm,v4:8,v5:14,v6:auto,gemmul8f:14
    bin/extcmp_orig perf --sizes 8192 --k 256 --methods $M > $OUT/sweep_k.csv
    for k in 512 1024 2048 4096 8192; do
      bin/extcmp_orig perf --sizes 8192 --k $k --methods $M | grep -v '^method' >> $OUT/sweep_k.csv
    done
    bin/extcmp_orig perf --sizes 1024,2048,4096,16384 --methods $M > $OUT/sweep_n.csv;;
  chol)
    bin/extcmp_orig chol --sizes 8192,16384 --reps 1 \
      --methods native,v4:auto,v4:auto+inv,v5:14,v5:auto,v5:auto+inv,v6:auto,v6:auto+inv,gemmul8f:14 \
      > $OUT/chol.csv;;
  probe)
    bin/extcmp_orig perf --sizes 8192 --k 2048 --methods v4:7,v4:8,auto,v5:15,v5:auto,v6:auto \
      > $OUT/probe.csv
    for m in v6:auto v5:15; do
      o=$OUT/prof_$(echo $m | tr : _)
      $NSYS profile -o $o --force-overwrite true --capture-range=cudaProfilerApi \
        --capture-range-end=stop bin/extcmp_orig once --n 8192 --k 2048 --method $m > /dev/null
      $NSYS stats -q --force-export=true --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
        --output $o $o.nsys-rep > /dev/null
    done;;
  pad)
    for k in 512 2048; do
      for t in 0 512 1024 1536 2560 3584; do
        bin/ozgemm perf --sizes 8192 --k $k --slices 14,15,16,20 --variants 5 --dgemm 0 \
          --parts 0 --tune $t | grep -v '^#' >> $OUT/pad.csv
      done
    done;;
  esac
done
