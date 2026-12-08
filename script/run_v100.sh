#!/bin/bash
# Limit case on a V100 (sm_70: no INT8 Tensor Cores, FP64 at 1/2 of FP32):
# Levelwise with cuBLAS INT8 GEMM (7-bit and balanced slices) versus DGEMM, the
# blocked Cholesky and the raw cuBLAS rates, five interleaved runs each.
# Local machine with CUDA 11.8.
# Usage: bash script/run_v100.sh
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-results/v100}
mkdir -p $OUT
make -C src CUDA=/usr/local/cuda-11.8 ARCH=sm_70 BIN=../bin/v100 ../bin/v100/ozgemm \
  ../bin/v100/bench_gemm
OZ=bin/v100/ozgemm
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem --format=csv > $OUT/gpu_info.csv
rows() { grep -v -e "^#" -e "^method" | sed "s/\$/,$2/" >> "$1"; }
echo "method,m,n,k,S,seconds,tflops,split_s,products_s,gemm_s,tune,run" > $OUT/perf_sizes.csv
for r in 1 2 3 4 5; do
  P=$([ $r = 1 ] && echo 1 || echo 0)
  $OZ perf --sizes 1024,2048,4096,8192 --slices 7,8 --variants 2 --parts $P \
    | rows $OUT/perf_sizes.csv $r
  $OZ perf --sizes 1024,2048,4096,8192 --slices 7,8 --variants 2 --enc 2 --dgemm 0 \
    --parts $P | rows $OUT/perf_sizes.csv $r
done
H="method,n,nb,phi,seconds,tflops,potrf_s,trsm_s,probe_s,update_s,smin,smax,fallbacks"
echo "$H,info,berr_comp,berr_comp_mean,berr_norm,run" > $OUT/chol_sizes.csv
for r in 1 2 3 4 5; do
  A=$([ $r = 1 ] && echo 8192 || echo 0)
  $OZ chol --sizes 4096,8192 --nb 512 \
    --methods cusolver,native,v2:auto,v2b8:auto,v2b8:8,v2b8:auto+inv \
    --accmax $A | rows $OUT/chol_sizes.csv $r
done
for r in 1 2 3 4 5; do
  for kind in square ksweep; do
    bin/v100/bench_gemm $kind | awk -v f=$OUT/bench_$kind.csv -v r=$r '
      /^#/ { next }
      /^kind,/ { if (system("test -s " f) != 0) print $0 ",run" > f; next }
      { print $0 "," r >> f }'
  done
done
