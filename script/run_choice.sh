#!/bin/bash
# The automatic choices with the faster probe (one atomic per block for the
# minima over the bound GEMM, one pass over it for Fused-CRT and Hybrid, its
# operands stored densely): what depends on the probe time, measured again.
# Fused-CRT N = 14 runs again as an anchor for script/run_crt.sh. PARTS
# selects:
#   check  self-tests of ozgemm (all) and extcmp (orig) with Fused-CRT and
#          Hybrid
#   auto   automatic S of ozgemm (as in run_chol.sh) and the automatic choices of
#          extcmp with their cost, n = 4096, phi = 0.5, 1, 2, 4
#   k      m = n = 8192, k = 256 ... 8192, runs RUNS
#   sizes  n = 1024 ... 16384, runs RUNS
#   chol   blocked Cholesky as in run_crt.sh, n = 8192 and 16384
# Usage: PARTS="check auto" RUNS="1 2 3 4 5" srun -p class2 -N 1 --gres=gpu:1 -c 4 \
#          --mem=32G -J extrun -t 45 bash script/run_choice.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/step10/c1
mkdir -p $OUT
make -C src
make -C src ext
PARTS=${PARTS:-check}
RUNS=${RUNS:-1 2 3 4 5}
Q=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active
nvidia-smi --query-gpu=$Q --format=csv -lms 1000 -i "${CUDA_VISIBLE_DEVICES:-0}" \
  > $OUT/gpu_clocks_$(echo $PARTS $RUNS | tr " " _).csv &
LOG=$!
# As in run_crt.sh: appends the CSV rows of one call ($1: file, $2:
# run index) with a run column.
rows() {
  awk -v f="$1" -v r="$2" '
    /^#/ { next }
    /^method/ { if (system("test -s " f) != 0) print $0 ",run" > f; next }
    { print $0 "," r >> f }'
}
M="v5:14,v5:auto,v6:auto"
for p in $PARTS; do
  case $p in
  check)
    bin/ozgemm check > $OUT/check_ozgemm.txt || true
    bin/extcmp_orig check --methods v4:9,v5:14,v5:auto,v6:auto,gemmul8f:16 \
      > $OUT/check_extcmp.txt || true;;
  auto)
    bin/ozgemm auto --n 4096 --phi 0.5,1,2,4 | rows $OUT/ozauto.csv 1
    for phi in 0.5 1 2 4; do
      bin/extcmp_orig perf --sizes 4096 --phi $phi --errmax 4096 \
        --methods dgemm,auto,v5:auto,v6:auto | rows $OUT/auto.csv 1
    done;;
  k|sizes)
    for r in $RUNS; do
      for k in $([ $p = k ] && echo 256 512 1024 2048 4096 8192 || echo 0); do
        S="--sizes 1024,2048,4096,8192,16384"
        [ $p = k ] && S="--sizes 8192 --k $k"
        bin/extcmp_orig perf $S --methods $M | rows $OUT/$p.csv $r
      done
    done;;
  chol)
    for r in $RUNS; do
      bin/ozgemm chol --sizes 8192,16384 --methods cusolver | rows $OUT/chol_cusolver.csv $r
      bin/extcmp_orig chol --sizes 8192,16384 \
        --methods native,v4:auto,v4:auto+inv,v5:14,v5:auto,v5:auto+inv,v6:auto,v6:auto+inv,gemmul8f:14 \
        | rows $OUT/chol.csv $r
    done;;
  esac
done
kill $LOG || true
