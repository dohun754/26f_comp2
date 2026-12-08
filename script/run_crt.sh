#!/bin/bash
# Fused-CRT (Ozaki-II with the CRT in the epilogue) and Hybrid (Fused-8 or
# Fused-CRT per call) next to Fused-8, ozIMMU-H and GEMMul8, as in
# script/run_extcmp.sh. PARTS selects:
#   check  self-tests of ozgemm (all) and extcmp (orig) with Fused-CRT and
#          Hybrid
#   acc    error versus N (Fused-CRT) and the automatic choices, n = 4096,
#          phi = 0.5, 1, 2, 4
#   auto   automatic choices with their cost, n = 4096, phi = 0.5, 1, 2, 4
#   prof   kernel times (nsys) of one Fused-CRT N = 14 call, n = 8192, k = 8192
#          and 512
#   k      m = n = 8192, k = 256 ... 8192, runs RUNS
#   sizes  n = 1024 ... 16384, runs RUNS
#   chol   blocked Cholesky, n = 8192 and 16384, runs RUNS (cuSOLVER from ozgemm)
#   grid   m = n = k = 8192 at the N that reach DGEMM accuracy (Fused-CRT next
#          to data/step9/grid.csv; Fused-8 S = 8 and GEMMul8 as anchors), runs
#          RUNS
# Usage: PARTS="check acc" RUNS="1 2 3 4 5" srun -p class2 -N 1 --gres=gpu:1 -c 4 \
#          --mem=32G -J extrun -t 30 bash script/run_crt.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/step10/final
mkdir -p $OUT
make -C src
make -C src ext
PARTS=${PARTS:-check}
RUNS=${RUNS:-1 2 3 4 5}
NSYS=${NSYS:-/usr/local/cuda/bin/nsys}
Q=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active
nvidia-smi --query-gpu=$Q --format=csv -lms 1000 -i "${CUDA_VISIBLE_DEVICES:-0}" \
  > $OUT/gpu_clocks_$(echo $PARTS $RUNS | tr " " _).csv &
LOG=$!
# Appends the CSV rows of one call ($1: file, $2: run index); writes the
# header with a run column if the file is new.
rows() {
  awk -v f="$1" -v r="$2" '
    /^#/ { next }
    /^method/ { if (system("test -s " f) != 0) print $0 ",run" > f; next }
    { print $0 "," r >> f }'
}
M="dgemm,v4:8,v5:14,v6:auto,gemmul8f:14"
for p in $PARTS; do
  case $p in
  check)
    bin/ozgemm check > $OUT/check_ozgemm.txt || true
    bin/extcmp_orig check --methods v4:9,v5:14,v5:auto,v6:auto,gemmul8f:16 \
      > $OUT/check_extcmp.txt || true;;
  acc)
    bin/extcmp_orig acc --n 4096 --methods dgemm,auto,v5:8-20,v5:auto,v6:auto,gemmul8f:14 \
      | rows $OUT/acc.csv 1;;
  auto)
    for phi in 0.5 1 2 4; do
      bin/extcmp_orig perf --sizes 4096 --phi $phi --errmax 4096 \
        --methods dgemm,auto,v5:auto,v6:auto | rows $OUT/auto.csv 1
    done;;
  prof)
    for k in 8192 512; do
      o=$OUT/prof_orig_v5_14_k$k
      $NSYS profile -o $o --force-overwrite true --capture-range=cudaProfilerApi \
        --capture-range-end=stop bin/extcmp_orig once --n 8192 --k $k --method v5:14 > /dev/null
      $NSYS stats -q --force-export=true --report cuda_gpu_kern_sum --format csv \
        $o.nsys-rep > $o.csv
    done;;
  k|sizes)
    for r in $RUNS; do
      for k in $([ $p = k ] && echo 256 512 1024 2048 4096 8192 || echo 0); do
        S="--sizes 1024,2048,4096,8192,16384"
        [ $p = k ] && S="--sizes 8192 --k $k"
        bin/extcmp_orig perf $S --methods $M | rows $OUT/$p.csv $r
        bin/extcmp_h perf $S --methods ozimmu:8 | rows $OUT/$p.csv $r
      done
    done;;
  grid)
    for r in $RUNS; do
      bin/extcmp_orig perf --sizes 8192 \
        --methods v4:8,v5:14,v5:16,v5:20,gemmul8f:14,gemmul8f:16 | rows $OUT/grid.csv $r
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
