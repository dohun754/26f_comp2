#!/bin/bash
# Every timing quoted in the report again with five runs, the runs
# interleaved (all configurations of run r before run r + 1). Accuracy is
# deterministic and is measured once, as a check against the earlier data.
# PARTS selects:
#   rates  raw cuBLAS rates (bench_gemm square and ksweep)
#   auto   automatic choices at n = 4096, phi = 0.5, 1, 2, 4: probe times and
#          choices (ozgemm auto) and the time per call with the choice
#          (extcmp perf, seed 1234: the inputs of acc and ozgemm auto)
#   libauto automatic mode of ozIMMU (orig, EF, H; threshold 1.5) at n = 4096,
#          phi = 0.5, 1, 2, 4, on the inputs of acc (seed 1234)
#   acc    once: errors of ours, ozIMMU-H and GEMMul8 (as in run_extcmp.sh and
#          run_crt.sh) and of Fused-8 (as in run_chol.sh)
#   chol   blocked Cholesky, n = 8192 and 16384: ours, GEMMul8, cuSOLVER, native
#   ozchol blocked Cholesky with ozIMMU (orig, EF, H) on lower block columns,
#          n = 16384
#   study  time model and fits (perf with the breakdown, S = 4..10 and
#          k = 256..4096), Fused-7 ablations, host-device copies
#   cpu    host baselines (whole node: -c 64): OpenBLAS DGEMM by size (32
#          threads) and on one thread at n = 4096, LAPACK DPOTRF
# Usage: PARTS="rates auto acc" RUNS="1 2 3 4 5" srun -p class2 -N 1 --gres=gpu:1 -c 4 \
#          --mem=32G -J extrun -t 55 bash script/run_timings.sh
#        (cpu: -c 64 instead of -c 4)
set -e
cd "$(dirname "$0")/.."
OUT=results/step13
mkdir -p $OUT
PARTS=${PARTS:-rates}
RUNS=${RUNS:-1 2 3 4 5}
if [ "$PARTS" != cpu ]; then
  make -C src
  make -C src ext
fi
Q=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active
nvidia-smi --query-gpu=$Q --format=csv -lms 1000 -i "${CUDA_VISIBLE_DEVICES:-0}" \
  > $OUT/gpu_clocks_$(echo $PARTS $RUNS | tr " " _).csv &
LOG=$!
# Appends the CSV rows of one call ($1: file, $2: run index); writes the
# header (first field method or kind) with a run column if the file is new.
rows() {
  awk -v f="$1" -v r="$2" '
    /^#/ { next }
    /^(method|kind),/ { if (system("test -s " f) != 0) print $0 ",run" > f; next }
    { print $0 "," r >> f }'
}
for p in $PARTS; do
  case $p in
  rates)
    nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem,power.limit --format=csv \
      > $OUT/gpu_info.csv
    for r in $RUNS; do
      bin/bench_gemm square | rows $OUT/bench_square.csv $r
      bin/bench_gemm ksweep | rows $OUT/bench_ksweep.csv $r
    done;;
  auto)
    for r in $RUNS; do
      bin/ozgemm auto --n 4096 --phi 0.5,1,2,4 | rows $OUT/ozauto.csv $r
      for phi in 0.5 1 2 4; do
        bin/extcmp_orig perf --sizes 4096 --phi $phi --seed 1234 \
          --methods dgemm,auto,v5:auto,v6:auto | rows $OUT/auto.csv $r
      done
    done;;
  libauto)
    for r in $RUNS; do
      for phi in 0.5 1 2 4; do
        for f in orig ef h; do
          bin/extcmp_$f perf --sizes 4096 --phi $phi --seed 1234 --errmax 4096 \
            --methods ozimmu:auto=1.5 | rows $OUT/libauto.csv $r
        done
      done
    done;;
  acc)
    bin/extcmp_orig acc --n 4096 --methods dgemm,auto,v5:8-20,v5:auto,v6:auto,gemmul8f:8-20 \
      | rows $OUT/acc_orig.csv 1
    bin/extcmp_h acc --n 4096 --methods ozimmu:6-18 | rows $OUT/acc_h.csv 1
    bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices 4,5,6,7,8,9,10 --variant 4 \
      | rows $OUT/acc_v4.csv 1;;
  chol)
    for r in $RUNS; do
      bin/ozgemm chol --sizes 8192,16384 --methods cusolver | rows $OUT/chol_cusolver.csv $r
      bin/extcmp_orig chol --sizes 8192,16384 \
        --methods native,v4:auto,v4:auto+inv,v5:14,v6:auto,v6:auto+inv,gemmul8f:14 \
        | rows $OUT/chol.csv $r
    done;;
  ozchol)
    for r in $RUNS; do
      bin/extcmp_orig chol --sizes 16384 --methods ozimmu:9/lower | rows $OUT/ozchol.csv $r
      bin/extcmp_ef chol --sizes 16384 --methods ozimmu:9/lower | rows $OUT/ozchol.csv $r
      bin/extcmp_h chol --sizes 16384 --methods ozimmu:8/lower | rows $OUT/ozchol.csv $r
    done;;
  study)
    for r in $RUNS; do
      bin/ozgemm perf --sizes 8192 --slices 4,5,6,7,8,9,10 --variants 2,3,4 --dgemm 0 \
        --parts 1 | rows $OUT/study_slices.csv $r
      for k in 256 512 1024 2048 4096; do
        bin/ozgemm perf --sizes 8192 --k $k --slices 8 --variants 2,3,4 --parts 1 \
          | rows $OUT/study_k.csv $r
      done
      for t in 0 1 2 4 8 12; do
        bin/ozgemm perf --sizes 4096,8192 --slices 8 --variants 3 --tune $t --dgemm 0 \
          | rows $OUT/ablation.csv $r
      done
      bin/ozgemm xfer | rows $OUT/xfer.csv $r
    done;;
  cpu)
    # As script/run_cpu.sh: own binary directory, one thread per core,
    # memory interleaved over both sockets.
    make -C src BIN=../bin/host ../bin/host/ozgemm
    lscpu | grep -E "Model name|Socket|Core|NUMA node[0-9]" > $OUT/cpu_info.txt
    export OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=32
    for r in $RUNS; do
      numactl --interleave=all bin/host/ozgemm cpu --sizes 1024,2048,4096,8192,16384 \
        --threads 32 | rows $OUT/cpu_sizes.csv $r
      numactl --interleave=all bin/host/ozgemm cpu --sizes 4096 --threads 1 \
        | rows $OUT/cpu_one.csv $r
      numactl --interleave=all bin/host/ozgemm chol --sizes 8192,16384 --methods cpu --reps 3 \
        | rows $OUT/chol_cpu.csv $r
    done;;
  esac
done
kill $LOG || true
