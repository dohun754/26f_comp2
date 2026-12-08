#!/bin/bash
# Comparison with ozIMMU (orig, ef, h) and GEMMul8 (src/extcmp.cu; build with
# script/get_extlibs.sh first). PARTS selects the measurements:
#   check  self-tests of every binary (and of ozgemm)
#   acc    error versus slices / moduli, n = 4096, phi = 0.5, 1, 2, 4
#   grid   all configurations at n = 8192 (phi = 0.5), five interleaved runs;
#          the error is taken in the first run
#   sizes  n = 1024 ... 16384 and
#   k      m = n = 8192, k = 256 ... 4096, five runs each, with the smallest
#          configurations at DGEMM accuracy for phi = 0.5 (part acc): Fused-8
#          S = 8, ozIMMU S = 9 (h: 8), GEMMul8 N = 14
#   auto   automatic choices, n = 4096, phi = 0.5, 1, 2, 4
#   chol   blocked Cholesky, n = 8192 and 16384, three runs (cuSOLVER from ozgemm)
#   prof   kernel times (nsys) of one call, n = 8192, k = 8192 and 512
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J extcmp -t 60 bash script/run_extcmp.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/step9
mkdir -p $OUT
make -C src
make -C src ext
PARTS=${PARTS:-check acc grid}
RUNS=${RUNS:-1 2 3 4 5}
Q=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active
nvidia-smi --query-gpu=$Q --format=csv -lms 1000 -i "${CUDA_VISIBLE_DEVICES:-0}" \
  > $OUT/gpu_clocks_$(echo $PARTS | tr " " _).csv &
LOG=$!
# Appends the CSV rows of one call ($1: file, $2: run index); writes the
# header with a run column if the file is new.
rows() {
  awk -v f="$1" -v r="$2" '
    /^#/ { next }
    /^method/ { if (system("test -s " f) != 0) print $0 ",run" > f; next }
    { print $0 "," r >> f }'
}
OURS="dgemm,auto,v3:6-10,v4:6-10,v2:11-16,v2b8:11-16"
# Configuration at DGEMM accuracy for phi = 0.5 of each binary (orig, ef, h).
declare -A OZS=([orig]=9 [ef]=9 [h]=8)
NSYS=${NSYS:-/usr/local/cuda/bin/nsys}
LIBS="ozimmu:6-18,ozimmu:auto,ozimmu:auto=1.5,gemmul8f:8-20,gemmul8a:8-20"
for p in $PARTS; do
  case $p in
  check)
    bin/ozgemm check > $OUT/check_ozgemm.txt || true
    for f in orig ef h; do
      bin/extcmp_$f check --methods v4:9,ozimmu:10,ozimmu:auto,gemmul8f:16+trsm,gemmul8a:16+trsm \
        > $OUT/check_$f.txt || true
    done;;
  acc)
    bin/extcmp_orig acc --n 4096 --methods $OURS,$LIBS | rows $OUT/acc.csv 1
    for f in ef h; do
      bin/extcmp_$f acc --n 4096 --methods ozimmu:6-18,ozimmu:auto,ozimmu:auto=1.5 \
        | rows $OUT/acc.csv 1
    done;;
  grid)
    for r in $RUNS; do
      E=$([ $r = 1 ] && echo 8192 || echo 0)
      bin/extcmp_orig perf --sizes 8192 --errmax $E \
        --methods dgemm,v3:7-10,v4:6-10,v2b8:11-13,ozimmu:6-14,gemmul8f:8-20,gemmul8a:8-20 \
        | rows $OUT/grid.csv $r
      for f in ef h; do
        bin/extcmp_$f perf --sizes 8192 --errmax $E --methods ozimmu:6-14 | rows $OUT/grid.csv $r
      done
    done;;
  sizes|k)
    for r in $RUNS; do
      for k in $([ $p = k ] && echo 256 512 1024 2048 4096 || echo 0); do
        S="--sizes 1024,2048,4096,8192,16384"
        [ $p = k ] && S="--sizes 8192 --k $k"
        bin/extcmp_orig perf $S --methods dgemm,v4:8,ozimmu:9,gemmul8f:14,gemmul8a:14 \
          | rows $OUT/$p.csv $r
        for f in ef h; do
          bin/extcmp_$f perf $S --methods ozimmu:${OZS[$f]} | rows $OUT/$p.csv $r
        done
      done
    done;;
  auto)
    for phi in 0.5 1 2 4; do
      bin/extcmp_orig perf --sizes 4096 --phi $phi --errmax 4096 \
        --methods dgemm,auto,ozimmu:auto=1.5 | rows $OUT/auto.csv 1
      for f in ef h; do
        bin/extcmp_$f perf --sizes 4096 --phi $phi --errmax 4096 --methods ozimmu:auto=1.5 \
          | rows $OUT/auto.csv 1
      done
    done;;
  chol)
    for r in 1 2 3; do
      bin/ozgemm chol --sizes 8192,16384 --methods cusolver | rows $OUT/chol_cusolver.csv $r
      bin/extcmp_orig chol --sizes 8192,16384 \
        --methods native,v4:auto,v4:auto+inv,ozimmu:9,ozimmu:9/lower,gemmul8f:14,gemmul8f:14+trsm \
        | rows $OUT/chol.csv $r
      for f in ef h; do
        bin/extcmp_$f chol --sizes 8192,16384 --methods ozimmu:${OZS[$f]},ozimmu:${OZS[$f]}/lower \
          | rows $OUT/chol.csv $r
      done
    done;;
  prof)
    for k in 8192 512; do
      for fm in orig:v4:8 orig:ozimmu:9 ef:ozimmu:9 h:ozimmu:8 orig:gemmul8f:14; do
        f=${fm%%:*} m=${fm#*:}
        o=$OUT/prof_${f}_$(echo $m | tr : _)_k$k
        # stop: the default (stop-shutdown) kills the program at cudaProfilerStop
        $NSYS profile -o $o --force-overwrite true --capture-range=cudaProfilerApi \
          --capture-range-end=stop bin/extcmp_$f once --n 8192 --k $k --method $m > /dev/null
        $NSYS stats -q --force-export=true --report cuda_gpu_kern_sum --format csv \
          $o.nsys-rep > $o.csv
      done
    done;;
  esac
done
kill $LOG || true
