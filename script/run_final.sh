#!/bin/bash
# Final throughput measurements: five runs of every configuration, the runs
# interleaved so that slow drifts spread over all configurations (median and
# spread in the analysis). The time breakdown is taken in the first run. GPU
# clocks, temperature and power are logged alongside. All five runs take
# about 57 minutes; RUNS="4 5" continues in a second job.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozfinal -t 60 bash script/run_final.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/final
mkdir -p $OUT
make -C src
nvidia-smi -q -d CLOCK > $OUT/gpu_clock_info.txt || true
Q=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active
nvidia-smi --query-gpu=$Q --format=csv -lms 1000 -i "${CUDA_VISIBLE_DEVICES:-0}" \
  > $OUT/gpu_clocks.csv &
LOG=$!
RUNS=${RUNS:-1 2 3 4 5}
case " $RUNS " in *" 1 "*)
  bin/ozgemm xfer > $OUT/xfer.csv
  for f in sizes slices k; do
    echo "method,m,n,k,S,seconds,tflops,split_s,products_s,gemm_s,tune,run" > $OUT/perf_$f.csv
  done;;
esac
# Appends the CSV rows of one ozgemm call ($1: file, $2: run index).
rows() { grep -v -e "^#" -e "^method" | sed "s/\$/,$2/" >> "$1"; }
for r in $RUNS; do
  P=$([ $r = 1 ] && echo 1 || echo 0)
  bin/ozgemm perf --sizes 1024,2048,4096,8192,16384 --slices 7,8 --variants 2,3,4 \
    --parts $P | rows $OUT/perf_sizes.csv $r
  bin/ozgemm perf --sizes 1024,2048,4096,8192,16384 --slices 7,8 --variants 2 --enc 2 \
    --dgemm 0 --parts $P | rows $OUT/perf_sizes.csv $r
  bin/ozgemm perf --sizes 8192 --slices 4,5,6,7,8,9,10 --variants 2,3,4 --dgemm 0 \
    --parts $P | rows $OUT/perf_slices.csv $r
  bin/ozgemm perf --sizes 8192 --slices 4,5,6,7,8,9,10,11,12 --variants 2 --enc 2 \
    --dgemm 0 --parts $P | rows $OUT/perf_slices.csv $r
  for k in 256 512 1024 2048 4096; do
    bin/ozgemm perf --sizes 8192 --k $k --slices 8 --variants 2,3,4 --parts $P
  done | rows $OUT/perf_k.csv $r
done
kill $LOG || true
