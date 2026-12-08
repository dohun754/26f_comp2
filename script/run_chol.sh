#!/bin/bash
# Self-tests, then the blocked Cholesky with native and emulated trailing
# updates (block size, matrix size, methods; five runs, backward errors in
# the first), the accuracy versus S and the automatic slice choice for GEMM
# at n = 4096, and Levelwise timings for S = 11..14. About 45 minutes.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozchol -t 55 bash script/run_chol.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/final
mkdir -p $OUT
make -C src
bin/ozgemm check > $OUT/check.txt
tail -1 $OUT/check.txt
Q=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active
nvidia-smi --query-gpu=$Q --format=csv -lms 1000 -i "${CUDA_VISIBLE_DEVICES:-0}" \
  > $OUT/gpu_clocks_chol.csv &
LOG=$!
H="method,n,nb,phi,seconds,tflops,potrf_s,trsm_s,probe_s,update_s,smin,smax,fallbacks"
H="$H,info,berr_comp,berr_comp_mean,berr_norm,run"
echo "$H" > $OUT/chol_nb.csv
echo "$H" > $OUT/chol_sizes.csv
rows() { grep -v -e "^#" -e "^method" | sed "s/\$/,$2/" >> "$1"; }
# Methods (see run_chol in src/ozgemm.cu): +inv also emulates the panel solve.
NB=${NB:-512}
M=cusolver,native,v4:auto,v4:8,v4:auto+inv,v4:8+inv,v3:auto,v2b8:auto
for r in 1 2 3 4 5; do
  A=$([ $r = 1 ] && echo 8192 || echo 0)
  bin/ozgemm chol --sizes 8192 --nb 256,384,512,768,1024 \
    --methods native,v4:auto,v4:auto+inv --accmax $A | rows $OUT/chol_nb.csv $r
  bin/ozgemm chol --sizes 4096,8192,16384 --nb $NB --methods $M --accmax $A \
    | rows $OUT/chol_sizes.csv $r
done
# Wider exponent range of the entries of X (one run).
bin/ozgemm chol --sizes 8192 --nb $NB --phi 2 \
  --methods cusolver,native,v4:auto,v4:8,v4:10,v4:auto+inv,v2b8:auto,v2:auto \
  > $OUT/chol_phi2.csv
# GEMM accuracy versus S: signed 7-bit (Levelwise), balanced 8-bit in Levelwise
# and Fused-8.
S16=3,4,5,6,7,8,9,10,11,12,13,14,15,16
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices $S16 --variant 2 > $OUT/acc_v2.csv
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices $S16 --variant 2 --enc 2 > $OUT/acc_v2b8.csv
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices 3,4,5,6,7,8,9,10 --variant 4 > $OUT/acc_v4.csv
bin/ozgemm auto --n 4096 --phi 0.5,1,2,4 > $OUT/auto_n4096.csv
# Signed 7-bit slices beyond the fused kernels (Levelwise, S = 11..14), five
# runs, for the speed at the accuracy of DGEMM with phi = 4.
F=$OUT/perf_slices_extra.csv
echo "method,m,n,k,S,seconds,tflops,split_s,products_s,gemm_s,tune,run" > $F
for r in 1 2 3 4 5; do
  bin/ozgemm perf --sizes 8192 --slices 11,12,13,14 --variants 2 --dgemm 0 --parts 0 \
    | rows $F $r
done
kill $LOG || true
