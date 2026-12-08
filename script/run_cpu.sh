#!/bin/bash
# Host baselines on the whole node (2 x 16-core Xeon Silver 4216): OpenBLAS
# DGEMM (script/get_openblas.sh) by size with one thread per core (three
# runs), thread scaling at n = 4096, the own blocked OpenMP loop for
# reference, and LAPACK dpotrf (OpenBLAS) for the Cholesky comparison.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -c 64 -J ozcpu -t 50 bash script/run_cpu.sh
set -e
cd "$(dirname "$0")/.."
OUT=${OUT:-results/final}
mkdir -p $OUT
# Own binary directory, so that this can run next to GPU jobs using bin/.
make -C src BIN=../bin/host ../bin/host/ozgemm
OZ=bin/host/ozgemm
lscpu | grep -E "Model name|Socket|Core|NUMA node[0-9]" > $OUT/cpu_info.txt
# One thread per core: 64 threads on the 32 cores (hyperthreads) slow
# OpenBLAS DPOTRF down by an order of magnitude.
export OMP_PLACES=cores OMP_PROC_BIND=close OMP_NUM_THREADS=32
# Memory interleaved over both sockets (the inputs are written by one thread).
RUN="numactl --interleave=all"
echo "method,m,n,k,threads,seconds,gflops,max_rel,max_ab,run" > $OUT/cpu_sizes.csv
for r in 1 2 3; do
  $RUN $OZ cpu --sizes 1024,2048,4096,8192,16384 --threads 32 \
    | grep -v -e "^#" -e "^method" | sed "s/\$/,$r/" >> $OUT/cpu_sizes.csv
done
$RUN $OZ cpu --sizes 4096 --threads 1,2,4,8,16,32 > $OUT/cpu_threads.csv
$RUN $OZ cpu --sizes 4096 --threads 16,32 --omp 1 > $OUT/cpu_omp.csv
$RUN $OZ chol --sizes 4096,8192,16384 --methods cpu --reps 3 > $OUT/chol_cpu.csv
cat $OUT/cpu_sizes.csv $OUT/cpu_threads.csv $OUT/cpu_omp.csv $OUT/chol_cpu.csv | grep -v "^#"
