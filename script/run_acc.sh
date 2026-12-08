#!/bin/bash
# Accuracy versus number of slices, plus the host baseline.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -c 16 -J ozacc -t 60 bash script/run_acc.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p results
make -C src
bin/ozgemm acc --n 4096 --phi 0.5,1,2,4 --slices 3,4,5,6,7,8,9,10,11,12 | tee results/acc_n4096.csv
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OMP_PROC_BIND=close
bin/ozgemm cpu --sizes 1024,2048,4096 | tee results/cpu.csv
