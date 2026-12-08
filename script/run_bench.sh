#!/bin/bash
# Build and run the cuBLAS GEMM throughput benchmark on one GPU.
# Usage (class server): srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J gemmbench -t 60 bash script/run_bench.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p results
make -C src
nvidia-smi --query-gpu=name,clocks.max.sm,clocks.max.mem,power.limit --format=csv > results/gpu_info.csv
bin/bench_gemm square | tee results/bench_square.csv
bin/bench_gemm ksweep | tee results/bench_ksweep.csv
