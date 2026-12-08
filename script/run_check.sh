#!/bin/bash
# Build, run the self-tests and a quick timing pass on one GPU.
# Usage (class server): srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozcheck -t 60 bash script/run_check.sh TAG
set -e
cd "$(dirname "$0")/.."
TAG=${1:-run}
mkdir -p results
make -C src
bin/ozgemm check | tee results/check_$TAG.txt
bin/ozgemm perf --sizes 4096,8192 --slices 8 --variants 2,3,4 | tee results/perf_$TAG.csv
