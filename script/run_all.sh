#!/bin/bash
# Full measurement pass: timing, accuracy + host baseline, profiling.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -c 16 -J ozall -t 55 bash script/run_all.sh
set -e
cd "$(dirname "$0")/.."
bash script/run_perf.sh
bash script/run_acc.sh
bash script/run_profile.sh
