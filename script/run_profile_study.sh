#!/bin/bash
# Nsight Compute metrics of the fused kernels (n = 4096): Fused-7 and Fused-8
# for each S, the other kernel shapes for S >= 9, the Fused-7 ablations at S = 8
# and u8 slices.
# Usage: srun -p class2 -N 1 --gres=gpu:1 --mem=32G -J ozprof -t 40 bash script/run_profile_study.sh
set -e
cd "$(dirname "$0")/.."
OUT=results/study/prof
mkdir -p $OUT
make -C src
CU=/usr/local/cuda/bin
M=gpu__time_duration.sum,sm__pipe_tensor_op_imma_cycles_active.avg.pct_of_peak_sustained_active
M=$M,sm__inst_executed_pipe_tensor_op_imma.sum,sm__warps_active.avg.pct_of_peak_sustained_active
M=$M,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum
M=$M,dram__bytes_read.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,launch__registers_per_thread
M=$M,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio
M=$M,smsp__average_warps_issue_stalled_selected_per_issue_active.ratio
M=$M,smsp__average_warp_latency_per_inst_issued.ratio
prof() {  # name variant S tune
  $CU/ncu --metrics $M -k regex:fused_kernel -c 1 --csv --page raw \
      bin/ozgemm once --n 4096 --slices $3 --variant $2 --tune $4 | grep -v -E "^(#|==)" > $OUT/$1.csv
}
for S in 4 5 6 7 8 9 10; do
  prof v3_S$S 3 $S 0
  prof v4_S$S 4 $S 0
done
for S in 9 10; do
  for t in 16 128 144; do
    prof v3_S${S}_t$t 3 $S $t
    prof v4_S${S}_t$t 4 $S $t
  done
done
# Ablations; tune 8 toggles the 64 B row padding (padded by default in
# data/step4plus, unpadded by default since).
for t in 1 2 4 8 12; do prof v3_S8_t$t 3 8 $t; done
prof v4_S8_t64 4 8 64
