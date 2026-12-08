# Measurement data

Raw outputs copied from the class server (`results/` there), one directory per
project step. CSV files are what the drivers print; `*.out` are the job logs,
`gpu_clocks_*.csv` the `nvidia-smi` samples taken during a job, `prof*` the
Nsight Systems or Nsight Compute outputs (without the large sqlite exports).
Interim runs that later runs superseded sit in a `dev/` subdirectory.

In the public repository the Nsight report files (`*.nsys-rep`, `*.ncu-rep`)
are left out, because they record the environment of the job session; their
CSV and text exports are kept. In the job logs the home directory of the
server account is written as `<home>` and the project directory of the local
machine as `<project>`.

The data were recorded before the implementations were named, so the method
labels use the identifiers v1 to v6 (`oz_v1` ... in the output of `ozgemm acc`
and `perf`): v1 Pairwise, v2 Levelwise (`v2b8`: with balanced 8-bit slices),
v3 Fused-7, v4 Fused-8, v5 Fused-CRT, v6 Hybrid. The drivers now print the
names; the analysis scripts read both and show the names.

| directory | step | produced by | contents | used in |
|---|---|---|---|---|
| `step1_titanrtx/`, `step1_v100/` | 1 | `script/run_bench.sh` | raw cuBLAS GEMM rates per data type | report: GEMM rates of the GPU |
| `step4/` | 4 | `script/run_all.sh`, `run_profile.sh` | Pairwise, Levelwise, Fused-7: sizes, k, slices, accuracy, host DGEMM, profiles | `script/make_figures.sh` (study figures) |
| `step4/dev/` | 4 | `script/run_check.sh`, `run_perf.sh` | first and intermediate optimization rounds | development record |
| `step4plus/` | 4+ | `script/run_study.sh`, `run_profile_study.sh`, `run_bias.sh`, `run_cpu.sh` | encodings, kernel shapes, ablation, time model, bias versus k, host baselines | report: analysis (model, ablation, bias) |
| `step5/` | 5 | `script/run_final.sh`, `run_chol.sh`, `run_cpu.sh`, `run_padding.sh` | final five-run GEMM and Cholesky measurements, accuracy, automatic S | report: GEMM, accuracy and Cholesky results |
| `step5/logs/` | 5 | the scripts of step 5 | job logs and the self-test output of the step | development record |
| `step5/pilot/` | 5 | manual runs before `script/run_chol.sh` | pilot Cholesky timings, the Nsight Systems trace of the native factorization, a CPU run with 64 threads that `run_cpu.sh` replaced | development record |
| `step5/v100/` | 5 | `script/run_v100.sh` (local V100) | limit case without INT8 Tensor Cores | report: analysis (V100) |
| `step9/` | 9 | `script/run_extcmp.sh` | comparison with ozIMMU (orig, EF, H) and GEMMul8 | report: library comparison |
| `step10/` | 10 | `script/run_crt.sh` | Fused-CRT (Ozaki-II) and Hybrid next to Fused-8, ozIMMU-H and GEMMul8; `grid.csv`: Fused-CRT at the equal-accuracy N, m = n = k = 8192 | report: library comparison |
| `step10/dev/r1` to `r7` | 10 | `script/run_crt_dev.sh` | Fused-CRT kernel development rounds | development record |
| `step10/c1/` | 10 | `script/run_choice.sh` | automatic choices after the faster probe | report: automatic choice, Cholesky |
| `step10/c1_v100/` | 10 | `probe_bench.cu` in that directory (local V100) | probe time before and after, per-kernel traces | development record |
| `step13/` | 13 | `script/run_timings.sh` | every timing of the report again in five interleaved runs (cuBLAS rates, automatic choices, Cholesky with all methods, host DGEMM and DPOTRF, time model, ablation, copies, the automatic mode of ozIMMU); accuracy once as a check | report: all timings |
| `step13/v100/` | 13 | `script/run_v100.sh` (local V100) | the V100 limit case in five runs | report: analysis (V100) |

Analysis: `script/analyze_final.py` (step 5), `analyze_study.py` (step 4+),
`analyze_extcmp.py` (step 9), `analyze_step10.py` and `analyze_step10_c1.py`
(step 10), `analyze_step13.py` (step 13: medians, spreads and the comparison
with the earlier runs; its `median/` output feeds `analyze_study.py`); each
prints Markdown tables and writes the `.dat` files of the figures.
