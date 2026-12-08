# Scripts

Job scripts run on the class server through SLURM; the usage line at the top
of each gives the exact `srun` command, and the outputs go to `results/` there
(copied to `data/`, see `data/README.md`). Analysis and figure scripts run
locally with the Python standard library, pdflatex and pdftoppm (poppler).

The commands in the job scripts are kept as they ran, so they name the
implementations by the identifiers v1 to v6 (`--methods v4:8`, `--variants 2`):
v1 Pairwise, v2 Levelwise, v3 Fused-7, v4 Fused-8, v5 Fused-CRT, v6 Hybrid.
The drivers accept these and the names (`fused-8:8`) alike and print the names;
the analysis scripts read both labels and show the names.

## Setup

| script | does |
|---|---|
| `get_openblas.sh` | builds OpenBLAS 0.3.34 with LAPACK into `ext/openblas` (host baselines) |
| `get_extlibs.sh` | builds ozIMMU (orig, EF, H) and GEMMul8 into `ext/` at fixed commits, then `bin/extcmp_*` |

## Measurements, by step

| step | script | data |
|---|---|---|
| 1 | `run_bench.sh` | `data/step1_*` |
| 4 | `run_check.sh`, `run_perf.sh`, `run_acc.sh`, `run_profile.sh`, `run_all.sh` | `data/step4` |
| 4+ | `run_study.sh`, `run_profile_study.sh`, `run_bias.sh`, `run_cpu.sh` | `data/step4plus` |
| 5 | `run_final.sh`, `run_chol.sh`, `run_padding.sh`, `run_cpu.sh`; `run_v100.sh` (local V100) | `data/step5` |
| 9 | `run_extcmp.sh` | `data/step9` |
| 10 | `run_crt_dev.sh` (development rounds), `run_crt.sh`, `run_choice.sh` (automatic choices with the faster probe) | `data/step10` |
| 13 | `run_timings.sh` (five interleaved runs of every timing in the report); `run_v100.sh` (local V100) | `data/step13` |

## Analysis and figures

| script | input | output |
|---|---|---|
| `prepare_plots.py` | `data/step4`, `data/step1_*` | `.dat` files of the study figures |
| `analyze_study.py` | `data/step4plus`; the Step 13 medians (`docs/figures/data/step13/median`) | time model and study tables (`study_tables.md`, `step13_study_tables.md`) |
| `analyze_final.py` | `data/step5`; host DGEMM and copies from `data/step13` | final GEMM, accuracy and Cholesky tables (`fin_*`, `chol_*`) |
| `analyze_extcmp.py` | `data/step9` | comparison tables |
| `analyze_step10.py`, `analyze_step10_c1.py` | `data/step10` | Fused-CRT and Hybrid tables |
| `analyze_step13.py` | `data/step13` and the earlier steps | medians with min and max, change against the earlier runs, accuracy identity, GPU clocks per job, spread of all five-run GEMM timings by size (`step13_tables.md`); `step13/median/` for `analyze_study.py` |
| `make_figures.sh` | the above | `docs/figures/*.pdf`, `*.png` from `figures/fig_*.tex` (pgfplots; `figures/style.tex` holds the colors) |
