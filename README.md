# FP64 GEMM on INT8 Tensor Cores (Ozaki schemes, TITAN RTX)

Computing for Data Science 2, Fall 2026, class project (Dohun Lee).

Double-precision GEMM emulated with INT8 Tensor Core products on Turing GPUs
(sm_75): fused kernels for Ozaki scheme I (balanced 8-bit slices, Fused-8) and
scheme II (moduli with the Chinese-remainder reconstruction in the kernel,
Fused-CRT), a per-call choice of the number of slices or moduli from a rigorous
error bound (Hybrid also picks the scheme), and a blocked Cholesky
factorization with emulated updates. On the TITAN RTX of the class server, at
the accuracy of cuBLAS DGEMM: about 6 TFLOPS at n = 8192 (11x cuBLAS DGEMM, 8x
OpenBLAS on 32 cores), 1.2-1.7x faster than ozIMMU and its improved versions,
up to 1.96x faster than GEMMul8 for k <= 1024 at m = n = 8192 (0.65x at
k = 8192), and a Cholesky factorization of order 16384 5.4x faster than
cuSOLVER and 1.5x faster than with GEMMul8 updates.

The slides of the final talk are `tex/slides/slides.pdf`.

## Layout

| Path | Content |
|---|---|
| `src/` | CUDA/C++ sources and `Makefile`; `src/README.md` documents the interface, the driver modes and the limits |
| `script/` | SLURM job scripts (`run_*.sh`), library builds (`get_openblas.sh`, `get_extlibs.sh`), analysis (`analyze_*.py`, `prepare_plots.py`), figure sources (`figures/`); `script/README.md` maps scripts to results |
| `data/` | Raw results per project step (`step1_*`, `step4`, `step4plus`, `step5`, `step9`, `step10`, `step13`); `data/README.md` describes each directory |
| `docs/figures/` | Figures and the tables generated from `data/` (`docs/figures/data/*.md`) |
| `tex/slides/` | LaTeX source and PDF of the slides |
| `bin/` | Executables (after `make`) |

The matrices are generated inside the drivers from fixed seeds; there are no
input files.

## Build

```
make -C src                                         # TITAN RTX, CUDA 13.0 (sm_75)
make -C src CUDA=/usr/local/cuda-11.8 ARCH=sm_70    # V100: Pairwise, Levelwise, functional Fused-CRT
bash script/get_openblas.sh                         # optional: OpenBLAS + LAPACK in ext/openblas
bash script/get_extlibs.sh                          # optional: ozIMMU (+EF, H) and GEMMul8 in ext/,
                                                    #   then bin/extcmp_{orig,ef,h} (make -C src ext)
```

## Run

On the class server every run goes through SLURM, for example:

```
srun -p class2 -N 1 --gres=gpu:1 --mem=32G bin/ozgemm check          # 194 self-tests
srun -p class2 -N 1 --gres=gpu:1 --mem=32G bin/ozgemm perf --sizes 8192 --slices 8 --variants levelwise,fused-7,fused-8
srun -p class2 -N 1 --gres=gpu:1 --mem=32G bin/ozgemm auto --n 4096 --phi 0.5,1,2,4
srun -p class2 -N 1 --gres=gpu:1 --mem=32G bin/ozgemm chol --sizes 8192 --methods cusolver,fused-8:auto,hybrid:auto+inv
srun -p class2 -N 1 --gres=gpu:1 --mem=32G bin/extcmp_orig perf --sizes 8192 --k 512 \
     --methods fused-8:8,fused-crt:14,hybrid:auto,ozimmu:9,gemmul8f:14
```

`src/README.md` lists all modes and options; `bin/ozgemm help` prints the modes.

## Implementations

| Name | What it does |
|---|---|
| Pairwise | scheme I, one cuBLAS INT8 GEMM per slice pair (the structure of ozIMMU) |
| Levelwise | scheme I, one cuBLAS INT8 GEMM per level (slices joined along k) |
| Fused-7 | scheme I, one fused kernel, signed 7-bit slices, FP64 epilogue |
| Fused-8 | scheme I, one fused kernel, balanced 8-bit slices, exact integer epilogue |
| Fused-CRT | scheme II, one fused kernel, Chinese-remainder reconstruction in the epilogue |
| Hybrid | Fused-8 or Fused-CRT per call, by a time model |

The drivers take these names in lower case (`fused-8:8`, `hybrid:auto`) and
print them. The job scripts and the recorded data in `data/` use the earlier
identifiers v1 to v6 in the order of this table (`v4:8` is `fused-8:8`, `v2b8`
is `levelwise-b8`; the recorded output label `oz_v2` is `levelwise`). The
drivers still accept the identifiers as input, and the analysis scripts read
both kinds of labels.

## Reproduce the report

| Script | Results |
|---|---|
| `script/run_bench.sh` | raw cuBLAS rates |
| `script/run_final.sh` (about 57 min) | scheme I: GEMM throughput versus n, S and k; time breakdowns |
| `script/run_chol.sh` (about 45 min) | scheme I: self-tests, accuracy, automatic S, Cholesky |
| `script/run_extcmp.sh` | comparison with ozIMMU (orig, EF, H) and GEMMul8 |
| `script/run_crt.sh`, `script/run_choice.sh` | Fused-CRT and Hybrid: accuracy, automatic N, throughput versus n and k, Cholesky, equal-accuracy grid |
| `script/run_cpu.sh` (whole node, `-c 64`) | OpenBLAS DGEMM and LAPACK DPOTRF baselines |
| `script/run_study.sh`, `run_profile_study.sh`, `run_bias.sh` | time model, kernel shapes, ablation, Nsight Compute, encoding bias |
| `script/run_padding.sh` | row-stride padding test |
| `script/run_timings.sh` | the timings quoted in the report again in five interleaved runs (raw rates, automatic choice, Cholesky, CPU, time model, ablation, copies) |
| `script/run_v100.sh` | V100 limit case (local machine) |
| `script/make_figures.sh` | figures and tables from `data/` (local) |

The usage line at the top of each script gives the exact `srun` command; every
job fits the one-hour limit of the partition. The scripts write to `results/`;
the copies used in the report are in `data/`.
