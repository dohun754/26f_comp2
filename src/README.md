# FP64 GEMM emulation on INT8 Tensor Cores (Ozaki scheme)

`C = alpha * A * op(B) + beta * C` (op(B) = B or B^T) and the lower-triangle
update `C = alpha * A * A^T + beta * C` in double precision, computed with
INT8 Tensor Core products on Turing (sm_75) GPUs such as the TITAN RTX, with
Ozaki scheme I (slices) or scheme II (moduli), and a blocked Cholesky
factorization that uses the emulated update.

## Files

| File | Content |
|---|---|
| `ozaki.h` | Public interface: `oz_alloc`, `oz_reshape`, `oz_split`, `oz_dgemm`, `oz_dsyrk`, `oz_choose_slices`, `oz_choose_moduli`, `oz_choose_scheme`, `oz_free` |
| `ozaki.cu` | Scaling and slicing kernels, the FP16 bound GEMM of the automatic choice, Pairwise and Levelwise products via `cublasGemmEx`, FP64 accumulation |
| `ozaki_fused.cu` | Fused-7, Fused-8: fused `mma.sync.m8n8k16` kernels (all slice pairs, epilogue in the kernel) |
| `ozaki_mod.cu` | Fused-CRT (scheme II): row and column norms, residues, the fused kernel with the Chinese-remainder reconstruction in the epilogue, automatic N; the choice of Hybrid and its time model |
| `chol.h/.cu` | Blocked right-looking Cholesky: cuSOLVER `dpotrf` on diagonal blocks, `cublasDtrsm` panels, native or emulated trailing updates |
| `testutil.h/.cu` | Test matrices (general, SPD), compensated (Dot2) reference GEMM, error metrics, Cholesky backward error, OpenMP CPU DGEMM |
| `ozgemm.cu` | Driver: self-tests, accuracy sweep, timing, slice choice, Cholesky, host baselines, copies |
| `extcmp.cu`, `ozimmu_nohook.cu` | Comparison driver: our methods next to ozIMMU (orig, EF, H; one binary each) and GEMMul8, with the same inputs, reference and timing |
| `args.h` | Command-line parsing shared by the drivers, variant names |
| `bench_gemm.cu` | Raw cuBLAS throughput (DGEMM, SGEMM, FP16 and INT8 Tensor Core GEMM) |
| `common.h` | Error-check macros, GPU timer, device info |

## Variants

| Variant | `OzVariant` | Products | FP64 passes | Notes |
|---|---|---|---|---|
| Pairwise | `OZ_PAIRWISE` (1) | one INT8 GEMM per slice pair, S(S+1)/2 calls | S(S+1)/2 | reference emulation (the structure of ozIMMU) |
| Levelwise | `OZ_LEVELWISE` (2) | one INT8 GEMM per level, slices concatenated along k, S calls | S | same products, larger GEMMs; 7-bit or balanced 8-bit slices (`enc`) |
| Fused-7 | `OZ_FUSED_7` (3) | one custom kernel, signed 7-bit slices | 0 (FP64 epilogue) | needs sm_75 or newer |
| Fused-8 | `OZ_FUSED_8` (4) | one custom kernel, balanced 8-bit slices | 0 (exact integer epilogue) | needs sm_75 or newer |
| Fused-CRT | `OZ_FUSED_CRT` (5) | one custom kernel, N moduli (scheme II) | 0 (Chinese-remainder reconstruction in the epilogue) | 2 <= N <= 20; sm_75 or newer (a slow functional path on sm_70) |
| Hybrid | `OZ_HYBRID` (6) | Fused-8 or Fused-CRT, whichever the time model predicts faster | | callers only (`oz_choose_scheme`, `chol`, drivers) |

The drivers take the names in lower case (`pairwise`, `levelwise`,
`fused-7`, `fused-8`, `fused-crt`, `hybrid`; `-b8` selects balanced 8-bit
slices for Pairwise and Levelwise) and print them in their output. They also
take the numbers, written `v1` ... `v6` (`v2b8` for `levelwise-b8`) in the
scripts and data recorded before the variants were named; `v4:8` and
`fused-8:8` run the same code.

`S` (number of slices) sets the accuracy: 7S bits for 7-bit slices, 8S - 2
bits plus rounding for balanced 8-bit slices (Fused-8, or Pairwise and Levelwise with
`enc = OZ_ENC_B8`). `oz_choose_slices` picks the smallest `S` whose a
priori truncation bound is below the DGEMM bound `k u (|A||B|)` for every entry
(one FP16 Tensor Core GEMM gives a lower bound of `|A||B|`), or returns 0
for a fallback to `cublasDgemm` (and `min(3, smax)` when A or B is all zero:
any S is then exact). For Fused-CRT, `N` (number of moduli) plays the
role of `S`; `oz_choose_moduli` applies the same condition to the scheme II
bound (truncation of the scaled rows and columns plus the rounding of the
96-bit reconstruction weights), and `oz_choose_scheme` returns Fused-8 or Fused-CRT with
`S` or `N` from one probe.

## Build

```
make                                          # TITAN RTX, CUDA 13.0 (default)
make CUDA=/usr/local/cuda-11.8 ARCH=sm_70     # V100: Pairwise, Levelwise and a functional Fused-CRT path
make ext                                      # bin/extcmp_{orig,ef,h}; needs ../ext from
                                              # ../script/get_extlibs.sh (fixed commits)
make clean                                    # removes the executables
make PTXAS="-Xptxas -warn-spills"             # also lists the kernels that spill registers
```

The host baselines (DGEMM, LAPACK `dpotrf`) link OpenBLAS when
`../ext/openblas` exists (`bash ../script/get_openblas.sh` builds it there).
The driver also links cuSOLVER.

Binaries go to `../bin`.

## Run

```
../bin/ozgemm help                                    # the modes (extcmp_* help: also the methods)
../bin/ozgemm check [--only fused-crt]                # self-tests, prints PASS/FAIL
../bin/ozgemm acc  --n 4096 --phi 0.5,1,2,4 --slices 3,4,5,6,7,8,9,10 --variant levelwise
../bin/ozgemm perf --sizes 4096,8192 --slices 8 --variants levelwise,fused-7,fused-8 [--k 1024] [--tune T]
../bin/ozgemm auto --n 4096 --phi 0.5,1,2,4           # automatic S, error and time
../bin/ozgemm chol --sizes 8192 --nb 512 --methods cusolver,native,fused-8:auto,hybrid:auto+inv
                                                      # blocked Cholesky (also: cpu, fused-crt:14,
                                                      # levelwise-b8:auto; +inv emulates the panel solve)
../bin/ozgemm cpu  --sizes 2048,4096 --threads 1,16,32  # OpenBLAS (and --omp 1)
../bin/ozgemm xfer                                    # PCIe copies, device bandwidth
../bin/ozgemm once --n 8192 --slices 8 --variant fused-7  # one call, for profilers
../bin/bench_gemm square | ksweep
../bin/extcmp_orig perf --sizes 8192 --k 512 --methods fused-8:8,fused-crt:14,hybrid:auto,ozimmu:9,gemmul8f:14
../bin/extcmp_orig acc  --n 4096 --methods dgemm,fused-crt:8-20,fused-crt:auto,gemmul8f:14
../bin/extcmp_h    chol --sizes 16384 --methods hybrid:auto+inv,ozimmu:8/lower,gemmul8f:14
```

On the class server, every run goes through SLURM, e.g.
`srun -p class2 -N 1 --gres=gpu:1 --mem=32G bash ../script/run_check.sh TAG`.
The scripts in `../script` write CSV files to `../results`.

## Library use

```c++
OzWorkspace ws;
oz_alloc(ws, m, n, k, /*S=*/8, OZ_FUSED_8);
oz_dgemm(handle, OZ_FUSED_8, ws, alpha, dA, m, dB, k, beta, dC, m);
oz_free(ws);

OzWorkspace wc;                               // scheme II, N chosen per call
oz_alloc(wc, m, n, k, /*Nmax=*/20, OZ_FUSED_CRT);
int N = oz_choose_moduli(handle, wc, dA, m, dB, k, 20);   // 0: use cublasDgemm
if (N) { oz_set_slices(wc, N); oz_dgemm(handle, OZ_FUSED_CRT, wc, alpha, dA, m, dB, k, beta, dC, m); }
oz_free(wc);

CholPlan p;                                   // A = L L^T, trailing updates
chol_plan(p, handle, n, lda, 512, true);      // by oz_dsyrk, S chosen per update
chol_factor(handle, p, dA);                   // queued, like cuBLAS calls
int info = chol_info(p);                      // waits; 0 or failing minor
chol_free(p);
```

`oz_tune` (see `ozaki.h`) switches kernel variants for ablations.

Limits: column-major, A not transposed, finite inputs (no Inf/NaN), and
`k <= 133,120` (k rounded up to a multiple of 64 must stay below the INT32
exactness limit 133,143; `k <= 131,008` for Pairwise and Levelwise with
balanced 8-bit slices, whose digits reach -128). Within that range, a level
whose concatenated inner dimension (Levelwise) or whose accumulators (Fused-7,
Fused-8) would exceed INT32 is split into several products automatically.
Fused-7 and Fused-8 support `3 <= S <= 10`. Fused-CRT needs `k <= 130,944`
(k rounded up to a multiple of 128 must stay below 131,071) and runs k in
ranges of 2048 added in FP64. `n <= 65,472`: the kernels that slice the
columns of B use one grid row per column.
