## Raw cuBLAS rates, m = n = k = 8192 (TFLOPS or TOPS, median [min, max] of runs)

| GPU | kind | runs | rate | spread | earlier (one run) | change |
|---|---|---|---|---|---|---|
| TITAN RTX | dgemm | 5 | 0.538 [0.533, 0.546] | 2.4% | 0.537 | +0.2% |
| TITAN RTX | hgemm | 5 | 90.507 [89.746, 92.530] | 3.1% | 91.417 | -1.0% |
| TITAN RTX | igemm_nn | 5 | 55.186 [52.207, 57.216] | 9.1% | 56.963 | -3.1% |
| TITAN RTX | igemm_tn | 5 | 162.039 [159.919, 162.331] | 1.5% | 164.499 | -1.5% |
| TITAN RTX | sgemm | 5 | 14.013 [13.593, 14.550] | 6.8% | 14.360 | -2.4% |
| V100 | dgemm | 5 | 7.631 [7.628, 7.632] | 0.1% | 7.644 | -0.2% |
| V100 | hgemm | 5 | 89.157 [88.572, 89.384] | 0.9% | 89.922 | -0.9% |
| V100 | igemm_nn | 5 | 59.924 [59.833, 60.055] | 0.4% | 60.073 | -0.2% |
| V100 | igemm_tn | 5 | 58.297 [57.485, 58.509] | 1.8% | 57.623 | +1.2% |
| V100 | sgemm | 5 | 14.378 [14.330, 14.397] | 0.5% | 14.467 | -0.6% |

## Automatic choice, n = 4096 (ozgemm auto: choice and probe ms; median [min, max])

| phi | method | S or N (all runs) | probe ms | earlier probe ms (one run) |
|---|---|---|---|---|
| 0.5 | auto_b8 | 7 | 2.88 [2.86, 2.88] | 2.78 |
| 0.5 | auto_mod | 13 | 4.65 [4.43, 5.76] | 5.76 |
| 0.5 | auto_s7 | 8 | 2.77 [2.76, 2.78] | 2.69 |
| 1 | auto_b8 | 8 | 2.85 [2.83, 2.90] | 2.75 |
| 1 | auto_mod | 14 | 4.72 [4.54, 4.75] | 5.86 |
| 1 | auto_s7 | 9 | 2.76 [2.73, 2.78] | 2.67 |
| 2 | auto_b8 | 10 | 2.87 [2.86, 2.88] | 2.78 |
| 2 | auto_mod | 15 | 4.75 [4.73, 6.00] | 6.01 |
| 2 | auto_s7 | 11 | 2.76 [2.76, 2.78] | 2.73 |
| 4 | auto_b8 | 12 | 2.86 [2.85, 2.88] | 2.79 |
| 4 | auto_mod | 20 | 6.09 [4.70, 6.18] | 4.71 |
| 4 | auto_s7 | 13 | 2.75 [2.69, 2.79] | 2.72 |

## Time per call with the automatic choice, n = 4096, inputs of acc (extcmp perf, seed 1234; TFLOPS median [min, max])

| phi | method | S (Hybrid: -N for Fused-CRT) | TFLOPS | spread | earlier S, TFLOPS (one run, seed 42) |
|---|---|---|---|---|---|
| 0.5 | auto | 7 | 4.39 [4.33, 4.45] | 2.9% | 7, 4.53 |
| 0.5 | dgemm | 0 | 0.53 [0.53, 0.54] | 1.6% | 0, 0.55 |
| 0.5 | ozimmu_ef:auto=1.5 | 9 | 2.16 [2.15, 2.20] | 2.2% | 9, 2.19 |
| 0.5 | ozimmu_h:auto=1.5 | 9 | 1.92 [1.91, 1.95] | 2.4% | 9, 1.94 |
| 0.5 | ozimmu_orig:auto=1.5 | 9 | 1.72 [1.72, 1.75] | 2.0% | 9, 1.74 |
| 0.5 | Fused-CRT:auto | 13 | 5.27 [5.25, 5.29] | 0.8% | 13, 5.35 |
| 0.5 | Hybrid:auto | -13 | 5.21 [5.16, 5.27] | 2.2% | -13, 5.39 |
| 1 | auto | 8 | 3.81 [3.75, 3.85] | 2.6% | 8, 3.93 |
| 1 | dgemm | 0 | 0.54 [0.53, 0.54] | 1.6% | 0, 0.55 |
| 1 | ozimmu_ef:auto=1.5 | 9 | 2.17 [2.13, 2.20] | 3.1% | 9, 2.19 |
| 1 | ozimmu_h:auto=1.5 | 9 | 1.92 [1.91, 1.93] | 1.3% | 9, 1.93 |
| 1 | ozimmu_orig:auto=1.5 | 9 | 1.72 [1.71, 1.73] | 1.2% | 9, 1.74 |
| 1 | Fused-CRT:auto | 14 | 4.96 [4.94, 4.96] | 0.5% | 14, 4.92 |
| 1 | Hybrid:auto | -14 | 4.95 [4.89, 4.97] | 1.7% | -14, 5.07 |
| 2 | auto | 10 | 2.44 [2.42, 2.45] | 1.5% | 10, 2.53 |
| 2 | dgemm | 0 | 0.54 [0.54, 0.54] | 0.6% | 0, 0.55 |
| 2 | ozimmu_ef:auto=1.5 | 10 | 1.87 [1.86, 1.89] | 1.8% | 10, 1.86 |
| 2 | ozimmu_h:auto=1.5 | 10 | 1.66 [1.65, 1.68] | 2.0% | 10, 1.68 |
| 2 | ozimmu_orig:auto=1.5 | 10 | 1.47 [1.46, 1.47] | 1.0% | 10, 1.47 |
| 2 | Fused-CRT:auto | 15 | 4.68 [4.66, 4.68] | 0.6% | 15, 4.74 |
| 2 | Hybrid:auto | -15 | 4.67 [4.66, 4.67] | 0.4% | -15, 4.76 |
| 4 | auto | 12 | 1.80 [1.79, 1.81] | 0.9% | 12, 1.83 |
| 4 | dgemm | 0 | 0.54 [0.54, 0.54] | 0.0% | 0, 0.55 |
| 4 | ozimmu_ef:auto=1.5 | 0 | 0.52 [0.51, 0.52] | 1.5% | 0, 0.52 |
| 4 | ozimmu_h:auto=1.5 | 0 | 0.52 [0.51, 0.52] | 1.6% | 0, 0.52 |
| 4 | ozimmu_orig:auto=1.5 | 0 | 0.52 [0.51, 0.52] | 1.6% | 0, 0.52 |
| 4 | Fused-CRT:auto | 20 | 3.68 [3.68, 3.69] | 0.4% | 19, 3.88 |
| 4 | Hybrid:auto | -20 | 3.66 [3.63, 3.69] | 1.7% | -19, 3.92 |

## Accuracy repeated once: identical to the earlier runs?

- acc_orig.csv: 132 rows identical, 0 differ
- acc_h.csv: 52 rows identical, 0 differ
- acc_v4.csv: 32 rows identical, 0 differ

## Blocked Cholesky (nb = 512; seconds median [min, max] of runs)

| n | method | runs | seconds | spread | x cuSOLVER | probe s | update s | potrf + trsm s | S max | backward error | earlier median | change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8192 | Hybrid:auto+inv | 5 | 0.108 [0.107, 0.113] | 5.5% | 3.41 | 0.011 | 0.034 | 0.062 | 18 | 1.081e-15 | 0.107 (3) | +0.8% |
| 8192 | Fused-8:auto+inv | 5 | 0.112 [0.108, 0.120] | 11.3% | 3.30 | 0.007 | 0.039 | 0.063 | 10 | 5.298e-16 | 0.111 (6) | +1.0% |
| 8192 | Fused-CRT:14 | 5 | 0.116 [0.116, 0.123] | 6.4% | 3.19 | 0.000 | 0.037 | 0.079 | 14 | 1.085e-15 | 0.116 (3) | -0.1% |
| 8192 | Fused-8:auto | 5 | 0.124 [0.123, 0.126] | 1.8% | 2.97 | 0.007 | 0.038 | 0.080 | 7 | 5.375e-16 | 0.126 (6) | -1.2% |
| 8192 | Hybrid:auto | 5 | 0.127 [0.123, 0.133] | 7.8% | 2.92 | 0.011 | 0.033 | 0.079 | 14 | 1.085e-15 | 0.124 (3) | +2.3% |
| 8192 | gemmul8f:14 | 5 | 0.146 [0.145, 0.149] | 2.3% | 2.53 | 0.000 | 0.067 | 0.079 | 14 | 5.487e-16 | 0.146 (6) | +0.1% |
| 8192 | cusolver | 5 | 0.369 [0.366, 0.369] | 0.8% | 1.00 | nan | nan | nan |  | 3.400e-16 | 0.367 (3) | +0.7% |
| 8192 | native | 5 | 0.401 [0.399, 0.402] | 0.7% | 0.92 | 0.000 | 0.322 | 0.079 | 0 | 3.536e-16 | 0.399 (6) | +0.6% |
| 8192 | cpu | 5 | 0.454 [0.453, 0.457] | 1.0% | 0.81 | nan | nan | nan |  | 3.037e-16 | 0.453 (1) | +0.3% |
| 16384 | Hybrid:auto+inv | 5 | 0.520 [0.519, 0.521] | 0.5% | 5.43 | 0.064 | 0.294 | 0.162 | 19 | nan | 0.517 (3) | +0.6% |
| 16384 | Fused-8:auto+inv | 5 | 0.554 [0.550, 0.556] | 1.0% | 5.10 | 0.045 | 0.337 | 0.173 | 10 | nan | 0.560 (6) | -1.0% |
| 16384 | Fused-CRT:14 | 5 | 0.574 [0.572, 0.574] | 0.3% | 4.93 | 0.000 | 0.297 | 0.279 | 14 | nan | 0.571 (3) | +0.4% |
| 16384 | Hybrid:auto | 5 | 0.627 [0.625, 0.627] | 0.3% | 4.51 | 0.063 | 0.285 | 0.280 | 14 | nan | 0.623 (3) | +0.6% |
| 16384 | Fused-8:auto | 5 | 0.654 [0.652, 0.655] | 0.5% | 4.32 | 0.045 | 0.323 | 0.286 | 8 | nan | 0.657 (6) | -0.4% |
| 16384 | gemmul8f:14 | 5 | 0.800 [0.798, 0.800] | 0.3% | 3.54 | 0.000 | 0.530 | 0.271 | 14 | nan | 0.804 (6) | -0.6% |
| 16384 | ozimmu_h:8/lower | 5 | 2.054 [2.035, 2.063] | 1.4% | 1.38 | 0.000 | 1.776 | 0.282 | 8 | nan | 2.055 (2) | -0.0% |
| 16384 | ozimmu_ef:9/lower | 5 | 2.263 [2.230, 2.269] | 1.7% | 1.25 | 0.000 | 1.975 | 0.290 | 9 | nan | 2.261 (3) | +0.1% |
| 16384 | cpu | 5 | 2.709 [2.692, 2.727] | 1.3% | 1.04 | nan | nan | nan |  | nan | 2.703 (1) | +0.2% |
| 16384 | cusolver | 5 | 2.827 [2.805, 2.851] | 1.6% | 1.00 | nan | nan | nan |  | nan | 2.826 (3) | +0.1% |
| 16384 | native | 5 | 2.938 [2.908, 2.941] | 1.1% | 0.96 | 0.000 | 2.693 | 0.269 | 0 | nan | 2.920 (6) | +0.6% |
| 16384 | ozimmu_orig:9/lower | 5 | 3.948 [3.912, 3.957] | 1.1% | 0.72 | 0.000 | 3.670 | 0.287 | 9 | nan | 3.935 (3) | +0.3% |

## OpenBLAS DGEMM (GFLOPS median [min, max])

| n | threads | runs | GFLOPS | spread | earlier median | change |
|---|---|---|---|---|---|---|
| 1024 | 32 | 5 | 689.3 [639.7, 692.0] | 7.6% | 650.2 | +6.0% |
| 2048 | 32 | 5 | 705.2 [700.8, 733.1] | 4.6% | 710.8 | -0.8% |
| 4096 | 32 | 5 | 748.0 [747.8, 749.2] | 0.2% | 749.7 | -0.2% |
| 8192 | 32 | 5 | 754.3 [752.9, 757.3] | 0.6% | 749.9 | +0.6% |
| 16384 | 32 | 5 | 763.5 [760.0, 764.9] | 0.6% | 760.8 | +0.4% |
| 4096 | 1 | 5 | 29.6 [27.7, 30.6] | 9.7% | 30.5 | -2.9% |

## Study runs (spread over five runs; medians in median/ for analyze_study.py)

- study_k.csv: 20 configurations, runs 5, spread median 1.5%, max 14.5%
- study_slices.csv: 21 configurations, runs 5, spread median 1.5%, max 8.3%
- ablation.csv: 12 configurations, runs 5, spread median 1.0%, max 3.9%
- xfer.csv: 5 configurations, runs 5, spread median 0.6%, max 3.9%

## GPU during the jobs (1 s samples with power > 100 W)

| job (parts, runs) | samples | SM clock MHz median [min, max] | power cap active | max C |
|---|---|---|---|---|
| chol_1_2_3_4_5 | 366 | 1875 [1350, 1905] | 12% | 79 |
| cpu_1_2_3_4_5 | 52 | 1920 [1905, 1935] | 0% | 64 |
| libauto_1_2_3_4_5 | 140 | 1770 [1350, 1920] | 32% | 73 |
| ozchol_1_2_3_4_5 | 97 | 1785 [1635, 1890] | 21% | 86 |
| rates_auto_acc_1_2_3_4_5 | 258 | 1792 [1350, 1935] | 50% | 75 |
| study_1_2_3_4_5 | 344 | 1605 [1350, 1920] | 88% | 80 |

## V100 (five runs)

- dgemm S=0 n=8192: 7.19 [7.19, 7.22] TFLOPS
- Levelwise S=7 n=8192: 2.02 [2.01, 2.03] TFLOPS
- Levelwise S=8 n=8192: 1.58 [1.57, 1.58] TFLOPS
- Levelwise-b8 S=7 n=8192: 2.02 [2.01, 2.02] TFLOPS
- Levelwise-b8 S=8 n=8192: 1.58 [1.58, 1.58] TFLOPS
- chol n=4096 cusolver: 0.009 [0.009, 0.009] s, 5 runs, 1.00 x cuSOLVER
- chol n=4096 native: 0.009 [0.009, 0.009] s, 5 runs, 1.00 x cuSOLVER
- chol n=4096 Levelwise-b8:auto: 0.031 [0.031, 0.031] s, 5 runs, 0.30 x cuSOLVER
- chol n=4096 Levelwise-b8:8: 0.036 [0.036, 0.036] s, 5 runs, 0.26 x cuSOLVER
- chol n=4096 Levelwise:auto: 0.037 [0.037, 0.037] s, 5 runs, 0.25 x cuSOLVER
- chol n=4096 Levelwise-b8:auto+inv: 0.042 [0.042, 0.042] s, 5 runs, 0.22 x cuSOLVER
- chol n=8192 native: 0.040 [0.040, 0.040] s, 5 runs, 1.02 x cuSOLVER
- chol n=8192 cusolver: 0.041 [0.040, 0.041] s, 5 runs, 1.00 x cuSOLVER
- chol n=8192 Levelwise-b8:auto: 0.216 [0.216, 0.216] s, 5 runs, 0.19 x cuSOLVER
- chol n=8192 Levelwise-b8:auto+inv: 0.260 [0.260, 0.260] s, 5 runs, 0.16 x cuSOLVER
- chol n=8192 Levelwise-b8:8: 0.260 [0.260, 0.260] s, 5 runs, 0.16 x cuSOLVER
- chol n=8192 Levelwise:auto: 0.266 [0.266, 0.266] s, 5 runs, 0.15 x cuSOLVER

## Spread (max - min) / median over the runs

- auto: 28 configurations, median 1.6%, max 3.1%
- chol: 21 configurations, median 1.1%, max 11.3%
- cpu: 6 configurations, median 2.6%, max 9.7%
- probe: 12 configurations, median 2.1%, max 28.5%
- rates: 10 configurations, median 1.6%, max 9.1%
- study: 58 configurations, median 1.4%, max 14.5%

## Spread of the five-run GEMM timings by size ((max - min) / median)

| files | n <= 2048: configurations, median, max | n >= 4096: configurations, median, max |
|---|---|---|
| all (step5, step9, step10, step10/c1, step13) | 50, 3.2%, 29.5% | 367, 1.5%, 15.1% |
| step5/perf_sizes.csv (Figure 1) | 18, 7.8%, 29.5% | 27, 1.3%, 9.2% |
