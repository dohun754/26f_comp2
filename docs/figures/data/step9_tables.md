## Accuracy (n = 4096, max |c - ref| / (|A||B|))

phi = 0.5, cuBLAS DGEMM 1.08e-15

| method | smallest S or N at DGEMM level | INT8 products | error there |
|---|---|---|---|
| this work, 8-bit slices | 8 | 36 | 2.28e-17 |
| this work, 7-bit slices | 8 | 36 | 9.56e-16 |
| ozIMMU | 9 | 45 | 1.12e-16 |
| ozIMMU-EF | 9 | 45 | 4.48e-17 |
| ozIMMU-H | 8 | 36 | 5.20e-16 |
| GEMMul8 fast | 14 | 14 | 6.42e-16 |
| GEMMul8 accurate | 14 | 14 | 7.01e-16 |

phi = 1, cuBLAS DGEMM 3.74e-15

| method | smallest S or N at DGEMM level | INT8 products | error there |
|---|---|---|---|
| this work, 8-bit slices | 8 | 36 | 4.49e-16 |
| this work, 7-bit slices | 9 | 45 | 4.29e-16 |
| ozIMMU | 9 | 45 | 1.72e-15 |
| ozIMMU-EF | 9 | 45 | 1.75e-15 |
| ozIMMU-H | 9 | 45 | 2.32e-16 |
| GEMMul8 fast | 14 | 14 | 2.05e-15 |
| GEMMul8 accurate | 14 | 14 | 2.84e-15 |

phi = 2, cuBLAS DGEMM 1.24e-14

| method | smallest S or N at DGEMM level | INT8 products | error there |
|---|---|---|---|
| this work, 8-bit slices | 9 | 45 | 1.65e-15 |
| this work, 7-bit slices | 10 | 55 | 4.28e-15 |
| ozIMMU | 11 | 66 | 1.11e-15 |
| ozIMMU-EF | 11 | 66 | 4.23e-16 |
| ozIMMU-H | 10 | 55 | 1.49e-15 |
| GEMMul8 fast | 16 | 16 | 4.27e-15 |
| GEMMul8 accurate | 16 | 16 | 9.17e-15 |

phi = 4, cuBLAS DGEMM 1.68e-14

| method | smallest S or N at DGEMM level | INT8 products | error there |
|---|---|---|---|
| this work, 8-bit slices | 11 | 66 | 6.67e-15 |
| this work, 7-bit slices | 13 | 91 | 4.17e-16 |
| ozIMMU | 13 | 91 | 1.48e-15 |
| ozIMMU-EF | 13 | 91 | 1.35e-15 |
| ozIMMU-H | 12 | 78 | 5.34e-15 |
| GEMMul8 fast | - | - | - |
| GEMMul8 accurate | - | - | - |

## Automatic choices (n = 4096)

| phi | method | S | max_ab | DGEMM max_ab | ratio |
|---|---|---|---|---|---|
| 0.5 | auto | 7 | 1.55e-15 | 1.08e-15 | 1.43 |
| 0.5 | ozimmu_ef:auto | 0 | 1.08e-15 | 1.08e-15 | 1.00 |
| 0.5 | ozimmu_ef:auto=1.5 | 9 | 4.48e-17 | 1.08e-15 | 0.04 |
| 0.5 | ozimmu_h:auto | 0 | 1.08e-15 | 1.08e-15 | 1.00 |
| 0.5 | ozimmu_h:auto=1.5 | 9 | 2.30e-17 | 1.08e-15 | 0.02 |
| 0.5 | ozimmu_orig:auto | 0 | 1.08e-15 | 1.08e-15 | 1.00 |
| 0.5 | ozimmu_orig:auto=1.5 | 9 | 1.12e-16 | 1.08e-15 | 0.10 |
| 1 | auto | 8 | 4.49e-16 | 3.74e-15 | 0.12 |
| 1 | ozimmu_ef:auto | 0 | 3.74e-15 | 3.74e-15 | 1.00 |
| 1 | ozimmu_ef:auto=1.5 | 9 | 1.75e-15 | 3.74e-15 | 0.47 |
| 1 | ozimmu_h:auto | 0 | 3.74e-15 | 3.74e-15 | 1.00 |
| 1 | ozimmu_h:auto=1.5 | 9 | 2.32e-16 | 3.74e-15 | 0.06 |
| 1 | ozimmu_orig:auto | 0 | 3.74e-15 | 3.74e-15 | 1.00 |
| 1 | ozimmu_orig:auto=1.5 | 9 | 1.72e-15 | 3.74e-15 | 0.46 |
| 2 | auto | 10 | 1.58e-16 | 1.24e-14 | 0.01 |
| 2 | ozimmu_ef:auto | 0 | 1.24e-14 | 1.24e-14 | 1.00 |
| 2 | ozimmu_ef:auto=1.5 | 10 | 1.35e-14 | 1.24e-14 | 1.09 |
| 2 | ozimmu_h:auto | 0 | 1.24e-14 | 1.24e-14 | 1.00 |
| 2 | ozimmu_h:auto=1.5 | 10 | 1.49e-15 | 1.24e-14 | 0.12 |
| 2 | ozimmu_orig:auto | 0 | 1.24e-14 | 1.24e-14 | 1.00 |
| 2 | ozimmu_orig:auto=1.5 | 10 | 1.35e-14 | 1.24e-14 | 1.09 |
| 4 | auto | 12 | 2.22e-16 | 1.68e-14 | 0.01 |
| 4 | ozimmu_ef:auto | 0 | 1.68e-14 | 1.68e-14 | 1.00 |
| 4 | ozimmu_ef:auto=1.5 | 0 | 1.68e-14 | 1.68e-14 | 1.00 |
| 4 | ozimmu_h:auto | 0 | 1.68e-14 | 1.68e-14 | 1.00 |
| 4 | ozimmu_h:auto=1.5 | 0 | 1.68e-14 | 1.68e-14 | 1.00 |
| 4 | ozimmu_orig:auto | 0 | 1.68e-14 | 1.68e-14 | 1.00 |
| 4 | ozimmu_orig:auto=1.5 | 0 | 1.68e-14 | 1.68e-14 | 1.00 |

## Throughput, m = n = k = 8192, phi = 0.5 (5 runs)

cuBLAS DGEMM 0.532 TFLOPS, error 1.06e-15

| method | S or N | INT8 products | TFLOPS (median) | spread | x DGEMM | error (n = 8192) |
|---|---|---|---|---|---|---|
| this work, 8-bit slices | 6 | 21 | 6.556 | 2.3% | 12.32 | 3.40e-13 |
| this work, 8-bit slices | 7 | 28 | 5.270 | 2.7% | 9.91 | 1.47e-15 |
| this work, 8-bit slices | 8 | 36 | 4.343 | 2.9% | 8.16 | 1.14e-17 |
| this work, 8-bit slices | 9 | 45 | 3.101 | 2.7% | 5.83 | 1.11e-17 |
| this work, 8-bit slices | 10 | 55 | 2.692 | 2.5% | 5.06 | 5.48e-18 |
| this work, 8-bit slices | 11 | 66 | 2.298 | 2.4% | 4.32 | 1.13e-17 |
| this work, 8-bit slices | 12 | 78 | 1.515 | 15.1% | 2.85 | 1.13e-17 |
| this work, 8-bit slices | 13 | 91 | 1.708 | 8.5% | 3.21 | 1.13e-17 |
| this work, 7-bit slices | 7 | 28 | 4.650 | 3.2% | 8.74 | 9.65e-14 |
| this work, 7-bit slices | 8 | 36 | 3.994 | 3.3% | 7.51 | 8.69e-16 |
| this work, 7-bit slices | 9 | 45 | 3.050 | 2.9% | 5.73 | 2.13e-17 |
| this work, 7-bit slices | 10 | 55 | 2.607 | 3.0% | 4.90 | 1.15e-17 |
| ozIMMU | 6 | 21 | 5.538 | 1.8% | 10.41 | 3.66e-11 |
| ozIMMU | 7 | 28 | 4.229 | 1.4% | 7.95 | 3.71e-13 |
| ozIMMU | 8 | 36 | 3.311 | 1.8% | 6.22 | 3.32e-15 |
| ozIMMU | 9 | 45 | 2.677 | 1.5% | 5.03 | 7.59e-17 |
| ozIMMU | 10 | 55 | 2.203 | 1.8% | 4.14 | 7.59e-17 |
| ozIMMU | 11 | 66 | 1.848 | 1.5% | 3.47 | 7.59e-17 |
| ozIMMU | 12 | 78 | 1.573 | 1.4% | 2.96 | 7.59e-17 |
| ozIMMU | 13 | 91 | 1.356 | 1.5% | 2.55 | 7.59e-17 |
| ozIMMU | 14 | 105 | 1.183 | 1.7% | 2.22 | 7.59e-17 |
| ozIMMU-EF | 6 | 21 | 6.450 | 2.3% | 12.12 | 3.66e-11 |
| ozIMMU-EF | 7 | 28 | 4.939 | 1.7% | 9.28 | 3.71e-13 |
| ozIMMU-EF | 8 | 36 | 3.912 | 1.5% | 7.35 | 3.32e-15 |
| ozIMMU-EF | 9 | 45 | 3.183 | 1.7% | 5.98 | 4.32e-17 |
| ozIMMU-EF | 10 | 55 | 2.637 | 1.6% | 4.96 | 4.32e-17 |
| ozIMMU-EF | 11 | 66 | 2.219 | 1.7% | 4.17 | 4.32e-17 |
| ozIMMU-EF | 12 | 78 | 1.901 | 2.0% | 3.57 | 4.32e-17 |
| ozIMMU-EF | 13 | 91 | 1.643 | 1.8% | 3.09 | 4.32e-17 |
| ozIMMU-EF | 14 | 105 | 1.440 | 1.6% | 2.71 | 4.32e-17 |
| ozIMMU-H | 6 | 21 | 5.905 | 2.2% | 11.10 | 6.04e-12 |
| ozIMMU-H | 7 | 28 | 4.564 | 1.8% | 8.58 | 4.98e-14 |
| ozIMMU-H | 8 | 36 | 3.604 | 1.2% | 6.77 | 3.81e-16 |
| ozIMMU-H | 9 | 45 | 2.953 | 1.9% | 5.55 | 2.23e-17 |
| ozIMMU-H | 10 | 55 | 2.462 | 2.0% | 4.63 | 2.23e-17 |
| ozIMMU-H | 11 | 66 | 2.086 | 6.4% | 3.92 | 2.23e-17 |
| ozIMMU-H | 12 | 78 | 1.786 | 5.7% | 3.36 | 2.23e-17 |
| ozIMMU-H | 13 | 91 | 1.539 | 4.8% | 2.89 | 2.23e-17 |
| ozIMMU-H | 14 | 105 | 1.353 | 3.6% | 2.54 | 2.23e-17 |
| GEMMul8 fast | 8 | 8 | 15.706 | 1.8% | 29.52 | 4.22e-09 |
| GEMMul8 fast | 9 | 9 | 13.979 | 2.1% | 26.28 | 2.72e-10 |
| GEMMul8 fast | 10 | 10 | 12.633 | 1.8% | 23.75 | 1.76e-11 |
| GEMMul8 fast | 11 | 11 | 11.606 | 3.4% | 21.82 | 2.03e-12 |
| GEMMul8 fast | 12 | 12 | 10.633 | 1.6% | 19.99 | 1.27e-13 |
| GEMMul8 fast | 13 | 13 | 9.790 | 2.1% | 18.40 | 8.28e-15 |
| GEMMul8 fast | 14 | 14 | 9.133 | 1.7% | 17.17 | 4.81e-16 |
| GEMMul8 fast | 15 | 15 | 8.539 | 2.2% | 16.05 | 2.30e-17 |
| GEMMul8 fast | 16 | 16 | 8.016 | 1.7% | 15.07 | 2.16e-17 |
| GEMMul8 fast | 17 | 17 | 7.549 | 2.0% | 14.19 | 1.12e-17 |
| GEMMul8 fast | 18 | 18 | 7.170 | 1.2% | 13.48 | 5.58e-18 |
| GEMMul8 fast | 19 | 19 | 6.819 | 1.0% | 12.82 | 5.45e-18 |
| GEMMul8 fast | 20 | 20 | 6.471 | 1.3% | 12.16 | 0.00e+00 |
| GEMMul8 accurate | 8 | 8 | 13.748 | 1.9% | 25.84 | 8.24e-09 |
| GEMMul8 accurate | 9 | 9 | 12.324 | 1.5% | 23.17 | 5.53e-10 |
| GEMMul8 accurate | 10 | 10 | 11.264 | 1.3% | 21.17 | 3.23e-11 |
| GEMMul8 accurate | 11 | 11 | 10.398 | 2.2% | 19.55 | 2.03e-12 |
| GEMMul8 accurate | 12 | 12 | 9.627 | 1.8% | 18.10 | 1.54e-13 |
| GEMMul8 accurate | 13 | 13 | 8.973 | 1.4% | 16.87 | 1.11e-14 |
| GEMMul8 accurate | 14 | 14 | 8.395 | 2.0% | 15.78 | 6.91e-16 |
| GEMMul8 accurate | 15 | 15 | 7.905 | 1.7% | 14.86 | 3.74e-17 |
| GEMMul8 accurate | 16 | 16 | 7.463 | 0.6% | 14.03 | 1.14e-17 |
| GEMMul8 accurate | 17 | 17 | 7.027 | 1.6% | 13.21 | 1.12e-17 |
| GEMMul8 accurate | 18 | 18 | 6.712 | 1.0% | 12.62 | 5.58e-18 |
| GEMMul8 accurate | 19 | 19 | 6.383 | 1.0% | 12.00 | 5.45e-18 |
| GEMMul8 accurate | 20 | 20 | 6.096 | 1.2% | 11.46 | 2.59e-21 |

## Speed at DGEMM accuracy (configuration from n = 4096, TFLOPS at n = 8192)

| phi | this work, 8-bit slices | this work, 7-bit slices | ozIMMU | ozIMMU-EF | ozIMMU-H | GEMMul8 fast | GEMMul8 accurate |
|---|---|---|---|---|---|---|---|
| 0.5 | 4.34 (8) | 3.99 (8) | 2.68 (9) | 3.18 (9) | 3.60 (8) | 9.13 (14) | 8.39 (14) |
| 1 | 4.34 (8) | 3.05 (9) | 2.68 (9) | 3.18 (9) | 2.95 (9) | 9.13 (14) | 8.39 (14) |
| 2 | 3.10 (9) | 2.61 (10) | 1.85 (11) | 2.22 (11) | 2.46 (10) | 8.02 (16) | 7.46 (16) |
| 4 | 2.30 (11) | not run (13) | 1.36 (13) | 1.64 (13) | 1.79 (12) | - | - |

## Throughput versus n (phi = 0.5, DGEMM accuracy, median TFLOPS)

| n | cuBLAS DGEMM | this work (Fused-8, S = 8) | ozIMMU (S = 9) | ozIMMU-EF (S = 9) | ozIMMU-H (S = 8) | GEMMul8 fast (N = 14) | GEMMul8 accurate (N = 14) | Fused-8 / best other |
|---|---|---|---|---|---|---|---|---|
| 1024 | 0.48 | 3.53 | 0.74 | 1.33 | 1.17 | 3.24 | 2.71 | 1.09 |
| 2048 | 0.51 | 3.64 | 1.16 | 1.62 | 1.65 | 5.40 | 4.71 | 0.67 |
| 4096 | 0.53 | 4.09 | 1.98 | 2.57 | 2.71 | 7.54 | 6.75 | 0.54 |
| 8192 | 0.53 | 4.29 | 2.66 | 3.15 | 3.57 | 9.07 | 8.36 | 0.47 |
| 16384 | 0.54 | 4.26 | 2.95 | 3.36 | 3.97 | 9.96 | 9.28 | 0.43 |

## Throughput versus k (phi = 0.5, DGEMM accuracy, median TFLOPS)

| k | cuBLAS DGEMM | this work (Fused-8, S = 8) | ozIMMU (S = 9) | ozIMMU-EF (S = 9) | ozIMMU-H (S = 8) | GEMMul8 fast (N = 14) | GEMMul8 accurate (N = 14) | Fused-8 / best other |
|---|---|---|---|---|---|---|---|---|
| 256 | 0.54 | 3.27 | 0.25 | 0.47 | 0.56 | 1.74 | 1.60 | 1.88 |
| 512 | 0.55 | 3.66 | 0.47 | 0.86 | 1.00 | 3.13 | 2.80 | 1.17 |
| 1024 | 0.55 | 4.07 | 0.83 | 1.42 | 1.65 | 4.68 | 4.27 | 0.87 |
| 2048 | 0.55 | 4.27 | 1.41 | 2.18 | 2.48 | 6.71 | 6.04 | 0.64 |
| 4096 | 0.53 | 4.36 | 2.11 | 2.80 | 3.16 | 8.32 | 7.60 | 0.52 |

## Automatic choices with their cost (n = 4096; TFLOPS include the choice)

| phi | method | S | TFLOPS | max_ab | / DGEMM max_ab |
|---|---|---|---|---|---|
| 0.5 | auto | 7 | 4.50 | 2.08e-15 | 2.52 |
| 0.5 | dgemm | 0 | 0.54 | 8.26e-16 | 1.00 |
| 0.5 | ozimmu_ef:auto=1.5 | 9 | 2.19 | 4.39e-17 | 0.05 |
| 0.5 | ozimmu_h:auto=1.5 | 9 | 1.94 | 2.27e-17 | 0.03 |
| 0.5 | ozimmu_orig:auto=1.5 | 9 | 1.74 | 1.11e-16 | 0.13 |
| 1 | auto | 8 | 3.88 | 4.11e-16 | 0.13 |
| 1 | dgemm | 0 | 0.54 | 3.09e-15 | 1.00 |
| 1 | ozimmu_ef:auto=1.5 | 9 | 2.19 | 1.57e-15 | 0.51 |
| 1 | ozimmu_h:auto=1.5 | 9 | 1.93 | 3.27e-16 | 0.11 |
| 1 | ozimmu_orig:auto=1.5 | 9 | 1.74 | 1.57e-15 | 0.51 |
| 2 | auto | 10 | 2.51 | 1.34e-16 | 0.01 |
| 2 | dgemm | 0 | 0.54 | 1.31e-14 | 1.00 |
| 2 | ozimmu_ef:auto=1.5 | 10 | 1.86 | 7.00e-15 | 0.54 |
| 2 | ozimmu_h:auto=1.5 | 10 | 1.68 | 1.38e-15 | 0.11 |
| 2 | ozimmu_orig:auto=1.5 | 10 | 1.47 | 7.01e-15 | 0.54 |
| 4 | auto | 12 | 1.81 | 2.22e-16 | 0.01 |
| 4 | dgemm | 0 | 0.54 | 1.64e-14 | 1.00 |
| 4 | ozimmu_ef:auto=1.5 | 0 | 0.52 | 1.64e-14 | 1.00 |
| 4 | ozimmu_h:auto=1.5 | 0 | 0.52 | 1.64e-14 | 1.00 |
| 4 | ozimmu_orig:auto=1.5 | 0 | 0.52 | 1.64e-14 | 1.00 |

## Blocked Cholesky (nb = 512, phi = 0.5, median of up to 3 runs)

| n | method | runs | seconds | spread | x cuSOLVER | update + choice s | backward error |
|---|---|---|---|---|---|---|---|
| 8192 | Fused-8:auto+inv | 3 | 0.111 | 3.5% | 3.33 | 0.048 | 5.3e-16 |
| 8192 | Fused-8:auto | 3 | 0.126 | 1.4% | 2.93 | 0.047 | 5.4e-16 |
| 8192 | gemmul8f:14 | 3 | 0.146 | 0.6% | 2.53 | 0.067 | 5.5e-16 |
| 8192 | gemmul8f:14+trsm | 3 | 0.146 | 2.2% | 2.53 | 0.067 | 5.5e-16 |
| 8192 | ozimmu_h:8/lower | 2 | 0.335 | 0.4% | 1.10 | 0.255 | 2.4e-16 |
| 8192 | ozimmu_ef:9/lower | 3 | 0.361 | 0.2% | 1.03 | 0.280 | 1.8e-16 |
| 8192 | cusolver | 3 | 0.370 | 2.7% | 1.00 | nan | 3.4e-16 |
| 8192 | native | 3 | 0.402 | 0.8% | 0.92 | 0.323 | 3.5e-16 |
| 8192 | ozimmu_h:8 | 2 | 0.418 | 0.0% | 0.89 | 0.337 | 2.4e-16 |
| 8192 | ozimmu_ef:9 | 3 | 0.467 | 0.1% | 0.79 | 0.385 | 1.8e-16 |
| 8192 | ozimmu_orig:9/lower | 3 | 0.588 | 0.1% | 0.63 | 0.509 | 2.1e-16 |
| 8192 | ozimmu_orig:9 | 3 | 0.804 | 0.3% | 0.46 | 0.726 | 2.1e-16 |
| 16384 | Fused-8:auto+inv | 3 | 0.568 | 0.3% | 4.96 | 0.396 | nan |
| 16384 | Fused-8:auto | 3 | 0.666 | 0.4% | 4.23 | 0.384 | nan |
| 16384 | gemmul8f:14+trsm | 3 | 0.811 | 0.1% | 3.48 | 0.538 | nan |
| 16384 | gemmul8f:14 | 3 | 0.811 | 0.2% | 3.47 | 0.538 | nan |
| 16384 | ozimmu_h:8/lower | 2 | 2.055 | 0.2% | 1.37 | 1.785 | nan |
| 16384 | ozimmu_ef:9/lower | 3 | 2.261 | 0.1% | 1.25 | 1.989 | nan |
| 16384 | cusolver | 3 | 2.818 | 1.5% | 1.00 | nan | nan |
| 16384 | native | 3 | 2.905 | 0.3% | 0.97 | 2.676 | nan |
| 16384 | ozimmu_h:8 | 2 | 2.946 | 0.1% | 0.96 | 2.670 | nan |
| 16384 | ozimmu_ef:9 | 3 | 3.411 | 0.1% | 0.83 | 3.134 | nan |
| 16384 | ozimmu_orig:9/lower | 3 | 3.935 | 0.1% | 0.72 | 3.670 | nan |
| 16384 | ozimmu_orig:9 | 3 | 6.217 | 0.0% | 0.45 | 5.952 | nan |

## Kernel time of one call by kind (nsys, m = n = 8192)

| k | method | INT8 products | total ms | INT8 ms | ms per product | accumulation ms | splitting ms | other ms | outside INT8 |
|---|---|---|---|---|---|---|---|---|---|
| 8192 | gemmul8f:14 | 14 | 129.9 | 102.6 | 7.33 | 10.2 | 17.1 | 0.0 | 21% |
| 8192 | ozimmu_ef:9 | 45 | 365.5 | 327.2 | 7.27 | 23.8 | 14.5 | 0.0 | 10% |
| 8192 | ozimmu_h:8 | 36 | 332.7 | 263.8 | 7.33 | 21.5 | 47.4 | 0.0 | 21% |
| 8192 | ozimmu_orig:9 | 45 | 428.7 | 305.4 | 6.79 | 108.2 | 15.1 | 0.0 | 29% |
| 8192 | Fused-8:8 | 36 | 249.5 | 243.8 | 6.77 | 0.0 | 5.7 | 0.0 | 2% |
| 512 | gemmul8f:14 | 14 | 22.9 | 11.8 | 0.84 | 10.2 | 0.9 | 0.0 | 48% |
| 512 | ozimmu_ef:9 | 45 | 82.9 | 58.5 | 1.30 | 23.9 | 0.5 | 0.0 | 29% |
| 512 | ozimmu_h:8 | 36 | 71.3 | 46.4 | 1.29 | 21.4 | 3.5 | 0.0 | 35% |
| 512 | ozimmu_orig:9 | 45 | 149.3 | 41.1 | 0.91 | 107.7 | 0.5 | 0.0 | 72% |
| 512 | Fused-8:8 | 36 | 22.1 | 21.7 | 0.60 | 0.0 | 0.4 | 0.0 | 2% |

