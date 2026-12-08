## Accuracy (n = 4096, max |c - ref| / (|A||B|))

| phi | DGEMM | Fused-CRT: smallest N at DGEMM level (error) | GEMMul8 fast N = 14 | auto (Fused-8/Levelwise): S, error | Fused-CRT:auto: N, error | Hybrid:auto: choice, error |
|---|---|---|---|---|---|---|
| 0.5 | 1.08e-15 | 14 (7.01e-16) | 6.42e-16 | S=7, 1.55e-15 | N=13, 1.15e-14 | Fused-CRT N=13, 1.15e-14 |
| 1 | 3.74e-15 | 14 (2.05e-15) | 2.05e-15 | S=8, 4.49e-16 | N=14, 2.05e-15 | Fused-CRT N=14, 2.05e-15 |
| 2 | 1.24e-14 | 16 (6.42e-15) | 8.29e-13 | S=10, 1.58e-16 | N=15, 8.34e-14 | Fused-CRT N=15, 8.34e-14 |
| 4 | 1.68e-14 | - | 8.54e-08 | S=12, 2.22e-16 | N=20, 1.71e-14 | Fused-CRT N=20, 1.71e-14 |

## Automatic choices with their cost (n = 4096; TFLOPS include the choice)

| phi | method | S (Hybrid: -N for Fused-CRT) | TFLOPS | max_ab | / DGEMM max_ab |
|---|---|---|---|---|---|
| 0.5 | auto | 7 | 4.58 | 2.08e-15 | 2.52 |
| 0.5 | dgemm | 0 | 0.55 | 8.26e-16 | 1.00 |
| 0.5 | Fused-CRT:auto | 13 | 5.24 | 1.10e-14 | 13.33 |
| 0.5 | Hybrid:auto | -13 | 5.35 | 1.10e-14 | 13.33 |
| 1 | auto | 8 | 3.94 | 4.11e-16 | 0.13 |
| 1 | dgemm | 0 | 0.55 | 3.09e-15 | 1.00 |
| 1 | Fused-CRT:auto | 14 | 4.84 | 1.92e-15 | 0.62 |
| 1 | Hybrid:auto | -14 | 5.03 | 1.92e-15 | 0.62 |
| 2 | auto | 10 | 2.54 | 1.34e-16 | 0.01 |
| 2 | dgemm | 0 | 0.55 | 1.31e-14 | 1.00 |
| 2 | Fused-CRT:auto | 15 | 4.66 | 4.87e-14 | 3.73 |
| 2 | Hybrid:auto | -15 | 4.73 | 4.87e-14 | 3.73 |
| 4 | auto | 12 | 1.81 | 2.22e-16 | 0.01 |
| 4 | dgemm | 0 | 0.55 | 1.64e-14 | 1.00 |
| 4 | Fused-CRT:auto | 19 | 3.91 | 2.18e-13 | 13.35 |
| 4 | Hybrid:auto | -19 | 3.80 | 2.18e-13 | 13.35 |

## Throughput versus n (phi = 0.5, DGEMM accuracy, median TFLOPS of 5)

| n | cuBLAS DGEMM | Fused-8 (S = 8) | Fused-CRT (N = 14) | Hybrid (auto) | ozIMMU-H (S = 8) | GEMMul8 fast (N = 14) | Fused-CRT / Fused-8 | Fused-CRT / GEMMul8 | max spread |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | 0.48 | 3.49 | 3.00 | 2.47 | 1.17 | 3.25 | 0.86 | 0.92 | 24.8% |
| 2048 | 0.51 | 3.84 | 4.73 | 4.16 | 1.64 | 5.45 | 1.23 | 0.87 | 12.8% |
| 4096 | 0.53 | 4.09 | 5.60 | 5.12 | 2.70 | 7.51 | 1.37 | 0.75 | 3.9% |
| 8192 | 0.54 | 4.26 | 5.81 | 5.58 | 3.54 | 9.04 | 1.36 | 0.64 | 4.3% |
| 16384 | 0.54 | 4.25 | 5.93 | 5.49 | 4.00 | 9.90 | 1.40 | 0.60 | 9.1% |

## Throughput versus k (phi = 0.5, DGEMM accuracy, median TFLOPS of 5)

| k | cuBLAS DGEMM | Fused-8 (S = 8) | Fused-CRT (N = 14) | Hybrid (auto) | ozIMMU-H (S = 8) | GEMMul8 fast (N = 14) | Fused-CRT / Fused-8 | Fused-CRT / GEMMul8 | max spread |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.54 | 3.27 | 3.48 | 2.71 | 0.57 | 1.78 | 1.06 | 1.96 | 10.0% |
| 512 | 0.55 | 3.72 | 4.86 | 3.81 | 1.02 | 3.16 | 1.31 | 1.54 | 6.8% |
| 1024 | 0.55 | 4.09 | 5.61 | 4.68 | 1.67 | 4.75 | 1.37 | 1.18 | 2.7% |
| 2048 | 0.54 | 4.31 | 6.16 | 5.67 | 2.50 | 6.76 | 1.43 | 0.91 | 5.7% |
| 4096 | 0.52 | 4.37 | 6.14 | 5.72 | 3.18 | 8.38 | 1.40 | 0.73 | 2.3% |
| 8192 | 0.54 | 4.38 | 6.00 | 5.75 | 3.65 | 9.23 | 1.37 | 0.65 | 3.0% |

## Blocked Cholesky (nb = 512, phi = 0.5, median of up to 3 runs)

| n | method | runs | seconds | spread | x cuSOLVER | update + choice s | S | Fused-CRT calls | backward error |
|---|---|---|---|---|---|---|---|---|---|
| 8192 | Hybrid:auto+inv | 3 | 0.112 | 3.4% | 3.28 | 0.049 | 18 | 30 | 1.1e-15 |
| 8192 | Fused-8:auto+inv | 3 | 0.114 | 2.0% | 3.20 | 0.047 | 10 | 0 | 5.3e-16 |
| 8192 | Fused-CRT:14 | 3 | 0.115 | 3.1% | 3.18 | 0.036 | 14 | 0 | 1.1e-15 |
| 8192 | Fused-CRT:auto+inv | 3 | 0.115 | 3.4% | 3.18 | 0.050 | 18 | 0 | 1.1e-15 |
| 8192 | Fused-8:auto | 3 | 0.126 | 2.1% | 2.91 | 0.046 | 7 | 0 | 5.4e-16 |
| 8192 | Fused-CRT:auto | 3 | 0.128 | 0.8% | 2.87 | 0.049 | 14 | 0 | 1.1e-15 |
| 8192 | Hybrid:auto | 3 | 0.128 | 4.9% | 2.87 | 0.049 | 14 | 15 | 1.1e-15 |
| 8192 | gemmul8f:14 | 3 | 0.144 | 1.0% | 2.53 | 0.066 | 14 | 0 | 5.5e-16 |
| 8192 | cusolver | 3 | 0.366 | 1.3% | 1.00 | nan |  |  | 3.4e-16 |
| 8192 | native | 3 | 0.399 | 0.0% | 0.92 | 0.320 | 0 | 0 | 3.5e-16 |
| 16384 | Hybrid:auto+inv | 3 | 0.558 | 0.3% | 5.03 | 0.396 | 19 | 62 | nan |
| 16384 | Fused-CRT:auto+inv | 3 | 0.560 | 0.2% | 5.01 | 0.396 | 19 | 0 | nan |
| 16384 | Fused-CRT:14 | 3 | 0.564 | 0.2% | 4.97 | 0.293 | 14 | 0 | nan |
| 16384 | Fused-8:auto+inv | 3 | 0.565 | 0.1% | 4.96 | 0.395 | 10 | 0 | nan |
| 16384 | Hybrid:auto | 3 | 0.660 | 0.4% | 4.25 | 0.386 | 14 | 31 | nan |
| 16384 | Fused-CRT:auto | 3 | 0.661 | 0.5% | 4.24 | 0.387 | 14 | 0 | nan |
| 16384 | Fused-8:auto | 3 | 0.662 | 0.2% | 4.24 | 0.382 | 8 | 0 | nan |
| 16384 | gemmul8f:14 | 3 | 0.793 | 0.2% | 3.54 | 0.528 | 14 | 0 | nan |
| 16384 | cusolver | 3 | 2.804 | 0.6% | 1.00 | nan |  |  | nan |
| 16384 | native | 3 | 2.907 | 0.7% | 0.96 | 2.686 | 0 | 0 | nan |

## Kernel time of one call, orig_v5_14_k512 (nsys)

- fused products and CRT: 16.4 ms (92%)
- scaling and residues: 1.4 ms (8%)

## Kernel time of one call, orig_v5_14_k8192 (nsys)

- fused products and CRT: 198.9 ms (94%)
- scaling and residues: 13.5 ms (6%)

