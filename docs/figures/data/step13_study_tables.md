## Model inputs

BW (device copy) = 557 GB/s; R(K) from bench_ksweep, 256 <= K <= 65536

## Levelwise model versus measurement (m = n = 8192, ms)

| case | split meas/model | INT8 GEMM meas/model | accumulation meas/model | total meas/model |
|---|---|---|---|---|
| S=4 | 4.65 / 4.82 | 68.8 / 67.9 | 7.8 / 8.7 | 80.9 / 81.4 |
| S=5 | 4.91 / 5.06 | 109.0 / 102.4 | 9.3 / 11.1 | 123.1 / 118.5 |
| S=6 | 5.17 / 5.30 | 159.5 / 144.0 | 14.4 / 13.5 | 174.8 / 162.8 |
| S=7 | 5.43 / 5.54 | 193.9 / 192.9 | 15.7 / 15.9 | 213.7 / 214.4 |
| S=8 | 5.68 / 5.78 | 250.8 / 249.1 | 16.8 / 18.3 | 271.6 / 273.2 |
| S=9 | 5.95 / 6.02 | 341.2 / 312.2 | 29.6 / 20.7 | 372.6 / 339.0 |
| S=10 | 6.35 / 6.27 | 453.5 / 382.4 | 22.4 / 23.1 | 495.2 / 411.8 |
| k=256 | 0.19 / 0.18 | 10.8 / 11.0 | 18.0 / 18.3 | 29.5 / 29.5 |
| k=512 | 0.37 / 0.36 | 17.9 / 17.9 | 17.3 / 18.3 | 36.2 / 36.6 |
| k=1024 | 0.72 / 0.72 | 32.2 / 32.3 | 16.8 / 18.3 | 49.8 / 51.3 |
| k=2048 | 1.43 / 1.45 | 61.5 / 61.5 | 16.2 / 18.3 | 79.4 / 81.3 |
| k=4096 | 2.84 / 2.89 | 123.8 / 122.4 | 16.6 / 18.3 | 142.6 / 143.6 |

## Fused kernels: products time = a + b k (m = n = 8192, S = 8)

| variant | a (ms per call) | effective INT8 rate (TOPS) | share of a at k = 8192 |
|---|---|---|---|
| Fused-7 | 7.80 | 148 | 2.8% |
| Fused-8 | 2.77 | 160 | 1.1% |

FP64 epilogue estimate per call (8192^2 outputs, 2 FP64 ops/clk/SM, 72 SMs, 1.77 GHz):
- Fused-7: about 22 FP64 instructions per output -> 5.8 ms
- Fused-8: about 6 FP64 instructions per output -> 1.6 ms

## Throughput versus k (m = n = 8192)

| k | DGEMM | Levelwise S=8 | Fused-7 S=8 | Fused-8 S=8 |
|---|---|---|---|---|
| 256 | 0.542 | 1.16 | 2.00 | 3.19 |
| 512 | 0.541 | 1.90 | 2.66 | 3.68 |
| 1024 | 0.546 | 2.76 | 3.29 | 4.00 |
| 2048 | 0.496 | 3.46 | 3.65 | 4.20 |
| 4096 | 0.527 | 3.86 | 3.84 | 4.27 |

## Throughput versus S (n = 8192) with the ideal R_INT8 / (S(S+1)/2)

| S | pairs | ideal | Levelwise | Fused-7 | Fused-8 |
|---|---|---|---|---|---|
| 4 | 10 | 16.40 | 13.58 | 9.57 | 9.68 |
| 5 | 15 | 10.94 | 8.93 | 7.24 | 7.25 |
| 6 | 21 | 7.81 | 6.29 | 6.02 | 6.47 |
| 7 | 28 | 5.86 | 5.14 | 4.60 | 5.21 |
| 8 | 36 | 4.56 | 4.05 | 3.94 | 4.29 |
| 9 | 45 | 3.65 | 2.95 | 3.01 | 3.06 |
| 10 | 55 | 2.98 | 2.22 | 2.57 | 2.65 |

## Fused-7 ablation (S = 8, TFLOPS)

| kernel | n = 4096 | n = 8192 |
|---|---|---|
| Fused-7 (all optimizations) | 3.74 | 3.94 |
| no swizzle | 3.39 | 3.65 |
| one stage | 3.27 | 3.46 |
| plain layout | 2.97 | 2.96 |
| padded stride (+64 B) | 3.61 | 3.84 |
| plain layout + padded stride (+64 B) | 2.92 | 2.78 |

## Host-device copies (pinned)

| n | A, B to GPU (ms) | C to host (ms) | H2D GB/s | D2H GB/s | device copy GB/s |
|---|---|---|---|---|---|
| 1024 | 2.0 | 0.9 | 8.31 | 9.44 | 540.6 |
| 2048 | 8.3 | 3.9 | 8.1 | 8.65 | 553.6 |
| 4096 | 33.9 | 15.6 | 7.92 | 8.63 | 556.9 |
| 8192 | 136.2 | 62.2 | 7.88 | 8.63 | 556.8 |
| 16384 | 544.9 | 248.8 | 7.88 | 8.63 | 557 |
