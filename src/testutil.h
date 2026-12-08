// Test inputs, high-accuracy reference GEMM, error metrics and a CPU baseline.
#pragma once

#include <cstdint>
#include <cublas_v2.h>
#include "common.h"

// X[i][j] = (u - 0.5) * exp(phi * z), u ~ U(0,1), z ~ N(0,1). Column-major.
// Larger phi widens the exponent range of the entries.
void gen_matrix(double* X, int rows, int cols, int ld, double phi, uint64_t seed);

// Cref = A * B with compensated (Dot2) dot products, i.e. about twice the
// FP64 precision. Column-major, no transposes.
void ref_gemm(const double* A, const double* B, double* C, int m, int n, int k);

// |A| * |B| (plain cuBLAS DGEMM on absolute values), for normwise errors.
void abs_gemm(cublasHandle_t h, const double* A, const double* B, double* AB,
              int m, int n, int k);

struct ErrStats {
  double max_rel;   // max |c - ref| / |ref|
  double mean_rel;  // mean |c - ref| / |ref| (ref != 0)
  double max_ab;    // max |c - ref| / (|A||B|)
  double mean_ab;   // mean |c - ref| / (|A||B|) (|A||B| != 0)
};
ErrStats compare(const double* C, const double* Cref, const double* AB, int m, int n);

// Symmetric positive definite A = X X^T (full storage) with X from
// gen_matrix(n, n, phi, seed). Its condition number grows like n^2.
void gen_spd(cublasHandle_t h, double* A, int n, double phi, uint64_t seed);

// Backward error of a Cholesky factor: L is the lower triangle of F (the
// upper triangle of F is ignored), A0 the full symmetric input.
struct CholErr {
  double comp;       // max |A0 - L L^T| / (|L| |L^T|)
  double comp_mean;  // mean of the same ratio
  double norm;       // ||A0 - L L^T||_F / ||A0||_F
};
CholErr chol_error(cublasHandle_t h, const double* A0, const double* F, int n);

// Blocked OpenMP DGEMM on the host (column-major, C = A * B).
void cpu_dgemm(const double* A, const double* B, double* C, int m, int n, int k);

// Device matrices for one problem.
struct Problem {
  int m, n, k;
  double *A, *B, *C, *R, *AB;
  Problem(int m_, int n_, int k_, double phi, uint64_t seed, bool ref,
          cublasHandle_t h)
      : m(m_), n(n_), k(k_), R(nullptr), AB(nullptr) {
    CUDA_CHECK(cudaMalloc(&A, (size_t)m * k * 8));
    CUDA_CHECK(cudaMalloc(&B, (size_t)k * n * 8));
    CUDA_CHECK(cudaMalloc(&C, (size_t)m * n * 8));
    gen_matrix(A, m, k, m, phi, seed);
    gen_matrix(B, k, n, k, phi, seed + 1);
    if (ref) {
      CUDA_CHECK(cudaMalloc(&R, (size_t)m * n * 8));
      CUDA_CHECK(cudaMalloc(&AB, (size_t)m * n * 8));
      ref_gemm(A, B, R, m, n, k);
      abs_gemm(h, A, B, AB, m, n, k);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  }
  ~Problem() { cudaFree(A); cudaFree(B); cudaFree(C); cudaFree(R); cudaFree(AB); }
};
