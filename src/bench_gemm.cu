// Throughput of the cuBLAS GEMM kinds relevant to FP64 emulation:
// DGEMM (native FP64), SGEMM, HGEMM (FP16 Tensor Core, FP32 accumulate) and
// INT8 GEMM (INT8 Tensor Core, INT32 accumulate).
//
// Usage: bench_gemm [square|ksweep]
//   square : m = n = k over a size list
//   ksweep : m = n = 8192, k varies (shape of the emulation GEMMs)
// Output: CSV lines "kind,m,n,k,seconds,TFLOPS" (TOPS for INT8).

#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_fp16.h>
#include "common.h"

__global__ void fill_f64(double* x, size_t n, uint32_t seed) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    x[i] = (h & 0xffffff) / 16777216.0 - 0.5;
  }
}
__global__ void fill_f32(float* x, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) x[i] = (float)((i * 7919) % 1000) / 1000.f - 0.5f;
}
__global__ void fill_f16(__half* x, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) x[i] = __float2half((float)((i * 7919) % 1000) / 1000.f - 0.5f);
}
__global__ void fill_i8(int8_t* x, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) x[i] = (int8_t)((int)((i * 7919) % 255) - 127);
}

static unsigned blocks(size_t n) { return (unsigned)((n + 255) / 256); }

static void run(cublasHandle_t h, const char* kind, int m, int n, int k) {
  size_t sa = (size_t)m * k, sb = (size_t)k * n, sc = (size_t)m * n;
  double sec = 0.0;
  if (!strcmp(kind, "dgemm")) {
    double *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, sa * 8)); CUDA_CHECK(cudaMalloc(&B, sb * 8));
    CUDA_CHECK(cudaMalloc(&C, sc * 8));
    fill_f64<<<blocks(sa), 256>>>(A, sa, 1); fill_f64<<<blocks(sb), 256>>>(B, sb, 2);
    const double one = 1.0, zero = 0.0;
    sec = time_gpu([&] {
      CUBLAS_CHECK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m,
                               B, k, &zero, C, m));
    });
    cudaFree(A); cudaFree(B); cudaFree(C);
  } else if (!strcmp(kind, "sgemm")) {
    float *A, *B, *C;
    CUDA_CHECK(cudaMalloc(&A, sa * 4)); CUDA_CHECK(cudaMalloc(&B, sb * 4));
    CUDA_CHECK(cudaMalloc(&C, sc * 4));
    fill_f32<<<blocks(sa), 256>>>(A, sa); fill_f32<<<blocks(sb), 256>>>(B, sb);
    const float one = 1.f, zero = 0.f;
    sec = time_gpu([&] {
      CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A, m,
                               B, k, &zero, C, m));
    });
    cudaFree(A); cudaFree(B); cudaFree(C);
  } else if (!strcmp(kind, "hgemm")) {
    __half *A, *B; float* C;
    CUDA_CHECK(cudaMalloc(&A, sa * 2)); CUDA_CHECK(cudaMalloc(&B, sb * 2));
    CUDA_CHECK(cudaMalloc(&C, sc * 4));
    fill_f16<<<blocks(sa), 256>>>(A, sa); fill_f16<<<blocks(sb), 256>>>(B, sb);
    const float one = 1.f, zero = 0.f;
    sec = time_gpu([&] {
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, A,
                                CUDA_R_16F, m, B, CUDA_R_16F, k, &zero, C,
                                CUDA_R_32F, m, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    });
    cudaFree(A); cudaFree(B); cudaFree(C);
  } else if (!strcmp(kind, "igemm_tn") || !strcmp(kind, "igemm_nn")) {
    // TN: A stored k x m (rows of op(A) contiguous in k), B stored k x n.
    bool tn = !strcmp(kind, "igemm_tn");
    int8_t *A, *B; int32_t* C;
    CUDA_CHECK(cudaMalloc(&A, sa)); CUDA_CHECK(cudaMalloc(&B, sb));
    CUDA_CHECK(cudaMalloc(&C, sc * 4));
    fill_i8<<<blocks(sa), 256>>>(A, sa); fill_i8<<<blocks(sb), 256>>>(B, sb);
    const int32_t one = 1, zero = 0;
    sec = time_gpu([&] {
      CUBLAS_CHECK(cublasGemmEx(h, tn ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                                m, n, k, &one, A, CUDA_R_8I, tn ? k : m, B,
                                CUDA_R_8I, k, &zero, C, CUDA_R_32I, m,
                                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    });
    cudaFree(A); cudaFree(B); cudaFree(C);
  }
  CUDA_CHECK(cudaGetLastError());
  printf("%s,%d,%d,%d,%.6e,%.3f\n", kind, m, n, k, sec, 2.0 * m * n * k / sec / 1e12);
  fflush(stdout);
}

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "square";
  print_device();
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  printf("kind,m,n,k,seconds,tflops\n");
  const char* kinds[] = {"dgemm", "sgemm", "hgemm", "igemm_tn", "igemm_nn"};
  if (!strcmp(mode, "square")) {
    for (int n : {1024, 2048, 4096, 8192, 16384}) {
      for (const char* kd : kinds) {
        size_t bytes = 3ull * n * n * (kd[0] == 'd' ? 8 : 4);
        if (bytes > free_b * 0.9) continue;
        run(h, kd, n, n, n);
      }
    }
  } else {
    for (int k : {256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536}) {
      run(h, "igemm_tn", 8192, 8192, k);
    }
  }
  CUBLAS_CHECK(cublasDestroy(h));
  return 0;
}
