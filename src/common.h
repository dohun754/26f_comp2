// Shared helpers: error checks, timing, device info.
#pragma once

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(x)                                                        \
  do {                                                                       \
    cudaError_t e_ = (x);                                                    \
    if (e_ != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_),    \
              __FILE__, __LINE__);                                           \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

#define CUBLAS_CHECK(x)                                                      \
  do {                                                                       \
    cublasStatus_t s_ = (x);                                                 \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__,       \
              __LINE__);                                                     \
      exit(1);                                                               \
    }                                                                        \
  } while (0)

// Times fn() on the default stream. Repeats until about target_s seconds.
template <typename F>
double time_gpu(F fn, double target_s = 0.5, int max_reps = 100) {
  cudaEvent_t t0, t1;
  CUDA_CHECK(cudaEventCreate(&t0));
  CUDA_CHECK(cudaEventCreate(&t1));
  fn();  // warm-up
  CUDA_CHECK(cudaEventRecord(t0));
  fn();
  CUDA_CHECK(cudaEventRecord(t1));
  CUDA_CHECK(cudaEventSynchronize(t1));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
  int reps = (int)(target_s * 1e3 / (ms > 1e-3f ? ms : 1e-3f));
  reps = reps < 1 ? 1 : (reps > max_reps ? max_reps : reps);
  CUDA_CHECK(cudaEventRecord(t0));
  for (int r = 0; r < reps; ++r) fn();
  CUDA_CHECK(cudaEventRecord(t1));
  CUDA_CHECK(cudaEventSynchronize(t1));
  CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
  CUDA_CHECK(cudaEventDestroy(t0));
  CUDA_CHECK(cudaEventDestroy(t1));
  return ms * 1e-3 / reps;  // seconds per call
}

// Mean seconds of fn() over reps calls after one warm-up call; restore()
// runs before each call and is not timed. GPU time between two events, so a
// late wake-up of the host after the work does not count.
template <typename R, typename F>
double time_inplace(R restore, F fn, int reps) {
  cudaEvent_t t0, t1;
  CUDA_CHECK(cudaEventCreate(&t0));
  CUDA_CHECK(cudaEventCreate(&t1));
  restore();
  fn();
  double total = 0.0;
  for (int r = 0; r < reps; ++r) {
    restore();
    CUDA_CHECK(cudaEventRecord(t0));
    fn();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    total += ms * 1e-3;
  }
  CUDA_CHECK(cudaEventDestroy(t0));
  CUDA_CHECK(cudaEventDestroy(t1));
  return total / reps;
}

// Minimum of v over the block (blockDim.x a multiple of 32), valid in thread
// 0. All threads of the block must call it; it may be called repeatedly.
__device__ __forceinline__ int block_min(int v) {
  __shared__ int part[32];
  for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, off));
  __syncthreads();  // part may still be read by a previous call
  if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : INT_MAX;
    for (int off = 16; off > 0; off >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

inline void print_device() {
  int dev = 0, sms = 0, clk = 0, major = 0, minor = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  int rt = 0, cb = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&rt));
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  CUBLAS_CHECK(cublasGetVersion(h, &cb));
  CUBLAS_CHECK(cublasDestroy(h));
  printf("# device %s sm_%d%d SMs %d clock %.0f MHz mem %.1f GB runtime %d cublas %d\n",
         p.name, major, minor, sms, clk / 1e3, p.totalGlobalMem / 1e9, rt, cb);
}
