// Test support: seeded test matrices (general and SPD) generated on the GPU,
// the compensated (Dot2) reference GEMM, error measures, the Cholesky
// backward error and an OpenMP host DGEMM.

#include <cmath>
#include <cstring>
#include <omp.h>
#include "common.h"
#include "testutil.h"

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint64_t mix64(uint64_t x) {  // splitmix64
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__global__ void gen_kernel(double* X, int rows, int cols, int ld, double phi,
                           uint64_t seed) {
  size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (idx >= (size_t)rows * cols) return;
  int i = idx % rows, j = idx / rows;
  uint64_t key = mix64(seed) + 3 * idx;
  double u = (mix64(key) >> 11) * 0x1.0p-53;              // [0, 1)
  double u1 = ((mix64(key + 1) >> 11) + 1) * 0x1.0p-53;   // (0, 1]
  double u2 = (mix64(key + 2) >> 11) * 0x1.0p-53;
  double z = sqrt(-2.0 * log(u1)) * cospi(2.0 * u2);
  X[i + (size_t)j * ld] = (u - 0.5) * exp(phi * z);
}

void gen_matrix(double* X, int rows, int cols, int ld, double phi, uint64_t seed) {
  size_t n = (size_t)rows * cols;
  gen_kernel<<<(unsigned)((n + 255) / 256), 256>>>(X, rows, cols, ld, phi, seed);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Reference GEMM with compensated dot products (Ogita, Rump, Oishi: Dot2)
// ---------------------------------------------------------------------------
__global__ void ref_kernel(const double* A, const double* B, double* C, int m,
                           int n, int k) {
  __shared__ double As[16][16];  // [p][i]
  __shared__ double Bs[16][16];  // [j][p]
  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.x * 16 + tx, col = blockIdx.y * 16 + ty;
  double s = 0.0, c = 0.0;
  for (int p0 = 0; p0 < k; p0 += 16) {
    int bc = blockIdx.y * 16 + ty;
    As[ty][tx] = (row < m && p0 + ty < k) ? A[row + (size_t)(p0 + ty) * m] : 0.0;
    Bs[ty][tx] = (p0 + tx < k && bc < n) ? B[(p0 + tx) + (size_t)bc * k] : 0.0;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 16; ++p) {
      double a = As[p][tx], b = Bs[ty][p];
      double h = a * b, l = fma(a, b, -h);  // TwoProd
      double t = s + h, z = t - s;          // TwoSum
      double e = (s - (t - z)) + (h - z);
      s = t;
      c += e + l;
    }
    __syncthreads();
  }
  if (row < m && col < n) C[row + (size_t)col * m] = s + c;
}

void ref_gemm(const double* A, const double* B, double* C, int m, int n, int k) {
  ref_kernel<<<dim3((m + 15) / 16, (n + 15) / 16), dim3(16, 16)>>>(A, B, C, m, n, k);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void abs_kernel(const double* x, double* y, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = fabs(x[i]);
}

void abs_gemm(cublasHandle_t h, const double* A, const double* B, double* AB, int m,
              int n, int k) {
  double *a, *b;
  size_t na = (size_t)m * k, nb = (size_t)k * n;
  CUDA_CHECK(cudaMalloc(&a, na * 8));
  CUDA_CHECK(cudaMalloc(&b, nb * 8));
  abs_kernel<<<(unsigned)((na + 255) / 256), 256>>>(A, a, na);
  abs_kernel<<<(unsigned)((nb + 255) / 256), 256>>>(B, b, nb);
  const double one = 1.0, zero = 0.0;
  CUBLAS_CHECK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &one, a, m, b, k,
                           &zero, AB, m));
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(a);
  cudaFree(b);
}

// ---------------------------------------------------------------------------
// Error metrics
// ---------------------------------------------------------------------------
struct ErrAcc {
  unsigned long long max_rel, max_ab, cnt, cnt_ab;  // positive doubles as bits
  double sum_rel, sum_ab;
};

__global__ void err_kernel(const double* C, const double* R, const double* AB,
                           size_t n, ErrAcc* out) {
  double mr = 0.0, ma = 0.0, sr = 0.0, sa = 0.0;
  unsigned long long cnt = 0, cnta = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    double d = fabs(C[i] - R[i]);
    if (R[i] != 0.0) {
      double r = d / fabs(R[i]);
      mr = (r > mr || r != r) ? r : mr;
      sr += r;
      ++cnt;
    }
    if (AB[i] != 0.0) {
      double a = d / AB[i];
      ma = (a > ma || a != a) ? a : ma;
      sa += a;
      ++cnta;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    double o1 = __shfl_down_sync(0xffffffffu, mr, off);
    double o2 = __shfl_down_sync(0xffffffffu, ma, off);
    mr = (o1 > mr || o1 != o1) ? o1 : mr;
    ma = (o2 > ma || o2 != o2) ? o2 : ma;
    sr += __shfl_down_sync(0xffffffffu, sr, off);
    sa += __shfl_down_sync(0xffffffffu, sa, off);
    cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    cnta += __shfl_down_sync(0xffffffffu, cnta, off);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicMax(&out->max_rel, (unsigned long long)__double_as_longlong(mr));
    atomicMax(&out->max_ab, (unsigned long long)__double_as_longlong(ma));
    atomicAdd(&out->sum_rel, sr);
    atomicAdd(&out->sum_ab, sa);
    atomicAdd(&out->cnt, cnt);
    atomicAdd(&out->cnt_ab, cnta);
  }
}

ErrStats compare(const double* C, const double* Cref, const double* AB, int m, int n) {
  ErrAcc* d;
  CUDA_CHECK(cudaMalloc(&d, sizeof(ErrAcc)));
  CUDA_CHECK(cudaMemset(d, 0, sizeof(ErrAcc)));
  err_kernel<<<1024, 256>>>(C, Cref, AB, (size_t)m * n, d);
  ErrAcc h;
  CUDA_CHECK(cudaMemcpy(&h, d, sizeof(ErrAcc), cudaMemcpyDeviceToHost));
  cudaFree(d);
  ErrStats s;
  memcpy(&s.max_rel, &h.max_rel, 8);
  memcpy(&s.max_ab, &h.max_ab, 8);
  s.mean_rel = h.cnt ? h.sum_rel / h.cnt : 0.0;
  s.mean_ab = h.cnt_ab ? h.sum_ab / h.cnt_ab : 0.0;
  return s;
}

// ---------------------------------------------------------------------------
// Cholesky inputs and backward error
// ---------------------------------------------------------------------------
// Upper triangle from the lower one (mirror = true), or zeros above the
// diagonal (mirror = false).
__global__ void tri_kernel(double* A, int n, bool mirror) {
  size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (idx >= (size_t)n * n) return;
  int i = idx % n, j = idx / n;
  if (i < j) A[idx] = mirror ? A[j + (size_t)i * n] : 0.0;
}

void gen_spd(cublasHandle_t h, double* A, int n, double phi, uint64_t seed) {
  double* X;
  CUDA_CHECK(cudaMalloc(&X, (size_t)n * n * 8));
  gen_matrix(X, n, n, n, phi, seed);
  const double one = 1.0, zero = 0.0;
  CUBLAS_CHECK(cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, n, &one, X, n,
                           &zero, A, n));
  tri_kernel<<<(unsigned)(((size_t)n * n + 255) / 256), 256>>>(A, n, true);
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaFree(X);
}

// out[0] += sum (A - R)^2, out[1] += sum A^2
__global__ void fro_kernel(const double* A, const double* R, size_t n, double* out) {
  double d2 = 0.0, a2 = 0.0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
       i += (size_t)gridDim.x * blockDim.x) {
    double d = A[i] - R[i];
    d2 += d * d;
    a2 += A[i] * A[i];
  }
  for (int off = 16; off > 0; off >>= 1) {
    d2 += __shfl_down_sync(0xffffffffu, d2, off);
    a2 += __shfl_down_sync(0xffffffffu, a2, off);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&out[0], d2);
    atomicAdd(&out[1], a2);
  }
}

CholErr chol_error(cublasHandle_t h, const double* A0, const double* F, int n) {
  const size_t nn = (size_t)n * n;
  double *L, *Lt, *R, *AB, *fro;
  CUDA_CHECK(cudaMalloc(&L, nn * 8));
  CUDA_CHECK(cudaMalloc(&Lt, nn * 8));
  CUDA_CHECK(cudaMalloc(&R, nn * 8));
  CUDA_CHECK(cudaMalloc(&AB, nn * 8));
  CUDA_CHECK(cudaMalloc(&fro, 2 * sizeof(double)));
  CUDA_CHECK(cudaMemcpy(L, F, nn * 8, cudaMemcpyDeviceToDevice));
  tri_kernel<<<(unsigned)((nn + 255) / 256), 256>>>(L, n, false);
  const double one = 1.0, zero = 0.0;
  CUBLAS_CHECK(cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, &one, L, n, &zero, Lt, n,
                           Lt, n));
  ref_gemm(L, Lt, R, n, n, n);
  abs_gemm(h, L, Lt, AB, n, n, n);
  CholErr e;
  ErrStats c = compare(A0, R, AB, n, n);
  e.comp = c.max_ab;
  e.comp_mean = c.mean_ab;
  CUDA_CHECK(cudaMemset(fro, 0, 2 * sizeof(double)));
  fro_kernel<<<1024, 256>>>(A0, R, nn, fro);
  double f[2];
  CUDA_CHECK(cudaMemcpy(f, fro, sizeof f, cudaMemcpyDeviceToHost));
  e.norm = std::sqrt(f[0] / f[1]);
  cudaFree(L); cudaFree(Lt); cudaFree(R); cudaFree(AB); cudaFree(fro);
  return e;
}

// ---------------------------------------------------------------------------
// CPU baseline
// ---------------------------------------------------------------------------
void cpu_dgemm(const double* A, const double* B, double* C, int m, int n, int k) {
  const int MB = 256, KB = 128, NB = 32;
#pragma omp parallel for collapse(2) schedule(static)
  for (int jb = 0; jb < n; jb += NB)
    for (int ib = 0; ib < m; ib += MB) {
      int je = jb + NB < n ? jb + NB : n, ie = ib + MB < m ? ib + MB : m;
      for (int j = jb; j < je; ++j)
        for (int i = ib; i < ie; ++i) C[i + (size_t)j * m] = 0.0;
      for (int pb = 0; pb < k; pb += KB) {
        int pe = pb + KB < k ? pb + KB : k;
        for (int j = jb; j < je; ++j) {
          double* c = C + (size_t)j * m;
          for (int p = pb; p < pe; ++p) {
            const double b = B[p + (size_t)j * k];
            const double* a = A + (size_t)p * m;
#pragma omp simd
            for (int i = ib; i < ie; ++i) c[i] += a[i] * b;
          }
        }
      }
    }
}
