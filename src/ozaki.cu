// Ozaki scheme on INT8 Tensor Cores: slicing, cuBLAS-based products (Pairwise, Levelwise)
// and the FP64 accumulation. The fused kernels (Fused-7, Fused-8) are in ozaki_fused.cu.

#include <algorithm>
#include <climits>
#include <cuda_fp16.h>
#include <cmath>
#include <cstring>
#include <vector>
#include "common.h"
#include "ozaki.h"

int oz_debug_skip = 0;

void oz_fused(const OzWorkspace& ws, double alpha, double beta, double* C,
              int ldc, bool lower, cudaStream_t st);  // ozaki_fused.cu
// Fused-CRT (ozaki_mod.cu)
void oz_mod_split(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
                  cudaStream_t st, cublasOperation_t opB);
void oz_mod_products(const OzWorkspace& ws, double alpha, double beta, double* C, int ldc,
                     bool lower, cudaStream_t st);

static int round_up(int x, int r) { return (x + r - 1) / r * r; }

// ---------------------------------------------------------------------------
// Workspace
// ---------------------------------------------------------------------------
void oz_alloc(OzWorkspace& ws, int m, int n, int k, int S, OzVariant v, int enc) {
  const bool crt = v == OZ_FUSED_CRT;
  if (S < 1 || S > (crt ? OZ_NMAX_MOD : 16)) {
    fprintf(stderr, "S must be in [1,%d]\n", crt ? OZ_NMAX_MOD : 16);
    exit(1);
  }
  if (enc < 0)
    enc = crt ? OZ_ENC_MOD : v != OZ_FUSED_8 ? OZ_ENC_S7 : (oz_tune & 64) ? OZ_ENC_U8 : OZ_ENC_B8;
  const bool ok = crt ? enc == OZ_ENC_MOD
                : enc == OZ_ENC_MOD ? false
                : v == OZ_FUSED_7 ? enc == OZ_ENC_S7
                : v == OZ_FUSED_8 ? enc != OZ_ENC_S7 : enc != OZ_ENC_U8;
  if (!ok) {
    fprintf(stderr, "encoding %d not supported by %s\n", enc, oz_variant_name(v));
    exit(1);
  }
  ws.S = ws.Smax = S; ws.enc = enc;
  // k padding: 64, or 128 for the k-tiles of Fused-CRT.
  const int kr = enc == OZ_ENC_MOD ? 128 : 64;
  ws.mpmax = round_up(m, 64); ws.npmax = round_up(n, 64); ws.kpmax = round_up(k, kr);
  oz_reshape(ws, m, n, k);
  // One cuBLAS GEMM of balanced digits (Pairwise, Levelwise) and the residues
  // of Fused-CRT have the smaller limit; Fused-7 and Fused-8 split k themselves.
  const bool fused = v == OZ_FUSED_7 || v == OZ_FUSED_8;
  const int kmax = (crt || (enc == OZ_ENC_B8 && !fused)) ? OZ_KMAX_EXACT_B8 : OZ_KMAX_EXACT;
  if (ws.kp > kmax) { fprintf(stderr, "k too large\n"); exit(1); }
  // At least 2 kp bytes per row: room for the FP16 operands of the slice
  // choice (stored with rows 2 kp bytes apart).
  // Fused-CRT: rows N kp + 384 bytes apart. Without the padding, strides such as
  // 15 * 2048 or 20 * 2048 bytes nearly halved the speed on the TITAN RTX;
  // oz_tune bits 9-11 = c > 0 set 128 (c - 1) bytes instead.
  const int c = (oz_tune >> 9) & 7, pad_crt = c ? 128 * (c - 1) : 384;
  ws.ld = (size_t)std::max(S, 2) * ws.kp + ((oz_tune & 8) ? 64 : 0) + (crt ? pad_crt : 0);
  ws.inter = (v == OZ_FUSED_7 || v == OZ_FUSED_8) && !(oz_tune & 4);
  CUDA_CHECK(cudaMalloc(&ws.Asl, (size_t)ws.mp * ws.ld));
  CUDA_CHECK(cudaMalloc(&ws.Bsl, (size_t)ws.np * ws.ld));
  CUDA_CHECK(cudaMalloc(&ws.eA, ws.mp * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&ws.eB, ws.np * sizeof(int)));
  // P has extra entries: the minima of the slice and moduli choices.
  CUDA_CHECK(cudaMalloc(&ws.P, ((size_t)ws.mp * ws.np + 4) * sizeof(int32_t)));
  if (v == OZ_PAIRWISE || v == OZ_LEVELWISE)
    CUDA_CHECK(cudaMalloc(&ws.acc, (size_t)ws.mp * ws.np * sizeof(double)));
  if (crt) {
    CUDA_CHECK(cudaMalloc(&ws.nA, ws.mp * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.nB, ws.np * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&ws.lA, ws.mp * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws.lB, ws.np * sizeof(float)));
  }
}

void oz_set_slices(OzWorkspace& ws, int S) {
  if (S < 1 || S > ws.Smax) { fprintf(stderr, "S must be in [1,%d]\n", ws.Smax); exit(1); }
  ws.S = S;
}

void oz_reshape(OzWorkspace& ws, int m, int n, int k) {
  const int mp = round_up(m, 64), np = round_up(n, 64),
            kp = round_up(k, ws.enc == OZ_ENC_MOD ? 128 : 64);
  if (m < 1 || n < 1 || k < 1 || mp > ws.mpmax || np > ws.npmax || kp > ws.kpmax) {
    fprintf(stderr, "oz_reshape: %d x %d x %d exceeds the workspace\n", m, n, k);
    exit(1);
  }
  ws.m = m; ws.n = n; ws.k = k; ws.mp = mp; ws.np = np; ws.kp = kp;
}

void oz_free(OzWorkspace& ws) {
  cudaFree(ws.Asl); cudaFree(ws.Bsl); cudaFree(ws.eA); cudaFree(ws.eB);
  cudaFree(ws.P); cudaFree(ws.acc); cudaFree(ws.nA); cudaFree(ws.nB);
  cudaFree(ws.lA); cudaFree(ws.lB);
  ws = OzWorkspace();
}

// ---------------------------------------------------------------------------
// Slicing
// ---------------------------------------------------------------------------
// Smallest e with |x| < 2^e (x != 0). Integer path for normal numbers.
__device__ __forceinline__ int exp_bound(double x) {
  int ef = (int)((__double_as_longlong(x) >> 52) & 0x7ff);
  if (ef) return ef - 1022;
  int e;
  frexp(x, &e);
  return e;
}

__global__ void fill_int(int* x, int n, int v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = v;
}

// eA[i] = max_j exp_bound(A[i][j]). Block (32, 8): 32 rows, strided columns.
__global__ void row_exp(const double* A, int lda, int m, int k, int* eA) {
  __shared__ int sm[8][32];
  int i = blockIdx.x * 32 + threadIdx.x;
  int e = OZ_EZERO;
  if (i < m) {
    for (int j = blockIdx.y * 8 + threadIdx.y; j < k; j += gridDim.y * 8) {
      double x = A[i + (size_t)j * lda];
      if (x != 0.0) e = max(e, exp_bound(x));
    }
  }
  sm[threadIdx.y][threadIdx.x] = e;
  __syncthreads();
  if (threadIdx.y == 0 && i < m) {
    for (int r = 1; r < 8; ++r) e = max(e, sm[r][threadIdx.x]);
    atomicMax(&eA[i], e);
  }
}

// eB[j] = max_p exp_bound(B[p][j]). One warp per column (padding included).
__global__ void col_exp(const double* B, int ldb, int k, int n, int np, int* eB) {
  int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (j >= np) return;
  int e = OZ_EZERO;
  for (int p = lane; j < n && p < k; p += 32) {
    double x = B[p + (size_t)j * ldb];
    if (x != 0.0) e = max(e, exp_bound(x));
  }
  for (int off = 16; off > 0; off >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, off));
  if (lane == 0) eB[j] = e;
}

// Slice encodings (OzEnc) plus two for the slice choice: the magnitude of the
// leading 7 bits, or |x| 2^(15-e) as FP16, both rounded toward zero.
enum { ENC_S7 = OZ_ENC_S7, ENC_U8 = OZ_ENC_U8, ENC_B8 = OZ_ENC_B8, ENC_LEAD = 3,
       ENC_HALF = 4 };

// Writes the S digits of x * 2^(7-e), where |x| < 2^e.
//   ENC_S7:   7-bit digits of |x| with the sign of x (|digit| <= 127),
//             truncated toward zero;
//   ENC_U8:   floor(x 2^(7-e)) in [-128, 127], then the following bytes of
//             the two's complement fixed-point value (truncated downward);
//   ENC_B8:   R = round(x 2^(6+8(S-1)-e)) in balanced base 256, i.e. the
//             bytes of R with a carry wherever a byte is >= 128;
//   ENC_LEAD: floor(|x| 2^(7-e)) only (S = 1);
//   ENC_HALF: |x| 2^(15-e) as FP16 at byte offset 2j (S = 1, plain layout).
// Digits are read off the 53-bit significand with integer shifts only; FP64
// arithmetic runs at 1/32 rate on this GPU.
template <int ENC>
__device__ __forceinline__ void cut(double x, int e, int8_t* row, int j, int kp,
                                    int S, bool inter, bool reverse) {
  if constexpr (ENC == ENC_HALF) {
    float f = __double2float_rz(ldexp(fabs(x), 15 - e));
    reinterpret_cast<__half*>(row)[j] = __float2half_rz(f);
  } else {
    long long bits = __double_as_longlong(x);
    int ef = (int)((bits >> 52) & 0x7ff);
    long long M = bits & 0xfffffffffffffLL;
    int ex = -1021;  // |x| = M * 2^(ex-53)
    if (ef) { M |= 1LL << 52; ex = ef - 1022; }
    if ((ENC == ENC_U8 || ENC == ENC_B8) && bits < 0) M = -M;
    int q = 46 + e - ex;  // right shift that yields the leading digit
    if constexpr (ENC == ENC_B8) {
      const int r = q + 1 - 8 * (S - 1);  // shift of the last digit of R
      long long W = M;                     // R = W >> r after rounding
      if (r > 54) W = 0;                   // |x| below half a unit of the last digit
      else if (r > 0) W += 1LL << (r - 1);
      int c = 0;
      for (int s = S - 1; s >= 0; --s) {   // least significant digit first
        const int p = r + 8 * (S - 1 - s);
        long long w = p >= 0 ? W >> min(p, 63)
                             : (p > -8 ? (long long)((unsigned long long)W << -p) : 0);
        int d;
        if (s) { d = (int)(w & 255) + c; c = d >= 128; d -= 256 * c; }
        else d = (int)w + c;
        int slot = reverse ? S - 1 - s : s;
        size_t off = inter ? (size_t)(j >> 5) * S * 32 + slot * 32 + (j & 31)
                           : (size_t)slot * kp + j;
        row[off] = (int8_t)d;
      }
    } else {
      for (int s = 0; s < S; ++s, q -= (ENC == ENC_U8 ? 8 : 7)) {
        long long w = q >= 0 ? M >> min(q, 63)
                             : (q > -8 ? (long long)((unsigned long long)M << -q) : 0);
        int d;
        if (ENC == ENC_U8) d = s ? (int)(w & 255) : (int)w;
        else d = (ENC == ENC_S7 && bits < 0) ? -(int)(w & 127) : (int)(w & 127);
        int slot = reverse ? S - 1 - s : s;
        size_t off = inter ? (size_t)(j >> 5) * S * 32 + slot * 32 + (j & 31)
                           : (size_t)slot * kp + j;
        row[off] = (int8_t)d;
      }
    }
  }
}

// A (col-major) -> row i of Asl; transposed through shared memory so that
// both the reads (along i) and the writes (along j) are coalesced. Also used
// for op(B) = B^T, whose columns are the rows of B (reverse slot order).
template <int ENC>
__global__ void split_rows(const double* A, int lda, int m, int k, int mp, int kp,
                           int S, size_t ld, bool inter, bool reverse, const int* eA,
                           int8_t* Asl) {
  __shared__ double tile[32][33];
  int i0 = blockIdx.y * 32, j0 = blockIdx.x * 32;
  for (int r = 0; r < 32; r += 8) {
    int i = i0 + threadIdx.x, j = j0 + threadIdx.y + r;
    tile[threadIdx.y + r][threadIdx.x] = (i < m && j < k) ? A[i + (size_t)j * lda] : 0.0;
  }
  __syncthreads();
  for (int r = 0; r < 32; r += 8) {
    int i = i0 + threadIdx.y + r, j = j0 + threadIdx.x;
    if (i >= mp || j >= kp) continue;
    cut<ENC>(tile[threadIdx.x][threadIdx.y + r], eA[i], Asl + i * ld, j, kp, S, inter,
             reverse);
  }
}

// B (col-major) -> column j of Bsl. Slice t sits at slot S-t so that, in the
// plain layout, [B_g; ...; B_1] is one contiguous K range for Levelwise.
template <int ENC>
__global__ void split_cols(const double* B, int ldb, int k, int n, int kp, int S,
                           size_t ld, bool inter, const int* eB, int8_t* Bsl) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y;
  if (p >= kp) return;
  double x = (j < n && p < k) ? B[p + (size_t)j * ldb] : 0.0;
  cut<ENC>(x, eB[j], Bsl + j * ld, p, kp, S, inter, true);
}

static void exponents(OzWorkspace& ws, const double* A, int lda, const double* B,
                      int ldb, bool tb, cudaStream_t st) {
  const int m = ws.m, n = ws.n, k = ws.k;
  const int gy = std::min((k + 7) / 8, 64);
  fill_int<<<(ws.mp + 255) / 256, 256, 0, st>>>(ws.eA, ws.mp, OZ_EZERO);
  row_exp<<<dim3((m + 31) / 32, gy), dim3(32, 8), 0, st>>>(A, lda, m, k, ws.eA);
  if (tb) {
    fill_int<<<(ws.np + 255) / 256, 256, 0, st>>>(ws.eB, ws.np, OZ_EZERO);
    row_exp<<<dim3((n + 31) / 32, gy), dim3(32, 8), 0, st>>>(B, ldb, n, k, ws.eB);
  } else {
    col_exp<<<(ws.np * 32 + 255) / 256, 256, 0, st>>>(B, ldb, k, n, ws.np, ws.eB);
  }
}

template <int ENC>
static void split_enc(OzWorkspace& ws, const double* A, int lda, const double* B,
                      int ldb, bool tb, int S, bool inter, cudaStream_t st, size_t ld) {
  split_rows<ENC><<<dim3(ws.kp / 32, ws.mp / 32), dim3(32, 8), 0, st>>>(
      A, lda, ws.m, ws.k, ws.mp, ws.kp, S, ld, inter, false, ws.eA, ws.Asl);
  if (tb)
    split_rows<ENC><<<dim3(ws.kp / 32, ws.np / 32), dim3(32, 8), 0, st>>>(
        B, ldb, ws.n, ws.k, ws.np, ws.kp, S, ld, inter, true, ws.eB, ws.Bsl);
  else
    split_cols<ENC><<<dim3((ws.kp + 255) / 256, ws.np), 256, 0, st>>>(
        B, ldb, ws.k, ws.n, ws.kp, S, ld, inter, ws.eB, ws.Bsl);
}

void oz_split(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
              cudaStream_t st, cublasOperation_t opB) {
  if (ws.enc == OZ_ENC_MOD) { oz_mod_split(ws, A, lda, B, ldb, st, opB); return; }
  const bool tb = opB != CUBLAS_OP_N;
  exponents(ws, A, lda, B, ldb, tb, st);
  if (ws.enc == OZ_ENC_B8) split_enc<ENC_B8>(ws, A, lda, B, ldb, tb, ws.S, ws.inter, st, ws.ld);
  else if (ws.enc == OZ_ENC_U8) split_enc<ENC_U8>(ws, A, lda, B, ldb, tb, ws.S, ws.inter, st, ws.ld);
  else split_enc<ENC_S7>(ws, A, lda, B, ldb, tb, ws.S, ws.inter, st, ws.ld);
  CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Number of slices
// ---------------------------------------------------------------------------
// Minimum of P over rows i < m and columns j < n that are not all zero
// (INT_MAX if none); lower: entries i >= j only. Block (x, y) takes columns
// y, y + gridDim.y, ... and does one atomicMin (one per warp and column took
// longer than the bound GEMM at k = 512).
__global__ void min_valid(const int32_t* P, int mp, int m, int n, const int* eA,
                          const int* eB, bool lower, int* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = INT_MAX;
  if (i < m && eA[i] != OZ_EZERO)
    for (int j = blockIdx.y; j < n && (!lower || j <= i); j += gridDim.y)
      if (eB[j] != OZ_EZERO) v = min(v, P[i + (size_t)j * mp]);
  v = block_min(v);
  if (threadIdx.x == 0 && v != INT_MAX) atomicMin(out, v);
}

// Lower bound of |A||B| from one FP16 Tensor Core GEMM: with
// h_ip = rz(|a_ip| 2^(15-e_i)), g_pj = rz(|b_pj| 2^(15-f_j)) and the FP32 sum
// L_ij of h_ip g_pj (relative error <= (k+2) 2^-23),
//   (|A||B|)_ij >= 2^(e_i+f_j-30) L_ij (1 - (k+2) 2^-23).
// The slicing error is at most k 2^(e_i+f_j) c(S), so
// c(S) <= 2^-83 (1 - (k+2) 2^-23) min L gives an error <= k u (|A||B|)_ij.
// oz_tune bit 32: INT8 bound from the leading 7 bits instead (2^-67 min L).
// For op(B) = A^T (as in oz_dsyrk) the bound matrix is symmetric: B is not
// sliced again, and only the blocks on and below the diagonal are computed
// (8 block columns, about 56% of the full product). The operands sit in Asl
// and Bsl with rows kp elements apart, not ld bytes: with the Fused-CRT stride
// (20 kp + 384 bytes) the bound GEMM took twice as long at k = 8192.
//
// oz_bound_gemm computes L (the bits of P) and returns whether op(B) = A^T
// was used (then L holds the entries i >= j only, and eA serves both
// operands). It leaves the row and column exponents in eA and eB.
bool oz_bound_gemm(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                   const double* B, int ldb, cublasOperation_t opB) {
  cudaStream_t st;
  CUBLAS_CHECK(cublasGetStream(h, &st));
  const bool tb = opB != CUBLAS_OP_N;
  const bool sym = tb && A == B && lda == ldb && ws.m == ws.n;
  const bool lead = oz_tune & 32;
  const size_t lb = (size_t)ws.kp * (lead ? 1 : 2);  // bytes per operand row
  const int8_t* Bsl = sym ? ws.Asl : ws.Bsl;
  if (sym) {  // eA and the slices of A serve as both operands
    fill_int<<<(ws.mp + 255) / 256, 256, 0, st>>>(ws.eA, ws.mp, OZ_EZERO);
    row_exp<<<dim3((ws.m + 31) / 32, std::min((ws.k + 7) / 8, 64)), dim3(32, 8), 0, st>>>(
        A, lda, ws.m, ws.k, ws.eA);
    auto split = lead ? split_rows<ENC_LEAD> : split_rows<ENC_HALF>;
    split<<<dim3(ws.kp / 32, ws.mp / 32), dim3(32, 8), 0, st>>>(
        A, lda, ws.m, ws.k, ws.mp, ws.kp, 1, lb, false, false, ws.eA, ws.Asl);
  } else {
    exponents(ws, A, lda, B, ldb, tb, st);
    if (lead) split_enc<ENC_LEAD>(ws, A, lda, B, ldb, tb, 1, false, st, lb);
    else split_enc<ENC_HALF>(ws, A, lda, B, ldb, tb, 1, false, st, lb);
  }
  // Rows [j0, mp) times columns [j0, j0 + w) of the bound matrix.
  auto product = [&](int j0, int w) {
    const int ldh = ws.kp;
    const size_t off = (size_t)j0 * lb;
    const int mrows = sym ? ws.mp - j0 : ws.mp;
    const size_t a0 = sym ? off : 0;
    int32_t* P = ws.P + (sym ? j0 : 0) + (size_t)j0 * ws.mp;
    if (lead) {
      const int32_t one = 1, zero = 0;
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, mrows, w, ws.kp, &one,
                                ws.Asl + a0, CUDA_R_8I, ldh, Bsl + off, CUDA_R_8I, ldh,
                                &zero, P, CUDA_R_32I, ws.mp, CUBLAS_COMPUTE_32I,
                                CUBLAS_GEMM_DEFAULT));
    } else {
      const float one = 1.f, zero = 0.f;
      CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, mrows, w, ws.kp, &one,
                                ws.Asl + a0, CUDA_R_16F, ldh, Bsl + off, CUDA_R_16F, ldh,
                                &zero, P, CUDA_R_32F, ws.mp, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }
  };
  if (sym) {
    const int w = round_up((ws.np + 7) / 8, 64);
    for (int j0 = 0; j0 < ws.np; j0 += w) product(j0, std::min(w, ws.np - j0));
  } else {
    product(0, ws.np);
  }
  return sym;
}

// Threshold from the minimum lmin of L over the non-zero rows and columns:
// 2^-83 (1 - (k+2) 2^-23) min L (or 2^-67 min L), the largest c with
// k 2^(e_i+f_j) c <= k u (|A||B|)_ij for all i, j.
double oz_bound_value(const OzWorkspace& ws, int lmin) {
  if (oz_tune & 32) return std::ldexp((double)lmin, -67);
  float lf;  // non-negative FP32 values order like their bit patterns
  memcpy(&lf, &lmin, sizeof lf);
  return std::ldexp(1.0 - (ws.k + 2) * std::ldexp(1.0, -23), -83) * lf;
}

// oz_bound_threshold returns false if A or B is all zero (the result is then
// exact); otherwise *thr = oz_bound_value(min L).
bool oz_bound_threshold(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                        const double* B, int ldb, cublasOperation_t opB, double* thr) {
  cudaStream_t st;
  CUBLAS_CHECK(cublasGetStream(h, &st));
  const bool sym = oz_bound_gemm(h, ws, A, lda, B, ldb, opB);
  int* dmin = ws.P + (size_t)ws.mp * ws.np;
  fill_int<<<1, 32, 0, st>>>(dmin, 1, INT_MAX);
  min_valid<<<dim3((ws.m + 255) / 256, std::min(ws.n, OZ_MIN_COLS)), 256, 0, st>>>(
      ws.P, ws.mp, ws.m, ws.n, ws.eA, sym ? ws.eA : ws.eB, sym, dmin);
  int lmin = 0;
  CUDA_CHECK(cudaMemcpyAsync(&lmin, dmin, sizeof(int), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (lmin == INT_MAX) return false;
  *thr = oz_bound_value(ws, lmin);
  return true;
}

int oz_choose_slices(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                     const double* B, int ldb, int smax, cublasOperation_t opB) {
  double thr;
  // A or B is all zero: every S gives the exact result. 3 is the smallest S
  // that all variants run.
  if (!oz_bound_threshold(h, ws, A, lda, B, ldb, opB, &thr)) return std::min(3, smax);
  for (int S = 1; S <= smax; ++S) {
    double c = ws.enc != OZ_ENC_S7 ? (4.0 * S + 2) * std::ldexp(1.0, -8 * S)
                                   : (S + 3.0) * std::ldexp(1.0, -7 * S);
    if (c <= thr) return S;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Products and FP64 accumulation (Pairwise, Levelwise)
// ---------------------------------------------------------------------------
// acc (+)= P * w with w = 2^(-7*lvl) (7-bit) or 2^(4-8*lvl) (balanced). On the
// last call, scales back by 2^(eA+eB) and applies alpha/beta into C. Levels
// are visited from small to large weight. lower: entries i >= j only.
__global__ void accumulate(const int32_t* P, int mp, int m, int n, double w,
                           bool first, bool last, double* acc, const int* eA,
                           const int* eB, double alpha, double beta, double* C,
                           int ldc, bool lower) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y;
  if (i >= m || (lower && i < j)) return;
  size_t idx = i + (size_t)j * mp;
  double v = (double)P[idx] * w;
  if (!first) v += acc[idx];
  if (last) {
    double r = alpha * ldexp(v, eA[i] + eB[j]);
    double* c = C + i + (size_t)j * ldc;
    *c = (beta == 0.0) ? r : r + beta * *c;
  } else {
    acc[idx] = v;
  }
}

// One INT8 GEMM: P = sum over g consecutive slice pairs (s0+q, lvl-s0-q).
static void slice_gemm(cublasHandle_t h, const OzWorkspace& ws, int lvl, int s0, int g) {
  const int S = ws.S, kp = ws.kp, ld = (int)ws.ld;
  const int8_t* a = ws.Asl + (size_t)(s0 - 1) * kp;
  const int8_t* b = ws.Bsl + (size_t)(S - lvl + s0) * kp;
  const int32_t one = 1, zero = 0;
  CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, ws.mp, ws.np, g * kp, &one,
                            a, CUDA_R_8I, ld, b, CUDA_R_8I, ld, &zero, ws.P,
                            CUDA_R_32I, ws.mp, CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT));
}

// Slice products and accumulation into C (lower: entries i >= j only).
static void products(cublasHandle_t h, OzVariant v, OzWorkspace& ws, double alpha,
                     double beta, double* C, int ldc, bool lower, cudaStream_t st) {
  if ((v == OZ_FUSED_CRT) != (ws.enc == OZ_ENC_MOD)) { fprintf(stderr, "workspace/variant mismatch\n"); exit(1); }
  if (v == OZ_FUSED_CRT) {
    oz_mod_products(ws, alpha, beta, C, ldc, lower, st);
    return;
  }
  if (v == OZ_FUSED_7 || v == OZ_FUSED_8) {
    if ((ws.enc != OZ_ENC_S7) != (v == OZ_FUSED_8)) { fprintf(stderr, "workspace/variant mismatch\n"); exit(1); }
    oz_fused(ws, alpha, beta, C, ldc, lower, st);
    return;
  }
  if (ws.enc == OZ_ENC_U8 || ws.inter) { fprintf(stderr, "workspace/variant mismatch\n"); exit(1); }
  const int S = ws.S;
  const bool b8 = ws.enc == OZ_ENC_B8;
  // Work list: (level, first slice, number of pairs in one GEMM).
  struct Job { int lvl, s0, g; };
  std::vector<Job> jobs;
  const int gmax = std::max(1, (b8 ? OZ_KMAX_EXACT_B8 : OZ_KMAX_EXACT) / ws.kp);
  for (int lvl = S + 1; lvl >= 2; --lvl) {
    if (v == OZ_PAIRWISE) {
      for (int s = 1; s < lvl; ++s) jobs.push_back({lvl, s, 1});
    } else {
      for (int s0 = 1; s0 < lvl; s0 += gmax)
        jobs.push_back({lvl, s0, std::min(gmax, lvl - s0)});
    }
  }
  dim3 grid((ws.m + 255) / 256, ws.n);
  for (size_t q = 0; q < jobs.size(); ++q) {
    slice_gemm(h, ws, jobs[q].lvl, jobs[q].s0, jobs[q].g);
    if (oz_debug_skip & 2) continue;
    const double w = b8 ? std::ldexp(1.0, 4 - 8 * jobs[q].lvl)
                        : std::ldexp(1.0, -7 * jobs[q].lvl);
    accumulate<<<grid, 256, 0, st>>>(ws.P, ws.mp, ws.m, ws.n, w, q == 0,
                                     q + 1 == jobs.size(), ws.acc, ws.eA, ws.eB,
                                     alpha, beta, C, ldc, lower);
  }
  CUDA_CHECK(cudaGetLastError());
}

void oz_dgemm(cublasHandle_t h, OzVariant v, OzWorkspace& ws, double alpha,
              const double* A, int lda, const double* B, int ldb, double beta,
              double* C, int ldc, cublasOperation_t opB) {
  cudaStream_t st;
  CUBLAS_CHECK(cublasGetStream(h, &st));
  if (!(oz_debug_skip & 1)) oz_split(ws, A, lda, B, ldb, st, opB);
  products(h, v, ws, alpha, beta, C, ldc, false, st);
}

void oz_dsyrk(cublasHandle_t h, OzVariant v, OzWorkspace& ws, double alpha,
              const double* A, int lda, double beta, double* C, int ldc) {
  if (ws.m != ws.n) { fprintf(stderr, "oz_dsyrk: m != n\n"); exit(1); }
  cudaStream_t st;
  CUBLAS_CHECK(cublasGetStream(h, &st));
  if (!(oz_debug_skip & 1)) oz_split(ws, A, lda, A, lda, st, CUBLAS_OP_T);
  products(h, v, ws, alpha, beta, C, ldc, true, st);
}
