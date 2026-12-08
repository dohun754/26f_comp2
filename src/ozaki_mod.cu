// Fused-CRT: Ozaki scheme II on INT8 Tensor Cores, fused.
//
// Each row of A and each column of op(B) is scaled by a power of two to a
// 2-norm of at most 2^Q and truncated toward zero to integers A', B'. By
// Cauchy-Schwarz every entry of A'B' is below 2^(2Q) <= M/2 in magnitude,
// M = p_1 ... p_N, so A'B' is fixed by its residues modulo the N pairwise
// coprime moduli p_q <= 256 (the list of GEMMul8). The residues of A' and B'
// are centred INT8 values, and A'_q B'_q is exact in INT32 for k <= 131071
// (one launch sums at most OZ_MOD_KCHUNK of them; oz_alloc enforces the limit).
//
// One kernel computes a 128x64 tile of C. For q = 1..N it forms A'_q B'_q
// with mma.sync over a range of k, reduces it modulo p_q and adds it to the
// CRT sum, kept in registers as a 96-bit fixed-point fraction:
//   A'B' / M = sum_q rho_q y_q / p_q  (mod 1),
// with rho_q = A'_q B'_q mod p_q and y_q = (M / p_q)^-1 mod p_q; carries out
// of the fraction are the integer part and wrap away. The epilogue reads the
// fraction centred to [-1/2, 1/2), multiplies by M and undoes the scaling. No
// INT32 product is written to memory. A partial sum over k is bounded by the
// partial norms, so each range of OZ_MOD_KCHUNK is reconstructed on its own
// and added to C in FP64 (one more rounding per range).
//
// Error: the truncation of A and B only. With |a_ij| < 2^e_i, the row shift
// s_i and beta_i = s_i + e_i (likewise t_j, gamma_j for op(B)),
//   |c_ij - computed| <= k 2^(e_i + f_j) (2^-beta_i + 2^-gamma_j + N 2^-83)
// plus a few roundings of the result (2^-83 N: the 96-bit weights).

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>
#include <cstring>
#include "common.h"
#include "ozaki.h"

bool oz_bound_gemm(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                   const double* B, int ldb, cublasOperation_t opB);
double oz_bound_value(const OzWorkspace& ws, int lmin);

namespace {

__host__ __device__ constexpr int modulus(int q) {
  const int p[OZ_NMAX_MOD] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227,
                              223, 217, 211, 199, 197, 193, 191, 181, 179, 173};
  return p[q];
}

// Constants of N moduli.
struct ModConst {
  int N, Q;                        // 2^(2Q+1) <= M
  double scale;                    // M 2^(-2Q-96), rounded
  int p[OZ_NMAX_MOD];
  int c16[OZ_NMAX_MOD];            // 2^16 mod p, centred
  unsigned magic[OZ_NMAX_MOD];     // ceil(2^32 / p)
  unsigned w[OZ_NMAX_MOD][3];      // floor(y 2^96 / p), limb 2 most significant
};

__constant__ ModConst c_mod[OZ_NMAX_MOD + 1];

ModConst make_const(int N) {
  ModConst c{};
  c.N = N;
  std::vector<unsigned> M{1};  // little-endian 32-bit limbs
  for (int q = 0; q < N; ++q) {
    unsigned long long carry = 0;
    for (unsigned& l : M) {
      const unsigned long long t = (unsigned long long)l * modulus(q) + carry;
      l = (unsigned)t;
      carry = t >> 32;
    }
    if (carry) M.push_back((unsigned)carry);
  }
  const int bits = 32 * ((int)M.size() - 1) + (32 - __builtin_clz(M.back()));
  c.Q = (bits - 2) / 2;  // 2^(bits-1) <= M, so 2^(2Q+1) <= M
  long double md = 0;
  for (int i = (int)M.size() - 1; i >= 0; --i) md = md * 4294967296.0L + M[i];
  c.scale = std::ldexp((double)md, -2 * c.Q - 96);
  for (int q = 0; q < N; ++q) {
    const int p = modulus(q);
    c.p[q] = p;
    c.c16[q] = 65536 % p > p / 2 ? 65536 % p - p : 65536 % p;
    c.magic[q] = (unsigned)((0x100000000ULL + p - 1) / p);
    long long r = 1;  // (M / p) mod p
    for (int j = 0; j < N; ++j)
      if (j != q) r = r * modulus(j) % p;
    long long a = r, b = p, x0 = 1, x1 = 0;  // a x0 = r^-1 a (mod p)
    while (b) {
      const long long t = a / b;
      a -= t * b; std::swap(a, b);
      x0 -= t * x1; std::swap(x0, x1);
    }
    const long long y = ((x0 % p) + p) % p;
    const unsigned __int128 f = ((unsigned __int128)y << 96) / p;
    c.w[q][0] = (unsigned)f;
    c.w[q][1] = (unsigned)(f >> 32);
    c.w[q][2] = (unsigned)(f >> 64);
  }
  return c;
}

const ModConst& consts(int N) {
  static ModConst host[OZ_NMAX_MOD + 1];
  static bool ready = false;
  if (!ready) {
    for (int n = 1; n <= OZ_NMAX_MOD; ++n) host[n] = make_const(n);
    CUDA_CHECK(cudaMemcpyToSymbol(c_mod, host, sizeof host));
    ready = true;
  }
  if (N < 2 || N > OZ_NMAX_MOD) {
    fprintf(stderr, "fused-crt needs 2 <= N <= %d moduli\n", OZ_NMAX_MOD);
    exit(1);
  }
  return host[N];
}

// ---------------------------------------------------------------------------
// Scaling: exponent of the largest entry and a bound of the 2-norm
// ---------------------------------------------------------------------------
// Smallest e with |x| < 2^e (x != 0), as in ozaki.cu.
__device__ __forceinline__ int exp_bound(double x) {
  int ef = (int)((__double_as_longlong(x) >> 52) & 0x7ff);
  if (ef) return ef - 1022;
  int e;
  frexp(x, &e);
  return e;
}

// Running sums s2 of (x 2^-e)^2 and s1 of |x| 2^-e, e the largest exponent
// so far (OZ_EZERO before the first non-zero x). The power-of-two rescalings
// are exact.
struct Nrm {
  int e = OZ_EZERO;
  double s2 = 0.0, s1 = 0.0;
};

__device__ __forceinline__ void nrm_add(Nrm& a, double x) {
  if (x == 0.0) return;
  const int ex = exp_bound(x);
  if (ex > a.e) {
    a.s2 = ldexp(a.s2, 2 * (a.e - ex));
    a.s1 = ldexp(a.s1, a.e - ex);
    a.e = ex;
  }
  const double y = ldexp(x, -a.e);
  a.s2 = fma(y, y, a.s2);
  a.s1 += fabs(y);
}

__device__ __forceinline__ void nrm_merge(Nrm& a, const Nrm& b) {
  if (b.e > a.e) {
    a.s2 = ldexp(a.s2, 2 * (a.e - b.e)) + b.s2;
    a.s1 = ldexp(a.s1, a.e - b.e) + b.s1;
    a.e = b.e;
  } else {
    a.s2 += ldexp(b.s2, 2 * (b.e - a.e));
    a.s1 += ldexp(b.s1, b.e - a.e);
  }
}

// From a complete Nrm of a vector of length k: e, the smallest n with
// ||x||_2 <= 2^n and l >= ||x||_1 2^-e. A computed sum of k non-negative
// terms is at least (1 - gamma_k) times the exact one, and underflow lost
// less than 2^-1000. Since 1/4 <= s2, n - e is in [0, ceil((log2 k + 1) / 2)].
__device__ __forceinline__ void nrm_write(const Nrm& a, int k, int* eo, int* no, float* lo) {
  *eo = a.e;
  if (a.e == OZ_EZERO) {
    *no = OZ_EZERO;
    *lo = 0.f;
    return;
  }
  const double up = 1.0 + (k + 2) * 0x1.0p-52;
  int g;
  frexp(a.s2 * up + 0x1.0p-1000, &g);  // < 2^g, g >= -1
  *no = a.e + (g + 1) / 2;
  *lo = __double2float_ru(a.s1 * up + 0x1.0p-1000);
}

// Both kernels below sum a vector x of length k in the same order (phase l
// takes x[l], x[l+32], ..., then a butterfly over the 32 phases), so B and
// B^T give the same bits.
__device__ __forceinline__ void stats_finish(Nrm a, int k, bool write, int* eo, int* no,
                                             float* lo) {
  for (int off = 16; off > 0; off >>= 1) {
    Nrm b;
    b.e = __shfl_xor_sync(0xffffffffu, a.e, off);
    b.s2 = __shfl_xor_sync(0xffffffffu, a.s2, off);
    b.s1 = __shfl_xor_sync(0xffffffffu, a.s1, off);
    nrm_merge(a, b);
  }
  if (write && (threadIdx.x & 31) == 0) nrm_write(a, k, eo, no, lo);
}

// e, n, l of the rows of A (column-major, m x k); rows m..mp-1 get
// OZ_EZERO. Block (32, 32): thread (r, l) sums phase l of row i0 + r with
// coalesced reads; warp r then holds the 32 phases of row i0 + r.
__global__ void row_stats(const double* A, int lda, int m, int k, int mp, int* eo, int* no,
                          float* lo) {
  __shared__ Nrm sn[32][33];
  const int i0 = blockIdx.x * 32, i = i0 + threadIdx.x;
  Nrm a;
  if (i < m)
    for (int j = threadIdx.y; j < k; j += 32) nrm_add(a, A[i + (size_t)j * lda]);
  sn[threadIdx.y][threadIdx.x] = a;
  __syncthreads();
  const int r = i0 + threadIdx.y;
  stats_finish(sn[threadIdx.x][threadIdx.y], k, r < mp, eo + r, no + r, lo + r);
}

// The same for the columns of B (k x n): one warp per column.
__global__ void col_stats(const double* B, int ldb, int k, int n, int np, int* eo, int* no,
                          float* lo) {
  const int j = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (j >= np) return;
  Nrm a;
  if (j < n)
    for (int p = lane; p < k; p += 32) nrm_add(a, B[p + (size_t)j * ldb]);
  stats_finish(a, k, true, eo + j, no + j, lo + j);
}

// Lower bound of min over the non-zero rows i < m and columns j < n (i >= j
// if lower) of
//   (ks L_ij - 20 2^-85 2^(gA_i + gB_j)) / (2^gA_i lB_j + 2^gB_j lA_i),
// g = n - e, L the FP32 bound GEMM, in float with directed rounding; 0 if
// some numerator is not positive. out[1] gets its bits (non-negative floats
// order like their bits), out[0] the minimum of L over the same entries (as
// min_valid in ozaki.cu: the threshold of Fused-8). Columns as in min_valid.
__global__ void bound_ratio(const float* L, int mp, int m, int n, const int* eA,
                            const int* nA, const float* lA, const int* eB, const int* nB,
                            const float* lB, bool lower, float ks, int* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = INT_MAX, lmin = INT_MAX;
  if (i < m && eA[i] != OZ_EZERO) {
    const int gA = nA[i] - eA[i];
    const float sA = __int_as_float((gA + 127) << 23), la = lA[i];
    for (int j = blockIdx.y; j < n && (!lower || j <= i); j += gridDim.y) {
      if (eB[j] == OZ_EZERO) continue;
      const int gB = nB[j] - eB[j];
      const float x = L[i + (size_t)j * mp];
      const float eps = __fmul_ru(5 * 0x1.0p-83f, __int_as_float((gA + gB + 127) << 23));
      const float num = __fsub_rd(__fmul_rd(ks, x), eps);
      const float den = __fadd_ru(__fmul_ru(sA, lB[j]),
                                  __fmul_ru(__int_as_float((gB + 127) << 23), la));
      v = min(v, num > 0.f ? __float_as_int(__fdiv_rd(num, den)) : 0);
      lmin = min(lmin, __float_as_int(x));
    }
  }
  v = block_min(v);
  lmin = block_min(lmin);
  if (threadIdx.x == 0 && v != INT_MAX) {
    atomicMin(out + 1, v);
    atomicMin(out, lmin);
  }
}

__global__ void fill_int_max(int* x) {
  x[0] = x[1] = INT_MAX;
}

// ---------------------------------------------------------------------------
// Residues
// ---------------------------------------------------------------------------
// Centred residues of X 2^up (up <= 25) for moduli q..N-1, negated if neg,
// to dst[q * stride].
template <int N, int q = 0>
__device__ __forceinline__ void put_residues(unsigned long long X, int up, bool neg,
                                             int8_t* dst, size_t stride) {
  if constexpr (q < N) {
    constexpr int p = modulus(q);
    constexpr unsigned c32 = (unsigned)((1ULL << 32) % p);
    // X < 2^53: (X >> 32) c32 + (X mod 2^32 mod p) < 2^30, so 32-bit
    // remainders by the constant p suffice.
    unsigned r = ((unsigned)(X >> 32) * c32 + (unsigned)X % p) % p;
    if (up) r = r * ((1u << up) % p) % p;
    if (neg && r) r = p - r;
    dst[q * stride] = (int8_t)(r > p / 2 ? (int)r - p : (int)r);  // p = 256: [-128, 127]
    put_residues<N, q + 1>(X, up, neg, dst, stride);
  }
}

// Residues of trunc(x 2^s), read off the significand with integer shifts.
// With |x| <= ||row||_2 <= 2^n and s = Q - n, trunc(x 2^s) = M 2^sh with
// sh <= Q - 53 <= 24 (Q <= 77), or M >> -sh.
template <int N>
__device__ __forceinline__ void residues(double x, int s, int8_t* dst, size_t stride) {
  const long long bits = __double_as_longlong(x);
  const int ef = (int)((bits >> 52) & 0x7ff);
  unsigned long long M = bits & 0xfffffffffffffULL;
  int ex = -1021;  // |x| = M 2^(ex-53)
  if (ef) { M |= 1ULL << 52; ex = ef - 1022; }
  const int sh = ex - 53 + s;
  const unsigned long long X = sh >= 0 ? M : (sh > -64 ? M >> -sh : 0ULL);
  put_residues<N>(X, (sh > 0 && X) ? sh : 0, bits < 0, dst, stride);
}

// Rows of A (column-major) -> rows of Asl, transposed through shared memory
// (as split_rows in ozaki.cu). Also op(B) = B^T with the rows of B.
template <int N>
__global__ void res_rows(const double* A, int lda, int m, int k, int mp, int kp, size_t ld,
                         int Q, const int* nA, int8_t* Asl) {
  __shared__ double tile[32][33];
  const int i0 = blockIdx.y * 32, j0 = blockIdx.x * 32;
  for (int r = 0; r < 32; r += 8) {
    const int i = i0 + threadIdx.x, j = j0 + threadIdx.y + r;
    tile[threadIdx.y + r][threadIdx.x] = (i < m && j < k) ? A[i + (size_t)j * lda] : 0.0;
  }
  __syncthreads();
  for (int r = 0; r < 32; r += 8) {
    const int i = i0 + threadIdx.y + r, j = j0 + threadIdx.x;
    if (i >= mp || j >= kp) continue;
    residues<N>(tile[threadIdx.x][threadIdx.y + r], Q - nA[i], Asl + i * ld + j, kp);
  }
}

// Columns of B (k x n) -> columns of Bsl.
template <int N>
__global__ void res_cols(const double* B, int ldb, int k, int n, int kp, size_t ld, int Q,
                         const int* nB, int8_t* Bsl) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
  if (p >= kp) return;
  const double x = (j < n && p < k) ? B[p + (size_t)j * ldb] : 0.0;
  residues<N>(x, Q - nB[j], Bsl + j * ld + p, kp);
}

template <int N>
void residues_launch(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
                     bool tb, int Q, cudaStream_t st) {
  res_rows<N><<<dim3(ws.kp / 32, ws.mp / 32), dim3(32, 8), 0, st>>>(
      A, lda, ws.m, ws.k, ws.mp, ws.kp, ws.ld, Q, ws.nA, ws.Asl);
  if (ws.symB) return;
  if (tb)
    res_rows<N><<<dim3(ws.kp / 32, ws.np / 32), dim3(32, 8), 0, st>>>(
        B, ldb, ws.n, ws.k, ws.np, ws.kp, ws.ld, Q, ws.nB, ws.Bsl);
  else
    res_cols<N><<<dim3((ws.kp + 255) / 256, ws.np), 256, 0, st>>>(
        B, ldb, ws.k, ws.n, ws.kp, ws.ld, Q, ws.nB, ws.Bsl);
}

template <int N>
void residues_dispatch(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
                       bool tb, int Q, cudaStream_t st) {
  if (ws.S == N) residues_launch<N>(ws, A, lda, B, ldb, tb, Q, st);
  else if constexpr (N < OZ_NMAX_MOD) residues_dispatch<N + 1>(ws, A, lda, B, ldb, tb, Q, st);
}

// eA, nA, lA (and eB, nB, lB unless op(B) = A^T, whose residues are those of A).
void stats(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
           cublasOperation_t opB, cudaStream_t st) {
  const bool tb = opB != CUBLAS_OP_N;
  ws.symB = tb && A == B && lda == ldb && ws.m == ws.n;
  row_stats<<<ws.mp / 32, dim3(32, 32), 0, st>>>(A, lda, ws.m, ws.k, ws.mp, ws.eA, ws.nA,
                                                 ws.lA);
  if (ws.symB) return;
  if (tb)
    row_stats<<<ws.np / 32, dim3(32, 32), 0, st>>>(B, ldb, ws.n, ws.k, ws.np, ws.eB, ws.nB,
                                                   ws.lB);
  else
    col_stats<<<(ws.np * 32 + 255) / 256, 256, 0, st>>>(B, ldb, ws.k, ws.n, ws.np, ws.eB,
                                                        ws.nB, ws.lB);
}

// ---------------------------------------------------------------------------
// Fused products and CRT
// ---------------------------------------------------------------------------
constexpr int BM = 128, BN = 64, BK = 128;  // block tile (kp is a multiple of 128)
constexpr int WM = 32, WN = 32;             // warp tile
constexpr int WARPS_N = BN / WN;
constexpr int THREADS = 32 * (BM / WM) * WARPS_N;
constexpr int MT = WM / 8, NT = WN / 8;     // m8 and n8 tiles per warp
constexpr int H = BK / 16;                  // 16-byte pieces per row and k-tile
constexpr int STAGE = (BM + BN) * BK;
constexpr int A_PER_T = BM * H / THREADS, B_PER_T = BN * H / THREADS;  // 16-byte loads
constexpr int GROUP_M = 8;                  // block rows per raster group
static_assert(OZ_MOD_KCHUNK % BK == 0, "k ranges of whole tiles");

// Byte offset of 16-byte piece h of row r in a [rows][128] tile. Each row
// spans all 32 banks; XOR-ing the piece with r & 7 puts the same piece of 8
// consecutive rows (one fragment load) into 8 different bank quads.
__device__ __forceinline__ int swz(int r, int h) { return r * BK + ((h ^ (r & 7)) << 4); }

// Four m8 x k16 INT8 fragments (rows r_i + lane & 7 of piece h, i = 0..3, from
// the addresses of lanes 8i..8i+7); fallback: one 32-bit load per fragment.
__device__ __forceinline__ void frag4(const int8_t* base, int r0, int h, int lane, int (&f)[4]) {
#if __CUDA_ARCH__ >= 750
  const unsigned a = (unsigned)__cvta_generic_to_shared(base + swz(r0 + (lane >> 3) * 8 + (lane & 7), h));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3]) : "r"(a));
#else
#pragma unroll
  for (int i = 0; i < 4; ++i)
    f[i] = *reinterpret_cast<const int*>(base + swz(r0 + i * 8 + (lane >> 2), h) + (lane & 3) * 4);
#endif
}

// D += A * B for one m8n8k16 tile of s8 operands.
__device__ __forceinline__ void mma(int& c0, int& c1, int a, int b) {
#if __CUDA_ARCH__ >= 750
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
               : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#else
  // The same fragments without INT8 Tensor Cores (tests on sm_70): lane
  // (g, t) holds bytes 4t..4t+3 of row g of A and of column g of B, and
  // C[g][2t], C[g][2t+1].
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int s0 = 0, s1 = 0;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int av = __shfl_sync(0xffffffffu, a, g * 4 + q);
    s0 = __dp4a(av, __shfl_sync(0xffffffffu, b, 8 * t + q), s0);
    s1 = __dp4a(av, __shfl_sync(0xffffffffu, b, 8 * t + 4 + q), s1);
  }
  c0 += s0;
  c1 += s1;
#endif
}

// x mod p in [0, p) for |x| < 2^31: with x = h 2^16 + l, l in [0, 2^16), and
// c = 2^16 mod p centred (|c| <= 128), v = h c + l + 2^15 p is in
// (0, 2^24), where floor(v / p) = umulhi(v, ceil(2^32 / p)) exactly (p <= 256).
__device__ __forceinline__ unsigned mod_p(int x, int p, int c16, unsigned magic) {
  const unsigned v = (unsigned)((x >> 16) * c16 + (x & 0xffff) + (p << 15));
  return v - __umulhi(v, magic) * (unsigned)p;
}

// f += r w (mod 1) for 96-bit fractions; r < 2^8.
__device__ __forceinline__ void mac96(unsigned (&f)[3], unsigned r, unsigned w0, unsigned w1,
                                      unsigned w2) {
  asm("mad.lo.cc.u32 %0, %3, %4, %0;\n\t"
      "madc.lo.cc.u32 %1, %3, %5, %1;\n\t"
      "madc.lo.u32 %2, %3, %6, %2;\n\t"
      "mad.hi.cc.u32 %1, %3, %4, %1;\n\t"
      "madc.hi.u32 %2, %3, %5, %2;"
      : "+r"(f[0]), "+r"(f[1]), "+r"(f[2])
      : "r"(r), "r"(w0), "r"(w1), "r"(w2));
}

// The fraction as a signed 96-bit integer (two's complement), in double.
__device__ __forceinline__ double frac_to_double(const unsigned (&f)[3]) {
  const long long hi = (long long)(((unsigned long long)f[2] << 32) | f[1]);
  return fma((double)hi, 0x1.0p32, (double)f[0]);
}

// 2^e as a double (0 below the subnormal range).
__device__ __forceinline__ double pow2(int e) {
  return (e >= -1022 && e <= 1023) ? __longlong_as_double((long long)(e + 1023) << 52)
                                   : ldexp(1.0, max(e, -2000));
}

__global__ void __launch_bounds__(THREADS, 1)
mod_kernel(const int8_t* __restrict__ Asl, const int8_t* __restrict__ Bsl, size_t ld, int kp,
           int kt0, int KT, int mp, int nbm, int nbn, int N, const int* __restrict__ nA,
           const int* __restrict__ nB, int m, int n, double alpha, double beta, double* C,
           int ldc, bool lower) {
  // Raster over the nbm x nbn blocks: groups of GROUP_M block rows,
  // column-major inside a group, so that the blocks running at the same time
  // share tiles of A and of B in L2.
  const int L = blockIdx.x, gw = GROUP_M * nbn, g0 = L / gw * GROUP_M;
  const int gs = min(nbm - g0, GROUP_M);
  const int m0 = (g0 + (L % gw) % gs) * BM, n0 = (L % gw) / gs * BN;
  if (lower && m0 + BM <= n0) return;  // above the diagonal
  // Two stages of [BM][BK] residues of A and [BN][BK] of B; the next k-tile
  // goes to the idle stage while the current one is read.
  __shared__ __align__(16) int8_t sm[2][STAGE];
  const ModConst& mc = c_mod[N];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int wm = (warp / WARPS_N) * WM, wn = (warp % WARPS_N) * WN;
  const int T = N * KT;  // KT k-tiles from kt0 per modulus

  // Load u of a thread moves 16-byte piece c % H of row c / H, c = tid + u
  // THREADS. Rows mp.. of the last block row are zero.
  int4 ra[A_PER_T], rb[B_PER_T];
  auto load = [&](int t) {
    const int q = t / KT;
    const size_t off = (size_t)q * kp + (size_t)(kt0 + t - q * KT) * BK;
#pragma unroll
    for (int u = 0; u < A_PER_T; ++u) {
      const int c = tid + u * THREADS, r = c / H;
      ra[u] = m0 + r < mp
                  ? *reinterpret_cast<const int4*>(Asl + (size_t)(m0 + r) * ld + off + (c % H) * 16)
                  : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < B_PER_T; ++u) {
      const int c = tid + u * THREADS;
      rb[u] = *reinterpret_cast<const int4*>(Bsl + (size_t)(n0 + c / H) * ld + off + (c % H) * 16);
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int u = 0; u < A_PER_T; ++u) {
      const int c = tid + u * THREADS;
      *reinterpret_cast<int4*>(sm[buf] + swz(c / H, c % H)) = ra[u];
    }
#pragma unroll
    for (int u = 0; u < B_PER_T; ++u) {
      const int c = tid + u * THREADS;
      *reinterpret_cast<int4*>(sm[buf] + BM * BK + swz(c / H, c % H)) = rb[u];
    }
  };

  int acc[MT][NT][2];
  unsigned fr[MT][NT][2][3];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        acc[i][j][c] = 0;
        fr[i][j][c][0] = fr[i][j][c][1] = fr[i][j][c][2] = 0;
      }

  static_assert(MT == 4 && NT == 4, "frag4 loads four tiles");
  auto compute = [&](int buf, int kk) {
    const int8_t* As = sm[buf];
    const int8_t* Bs = As + BM * BK;
    int a[MT], b[NT];
    frag4(As, wm, kk, lane, a);
    frag4(Bs, wn, kk, lane, b);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) mma(acc[i][j][0], acc[i][j][1], a[i], b[j]);
  };

  load(0);
  store(0);
  __syncthreads();
  for (int t = 0, kt = 0; t < T; ++t) {
    const int cur = t & 1;
    const bool next = t + 1 < T;
    if (next) load(t + 1);
#pragma unroll
    for (int kk = 0; kk < H; ++kk) compute(cur, kk);
    if (next) store(cur ^ 1);
    __syncthreads();
    if (++kt == KT) {  // modulus q done: fold its product into the CRT sum
      kt = 0;
      const int q = t / KT;
      const int p = mc.p[q], c16 = mc.c16[q];
      const unsigned mg = mc.magic[q], w0 = mc.w[q][0], w1 = mc.w[q][1], w2 = mc.w[q][2];
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            mac96(fr[i][j][c], mod_p(acc[i][j][c], p, c16, mg), w0, w1, w2);
            acc[i][j][c] = 0;
          }
    }
  }

  // A'B' = fraction * M, scaled back by 2^-(s_i + t_j) = 2^(nA + nB - 2Q).
  const double sc = mc.scale;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int row = m0 + wm + i * 8 + g, col = n0 + wn + j * 8 + tig * 2 + c;
        if (row >= m || col >= n || (lower && row < col)) continue;
        const double r = alpha * (frac_to_double(fr[i][j][c]) * sc * pow2(nA[row] + nB[col]));
        double* pc = C + row + (size_t)col * ldc;
        *pc = (beta == 0.0) ? r : r + beta * *pc;
      }
}

}  // namespace

int oz_modulus(int q) { return modulus(q); }

int oz_mod_bits(int N) { return consts(N).Q; }

void oz_mod_split(OzWorkspace& ws, const double* A, int lda, const double* B, int ldb,
                  cudaStream_t st, cublasOperation_t opB) {
  const int Q = consts(ws.S).Q;
  const bool tb = opB != CUBLAS_OP_N;
  if (!(ws.stA == A && ws.stB == B && ws.st_lda == lda && ws.st_ldb == ldb && ws.st_tb == tb &&
        ws.st_m == ws.m && ws.st_n == ws.n && ws.st_k == ws.k))
    stats(ws, A, lda, B, ldb, opB, st);
  ws.stA = ws.stB = nullptr;
  residues_dispatch<2>(ws, A, lda, B, ldb, opB != CUBLAS_OP_N, Q, st);
  CUDA_CHECK(cudaGetLastError());
}

void oz_mod_products(const OzWorkspace& ws, double alpha, double beta, double* C, int ldc,
                     bool lower, cudaStream_t st) {
  consts(ws.S);
  const int nbm = (ws.mp + BM - 1) / BM, nbn = ws.np / BN;
  const int KT = ws.kp / BK, KC = OZ_MOD_KCHUNK / BK;
  for (int kt0 = 0; kt0 < KT; kt0 += KC)
    mod_kernel<<<nbm * nbn, THREADS, 0, st>>>(
        ws.Asl, ws.symB ? ws.Asl : ws.Bsl, ws.ld, ws.kp, kt0, std::min(KC, KT - kt0), ws.mp,
        nbm, nbn, ws.S, ws.nA, ws.symB ? ws.nA : ws.nB, ws.m, ws.n, alpha,
        kt0 == 0 ? beta : 1.0, C, ldc, lower);
  CUDA_CHECK(cudaGetLastError());
}

// Condition of oz_choose_slices with the Fused-CRT bound. Per entry the error is at
// most 2^-s_i ||b_j||_1 + 2^-t_j ||a_i||_1 + N 2^-88 M 2^-(s_i+t_j); with
// s_i = Q - nA_i and M < 2^(2Q+3) this is at most
//   2^(e_i+f_j) (2^-Q (2^gA_i lB_j + 2^gB_j lA_i) + N 2^-85 2^(gA_i+gB_j)),
// and the bound GEMM gives k u (|A||B|)_ij >= 2^(e_i+f_j) k sigma L_ij with
// sigma = 2^-83 (1 - (k+2) 2^-23). So N qualifies if 2^-Q <= R, R the
// minimum of bound_ratio (N <= 20 in its last term). Needs the FP16 bound
// (not oz_tune bit 32). One probe: the bound GEMM, the statistics and one
// pass over L, which also gives *thr, the threshold of oz_bound_threshold.
// Returns the smallest such N <= nmax, 0 if none, or -1 if A or B is all
// zero (the result is then exact; *thr is not set).
static int moduli_for(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                      const double* B, int ldb, int nmax, cublasOperation_t opB,
                      double* thr) {
  if (oz_tune & 32) { fprintf(stderr, "fused-crt: no INT8 bound (oz_tune bit 32)\n"); exit(1); }
  cudaStream_t st;
  CUBLAS_CHECK(cublasGetStream(h, &st));
  oz_bound_gemm(h, ws, A, lda, B, ldb, opB);
  stats(ws, A, lda, B, ldb, opB, st);
  ws.stA = A; ws.stB = B; ws.st_lda = lda; ws.st_ldb = ldb; ws.st_tb = opB != CUBLAS_OP_N;
  ws.st_m = ws.m; ws.st_n = ws.n; ws.st_k = ws.k;
  const double ks = ws.k * std::ldexp(1.0 - (ws.k + 2) * std::ldexp(1.0, -23), -83);
  float ksf = (float)ks;
  if ((double)ksf > ks) ksf = std::nextafter(ksf, 0.f);
  int* out = ws.P + (size_t)ws.mp * ws.np;
  fill_int_max<<<1, 1, 0, st>>>(out);
  const bool sym = ws.symB;
  bound_ratio<<<dim3((ws.m + 255) / 256, std::min(ws.n, OZ_MIN_COLS)), 256, 0, st>>>(
      reinterpret_cast<const float*>(ws.P), ws.mp, ws.m, ws.n, ws.eA, ws.nA, ws.lA,
      sym ? ws.eA : ws.eB, sym ? ws.nA : ws.nB, sym ? ws.lA : ws.lB, sym, ksf, out);
  int bits[2];
  CUDA_CHECK(cudaMemcpyAsync(bits, out, sizeof bits, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  if (bits[1] == INT_MAX) return -1;
  *thr = oz_bound_value(ws, bits[0]);
  float R;
  memcpy(&R, &bits[1], sizeof R);
  for (int N = 2; N <= std::min(nmax, OZ_NMAX_MOD); ++N)
    if (std::ldexp(1.0, -consts(N).Q) <= (double)R) return N;
  return 0;
}

int oz_choose_moduli(cublasHandle_t h, OzWorkspace& ws, const double* A, int lda,
                     const double* B, int ldb, int nmax, cublasOperation_t opB) {
  if (ws.enc != OZ_ENC_MOD) {
    fprintf(stderr, "oz_choose_moduli: not a fused-crt workspace\n");
    exit(1);
  }
  consts(2);
  double thr;
  const int N = moduli_for(h, ws, A, lda, B, ldb, nmax, opB, &thr);
  if (N == 0) ws.stA = ws.stB = nullptr;  // fallback: the statistics are not reused
  return N < 0 ? 2 : N;  // 2: exact result
}

// Fit to the TITAN RTX at m = n = 8192, phi = 0.5, k = 256 ... 2048 (Fused-8 S = 8,
// Fused-CRT N = 14; within 3% there): a per entry of C (slicing, epilogue), b per
// INT8 product and unit of k.
double oz_predict_seconds(OzVariant v, int S, int m, int n, int k) {
  const bool crt = v == OZ_FUSED_CRT;
  const double a = crt ? 5.54e-11 : 5.45e-11, b = crt ? 2.04e-14 : 1.19e-14;
  const double P = crt ? S : S * (S + 1) / 2.0;
  return (double)m * n * (a + b * P * k);
}

OzVariant oz_choose_scheme(cublasHandle_t h, OzWorkspace& w8, OzWorkspace& wc,
                           const double* A, int lda, const double* B, int ldb, int* S,
                           cublasOperation_t opB) {
  if (w8.enc != OZ_ENC_B8 || wc.enc != OZ_ENC_MOD) {
    fprintf(stderr, "oz_choose_scheme: needs fused-8 (balanced) and fused-crt workspaces\n");
    exit(1);
  }
  consts(2);
  double thr;
  const int nc = moduli_for(h, wc, A, lda, B, ldb, wc.Smax, opB, &thr);
  if (nc < 0) {  // exact result
    *S = 2;
    return OZ_FUSED_CRT;
  }
  int s8 = 0;  // Fused-8 runs 3 <= S <= 10 (bound as in oz_choose_slices)
  for (int s = 3; s <= std::min(w8.Smax, 10) && !s8; ++s)
    if ((4.0 * s + 2) * std::ldexp(1.0, -8 * s) <= thr) s8 = s;
  const int m = wc.m, n = wc.n, k = wc.k;
  if (nc && (!s8 || oz_predict_seconds(OZ_FUSED_CRT, nc, m, n, k) <
                        oz_predict_seconds(OZ_FUSED_8, s8, m, n, k))) {
    *S = nc;
    return OZ_FUSED_CRT;
  }
  wc.stA = wc.stB = nullptr;  // not split next
  *S = s8;
  return OZ_FUSED_8;
}
