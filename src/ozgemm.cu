// Driver for the emulated DGEMM: correctness checks, accuracy and timing.
//
//   ozgemm check [--only fused-crt]      self-tests (PASS/FAIL lines)
//   ozgemm acc  --n N --phi a,b --slices s1,s2,... [--variant v] [--k K] [--enc e]
//               [--tune T]
//   ozgemm perf --sizes n1,n2 --slices s1,s2 --variants fused-7,fused-8 [--k K]
//               [--enc e] [--tune T] [--parts 0] [--dgemm 0]
//               (--parts 0: total time only; --dgemm 0: no cuBLAS DGEMM row)
//   ozgemm auto --n N --phi a,b [--tune 32]   automatic number of slices
//   ozgemm chol --sizes n1,n2 --nb b1,b2 --methods m1,m2 [--phi p] [--reps r]
//               [--accmax N] [--tune T]  blocked Cholesky (see run_chol)
//   ozgemm cpu  --sizes n1,n2 --threads t1,t2 [--accn N] [--omp 1]
//                                        host DGEMM: OpenBLAS (if linked), own OpenMP
//   ozgemm xfer --sizes n1,n2            PCIe copies of A, B (to GPU) and C (back)
//   ozgemm once --n N --slices S --variant v [--k K] [--enc e] [--tune T]
//                                        one call (profilers)
//
// Variants by name (ozaki.h): pairwise, levelwise, fused-7, fused-8,
// fused-crt and, in chol, hybrid; also by number (1 ... 6, or v1 ... v6 as in
// the scripts that recorded the data). The output uses the names.
// CSV goes to stdout; lines starting with '#' are comments.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <omp.h>
#include "args.h"
#include "common.h"
#include "chol.h"
#include "ozaki.h"
#include "testutil.h"
#ifdef OZ_HAVE_CBLAS
#include <cblas.h>
#include <lapacke.h>
#endif

using std::string;
using std::vector;

static bool have_imma() {
  int dev, major, minor;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  return major * 10 + minor >= 75;
}

static void native_dgemm(cublasHandle_t h, Problem& p, double alpha = 1.0,
                         double beta = 0.0) {
  CUBLAS_CHECK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, p.m, p.n, p.k, &alpha, p.A,
                           p.m, p.B, p.k, &beta, p.C, p.m));
}

static void emulated(cublasHandle_t h, OzVariant v, OzWorkspace& ws, Problem& p,
                     double alpha = 1.0, double beta = 0.0) {
  oz_dgemm(h, v, ws, alpha, p.A, p.m, p.B, p.k, beta, p.C, p.m);
}

// T = X^T for X of size rows x cols (column-major, packed).
static void transpose(cublasHandle_t h, const double* X, int rows, int cols, double* T) {
  const double one = 1.0, zero = 0.0;
  CUBLAS_CHECK(cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, cols, rows, &one, X, rows, &zero,
                           T, cols, T, cols));
}

static vector<double> to_host(const double* d, size_t n) {
  vector<double> v(n);
  CUDA_CHECK(cudaMemcpy(v.data(), d, n * 8, cudaMemcpyDeviceToHost));
  return v;
}

// ---------------------------------------------------------------------------
// check
// ---------------------------------------------------------------------------
static int failures = 0;
static void report(bool ok, const string& what) {
  printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

// Signed 7-bit slices must be in [-127, 127] and rebuild A up to 2^(e_i - 7S)
// per entry; u8 slices rebuild A from below up to 2^(e_i + 1 - 8S); balanced
// slices (leading digit in [-64, 64]) rebuild A up to 2^(e_i + 1 - 8S).
static void check_split(int m, int k, int S, double phi, OzVariant v, int enc = -1) {
  Problem p(m, 8, k, phi, 11, false, nullptr);
  OzWorkspace ws;
  oz_alloc(ws, m, 8, k, S, v, enc);
  oz_split(ws, p.A, m, p.B, k, 0);
  vector<double> A((size_t)m * k);
  vector<int8_t> sl((size_t)ws.mp * ws.ld);
  vector<int> e(ws.mp);
  CUDA_CHECK(cudaMemcpy(A.data(), p.A, A.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(sl.data(), ws.Asl, sl.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(e.data(), ws.eA, e.size() * 4, cudaMemcpyDeviceToHost));
  bool range = true, rebuild = true, pad = true;
  for (int i = 0; i < ws.mp; ++i)
    for (int j = 0; j < ws.kp; ++j) {
      double x = 0.0;
      for (int s = 0; s < S; ++s) {
        int8_t d = sl[(size_t)i * ws.ld + oz_slot_offset(ws, s, j)];
        if (i >= m || j >= k) pad &= (d == 0);
        if (ws.enc == OZ_ENC_U8) {
          x += s ? std::ldexp((double)(uint8_t)d, -7 - 8 * s) : std::ldexp((double)d, -7);
        } else if (ws.enc == OZ_ENC_B8) {
          if (s == 0) range &= (d >= -64 && d <= 64);
          x += std::ldexp((double)d, -6 - 8 * s);
        } else {
          range &= (d >= -127);
          x += std::ldexp((double)d, -7 * (s + 1));
        }
      }
      if (i < m && j < k) {
        double a = A[i + (size_t)j * m], r = a - std::ldexp(x, e[i]);
        if (ws.enc == OZ_ENC_U8) rebuild &= r >= 0.0 && r < std::ldexp(1.0, e[i] + 1 - 8 * S);
        else if (ws.enc == OZ_ENC_B8) rebuild &= std::fabs(r) <= std::ldexp(1.0, e[i] + 1 - 8 * S);
        else rebuild &= std::fabs(r) <= std::ldexp(1.0, e[i] - 7 * S);
      }
    }
 report(range && rebuild && pad,
         "split " + variant_label(v) + " enc=" + std::to_string(ws.enc) + " m=" + std::to_string(m) + " k=" +
             std::to_string(k) + " S=" + std::to_string(S) + " phi=" + std::to_string(phi));
  oz_free(ws);
}

static void check_gemm(cublasHandle_t h, int m, int n, int k, int S, double phi,
                       double alpha, double beta) {
  Problem p(m, n, k, phi, 7 + m + n + k, true, h);
  vector<double> C0((size_t)m * n), out[5];
  // beta != 0 needs a defined C; compare against alpha*R + beta*C0.
  gen_matrix(p.C, m, n, m, 1.0, 99);
  CUDA_CHECK(cudaMemcpy(C0.data(), p.C, C0.size() * 8, cudaMemcpyDeviceToHost));
  vector<double> R((size_t)m * n);
  CUDA_CHECK(cudaMemcpy(R.data(), p.R, R.size() * 8, cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < R.size(); ++i) R[i] = alpha * R[i] + beta * C0[i];
  CUDA_CHECK(cudaMemcpy(p.R, R.data(), R.size() * 8, cudaMemcpyHostToDevice));
  if (alpha != 1.0) {  // scale |A||B| the same way for the normwise metric
    vector<double> ab((size_t)m * n);
    CUDA_CHECK(cudaMemcpy(ab.data(), p.AB, ab.size() * 8, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < ab.size(); ++i)
      ab[i] = std::fabs(alpha) * ab[i] + std::fabs(beta * C0[i]);
    CUDA_CHECK(cudaMemcpy(p.AB, ab.data(), ab.size() * 8, cudaMemcpyHostToDevice));
  }

  char tag[160];
  snprintf(tag, sizeof tag, "m=%d n=%d k=%d S=%d phi=%.1f alpha=%.1f beta=%.1f", m, n,
           k, S, phi, alpha, beta);
  native_dgemm(h, p, alpha, beta);
  ErrStats en = compare(p.C, p.R, p.AB, m, n);
  printf("# dgemm   %s max_rel=%.3e max_ab=%.3e\n", tag, en.max_rel, en.max_ab);

  int vmax = have_imma() && S >= 3 && S <= 10 ? 4 : 2;
  vector<int> eA, eB;
  // Variants 1..vmax with their default encodings, then Levelwise with balanced
  // slices (result in out[0]).
  for (int q = 1; q <= vmax + 1; ++q) {
    const int v = q <= vmax ? q : 2, enc = q <= vmax ? -1 : OZ_ENC_B8, o = q <= vmax ? q : 0;
    const string name = variant_label(v, q > vmax);
    OzWorkspace ws;
    oz_alloc(ws, m, n, k, S, (OzVariant)v, enc);
    CUDA_CHECK(cudaMemcpy(p.C, C0.data(), C0.size() * 8, cudaMemcpyHostToDevice));
    emulated(h, (OzVariant)v, ws, p, alpha, beta);
    CUDA_CHECK(cudaDeviceSynchronize());
    ErrStats e = compare(p.C, p.R, p.AB, m, n);
    out[o].resize((size_t)m * n);
    CUDA_CHECK(cudaMemcpy(out[o].data(), p.C, out[o].size() * 8, cudaMemcpyDeviceToHost));
    printf("# %-8s %s max_rel=%.3e max_ab=%.3e\n", name.c_str(), tag, e.max_rel, e.max_ab);
    // A priori bound per entry, with w = k 2^(eA_i + eB_j):
    //   slicing tail and dropped pairs   (S+3) 2^(-7S) w     (8-bit: (4S+2) 2^(-8S) w)
    //   FP64 sum of the INT32 products   (#terms + 2) u w    (Fused-8: (2 #chunks + 4) u w)
    // plus 2u |beta c0| for the update.
    eA.resize(ws.mp);
    eB.resize(ws.np);
    CUDA_CHECK(cudaMemcpy(eA.data(), ws.eA, eA.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(eB.data(), ws.eB, eB.size() * 4, cudaMemcpyDeviceToHost));
    double terms = v == OZ_PAIRWISE ? S * (S + 1) / 2.0 : S;
    double cS = (S + 3) * std::ldexp(1.0, -7 * S) + (terms + 2) * 0x1.0p-53;
    if (ws.enc == OZ_ENC_B8)
      cS = (4 * S + 2) * std::ldexp(1.0, -8 * S) + (terms + 2) * 0x1.0p-53;
    if (v == OZ_FUSED_8)
      cS = (4 * S + 2) * std::ldexp(1.0, -8 * S) +
           (2 * oz_k_chunks(ws, OZ_FUSED_8) + 4) * 0x1.0p-53;
    double worst = 0.0;  // max of error / bound
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) {
        size_t q = i + (size_t)j * m;
        double w = (double)k * std::ldexp(1.0, eA[i] + eB[j]);
        double bound = std::fabs(alpha) * cS * w + 0x1.0p-52 * std::fabs(beta * C0[q]);
        worst = std::max(worst, std::fabs(out[o][q] - R[q]) / bound);
      }
    printf("# %-8s error/bound max = %.3e\n", name.c_str(), worst);
    report(worst <= 1.0, name + " within bound " + tag);
    oz_free(ws);
  }
  // Pairwise differs only in FP64 summation order; Levelwise and Fused-7 must agree bitwise
  // when one K chunk covers all of k.
  // Both sums are within (#terms + 2) u w of the exact sum of the products.
  double d12 = 0.0, cs = (S * (S + 1) / 2.0 + S + 4) * 0x1.0p-53;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      size_t q = i + (size_t)j * m;
      double w = std::fabs(alpha) * k * std::ldexp(1.0, eA[i] + eB[j]);
      d12 = std::max(d12, std::fabs(out[1][q] - out[2][q]) / (cs * w));
    }
  printf("# pairwise vs levelwise: |difference|/bound max = %.3e\n", d12);
  report(d12 <= 1.0, "pairwise~levelwise " + string(tag));
  if (vmax >= 3 && (size_t)k * S <= (size_t)OZ_KMAX_EXACT)
    report(memcmp(out[2].data(), out[3].data(), out[2].size() * 8) == 0,
           "levelwise==fused-7 bitwise " + string(tag));
}

// Zero rows of A and zero columns of B must give exact zeros in C.
static void check_zero(cublasHandle_t h) {
  int m = 96, n = 80, k = 70;
  Problem p(m, n, k, 1.0, 5, false, h);
  for (int j = 0; j < k; ++j) CUDA_CHECK(cudaMemset(p.A + 3 + (size_t)j * m, 0, 8));
  CUDA_CHECK(cudaMemset(p.B + (size_t)5 * k, 0, (size_t)k * 8));
  int vmax = have_imma() ? 4 : 2;
  for (int v = 1; v <= vmax + 1; ++v) {
    if (v > vmax) v = OZ_FUSED_CRT;
    OzWorkspace ws;
    oz_alloc(ws, m, n, k, 8, (OzVariant)v);
    emulated(h, (OzVariant)v, ws, p);
    vector<double> C((size_t)m * n);
    CUDA_CHECK(cudaMemcpy(C.data(), p.C, C.size() * 8, cudaMemcpyDeviceToHost));
    bool ok = true;
    for (int j = 0; j < n; ++j) ok &= (C[3 + (size_t)j * m] == 0.0);
    for (int i = 0; i < m; ++i) ok &= (C[i + (size_t)5 * m] == 0.0);
    report(ok, "zero row/col " + variant_label(v));
    oz_free(ws);
  }
}

// The chosen S must give |c - ref| <= (k + #roundings) u (|A||B|) per entry.
static void check_auto(cublasHandle_t h, int n, double phi, OzVariant v, int enc = -1) {
  Problem p(n, n, n, phi, 21 + n, true, h);
  OzWorkspace ws;
  const bool crt = v == OZ_FUSED_CRT;
  oz_alloc(ws, n, n, n, crt ? OZ_NMAX_MOD : v == OZ_FUSED_8 ? 10 : 16, v, enc);
  int S = crt ? oz_choose_moduli(h, ws, p.A, n, p.B, n, ws.Smax)
             : oz_choose_slices(h, ws, p.A, n, p.B, n, ws.Smax);
  char tag[96];
  snprintf(tag, sizeof tag, "n=%d phi=%.1f %s enc=%d", n, phi, oz_variant_name(v), ws.enc);
  if (S == 0) {
    printf("# auto %s: no S <= %d, DGEMM fallback\n", tag, ws.Smax);
  } else {
    oz_set_slices(ws, S);
    emulated(h, v, ws, p);
    ErrStats e = compare(p.C, p.R, p.AB, n, n);
    // Fused-CRT: about five roundings of the result, plus one per k range.
    double r = crt ? 5 + oz_k_chunks(ws, v) : v == OZ_FUSED_8 ? 2 * oz_k_chunks(ws, v) + 4 : S + 4;
    printf("# auto %s: S=%d max_ab=%.3e guarantee=%.3e\n", tag, S, e.max_ab, (n + r) * 0x1.0p-53);
    report(e.max_ab <= (n + r) * 0x1.0p-53, "auto S " + string(tag));
  }
  oz_free(ws);
}

// op(B) = B^T must give the same bits as B stored k x n, and oz_dsyrk the
// same lower triangle as oz_dgemm with op(B) = A^T, leaving the strictly
// upper triangle of C as it was.
static void check_trans(cublasHandle_t h, OzVariant v, int enc = -1) {
  const int m = 300, n = 200, k = 700, S = 8;
  Problem p(m, n, k, 1.0, 17, false, h);
  const string name = variant_label(v, enc == OZ_ENC_B8 && v != OZ_FUSED_8);
  double *Bt, *Cs;
  CUDA_CHECK(cudaMalloc(&Bt, (size_t)n * k * 8));
  CUDA_CHECK(cudaMalloc(&Cs, (size_t)m * m * 8));
  transpose(h, p.B, k, n, Bt);
  OzWorkspace ws;
  oz_alloc(ws, m, n, k, S, v, enc);
  oz_dgemm(h, v, ws, 1.0, p.A, m, p.B, k, 0.0, p.C, m);
  vector<double> cn = to_host(p.C, (size_t)m * n);
  oz_dgemm(h, v, ws, 1.0, p.A, m, Bt, n, 0.0, p.C, m, CUBLAS_OP_T);
  vector<double> ct = to_host(p.C, (size_t)m * n);
  report(memcmp(cn.data(), ct.data(), cn.size() * 8) == 0, "transB bitwise " + name);
  oz_free(ws);

  oz_alloc(ws, m, m, k, S, v, enc);
  gen_matrix(Cs, m, m, m, 1.0, 5);
  vector<double> c0 = to_host(Cs, (size_t)m * m);
  oz_dgemm(h, v, ws, -1.0, p.A, m, p.A, m, 0.5, Cs, m, CUBLAS_OP_T);
  vector<double> g = to_host(Cs, c0.size());
  CUDA_CHECK(cudaMemcpy(Cs, c0.data(), c0.size() * 8, cudaMemcpyHostToDevice));
  oz_dsyrk(h, v, ws, -1.0, p.A, m, 0.5, Cs, m);
  vector<double> sy = to_host(Cs, c0.size());
  bool ok = true;
  for (int j = 0; j < m; ++j)
    for (int i = 0; i < m; ++i) {
      size_t q = i + (size_t)j * m;
      ok &= i >= j ? memcmp(&sy[q], &g[q], 8) == 0 : memcmp(&sy[q], &c0[q], 8) == 0;
    }
  report(ok, "syrk lower == gemm, upper untouched " + name);
  // Slice choice for A A^T: the symmetric path (B = A) against the general
  // one (a copy of A).
  double* Ac;
  CUDA_CHECK(cudaMalloc(&Ac, (size_t)m * k * 8));
  CUDA_CHECK(cudaMemcpy(Ac, p.A, (size_t)m * k * 8, cudaMemcpyDeviceToDevice));
  auto choose = [&](const double* B) {
    return v == OZ_FUSED_CRT ? oz_choose_moduli(h, ws, p.A, m, B, m, OZ_NMAX_MOD, CUBLAS_OP_T)
                              : oz_choose_slices(h, ws, p.A, m, B, m, 16, CUBLAS_OP_T);
  };
  const int s1 = choose(p.A), s2 = choose(Ac);
  printf("# slice choice for A A^T: symmetric %d, general %d\n", s1, s2);
  report(s1 == s2 && s1 > 0, "syrk slice choice " + name);
  cudaFree(Ac);
  oz_free(ws);
  cudaFree(Bt);
  cudaFree(Cs);
}

// A workspace allocated for a larger problem and reshaped must give the same
// bits as one allocated for the problem itself.
static void check_reshape(cublasHandle_t h, OzVariant v) {
  const int m = 131, n = 67, k = 200, S = 8;
  Problem p(m, n, k, 1.0, 23, false, h);
  OzWorkspace big, fit;
  oz_alloc(big, 500, 400, 900, 10, v);
  oz_reshape(big, m, n, k);
  oz_set_slices(big, S);
  oz_alloc(fit, m, n, k, S, v);
  emulated(h, v, big, p);
  vector<double> cb = to_host(p.C, (size_t)m * n);
  emulated(h, v, fit, p);
  vector<double> cf = to_host(p.C, (size_t)m * n);
  report(memcmp(cb.data(), cf.data(), cb.size() * 8) == 0, "reshape bitwise " + variant_label(v));
  oz_free(big);
  oz_free(fit);
}

// Blocked Cholesky of an SPD matrix (n not a multiple of nb): info = 0 and
// componentwise backward error |A - L L^T| <= 2 gamma_{n+1} |L||L^T|.
static void check_chol(cublasHandle_t h, int n, int nb, bool emulate, OzVariant v,
                       int enc = -1, bool inv = false) {
  double *A0, *A;
  CUDA_CHECK(cudaMalloc(&A0, (size_t)n * n * 8));
  CUDA_CHECK(cudaMalloc(&A, (size_t)n * n * 8));
  gen_spd(h, A0, n, 1.0, 31);
  CUDA_CHECK(cudaMemcpy(A, A0, (size_t)n * n * 8, cudaMemcpyDeviceToDevice));
  CholPlan plan;
  chol_plan(plan, h, n, n, nb, emulate, v, 0,
            v == OZ_FUSED_CRT ? OZ_NMAX_MOD : v == OZ_FUSED_8 || v == OZ_FUSED_7 ? 10 : 16,
            enc, inv);
  CholStats st;
  chol_factor(h, plan, A, &st);
  int info = chol_info(plan);
  CholErr e = chol_error(h, A0, A, n);
  const double bound = 2 * (n + 1) * 0x1.0p-53 / (1 - (n + 1) * 0x1.0p-53);
  char tag[128];
  snprintf(tag, sizeof tag, "n=%d nb=%d %s%s", n, nb,
           emulate ? (variant_label(v, enc == OZ_ENC_B8) + " auto").c_str() : "native",
           inv ? " +inv" : "");
  printf("# chol %s: info=%d S=%d..%d fallbacks=%d berr comp=%.3e mean=%.3e norm=%.3e "
         "bound=%.3e\n", tag, info, st.smin, st.smax, st.fallbacks, e.comp, e.comp_mean,
         e.norm, bound);
  report(info == 0 && e.comp <= bound, "chol " + string(tag));
  chol_free(plan);
  cudaFree(A0);
  cudaFree(A);
}

// ---------------------------------------------------------------------------
// Fused-CRT (Ozaki-II)
// ---------------------------------------------------------------------------
// Exact trunc(x 2^s) (|x 2^s| < 2^100).
static __int128 trunc_scaled(double x, int s) {
  if (x == 0.0) return 0;
  int e;
  const double f = std::frexp(std::fabs(x), &e);  // |x| = f 2^e
  const __int128 M = (__int128)std::ldexp(f, 53);
  const int sh = e - 53 + s;
  const __int128 X = sh >= 0 ? M << sh : (sh > -120 ? M >> -sh : 0);
  return x < 0 ? -X : X;
}

// Residues of A: slot q holds trunc(a 2^(Q - nA_i)) mod p_q, centred; the
// truncated rows have 2-norm <= 2^Q; e_i <= nA_i <= e_i + ceil((log2 k + 1) / 2);
// padding is zero.
static void check_split_mod(int m, int k, int N, double phi) {
  Problem p(m, 8, k, phi, 13 + N, false, nullptr);
  OzWorkspace ws;
  oz_alloc(ws, m, 8, k, N, OZ_FUSED_CRT);
  oz_split(ws, p.A, m, p.B, k, 0);
  vector<double> A = to_host(p.A, (size_t)m * k);
  vector<int8_t> sl((size_t)ws.mp * ws.ld);
  vector<int> e(ws.mp), nn(ws.mp);
  CUDA_CHECK(cudaMemcpy(sl.data(), ws.Asl, sl.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(e.data(), ws.eA, e.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(nn.data(), ws.nA, nn.size() * 4, cudaMemcpyDeviceToHost));
  const int Q = oz_mod_bits(N), gmax = (int)std::ceil((std::log2((double)k) + 1) / 2);
  bool res = true, norm = true, expo = true, pad = true;
  for (int i = 0; i < ws.mp; ++i) {
    expo &= i < m ? nn[i] >= e[i] && nn[i] <= e[i] + gmax : e[i] == OZ_EZERO && nn[i] == OZ_EZERO;
    long double ss = 0;
    for (int j = 0; j < ws.kp; ++j) {
      const int8_t* r = &sl[(size_t)i * ws.ld + j];
      if (i >= m || j >= k) {
        for (int q = 0; q < N; ++q) pad &= r[(size_t)q * ws.kp] == 0;
        continue;
      }
      const __int128 X = trunc_scaled(A[i + (size_t)j * m], Q - nn[i]);
      ss += (long double)X * (long double)X;
      for (int q = 0; q < N; ++q) {
        const int pq = oz_modulus(q);
        int want = (int)(X % pq);
        if (want < 0) want += pq;
        if (want > pq / 2) want -= pq;
        res &= (int8_t)want == r[(size_t)q * ws.kp];
      }
    }
    if (i < m) norm &= ss <= std::ldexp(1.0L, 2 * Q);
  }
  report(res && norm && expo && pad, "split fused-crt m=" + std::to_string(m) + " k=" +
                                         std::to_string(k) + " N=" + std::to_string(N) +
                                         " phi=" + std::to_string(phi));
  oz_free(ws);
}

// The products and the CRT against the exact integer product of the
// truncated inputs (N <= 14, so that it fits 128 bits): per entry
// |c - X 2^-(s_i+t_j)| <= (N 2^-88 M + 8u |X|) 2^-(s_i+t_j) (96-bit weights,
// roundings of the result).
static void check_crt_mod(cublasHandle_t h, int m, int n, int k, int N, double phi) {
  Problem p(m, n, k, phi, 29 + N, false, h);
  OzWorkspace ws;
  oz_alloc(ws, m, n, k, N, OZ_FUSED_CRT);
  emulated(h, OZ_FUSED_CRT, ws, p);
  vector<double> C = to_host(p.C, (size_t)m * n), A = to_host(p.A, (size_t)m * k),
                 B = to_host(p.B, (size_t)k * n);
  vector<int> nA(m), nB(n);
  CUDA_CHECK(cudaMemcpy(nA.data(), ws.nA, m * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(nB.data(), ws.nB, n * 4, cudaMemcpyDeviceToHost));
  const int Q = oz_mod_bits(N);
  long double M = 1;
  for (int q = 0; q < N; ++q) M *= oz_modulus(q);
  vector<__int128> As((size_t)m * k), Bs((size_t)k * n);
  for (int i = 0; i < m; ++i)
    for (int l = 0; l < k; ++l) As[(size_t)i * k + l] = trunc_scaled(A[i + (size_t)l * m], Q - nA[i]);
  for (int j = 0; j < n; ++j)
    for (int l = 0; l < k; ++l) Bs[(size_t)j * k + l] = trunc_scaled(B[l + (size_t)j * k], Q - nB[j]);
  double worst = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      __int128 X = 0;
      for (int l = 0; l < k; ++l) X += As[(size_t)i * k + l] * Bs[(size_t)j * k + l];
      const long double sc = std::ldexp(1.0L, nA[i] + nB[j] - 2 * Q), x = (long double)X;
      const long double tol = (N * std::ldexp(M, -88) + 8 * 0x1.0p-53L * std::fabs(x)) * sc;
      worst = std::max(worst, (double)(std::fabs((long double)C[i + (size_t)j * m] - x * sc) / tol));
    }
  printf("# fused-crt vs exact integer product: |difference|/tolerance max = %.3e\n", worst);
  report(worst <= 1.0, "crt fused-crt m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" +
                           std::to_string(k) + " N=" + std::to_string(N));
  oz_free(ws);
}

// Against the Dot2 reference, per entry within
//   |alpha| (2^-s_i ||b_j||_1 + 2^-t_j ||a_i||_1 + N 2^-85 2^(nA_i + nB_j))
//   + (6 + r) u |alpha| (|A||B|)_ij + (3 + r) u |beta c0|,
// s_i = Q - nA_i, t_j = Q - nB_j, r k ranges summed in FP64 (see
// oz_choose_moduli); also prints the ratio to the bound with k 2^(e_i+f_j)
// in place of the 1-norms.
static void check_gemm_mod(cublasHandle_t h, int m, int n, int k, int N, double phi,
                           double alpha, double beta) {
  Problem p(m, n, k, phi, 7 + m + n + k + N, true, h);
  vector<double> C0((size_t)m * n), R = to_host(p.R, (size_t)m * n),
                 AB = to_host(p.AB, (size_t)m * n), A = to_host(p.A, (size_t)m * k),
                 B = to_host(p.B, (size_t)k * n);
  gen_matrix(p.C, m, n, m, 1.0, 99);
  CUDA_CHECK(cudaMemcpy(C0.data(), p.C, C0.size() * 8, cudaMemcpyDeviceToHost));
  OzWorkspace ws;
  oz_alloc(ws, m, n, k, N, OZ_FUSED_CRT);
  emulated(h, OZ_FUSED_CRT, ws, p, alpha, beta);
  vector<double> out = to_host(p.C, (size_t)m * n);
  vector<int> eA(m), eB(n), nA(m), nB(n);
  CUDA_CHECK(cudaMemcpy(eA.data(), ws.eA, m * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(eB.data(), ws.eB, n * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(nA.data(), ws.nA, m * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(nB.data(), ws.nB, n * 4, cudaMemcpyDeviceToHost));
  vector<double> a1(m, 0.0), b1(n, 0.0);
  for (int l = 0; l < k; ++l)
    for (int i = 0; i < m; ++i) a1[i] += std::fabs(A[i + (size_t)l * m]);
  for (int j = 0; j < n; ++j)
    for (int l = 0; l < k; ++l) b1[j] += std::fabs(B[l + (size_t)j * k]);
  const int Q = oz_mod_bits(N), r = oz_k_chunks(ws, OZ_FUSED_CRT);
  double worst = 0.0, loose = 0.0, emax = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      const size_t q = i + (size_t)j * m;
      const double want = alpha * R[q] + beta * C0[q];
      const double rnd = (6 + r) * 0x1.0p-53 * std::fabs(alpha) * AB[q] +
                         (3 + r) * 0x1.0p-53 * std::fabs(beta * C0[q]);
      const double tr = std::ldexp(b1[j], nA[i] - Q) + std::ldexp(a1[i], nB[j] - Q) +
                        N * std::ldexp(1.0, nA[i] + nB[j] - 85);
      const double c = std::ldexp(1.0, nA[i] - eA[i] - Q) + std::ldexp(1.0, nB[j] - eB[j] - Q) +
                       N * 0x1.0p-83;
      const double err = std::fabs(out[q] - want);
      worst = std::max(worst, err / (std::fabs(alpha) * tr + rnd));
      loose = std::max(loose, err / (std::fabs(alpha) * k * std::ldexp(c, eA[i] + eB[j]) + rnd));
      emax = std::max(emax, err / AB[q]);
    }
  char tag[160];
  snprintf(tag, sizeof tag, "m=%d n=%d k=%d N=%d phi=%.1f alpha=%.1f beta=%.1f", m, n, k, N,
           phi, alpha, beta);
  printf("# fused-crt %s max_ab=%.3e error/bound max = %.3e (k-max form %.3e)\n", tag, emax, worst,
         loose);
  report(worst <= 1.0, "fused-crt within bound " + string(tag));
  oz_free(ws);
}

static void check_scheme(cublasHandle_t h, int n, int k, double phi) {
  Problem p(n, n, k, phi, 41 + n + k, true, h);
  OzWorkspace w8, wc;
  oz_alloc(w8, n, n, k, 10, OZ_FUSED_8);
  oz_alloc(wc, n, n, k, OZ_NMAX_MOD, OZ_FUSED_CRT);
  int S = 0;
  const OzVariant v = oz_choose_scheme(h, w8, wc, p.A, n, p.B, k, &S);
  char tag[96];
  snprintf(tag, sizeof tag, "n=%d k=%d phi=%.1f", n, k, phi);
  if (S == 0) {
    printf("# scheme %s: native DGEMM\n", tag);
  } else {
    OzWorkspace& ws = v == OZ_FUSED_CRT ? wc : w8;
    oz_set_slices(ws, S);
    emulated(h, v, ws, p);
    ErrStats e = compare(p.C, p.R, p.AB, n, n);
    const double r = v == OZ_FUSED_CRT ? 5 + oz_k_chunks(ws, v) : 2 * oz_k_chunks(ws, v) + 4;
    printf("# scheme %s: %s S=%d (predicted fused-8 %.2e s, fused-crt %.2e s) max_ab=%.3e "
           "guarantee=%.3e\n", tag, oz_variant_name(v), S,
           oz_predict_seconds(OZ_FUSED_8, 8, n, n, k),
           oz_predict_seconds(OZ_FUSED_CRT, 14, n, n, k), e.max_ab, (k + r) * 0x1.0p-53);
    report(e.max_ab <= (k + r) * 0x1.0p-53, "scheme " + string(tag));
  }
  oz_free(w8);
  oz_free(wc);
}

static void check_mod(cublasHandle_t h) {
  check_split_mod(100, 70, 8, 1.0);
  check_split_mod(257, 129, 14, 4.0);
  check_split_mod(64, 333, 20, 0.5);
  check_crt_mod(h, 96, 80, 300, 6, 0.5);
  check_crt_mod(h, 130, 70, 1000, 14, 1.0);
  check_crt_mod(h, 64, 64, 2000, 14, 4.0);
  struct Case { int m, n, k, N; double phi, alpha, beta; };
  for (const Case& c : vector<Case>{
           {64, 64, 64, 8, 0.5, 1, 0},       {1000, 777, 555, 14, 0.5, 1, 0},
           {1000, 777, 555, 16, 2.0, 1, 0},  {512, 256, 1024, 12, 1.0, 2, -1},
           {300, 200, 9000, 20, 4.0, 1, 0},  {131, 67, 3001, 15, 1.0, -0.5, 0.25},
           {2048, 2048, 2048, 14, 0.5, 1, 0}, {256, 192, 20000, 18, 0.5, 1, 0}})
    check_gemm_mod(h, c.m, c.n, c.k, c.N, c.phi, c.alpha, c.beta);
  for (double phi : {0.5, 2.0}) check_auto(h, 1000, phi, OZ_FUSED_CRT);
  check_trans(h, OZ_FUSED_CRT);
  check_reshape(h, OZ_FUSED_CRT);
  check_chol(h, 1000, 256, true, OZ_FUSED_CRT);
  check_chol(h, 1000, 256, true, OZ_FUSED_CRT, -1, true);
  if (have_imma()) {  // Hybrid runs Fused-8 too
    for (double phi : {0.5, 2.0, 4.0}) check_scheme(h, 1000, 1000, phi);
    check_scheme(h, 512, 4000, 1.0);
    check_chol(h, 1000, 256, true, OZ_HYBRID);
  }
}

static int run_check(cublasHandle_t h, bool crt_only) {
  if (crt_only) {
    check_mod(h);
    printf("# %d failure(s)\n", failures);
    return failures ? 1 : 0;
  }
  check_split(100, 70, 8, 1.0, OZ_FUSED_7);
  check_split(257, 129, 5, 4.0, OZ_FUSED_7);
  check_split(100, 70, 7, 1.0, OZ_FUSED_8);
  check_split(257, 129, 10, 4.0, OZ_FUSED_8);
  check_split(64, 333, 9, 0.5, OZ_LEVELWISE);
  check_split(64, 333, 12, 4.0, OZ_LEVELWISE, OZ_ENC_B8);
  check_zero(h);
  for (double phi : {0.5, 2.0}) {
    check_auto(h, 1000, phi, OZ_LEVELWISE);
    check_auto(h, 1000, phi, OZ_LEVELWISE, OZ_ENC_B8);
    if (have_imma()) check_auto(h, 1000, phi, OZ_FUSED_8);
  }
  for (int v = 1; v <= (have_imma() ? 4 : 2); ++v) {
    check_trans(h, (OzVariant)v);
    check_reshape(h, (OzVariant)v);
  }
  check_trans(h, OZ_LEVELWISE, OZ_ENC_B8);
  check_chol(h, 1000, 256, false, OZ_LEVELWISE);
  check_chol(h, 1000, 256, true, OZ_LEVELWISE);
  check_chol(h, 1000, 256, true, OZ_LEVELWISE, OZ_ENC_B8);
  check_chol(h, 1000, 256, true, OZ_LEVELWISE, OZ_ENC_B8, true);
  if (have_imma()) {
    check_chol(h, 1000, 256, true, OZ_FUSED_8);
    check_chol(h, 1000, 256, true, OZ_FUSED_8, -1, true);
  }
  struct Case { int m, n, k, S; double phi, alpha, beta; };
  vector<Case> cases = {
      {64, 64, 64, 8, 0.5, 1, 0},        {1000, 777, 555, 8, 0.5, 1, 0},
      {1000, 777, 555, 8, 2.0, 1, 0},    {512, 256, 1024, 9, 1.0, 2, -1},
      {2048, 2048, 2048, 8, 0.5, 1, 0},  {2048, 2048, 2048, 4, 0.5, 1, 0},
      {256, 192, 20000, 8, 0.5, 1, 0},   {131, 67, 3001, 10, 1.0, -0.5, 0.25},
      {300, 200, 9000, 7, 1.0, 1, 0},    {1000, 777, 555, 9, 2.0, 1, 0},
  };
  for (auto& c : cases) check_gemm(h, c.m, c.n, c.k, c.S, c.phi, c.alpha, c.beta);
  if (have_imma()) {  // other kernel shapes (S >= 9) and the u8 encoding
    for (int t : {16, 128, 144}) {
      oz_tune = t;
      printf("# tune %d\n", t);
      check_gemm(h, 512, 256, 1024, 9, 1.0, 2, -1);
      check_gemm(h, 300, 200, 700, 10, 2.0, 1, 0);
    }
    oz_tune = 64;
    printf("# tune 64 (u8 slices)\n");
    check_split(100, 70, 7, 1.0, OZ_FUSED_8);
    check_gemm(h, 1000, 777, 555, 8, 0.5, 1, 0);
    check_gemm(h, 256, 192, 20000, 8, 0.5, 1, 0);
    oz_tune = 0;
  }
  check_mod(h);
  printf("# %d failure(s)\n", failures);
  return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------
// acc: error versus number of slices
// ---------------------------------------------------------------------------
static void run_acc(cublasHandle_t h, std::map<string, string>& a) {
  int n = std::stoi(get(a, "n", "4096"));
  int k = std::stoi(get(a, "k", std::to_string(n).c_str()));
  vector<double> phis = dbls(get(a, "phi", "0.5,1,2,4"));
  vector<int> Ss = ints(get(a, "slices", "3,4,5,6,7,8,9,10,11,12"));
  const int v = variant(get(a, "variant", "levelwise"));
  int enc = std::stoi(get(a, "enc", "-1"));
  oz_tune = std::stoi(get(a, "tune", "0"));
  if (!v || v == OZ_HYBRID) { fprintf(stderr, "unknown variant\n"); exit(1); }
  const string name = variant_label(v, enc == OZ_ENC_B8 && v != OZ_FUSED_8);
  printf("method,n,k,phi,S,max_rel,mean_rel,max_ab\n");
  for (double phi : phis) {
    Problem p(n, n, k, phi, 1234, true, h);
    native_dgemm(h, p);
    ErrStats e = compare(p.C, p.R, p.AB, n, n);
    printf("dgemm,%d,%d,%.2f,0,%.3e,%.3e,%.3e\n", n, k, phi, e.max_rel, e.mean_rel,
           e.max_ab);
    for (int S : Ss) {
      OzWorkspace ws;
      oz_alloc(ws, n, n, k, S, (OzVariant)v, enc);
      emulated(h, (OzVariant)v, ws, p);
      e = compare(p.C, p.R, p.AB, n, n);
      printf("%s,%d,%d,%.2f,%d,%.3e,%.3e,%.3e\n", name.c_str(), n, k, phi, S, e.max_rel,
             e.mean_rel, e.max_ab);
      fflush(stdout);
      oz_free(ws);
    }
  }
}

// ---------------------------------------------------------------------------
// auto: chosen number of slices, its cost and the resulting error
// ---------------------------------------------------------------------------
static void run_auto(cublasHandle_t h, std::map<string, string>& a) {
  int n = std::stoi(get(a, "n", "4096"));
  vector<double> phis = dbls(get(a, "phi", "0.5,1,2,4"));
  oz_tune = std::stoi(get(a, "tune", "0"));
  printf("method,n,phi,S,probe_s,seconds,tflops,max_rel,mean_rel,max_ab\n");
  double flop = 2.0 * n * n * (double)n;
  for (double phi : phis) {
    Problem p(n, n, n, phi, 1234, true, h);
    double t = time_gpu([&] { native_dgemm(h, p); }, 0.5, 20);
    ErrStats e = compare(p.C, p.R, p.AB, n, n);
    printf("dgemm,%d,%.2f,0,0,%.6e,%.4f,%.3e,%.3e,%.3e\n", n, phi, t, flop / t / 1e12,
           e.max_rel, e.mean_rel, e.max_ab);
    // Fused kernel (Fused-7 for signed 7-bit, Fused-8 for 8-bit slices) up to S = 10,
    // Levelwise above (up to 16; u8 slices: Fused-8 only).
    for (int e8 = 0; e8 < 2; ++e8) {
      const bool u8 = e8 && (oz_tune & 64);
      const int enc = !e8 ? OZ_ENC_S7 : u8 ? OZ_ENC_U8 : OZ_ENC_B8;
      OzWorkspace ws;
      oz_alloc(ws, n, n, n, u8 ? 10 : 16, u8 ? OZ_FUSED_8 : OZ_LEVELWISE, enc);
      int S = 0;
      double tp = time_gpu([&] { S = oz_choose_slices(h, ws, p.A, n, p.B, n, ws.Smax); },
                           0.3, 20);
      const char* name = enc == OZ_ENC_B8 ? "auto_b8" : enc == OZ_ENC_U8 ? "auto_u8" : "auto_s7";
      if (S == 0) {
        printf("%s,%d,%.2f,0,%.6e,,,,,\n", name, n, phi, tp);
        oz_free(ws);
        continue;
      }
      // Re-allocate for the variant that runs S slices.
      oz_free(ws);
      OzVariant v = S > 10 ? OZ_LEVELWISE : e8 ? OZ_FUSED_8 : OZ_FUSED_7;
      oz_alloc(ws, n, n, n, S, v, enc);
      double te = time_gpu([&] { emulated(h, v, ws, p); }, 0.5, 20);
      e = compare(p.C, p.R, p.AB, n, n);
      printf("%s,%d,%.2f,%d,%.6e,%.6e,%.4f,%.3e,%.3e,%.3e\n", name, n, phi, S, tp, te,
             flop / (te + tp) / 1e12, e.max_rel, e.mean_rel, e.max_ab);
      fflush(stdout);
      oz_free(ws);
    }
    // Fused-CRT: number of moduli.
    OzWorkspace ws;
    oz_alloc(ws, n, n, n, OZ_NMAX_MOD, OZ_FUSED_CRT);
    int N = 0;
    double tp = time_gpu([&] { N = oz_choose_moduli(h, ws, p.A, n, p.B, n, ws.Smax); }, 0.3, 20);
    if (N == 0) {
      printf("auto_mod,%d,%.2f,0,%.6e,,,,,\n", n, phi, tp);
    } else {
      oz_set_slices(ws, N);
      double te = time_gpu([&] { emulated(h, OZ_FUSED_CRT, ws, p); }, 0.5, 20);
      e = compare(p.C, p.R, p.AB, n, n);
      printf("auto_mod,%d,%.2f,%d,%.6e,%.6e,%.4f,%.3e,%.3e,%.3e\n", n, phi, N, tp, te,
             flop / (te + tp) / 1e12, e.max_rel, e.mean_rel, e.max_ab);
    }
    fflush(stdout);
    oz_free(ws);
  }
}

// ---------------------------------------------------------------------------
// perf: time per call and breakdown
// ---------------------------------------------------------------------------
static void run_perf(cublasHandle_t h, std::map<string, string>& a) {
  vector<int> sizes = ints(get(a, "sizes", "1024,2048,4096,8192"));
  vector<int> Ss = ints(get(a, "slices", "6,7,8,9"));
  vector<int> vs;
  for (const string& s : strs(get(a, "variants", have_imma() ? "pairwise,levelwise,fused-7,fused-8"
                                                             : "pairwise,levelwise"))) {
    vs.push_back(variant(s));
    if (!vs.back() || vs.back() == OZ_HYBRID) {
      fprintf(stderr, "unknown variant %s\n", s.c_str());
      exit(1);
    }
  }
  int kfix = std::stoi(get(a, "k", "0"));
  bool dg = get(a, "dgemm", "1") == "1";
  int enc = std::stoi(get(a, "enc", "-1"));  // Pairwise, Levelwise: 2 for balanced slices
  bool parts = get(a, "parts", "1") == "1";
  oz_tune = std::stoi(get(a, "tune", "0"));
  printf("method,m,n,k,S,seconds,tflops,split_s,products_s,gemm_s,tune\n");
  for (int n : sizes) {
    int k = kfix ? kfix : n;
    Problem p(n, n, k, 0.5, 42, false, h);
    double flop = 2.0 * n * (double)n * k;
    if (dg) {
      double t = time_gpu([&] { native_dgemm(h, p); }, 1.0, 20);
      printf("dgemm,%d,%d,%d,0,%.6e,%.4f,,,,0\n", n, n, k, t, flop / t / 1e12);
    }
    for (int S : Ss)
      for (int v : vs) {
        OzWorkspace ws;
        oz_alloc(ws, n, n, k, S, (OzVariant)v, v <= 2 ? enc : -1);
        double t = time_gpu([&] { emulated(h, (OzVariant)v, ws, p); }, 1.0, 50);
        double ts = NAN, tp = NAN, tg = NAN;
        if (parts) {
          ts = time_gpu([&] { oz_split(ws, p.A, n, p.B, k, 0); }, 0.3, 50);
          oz_debug_skip = 1;  // products + accumulation
          tp = time_gpu([&] { emulated(h, (OzVariant)v, ws, p); }, 0.5, 50);
          oz_debug_skip = 3;  // INT8 products only
          tg = v >= 3 ? tp : time_gpu([&] { emulated(h, (OzVariant)v, ws, p); }, 0.5, 50);
          oz_debug_skip = 0;
        }
        printf("%s,%d,%d,%d,%d,%.6e,%.4f,%.6e,%.6e,%.6e,%d\n",
               variant_label(v, v <= 2 && ws.enc == OZ_ENC_B8).c_str(), n, n, k, S, t,
               flop / t / 1e12, ts, tp, tg, oz_tune);
        fflush(stdout);
        oz_free(ws);
      }
  }
}

// ---------------------------------------------------------------------------
// cpu: host baseline
// ---------------------------------------------------------------------------
// Mean seconds per call after one warm-up call, about target_s in total.
template <typename F>
static double time_cpu(F fn, double target_s = 1.0, int max_reps = 20) {
  using clk = std::chrono::steady_clock;
  fn();
  int reps = 0;
  auto t0 = clk::now();
  double t = 0.0;
  do {
    fn();
    ++reps;
    t = std::chrono::duration<double>(clk::now() - t0).count();
  } while (t < target_s && reps < max_reps);
  return t / reps;
}

static void run_cpu(cublasHandle_t h, std::map<string, string>& a) {
  vector<int> sizes = ints(get(a, "sizes", "1024,2048,4096"));
  vector<int> threads = ints(get(a, "threads", std::to_string(omp_get_max_threads()).c_str()));
  int accn = std::stoi(get(a, "accn", "4096"));  // size that also gets an error check
  bool own = get(a, "omp", "0") == "1";          // also time the blocked OpenMP loop
#ifdef OZ_HAVE_CBLAS
  printf("# openblas %s\n", openblas_get_config());
#else
  own = true;
#endif
  printf("method,m,n,k,threads,seconds,gflops,max_rel,max_ab\n");
  for (int n : sizes) {
    Problem p(n, n, n, 0.5, 42, n == accn, h);
    vector<double> A((size_t)n * n), B((size_t)n * n), C((size_t)n * n);
    CUDA_CHECK(cudaMemcpy(A.data(), p.A, A.size() * 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(B.data(), p.B, B.size() * 8, cudaMemcpyDeviceToHost));
    double flop = 2.0 * n * n * (double)n;
    auto out = [&](const char* name, int t, double s) {
      ErrStats e{NAN, NAN, NAN, NAN};
      if (n == accn) {
        CUDA_CHECK(cudaMemcpy(p.C, C.data(), C.size() * 8, cudaMemcpyHostToDevice));
        e = compare(p.C, p.R, p.AB, n, n);
      }
      printf("%s,%d,%d,%d,%d,%.6e,%.3f,%.3e,%.3e\n", name, n, n, n, t, s, flop / s / 1e9,
             e.max_rel, e.max_ab);
      fflush(stdout);
    };
    for (int t : threads) {
      omp_set_num_threads(t);
#ifdef OZ_HAVE_CBLAS
      openblas_set_num_threads(t);
      double s = time_cpu([&] {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A.data(), n,
                    B.data(), n, 0.0, C.data(), n);
      });
      out("cpu_openblas", t, s);
#endif
      if (own) out("cpu_omp", t, time_cpu([&] { cpu_dgemm(A.data(), B.data(), C.data(), n, n, n); }, 1.0, 3));
    }
  }
}

// ---------------------------------------------------------------------------
// xfer: host <-> device copies that a host caller would add (pinned memory)
// ---------------------------------------------------------------------------
static void run_xfer(std::map<string, string>& a) {
  vector<int> sizes = ints(get(a, "sizes", "1024,2048,4096,8192,16384"));
  printf("method,m,n,k,h2d_s,d2h_s,h2d_gbs,d2h_gbs,d2d_gbs\n");
  for (int n : sizes) {
    size_t bytes = (size_t)n * n * 8;
    double *hA, *hC, *dA, *dB, *dC;
    CUDA_CHECK(cudaMallocHost(&hA, bytes));
    CUDA_CHECK(cudaMallocHost(&hC, bytes));
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    memset(hA, 0, bytes);
    double up = time_gpu([&] {
      CUDA_CHECK(cudaMemcpyAsync(dA, hA, bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpyAsync(dB, hA, bytes, cudaMemcpyHostToDevice));
    }, 0.5, 20);
    double down = time_gpu([&] {
      CUDA_CHECK(cudaMemcpyAsync(hC, dC, bytes, cudaMemcpyDeviceToHost));
    }, 0.5, 20);
    double dd = time_gpu([&] {
      CUDA_CHECK(cudaMemcpyAsync(dB, dA, bytes, cudaMemcpyDeviceToDevice));
    }, 0.3, 50);
    printf("xfer_pinned,%d,%d,%d,%.6e,%.6e,%.2f,%.2f,%.1f\n", n, n, n, up, down,
           2 * bytes / up / 1e9, bytes / down / 1e9, 2 * bytes / dd / 1e9);
    fflush(stdout);
    cudaFreeHost(hA); cudaFreeHost(hC); cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
}

// ---------------------------------------------------------------------------
// chol: blocked Cholesky with native or emulated trailing updates
// ---------------------------------------------------------------------------
// Methods: cusolver (dpotrf on the whole matrix), cpu (LAPACKE dpotrf,
// OpenBLAS), native (blocked, cublasDsyrk updates) and <variant>[-b8]:<S|auto>
// (blocked, oz_dsyrk updates), e.g. fused-8:auto, fused-8:8, levelwise-b8:auto,
// hybrid:auto (variant also as a number, e.g. v4:auto); a suffix +inv
// also emulates the panel solve (CholPlan::inv_panel). The input is
// A = X X^T with gen_matrix entries of X (phi). Seconds are the mean of reps
// factorizations of a fresh copy; the phase times come from one more call.
struct CholMethod {
  string name;
  bool gpu = true, blocked = true, emulate = false;
  OzVariant v = OZ_FUSED_8;
  int enc = -1, S = 0;
  bool inv = false;
};

static CholMethod chol_method(const string& s) {
  CholMethod m;
  m.name = s;
  if (s == "cusolver") { m.blocked = false; return m; }
  if (s == "cpu") { m.gpu = m.blocked = false; return m; }
  if (s == "native") return m;
  size_t c = s.find(':');
  bool b8 = false;
  const int v = c == string::npos ? 0 : variant(s.substr(0, c), &b8);
  if (!v) { fprintf(stderr, "unknown method %s\n", s.c_str()); exit(1); }
  m.emulate = true;
  m.v = (OzVariant)v;
  if (b8) m.enc = OZ_ENC_B8;
  m.name = variant_label(v, b8) + s.substr(c);
  size_t e = s.find('+');
  m.inv = e != string::npos && s.substr(e) == "+inv";
  const string sv = s.substr(c + 1, e == string::npos ? string::npos : e - c - 1);
  m.S = sv == "auto" ? 0 : std::stoi(sv);
  return m;
}

static void run_chol(cublasHandle_t h, std::map<string, string>& a) {
  vector<int> sizes = ints(get(a, "sizes", "4096,8192"));
  vector<int> nbs = ints(get(a, "nb", "512"));
  vector<string> methods = strs(get(a, "methods", "cusolver,native,fused-8:auto"));
  double phi = std::stod(get(a, "phi", "0.5"));
  int reps = std::stoi(get(a, "reps", "3"));
  int accmax = std::stoi(get(a, "accmax", "8192"));  // backward error up to this n
  oz_tune = std::stoi(get(a, "tune", "0"));
  printf("method,n,nb,phi,seconds,tflops,potrf_s,trsm_s,probe_s,update_s,smin,smax,"
         "fallbacks,info,berr_comp,berr_comp_mean,berr_norm\n");
  for (int n : sizes) {
    const size_t nn = (size_t)n * n;
    const double flop = (double)n * n * n / 3.0;
    double *A0, *A;
    CUDA_CHECK(cudaMalloc(&A0, nn * 8));
    CUDA_CHECK(cudaMalloc(&A, nn * 8));
    gen_spd(h, A0, n, phi, 77 + n);
    auto restore = [&] { CUDA_CHECK(cudaMemcpyAsync(A, A0, nn * 8, cudaMemcpyDeviceToDevice)); };
    for (const string& ms : methods) {
      const CholMethod m = chol_method(ms);
      for (int nb : m.blocked ? nbs : vector<int>{0}) {
        double t = 0.0;
        int info = 0;
        CholStats st;
        if (m.blocked) {
          CholPlan plan;
          int smax = m.v == OZ_FUSED_CRT ? OZ_NMAX_MOD : m.v >= OZ_FUSED_7 ? 10 : 16;
          chol_plan(plan, h, n, n, nb, m.emulate, m.v, m.S, smax, m.enc, m.inv);
          t = time_inplace(restore, [&] { chol_factor(h, plan, A); }, reps);
          info = chol_info(plan);
          restore();
          chol_factor(h, plan, A, &st);
          chol_free(plan);
        } else if (m.gpu) {
          cusolverDnHandle_t sh;
          cudaStream_t s;
          CUBLAS_CHECK(cublasGetStream(h, &s));
          CUSOLVER_CHECK(cusolverDnCreate(&sh));
          CUSOLVER_CHECK(cusolverDnSetStream(sh, s));
          int lwork = 0, *dinfo;
          double* work;
          CUSOLVER_CHECK(cusolverDnDpotrf_bufferSize(sh, CUBLAS_FILL_MODE_LOWER, n, A, n, &lwork));
          CUDA_CHECK(cudaMalloc(&work, std::max(lwork, 1) * sizeof(double)));
          CUDA_CHECK(cudaMalloc(&dinfo, sizeof(int)));
          t = time_inplace(restore, [&] {
            CUSOLVER_CHECK(cusolverDnDpotrf(sh, CUBLAS_FILL_MODE_LOWER, n, A, n, work, lwork, dinfo));
          }, reps);
          CUDA_CHECK(cudaMemcpy(&info, dinfo, sizeof(int), cudaMemcpyDeviceToHost));
          cudaFree(work);
          cudaFree(dinfo);
          CUSOLVER_CHECK(cusolverDnDestroy(sh));
        } else {
#ifdef OZ_HAVE_CBLAS
          vector<double> h0 = to_host(A0, nn), hA(nn);
          using clk = std::chrono::steady_clock;
          for (int r = 0; r <= reps; ++r) {  // r = 0: warm-up
            memcpy(hA.data(), h0.data(), nn * 8);
            auto c0 = clk::now();
            info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', n, hA.data(), n);
            if (r) t += std::chrono::duration<double>(clk::now() - c0).count() / reps;
          }
          CUDA_CHECK(cudaMemcpy(A, hA.data(), nn * 8, cudaMemcpyHostToDevice));
#else
          fprintf(stderr, "cpu: built without OpenBLAS\n");
          continue;
#endif
        }
        CholErr e{NAN, NAN, NAN};
        if (n <= accmax) e = chol_error(h, A0, A, n);
        printf("%s,%d,%d,%.2f,%.6e,%.4f,", m.name.c_str(), n, nb, phi, t, flop / t / 1e12);
        if (m.blocked)
          printf("%.6e,%.6e,%.6e,%.6e,%d,%d,%d,", st.potrf_s, st.trsm_s, st.probe_s,
                 st.update_s, st.smin, st.smax, st.fallbacks);
        else
          printf(",,,,,,,");
        printf("%d,%.3e,%.3e,%.3e\n", info, e.comp, e.comp_mean, e.norm);
        fflush(stdout);
      }
    }
    cudaFree(A0);
    cudaFree(A);
  }
}

// ---------------------------------------------------------------------------
// once: warm-up plus one emulated call, for nsys / ncu
// ---------------------------------------------------------------------------
static void run_once(cublasHandle_t h, std::map<string, string>& a) {
  int n = std::stoi(get(a, "n", "8192"));
  int k = std::stoi(get(a, "k", std::to_string(n).c_str()));
  int S = std::stoi(get(a, "slices", "8"));
  const int v = variant(get(a, "variant", "levelwise"));
  if (!v || v == OZ_HYBRID) { fprintf(stderr, "unknown variant\n"); exit(1); }
  int enc = std::stoi(get(a, "enc", "-1"));
  oz_tune = std::stoi(get(a, "tune", "0"));
  Problem p(n, n, k, 0.5, 42, false, h);
  OzWorkspace ws;
  oz_alloc(ws, n, n, k, S, (OzVariant)v, enc);
  emulated(h, (OzVariant)v, ws, p);
  CUDA_CHECK(cudaDeviceSynchronize());
  emulated(h, (OzVariant)v, ws, p);
  CUDA_CHECK(cudaDeviceSynchronize());
  oz_free(ws);
}

// The modes, as in the comment at the top of this file.
static void usage(FILE* f) {
  fputs("usage: ozgemm <mode> [--key value ...]   (no mode: check)\n"
        "  check [--only fused-crt]                       self-tests, PASS/FAIL lines\n"
        "  acc   --n N --phi a,b --slices s1,s2 --variant fused-8 [--k K]\n"
        "                                                 errors against the reference\n"
        "  perf  --sizes n1,n2 --slices s1,s2 --variants fused-7,fused-8 [--k K]\n"
        "                                                 time and TFLOPS (--dgemm 0:\n"
        "                                                 without the cuBLAS DGEMM row)\n"
        "  auto  --n N --phi a,b                          automatic number of slices or moduli\n"
        "  chol  --sizes n1,n2 --methods m1,m2 [--nb b]   blocked Cholesky\n"
        "  cpu   --sizes n1,n2 --threads t1,t2            host DGEMM\n"
        "  xfer  --sizes n1,n2                            host-device copies\n"
        "  once  --n N --slices S --variant v             one call, for profilers\n"
        "variants: pairwise, levelwise, fused-7, fused-8, fused-crt (chol: also hybrid)\n"
        "chol methods: cusolver, cpu, native, <variant>:<S|auto>[+inv] (hybrid: auto only)\n"
        "more options (--enc, --tune, --parts, --reps, --accmax): see the top of ozgemm.cu\n",
        f);
}

int main(int argc, char** argv) {
  string mode = argc > 1 ? argv[1] : "check";
  if (mode == "help" || mode == "--help" || mode == "-h") {
    usage(stdout);
    return 0;
  }
  auto a = parse(argc, argv);
  print_device();
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  int rc = 0;
  if (mode == "check") rc = run_check(h, variant(get(a, "only", "")) == OZ_FUSED_CRT);
  else if (mode == "acc") run_acc(h, a);
  else if (mode == "perf") run_perf(h, a);
  else if (mode == "auto") run_auto(h, a);
  else if (mode == "cpu") run_cpu(h, a);
  else if (mode == "xfer") run_xfer(a);
  else if (mode == "chol") run_chol(h, a);
  else if (mode == "once") run_once(h, a);
  else {
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    usage(stderr);
    rc = 2;
  }
  CUBLAS_CHECK(cublasDestroy(h));
  return rc;
}
