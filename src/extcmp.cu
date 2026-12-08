// Comparison with other Ozaki-scheme libraries on the same GPU, with the
// inputs, reference, error metrics and timing of ozgemm. Both libraries run
// their INT8 products through cuBLAS (cuBLAS's own FP64 emulation needs
// compute capability 8.0 or newer):
//   ozIMMU (Ootomo, Ozaki, Yokota): Ozaki scheme I, one cuBLAS INT8 GEMM per
//     slice pair and FP64 accumulation. One binary per code flavour
//     (OZIMMU_FLAVOR): orig as published, ef and h with the patches of
//     Uchino, Ozaki, Imamura (INT32 accumulation of equal-weight products;
//     h adds round-to-nearest splitting).
//   GEMMul8 (Ozaki, Uchino, Imamura): Ozaki scheme II, INT8 products of the
//     residues for N moduli and a CRT reconstruction, with fast or accurate
//     scaling. It also provides SYRK and TRSM.
//
//   extcmp check [--methods m1,m2]                small problems, PASS/FAIL
//   extcmp acc  --n N [--k K] --phi a,b --methods m1,m2   error of each method
//   extcmp perf --sizes n1,n2 [--k K] [--phi p] --methods m1,m2 [--errmax N] [--seed s]
//   extcmp chol --sizes n1,n2 --methods m1,m2 [--nb b] [--phi p] [--reps r]
//               [--accmax N]
//   extcmp once --n N [--k K] --method m          warm-up plus one call (nsys)
//
// Methods: dgemm; this project, by variant name (ozaki.h): levelwise:S,
// levelwise-b8:S, fused-7:S, fused-8:S and auto (auto chooses S, then runs
// fused-8 up to 10 slices and levelwise-b8 above), fused-crt:N and
// fused-crt:auto (Ozaki-II with N moduli), hybrid:auto (fused-8 or fused-crt
// per call by the time model; S is printed as -N when fused-crt runs); the
// variant also as a number (v4:S etc., as in the scripts that recorded the
// data; the output uses the names); ozimmu:S (S = 3..18) and ozimmu:auto=T
// (mantissa-loss threshold T); gemmul8f:N and gemmul8a:N (fast or accurate
// scaling, N = 2..20). "a-b" in place of S or N expands to a range.
// Cholesky also takes native and fused-8:auto[+inv] (see chol.h),
// gemmul8f:N+trsm (GEMMul8 also for the panel) and ozimmu:S/lower (lower
// block columns instead of one full GEMM).
//
// CSV goes to stdout; lines starting with '#' are comments.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <memory>
#include <cuda_profiler_api.h>
#include "args.h"
#include "chol.h"
#include "common.h"
#include "ozaki.h"
#include "testutil.h"
#ifdef HAVE_OZIMMU
#include <ozimmu/ozimmu.hpp>
#endif
#ifdef HAVE_GEMMUL8
#include <gemmul8.hpp>
#endif
#ifndef OZIMMU_FLAVOR
#define OZIMMU_FLAVOR "orig"
#endif

// ---------------------------------------------------------------------------
// Methods
// ---------------------------------------------------------------------------
enum Kind { NATIVE, OURS, OZIMMU, GEMMUL8 };

struct Method {
  string name;          // as printed (ozimmu carries the flavour)
  Kind kind = NATIVE;
  OzVariant v = OZ_FUSED_8;
  int enc = -1;
  int S = 0;            // slices (0: automatic) or GEMMul8 moduli
  double thr = 0.0;     // ozIMMU automatic mode: mantissa-loss threshold
  bool fast = true;     // GEMMul8 scaling
  bool inv = false;     // Cholesky, ours: emulated panel solve
  bool trsm = false;    // Cholesky, GEMMul8: its TRSM for the panel
  bool lower = false;   // Cholesky, ozIMMU: lower block columns only
};

static Method method(const string& spec) {
  Method m;
  string s = spec;
  auto flag = [&](const char* suffix) {
    size_t p = s.find(suffix);
    if (p == string::npos) return false;
    s.erase(p, strlen(suffix));
    return true;
  };
  m.inv = flag("+inv");
  m.trsm = flag("+trsm");
  m.lower = flag("/lower");
  const size_t c = s.find(':');
  const string head = s.substr(0, c), arg = c == string::npos ? "" : s.substr(c + 1);
  m.name = spec;
  bool b8 = false;
  const int v = variant(head, &b8);
  if (head == "dgemm" || head == "native") return m;
  if (head == "auto") {
    m.kind = OURS;
  } else if (head == "ozimmu") {
    m.kind = OZIMMU;
    m.name = "ozimmu_" OZIMMU_FLAVOR + spec.substr(6);
    if (arg.compare(0, 4, "auto") == 0)
      m.thr = arg.size() > 5 ? std::stod(arg.substr(5)) : 0.0;
    else
      m.S = std::stoi(arg);
  } else if (head == "gemmul8f" || head == "gemmul8a") {
    m.kind = GEMMUL8;
    m.fast = head == "gemmul8f";
    m.S = std::stoi(arg);
  } else if (v && !arg.empty()) {
    m.kind = OURS;
    m.v = (OzVariant)v;
    if (b8) m.enc = OZ_ENC_B8;
    m.S = arg == "auto" ? 0 : std::stoi(arg);
    m.name = variant_label(v, b8) + spec.substr(head.size());
  } else {
    fprintf(stderr, "unknown method %s\n", spec.c_str());
    exit(1);
  }
#ifndef HAVE_OZIMMU
  if (m.kind == OZIMMU) { fprintf(stderr, "built without ozIMMU\n"); exit(1); }
#endif
#ifndef HAVE_GEMMUL8
  if (m.kind == GEMMUL8) { fprintf(stderr, "built without GEMMul8\n"); exit(1); }
#endif
  return m;
}

// Comma-separated specs; "name:a-b..." expands to name:a, ..., name:b.
static vector<Method> methods(const string& list) {
  vector<Method> out;
  for (const string& s : strs(list)) {
    const size_t c = s.find(':'), d = s.find('-', c);
    if (c != string::npos && d != string::npos && isdigit(s[c + 1]) && isdigit(s[d + 1])) {
      size_t e = d + 1;
      while (e < s.size() && isdigit(s[e])) ++e;
      const int lo = std::stoi(s.substr(c + 1, d - c - 1)), hi = std::stoi(s.substr(d + 1, e - d - 1));
      for (int x = lo; x <= hi; ++x)
        out.push_back(method(s.substr(0, c + 1) + std::to_string(x) + s.substr(e)));
    } else {
      out.push_back(method(s));
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Engine: one method with its workspace, allocated for the largest shape
// before any timed call
// ---------------------------------------------------------------------------
class Engine {
 public:
  // GEMMs up to M x N x K; with chol, also SYRK (M x K) and TRSM (M x K).
  Engine(const Method& m, cublasHandle_t h, int M, int N, int K, bool chol = false);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // C = alpha A op(B) + beta C, A m x k, op(B) k x n, op(B) = B^T if tB.
  void gemm(double alpha, const double* A, int lda, const double* B, int ldb, double beta,
            double* C, int ldc, int m, int n, int k, bool tB = false);
  // Lower triangle of C = alpha A A^T + beta C, A n x k.
  void syrk(double alpha, const double* A, int lda, double beta, double* C, int ldc, int n,
            int k);
  // B = B L^-T, L lower triangular n x n, B m x n (GEMMul8).
  void trsm(const double* L, int ldl, double* B, int ldb, int m, int n);
  // Slices (moduli) used for this product, outside any timing: the choice of
  // the last call for our methods, evaluated again for ozIMMU; 0 for a native
  // fallback.
  int slices(const double* A, int lda, const double* B, int ldb, int m, int n, int k);

 private:
  Method m_;
  cublasHandle_t h_;
  OzWorkspace ws_, ws2_;  // ours; automatic S: Fused-8 (ws_) and Levelwise (ws2_),
                          // or Fused-CRT (ws_)
  int last_ = 0;          // ours, automatic S: last choice
  void* work_ = nullptr;  // GEMMul8
#ifdef HAVE_OZIMMU
  mtk::ozimmu::handle_t oz_ = nullptr;
  static mtk::ozimmu::compute_mode_t mode(int S) {
    return S ? (mtk::ozimmu::compute_mode_t)(mtk::ozimmu::fp64_int8_3 + S - 3)
             : mtk::ozimmu::fp64_int8_auto;
  }
#endif
};

// ozIMMU, lower block columns: width of one GEMM.
constexpr int kLowerBlock = 2048;

Engine::Engine(const Method& m, cublasHandle_t h, int M, int N, int K, bool chol)
    : m_(m), h_(h) {
  if (m.kind == OURS && m.S) {
    oz_alloc(ws_, M, N, K, m.S, m.v, m.enc);
  } else if (m.kind == OURS && m.v == OZ_FUSED_CRT) {
    oz_alloc(ws_, M, N, K, OZ_NMAX_MOD, OZ_FUSED_CRT);
  } else if (m.kind == OURS && m.v == OZ_HYBRID) {
    oz_alloc(ws_, M, N, K, 10, OZ_FUSED_8);
    oz_alloc(ws2_, M, N, K, OZ_NMAX_MOD, OZ_FUSED_CRT);
  } else if (m.kind == OURS) {
    oz_alloc(ws_, M, N, K, 10, OZ_FUSED_8);
    oz_alloc(ws2_, M, N, K, 16, OZ_LEVELWISE, OZ_ENC_B8);
  }
#ifdef HAVE_OZIMMU
  if (m.kind == OZIMMU) {
    cudaStream_t s;
    CUBLAS_CHECK(cublasGetStream(h, &s));
    mtk::ozimmu::create(&oz_);
    mtk::ozimmu::set_cuda_stream(oz_, s);
    mtk::ozimmu::set_auto_mantissa_loss_threashold(oz_, m.thr);
    // The automatic mode picks at most 13 slices.
    mtk::ozimmu::reallocate_working_memory(
        oz_, mtk::ozimmu::gemm_list_t{{mtk::ozimmu::op_n, mtk::ozimmu::op_t, (size_t)M,
                                       (size_t)N, (size_t)K, mtk::ozimmu::real,
                                       mode(m.S ? m.S : 13)}});
  }
#endif
#ifdef HAVE_GEMMUL8
  if (m.kind == GEMMUL8) {
    // Size queries (work == nullptr): the matrices are not read.
    const double one = 1.0, zero = 0.0;
    const double* in = nullptr;
    double* out = nullptr;
    size_t w = (size_t)gemmul8::gemm<double>(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &one, in,
                                             M, in, K, &zero, out, M, m.S, m.fast, nullptr)[0];
    if (chol) {
      w = std::max(w, (size_t)gemmul8::syrk<double>(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                                                     M, K, &one, in, M, &zero, out, M, m.S,
                                                     m.fast, nullptr)[0]);
      w = std::max(w, (size_t)gemmul8::trsm<double>(
                          h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                          CUBLAS_DIAG_NON_UNIT, M, K, &one, in, K, out, M, m.S, m.fast,
                          nullptr)[0]);
    }
    CUDA_CHECK(cudaMalloc(&work_, std::max(w, (size_t)1)));
  }
#endif
  (void)chol;
}

Engine::~Engine() {
  if (ws_.Asl) oz_free(ws_);
  if (ws2_.Asl) oz_free(ws2_);
  cudaFree(work_);
#ifdef HAVE_OZIMMU
  if (oz_) mtk::ozimmu::destroy(oz_);
#endif
}

void Engine::gemm(double alpha, const double* A, int lda, const double* B, int ldb,
                  double beta, double* C, int ldc, int m, int n, int k, bool tB) {
  const cublasOperation_t opB = tB ? CUBLAS_OP_T : CUBLAS_OP_N;
  switch (m_.kind) {
    case NATIVE:
      CUBLAS_CHECK(cublasDgemm(h_, CUBLAS_OP_N, opB, m, n, k, &alpha, A, lda, B, ldb, &beta,
                               C, ldc));
      return;
    case OURS: {
      OzWorkspace* ws = &ws_;
      OzVariant v = m_.v;
      if (v == OZ_HYBRID) {
        oz_reshape(ws_, m, n, k);
        oz_reshape(ws2_, m, n, k);
        int S;
        v = oz_choose_scheme(h_, ws_, ws2_, A, lda, B, ldb, &S, opB);
        last_ = v == OZ_FUSED_CRT ? -S : S;
        if (S == 0) {
          CUBLAS_CHECK(cublasDgemm(h_, CUBLAS_OP_N, opB, m, n, k, &alpha, A, lda, B, ldb,
                                   &beta, C, ldc));
          return;
        }
        if (v == OZ_FUSED_CRT) ws = &ws2_;
        oz_set_slices(*ws, S);
      } else if (m_.S == 0 && v == OZ_FUSED_CRT) {
        oz_reshape(ws_, m, n, k);
        last_ = oz_choose_moduli(h_, ws_, A, lda, B, ldb, OZ_NMAX_MOD, opB);
        if (last_ == 0) {
          CUBLAS_CHECK(cublasDgemm(h_, CUBLAS_OP_N, opB, m, n, k, &alpha, A, lda, B, ldb,
                                   &beta, C, ldc));
          return;
        }
        oz_set_slices(ws_, last_);
      } else if (m_.S == 0) {
        oz_reshape(ws2_, m, n, k);
        last_ = oz_choose_slices(h_, ws2_, A, lda, B, ldb, ws2_.Smax, opB);
        if (last_ == 0) {
          CUBLAS_CHECK(cublasDgemm(h_, CUBLAS_OP_N, opB, m, n, k, &alpha, A, lda, B, ldb,
                                   &beta, C, ldc));
          return;
        }
        if (last_ > ws_.Smax) ws = &ws2_;
        v = last_ > ws_.Smax ? OZ_LEVELWISE : OZ_FUSED_8;
        oz_set_slices(*ws, last_);
      }
      oz_reshape(*ws, m, n, k);
      oz_dgemm(h_, v, *ws, alpha, A, lda, B, ldb, beta, C, ldc, opB);
      return;
    }
    case OZIMMU:
#ifdef HAVE_OZIMMU
      mtk::ozimmu::gemm(oz_, mtk::ozimmu::op_n, tB ? mtk::ozimmu::op_t : mtk::ozimmu::op_n,
                        m, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc, mode(m_.S),
                        mtk::ozimmu::real);
#endif
      return;
    case GEMMUL8:
#ifdef HAVE_GEMMUL8
      gemmul8::gemm<double>(h_, CUBLAS_OP_N, opB, m, n, k, &alpha, A, lda, B, ldb, &beta, C,
                            ldc, m_.S, m_.fast, work_);
#endif
      return;
  }
}

void Engine::syrk(double alpha, const double* A, int lda, double beta, double* C, int ldc,
                  int n, int k) {
#ifdef HAVE_GEMMUL8
  if (m_.kind == GEMMUL8) {
    gemmul8::syrk<double>(h_, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, k, &alpha, A, lda,
                          &beta, C, ldc, m_.S, m_.fast, work_);
    return;
  }
#endif
  if (!m_.lower) {  // one GEMM; it also overwrites the upper triangle
    gemm(alpha, A, lda, A, lda, beta, C, ldc, n, n, k, true);
    return;
  }
  for (int c = 0; c < n; c += kLowerBlock) {  // block columns from the diagonal down
    const int w = std::min(kLowerBlock, n - c);
    gemm(alpha, A + c, lda, A + c, lda, beta, C + c + (size_t)c * ldc, ldc, n - c, w, k, true);
  }
}

void Engine::trsm(const double* L, int ldl, double* B, int ldb, int m, int n) {
  const double one = 1.0;
#ifdef HAVE_GEMMUL8
  if (m_.kind == GEMMUL8) {
    gemmul8::trsm<double>(h_, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                          CUBLAS_DIAG_NON_UNIT, m, n, &one, L, ldl, B, ldb, m_.S, m_.fast,
                          work_);
    return;
  }
#endif
  CUBLAS_CHECK(cublasDtrsm(h_, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                           CUBLAS_DIAG_NON_UNIT, m, n, &one, L, ldl, B, ldb));
}

int Engine::slices(const double* A, int lda, const double* B, int ldb, int m, int n, int k) {
  if (m_.kind == OURS && m_.S == 0) return last_;
#ifdef HAVE_OZIMMU
  if (m_.kind == OZIMMU && m_.S == 0) {
    const auto md = mtk::ozimmu::auto_mode_select(oz_, mtk::ozimmu::op_n, mtk::ozimmu::op_n,
                                                  m, n, k, A, lda, B, ldb, mtk::ozimmu::real,
                                                  m_.thr);
    return md == mtk::ozimmu::dgemm ? 0 : md - mtk::ozimmu::fp64_int8_3 + 3;
  }
#endif
  (void)A; (void)lda; (void)B; (void)ldb; (void)m; (void)n; (void)k;
  return m_.S;
}

// Blocked Cholesky (chol.h) whose updates (and, with +trsm, panel solves) go
// through an external library; ours and native use chol_plan directly.
struct CholRun {
  CholPlan plan;
  std::unique_ptr<Engine> eng;
  CholRun(const Method& m, cublasHandle_t h, int n, int nb) {
    chol_plan(plan, h, n, n, nb, m.kind == OURS, m.v, m.S,
              m.v == OZ_FUSED_CRT ? OZ_NMAX_MOD : 10, m.enc, m.inv);
    if (m.kind != OZIMMU && m.kind != GEMMUL8) return;
    eng.reset(new Engine(m, h, n - nb, n - nb, nb, true));
    Engine* e = eng.get();
    plan.update = [e, n](const double* A21, double* A22, int r, int jb) {
      e->syrk(-1.0, A21, n, 1.0, A22, n, r, jb);
    };
    if (m.trsm)
      plan.panel = [e, n](const double* L11, double* A21, int r, int jb) {
        e->trsm(L11, n, A21, n, r, jb);
      };
  }
  ~CholRun() { chol_free(plan); }
};

// ---------------------------------------------------------------------------
// check: each library against the Dot2 reference and against native cuBLAS
// for the calls of the Cholesky (op(B) = B^T with beta = 1, SYRK, TRSM)
// ---------------------------------------------------------------------------
static int failures = 0;

static void report(const string& what, double err, double tol) {
  const bool ok = err <= tol;
  failures += !ok;
  printf("%s %-58s err=%.3e tol=%.1e\n", ok ? "PASS" : "FAIL", what.c_str(), err, tol);
}

static vector<double> to_host(const double* d, size_t n) {
  vector<double> h(n);
  CUDA_CHECK(cudaMemcpy(h.data(), d, n * 8, cudaMemcpyDeviceToHost));
  return h;
}

// max |x - y| / max |y| over the lower triangle (lower) or all of an m x n
// matrix.
static double rel_diff(const double* x, const double* y, int m, int n, bool lower = false) {
  vector<double> a = to_host(x, (size_t)m * n), b = to_host(y, (size_t)m * n);
  double d = 0.0, s = 0.0;
  for (int j = 0; j < n; ++j)
    for (int i = lower ? j : 0; i < m; ++i) {
      d = std::max(d, std::fabs(a[i + (size_t)j * m] - b[i + (size_t)j * m]));
      s = std::max(s, std::fabs(b[i + (size_t)j * m]));
    }
  return d / s;
}

static int run_check(cublasHandle_t h, std::map<string, string>& a) {
  const vector<Method> ms =
      methods(get(a, "methods",
                  "fused-8:9,ozimmu:10,ozimmu:auto,gemmul8f:16+trsm,gemmul8a:16+trsm"));
  struct { int m, n, k; } shapes[] = {{300, 200, 700}, {1000, 777, 555}, {256, 192, 4000}};
  for (const Method& m : ms) {
    for (auto& s : shapes) {  // C = A B against Dot2, normwise
      Problem p(s.m, s.n, s.k, 1.0, 7 + s.k, true, h);
      Engine e(m, h, s.m, s.n, s.k);
      e.gemm(1.0, p.A, s.m, p.B, s.k, 0.0, p.C, s.m, s.m, s.n, s.k);
      ErrStats er = compare(p.C, p.R, p.AB, s.m, s.n);
      char buf[128];
      snprintf(buf, sizeof buf, "%s gemm %dx%dx%d", m.name.c_str(), s.m, s.n, s.k);
      report(buf, er.max_ab, 1e-14);
    }
    {  // C = -A B^T + C against cublasDgemm
      const int M = 900, N = 500, K = 512;
      Problem p(M, N, K, 1.0, 11, false, h);
      double *Bt, *C0, *Cn;
      CUDA_CHECK(cudaMalloc(&Bt, (size_t)N * K * 8));
      CUDA_CHECK(cudaMalloc(&C0, (size_t)M * N * 8));
      CUDA_CHECK(cudaMalloc(&Cn, (size_t)M * N * 8));
      gen_matrix(Bt, N, K, N, 1.0, 12);
      gen_matrix(C0, M, N, M, 1.0, 13);
      CUDA_CHECK(cudaMemcpy(p.C, C0, (size_t)M * N * 8, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemcpy(Cn, C0, (size_t)M * N * 8, cudaMemcpyDeviceToDevice));
      const double one = 1.0, minus = -1.0;
      CUBLAS_CHECK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_T, M, N, K, &minus, p.A, M, Bt, N,
                               &one, Cn, M));
      Engine e(m, h, M, N, K);
      e.gemm(-1.0, p.A, M, Bt, N, 1.0, p.C, M, M, N, K, true);
      report(m.name + " gemm B^T, beta 1 vs cuBLAS", rel_diff(p.C, Cn, M, N), 1e-12);
      cudaFree(Bt); cudaFree(C0); cudaFree(Cn);
    }
    if (m.kind == GEMMUL8) {  // SYRK and TRSM against cuBLAS
      const int N = 1000, K = 300;
      double *A, *C, *Cn, *L, *X, *Xn;
      CUDA_CHECK(cudaMalloc(&A, (size_t)N * K * 8));
      CUDA_CHECK(cudaMalloc(&C, (size_t)N * N * 8));
      CUDA_CHECK(cudaMalloc(&Cn, (size_t)N * N * 8));
      CUDA_CHECK(cudaMalloc(&L, (size_t)K * K * 8));
      CUDA_CHECK(cudaMalloc(&X, (size_t)N * K * 8));
      CUDA_CHECK(cudaMalloc(&Xn, (size_t)N * K * 8));
      gen_matrix(A, N, K, N, 1.0, 21);
      gen_matrix(C, N, N, N, 1.0, 22);
      CUDA_CHECK(cudaMemcpy(Cn, C, (size_t)N * N * 8, cudaMemcpyDeviceToDevice));
      const double one = 1.0, minus = -1.0;
      CUBLAS_CHECK(cublasDsyrk(h, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, N, K, &minus, A, N,
                               &one, Cn, N));
      Engine e(m, h, N, N, K, true);
      e.syrk(-1.0, A, N, 1.0, C, N, N, K);
      report(m.name + " syrk lower vs cuBLAS", rel_diff(C, Cn, N, N, true), 1e-12);
      // L: Cholesky factor of an SPD matrix (native blocked factorization).
      gen_spd(h, L, K, 0.5, 23);
      CholPlan cp;
      chol_plan(cp, h, K, K, 128, false);
      chol_factor(h, cp, L);
      chol_info(cp);
      chol_free(cp);
      gen_matrix(X, N, K, N, 1.0, 24);
      CUDA_CHECK(cudaMemcpy(Xn, X, (size_t)N * K * 8, cudaMemcpyDeviceToDevice));
      CUBLAS_CHECK(cublasDtrsm(h, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                               CUBLAS_DIAG_NON_UNIT, N, K, &one, L, K, Xn, N));
      e.trsm(L, K, X, N, N, K);
      report(m.name + " trsm right lower T vs cuBLAS", rel_diff(X, Xn, N, K), 1e-10);
      cudaFree(A); cudaFree(C); cudaFree(Cn); cudaFree(L); cudaFree(X); cudaFree(Xn);
    }
    {  // small blocked Cholesky with the updates (and panels) of the method
      const int n = 2000, nb = 256;
      double *A0, *A;
      CUDA_CHECK(cudaMalloc(&A0, (size_t)n * n * 8));
      CUDA_CHECK(cudaMalloc(&A, (size_t)n * n * 8));
      gen_spd(h, A0, n, 0.5, 31);
      CUDA_CHECK(cudaMemcpy(A, A0, (size_t)n * n * 8, cudaMemcpyDeviceToDevice));
      int info;
      {
        CholRun c(m, h, n, nb);
        chol_factor(h, c.plan, A);
        info = chol_info(c.plan);
      }
      CholErr ce = chol_error(h, A0, A, n);
      report(m.name + " cholesky n=2000 backward error", info ? 1.0 : ce.norm, 1e-14);
      cudaFree(A0); cudaFree(A);
    }
  }
  printf("# %d failure(s)\n", failures);
  return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------
// acc: error of each method
// ---------------------------------------------------------------------------
static void run_acc(cublasHandle_t h, std::map<string, string>& a) {
  const int n = std::stoi(get(a, "n", "4096"));
  const int k = std::stoi(get(a, "k", std::to_string(n).c_str()));
  const vector<double> phis = dbls(get(a, "phi", "0.5,1,2,4"));
  const vector<Method> ms = methods(get(a, "methods", "dgemm,fused-8:8,ozimmu:8,gemmul8f:14"));
  printf("method,n,k,phi,S,max_rel,mean_rel,max_ab\n");
  for (double phi : phis) {
    Problem p(n, n, k, phi, 1234, true, h);
    for (const Method& m : ms) {
      Engine e(m, h, n, n, k);
      e.gemm(1.0, p.A, n, p.B, k, 0.0, p.C, n, n, n, k);
      const ErrStats er = compare(p.C, p.R, p.AB, n, n);
      printf("%s,%d,%d,%.2f,%d,%.3e,%.3e,%.3e\n", m.name.c_str(), n, k, phi,
             e.slices(p.A, n, p.B, k, n, n, k), er.max_rel, er.mean_rel, er.max_ab);
      fflush(stdout);
    }
  }
}

// ---------------------------------------------------------------------------
// perf: time per call (and error up to errmax). The inputs use seed 42; seed
// 1234 gives those of acc (and of ozgemm auto) for square sizes.
// ---------------------------------------------------------------------------
static void run_perf(cublasHandle_t h, std::map<string, string>& a) {
  const vector<int> sizes = ints(get(a, "sizes", "4096,8192"));
  const int kfix = std::stoi(get(a, "k", "0"));
  const double phi = std::stod(get(a, "phi", "0.5"));
  const int errmax = std::stoi(get(a, "errmax", "0"));
  const uint64_t seed = std::stoull(get(a, "seed", "42"));
  const vector<Method> ms = methods(get(a, "methods", "dgemm,fused-8:8,ozimmu:8,gemmul8f:14"));
  printf("method,m,n,k,phi,S,seconds,tflops,max_rel,mean_rel,max_ab\n");
  for (int n : sizes) {
    const int k = kfix ? kfix : n;
    const bool ref = n <= errmax;
    Problem p(n, n, k, phi, seed, ref, h);
    const double flop = 2.0 * n * (double)n * k;
    for (const Method& m : ms) {
      Engine e(m, h, n, n, k);
      auto call = [&] { e.gemm(1.0, p.A, n, p.B, k, 0.0, p.C, n, n, n, k); };
      const double t = time_gpu(call, 1.0, 50);
      ErrStats er{NAN, NAN, NAN, NAN};
      if (ref) {
        call();
        er = compare(p.C, p.R, p.AB, n, n);
      }
      printf("%s,%d,%d,%d,%.2f,%d,%.6e,%.4f,%.3e,%.3e,%.3e\n", m.name.c_str(), n, n, k, phi,
             e.slices(p.A, n, p.B, k, n, n, k), t, flop / t / 1e12, er.max_rel, er.mean_rel,
             er.max_ab);
      fflush(stdout);
    }
  }
}

// ---------------------------------------------------------------------------
// chol: blocked Cholesky (chol.h) with the updates of each method
// ---------------------------------------------------------------------------
static void run_chol(cublasHandle_t h, std::map<string, string>& a) {
  const vector<int> sizes = ints(get(a, "sizes", "8192"));
  const int nb = std::stoi(get(a, "nb", "512"));
  const double phi = std::stod(get(a, "phi", "0.5"));
  const int reps = std::stoi(get(a, "reps", "3"));
  const int accmax = std::stoi(get(a, "accmax", "8192"));
  const vector<Method> ms = methods(get(a, "methods", "native,fused-8:auto,ozimmu:8,gemmul8f:14"));
  printf("method,n,nb,phi,seconds,tflops,potrf_s,trsm_s,probe_s,update_s,S,info,berr_comp,"
         "berr_comp_mean,berr_norm,mod_calls\n");
  for (int n : sizes) {
    const size_t nn = (size_t)n * n;
    const double flop = (double)n * n * n / 3.0;
    double *A0, *A;
    CUDA_CHECK(cudaMalloc(&A0, nn * 8));
    CUDA_CHECK(cudaMalloc(&A, nn * 8));
    gen_spd(h, A0, n, phi, 77 + n);
    auto restore = [&] { CUDA_CHECK(cudaMemcpyAsync(A, A0, nn * 8, cudaMemcpyDeviceToDevice)); };
    for (const Method& m : ms) {
      double t;
      int info;
      CholStats st;
      {
        CholRun c(m, h, n, nb);
        t = time_inplace(restore, [&] { chol_factor(h, c.plan, A); }, reps);
        info = chol_info(c.plan);
        restore();
        chol_factor(h, c.plan, A, &st);
      }
      CholErr ce{NAN, NAN, NAN};
      if (n <= accmax) ce = chol_error(h, A0, A, n);
      printf("%s,%d,%d,%.2f,%.6e,%.4f,%.6e,%.6e,%.6e,%.6e,%d,%d,%.3e,%.3e,%.3e,%d\n",
             m.name.c_str(), n, nb, phi, t, flop / t / 1e12, st.potrf_s, st.trsm_s,
             st.probe_s, st.update_s, m.kind == OURS && m.S == 0 ? st.smax : m.S, info,
             ce.comp, ce.comp_mean, ce.norm, st.mod_calls);
      fflush(stdout);
    }
    cudaFree(A0);
    cudaFree(A);
  }
}

// ---------------------------------------------------------------------------
// once: warm-up plus one call inside cudaProfilerStart/Stop (nsys
// --capture-range=cudaProfilerApi)
// ---------------------------------------------------------------------------
static void run_once(cublasHandle_t h, std::map<string, string>& a) {
  const int n = std::stoi(get(a, "n", "8192"));
  const int k = std::stoi(get(a, "k", std::to_string(n).c_str()));
  const Method m = method(get(a, "method", "ozimmu:8"));
  Problem p(n, n, k, 0.5, 42, false, h);
  Engine e(m, h, n, n, k);
  e.gemm(1.0, p.A, n, p.B, k, 0.0, p.C, n, n, n, k);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaProfilerStart());
  e.gemm(1.0, p.A, n, p.B, k, 0.0, p.C, n, n, n, k);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaProfilerStop());
  printf("# once %s n=%d k=%d\n", m.name.c_str(), n, k);
}

// The modes and methods, as in the comment at the top of this file.
static void usage(FILE* f) {
  fputs("usage: extcmp <mode> [--key value ...]\n"
        "  check [--methods m1,m2]                       small problems, PASS/FAIL lines\n"
        "  acc   --n N [--k K] --phi a,b --methods m1,m2 error of each method\n"
        "  perf  --sizes n1,n2 [--k K] --methods m1,m2   time and TFLOPS\n"
        "  chol  --sizes n1,n2 --methods m1,m2 [--nb b] [--reps r] [--accmax N]\n"
        "                                                blocked Cholesky\n"
        "  once  --n N [--k K] --method m                one call, for profilers\n"
        "methods: dgemm, auto, levelwise:S, levelwise-b8:S, fused-7:S, fused-8:S,\n"
        "  fused-crt:N, fused-crt:auto, hybrid:auto, ozimmu:S, ozimmu:auto=T,\n"
        "  gemmul8f:N, gemmul8a:N (a-b for S or N: a range)\n",
        f);
}

int main(int argc, char** argv) {
  const string mode = argc > 1 ? argv[1] : "help";
  if (mode == "help" || mode == "--help" || mode == "-h") {
    usage(argc > 1 ? stdout : stderr);
    return argc > 1 ? 0 : 1;
  }
  auto a = parse(argc, argv);
  print_device();
  printf("# ozimmu %s, gemmul8 %s\n",
#ifdef HAVE_OZIMMU
         OZIMMU_FLAVOR,
#else
         "-",
#endif
#ifdef HAVE_GEMMUL8
         "on"
#else
         "-"
#endif
  );
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  int rc = 0;
  if (mode == "check") rc = run_check(h, a);
  else if (mode == "acc") run_acc(h, a);
  else if (mode == "perf") run_perf(h, a);
  else if (mode == "chol") run_chol(h, a);
  else if (mode == "once") run_once(h, a);
  else {
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    usage(stderr);
    rc = 1;
  }
  CUBLAS_CHECK(cublasDestroy(h));
  return rc;
}
