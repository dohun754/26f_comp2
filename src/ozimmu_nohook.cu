// Stand-ins for the two functions that ozIMMU takes from its cublas.cu. That
// file also redefines the cuBLAS entry points (for LD_PRELOAD use), so it is
// left out of the comparison build: ozIMMU is called through its own API and
// every other cuBLAS call in the process stays native.
#include <cublas_v2.h>

namespace mtk {
namespace ozimmu {
cublasStatus_t cublasCreate_org(cublasHandle_t* h) { return cublasCreate(h); }
cublasStatus_t cublasDestroy_org(cublasHandle_t h) { return cublasDestroy(h); }
}  // namespace ozimmu
}  // namespace mtk
