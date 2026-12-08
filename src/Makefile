# Default target: TITAN RTX (sm_75) on the class server, CUDA 13.0.
# Local V100 build: make CUDA=/usr/local/cuda-11.8 ARCH=sm_70
CUDA  ?= /usr/local/cuda
ARCH  ?= sm_75
NVCC  := $(CUDA)/bin/nvcc
STD   := c++17
FLAGS  = -O3 -std=$(STD) -arch=$(ARCH) -lineinfo -Xcompiler -fopenmp,-O3,-march=native
LIBS  := -lcublas
BIN   := ../bin
# make PTXAS="-Xptxas -warn-spills" lists the kernels that spill registers.
PTXAS ?=

# Host BLAS and LAPACK baseline (optional): used when script/get_openblas.sh
# has run.
OPENBLAS ?= $(abspath $(wildcard ../ext/openblas))
ifneq ($(OPENBLAS),)
  CBLAS     := -DOZ_HAVE_CBLAS -I$(OPENBLAS)/include
  CBLAS_LIB := -L$(OPENBLAS)/lib -lopenblas -Xlinker -rpath -Xlinker $(OPENBLAS)/lib
  CBLAS_DEP := $(OPENBLAS)/include/cblas.h
endif

all: $(BIN)/bench_gemm $(BIN)/ozgemm

$(BIN)/bench_gemm: bench_gemm.cu common.h | $(BIN)
	$(NVCC) $(FLAGS) -o $@ $< $(LIBS)

OZ_SRC := ozgemm.cu ozaki.cu ozaki_fused.cu ozaki_mod.cu chol.cu testutil.cu
$(BIN)/ozgemm: $(OZ_SRC) args.h ozaki.h chol.h testutil.h common.h $(CBLAS_DEP) | $(BIN)
	$(NVCC) $(FLAGS) $(CBLAS) $(PTXAS) -o $@ $(OZ_SRC) $(LIBS) -lcusolver $(CBLAS_LIB)

# Comparison with ozIMMU and GEMMul8 (script/get_extlibs.sh builds them in
# ../ext): one binary per ozIMMU flavour (orig, ef, h); GEMMul8 when present.
EXT     ?= $(abspath ../ext)
EXT_STD ?= c++20
GEMMUL8 := $(wildcard $(EXT)/gemmul8/lib/libgemmul8.a)
EXT_DEF := -DHAVE_OZIMMU -I$(EXT)/ozimmu/include
EXT_LIB := -lcublas -lcublasLt -lcusolver -lcuda -ldl
ifneq ($(GEMMUL8),)
  EXT_DEF += -DHAVE_GEMMUL8 -I$(EXT)/gemmul8/include
  EXT_LIB := $(GEMMUL8) $(EXT_LIB)
endif
EXT_SRC := extcmp.cu ozimmu_nohook.cu ozaki.cu ozaki_fused.cu ozaki_mod.cu chol.cu testutil.cu

ext: $(BIN)/extcmp_orig $(BIN)/extcmp_ef $(BIN)/extcmp_h

$(BIN)/extcmp_%: STD = $(EXT_STD)
$(BIN)/extcmp_%: $(EXT_SRC) args.h ozaki.h chol.h testutil.h common.h \
                 $(EXT)/ozimmu/%/libozimmu.a | $(BIN)
	$(NVCC) $(FLAGS) $(EXT_DEF) -DOZIMMU_FLAVOR=\"$*\" -o $@ $(EXT_SRC) \
	  $(EXT)/ozimmu/$*/libozimmu.a $(EXT_LIB)

$(BIN):
	mkdir -p $(BIN)

# Removes the executables built here.
clean:
	rm -f $(BIN)/bench_gemm $(BIN)/ozgemm $(BIN)/extcmp_orig $(BIN)/extcmp_ef $(BIN)/extcmp_h

.PHONY: all ext clean
