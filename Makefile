# Makefile for scientific computing kernels benchmark

# Directories
INCLUDE = include
KERNELS = kernels
BIN = build/bin
OBJ = build/obj

# Compilers and tools
CXX = g++
NVCC = nvcc
NVCC_PATH := $(shell which nvcc 2>/dev/null)

# Compiler flags
CXXFLAGS = -O3 -std=c++20 -I$(INCLUDE)
CXXFLAGS_SIMD = $(CXXFLAGS) -mavx2 -mfma
CXXFLAGS_OPENMP = $(CXXFLAGS) -fopenmp
CUDAFLAGS = -O3 -I$(INCLUDE)

# Linker detection
ifeq ($(NVCC_PATH),)
  CUDA_AVAILABLE = 0
  LINKER = $(CXX)
  LINKER_FLAGS = $(CXXFLAGS_OPENMP)
  $(info CUDA (nvcc) not found; will link with g++)
else
  CUDA_AVAILABLE = 1
  LINKER = $(NVCC)
  LINKER_FLAGS = $(CUDAFLAGS) -fopenmp
  $(info CUDA (nvcc) found; will link with nvcc)
endif

# ============================================================================
# Kernel definitions (add new kernels here!)
# ============================================================================
KERNELS_LIST = matrix_mul

# Backends for each kernel
BACKENDS = scalar simd openmp cuda

# ============================================================================
# Generic kernel object file builder
# ============================================================================
# For each kernel, build object files for each backend + registry
# Usage: $(call get_kernel_objs, kernel_name)
define get_kernel_objs
  $(foreach backend, $(BACKENDS), $(OBJ)/kernels/$(1)/$(backend).o) \
  $(OBJ)/kernels/$(1)/$(1).o
endef

# Build object file list for all kernels
KERNEL_OBJS = $(foreach kernel, $(KERNELS_LIST), $(call get_kernel_objs, $(kernel)))

# Filter out CUDA objects if CUDA is unavailable
ifeq ($(CUDA_AVAILABLE), 0)
  KERNEL_OBJS := $(filter-out $(OBJ)/kernels/%/cuda.o, $(KERNEL_OBJS))
endif

# Benchmark driver object
BENCHMARK_OBJ = $(OBJ)/bin/benchmark.o

# Test object
TEST_OBJ = $(OBJ)/tests/test_correctness.o

# All benchmark dependencies
BENCHMARK_DEPS = $(BENCHMARK_OBJ) $(KERNEL_OBJS)

# All test dependencies
TEST_DEPS = $(TEST_OBJ) $(KERNEL_OBJS)

# ============================================================================
# Build targets
# ============================================================================
.PHONY: all benchmark test clean help

all: benchmark test

benchmark: $(BIN)/benchmark

test: $(BIN)/test_correctness
	@echo "Running correctness tests..."
	@./$(BIN)/test_correctness

# ============================================================================
# Linking
# ============================================================================

# Main benchmark binary
$(BIN)/benchmark: $(BENCHMARK_DEPS)
	@mkdir -p $(BIN)
	@echo "Linking benchmark: $(LINKER)"
	$(LINKER) $(LINKER_FLAGS) -o $@ $^
	@echo "✓ Built: $@"

# Test binary
$(BIN)/test_correctness: $(TEST_DEPS)
	@mkdir -p $(BIN)
	@echo "Linking test: $(LINKER)"
	$(LINKER) $(LINKER_FLAGS) -o $@ $^
	@echo "✓ Built: $@"

# ============================================================================
# Compilation: Benchmark driver
# ============================================================================

$(OBJ)/bin/benchmark.o: bin/benchmark.cpp
	@mkdir -p $(OBJ)/bin
	@echo "Compiling: $< (with OpenMP)"
	$(CXX) $(CXXFLAGS_OPENMP) -c -o $@ $<

# ============================================================================
# Compilation: Tests
# ============================================================================

$(OBJ)/tests/test_correctness.o: tests/test_correctness.cpp
	@mkdir -p $(OBJ)/tests
	@echo "Compiling: $< (with OpenMP)"
	$(CXX) $(CXXFLAGS_OPENMP) -c -o $@ $<

# ============================================================================
# Compilation: Generic kernel backends (pattern rules for all kernels)
# ============================================================================

# Scalar backend pattern rule (baseline, no special flags)
$(OBJ)/kernels/%/scalar.o: $(KERNELS)/%/scalar.cpp
	@mkdir -p $(OBJ)/kernels/$*
	@echo "Compiling: $< (scalar)"
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# SIMD backend pattern rule (with AVX2 flags)
$(OBJ)/kernels/%/simd.o: $(KERNELS)/%/simd.cpp
	@mkdir -p $(OBJ)/kernels/$*
	@echo "Compiling: $< (SIMD: -mavx2 -mfma)"
	$(CXX) $(CXXFLAGS_SIMD) -c -o $@ $<

# OpenMP backend pattern rule (with threading)
$(OBJ)/kernels/%/openmp.o: $(KERNELS)/%/openmp.cpp
	@mkdir -p $(OBJ)/kernels/$*
	@echo "Compiling: $< (OpenMP: -fopenmp)"
	$(CXX) $(CXXFLAGS_OPENMP) -c -o $@ $<

# CUDA backend pattern rule (only if nvcc available)
ifeq ($(CUDA_AVAILABLE), 1)
$(OBJ)/kernels/%/cuda.o: $(KERNELS)/%/cuda.cu
	@mkdir -p $(OBJ)/kernels/$*
	@echo "Compiling: $< (CUDA)"
	$(NVCC) $(CUDAFLAGS) -c -o $@ $<
endif

# Kernel registry pattern rule (links backends together)
$(OBJ)/kernels/%/%.o: $(KERNELS)/%/%.cpp
	@mkdir -p $(OBJ)/kernels/$*
	@echo "Compiling: $< (registry)"
	$(CXX) $(CXXFLAGS_OPENMP) -c -o $@ $<

# ============================================================================
# Utility targets
# ============================================================================

clean:
	@echo "Cleaning build artifacts..."
	rm -rf build/
	@echo "✓ Clean complete"

help:
	@echo "=== Scientific Computing Kernels Benchmark ==="
	@echo ""
	@echo "Available targets:"
	@echo "  make benchmark    - Build benchmark binary (default)"
	@echo "  make test         - Build and run correctness tests"
	@echo "  make all          - Build everything (benchmark + tests)"
	@echo "  make clean        - Remove all generated files"
	@echo "  make help         - Show this message"
	@echo ""
	@echo "Configuration:"
	@echo "  CUDA support:     $(if $(CUDA_AVAILABLE), yes (nvcc found), no (nvcc not found))"
	@echo "  C++ compiler:     $(CXX)"
	@echo "  Linker:           $(LINKER)"
	@echo "  Kernels:          $(KERNELS_LIST)"
	@echo ""
	@echo "Compilation flags:"
	@echo "  Baseline:         $(CXXFLAGS)"
	@echo "  SIMD:             $(CXXFLAGS_SIMD)"
	@echo "  OpenMP:           $(CXXFLAGS_OPENMP)"
	@echo "  CUDA:             $(CUDAFLAGS)"
	@echo ""
	@echo "Adding a new kernel:"
	@echo "  1. Create kernels/{name}/ directory"
	@echo "  2. Add {name}.h (interface) and {name}.cpp (registry)"
	@echo "  3. Add scalar.cpp, simd.cpp, openmp.cpp, cuda.cu backends"
	@echo "  4. Update KERNELS_LIST in Makefile: KERNELS_LIST = matrix_mul dot_product ..."
	@echo "  5. Update bin/benchmark.cpp to include and call new kernel"
	@echo "  6. Run: make benchmark"
	@echo ""
	@echo "Compilation rules are generic:"
	@echo "  - All scalar backends compile with: $(CXXFLAGS)"
	@echo "  - All SIMD backends compile with: $(CXXFLAGS_SIMD)"
	@echo "  - All OpenMP backends compile with: $(CXXFLAGS_OPENMP)"
	@echo "  - All CUDA backends compile with: $(CUDAFLAGS)"
	@echo "  - All registries compile with: $(CXXFLAGS_OPENMP)"

.PHONY: help
