# simdbenchmark

A small C++ project for practicing scientific computation methods and comparing different implementation styles on the same workload.

The goal is to study how the same kernel performs when written as:

* a scalar CPU implementation
* a SIMD-optimized CPU implementation
* an OpenMP multithreaded CPU implementation
* a CUDA GPU implementation

The project is designed to make benchmarking and correctness checking easy, so each backend can be compared fairly.

## What this project is for

This repository is a practice ground for performance-oriented scientific programming. It is meant to help explore questions like:

* How fast is a simple scalar implementation?
* How much does SIMD improve throughput?
* When does OpenMP scale well?
* When is a GPU worth the overhead?
* How do different approaches compare on the exact same input?

The project is especially useful for kernels such as:

* dot product
* vector addition
* matrix multiplication
* stencil updates
* reductions
* small numerical experiments

## Core ideas

### Kernel

A kernel is the computation itself: the mathematical operation or algorithm.

Example: dot product.

For two vectors `a` and `b`, the dot product is:

```cpp
sum += a[i] * b[i];
```

That is the kernel.

### Problem instance

A problem instance is the specific input used for benchmarking.

Example:

* vector length = 10,000,000
* values generated from a fixed random seed
* same input reused across all implementations

Problem instances belong in the benchmark/test layer, not inside the kernel definition.

### Backend

A backend is the implementation strategy used to execute a kernel.

Examples:

* scalar
* SIMD
* OpenMP
* CUDA

The same kernel can have many backends.

## Repository structure

```text
repo/
├─ Makefile                     # Build orchestration
├─ README.md
├─ docs/
│  ├─ methodology.md
│  └─ results/
├─ include/                     # Shared utilities (header-only)
│  ├─ timer.h                  # Timer class
│  ├─ matrix.h                 # Matrix struct and helpers
│  ├─ benchmark.h              # BenchmarkResult and benchmark() template
│  └─ io.h                      # Result printing utilities
├─ kernels/                     # Each kernel in its own folder
│  ├─ matrix_mul/
│  │  ├─ matrix_mul.h          # Kernel interface with registry declarations
│  │  ├─ matrix_mul.cpp        # Registry and forward declarations (links backends)
│  │  ├─ scalar.cpp            # Scalar backend implementation
│  │  ├─ simd.cpp              # SIMD backend implementation
│  │  ├─ openmp.cpp            # OpenMP backend implementation
│  │  └─ cuda.cu               # CUDA backend implementation (optional)
│  ├─ dot_product/
│  │  ├─ dot_product.h
│  │  ├─ dot_product.cpp       # Registry for dot_product
│  │  ├─ scalar.cpp
│  │  ├─ simd.cpp
│  │  ├─ openmp.cpp
│  │  └─ cuda.cu
│  ├─ vector_add/
│  │  ├─ vector_add.h
│  │  ├─ vector_add.cpp
│  │  ├─ scalar.cpp
│  │  ├─ simd.cpp
│  │  ├─ openmp.cpp
│  │  └─ cuda.cu
│  └─ stencil/
│     ├─ stencil.h
│     ├─ stencil.cpp
│     ├─ scalar.cpp
│     └─ ...
├─ bin/
│  └─ benchmark.cpp             # Main benchmark driver
├─ tests/
│  └─ test_correctness.cpp      # Correctness verification (all backends == scalar)
└─ build/                        # Generated (in .gitignore)
   ├─ obj/
   │  ├─ bin/
   │  ├─ kernels/
   │  └─ tests/
   └─ bin/
      ├─ benchmark
      └─ test_correctness
```

## Design principles

### Deduplication: Everything in include/

Shared infrastructure **lives once and is linked everywhere**:

| Resource | Location | Benefit |
|----------|----------|---------|
| `Timer` class | `include/timer.h` | Used by benchmark driver, tests, custom profilers |
| `Matrix`, `fill_random()` | `include/matrix.h` | Consistent data structures across all kernels |
| `BenchmarkResult benchmark()` | `include/benchmark.h` | Template reusable for any kernel—no per-kernel copy |
| Result formatting | `include/io.h` | Consistent output format, easy to add CSV/plotting |
| Compiler flags | `Makefile` | Single source of compile truth; no duplicated flags in scripts |

### Registry pattern: Centralized backend discovery

Each kernel has a **registry file** (`.cpp`) that centralizes backend registration:

```cpp
// Example: kernels/dot_product/dot_product.h (interface)
#include "../include/benchmark.h"

using DotFunc = float(*)(const float* a, const float* b, size_t n);

struct KernelBackend {
    const char* name;    // "scalar", "simd", "openmp", "cuda"
    DotFunc func;
};

extern const KernelBackend dot_product_backends[];
extern const int dot_product_backend_count;
```

```cpp
// kernels/dot_product/dot_product.cpp (registry implementation)
#include "dot_product.h"

// Forward declare implementations (defined in scalar.cpp, simd.cpp, etc.)
float dot_product_scalar(const float* a, const float* b, size_t n);
float dot_product_simd(const float* a, const float* b, size_t n);
float dot_product_openmp(const float* a, const float* b, size_t n);
float dot_product_cuda(const float* a, const float* b, size_t n);

// Build the registry
const KernelBackend dot_product_backends[] = {
    {"scalar", dot_product_scalar},
    {"simd", dot_product_simd},
    {"openmp", dot_product_openmp},
    {"cuda", dot_product_cuda}
};
const int dot_product_backend_count = 4;
```

Then in `bin/benchmark.cpp`:

```cpp
#include "dot_product.h"

int main() {
    // Auto-discovers all backends from registry
    for (int i = 0; i < dot_product_backend_count; i++) {
        auto result = benchmark(dot_product_backends[i].func, n, iterations);
        printf("%s: %.2f GFLOPS\n", dot_product_backends[i].name, result.gflops);
    }
}
```

**Benefit**: Adding a new backend is *one line in the registry file*. No changes to `benchmark.cpp` needed.

### One file per backend implementation

Each backend file is **independent** and self-contained:

* `kernels/dot_product/scalar.cpp` — scalar implementation only
* `kernels/dot_product/simd.cpp` — SIMD implementation only
* `kernels/dot_product/openmp.cpp` — OpenMP implementation only
* `kernels/dot_product/cuda.cu` — CUDA implementation only

Each compiles with **backend-specific flags** (see Compilation below), then links together through the registry.

## Building

### Compilation architecture

The build process involves **four compilation stages** that come together at link time:

#### Stage 1: Compile each backend independently (with backend-specific flags)

Each backend compiles **in isolation** with its own optimization flags:

```bash
# Scalar backend: baseline optimization
g++ -O3 -std=c++20 -Iinclude \
    -c kernels/dot_product/scalar.cpp \
    -o build/obj/kernels/dot_product/scalar.o

# SIMD backend: with AVX2 and FMA intrinsics
g++ -O3 -std=c++20 -mavx2 -mfma -Iinclude \
    -c kernels/dot_product/simd.cpp \
    -o build/obj/kernels/dot_product/simd.o

# OpenMP backend: with thread support
g++ -O3 -std=c++20 -fopenmp -Iinclude \
    -c kernels/dot_product/openmp.cpp \
    -o build/obj/kernels/dot_product/openmp.o

# CUDA backend: with nvcc compiler (if available)
nvcc -O3 -Iinclude \
    -c kernels/dot_product/cuda.cu \
    -o build/obj/kernels/dot_product/cuda.o
```

Each produces a **separate object file** with no knowledge of other backends.

#### Stage 2: Compile the registry file (bridges backends to benchmark driver)

```bash
g++ -O3 -std=c++20 -fopenmp -Iinclude \
    -c kernels/dot_product/dot_product.cpp \
    -o build/obj/kernels/dot_product/dot_product.o
```

The registry file (`dot_product.cpp`) **forward-declares** all backend implementations and builds the registry array. This file has **unresolved symbols** (the functions from each backend) that the linker will satisfy.

#### Stage 3: Compile the benchmark driver

```bash
g++ -O3 -std=c++20 -fopenmp -Iinclude \
    -c bin/benchmark.cpp \
    -o build/obj/bin/benchmark.o
```

The driver includes only the kernel **header** and loops over the registry. No backend knowledge needed.

#### Stage 4: Link everything (with appropriate linker)

**If CUDA is available**, use `nvcc` as the linker to pull in CUDA runtime:

```bash
nvcc -O3 build/obj/bin/benchmark.o \
     build/obj/kernels/dot_product/dot_product.o \
     build/obj/kernels/dot_product/scalar.o \
     build/obj/kernels/dot_product/simd.o \
     build/obj/kernels/dot_product/openmp.o \
     build/obj/kernels/dot_product/cuda.o \
     -o build/bin/benchmark -fopenmp
```

**If CUDA is NOT available**, use `g++` (simpler, no CUDA runtime needed):

```bash
g++ -O3 -std=c++20 -fopenmp \
    build/obj/bin/benchmark.o \
    build/obj/kernels/dot_product/dot_product.o \
    build/obj/kernels/dot_product/scalar.o \
    build/obj/kernels/dot_product/simd.o \
    build/obj/kernels/dot_product/openmp.o \
    -o build/bin/benchmark
```

The linker resolves the forward declarations in `dot_product.o` with the actual implementations from `scalar.o`, `simd.o`, etc.

### Prerequisites

* `g++` or `clang++` (C++20 or later)
* `make`
* `libgomp` (OpenMP, usually packaged with gcc)
* `nvcc` (optional; if absent, CUDA backends are skipped with warning)

### Build commands

```bash
# Build benchmark binary
make benchmark

# Build and run correctness tests
make test

# Build everything
make all

# Clean generated files
make clean
```

### Makefile features

* **Automatic CUDA detection**: Checks for `nvcc` in PATH
  * If found: compiles CUDA backends and links with `nvcc`
  * If not found: skips CUDA backends and links with `g++` (warning printed)
* **Per-backend compile flags**: 
  * Scalar: `-O3 -std=c++20`
  * SIMD: `-O3 -std=c++20 -mavx2 -mfma`
  * OpenMP: `-O3 -std=c++20 -fopenmp`
  * CUDA: `nvcc -O3 -Iinclude`
* **Conditional linking**: Automatically selects `nvcc` or `g++` based on CUDA availability
* **Modular compilation**: Backends compile independently; registry and driver link them on demand

## Benchmarking

### Parameters

Parameters are compiled into the benchmark binary for reproducibility and simplicity:

* **Matrix size**: 512×512 (configurable in code)
* **Vector length**: 10,000,000 (configurable in code)
* **Problem instances**: Fixed random seed (42) for reproducibility
* **Iterations**: 10 runs per backend, averaged
* **Warmup**: 1 run before timing to stabilize cache/clocks

### Benchmark workflow

```text
for each kernel:
  for each backend:
    1. allocate input data
    2. fill with fixed seed
    3. warmup run
    4. measure N iterations
    5. validate correctness (vs. scalar)
    6. report runtime & GFLOPs
```

### Running benchmarks

```bash
# Build and run
make benchmark
./build/bin/benchmark

# Example output:
# matrix_mul (512x512):
#   scalar:  87.3 ms,  3.1 GFLOPS
#   simd:    25.1 ms, 10.8 GFLOPS
#   openmp:  12.8 ms, 21.1 GFLOPS
#   cuda:     5.2 ms, 51.7 GFLOPS
```

### Correctness testing

```bash
# Build and run tests
make test
./build/bin/test_correctness

# Verifies: simd output == scalar output, openmp == scalar, cuda == scalar
# (within floating-point tolerance)
```

## Extending the project

### Adding a new kernel (e.g., dot_product)

1. Create `kernels/dot_product/dot_product.h`:
   ```cpp
   #include "../../include/benchmark.h"
   
   using DotFunc = float(*)(const float* a, const float* b, size_t n);
   
   struct KernelBackend {
       const char* name;
       DotFunc func;
   };
   
   extern const KernelBackend dot_product_backends[];
   extern const int dot_product_backend_count;
   ```

2. Create `kernels/dot_product/dot_product.cpp` (registry):
   ```cpp
   #include "dot_product.h"
   
   // Forward declare implementations from each backend file
   float dot_product_scalar(const float* a, const float* b, size_t n);
   float dot_product_simd(const float* a, const float* b, size_t n);
   float dot_product_openmp(const float* a, const float* b, size_t n);
   float dot_product_cuda(const float* a, const float* b, size_t n);
   
   // Build the registry
   const KernelBackend dot_product_backends[] = {
       {"scalar", dot_product_scalar},
       {"simd", dot_product_simd},
       {"openmp", dot_product_openmp},
       {"cuda", dot_product_cuda}
   };
   const int dot_product_backend_count = 4;
   ```

3. Create backend implementations:
   - `kernels/dot_product/scalar.cpp`:
     ```cpp
     float dot_product_scalar(const float* a, const float* b, size_t n) {
         float sum = 0.0f;
         for (size_t i = 0; i < n; i++) sum += a[i] * b[i];
         return sum;
     }
     ```
   - `kernels/dot_product/simd.cpp` (SIMD variant)
   - `kernels/dot_product/openmp.cpp` (OpenMP variant)
   - `kernels/dot_product/cuda.cu` (CUDA variant)

4. Update `Makefile`: Add `dot_product` to the `KERNELS` list and define its backend compile rules.

5. Update `bin/benchmark.cpp` to include and call the dot_product registry:
   ```cpp
   #include "dot_product.h"
   
   int main() {
       // Benchmark dot_product
       for (int i = 0; i < dot_product_backend_count; i++) {
           auto result = benchmark(dot_product_backends[i].func, n, iterations);
           printf("dot_product (%s): %.2f GFLOPS\n", 
                  dot_product_backends[i].name, result.gflops);
       }
   }
   ```

### Adding a new backend (e.g., SIMD to matrix_mul)

1. Create `kernels/matrix_mul/simd.cpp`:
   ```cpp
   void matmul_simd(const Matrix& A, const Matrix& B, Matrix& C) {
       // SIMD implementation using AVX2, etc.
   }
   ```

2. Update `kernels/matrix_mul/matrix_mul.cpp` to register it:
   ```cpp
   extern void matmul_simd(const Matrix&, const Matrix&, Matrix&);
   
   const KernelBackend matrix_mul_backends[] = {
       {"scalar", matmul_scalar},
       {"simd", matmul_simd},  // <-- Add this line
       // ...
   };
   const int matrix_mul_backend_count = /* updated count */;
   ```

3. Update `Makefile` to compile the new backend with SIMD flags.

4. Recompile: `make benchmark`

**No other changes needed.** The benchmark driver automatically discovers the new backend through the registry.

## Benchmarking goals

A benchmark should:

1. Generate a controlled problem instance
2. Run each backend on the exact same data
3. Measure execution time reliably (warmup, multiple iterations, averaged)
4. Validate the result against a trusted reference (scalar implementation)
5. Report useful metrics such as throughput, GFLOPs, or bandwidth

## Important benchmark rules

* Use the same input for every backend.
* Use a fixed random seed so runs are reproducible.
* Run a warmup before timing to stabilize CPU clocks and caches.
* Use multiple iterations and average them.
* Avoid timing setup and allocation unless that is part of what you want to measure.
* Validate numerical results with tolerances when floating-point error is expected.

## Expected workflow

1. Implement a kernel in scalar form.
2. Add unit tests to confirm correctness.
3. Add SIMD optimization.
4. Add OpenMP parallelism.
5. Add a CUDA implementation (optional; skipped if nvcc unavailable).
6. Benchmark all versions on the same inputs.
7. Record and compare the results.

## What to measure

At minimum, record:

* runtime in milliseconds
* speedup versus scalar
* output correctness (pass/fail)
* problem size

Useful derived metrics include:

* GFLOPs (floating-point operations per second)
* GB/s bandwidth
* speedup factor (backend time / scalar time)
* efficiency (theoretical peak / observed)

## Good habits for scientific computation

* Keep a trusted **scalar reference** implementation.
* Separate the **math** from the **benchmarking infrastructure**.
* Reuse the **same input data** for all backends.
* Treat **floating-point comparisons** carefully (use tolerance, not exact equality).
* Save results with **metadata**: compiler, flags, CPU model, GPU model, date, dataset seed.
* Validate **before comparing**—correctness first, performance second.

## Why this structure works

This layout keeps the project **clean, modular, and scalable**:

| Concern | Location | Pattern |
|---------|----------|---------|
| Shared utilities | `include/` | Header-only; write once, link everywhere |
| Kernel interface | `kernels/{name}/{name}.h` | Declares registry (backends list) |
| Backend registry | `kernels/{name}/{name}.cpp` | Centralizes all backends for one kernel; forward declares implementations |
| Backend implementations | `kernels/{name}/{backend}.cpp` | One file per backend; independent compilation with backend-specific flags |
| Benchmark driver | `bin/benchmark.cpp` | Simple loop over kernel registries; no hardcoding |
| Tests | `tests/` | Isolated verification using same registries |
| Build rules | `Makefile` | Compiler flags and linker centralized; CUDA auto-detected |

**Key benefits**:

1. **Deduplication**: Shared code (Timer, Matrix, benchmark harness) compiled once, linked everywhere
2. **Isolation**: Each backend compiles independently with optimal flags; no flag conflicts
3. **Discovery**: Registry pattern means benchmark driver auto-discovers backends; no hardcoding
4. **Scalability**: Adding a new kernel is: create folder, add header + registry .cpp + backend files, update Makefile
5. **Adding backends**: Just add a `.cpp` file, register it in the kernel's `.cpp` registry, compile with backend-specific flags
6. **Conditional features**: CUDA is optional; automatic detection; non-CUDA builds still work

That separation makes it **easy to add new kernels and new execution strategies later** without turning the repository into a tangle of special cases.

## Current state

This is the **planned architecture**. Implementation is proceeding in phases:

- [ ] Extract `include/common/` utilities from existing code
- [ ] Reorganize `kernels/matrix_mul/` with registry pattern
- [ ] Refactor `bin/benchmark.cpp` as main driver
- [ ] Create `tests/test_correctness.cpp` with testing framework
- [ ] Implement `Makefile` with CUDA detection and modular build
- [ ] Add additional kernels (dot_product, vector_add, stencil)

See commit messages for implementation progress.


