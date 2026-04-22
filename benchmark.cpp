#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <numeric>
#include <iomanip>

using namespace std;

// -----------------------------
// Matrix structure (row-major)
// -----------------------------
struct Matrix {
    int n;
    vector<float> data;

    Matrix(int n) : n(n), data(n * n, 0.0f) {}

    float* row(int i) { return &data[i * n]; }
    const float* row(int i) const { return &data[i * n]; }
};

// -----------------------------
// Random matrix initialization
// -----------------------------
void fill_random(Matrix& m) {
    mt19937 rng(42);
    uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (auto& x : m.data) {
        x = dist(rng);
    }
}

// -----------------------------
// Prevent compiler optimization
// -----------------------------
volatile float sink = 0.0f;

void consume(const Matrix& m) {
    float sum = 0.0f;
    for (float x : m.data) {
        sum += x;
    }
    sink = sum;
}

// -----------------------------
// Timer utility
// -----------------------------
class Timer {
public:
    void start() {
        start_time = chrono::high_resolution_clock::now();
    }

    double stop() {
        auto end_time = chrono::high_resolution_clock::now();
        chrono::duration<double> diff = end_time - start_time;
        return diff.count(); // seconds
    }

private:
    chrono::high_resolution_clock::time_point start_time;
};

// -----------------------------
// Naive matrix multiplication
// -----------------------------
void matmul_naive(const Matrix& A, const Matrix& B, Matrix& C) {
    int n = A.n;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += A.row(i)[k] * B.row(k)[j];
            }
            C.data[i * n + j] = sum;
        }
    }
}

void matmul_rowrow(const Matrix& A, const Matrix& B, Matrix& C) { // test if this becomes vectorized
    int n = A.n;

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += A.row(i)[k] * B.row(j)[k];
            }
            C.data[i * n + j] = sum;
        }
    }
}

// -----------------------------
// Benchmark result structure
// -----------------------------
struct BenchmarkResult {
    double avg_time;   // seconds
    double gflops;
};

// -----------------------------
// Benchmark function
// -----------------------------
BenchmarkResult benchmark(
    void (*func)(const Matrix&, const Matrix&, Matrix&),
    int n,
    int iterations
) {
    Matrix A(n), B(n), C(n);

    fill_random(A);
    fill_random(B);

    Timer timer;

    // Warm-up run
    func(A, B, C);

    vector<double> times;
    times.reserve(iterations);

    for (int i = 0; i < iterations; i++) {
        fill(C.data.begin(), C.data.end(), 0.0f);

        timer.start();
        func(A, B, C);
        double t = timer.stop();

        times.push_back(t);
    }

    // Compute average time
    double avg = reduce(times.begin(), times.end(), 0.0) / iterations;

    // Compute GFLOPS: 2 * N^3 operations
    double flops = 2.0 * n * n * n;
    double gflops = (flops / avg) / 1e9;

    // Prevent optimization removal
    consume(C);

    return {avg, gflops};
}

// -----------------------------
// Main driver
// -----------------------------
int main() {
    vector<int> sizes = {128, 256, 512};

    int iterations = 5;

    cout << fixed << setprecision(6);

    cout << "Matrix Multiplication Benchmark\n";
    cout << "================================\n\n";

    cout << "Implementation: Naive\n\n";

    for (int n : sizes) {
        cout << "Size: " << n << " x " << n << "\n";

        auto result = benchmark(matmul_naive, n, iterations);
        auto result_row = benchmark(matmul_rowrow, n, iterations);

        cout << "Avg Time Naive  (s): " << result.avg_time << "\n";
        cout << "GFLOPS:              " << result.gflops << "\n";
        cout << "Avg Time RowRow (s): " << result_row.avg_time << "\n";
        cout << "GFLOPS:              " << result_row.gflops << "\n";
        cout << "--------------------------------\n";
    }

    return 0;
}