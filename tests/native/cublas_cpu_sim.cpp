#include "../../src/cublas/cublas_defs.hpp"
#include "../../src/cuda/cudart_defs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

static_assert(sizeof(cublasLtMatmulAlgo_t) == 64, "cuBLASLt algorithm ABI");
static_assert(offsetof(cublasLtMatmulHeuristicResult_t, workspaceSize) == 64, "cuBLASLt workspace ABI");
static_assert(sizeof(cublasLtMatmulHeuristicResult_t) == 96, "cuBLASLt heuristic ABI");

void check_cuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "CUDA failure (%s): %d\n", what, static_cast<int>(err));
    std::exit(2);
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st == CUBLAS_STATUS_SUCCESS) return;
    std::fprintf(stderr, "cuBLAS failure (%s): %d\n", what, static_cast<int>(st));
    std::exit(3);
}

float rand_f32(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    return dist(rng);
}

size_t idx_col_major(int row, int col, int ld) {
    return static_cast<size_t>(row) + static_cast<size_t>(col) * static_cast<size_t>(ld);
}

size_t idx_row_major(int row, int col, int ld) {
    return static_cast<size_t>(row) * static_cast<size_t>(ld) + static_cast<size_t>(col);
}

void gemm_ref_col_major(
    cublasOperation_t transa,
    cublasOperation_t transb,
    int m,
    int n,
    int k,
    float alpha,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    float beta,
    const float* C_in,
    int ldc,
    float* C_out
) {
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                const int a_row = (transa == CUBLAS_OP_N) ? row : p;
                const int a_col = (transa == CUBLAS_OP_N) ? p : row;
                const int b_row = (transb == CUBLAS_OP_N) ? p : col;
                const int b_col = (transb == CUBLAS_OP_N) ? col : p;
                acc += static_cast<double>(A[idx_col_major(a_row, a_col, lda)]) *
                       static_cast<double>(B[idx_col_major(b_row, b_col, ldb)]);
            }
            const size_t c_idx = idx_col_major(row, col, ldc);
            const double prev = static_cast<double>(C_in[c_idx]);
            C_out[c_idx] = static_cast<float>(static_cast<double>(alpha) * acc + static_cast<double>(beta) * prev);
        }
    }
}

void matmul_ref_row_major_bias_relu(
    int m,
    int n,
    int k,
    float alpha,
    const float* A,
    int lda,
    const float* B,
    int ldb,
    float beta,
    const float* C,
    int ldc,
    const float* bias, // length m
    float* D,
    int ldd
) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            double acc = 0.0;
            for (int p = 0; p < k; ++p) {
                acc += static_cast<double>(A[idx_row_major(row, p, lda)]) *
                       static_cast<double>(B[idx_row_major(p, col, ldb)]);
            }
            double out = static_cast<double>(alpha) * acc + static_cast<double>(beta) * static_cast<double>(C[idx_row_major(row, col, ldc)]);
            out += static_cast<double>(bias[row]);
            if (out < 0.0) out = 0.0;
            D[idx_row_major(row, col, ldd)] = static_cast<float>(out);
        }
    }
}

bool allclose(const std::vector<float>& a, const std::vector<float>& b, float atol, float rtol) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        const float tol = atol + rtol * std::fabs(b[i]);
        if (diff > tol || std::isnan(diff)) {
            std::fprintf(stderr, "Mismatch at %zu: got=%g expected=%g diff=%g tol=%g\n", i, a[i], b[i], diff, tol);
            return false;
        }
    }
    return true;
}

bool allclose_scalar(float got, float expected, float atol, float rtol, const char* what) {
    const float diff = std::fabs(got - expected);
    const float tol = atol + rtol * std::fabs(expected);
    if (diff > tol || std::isnan(diff)) {
        std::fprintf(stderr, "%s mismatch: got=%g expected=%g diff=%g tol=%g\n", what, got, expected, diff, tol);
        return false;
    }
    return true;
}

} // namespace

int main() {
    std::mt19937 rng(12345);

    // -------------------------
    // Test 1: cublasSgemm_v2
    // -------------------------
    {
        const int m = 7;
        const int n = 5;
        const int k = 6;
        const int lda = 9;  // padded
        const int ldb = 8;  // padded
        const int ldc = 10; // padded
        const float alpha = 1.25f;
        const float beta = -0.5f;

        std::vector<float> hA(static_cast<size_t>(lda) * k);
        std::vector<float> hB(static_cast<size_t>(ldb) * n);
        std::vector<float> hC(static_cast<size_t>(ldc) * n);

        for (auto& v : hA) v = rand_f32(rng);
        for (auto& v : hB) v = rand_f32(rng);
        for (auto& v : hC) v = rand_f32(rng);

        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)), "cudaMalloc A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(float)), "cudaMalloc B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(float)), "cudaMalloc C");

        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D B");
        check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        check_cublas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode_v2");

        check_cublas(
            cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc),
            "cublasSgemm_v2"
        );

        std::vector<float> got(hC.size());
        check_cuda(cudaMemcpy(got.data(), dC, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H C");

        std::vector<float> expected = hC;
        gemm_ref_col_major(CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, alpha, hA.data(), lda, hB.data(), ldb, beta, hC.data(), ldc, expected.data());

        if (!allclose(got, expected, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test1 failed: cublasSgemm_v2 mismatch\n");
            return 1;
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dA), "cudaFree A");
        check_cuda(cudaFree(dB), "cudaFree B");
        check_cuda(cudaFree(dC), "cudaFree C");
        std::printf("Test1 OK: cublasSgemm_v2\n");
    }

    // -------------------------
    // Test 1b: k=0 GEMM scales C by beta; A and B are never read, so padded
    // leading dimensions must not be checked against their allocations.
    // -------------------------
    {
        const int m = 2;
        const int n = 2;
        const float alpha = 1.0f;
        const float beta = 2.0f;
        const std::vector<float> hC = {1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> expected = {2.0f, 4.0f, 6.0f, 8.0f};

        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), 4 * sizeof(float)), "cudaMalloc A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), 4 * sizeof(float)), "cudaMalloc B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(float)), "cudaMalloc C");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        for (int variant = 0; variant < 2; ++variant) {
            check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C");
            if (variant == 0) {
                check_cublas(
                    cublasSgemm_v2(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, 0, &alpha, dA, 4, dB, 1, &beta, dC, m),
                    "cublasSgemm_v2 k=0"
                );
            } else {
                check_cublas(
                    cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_T, m, n, 0, &alpha, dA, 0, m, dB, 0, 4, &beta,
                                 dC, 0, m, 0, CUBLAS_GEMM_DEFAULT),
                    "cublasGemmEx k=0"
                );
            }
            std::vector<float> got(hC.size());
            check_cuda(cudaMemcpy(got.data(), dC, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H C");
            if (!allclose(got, expected, 0.0f, 0.0f)) {
                std::fprintf(stderr, "Test1b failed: k=0 GEMM variant %d mismatch\n", variant);
                return 1;
            }
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dA), "cudaFree A");
        check_cuda(cudaFree(dB), "cudaFree B");
        check_cuda(cudaFree(dC), "cudaFree C");
        std::printf("Test1b OK: k=0 GEMM\n");
    }

    // -------------------------
    // Test 2: cublasLtMatmul (row-major + bias + relu)
    // -------------------------
    {
        // Keep constants local to avoid pulling CUDA headers.
        constexpr int32_t CUBLASLT_MATRIX_LAYOUT_ORDER = 1;
        constexpr int32_t CUBLASLT_ORDER_ROW = 1;
        constexpr int32_t CUBLASLT_MATMUL_DESC_EPILOGUE = 7;
        constexpr int32_t CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8;
        constexpr uint32_t CUBLASLT_EPILOGUE_RELU_BIAS = 6; // RELU|BIAS

        constexpr int32_t CUDA_R_32F = 0;

        const int m = 6;
        const int n = 4;
        const int k = 5;
        const int lda = 7;
        const int ldb = 6;
        const int ldc = 5;
        const int ldd = 8;

        const float alpha = 1.0f;
        const float beta = 0.25f;

        std::vector<float> hA(static_cast<size_t>(lda) * m);
        std::vector<float> hB(static_cast<size_t>(ldb) * k);
        std::vector<float> hC(static_cast<size_t>(ldc) * m);
        std::vector<float> hBias(static_cast<size_t>(m));

        for (auto& v : hA) v = rand_f32(rng);
        for (auto& v : hB) v = rand_f32(rng);
        for (auto& v : hC) v = rand_f32(rng);
        for (auto& v : hBias) v = rand_f32(rng);

        float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dBias = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)), "cudaMalloc A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(float)), "cudaMalloc B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(float)), "cudaMalloc C");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dD), static_cast<size_t>(ldd) * m * sizeof(float)), "cudaMalloc D");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dBias), hBias.size() * sizeof(float)), "cudaMalloc Bias");

        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D B");
        check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C");
        check_cuda(cudaMemcpy(dBias, hBias.data(), hBias.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Bias");
        check_cuda(cudaMemset(dD, 0, static_cast<size_t>(ldd) * m * sizeof(float)), "cudaMemset D");

        cublasLtHandle_t lt = nullptr;
        check_cublas(cublasLtCreate(&lt), "cublasLtCreate");

        cublasLtMatmulDesc_t op = nullptr;
        check_cublas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");

        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &CUBLASLT_EPILOGUE_RELU_BIAS, sizeof(CUBLASLT_EPILOGUE_RELU_BIAS)),
                     "cublasLtMatmulDescSetAttribute epilogue");
        const void* bias_ptr = dBias;
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)),
                     "cublasLtMatmulDescSetAttribute bias");

        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        cublasLtMatrixLayout_t d_desc = nullptr;

        // A is m x k in row-major
        check_cublas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_32F, static_cast<uint64_t>(m), static_cast<uint64_t>(k), lda),
                     "cublasLtMatrixLayoutCreate A");
        check_cublas(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &CUBLASLT_ORDER_ROW, sizeof(CUBLASLT_ORDER_ROW)),
                     "cublasLtMatrixLayoutSetAttribute A order");

        // B is k x n in row-major
        check_cublas(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_32F, static_cast<uint64_t>(k), static_cast<uint64_t>(n), ldb),
                     "cublasLtMatrixLayoutCreate B");
        check_cublas(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &CUBLASLT_ORDER_ROW, sizeof(CUBLASLT_ORDER_ROW)),
                     "cublasLtMatrixLayoutSetAttribute B order");

        // C is m x n in row-major
        check_cublas(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, static_cast<uint64_t>(m), static_cast<uint64_t>(n), ldc),
                     "cublasLtMatrixLayoutCreate C");
        check_cublas(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &CUBLASLT_ORDER_ROW, sizeof(CUBLASLT_ORDER_ROW)),
                     "cublasLtMatrixLayoutSetAttribute C order");

        // D is m x n in row-major
        check_cublas(cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_32F, static_cast<uint64_t>(m), static_cast<uint64_t>(n), ldd),
                     "cublasLtMatrixLayoutCreate D");
        check_cublas(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &CUBLASLT_ORDER_ROW, sizeof(CUBLASLT_ORDER_ROW)),
                     "cublasLtMatrixLayoutSetAttribute D order");

        cublasLtMatmulHeuristicResult_t heuristic;
        std::memset(&heuristic, 0xa5, sizeof(heuristic));
        int algorithm_count = 0;
        check_cublas(cublasLtMatmulAlgoGetHeuristic(
            lt, op, a_desc, b_desc, c_desc, d_desc, nullptr, 1, &heuristic, &algorithm_count
        ), "cublasLtMatmulAlgoGetHeuristic");
        if (algorithm_count != 1 || heuristic.workspaceSize != 0 || heuristic.state != CUBLAS_STATUS_SUCCESS ||
            heuristic.wavesCount != 1.0f || heuristic.algo.data[7] != 0) {
            std::fprintf(stderr, "cuBLASLt heuristic returned invalid ABI fields\n");
            return 3;
        }
        check_cublas(
            cublasLtMatmul(
                lt, op, &alpha, dA, a_desc, dB, b_desc, &beta, dC, c_desc, dD, d_desc, &heuristic.algo, nullptr, 0, nullptr
            ),
            "cublasLtMatmul"
        );

        std::vector<float> got(static_cast<size_t>(ldd) * m);
        check_cuda(cudaMemcpy(got.data(), dD, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H D");

        std::vector<float> expected(got.size(), 0.0f);
        matmul_ref_row_major_bias_relu(m, n, k, alpha, hA.data(), lda, hB.data(), ldb, beta, hC.data(), ldc, hBias.data(), expected.data(), ldd);

        if (!allclose(got, expected, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test2 failed: cublasLtMatmul mismatch\n");
            return 1;
        }

        check_cublas(cublasLtMatrixLayoutDestroy(a_desc), "cublasLtMatrixLayoutDestroy A");
        check_cublas(cublasLtMatrixLayoutDestroy(b_desc), "cublasLtMatrixLayoutDestroy B");
        check_cublas(cublasLtMatrixLayoutDestroy(c_desc), "cublasLtMatrixLayoutDestroy C");
        check_cublas(cublasLtMatrixLayoutDestroy(d_desc), "cublasLtMatrixLayoutDestroy D");
        check_cublas(cublasLtMatmulDescDestroy(op), "cublasLtMatmulDescDestroy");
        check_cublas(cublasLtDestroy(lt), "cublasLtDestroy");

        check_cuda(cudaFree(dA), "cudaFree A");
        check_cuda(cudaFree(dB), "cudaFree B");
        check_cuda(cudaFree(dC), "cudaFree C");
        check_cuda(cudaFree(dD), "cudaFree D");
        check_cuda(cudaFree(dBias), "cudaFree Bias");
        std::printf("Test2 OK: cublasLtMatmul (row-major + bias + relu)\n");
    }

    // -------------------------
    // Test 3: cublasSgemm_v2 (transpose + device pointer mode)
    // -------------------------
    {
        const int m = 5;
        const int n = 4;
        const int k = 3;
        const int lda = 6; // padded
        const int ldb = 5; // padded
        const int ldc = 7; // padded

        const float alpha = 0.9f;
        const float beta = 0.1f;

        // With transa=T, A is (k x m) in column-major (lda x m).
        std::vector<float> hA(static_cast<size_t>(lda) * m);
        std::vector<float> hB(static_cast<size_t>(ldb) * n);
        std::vector<float> hC(static_cast<size_t>(ldc) * n);

        for (auto& v : hA) v = rand_f32(rng);
        for (auto& v : hB) v = rand_f32(rng);
        for (auto& v : hC) v = rand_f32(rng);

        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        float *dAlpha = nullptr, *dBeta = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)), "cudaMalloc A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(float)), "cudaMalloc B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(float)), "cudaMalloc C");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dAlpha), sizeof(float)), "cudaMalloc alpha");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dBeta), sizeof(float)), "cudaMalloc beta");

        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D B");
        check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C");
        check_cuda(cudaMemcpy(dAlpha, &alpha, sizeof(float), cudaMemcpyHostToDevice), "H2D alpha");
        check_cuda(cudaMemcpy(dBeta, &beta, sizeof(float), cudaMemcpyHostToDevice), "H2D beta");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        check_cublas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_DEVICE), "cublasSetPointerMode_v2");

        check_cublas(
            cublasSgemm_v2(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, dAlpha, dA, lda, dB, ldb, dBeta, dC, ldc),
            "cublasSgemm_v2"
        );

        std::vector<float> got(hC.size());
        check_cuda(cudaMemcpy(got.data(), dC, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H C");

        std::vector<float> expected = hC;
        gemm_ref_col_major(CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, alpha, hA.data(), lda, hB.data(), ldb, beta, hC.data(), ldc, expected.data());

        if (!allclose(got, expected, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test3 failed: cublasSgemm_v2 mismatch (transpose + device pointer mode)\n");
            return 1;
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dA), "cudaFree A");
        check_cuda(cudaFree(dB), "cudaFree B");
        check_cuda(cudaFree(dC), "cudaFree C");
        check_cuda(cudaFree(dAlpha), "cudaFree alpha");
        check_cuda(cudaFree(dBeta), "cudaFree beta");
        std::printf("Test3 OK: cublasSgemm_v2 (transpose + device pointer mode)\n");
    }

    // -------------------------
    // Test 4: cublasSgemmStridedBatched
    // -------------------------
    {
        const int m = 4;
        const int n = 3;
        const int k = 5;
        const int lda = 6; // padded
        const int ldb = 4; // padded
        const int ldc = 5; // padded
        const int batchCount = 3;

        const long long int strideA = static_cast<long long>(lda) * k + 13;
        const long long int strideB = static_cast<long long>(ldb) * k + 9;   // transb=T => B is (n x k), stored as (ldb x k)
        const long long int strideC = static_cast<long long>(ldc) * n + 7;

        const float alpha = -0.75f;
        const float beta = 0.5f;

        std::vector<float> hA(static_cast<size_t>(strideA) * batchCount);
        std::vector<float> hB(static_cast<size_t>(strideB) * batchCount);
        std::vector<float> hC(static_cast<size_t>(strideC) * batchCount);

        for (auto& v : hA) v = rand_f32(rng);
        for (auto& v : hB) v = rand_f32(rng);
        for (auto& v : hC) v = rand_f32(rng);

        float *dA = nullptr, *dB = nullptr, *dC = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)), "cudaMalloc A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(float)), "cudaMalloc B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(float)), "cudaMalloc C");

        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D B");
        check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        check_cublas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode_v2");

        check_cublas(
            cublasSgemmStridedBatched(
                handle,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                m,
                n,
                k,
                &alpha,
                dA,
                lda,
                strideA,
                dB,
                ldb,
                strideB,
                &beta,
                dC,
                ldc,
                strideC,
                batchCount
            ),
            "cublasSgemmStridedBatched"
        );

        std::vector<float> got(hC.size());
        check_cuda(cudaMemcpy(got.data(), dC, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H C");

        std::vector<float> expected = hC;
        for (int batch = 0; batch < batchCount; ++batch) {
            const float* Ab = hA.data() + static_cast<size_t>(batch) * static_cast<size_t>(strideA);
            const float* Bb = hB.data() + static_cast<size_t>(batch) * static_cast<size_t>(strideB);
            const float* Cin = hC.data() + static_cast<size_t>(batch) * static_cast<size_t>(strideC);
            float* Cout = expected.data() + static_cast<size_t>(batch) * static_cast<size_t>(strideC);
            gemm_ref_col_major(CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, alpha, Ab, lda, Bb, ldb, beta, Cin, ldc, Cout);
        }

        if (!allclose(got, expected, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test4 failed: cublasSgemmStridedBatched mismatch\n");
            return 1;
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dA), "cudaFree A");
        check_cuda(cudaFree(dB), "cudaFree B");
        check_cuda(cudaFree(dC), "cudaFree C");
        std::printf("Test4 OK: cublasSgemmStridedBatched\n");
    }

    // -------------------------
    // Test 5: cublasSgemmBatched
    // -------------------------
    {
        const int m = 3;
        const int n = 4;
        const int k = 2;
        const int lda = 5; // padded
        const int ldb = 4; // padded
        const int ldc = 6; // padded
        const int batchCount = 2;

        const float alpha = 1.0f;
        const float beta = -0.25f;

        std::vector<std::vector<float>> hA(batchCount);
        std::vector<std::vector<float>> hB(batchCount);
        std::vector<std::vector<float>> hC(batchCount);
        std::vector<std::vector<float>> expected(batchCount);

        for (int batch = 0; batch < batchCount; ++batch) {
            hA[batch].resize(static_cast<size_t>(lda) * k);
            hB[batch].resize(static_cast<size_t>(ldb) * n);
            hC[batch].resize(static_cast<size_t>(ldc) * n);

            for (auto& v : hA[batch]) v = rand_f32(rng);
            for (auto& v : hB[batch]) v = rand_f32(rng);
            for (auto& v : hC[batch]) v = rand_f32(rng);

            expected[batch] = hC[batch];
            gemm_ref_col_major(CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, alpha, hA[batch].data(), lda, hB[batch].data(), ldb, beta, hC[batch].data(), ldc, expected[batch].data());
        }

        std::vector<float*> dA(batchCount);
        std::vector<float*> dB(batchCount);
        std::vector<float*> dC(batchCount);
        for (int batch = 0; batch < batchCount; ++batch) {
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA[batch]), hA[batch].size() * sizeof(float)), "cudaMalloc A");
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB[batch]), hB[batch].size() * sizeof(float)), "cudaMalloc B");
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC[batch]), hC[batch].size() * sizeof(float)), "cudaMalloc C");

            check_cuda(cudaMemcpy(dA[batch], hA[batch].data(), hA[batch].size() * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
            check_cuda(cudaMemcpy(dB[batch], hB[batch].data(), hB[batch].size() * sizeof(float), cudaMemcpyHostToDevice), "H2D B");
            check_cuda(cudaMemcpy(dC[batch], hC[batch].data(), hC[batch].size() * sizeof(float), cudaMemcpyHostToDevice), "H2D C");
        }

        std::vector<const float*> Aarray(batchCount);
        std::vector<const float*> Barray(batchCount);
        std::vector<float*> Carray(batchCount);
        for (int batch = 0; batch < batchCount; ++batch) {
            Aarray[batch] = dA[batch];
            Barray[batch] = dB[batch];
            Carray[batch] = dC[batch];
        }

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        check_cublas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode_v2");

        check_cublas(
            cublasSgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, Aarray.data(), lda, Barray.data(), ldb, &beta, Carray.data(), ldc, batchCount),
            "cublasSgemmBatched"
        );

        for (int batch = 0; batch < batchCount; ++batch) {
            std::vector<float> got(hC[batch].size());
            check_cuda(cudaMemcpy(got.data(), dC[batch], got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H C");
            if (!allclose(got, expected[batch], 1e-5f, 1e-5f)) {
                std::fprintf(stderr, "Test5 failed: cublasSgemmBatched mismatch at batch=%d\n", batch);
                return 1;
            }
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        for (int batch = 0; batch < batchCount; ++batch) {
            check_cuda(cudaFree(dA[batch]), "cudaFree A");
            check_cuda(cudaFree(dB[batch]), "cudaFree B");
            check_cuda(cudaFree(dC[batch]), "cudaFree C");
        }
        std::printf("Test5 OK: cublasSgemmBatched\n");
    }

    // -------------------------
    // Test 6: cuBLAS BLAS1 ops (axpy, dot, nrm2, asum, isamax)
    // -------------------------
    {
        const int n = 9;
        std::vector<float> hx(static_cast<size_t>(n));
        std::vector<float> hy(static_cast<size_t>(n));
        for (auto& v : hx) v = rand_f32(rng);
        for (auto& v : hy) v = rand_f32(rng);

        float* dX = nullptr;
        float* dY = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dX), hx.size() * sizeof(float)), "cudaMalloc X");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dY), hy.size() * sizeof(float)), "cudaMalloc Y");
        check_cuda(cudaMemcpy(dX, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D X");
        check_cuda(cudaMemcpy(dY, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Y");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        check_cublas(cublasSetPointerMode_v2(handle, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode_v2");

        // saxpy: y[i] = a * x[n-1-i] + y[i] (incx=-1, incy=1)
        const float a = 1.5f;
        {
            std::vector<float> expected = hy;
            for (int i = 0; i < n; ++i) {
                expected[static_cast<size_t>(i)] = a * hx[static_cast<size_t>(n - 1 - i)] + expected[static_cast<size_t>(i)];
            }
            check_cublas(cublasSaxpy_v2(handle, n, &a, dX, -1, dY, 1), "cublasSaxpy_v2");

            std::vector<float> got(hy.size());
            check_cuda(cudaMemcpy(got.data(), dY, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H Y");
            if (!allclose(got, expected, 1e-5f, 1e-5f)) {
                std::fprintf(stderr, "Test6 failed: cublasSaxpy_v2 mismatch\n");
                return 1;
            }
        }

        // dot: sum x[i] * y[n-1-i] (incy=-1)
        {
            // Reset Y so this test is independent of the previous axpy.
            check_cuda(cudaMemcpy(dY, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Y (dot)");

            float expected = 0.0f;
            for (int i = 0; i < n; ++i) {
                expected += hx[static_cast<size_t>(i)] * hy[static_cast<size_t>(n - 1 - i)];
            }
            float got = 0.0f;
            check_cublas(cublasSdot_v2(handle, n, dX, 1, dY, -1, &got), "cublasSdot_v2");
            if (!allclose_scalar(got, expected, 1e-5f, 1e-5f, "cublasSdot_v2")) {
                std::fprintf(stderr, "Test6 failed: cublasSdot_v2 mismatch\n");
                return 1;
            }
        }

        // nrm2: sqrt(sum x[i]^2)
        {
            float expected = 0.0f;
            for (int i = 0; i < n; ++i) {
                expected += hx[static_cast<size_t>(i)] * hx[static_cast<size_t>(i)];
            }
            expected = std::sqrt(expected);
            float got = 0.0f;
            check_cublas(cublasSnrm2_v2(handle, n, dX, 1, &got), "cublasSnrm2_v2");
            if (!allclose_scalar(got, expected, 1e-5f, 1e-5f, "cublasSnrm2_v2")) {
                std::fprintf(stderr, "Test6 failed: cublasSnrm2_v2 mismatch\n");
                return 1;
            }
        }

        // asum: sum abs(x[i])
        {
            float expected = 0.0f;
            for (int i = 0; i < n; ++i) {
                expected += std::fabs(hx[static_cast<size_t>(i)]);
            }
            float got = 0.0f;
            check_cublas(cublasSasum_v2(handle, n, dX, 1, &got), "cublasSasum_v2");
            if (!allclose_scalar(got, expected, 1e-5f, 1e-5f, "cublasSasum_v2")) {
                std::fprintf(stderr, "Test6 failed: cublasSasum_v2 mismatch\n");
                return 1;
            }
        }

        // isamax: 1-based index of max abs element
        {
            std::vector<float> hx2 = hx;
            hx2[2] = 100.0f; // ensure unique max abs
            check_cuda(cudaMemcpy(dX, hx2.data(), hx2.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D X (isamax)");

            int got = 0;
            check_cublas(cublasIsamax_v2(handle, n, dX, 1, &got), "cublasIsamax_v2");
            const int expected = 3; // 1-based index
            if (got != expected) {
                std::fprintf(stderr, "Test6 failed: cublasIsamax_v2 mismatch: got=%d expected=%d\n", got, expected);
                return 1;
            }
        }

        // The cuBLAS reference sets the result of amax/amin/asum/nrm2 to 0
        // when n <= 0 or incx <= 0, and the dot result to 0 when n <= 0.
        // axpy, copy and scal list no INVALID_VALUE, so n == 0 is a no-op.
        {
            const int bad_incs[] = {0, -1};
            for (int inc : bad_incs) {
                int index = -7;
                float value = -7.0f;
                check_cublas(cublasIsamax_v2(handle, n, dX, inc, &index), "cublasIsamax_v2 inc<=0");
                if (index != 0) {
                    std::fprintf(stderr, "Test6 failed: cublasIsamax_v2 incx=%d gave %d\n", inc, index);
                    return 1;
                }
                index = -7;
                check_cublas(cublasIsamin_v2(handle, n, dX, inc, &index), "cublasIsamin_v2 inc<=0");
                if (index != 0) {
                    std::fprintf(stderr, "Test6 failed: cublasIsamin_v2 incx=%d gave %d\n", inc, index);
                    return 1;
                }
                check_cublas(cublasSasum_v2(handle, n, dX, inc, &value), "cublasSasum_v2 inc<=0");
                if (value != 0.0f) {
                    std::fprintf(stderr, "Test6 failed: cublasSasum_v2 incx=%d gave %f\n", inc, value);
                    return 1;
                }
                value = -7.0f;
                check_cublas(cublasSnrm2_v2(handle, n, dX, inc, &value), "cublasSnrm2_v2 inc<=0");
                if (value != 0.0f) {
                    std::fprintf(stderr, "Test6 failed: cublasSnrm2_v2 incx=%d gave %f\n", inc, value);
                    return 1;
                }
            }
            int index = -7;
            float value = -7.0f;
            check_cublas(cublasIsamax_v2(handle, 0, dX, 1, &index), "cublasIsamax_v2 n=0");
            check_cublas(cublasSasum_v2(handle, 0, dX, 1, &value), "cublasSasum_v2 n=0");
            if (index != 0 || value != 0.0f) {
                std::fprintf(stderr, "Test6 failed: n=0 reductions gave index=%d asum=%f\n", index, value);
                return 1;
            }
            value = -7.0f;
            check_cublas(cublasSdot_v2(handle, 0, dX, 1, dY, 1, &value), "cublasSdot_v2 n=0");
            if (value != 0.0f) {
                std::fprintf(stderr, "Test6 failed: cublasSdot_v2 n=0 gave %f\n", value);
                return 1;
            }
            const float one = 1.0f;
            check_cublas(cublasSaxpy_v2(handle, 0, &one, dX, 1, dY, 1), "cublasSaxpy_v2 n=0");
            check_cublas(cublasScopy_v2(handle, 0, dX, 1, dY, 1), "cublasScopy_v2 n=0");
            check_cublas(cublasSscal_v2(handle, 0, &one, dX, 1), "cublasSscal_v2 n=0");
        }

        // Zero and negative increments, as cuBLAS answers them on a real
        // GPU: all return success; an increment of 0 reuses one element in
        // order, and scal with incx <= 0 leaves x untouched.
        {
            struct IncCase {
                int incx, incy;
                float axpy[8];
                float copy[8];
            };
            const IncCase cases[] = {
                {0, 1, {12, 22, 32, 42, 50, 60, 70, 80}, {1, 1, 1, 1, 50, 60, 70, 80}},
                {1, 0, {30, 20, 30, 40, 50, 60, 70, 80}, {4, 20, 30, 40, 50, 60, 70, 80}},
                {0, 0, {18, 20, 30, 40, 50, 60, 70, 80}, {1, 20, 30, 40, 50, 60, 70, 80}},
                {-1, 1, {18, 26, 34, 42, 50, 60, 70, 80}, {4, 3, 2, 1, 50, 60, 70, 80}},
                {1, -1, {18, 26, 34, 42, 50, 60, 70, 80}, {4, 3, 2, 1, 50, 60, 70, 80}},
                {-1, -1, {12, 24, 36, 48, 50, 60, 70, 80}, {1, 2, 3, 4, 50, 60, 70, 80}},
                {2, -2, {24, 20, 40, 40, 56, 60, 72, 80}, {7, 20, 5, 40, 3, 60, 1, 80}},
            };
            const float x8[8] = {1, 2, 3, 4, 5, 6, 7, 8};
            const float y8[8] = {10, 20, 30, 40, 50, 60, 70, 80};
            const float two = 2.0f;
            float got[8];
            auto reset = [&]() {
                check_cuda(cudaMemcpy(dX, x8, sizeof(x8), cudaMemcpyHostToDevice), "H2D x8");
                check_cuda(cudaMemcpy(dY, y8, sizeof(y8), cudaMemcpyHostToDevice), "H2D y8");
            };
            auto matches = [&](float* device, const float* expected, const char* what, int incx, int incy) {
                check_cuda(cudaMemcpy(got, device, sizeof(got), cudaMemcpyDeviceToHost), "D2H inc case");
                for (int i = 0; i < 8; ++i) {
                    if (got[i] != expected[i]) {
                        std::fprintf(stderr, "Test6 failed: %s incx=%d incy=%d element %d got %f expected %f\n",
                                     what, incx, incy, i, got[i], expected[i]);
                        return false;
                    }
                }
                return true;
            };
            for (const IncCase& c : cases) {
                reset();
                check_cublas(cublasSaxpy_v2(handle, 4, &two, dX, c.incx, dY, c.incy), "cublasSaxpy_v2 inc case");
                if (!matches(dY, c.axpy, "cublasSaxpy_v2", c.incx, c.incy)) return 1;
                reset();
                check_cublas(cublasScopy_v2(handle, 4, dX, c.incx, dY, c.incy), "cublasScopy_v2 inc case");
                if (!matches(dY, c.copy, "cublasScopy_v2", c.incx, c.incy)) return 1;
            }
            const int scal_incs[] = {0, -1, -2};
            for (int inc : scal_incs) {
                reset();
                check_cublas(cublasSscal_v2(handle, 4, &two, dX, inc), "cublasSscal_v2 inc<=0");
                if (!matches(dX, x8, "cublasSscal_v2", inc, 0)) return 1;
            }
            reset();
            const float scaled_inc2[8] = {2, 2, 6, 4, 10, 6, 14, 8};
            check_cublas(cublasSscal_v2(handle, 4, &two, dX, 2), "cublasSscal_v2 inc=2");
            if (!matches(dX, scaled_inc2, "cublasSscal_v2", 2, 0)) return 1;
        }

        // cublasSetWorkspace accepts any pointer, size and alignment.
        {
            char* base = reinterpret_cast<char*>(dX);
            const size_t offsets[] = {0, 1, 4, 255, 256};
            for (size_t offset : offsets) {
                check_cublas(cublasSetWorkspace_v2(handle, base + offset, 16), "cublasSetWorkspace_v2 offset");
            }
            check_cublas(cublasSetWorkspace_v2(handle, nullptr, 0), "cublasSetWorkspace_v2 null");
            check_cublas(cublasSetWorkspace_v2(handle, nullptr, 1024), "cublasSetWorkspace_v2 null size");
            if (reinterpret_cast<uintptr_t>(dX) % 256 != 0 || reinterpret_cast<uintptr_t>(dY) % 256 != 0) {
                std::fprintf(stderr, "Test6 failed: cudaMalloc pointers are not 256-byte aligned\n");
                return 1;
            }
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dX), "cudaFree X");
        check_cuda(cudaFree(dY), "cudaFree Y");
        std::printf("Test6 OK: BLAS1 ops (axpy/dot/nrm2/asum/isamax)\n");
    }

    // -------------------------
    // Test 7: cuBLAS BLAS1/2 numeric paths (scal, gemv, ger)
    // -------------------------
    {
        const int m = 3;
        const int n = 2;
        const int lda = 4;
        const float alpha = 1.25f;
        const float beta = -0.5f;
        std::vector<float> hA(static_cast<size_t>(lda) * n, 0.0f);
        std::vector<float> hx(static_cast<size_t>(n));
        std::vector<float> hy(static_cast<size_t>(m));
        for (auto& value : hA) value = rand_f32(rng);
        for (auto& value : hx) value = rand_f32(rng);
        for (auto& value : hy) value = rand_f32(rng);

        float* dA = nullptr;
        float* dX = nullptr;
        float* dY = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)), "cudaMalloc A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dX), hx.size() * sizeof(float)), "cudaMalloc X");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dY), hy.size() * sizeof(float)), "cudaMalloc Y");
        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D A");
        check_cuda(cudaMemcpy(dX, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D X");
        check_cuda(cudaMemcpy(dY, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D Y");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        std::vector<float> expected_y = hy;
        for (int row = 0; row < m; ++row) {
            double acc = 0.0;
            for (int col = 0; col < n; ++col) {
                acc += static_cast<double>(hA[idx_col_major(row, col, lda)]) *
                       static_cast<double>(hx[static_cast<size_t>(col)]);
            }
            expected_y[static_cast<size_t>(row)] =
                static_cast<float>(alpha * acc + beta * hy[static_cast<size_t>(row)]);
        }
        check_cublas(
            cublasSgemv_v2(handle, CUBLAS_OP_N, m, n, &alpha, dA, lda, dX, 1, &beta, dY, 1),
            "cublasSgemv_v2"
        );
        std::vector<float> got_y(hy.size());
        check_cuda(cudaMemcpy(got_y.data(), dY, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H Y");
        if (!allclose(got_y, expected_y, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test7 failed: cublasSgemv_v2 mismatch\n");
            return 1;
        }

        // With beta == 0, y does not have to be a valid input, so a NaN in
        // y must not reach the result.
        {
            const float zero = 0.0f;
            std::vector<float> nan_y(hy.size(), std::numeric_limits<float>::quiet_NaN());
            check_cuda(cudaMemcpy(dY, nan_y.data(), nan_y.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D NaN Y");
            check_cublas(
                cublasSgemv_v2(handle, CUBLAS_OP_N, m, n, &alpha, dA, lda, dX, 1, &zero, dY, 1),
                "cublasSgemv_v2 beta=0"
            );
            std::vector<float> expected_zero_beta(hy.size());
            for (int row = 0; row < m; ++row) {
                double acc = 0.0;
                for (int col = 0; col < n; ++col) {
                    acc += static_cast<double>(hA[idx_col_major(row, col, lda)]) *
                           static_cast<double>(hx[static_cast<size_t>(col)]);
                }
                expected_zero_beta[static_cast<size_t>(row)] = static_cast<float>(alpha * acc);
            }
            check_cuda(cudaMemcpy(got_y.data(), dY, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H beta=0 Y");
            if (!allclose(got_y, expected_zero_beta, 1e-5f, 1e-5f)) {
                std::fprintf(stderr, "Test7 failed: cublasSgemv_v2 beta=0 read y\n");
                return 1;
            }
            check_cuda(cudaMemcpy(dY, expected_y.data(), expected_y.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D restore Y");
        }

        const float scale = -2.0f;
        check_cublas(cublasSscal_v2(handle, m, &scale, dY, 1), "cublasSscal_v2");
        for (float& value : expected_y) value *= scale;
        check_cuda(cudaMemcpy(got_y.data(), dY, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H scaled Y");
        if (!allclose(got_y, expected_y, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test7 failed: cublasSscal_v2 mismatch\n");
            return 1;
        }

        // beta=0 overwrites the output without reading its previous contents.
        const float zero = 0.0f;
        std::fill(hy.begin(), hy.end(), std::numeric_limits<float>::quiet_NaN());
        check_cuda(cudaMemcpy(dY, hy.data(), hy.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D uninitialized Y");
        check_cublas(
            cublasSgemv_v2(handle, CUBLAS_OP_N, m, n, &alpha, dA, lda, dX, 1, &zero, dY, 1),
            "cublasSgemv_v2 beta=0"
        );
        for (int row = 0; row < m; ++row) {
            double acc = 0.0;
            for (int col = 0; col < n; ++col) {
                acc += static_cast<double>(hA[idx_col_major(row, col, lda)]) * hx[col];
            }
            expected_y[row] = static_cast<float>(alpha * acc);
        }
        check_cuda(cudaMemcpy(got_y.data(), dY, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H overwritten Y");
        if (!allclose(got_y, expected_y, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test7 failed: cublasSgemv_v2 beta=0 mismatch\n");
            return 1;
        }

        std::vector<float> hGerX = {1.0f, -2.0f, 0.5f};
        std::vector<float> hGerY = {3.0f, -1.0f};
        check_cuda(cudaFree(dX), "cudaFree X");
        check_cuda(cudaFree(dY), "cudaFree Y");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dX), hGerX.size() * sizeof(float)), "cudaMalloc ger X");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dY), hGerY.size() * sizeof(float)), "cudaMalloc ger Y");
        check_cuda(cudaMemcpy(dX, hGerX.data(), hGerX.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ger X");
        check_cuda(cudaMemcpy(dY, hGerY.data(), hGerY.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ger Y");
        const float ger_alpha = 0.5f;
        std::vector<float> expected_a = hA;
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < m; ++row) {
                expected_a[idx_col_major(row, col, lda)] +=
                    ger_alpha * hGerX[static_cast<size_t>(row)] *
                    hGerY[static_cast<size_t>(col)];
            }
        }
        check_cublas(
            cublasSger_v2(handle, m, n, &ger_alpha, dX, 1, dY, 1, dA, lda),
            "cublasSger_v2"
        );
        std::vector<float> got_a(hA.size());
        check_cuda(cudaMemcpy(got_a.data(), dA, got_a.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ger A");
        if (!allclose(got_a, expected_a, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test7 failed: cublasSger_v2 mismatch\n");
            return 1;
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dA), "cudaFree A");
        check_cuda(cudaFree(dX), "cudaFree X");
        check_cuda(cudaFree(dY), "cudaFree Y");
        std::printf("Test7 OK: BLAS1/2 ops (scal/gemv/ger)\n");
    }

    // -------------------------
    // Test 8: cublasHgemm exact half path
    // -------------------------
    {
        const int m = 2;
        const int n = 2;
        const int k = 2;
        std::vector<__half> hA(4);
        std::vector<__half> hB(4);
        std::vector<__half> hC(4);
        hA[0].x = 0x3C00; // 1
        hA[1].x = 0x0200; // positive subnormal
        hA[2].x = 0x8001; // negative subnormal
        hA[3].x = 0x4400; // 4
        hB[0].x = 0x3C00; // identity
        hB[1].x = 0x0000;
        hB[2].x = 0x0000;
        hB[3].x = 0x3C00;
        for (auto& value : hC) value.x = 0;
        __half alpha{};
        __half beta{};
        alpha.x = 0x3C00;
        beta.x = 0;

        __half* dA = nullptr;
        __half* dB = nullptr;
        __half* dC = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(__half)), "cudaMalloc half A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(__half)), "cudaMalloc half B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC), hC.size() * sizeof(__half)), "cudaMalloc half C");
        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice), "H2D half A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice), "H2D half B");
        check_cuda(cudaMemcpy(dC, hC.data(), hC.size() * sizeof(__half), cudaMemcpyHostToDevice), "H2D half C");

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        check_cublas(
            cublasHgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, dA, m, dB, k, &beta, dC, m),
            "cublasHgemm"
        );
        std::vector<__half> got(hC.size());
        check_cuda(cudaMemcpy(got.data(), dC, got.size() * sizeof(__half), cudaMemcpyDeviceToHost), "D2H half C");
        for (size_t index = 0; index < got.size(); ++index) {
            if (got[index].x != hA[index].x) {
                std::fprintf(
                    stderr,
                    "Test8 failed: cublasHgemm mismatch at %zu: got=0x%04x expected=0x%04x\n",
                    index,
                    static_cast<unsigned>(got[index].x),
                    static_cast<unsigned>(hA[index].x)
                );
                return 1;
            }
        }
        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dA), "cudaFree half A");
        check_cuda(cudaFree(dB), "cudaFree half B");
        check_cuda(cudaFree(dC), "cudaFree half C");
        std::printf("Test8 OK: cublasHgemm (FP16)\n");
    }

    // -------------------------
    // Test 9: version queries use the cublas_api.h encoding
    // -------------------------
    {
        // CUBLAS_VERSION is major * 10000 + minor * 100 + patch, and
        // cublasGetVersion works without a handle (cuBLAS docs 2.4.3).
        int version = 0;
        check_cublas(cublasGetVersion_v2(nullptr, &version), "cublasGetVersion_v2");
        int major = -1;
        int minor = -1;
        int patch = -1;
        check_cublas(cublasGetProperty(0, &major), "cublasGetProperty(MAJOR_VERSION)");
        check_cublas(cublasGetProperty(1, &minor), "cublasGetProperty(MINOR_VERSION)");
        check_cublas(cublasGetProperty(2, &patch), "cublasGetProperty(PATCH_LEVEL)");
        if (major != 12 || version != major * 10000 + minor * 100 + patch) {
            std::fprintf(stderr, "Test9 failed: version=%d major=%d minor=%d patch=%d\n", version, major, minor, patch);
            return 1;
        }
        int unused = 0;
        if (cublasGetProperty(3, &unused) != CUBLAS_STATUS_INVALID_VALUE) {
            std::fprintf(stderr, "Test9 failed: an invalid property type was accepted\n");
            return 1;
        }
        std::printf("Test9 OK: cublasGetVersion/cublasGetProperty\n");
    }

    // -------------------------
    // Test 10: cublasLtMatmulAlgoGetHeuristic fills the cublasLt.h layout
    // -------------------------
    {
        // cublas_api.h: the DFALT names alias the DEFAULT algorithms.
        static_assert(CUBLAS_GEMM_DFALT == -1 && CUBLAS_GEMM_DEFAULT == -1, "default GEMM algo");
        static_assert(CUBLAS_GEMM_DFALT_TENSOR_OP == 99 && CUBLAS_GEMM_DEFAULT_TENSOR_OP == 99,
                      "default tensor-op GEMM algo");
        // cublasLt.h: a 64-byte cublasLtMatmulAlgo_t comes first, then
        // workspaceSize, state, wavesCount and int reserved[4].
        static_assert(sizeof(cublasLtMatmulAlgo_t) == 64, "cublasLtMatmulAlgo_t size");
        static_assert(offsetof(cublasLtMatmulHeuristicResult_t, workspaceSize) == 64, "workspaceSize offset");
        static_assert(offsetof(cublasLtMatmulHeuristicResult_t, state) == 72, "state offset");
        static_assert(offsetof(cublasLtMatmulHeuristicResult_t, wavesCount) == 76, "wavesCount offset");
        static_assert(sizeof(cublasLtMatmulHeuristicResult_t) == 96, "heuristic result size");
        constexpr int32_t CUDA_R_32F = 0;

        cublasLtHandle_t lt = nullptr;
        check_cublas(cublasLtCreate(&lt), "cublasLtCreate");
        cublasLtMatmulDesc_t op = nullptr;
        check_cublas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");
        cublasLtMatrixLayout_t layout = nullptr;
        check_cublas(cublasLtMatrixLayoutCreate(&layout, CUDA_R_32F, 4, 4, 4), "cublasLtMatrixLayoutCreate");
        cublasLtMatmulPreference_t pref = nullptr;
        check_cublas(cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");

        cublasLtMatmulHeuristicResult_t results[2];
        std::memset(results, 0xff, sizeof(results));
        int returned = -1;
        check_cublas(cublasLtMatmulAlgoGetHeuristic(lt, op, layout, layout, layout, layout, pref, 2, results, &returned),
                     "cublasLtMatmulAlgoGetHeuristic");
        if (returned < 1 || results[0].state != CUBLAS_STATUS_SUCCESS || results[0].workspaceSize != 0) {
            std::fprintf(stderr, "Test10 failed: returned=%d state=%d workspaceSize=%zu\n",
                         returned, static_cast<int>(results[0].state), results[0].workspaceSize);
            return 1;
        }
        if (cublasLtMatmulAlgoGetHeuristic(lt, op, layout, layout, layout, layout, pref, 0, results, &returned) !=
            CUBLAS_STATUS_INVALID_VALUE) {
            std::fprintf(stderr, "Test10 failed: requestedAlgoCount=0 was accepted\n");
            return 1;
        }

        check_cublas(cublasLtMatmulPreferenceDestroy(pref), "cublasLtMatmulPreferenceDestroy");
        check_cublas(cublasLtMatrixLayoutDestroy(layout), "cublasLtMatrixLayoutDestroy");
        check_cublas(cublasLtMatmulDescDestroy(op), "cublasLtMatmulDescDestroy");
        check_cublas(cublasLtDestroy(lt), "cublasLtDestroy");
        std::printf("Test10 OK: cublasLtMatmulAlgoGetHeuristic layout\n");
    }

    // -------------------------
    // Test 11: batched GEMM argument checks
    // -------------------------
    {
        // The cuBLAS reference returns CUBLAS_STATUS_INVALID_VALUE for
        // m, n or k < 0, lda < max(1, m) (op N) or max(1, k) (op T/C),
        // ldb < max(1, k) (op N) or max(1, n) (op T/C), and ldc < max(1, m).
        const int m = 4;
        const int n = 3;
        const int k = 2;
        const int batchCount = 2;
        float* dBuf = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dBuf), 256 * sizeof(float)), "cudaMalloc batched");
        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");
        const float one = 1.0f;
        const float zero = 0.0f;
        const long long stride = 32;

        struct Case {
            cublasOperation_t transa;
            cublasOperation_t transb;
            int m, n, k, lda, ldb, ldc;
            const char* what;
        };
        const Case cases[] = {
            {CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, m - 1, k, m, "lda < m with op N"},
            {CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, k - 1, k, m, "lda < k with op T"},
            {CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, m, k - 1, m, "ldb < k with op N"},
            {CUBLAS_OP_N, CUBLAS_OP_T, m, n, k, m, n - 1, m, "ldb < n with op T"},
            {CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, m, k, m - 1, "ldc < m"},
            {CUBLAS_OP_N, CUBLAS_OP_N, m, n, -1, m, k, m, "k < 0"},
            {static_cast<cublasOperation_t>(7), CUBLAS_OP_N, m, n, k, m, k, m, "invalid transa"},
        };
        float* const Aarray[batchCount] = {dBuf, dBuf + stride};
        float* const Barray[batchCount] = {dBuf + 2 * stride, dBuf + 3 * stride};
        float* const Carray[batchCount] = {dBuf + 4 * stride, dBuf + 5 * stride};
        for (const Case& c : cases) {
            const cublasStatus_t strided = cublasSgemmStridedBatched(
                handle, c.transa, c.transb, c.m, c.n, c.k, &one, dBuf, c.lda, stride,
                dBuf + 2 * stride, c.ldb, stride, &zero, dBuf + 4 * stride, c.ldc, stride, batchCount);
            const cublasStatus_t batched = cublasSgemmBatched(
                handle, c.transa, c.transb, c.m, c.n, c.k, &one, Aarray, c.lda, Barray, c.ldb,
                &zero, Carray, c.ldc, batchCount);
            const cublasStatus_t strided_ex = cublasGemmStridedBatchedEx(
                handle, c.transa, c.transb, c.m, c.n, c.k, &one, dBuf, 0, c.lda, stride,
                dBuf + 2 * stride, 0, c.ldb, stride, &zero, dBuf + 4 * stride, 0, c.ldc, stride,
                batchCount, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (strided != CUBLAS_STATUS_INVALID_VALUE || batched != CUBLAS_STATUS_INVALID_VALUE ||
                strided_ex != CUBLAS_STATUS_INVALID_VALUE) {
                std::fprintf(stderr, "Test11 failed (%s): strided=%d batched=%d stridedEx=%d\n", c.what,
                             static_cast<int>(strided), static_cast<int>(batched), static_cast<int>(strided_ex));
                return 1;
            }
        }
        // op T only needs lda >= k, even when k < m.
        check_cublas(cublasSgemmStridedBatched(handle, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, dBuf, k, stride,
                                               dBuf + 2 * stride, k, stride, &zero, dBuf + 4 * stride, m, stride,
                                               batchCount),
                     "cublasSgemmStridedBatched op T lda=k");

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        check_cuda(cudaFree(dBuf), "cudaFree batched");
        std::printf("Test11 OK: batched GEMM argument checks\n");
    }

    // -------------------------
    // Test 12: cublasLtMatmul INT8 (CUDA_R_8I -> CUDA_R_32I / CUDA_R_32F / CUDA_R_8I)
    // -------------------------
    {
        static_assert(CUDA_R_8I == 3, "CUDA_R_8I ABI");
        static_assert(CUDA_R_32I == 10, "CUDA_R_32I ABI");
        static_assert(CUDA_R_8F_E4M3 == 28, "CUDA_R_8F_E4M3 ABI");
        static_assert(CUDA_R_8F_E5M2 == 29, "CUDA_R_8F_E5M2 ABI");

        const int m = 3;
        const int n = 2;
        const int k = 4;
        // Column-major A (3x4) and B (4x2)
        const std::vector<int8_t> hA = {
            1, -2, 3,
            4, 5, -6,
            -1, 2, 0,
            7, -3, 2
        };
        const std::vector<int8_t> hB = {
            2, -1, 3, 4,
            -5, 6, 1, -2
        };
        std::vector<int32_t> expected_i32(static_cast<size_t>(m) * n, 0);
        for (int col = 0; col < n; ++col) {
            for (int row = 0; row < m; ++row) {
                int32_t acc = 0;
                for (int p = 0; p < k; ++p) {
                    acc += static_cast<int32_t>(hA[idx_col_major(row, p, m)]) *
                           static_cast<int32_t>(hB[idx_col_major(p, col, k)]);
                }
                expected_i32[idx_col_major(row, col, m)] = acc;
            }
        }

        int8_t *dA = nullptr, *dB = nullptr, *dD8 = nullptr;
        int32_t *dD32 = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size()), "cudaMalloc int8 A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size()), "cudaMalloc int8 B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dD32), expected_i32.size() * sizeof(int32_t)), "cudaMalloc int32 D");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dD8), expected_i32.size()), "cudaMalloc int8 D");
        check_cuda(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice), "H2D int8 A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice), "H2D int8 B");

        cublasLtHandle_t lt = nullptr;
        check_cublas(cublasLtCreate(&lt), "cublasLtCreate");
        cublasLtMatmulDesc_t op_i32 = nullptr;
        check_cublas(cublasLtMatmulDescCreate(&op_i32, CUBLAS_COMPUTE_32I, CUDA_R_32I), "cublasLtMatmulDescCreate INT8->INT32");

        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, d32_desc = nullptr, d8_desc = nullptr;
        check_cublas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, m, k, m), "layout int8 A");
        check_cublas(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, k, n, k), "layout int8 B");
        check_cublas(cublasLtMatrixLayoutCreate(&d32_desc, CUDA_R_32I, m, n, m), "layout int32 D");
        check_cublas(cublasLtMatrixLayoutCreate(&d8_desc, CUDA_R_8I, m, n, m), "layout int8 D");

        const int32_t alpha_i32 = 1;
        const int32_t beta_i32 = 0;
        check_cublas(
            cublasLtMatmul(lt, op_i32, &alpha_i32, dA, a_desc, dB, b_desc, &beta_i32, nullptr, nullptr, dD32, d32_desc, nullptr, nullptr, 0, nullptr),
            "cublasLtMatmul INT8->INT32"
        );
        std::vector<int32_t> got_i32(expected_i32.size(), 0);
        check_cuda(cudaMemcpy(got_i32.data(), dD32, got_i32.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "D2H int32 D");
        for (size_t i = 0; i < got_i32.size(); ++i) {
            if (got_i32[i] != expected_i32[i]) {
                std::fprintf(stderr, "Test12 failed: INT8->INT32 mismatch at %zu: got=%d expected=%d\n",
                             i, got_i32[i], expected_i32[i]);
                return 1;
            }
        }

        // INT8 -> INT8 with float scaling & saturation clamp [-128, 127]
        cublasLtMatmulDesc_t op_f32 = nullptr;
        check_cublas(cublasLtMatmulDescCreate(&op_f32, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate INT8->INT8");
        const float alpha_f = 5.0f;
        const float beta_f = 0.0f;
        check_cublas(
            cublasLtMatmul(lt, op_f32, &alpha_f, dA, a_desc, dB, b_desc, &beta_f, nullptr, nullptr, dD8, d8_desc, nullptr, nullptr, 0, nullptr),
            "cublasLtMatmul INT8->INT8"
        );
        std::vector<int8_t> got_i8(expected_i32.size(), 0);
        check_cuda(cudaMemcpy(got_i8.data(), dD8, got_i8.size(), cudaMemcpyDeviceToHost), "D2H int8 D");
        for (size_t i = 0; i < got_i8.size(); ++i) {
            int32_t scaled = expected_i32[i] * 5;
            if (scaled > 127) scaled = 127;
            if (scaled < -128) scaled = -128;
            if (got_i8[i] != static_cast<int8_t>(scaled)) {
                std::fprintf(stderr, "Test12 failed: INT8->INT8 clamp mismatch at %zu: got=%d expected=%d\n",
                             i, static_cast<int>(got_i8[i]), scaled);
                return 1;
            }
        }

        check_cublas(cublasLtMatrixLayoutDestroy(a_desc), "destroy int8 A");
        check_cublas(cublasLtMatrixLayoutDestroy(b_desc), "destroy int8 B");
        check_cublas(cublasLtMatrixLayoutDestroy(d32_desc), "destroy int32 D");
        check_cublas(cublasLtMatrixLayoutDestroy(d8_desc), "destroy int8 D");
        check_cublas(cublasLtMatmulDescDestroy(op_i32), "destroy op_i32");
        check_cublas(cublasLtMatmulDescDestroy(op_f32), "destroy op_f32");
        check_cublas(cublasLtDestroy(lt), "cublasLtDestroy");
        check_cuda(cudaFree(dA), "cudaFree int8 A");
        check_cuda(cudaFree(dB), "cudaFree int8 B");
        check_cuda(cudaFree(dD32), "cudaFree int32 D");
        check_cuda(cudaFree(dD8), "cudaFree int8 D");
        std::printf("Test12 OK: cublasLtMatmul INT8\n");
    }

    // -------------------------
    // Test 13: cublasLtMatmul FP8 E4M3 / E5M2 with scale pointers & profile compat check
    // -------------------------
    {
        constexpr int32_t CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17;
        constexpr int32_t CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18;
        constexpr int32_t CUBLASLT_MATMUL_DESC_D_SCALE_POINTER = 20;
        constexpr int32_t CUBLASLT_MATMUL_DESC_AMAX_D_POINTER = 21;

        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        const char* strict_env = std::getenv("FAKEGPU_STRICT_COMPAT");
        const bool strict_compat = !(strict_env && std::strcmp(strict_env, "0") == 0);
        const bool device_supports_fp8 = (prop.major >= 9) || (prop.major == 8 && prop.minor >= 9);

        // Exact FP8 E4M3FN encodings:
        // 1.0 = (exp=7, mant=0) = 0x38; 1.5 = (exp=7, mant=4) = 0x3C;
        // 2.0 = (exp=8, mant=0) = 0x40; -0.5 = (sign=1, exp=6, mant=0) = 0xB0.
        // Exact FP8 E5M2 encodings:
        // 1.0 = (exp=15, mant=0) = 0x3C; 2.0 = (exp=16, mant=0) = 0x40;
        // -1.5 = (sign=1, exp=15, mant=2) = 0xBE; 0.5 = (exp=14, mant=0) = 0x38.
        const int m = 2;
        const int n = 2;
        const int k = 2;
        const std::vector<uint8_t> hA_e4m3 = {0x38, 0x3C, 0x40, 0xB0}; // col0=[1.0, 1.5], col1=[2.0, -0.5]
        const std::vector<uint8_t> hB_e4m3 = {0x40, 0x38, 0xB0, 0x3C}; // col0=[2.0, 1.0], col1=[-0.5, 1.5]
        const std::vector<uint8_t> hA_e5m2 = {0x3C, 0x40, 0xBE, 0x38}; // col0=[1.0, 2.0], col1=[-1.5, 0.5]

        const float a_scale = 2.0f;
        const float b_scale = 0.5f;
        const float d_scale = 0.25f;
        const float alpha = 1.0f;
        const float beta = 0.0f;

        uint8_t *dA_e4 = nullptr, *dB_e4 = nullptr, *dA_e5 = nullptr, *dD_e4 = nullptr;
        float *dD_f32 = nullptr, *dAScale = nullptr, *dBScale = nullptr, *dDScale = nullptr, *dAmaxD = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA_e4), hA_e4m3.size()), "cudaMalloc fp8 A_e4");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB_e4), hB_e4m3.size()), "cudaMalloc fp8 B_e4");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA_e5), hA_e5m2.size()), "cudaMalloc fp8 A_e5");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dD_e4), 4), "cudaMalloc fp8 D_e4");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dD_f32), 4 * sizeof(float)), "cudaMalloc fp8 D_f32");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dAScale), sizeof(float)), "cudaMalloc a_scale");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dBScale), sizeof(float)), "cudaMalloc b_scale");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dDScale), sizeof(float)), "cudaMalloc d_scale");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dAmaxD), sizeof(float)), "cudaMalloc amax_d");

        check_cuda(cudaMemcpy(dA_e4, hA_e4m3.data(), hA_e4m3.size(), cudaMemcpyHostToDevice), "H2D A_e4");
        check_cuda(cudaMemcpy(dB_e4, hB_e4m3.data(), hB_e4m3.size(), cudaMemcpyHostToDevice), "H2D B_e4");
        check_cuda(cudaMemcpy(dA_e5, hA_e5m2.data(), hA_e5m2.size(), cudaMemcpyHostToDevice), "H2D A_e5");
        check_cuda(cudaMemcpy(dAScale, &a_scale, sizeof(float), cudaMemcpyHostToDevice), "H2D a_scale");
        check_cuda(cudaMemcpy(dBScale, &b_scale, sizeof(float), cudaMemcpyHostToDevice), "H2D b_scale");
        check_cuda(cudaMemcpy(dDScale, &d_scale, sizeof(float), cudaMemcpyHostToDevice), "H2D d_scale");

        cublasLtHandle_t lt = nullptr;
        check_cublas(cublasLtCreate(&lt), "cublasLtCreate");
        cublasLtMatmulDesc_t op = nullptr;
        check_cublas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate FP8");

        const void* p_a_scale = dAScale;
        const void* p_b_scale = dBScale;
        const void* p_d_scale = dDScale;
        void* p_amax_d = dAmaxD;
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &p_a_scale, sizeof(p_a_scale)), "set A_SCALE");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &p_b_scale, sizeof(p_b_scale)), "set B_SCALE");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &p_d_scale, sizeof(p_d_scale)), "set D_SCALE");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER, &p_amax_d, sizeof(p_amax_d)), "set AMAX_D");

        // Verify GetAttribute round-trip for scale pointers.
        const void* got_ptr = nullptr;
        size_t written = 0;
        check_cublas(cublasLtMatmulDescGetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &got_ptr, sizeof(got_ptr), &written), "get A_SCALE");
        if (written != sizeof(got_ptr) || got_ptr != p_a_scale) {
            std::fprintf(stderr, "Test13 failed: A_SCALE_POINTER GetAttribute mismatch\n");
            return 1;
        }

        cublasLtMatrixLayout_t a_e4_desc = nullptr, b_e4_desc = nullptr, a_e5_desc = nullptr, d_e4_desc = nullptr, d_f32_desc = nullptr;
        check_cublas(cublasLtMatrixLayoutCreate(&a_e4_desc, CUDA_R_8F_E4M3, m, k, m), "layout A_e4");
        check_cublas(cublasLtMatrixLayoutCreate(&b_e4_desc, CUDA_R_8F_E4M3, k, n, k), "layout B_e4");
        check_cublas(cublasLtMatrixLayoutCreate(&a_e5_desc, CUDA_R_8F_E5M2, m, k, m), "layout A_e5");
        check_cublas(cublasLtMatrixLayoutCreate(&d_e4_desc, CUDA_R_8F_E4M3, m, n, m), "layout D_e4");
        check_cublas(cublasLtMatrixLayoutCreate(&d_f32_desc, CUDA_R_32F, m, n, m), "layout D_f32");

        const cublasStatus_t fp8_st = cublasLtMatmul(
            lt, op, &alpha, dA_e4, a_e4_desc, dB_e4, b_e4_desc, &beta, nullptr, nullptr, dD_e4, d_e4_desc, nullptr, nullptr, 0, nullptr);

        if (!device_supports_fp8 && strict_compat) {
            if (fp8_st != CUBLAS_STATUS_NOT_SUPPORTED) {
                std::fprintf(stderr, "Test13 failed: expected NOT_SUPPORTED for FP8 on sm_%d%d with strict_compat, got %d\n",
                             prop.major, prop.minor, static_cast<int>(fp8_st));
                return 1;
            }
            std::printf("Test13 OK: cublasLtMatmul FP8 profile compat check (sm_%d%d rejected FP8)\n", prop.major, prop.minor);
        } else {
            check_cublas(fp8_st, "cublasLtMatmul FP8 E4M3");
            // A_e4 = [[1, 2], [1.5, -0.5]], B_e4 = [[2, -0.5], [1, 1.5]]
            // A_e4 * B_e4 = [[4.0, 2.5], [2.5, -1.5]]
            // a_scale * b_scale = 2.0 * 0.5 = 1.0 => pre-d_scale = [[4.0, 2.5], [2.5, -1.5]], amax_d = 4.0
            // d_scale = 0.25 => stored D_e4 = [[1.0 (0x38), 0.625 (0x32)], [0.625 (0x32), -0.375 (0xAC)]]
            // Check: 0.625 = 1.25 * 2^-1 => exp=6, mant=2 => (6<<3)|2 = 0x32;
            //       -0.375 = -1.5 * 2^-2 => sign=1, exp=5, mant=4 => 0x80|(5<<3)|4 = 0xAC.
            std::vector<uint8_t> got_d_e4(4, 0);
            float got_amax_d = 0.0f;
            check_cuda(cudaMemcpy(got_d_e4.data(), dD_e4, got_d_e4.size(), cudaMemcpyDeviceToHost), "D2H D_e4");
            check_cuda(cudaMemcpy(&got_amax_d, dAmaxD, sizeof(float), cudaMemcpyDeviceToHost), "D2H amax_d");
            const std::vector<uint8_t> expected_d_e4 = {0x38, 0x32, 0x32, 0xAC};
            for (size_t i = 0; i < 4; ++i) {
                if (got_d_e4[i] != expected_d_e4[i]) {
                    std::fprintf(stderr, "Test13 failed: FP8 E4M3 D[%zu]=0x%02x expected=0x%02x\n",
                                 i, static_cast<unsigned>(got_d_e4[i]), static_cast<unsigned>(expected_d_e4[i]));
                    return 1;
                }
            }
            if (!allclose_scalar(got_amax_d, 4.0f, 1e-5f, 1e-5f, "FP8 AMAX_D")) {
                return 1;
            }

            // Now test E5M2 x E4M3 -> FP32 with A_SCALE=2.0, B_SCALE=0.5, D_SCALE=nullptr
            const void* null_ptr = nullptr;
            check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &null_ptr, sizeof(null_ptr)), "clear D_SCALE");
            check_cublas(
                cublasLtMatmul(lt, op, &alpha, dA_e5, a_e5_desc, dB_e4, b_e4_desc, &beta, nullptr, nullptr, dD_f32, d_f32_desc, nullptr, nullptr, 0, nullptr),
                "cublasLtMatmul FP8 E5M2xE4M3->FP32"
            );
            // A_e5 = [[1.0, -1.5], [2.0, 0.5]], B_e4 = [[2.0, -0.5], [1.0, 1.5]]
            // A_e5 * B_e4 = [[0.5, -2.75], [4.5, -0.25]] (col-major: 0.5, 4.5, -2.75, -0.25)
            std::vector<float> got_d_f32(4, 0.0f);
            check_cuda(cudaMemcpy(got_d_f32.data(), dD_f32, got_d_f32.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H D_f32");
            const std::vector<float> expected_d_f32 = {0.5f, 4.5f, -2.75f, -0.25f};
            if (!allclose(got_d_f32, expected_d_f32, 1e-5f, 1e-5f)) {
                std::fprintf(stderr, "Test13 failed: FP8 E5M2xE4M3->FP32 mismatch\n");
                return 1;
            }
            std::printf("Test13 OK: cublasLtMatmul FP8 E4M3/E5M2 with scale pointers\n");
        }

        check_cublas(cublasLtMatrixLayoutDestroy(a_e4_desc), "destroy A_e4");
        check_cublas(cublasLtMatrixLayoutDestroy(b_e4_desc), "destroy B_e4");
        check_cublas(cublasLtMatrixLayoutDestroy(a_e5_desc), "destroy A_e5");
        check_cublas(cublasLtMatrixLayoutDestroy(d_e4_desc), "destroy D_e4");
        check_cublas(cublasLtMatrixLayoutDestroy(d_f32_desc), "destroy D_f32");
        check_cublas(cublasLtMatmulDescDestroy(op), "destroy op FP8");
        check_cublas(cublasLtDestroy(lt), "cublasLtDestroy");
        check_cuda(cudaFree(dA_e4), "cudaFree A_e4");
        check_cuda(cudaFree(dB_e4), "cudaFree B_e4");
        check_cuda(cudaFree(dA_e5), "cudaFree A_e5");
        check_cuda(cudaFree(dD_e4), "cudaFree D_e4");
        check_cuda(cudaFree(dD_f32), "cudaFree D_f32");
        check_cuda(cudaFree(dAScale), "cudaFree a_scale");
        check_cuda(cudaFree(dBScale), "cudaFree b_scale");
        check_cuda(cudaFree(dDScale), "cudaFree d_scale");
        check_cuda(cudaFree(dAmaxD), "cudaFree amax_d");
    }

    // -------------------------
    // Test 14: cublasLtMatmul AUX epilogues (GELU_AUX_BIAS & RELU_AUX_BIAS)
    // -------------------------
    {
        constexpr int32_t CUBLASLT_MATRIX_LAYOUT_ORDER = 1;
        constexpr int32_t CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5;
        constexpr int32_t CUBLASLT_ORDER_ROW = 1;
        constexpr int32_t CUBLASLT_MATMUL_DESC_EPILOGUE = 7;
        constexpr int32_t CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8;
        constexpr int32_t CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 11;
        constexpr int32_t CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 12;
        constexpr int32_t CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE = 13;
        constexpr int32_t CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE = 22;
        constexpr uint32_t CUBLASLT_EPILOGUE_RELU_AUX_BIAS = 134; // 2 | 4 | 128
        constexpr uint32_t CUBLASLT_EPILOGUE_GELU_AUX_BIAS = 164; // 32 | 4 | 128

        const int m = 4;
        const int n = 3;
        const int k = 3;
        const int batchCount = 2;
        const int64_t aux_ld = 8; // padded row-major aux ld
        const int64_t aux_batch_stride = aux_ld * m;
        const float alpha = 1.0f;
        const float beta = 0.0f;

        std::vector<float> hA(static_cast<size_t>(batchCount) * m * k);
        std::vector<float> hB(static_cast<size_t>(batchCount) * k * n);
        std::vector<float> hBias(static_cast<size_t>(m));
        for (auto& v : hA) v = rand_f32(rng);
        for (auto& v : hB) v = rand_f32(rng);
        for (auto& v : hBias) v = rand_f32(rng);

        float *dA = nullptr, *dB = nullptr, *dD = nullptr, *dBias = nullptr, *dAux = nullptr;
        uint32_t *dReluBits = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA), hA.size() * sizeof(float)), "cudaMalloc aux A");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB), hB.size() * sizeof(float)), "cudaMalloc aux B");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dD), static_cast<size_t>(batchCount) * m * n * sizeof(float)), "cudaMalloc aux D");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dBias), hBias.size() * sizeof(float)), "cudaMalloc aux Bias");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dAux), static_cast<size_t>(batchCount * aux_batch_stride) * sizeof(float)), "cudaMalloc aux GELU");
        const int64_t relu_bit_ld = 128; // bits
        const int64_t relu_bit_stride = relu_bit_ld * m; // bits per batch
        const size_t relu_words = static_cast<size_t>((batchCount * relu_bit_stride + 31) / 32);
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&dReluBits), relu_words * sizeof(uint32_t)), "cudaMalloc aux ReLU");

        check_cuda(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D aux A");
        check_cuda(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D aux B");
        check_cuda(cudaMemcpy(dBias, hBias.data(), hBias.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D aux Bias");
        check_cuda(cudaMemset(dAux, 0, static_cast<size_t>(batchCount * aux_batch_stride) * sizeof(float)), "memset aux GELU");
        // Fill ReLU bitmask with 0xFF to confirm zero bits are explicitly cleared.
        check_cuda(cudaMemset(dReluBits, 0xFF, relu_words * sizeof(uint32_t)), "memset aux ReLU");

        cublasLtHandle_t lt = nullptr;
        check_cublas(cublasLtCreate(&lt), "cublasLtCreate");
        cublasLtMatmulDesc_t op = nullptr;
        check_cublas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate AUX");

        const void* bias_ptr = dBias;
        void* aux_ptr = dAux;
        const int32_t aux_dtype = CUDA_R_32F;
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &CUBLASLT_EPILOGUE_GELU_AUX_BIAS, sizeof(CUBLASLT_EPILOGUE_GELU_AUX_BIAS)), "set GELU_AUX_BIAS");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_ptr, sizeof(bias_ptr)), "set bias");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &aux_ptr, sizeof(aux_ptr)), "set aux ptr");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &aux_ld, sizeof(aux_ld)), "set aux ld");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE, &aux_batch_stride, sizeof(aux_batch_stride)), "set aux stride");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE, &aux_dtype, sizeof(aux_dtype)), "set aux dtype");

        int64_t got_aux_ld = 0;
        size_t written = 0;
        check_cublas(cublasLtMatmulDescGetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &got_aux_ld, sizeof(got_aux_ld), &written), "get aux ld");
        if (written != sizeof(got_aux_ld) || got_aux_ld != aux_ld) {
            std::fprintf(stderr, "Test14 failed: EPILOGUE_AUX_LD GetAttribute mismatch\n");
            return 1;
        }

        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, d_desc = nullptr;
        check_cublas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_32F, m, k, k), "layout aux A");
        check_cublas(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_32F, k, n, n), "layout aux B");
        check_cublas(cublasLtMatrixLayoutCreate(&d_desc, CUDA_R_32F, m, n, n), "layout aux D");
        for (auto layout : {a_desc, b_desc, d_desc}) {
            check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &CUBLASLT_ORDER_ROW, sizeof(CUBLASLT_ORDER_ROW)), "set row order");
            check_cublas(cublasLtMatrixLayoutSetAttribute(layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batchCount, sizeof(batchCount)), "set batch count");
        }

        check_cublas(
            cublasLtMatmul(lt, op, &alpha, dA, a_desc, dB, b_desc, &beta, nullptr, nullptr, dD, d_desc, nullptr, nullptr, 0, nullptr),
            "cublasLtMatmul GELU_AUX_BIAS"
        );

        std::vector<float> got_d(static_cast<size_t>(batchCount) * m * n);
        std::vector<float> got_aux(static_cast<size_t>(batchCount * aux_batch_stride));
        check_cuda(cudaMemcpy(got_d.data(), dD, got_d.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H GELU D");
        check_cuda(cudaMemcpy(got_aux.data(), dAux, got_aux.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H GELU Aux");

        auto ref_gelu = [](double x) {
            constexpr double kSqrtTwoOverPi = 0.7978845608028654;
            return 0.5 * x * (1.0 + std::tanh(kSqrtTwoOverPi * (x + 0.044715 * x * x * x)));
        };

        std::vector<float> expected_d(got_d.size(), 0.0f);
        std::vector<float> expected_aux(got_aux.size(), 0.0f);
        for (int b = 0; b < batchCount; ++b) {
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < n; ++c) {
                    double acc = 0.0;
                    for (int p = 0; p < k; ++p) {
                        acc += static_cast<double>(hA[static_cast<size_t>(b) * m * k + idx_row_major(r, p, k)]) *
                               static_cast<double>(hB[static_cast<size_t>(b) * k * n + idx_row_major(p, c, n)]);
                    }
                    const double pre = acc + static_cast<double>(hBias[static_cast<size_t>(r)]);
                    expected_aux[static_cast<size_t>(b * aux_batch_stride) + idx_row_major(r, c, static_cast<int>(aux_ld))] = static_cast<float>(pre);
                    expected_d[static_cast<size_t>(b) * m * n + idx_row_major(r, c, n)] = static_cast<float>(ref_gelu(pre));
                }
            }
        }
        if (!allclose(got_d, expected_d, 1e-5f, 1e-5f) || !allclose(got_aux, expected_aux, 1e-5f, 1e-5f)) {
            std::fprintf(stderr, "Test14 failed: GELU_AUX_BIAS mismatch\n");
            return 1;
        }

        // Now test RELU_AUX_BIAS bitmask on the same inputs
        void* relu_aux_ptr = dReluBits;
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &CUBLASLT_EPILOGUE_RELU_AUX_BIAS, sizeof(CUBLASLT_EPILOGUE_RELU_AUX_BIAS)), "set RELU_AUX_BIAS");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &relu_aux_ptr, sizeof(relu_aux_ptr)), "set relu aux ptr");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &relu_bit_ld, sizeof(relu_bit_ld)), "set relu aux ld");
        check_cublas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE, &relu_bit_stride, sizeof(relu_bit_stride)), "set relu aux stride");

        check_cublas(
            cublasLtMatmul(lt, op, &alpha, dA, a_desc, dB, b_desc, &beta, nullptr, nullptr, dD, d_desc, nullptr, nullptr, 0, nullptr),
            "cublasLtMatmul RELU_AUX_BIAS"
        );
        std::vector<float> got_relu_d(got_d.size());
        std::vector<uint32_t> got_relu_bits(relu_words, 0);
        check_cuda(cudaMemcpy(got_relu_d.data(), dD, got_relu_d.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ReLU D");
        check_cuda(cudaMemcpy(got_relu_bits.data(), dReluBits, got_relu_bits.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "D2H ReLU Bits");

        for (int b = 0; b < batchCount; ++b) {
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < n; ++c) {
                    const float pre = expected_aux[static_cast<size_t>(b * aux_batch_stride) + idx_row_major(r, c, static_cast<int>(aux_ld))];
                    const float exp_relu = pre > 0.0f ? pre : 0.0f;
                    const float actual_relu = got_relu_d[static_cast<size_t>(b) * m * n + idx_row_major(r, c, n)];
                    if (!allclose_scalar(actual_relu, exp_relu, 1e-5f, 1e-5f, "RELU_AUX_BIAS D")) {
                        return 1;
                    }
                    const uint64_t bit_idx = static_cast<uint64_t>(b * relu_bit_stride) + static_cast<uint64_t>(r) * static_cast<uint64_t>(relu_bit_ld) + static_cast<uint64_t>(c);
                    const uint32_t got_bit = (got_relu_bits[static_cast<size_t>(bit_idx >> 5)] >> (bit_idx & 31u)) & 1u;
                    const uint32_t exp_bit = (pre > 0.0f) ? 1u : 0u;
                    if (got_bit != exp_bit) {
                        std::fprintf(stderr, "Test14 failed: RELU_AUX_BIAS bit mismatch at (b=%d,r=%d,c=%d): got=%u expected=%u (pre=%g)\n",
                                     b, r, c, got_bit, exp_bit, pre);
                        return 1;
                    }
                }
            }
        }

        check_cublas(cublasLtMatrixLayoutDestroy(a_desc), "destroy aux A");
        check_cublas(cublasLtMatrixLayoutDestroy(b_desc), "destroy aux B");
        check_cublas(cublasLtMatrixLayoutDestroy(d_desc), "destroy aux D");
        check_cublas(cublasLtMatmulDescDestroy(op), "destroy op AUX");
        check_cublas(cublasLtDestroy(lt), "cublasLtDestroy");
        check_cuda(cudaFree(dA), "cudaFree aux A");
        check_cuda(cudaFree(dB), "cudaFree aux B");
        check_cuda(cudaFree(dD), "cudaFree aux D");
        check_cuda(cudaFree(dBias), "cudaFree aux Bias");
        check_cuda(cudaFree(dAux), "cudaFree aux GELU");
        check_cuda(cudaFree(dReluBits), "cudaFree aux ReLU");
        std::printf("Test14 OK: cublasLtMatmul AUX epilogues (GELU_AUX_BIAS & RELU_AUX_BIAS)\n");
    }

    // -------------------------
    // Test 15: cublasGemmGroupedBatchedEx (MoE multi-group GEMM)
    // -------------------------
    {
        const int group_count = 3;
        const cublasOperation_t transa[group_count] = {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_N};
        const cublasOperation_t transb[group_count] = {CUBLAS_OP_N, CUBLAS_OP_N, CUBLAS_OP_T};
        const int m_arr[group_count] = {3, 4, 2};
        const int n_arr[group_count] = {2, 3, 5};
        const int k_arr[group_count] = {4, 2, 3};
        const int lda_arr[group_count] = {5, 3, 4}; // padded
        const int ldb_arr[group_count] = {6, 4, 7}; // padded
        const int ldc_arr[group_count] = {4, 6, 3}; // padded
        const float alpha_arr[group_count] = {1.0f, -0.5f, 1.5f};
        const float beta_arr[group_count] = {0.0f, 0.25f, -0.75f};
        const int group_size[group_count] = {2, 1, 3};
        const int total_batches = 6;

        std::vector<std::vector<float>> hA(total_batches), hB(total_batches), hC(total_batches), expected(total_batches);
        std::vector<float*> dA(total_batches), dB(total_batches), dC(total_batches);
        std::vector<const void*> Aarray(total_batches), Barray(total_batches);
        std::vector<void*> Carray(total_batches);

        int idx = 0;
        for (int g = 0; g < group_count; ++g) {
            const int a_cols = (transa[g] == CUBLAS_OP_N) ? k_arr[g] : m_arr[g];
            const int b_cols = (transb[g] == CUBLAS_OP_N) ? n_arr[g] : k_arr[g];
            for (int j = 0; j < group_size[g]; ++j, ++idx) {
                hA[idx].resize(static_cast<size_t>(lda_arr[g]) * a_cols);
                hB[idx].resize(static_cast<size_t>(ldb_arr[g]) * b_cols);
                hC[idx].resize(static_cast<size_t>(ldc_arr[g]) * n_arr[g]);
                for (auto& v : hA[idx]) v = rand_f32(rng);
                for (auto& v : hB[idx]) v = rand_f32(rng);
                for (auto& v : hC[idx]) v = rand_f32(rng);

                expected[idx] = hC[idx];
                gemm_ref_col_major(transa[g], transb[g], m_arr[g], n_arr[g], k_arr[g],
                                   alpha_arr[g], hA[idx].data(), lda_arr[g],
                                   hB[idx].data(), ldb_arr[g],
                                   beta_arr[g], hC[idx].data(), ldc_arr[g],
                                   expected[idx].data());

                check_cuda(cudaMalloc(reinterpret_cast<void**>(&dA[idx]), hA[idx].size() * sizeof(float)), "cudaMalloc grp A");
                check_cuda(cudaMalloc(reinterpret_cast<void**>(&dB[idx]), hB[idx].size() * sizeof(float)), "cudaMalloc grp B");
                check_cuda(cudaMalloc(reinterpret_cast<void**>(&dC[idx]), hC[idx].size() * sizeof(float)), "cudaMalloc grp C");
                check_cuda(cudaMemcpy(dA[idx], hA[idx].data(), hA[idx].size() * sizeof(float), cudaMemcpyHostToDevice), "H2D grp A");
                check_cuda(cudaMemcpy(dB[idx], hB[idx].data(), hB[idx].size() * sizeof(float), cudaMemcpyHostToDevice), "H2D grp B");
                check_cuda(cudaMemcpy(dC[idx], hC[idx].data(), hC[idx].size() * sizeof(float), cudaMemcpyHostToDevice), "H2D grp C");
                Aarray[idx] = dA[idx];
                Barray[idx] = dB[idx];
                Carray[idx] = dC[idx];
            }
        }

        cublasHandle_t handle = nullptr;
        check_cublas(cublasCreate_v2(&handle), "cublasCreate_v2");

        check_cublas(
            cublasGemmGroupedBatchedEx(
                handle, transa, transb, m_arr, n_arr, k_arr,
                alpha_arr, Aarray.data(), CUDA_R_32F, lda_arr,
                Barray.data(), CUDA_R_32F, ldb_arr,
                beta_arr, Carray.data(), CUDA_R_32F, ldc_arr,
                group_count, group_size, CUBLAS_COMPUTE_32F
            ),
            "cublasGemmGroupedBatchedEx"
        );

        for (int b = 0; b < total_batches; ++b) {
            std::vector<float> got(hC[b].size());
            check_cuda(cudaMemcpy(got.data(), dC[b], got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H grp C");
            if (!allclose(got, expected[b], 1e-5f, 1e-5f)) {
                std::fprintf(stderr, "Test15 failed: cublasGemmGroupedBatchedEx mismatch at batch=%d\n", b);
                return 1;
            }
        }

        // Edge cases: group_count=0 succeeds; group_count<0 fails with INVALID_VALUE.
        check_cublas(
            cublasGemmGroupedBatchedEx(
                handle, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, nullptr, CUDA_R_32F, nullptr,
                nullptr, CUDA_R_32F, nullptr,
                nullptr, nullptr, CUDA_R_32F, nullptr,
                0, nullptr, CUBLAS_COMPUTE_32F
            ),
            "cublasGemmGroupedBatchedEx group_count=0"
        );
        if (cublasGemmGroupedBatchedEx(
                handle, transa, transb, m_arr, n_arr, k_arr,
                alpha_arr, Aarray.data(), CUDA_R_32F, lda_arr,
                Barray.data(), CUDA_R_32F, ldb_arr,
                beta_arr, Carray.data(), CUDA_R_32F, ldc_arr,
                -1, group_size, CUBLAS_COMPUTE_32F) != CUBLAS_STATUS_INVALID_VALUE) {
            std::fprintf(stderr, "Test15 failed: group_count=-1 was accepted\n");
            return 1;
        }

        check_cublas(cublasDestroy_v2(handle), "cublasDestroy_v2");
        for (int b = 0; b < total_batches; ++b) {
            check_cuda(cudaFree(dA[b]), "cudaFree grp A");
            check_cuda(cudaFree(dB[b]), "cudaFree grp B");
            check_cuda(cudaFree(dC[b]), "cudaFree grp C");
        }
        std::printf("Test15 OK: cublasGemmGroupedBatchedEx\n");
    }

    std::printf("All FakeGPU CPU simulation tests passed.\n");
    return 0;
}
