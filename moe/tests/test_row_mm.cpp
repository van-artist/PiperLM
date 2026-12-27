// test_gemm_row_major.cpp
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>

#define HIP_OK(x)                                               \
    do                                                          \
    {                                                           \
        auto _e = (x);                                          \
        if (_e != hipSuccess)                                   \
        {                                                       \
            fprintf(stderr, "HIP %s\n", hipGetErrorString(_e)); \
            std::exit(1);                                       \
        }                                                       \
    } while (0)
#define HBLAS_OK(x)                                       \
    do                                                    \
    {                                                     \
        auto _e = (x);                                    \
        if (_e != HIPBLAS_STATUS_SUCCESS)                 \
        {                                                 \
            fprintf(stderr, "hipBLAS err %d\n", (int)_e); \
            std::exit(1);                                 \
        }                                                 \
    } while (0)

static void gemm_row_major(hipblasHandle_t h,
                           hipblasOperation_t opA_row,
                           hipblasOperation_t opB_row,
                           int m, int n, int k,
                           const float *alpha,
                           const void *A_row, hipblasDatatype_t Atype, int lda_row,
                           const void *B_row, hipblasDatatype_t Btype, int ldb_row,
                           const float *beta,
                           void *C_row, hipblasDatatype_t Ctype, int ldc_row,
                           hipblasDatatype_t computeType,
                           hipblasGemmAlgo_t algo,
                           hipStream_t stream)
{
    HBLAS_OK(hipblasSetStream(h, stream));
    hipblasOperation_t opA_col = opB_row;
    hipblasOperation_t opB_col = opA_row;
    int m_col = n, n_col = m, k_col = k;
    int lda_col = ldb_row;
    int ldb_col = lda_row;
    int ldc_col = ldc_row;
    HBLAS_OK(hipblasGemmEx(h,
                           opA_col, opB_col,
                           m_col, n_col, k_col,
                           alpha,
                           B_row, Btype, lda_col,
                           A_row, Atype, ldb_col,
                           beta,
                           C_row, Ctype, ldc_col,
                           computeType, algo));
}

static void cpu_gemm_row_nn(int m, int n, int k,
                            const float *A, int lda,
                            const float *B, int ldb,
                            float *C, int ldc,
                            float alpha = 1.f, float beta = 0.f)
{
    for (int i = 0; i < m; i++)
    {
        for (int j = 0; j < n; j++)
        {
            double acc = 0.0;
            for (int t = 0; t < k; t++)
                acc += (double)A[i * lda + t] * (double)B[t * ldb + j];
            C[i * ldc + j] = alpha * (float)acc + beta * C[i * ldc + j];
        }
    }
}

static float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
    float m = 0.f;
    for (size_t i = 0; i < a.size(); ++i)
    {
        float d = std::fabs(a[i] - b[i]);
        if (d > m)
            m = d;
    }
    return m;
}

static void run_case(int m, int n, int k, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<float> A(m * k), B(k * n), C(m * n, 0.f), Cref(m * n, 0.f);
    for (auto &x : A)
        x = dist(rng);
    for (auto &x : B)
        x = dist(rng);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    HIP_OK(hipMalloc(&dA, sizeof(float) * A.size()));
    HIP_OK(hipMalloc(&dB, sizeof(float) * B.size()));
    HIP_OK(hipMalloc(&dC, sizeof(float) * C.size()));
    HIP_OK(hipMemcpy(dA, A.data(), sizeof(float) * A.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(dB, B.data(), sizeof(float) * B.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemset(dC, 0, sizeof(float) * C.size()));

    hipblasHandle_t h;
    HBLAS_OK(hipblasCreate(&h));
    hipStream_t s;
    HIP_OK(hipStreamCreate(&s));
    float alpha = 1.f, beta = 0.f;

    gemm_row_major(h, HIPBLAS_OP_N, HIPBLAS_OP_N,
                   m, n, k,
                   &alpha,
                   dA, HIPBLAS_R_32F, /*lda_row=*/k,
                   dB, HIPBLAS_R_32F, /*ldb_row=*/n,
                   &beta,
                   dC, HIPBLAS_R_32F, /*ldc_row=*/n,
                   HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT, s);

    HIP_OK(hipStreamSynchronize(s));
    HIP_OK(hipMemcpy(C.data(), dC, sizeof(float) * C.size(), hipMemcpyDeviceToHost));

    cpu_gemm_row_nn(m, n, k, A.data(), k, B.data(), n, Cref.data(), n);

    float err = max_abs_diff(C, Cref);
    printf("m=%d n=%d k=%d  max_abs_err=%.6g\n", m, n, k, err);

    HIP_OK(hipStreamDestroy(s));
    HBLAS_OK(hipblasDestroy(h));
    HIP_OK(hipFree(dA));
    HIP_OK(hipFree(dB));
    HIP_OK(hipFree(dC));
}

int main()
{
    run_case(3, 5, 4, 123);
    run_case(16, 8, 32, 456);
    run_case(7, 11, 9, 789);
    run_case(64, 64, 64, 42);
    return 0;
}