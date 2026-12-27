#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <array>
#include <cfloat>
#include <limits>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipblas/hipblas.h>

#include <utils.hpp>
#include <backend/Backend.hpp>

static inline bf16 f2b(float x) { return __float2bfloat16(x); }
static inline float b2f(bf16 x) { return __bfloat162float(x); }

static void fill_uniform(std::vector<float> &v, unsigned seed, float lo = -1.f, float hi = 1.f)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto &x : v)
        x = dist(rng);
}

static void to_bf16(const std::vector<float> &f, std::vector<bf16> &b)
{
    b.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        b[i] = f2b(f[i]);
}

static double rel_l2(const std::vector<float> &a, const std::vector<float> &b)
{
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(a[i]) * double(a[i]) + 1e-30;
    }
    return std::sqrt(num / std::max(1.0, den));
}

static void ref_gemm_rowmajor_f32(
    const float *A, const float *B, float *C,
    int m, int n, int k, int batch,
    long long sA, long long sB, long long sC)
{
    for (int b = 0; b < batch; ++b)
    {
        const float *Ap = A + b * sA;
        const float *Bp = B + b * sB;
        float *Cp = C + b * sC;
        for (int i = 0; i < m; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                double acc = 0.0;
                for (int t = 0; t < k; ++t)
                    acc += double(Ap[i * k + t]) * double(Bp[t * n + j]);
                Cp[i * n + j] = float(acc);
            }
        }
    }
}

int main(int argc, char **argv)
{

    int batch_count = (argc > 1 ? std::atoi(argv[1]) : 64);
    int m = (argc > 2 ? std::atoi(argv[2]) : 32);
    int n = (argc > 3 ? std::atoi(argv[3]) : 64);
    int k = (argc > 4 ? std::atoi(argv[4]) : 128);

    printf("batch_count=%d, m=%d, n=%d, k=%d\n", batch_count, m, n, k);

    int device_count = 0;
    HIP_CALL(hipGetDeviceCount(&device_count));
    if (device_count < 2)
    {
        fprintf(stderr, "Need >= 2 GPUs for TP2 test.\n");
        return 1;
    }

    Backend be;

    int n_loc = n / 2;
    if (n_loc * 2 != n)
    {
        fprintf(stderr, "n must be even so that n_loc=n/2 is integer.\n");
        return 1;
    }

    int k_loc = k / 2;
    if (k_loc * 2 != k)
    {
        fprintf(stderr, "k must be even so that k_loc=k/2 is integer.\n");
        return 1;
    }

    unsigned seed = 1234;

    size_t A_elems = size_t(batch_count) * m * k;
    size_t B0_elems = size_t(batch_count) * k * n_loc;
    size_t B1_elems = B0_elems;
    size_t C0_elems = size_t(batch_count) * m * n_loc;
    size_t C1_elems = C0_elems;

    std::vector<float> Ah_f(A_elems), B0_f(B0_elems), B1_f(B1_elems);
    fill_uniform(Ah_f, seed + 1);
    fill_uniform(B0_f, seed + 2);
    fill_uniform(B1_f, seed + 3);

    std::vector<bf16> Ah_b, B0_b, B1_b;
    to_bf16(Ah_f, Ah_b);
    to_bf16(B0_f, B0_b);
    to_bf16(B1_f, B1_b);

    size_t A0r_e = size_t(batch_count) * m * k_loc;
    size_t A1r_e = A0r_e;
    size_t Br_e = size_t(batch_count) * k_loc * n;
    size_t Cr_e = size_t(batch_count) * m * n;

    std::vector<float> A0r_f(A0r_e), A1r_f(A1r_e), Br0_f(Br_e), Br1_f(Br_e);
    fill_uniform(A0r_f, seed + 10);
    fill_uniform(A1r_f, seed + 11);
    fill_uniform(Br0_f, seed + 12);
    fill_uniform(Br1_f, seed + 13);

    std::vector<bf16> A0r_b, A1r_b, Br0_b, Br1_b;
    to_bf16(A0r_f, A0r_b);
    to_bf16(A1r_f, A1r_b);
    to_bf16(Br0_f, Br0_b);
    to_bf16(Br1_f, Br1_b);

    bf16 *A_dev[2] = {nullptr, nullptr};
    bf16 *B_dev_col[2] = {nullptr, nullptr};
    bf16 *C_dev_col[2] = {nullptr, nullptr};

    bf16 *A_dev_row[2] = {nullptr, nullptr};
    bf16 *B_dev_row[2] = {nullptr, nullptr};
    bf16 *C_dev_row[2] = {nullptr, nullptr};
    float *C_dev_row_fp32[2] = {nullptr, nullptr};

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));

        HIP_CALL(hipMalloc(&A_dev[d], Ah_b.size() * sizeof(bf16)));
        HIP_CALL(hipMalloc(&B_dev_col[d], (d == 0 ? B0_b.size() : B1_b.size()) * sizeof(bf16)));
        HIP_CALL(hipMalloc(&C_dev_col[d], C0_elems * sizeof(bf16)));
        HIP_CALL(hipMemcpy(A_dev[d], Ah_b.data(), Ah_b.size() * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(B_dev_col[d],
                           d == 0 ? B0_b.data() : B1_b.data(),
                           (d == 0 ? B0_b.size() : B1_b.size()) * sizeof(bf16),
                           hipMemcpyHostToDevice));
        HIP_CALL(hipMemset(C_dev_col[d], 0, C0_elems * sizeof(bf16)));

        HIP_CALL(hipMalloc(&A_dev_row[d], (d == 0 ? A0r_b.size() : A1r_b.size()) * sizeof(bf16)));
        HIP_CALL(hipMalloc(&B_dev_row[d], (d == 0 ? Br0_b.size() : Br1_b.size()) * sizeof(bf16)));
        HIP_CALL(hipMalloc(&C_dev_row[d], Cr_e * sizeof(bf16)));
        HIP_CALL(hipMalloc(&C_dev_row_fp32[d], Cr_e * sizeof(float)));

        HIP_CALL(hipMemcpy(A_dev_row[d],
                           d == 0 ? A0r_b.data() : A1r_b.data(),
                           (d == 0 ? A0r_b.size() : A1r_b.size()) * sizeof(bf16),
                           hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(B_dev_row[d],
                           d == 0 ? Br0_b.data() : Br1_b.data(),
                           (d == 0 ? Br0_b.size() : Br1_b.size()) * sizeof(bf16),
                           hipMemcpyHostToDevice));
        HIP_CALL(hipMemset(C_dev_row[d], 0, Cr_e * sizeof(bf16)));
        HIP_CALL(hipMemset(C_dev_row_fp32[d], 0, Cr_e * sizeof(float)));
    }

    hipEvent_t start_col[2], stop_col[2];
    hipEvent_t start_row[2], stop_row[2];
    hipEvent_t start_rowfp32C[2], stop_rowfp32C[2];
    hipEvent_t start_rowfp32B[2], stop_rowfp32B[2];

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventCreate(&start_col[d]));
        HIP_CALL(hipEventCreate(&stop_col[d]));
        HIP_CALL(hipEventCreate(&start_row[d]));
        HIP_CALL(hipEventCreate(&stop_row[d]));
        HIP_CALL(hipEventCreate(&start_rowfp32C[d]));
        HIP_CALL(hipEventCreate(&stop_rowfp32C[d]));
        HIP_CALL(hipEventCreate(&start_rowfp32B[d]));
        HIP_CALL(hipEventCreate(&stop_rowfp32B[d]));
    }

    {
        std::array<bf16 *, 2> C_local = {C_dev_col[0], C_dev_col[1]};
        std::array<const bf16 *, 2> X_full = {A_dev[0], A_dev[1]};
        std::array<const bf16 *, 2> B_local = {B_dev_col[0], B_dev_col[1]};
        std::array<hipStream_t, 2> streams = {be.compute_stream(0), be.compute_stream(1)};

        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipEventRecord(start_col[d], be.compute_stream(d)));
        }

        be.matmul_col_tp2_batch(C_local, X_full, B_local,
                                m, n_loc, k,
                                batch_count,
                                (long long)m * k,
                                (long long)k * n_loc,
                                (long long)m * n_loc,
                                streams);

        float ms_col[2] = {0, 0};
        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipEventRecord(stop_col[d], be.compute_stream(d)));
            HIP_CALL(hipEventSynchronize(stop_col[d]));
            HIP_CALL(hipEventElapsedTime(&ms_col[d], start_col[d], stop_col[d]));
        }
        printf("[matmul_col_tp2_batch] dev0=%.3f ms, dev1=%.3f ms, max=%.3f ms\n",
               ms_col[0], ms_col[1], std::max(ms_col[0], ms_col[1]));
    }

    {
        std::array<bf16 *, 2> C_partial = {C_dev_row[0], C_dev_row[1]};
        std::array<const bf16 *, 2> A_local = {A_dev_row[0], A_dev_row[1]};
        std::array<const bf16 *, 2> B_local = {B_dev_row[0], B_dev_row[1]};
        std::array<hipStream_t, 2> streams = {be.compute_stream(0), be.compute_stream(1)};

        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipMemset(C_dev_row[d], 0, Cr_e * sizeof(bf16)));
            HIP_CALL(hipEventRecord(start_row[d], be.compute_stream(d)));
        }

        be.matmul_row_tp2_batch(C_partial, A_local, B_local,
                                m, n, k_loc,
                                batch_count,
                                (long long)m * k_loc,
                                (long long)k_loc * n,
                                (long long)m * n,
                                streams);

        float ms_row[2] = {0, 0};
        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipEventRecord(stop_row[d], be.compute_stream(d)));
            HIP_CALL(hipEventSynchronize(stop_row[d]));
            HIP_CALL(hipEventElapsedTime(&ms_row[d], start_row[d], stop_row[d]));
        }
        printf("[matmul_row_tp2_batch bf16->bf16] dev0=%.3f ms, dev1=%.3f ms, max=%.3f ms\n",
               ms_row[0], ms_row[1], std::max(ms_row[0], ms_row[1]));
    }

    {
        std::array<float *, 2> C_partial = {C_dev_row_fp32[0], C_dev_row_fp32[1]};
        std::array<const bf16 *, 2> A_local = {A_dev_row[0], A_dev_row[1]};
        std::array<const bf16 *, 2> B_local = {B_dev_row[0], B_dev_row[1]};
        std::array<hipStream_t, 2> streams = {be.compute_stream(0), be.compute_stream(1)};

        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipMemset(C_dev_row_fp32[d], 0, Cr_e * sizeof(float)));
            HIP_CALL(hipEventRecord(start_rowfp32C[d], be.compute_stream(d)));
        }

        be.matmul_row_tp2_batch_fp32C(C_partial, A_local, B_local,
                                      m, n, k_loc,
                                      batch_count,
                                      (long long)m * k_loc,
                                      (long long)k_loc * n,
                                      (long long)m * n,
                                      streams);

        float ms_rowfp32C[2] = {0, 0};
        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipEventRecord(stop_rowfp32C[d], be.compute_stream(d)));
            HIP_CALL(hipEventSynchronize(stop_rowfp32C[d]));
            HIP_CALL(hipEventElapsedTime(&ms_rowfp32C[d], start_rowfp32C[d], stop_rowfp32C[d]));
        }
        printf("[matmul_row_tp2_batch bf16->fp32] dev0=%.3f ms, dev1=%.3f ms, max=%.3f ms\n",
               ms_rowfp32C[0], ms_rowfp32C[1], std::max(ms_rowfp32C[0], ms_rowfp32C[1]));
    }

    std::vector<bf16> C0_h(C0_elems), C1_h(C1_elems);
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipDeviceSynchronize());
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipDeviceSynchronize());
    HIP_CALL(hipMemcpy(C0_h.data(), C_dev_col[0], C0_elems * sizeof(bf16), hipMemcpyDeviceToHost));
    HIP_CALL(hipMemcpy(C1_h.data(), C_dev_col[1], C1_elems * sizeof(bf16), hipMemcpyDeviceToHost));

    std::vector<float> C_col_tp_ref(size_t(batch_count) * m * n, 0.f);
    std::vector<float> C_col_tp_got(size_t(batch_count) * m * n, 0.f);

    std::vector<float> B_full(size_t(batch_count) * k * n, 0.f);
    for (int b = 0; b < batch_count; ++b)
    {
        const float *B0p = B0_f.data() + size_t(b) * k * n_loc;
        const float *B1p = B1_f.data() + size_t(b) * k * n_loc;
        float *Bfp = B_full.data() + size_t(b) * k * n;

        for (int row = 0; row < k; ++row)
        {
            std::copy(B0p + row * n_loc, B0p + (row + 1) * n_loc, Bfp + row * n);
            std::copy(B1p + row * n_loc, B1p + (row + 1) * n_loc, Bfp + row * n + n_loc);
        }
    }
    ref_gemm_rowmajor_f32(Ah_f.data(), B_full.data(), C_col_tp_ref.data(),
                          m, n, k, batch_count,
                          (long long)m * k, (long long)k * n, (long long)m * n);

    for (int b = 0; b < batch_count; ++b)
    {
        const bf16 *C0p = C0_h.data() + size_t(b) * m * n_loc;
        const bf16 *C1p = C1_h.data() + size_t(b) * m * n_loc;
        float *Cf = C_col_tp_got.data() + size_t(b) * m * n;
        for (int row = 0; row < m; ++row)
        {
            for (int j = 0; j < n_loc; ++j)
                Cf[row * n + j] = b2f(C0p[row * n_loc + j]);
            for (int j = 0; j < n_loc; ++j)
                Cf[row * n + n_loc + j] = b2f(C1p[row * n_loc + j]);
        }
    }

    double r2 = rel_l2(C_col_tp_ref, C_col_tp_got);
    double max_abs = 0.0;
    for (size_t i = 0; i < C_col_tp_ref.size(); ++i)
        max_abs = std::max(max_abs, double(std::abs(C_col_tp_ref[i] - C_col_tp_got[i])));
    printf("[check col-tp] RelL2=%.3e, MaxAbs=%.3e\n", r2, max_abs);

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        hipEventDestroy(start_col[d]);
        hipEventDestroy(stop_col[d]);
        hipEventDestroy(start_row[d]);
        hipEventDestroy(stop_row[d]);
        hipEventDestroy(start_rowfp32C[d]);
        hipEventDestroy(stop_rowfp32C[d]);
        hipEventDestroy(start_rowfp32B[d]);
        hipEventDestroy(stop_rowfp32B[d]);

        hipFree(A_dev[d]);
        hipFree(B_dev_col[d]);
        hipFree(C_dev_col[d]);

        hipFree(A_dev_row[d]);
        hipFree(B_dev_row[d]);
        hipFree(C_dev_row[d]);
        hipFree(C_dev_row_fp32[d]);
    }

    return 0;
}