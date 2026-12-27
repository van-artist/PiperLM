#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>
#include <random>
#include <chrono>
#include <cmath>
#include <cstring>

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>

#include <backend/Backend.hpp>
#include <utils.hpp>

using bf16 = __hip_bfloat16;

static inline bf16 f2b(float x) { return __float2bfloat16(x); }
static inline float b2f(bf16 x) { return __bfloat162float(x); }

struct Args
{
    int m = 2048, n = 2048, k = 2048;
    int batch = 8;
    int iters = 1;
    unsigned seed = 123;
};
static int geti(const char *s) { return std::atoi(s); }
static Args parse(int argc, char **argv)
{
    Args a;
    for (int i = 1; i < argc; ++i)
    {
        std::string t = argv[i];
        if (t.rfind("--m=", 0) == 0)
            a.m = geti(t.c_str() + 4);
        else if (t.rfind("--n=", 0) == 0)
            a.n = geti(t.c_str() + 4);
        else if (t.rfind("--k=", 0) == 0)
            a.k = geti(t.c_str() + 4);
        else if (t.rfind("--iters=", 0) == 0)
            a.iters = geti(t.c_str() + 8);
        else if (t.rfind("--seed=", 0) == 0)
            a.seed = unsigned(geti(t.c_str() + 7));
        else if (t.rfind("--batch=", 0) == 0)
            a.batch = geti(t.c_str() + 8);
    }
    return a;
}

static void rand_mat(std::vector<float> &h, unsigned seed, float scale = 1.f)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    for (auto &v : h)
        v = scale * U(rng);
}
static void to_bf16(const std::vector<float> &f, std::vector<bf16> &b)
{
    b.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        b[i] = f2b(f[i]);
}

struct Err
{
    double mae = 0, rmse = 0;
    float max_abs = 0, max_rel = 0;
    size_t bad = 0, total = 0;
};
static Err err_stats(const std::vector<float> &got, const std::vector<float> &ref)
{
    Err e;
    e.total = got.size();
    double mse = 0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        float g = got[i], r = ref[i];
        float ad = fabsf(g - r);
        float rd = (fabsf(r) > 0) ? ad / fabsf(r) : (ad > 0 ? 1.f : 0.f);
        e.mae += ad;
        mse += double(ad) * double(ad);
        if (ad > e.max_abs)
            e.max_abs = ad;
        if (rd > e.max_rel)
            e.max_rel = rd;
        if (ad > 0.02f && rd > 0.02f)
            ++e.bad;
    }
    e.mae /= double(e.total);
    e.rmse = std::sqrt(mse / double(e.total));
    return e;
}
static void print_err(const char *tag, const Err &e)
{
    std::printf("%s err: mae=%.4e rmse=%.4e max_abs=%.4e max_rel=%.4e bad(>2%%)=%zu/%zu\n",
                tag, e.mae, e.rmse, e.max_abs, e.max_rel, e.bad, e.total);
}

int main(int argc, char **argv)
{
    Args a = parse(argc, argv);

    int devs = 0;
    HIP_CALL(hipGetDeviceCount(&devs));
    if (devs < 2)
    {
        std::fprintf(stderr, "need >= 2 devices\n");
        return 1;
    }

    const int m = a.m, n = a.n, k = a.k, B = a.batch, iters = a.iters;
    if (n % 2)
    {
        std::fprintf(stderr, "n must be even for col_tp2\n");
        return 2;
    }
    if (m % 2)
    {
        std::fprintf(stderr, "m must be even for row_tp2 (row = split M)\n");
        return 3;
    }
    const int n_loc = n / 2; // for col-TP
    const int m_loc = m / 2; // for row-TP

    std::printf("TP batched GEMM vs single-GPU baseline  (B=%d, m=%d, n=%d, k=%d, iters=%d)\n\n",
                B, m, n, k, iters);

    Backend be;

    // ----- Host data -----
    std::vector<float> hA((size_t)B * m * k), hB((size_t)k * n);
    rand_mat(hA, a.seed + 1);
    rand_mat(hB, a.seed + 2);
    std::vector<bf16> bA, bB;
    to_bf16(hA, bA);
    to_bf16(hB, bB);

    // ===== Single-GPU baseline on dev0 =====
    HIP_CALL(hipSetDevice(0));
    bf16 *dA_sg = nullptr, *dB_sg = nullptr, *dC_sg = nullptr;
    const long long sA_sg = (long long)m * k;
    const long long sB_sg = (long long)k * n;
    const long long sC_sg = (long long)m * n;
    HIP_CALL(hipMalloc(&dA_sg, sizeof(bf16) * (size_t)B * sA_sg));
    HIP_CALL(hipMalloc(&dB_sg, sizeof(bf16) * sB_sg));
    HIP_CALL(hipMalloc(&dC_sg, sizeof(bf16) * (size_t)B * sC_sg));

    for (int b = 0; b < B; ++b)
    {
        HIP_CALL(hipMemcpy(dA_sg + (size_t)b * sA_sg, bA.data(),
                           sizeof(bf16) * (size_t)m * k, hipMemcpyHostToDevice));
    }
    HIP_CALL(hipMemcpy(dB_sg, bB.data(), sizeof(bf16) * (size_t)k * n, hipMemcpyHostToDevice));
    HIP_CALL(hipMemset(dC_sg, 0, sizeof(bf16) * (size_t)B * m * n));

    hipEvent_t sgs, sge;
    HIP_CALL(hipEventCreate(&sgs));
    HIP_CALL(hipEventCreate(&sge));
    HIP_CALL(hipEventRecord(sgs, be.compute_stream(0)));
    for (int it = 0; it < iters; ++it)
    {
        for (int b = 0; b < B; ++b)
        {
            be.matmul(
                dC_sg + (size_t)b * sC_sg,
                dA_sg + (size_t)b * sA_sg,
                dB_sg,
                m, n, k);
        }
    }
    HIP_CALL(hipEventRecord(sge, be.compute_stream(0)));
    HIP_CALL(hipEventSynchronize(sge));
    float ms_single = 0.f;
    HIP_CALL(hipEventElapsedTime(&ms_single, sgs, sge));
    double us_it_single = (ms_single * 1e3) / iters;

    // D2H single
    std::vector<bf16> hC_single_bf16((size_t)B * m * n);
    HIP_CALL(hipMemcpy(hC_single_bf16.data(), dC_sg,
                       hC_single_bf16.size() * sizeof(bf16), hipMemcpyDeviceToHost));
    std::vector<float> Csingle(hC_single_bf16.size());
    for (size_t i = 0; i < Csingle.size(); ++i)
        Csingle[i] = b2f(hC_single_bf16[i]);

    // ===== Build inputs for COL TP batched (split N) =====
    std::array<const bf16 *, 2> X_full{nullptr, nullptr};
    std::array<const bf16 *, 2> B_local_col{nullptr, nullptr};
    std::array<bf16 *, 2> C_local_col{nullptr, nullptr};
    const long long sA_col = (long long)m * k;
    const long long sB_col = (long long)k * n_loc;
    const long long sC_col = (long long)m * n_loc;

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        bf16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
        HIP_CALL(hipMalloc(&dA, sizeof(bf16) * (size_t)B * sA_col));
        HIP_CALL(hipMalloc(&dB, sizeof(bf16) * (size_t)B * sB_col));
        HIP_CALL(hipMalloc(&dC, sizeof(bf16) * (size_t)B * sC_col));

        // A: 复制整块 A 到每个 batch
        for (int b = 0; b < B; ++b)
        {
            HIP_CALL(hipMemcpy(dA + (size_t)b * sA_col, bA.data(),
                               sizeof(bf16) * (size_t)m * k, hipMemcpyHostToDevice));
        }

        // B: 按列切一半
        std::vector<bf16> hB_loc((size_t)k * n_loc);
        for (int p = 0; p < k; ++p)
        {
            const bf16 *src = &bB[(size_t)p * n];
            bf16 *dst = &hB_loc[(size_t)p * n_loc];
            if (d == 0)
                std::memcpy(dst, src, sizeof(bf16) * n_loc);
            else
                std::memcpy(dst, src + n_loc, sizeof(bf16) * n_loc);
        }
        for (int b = 0; b < B; ++b)
        {
            HIP_CALL(hipMemcpy(dB + (size_t)b * sB_col, hB_loc.data(),
                               sizeof(bf16) * (size_t)k * n_loc, hipMemcpyHostToDevice));
            HIP_CALL(hipMemset(dC + (size_t)b * sC_col, 0,
                               sizeof(bf16) * (size_t)m * n_loc));
        }

        X_full[d] = dA;
        B_local_col[d] = dB;
        C_local_col[d] = dC;
    }

    // ===== Build inputs for ROW TP batched (split M) =====
    std::array<const bf16 *, 2> A_local_row{nullptr, nullptr}; // (B · m_loc · k)
    std::array<const bf16 *, 2> B_full_row{nullptr, nullptr};  // (B · k · n) — 每卡都放整 B
    std::array<bf16 *, 2> C_local_row{nullptr, nullptr};       // (B · m_loc · n)
    const long long sA_row = (long long)m_loc * k;
    const long long sB_row = (long long)k * n;
    const long long sC_row = (long long)m_loc * n;

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        bf16 *dA = nullptr, *dB = nullptr, *dC = nullptr;
        HIP_CALL(hipMalloc(&dA, sizeof(bf16) * (size_t)B * sA_row));
        HIP_CALL(hipMalloc(&dB, sizeof(bf16) * (size_t)B * sB_row));
        HIP_CALL(hipMalloc(&dC, sizeof(bf16) * (size_t)B * sC_row));

        // A：按 M 行切分（top/bottom），逐 batch 复制对应半块
        for (int b = 0; b < B; ++b)
        {
            const bf16 *src_block = bA.data() + (size_t)b * m * k + (d == 0 ? 0 : (size_t)m_loc * k);
            HIP_CALL(hipMemcpy(dA + (size_t)b * sA_row, src_block,
                               sizeof(bf16) * (size_t)m_loc * (size_t)k,
                               hipMemcpyHostToDevice));
        }
        // B：两卡都放完整 B（逐 batch 复制同一份）
        for (int b = 0; b < B; ++b)
        {
            HIP_CALL(hipMemcpy(dB + (size_t)b * sB_row, bB.data(),
                               sizeof(bf16) * (size_t)k * (size_t)n,
                               hipMemcpyHostToDevice));
            HIP_CALL(hipMemset(dC + (size_t)b * sC_row, 0,
                               sizeof(bf16) * (size_t)m_loc * (size_t)n));
        }

        A_local_row[d] = dA;
        B_full_row[d] = dB;
        C_local_row[d] = dC;
    }

    std::array<hipStream_t, 2> cstreams{be.compute_stream(0), be.compute_stream(1)};

    // ===== COL TP batched =====
    HIP_CALL(hipSetDevice(0));
    hipEvent_t cs, ce;
    HIP_CALL(hipEventCreate(&cs));
    HIP_CALL(hipEventCreate(&ce));
    HIP_CALL(hipEventRecord(cs, cstreams[0]));
    for (int it = 0; it < iters; ++it)
    {
        be.matmul_col_tp2_batch(
            C_local_col,
            X_full,
            B_local_col,
            m, n_loc, k,
            B,
            (hipblasStride)sA_col, (hipblasStride)sB_col, (hipblasStride)sC_col,
            cstreams);
    }
    HIP_CALL(hipEventRecord(ce, cstreams[0]));
    HIP_CALL(hipEventSynchronize(ce));
    float ms_col = 0.f;
    HIP_CALL(hipEventElapsedTime(&ms_col, cs, ce));
    double us_it_col = (ms_col * 1e3) / iters;

    // D2H (COL) + 列拼接
    std::vector<bf16> hC0_col((size_t)B * m * n_loc),
        hC1_col((size_t)B * m * n_loc);
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMemcpy(hC0_col.data(), C_local_col[0], hC0_col.size() * sizeof(bf16), hipMemcpyDeviceToHost));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMemcpy(hC1_col.data(), C_local_col[1], hC1_col.size() * sizeof(bf16), hipMemcpyDeviceToHost));
    std::vector<float> Cgot_col((size_t)B * m * n);
    for (int b = 0; b < B; ++b)
    {
        for (int i = 0; i < m; ++i)
        {
            // left half
            for (int j = 0; j < n_loc; ++j)
                Cgot_col[(size_t)b * m * n + (size_t)i * n + j] =
                    b2f(hC0_col[(size_t)b * m * n_loc + (size_t)i * n_loc + j]);
            // right half
            for (int j = 0; j < n_loc; ++j)
                Cgot_col[(size_t)b * m * n + (size_t)i * n + (n_loc + j)] =
                    b2f(hC1_col[(size_t)b * m * n_loc + (size_t)i * n_loc + j]);
        }
    }
    Err e_col = err_stats(Cgot_col, Csingle);

    // ===== ROW TP batched =====
    HIP_CALL(hipSetDevice(0));
    hipEvent_t rs, re;
    HIP_CALL(hipEventCreate(&rs));
    HIP_CALL(hipEventCreate(&re));
    HIP_CALL(hipEventRecord(rs, cstreams[0]));
    for (int it = 0; it < iters; ++it)
    {
        be.matmul_row_tp2_batch(
            C_local_row,
            A_local_row,
            B_full_row,
            m_loc, n, k,
            B,
            (hipblasStride)sA_row, (hipblasStride)sB_row, (hipblasStride)sC_row,
            cstreams);
    }
    HIP_CALL(hipEventRecord(re, cstreams[0]));
    HIP_CALL(hipEventSynchronize(re));
    float ms_row = 0.f;
    HIP_CALL(hipEventElapsedTime(&ms_row, rs, re));
    double us_it_row = (ms_row * 1e3) / iters;

    // D2H (ROW) + 行拼接
    std::vector<bf16> hC0_row((size_t)B * m_loc * n),
        hC1_row((size_t)B * m_loc * n);
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMemcpy(hC0_row.data(), C_local_row[0], hC0_row.size() * sizeof(bf16), hipMemcpyDeviceToHost));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMemcpy(hC1_row.data(), C_local_row[1], hC1_row.size() * sizeof(bf16), hipMemcpyDeviceToHost));
    std::vector<float> Cgot_row((size_t)B * m * n);
    for (int b = 0; b < B; ++b)
    {
        // top half
        for (int i = 0; i < m_loc; ++i)
            for (int j = 0; j < n; ++j)
                Cgot_row[(size_t)b * m * n + (size_t)i * n + j] =
                    b2f(hC0_row[(size_t)b * m_loc * n + (size_t)i * n + j]);
        // bottom half
        for (int i = 0; i < m_loc; ++i)
            for (int j = 0; j < n; ++j)
                Cgot_row[(size_t)b * m * n + (size_t)(i + m_loc) * n + j] =
                    b2f(hC1_row[(size_t)b * m_loc * n + (size_t)i * n + j]);
    }
    Err e_row = err_stats(Cgot_row, Csingle);

    // ===== Print summary =====
    std::printf("[col-batch]  per-iter=%.3f us | ", us_it_col);
    print_err("[col vs single]", e_col);
    std::printf("[row-batch]  per-iter=%.3f us | ", us_it_row);
    print_err("[row vs single]", e_row);
    std::printf("[single-GPU] per-iter=%.3f us\n", us_it_single);

    // ===== Free =====
    HIP_CALL(hipSetDevice(0));
    hipFree(dA_sg);
    hipFree(dB_sg);
    hipFree(dC_sg);
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        if (X_full[d])
            hipFree(const_cast<bf16 *>(X_full[d]));
        if (B_local_col[d])
            hipFree(const_cast<bf16 *>(B_local_col[d]));
        if (C_local_col[d])
            hipFree(C_local_col[d]);
        if (A_local_row[d])
            hipFree(const_cast<bf16 *>(A_local_row[d]));
        if (B_full_row[d])
            hipFree(const_cast<bf16 *>(B_full_row[d]));
        if (C_local_row[d])
            hipFree(C_local_row[d]);
    }
    return 0;
}