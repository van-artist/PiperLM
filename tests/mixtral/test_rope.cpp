#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <chrono>
#include <array>
#include <algorithm>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <utils.hpp>
#include <backend/Backend.hpp>
#include <kernels/rope_kernels.hpp>

static inline bf16 f2b(float x) { return __float2bfloat16(x); }
static inline float b2f(bf16 x) { return __bfloat162float(x); }

static void rand_fill(std::vector<float> &v, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (auto &x : v)
        x = dist(rng);
}
static void to_bf16(const std::vector<float> &f, std::vector<bf16> &b)
{
    b.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        b[i] = f2b(f[i]);
}
static void err_stats(const std::vector<float> &got, const std::vector<float> &ref, const char *tag)
{
    size_t n = got.size();
    double mae = 0, mse = 0;
    float max_abs = 0, max_rel = 0;
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i)
    {
        float g = got[i], r = ref[i];
        float ad = fabsf(g - r);
        float rd = (fabsf(r) > 0) ? ad / fabsf(r) : (ad > 0 ? 1.f : 0.f);
        mae += ad;
        mse += double(ad) * double(ad);
        max_abs = std::max(max_abs, ad);
        max_rel = std::max(max_rel, rd);
        if (ad > 0.02f && rd > 0.02f)
            ++bad;
    }
    mae /= double(n);
    mse /= double(n);
    std::printf("err(%s): mae=%.4e rmse=%.4e max_abs=%.4e max_rel=%.4e bad(>2%%)=%zu/%zu\n",
                tag, mae, std::sqrt(mse), max_abs, max_rel, bad, n);
}

/* 单卡 baseline：每次处理一个样本的 [Hq_tot, D] 和 [Hk_tot, D] */
__global__ void rope_apply_cached_kernels(
    bf16 *__restrict__ q,
    bf16 *__restrict__ k,
    const float *__restrict__ cos_tab,
    const float *__restrict__ sin_tab,
    int headSize, int pos, int qDim, int kvDim)
{
    const int n_heads = qDim / headSize;     // = Hq_tot
    const int n_kv_heads = kvDim / headSize; // = Hk_tot
    const int half = headSize >> 1;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    auto rot = [&](bf16 *__restrict__ base)
    {
        for (int i = tid; i < half; i += stride)
        {
            float c = cos_tab[(size_t)pos * half + i];
            float s = sin_tab[(size_t)pos * half + i];
            float x0 = __bfloat162float(base[i]);
            float x1 = __bfloat162float(base[i + half]);
            float y0 = x0 * c - x1 * s;
            float y1 = x0 * s + x1 * c;
            base[i] = __float2bfloat16(y0);
            base[i + half] = __float2bfloat16(y1);
        }
    };

    if (q)
        for (int h = 0; h < n_heads; ++h)
            rot(q + (size_t)h * headSize);
    if (k)
        for (int h = 0; h < n_kv_heads; ++h)
            rot(k + (size_t)h * headSize);
}

int main(int argc, char **argv)
{
    int batch_size = (argc > 1) ? std::atoi(argv[1]) : 8;
    int iters = (argc > 2) ? std::atoi(argv[2]) : 100;

    const int Hq_tot = 32;
    const int Hk_tot = 8;
    const int D = 128;
    const float theta = 1e6f;
    const int max_seq = 32768;
    const unsigned seed = 123;

    int dev_count = 0;
    HIP_CALL(hipGetDeviceCount(&dev_count));
    if (dev_count < 2)
    {
        std::fprintf(stderr, "need >= 2 devices\n");
        return 1;
    }

    Backend be;
    be.ensure_rope(0, D, max_seq, theta, 0);
    be.ensure_rope(1, D, max_seq, theta, 0);

    const int Hq_loc = Hq_tot / 2;
    const int Hk_loc = Hk_tot / 2;
    const size_t q_loc_e = (size_t)batch_size * Hq_loc * D;
    const size_t k_loc_e = (size_t)batch_size * Hk_loc * D;
    const size_t q_tot_e = (size_t)batch_size * Hq_tot * D;
    const size_t k_tot_e = (size_t)batch_size * Hk_tot * D;

    std::vector<float> fq0(q_loc_e), fq1(q_loc_e), fk0(k_loc_e), fk1(k_loc_e);
    rand_fill(fq0, seed + 1);
    rand_fill(fq1, seed + 2);
    rand_fill(fk0, seed + 3);
    rand_fill(fk1, seed + 4);

    std::vector<bf16> bq0, bq1, bk0, bk1;
    to_bf16(fq0, bq0);
    to_bf16(fq1, bq1);
    to_bf16(fk0, bk0);
    to_bf16(fk1, bk1);

    bf16 *q_dev[2] = {nullptr, nullptr};
    bf16 *k_dev[2] = {nullptr, nullptr};
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMalloc(&q_dev[0], q_loc_e * sizeof(bf16)));
    HIP_CALL(hipMalloc(&k_dev[0], k_loc_e * sizeof(bf16)));
    HIP_CALL(hipMemcpy(q_dev[0], bq0.data(), q_loc_e * sizeof(bf16), hipMemcpyHostToDevice));
    HIP_CALL(hipMemcpy(k_dev[0], bk0.data(), k_loc_e * sizeof(bf16), hipMemcpyHostToDevice));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMalloc(&q_dev[1], q_loc_e * sizeof(bf16)));
    HIP_CALL(hipMalloc(&k_dev[1], k_loc_e * sizeof(bf16)));
    HIP_CALL(hipMemcpy(q_dev[1], bq1.data(), q_loc_e * sizeof(bf16), hipMemcpyHostToDevice));
    HIP_CALL(hipMemcpy(k_dev[1], bk1.data(), k_loc_e * sizeof(bf16), hipMemcpyHostToDevice));

    std::vector<int> pos_host(batch_size);
    for (int b = 0; b < batch_size; ++b)
        pos_host[b] = (b * 7) % 4096;
    int *pos_dev0 = nullptr, *pos_dev1 = nullptr;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMalloc(&pos_dev0, batch_size * sizeof(int)));
    HIP_CALL(hipMemcpy(pos_dev0, pos_host.data(), batch_size * sizeof(int), hipMemcpyHostToDevice));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMalloc(&pos_dev1, batch_size * sizeof(int)));
    HIP_CALL(hipMemcpy(pos_dev1, pos_host.data(), batch_size * sizeof(int), hipMemcpyHostToDevice));
    const int *pos_arr[2] = {pos_dev0, pos_dev1};

    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipDeviceSynchronize());
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipDeviceSynchronize());

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it)
    {
        be.apply_rope_qk_batch_tp(q_dev, Hq_loc, k_dev, Hk_loc, batch_size, D, pos_arr);
    }
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipDeviceSynchronize());
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    double us_dual = std::chrono::duration<double, std::milli>(t1 - t0).count() * 1e3 / iters;
    std::printf("batch_size=%d Hq_tot=%d Hk_tot=%d D=%d iters=%d\n", batch_size, Hq_tot, Hk_tot, D, iters);
    std::printf("dual(tp2, batch) per-iter=%.3f us\n", us_dual);

    HIP_CALL(hipSetDevice(0));
    bf16 *q_ref = nullptr, *k_ref = nullptr;
    HIP_CALL(hipMalloc(&q_ref, q_tot_e * sizeof(bf16)));
    HIP_CALL(hipMalloc(&k_ref, k_tot_e * sizeof(bf16)));
    for (int b = 0; b < batch_size; ++b)
    {
        HIP_CALL(hipMemcpy(q_ref + (size_t)b * Hq_tot * D,
                           bq0.data() + (size_t)b * Hq_loc * D,
                           (size_t)Hq_loc * D * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(q_ref + (size_t)b * Hq_tot * D + (size_t)Hq_loc * D,
                           bq1.data() + (size_t)b * Hq_loc * D,
                           (size_t)Hq_loc * D * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(k_ref + (size_t)b * Hk_tot * D,
                           bk0.data() + (size_t)b * Hk_loc * D,
                           (size_t)Hk_loc * D * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(k_ref + (size_t)b * Hk_tot * D + (size_t)Hk_loc * D,
                           bk1.data() + (size_t)b * Hk_loc * D,
                           (size_t)Hk_loc * D * sizeof(bf16), hipMemcpyHostToDevice));
    }

    const float *cos0 = be.rope_cos(0);
    const float *sin0 = be.rope_sin(0);
    const int threads = 256;
    const int blocks = std::max(1, (D / 2 + threads - 1) / threads);

    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipDeviceSynchronize());
    auto r0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it)
    {
        for (int b = 0; b < batch_size; ++b)
        {
            int pos = pos_host[b];
            bf16 *qp = q_ref + (size_t)b * Hq_tot * D;
            bf16 *kp = k_ref + (size_t)b * Hk_tot * D;
            rope_apply_cached_kernels<<<blocks, threads, 0, be.compute_stream(0)>>>(
                qp, kp, cos0, sin0, D, pos, Hq_tot * D, Hk_tot * D);
            HIP_CALL(hipGetLastError());
        }
    }
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipDeviceSynchronize());
    auto r1 = std::chrono::high_resolution_clock::now();
    double us_ref = std::chrono::duration<double, std::milli>(r1 - r0).count() * 1e3 / iters;
    std::printf("single(dev0 cached) per-iter=%.3f us\n", us_ref);

    HIP_CALL(hipSetDevice(0));
    bf16 *q_full0 = nullptr, *k_full0 = nullptr;
    HIP_CALL(hipMalloc(&q_full0, q_tot_e * sizeof(bf16)));
    HIP_CALL(hipMalloc(&k_full0, k_tot_e * sizeof(bf16)));
    for (int b = 0; b < batch_size; ++b)
    {
        HIP_CALL(hipMemcpy(q_full0 + (size_t)b * Hq_tot * D,
                           q_dev[0] + (size_t)b * Hq_loc * D,
                           (size_t)Hq_loc * D * sizeof(bf16), hipMemcpyDeviceToDevice));
        HIP_CALL(hipMemcpy(q_full0 + (size_t)b * Hq_tot * D + (size_t)Hq_loc * D,
                           q_dev[1] + (size_t)b * Hq_loc * D,
                           (size_t)Hq_loc * D * sizeof(bf16), hipMemcpyDeviceToDevice));
        HIP_CALL(hipMemcpy(k_full0 + (size_t)b * Hk_tot * D,
                           k_dev[0] + (size_t)b * Hk_loc * D,
                           (size_t)Hk_loc * D * sizeof(bf16), hipMemcpyDeviceToDevice));
        HIP_CALL(hipMemcpy(k_full0 + (size_t)b * Hk_tot * D + (size_t)Hk_loc * D,
                           k_dev[1] + (size_t)b * Hk_loc * D,
                           (size_t)Hk_loc * D * sizeof(bf16), hipMemcpyDeviceToDevice));
    }

    std::vector<bf16> q_dual_b(q_tot_e), k_dual_b(k_tot_e);
    std::vector<bf16> q_ref_b(q_tot_e), k_ref_b(k_tot_e);
    HIP_CALL(hipMemcpy(q_dual_b.data(), q_full0, q_tot_e * sizeof(bf16), hipMemcpyDeviceToHost));
    HIP_CALL(hipMemcpy(k_dual_b.data(), k_full0, k_tot_e * sizeof(bf16), hipMemcpyDeviceToHost));
    HIP_CALL(hipMemcpy(q_ref_b.data(), q_ref, q_tot_e * sizeof(bf16), hipMemcpyDeviceToHost));
    HIP_CALL(hipMemcpy(k_ref_b.data(), k_ref, k_tot_e * sizeof(bf16), hipMemcpyDeviceToHost));

    std::vector<float> q_g(q_tot_e), q_r(q_tot_e), k_g(k_tot_e), k_r(k_tot_e);
    for (size_t i = 0; i < q_tot_e; ++i)
    {
        q_g[i] = b2f(q_dual_b[i]);
        q_r[i] = b2f(q_ref_b[i]);
    }
    for (size_t i = 0; i < k_tot_e; ++i)
    {
        k_g[i] = b2f(k_dual_b[i]);
        k_r[i] = b2f(k_ref_b[i]);
    }
    err_stats(q_g, q_r, "Q");
    err_stats(k_g, k_r, "K");

    HIP_CALL(hipSetDevice(0));
    hipFree(q_full0);
    hipFree(k_full0);
    hipFree(q_ref);
    hipFree(k_ref);
    HIP_CALL(hipSetDevice(0));
    hipFree(q_dev[0]);
    hipFree(k_dev[0]);
    hipFree(pos_dev0);
    HIP_CALL(hipSetDevice(1));
    hipFree(q_dev[1]);
    hipFree(k_dev[1]);
    hipFree(pos_dev1);
    return 0;
}