#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
#include <cfloat>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hipcub/hipcub.hpp>

#include <utils.hpp>
#include <backend/Backend.hpp>

using bf16 = __hip_bfloat16;

static inline bf16 f2b(float x) { return __float2bfloat16(x); }
static inline float b2f(bf16 x) { return __bfloat162float(x); }

struct Args
{
    int B = 8;
    int H = 32;
    int KVH = 8;
    int D = 128;
    int T = 128;
    int iters = 100;
    unsigned seed = 123;
};
static Args parse(int argc, char **argv)
{
    Args a;
    if (argc > 1)
        a.B = std::atoi(argv[1]);
    if (argc > 2)
        a.H = std::atoi(argv[2]);
    if (argc > 3)
        a.KVH = std::atoi(argv[3]);
    if (argc > 4)
        a.D = std::atoi(argv[4]);
    if (argc > 5)
        a.T = std::atoi(argv[5]);
    if (argc > 6)
        a.iters = std::atoi(argv[6]);
    return a;
}

static void fill_rand_bf16(std::vector<bf16> &h, unsigned seed, float lo = -1.f, float hi = 1.f)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(lo, hi);
    for (auto &e : h)
        e = __float2bfloat16(U(rng));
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
    double mse = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        float g = got[i], r = ref[i];
        float ad = fabsf(g - r);
        float rd = (fabsf(r) > 0.f) ? ad / fabsf(r) : (ad > 0.f ? 1.f : 0.f);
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

template <int BS>
__device__ void softmax_kernel(float *x, int size)
{
    int tid = threadIdx.x;
    int step = BS;

    float local_max = -FLT_MAX;
    for (int i = tid; i < size; i += step)
        local_max = fmaxf(local_max, x[i]);

    __shared__ typename hipcub::BlockReduce<float, BS>::TempStorage tmp;
    __shared__ float max_val, sum_val;

    float blk_max = hipcub::BlockReduce<float, BS>(tmp).Reduce(local_max, hipcub::Max());
    if (tid == 0)
        max_val = blk_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int i = tid; i < size; i += step)
    {
        float e = expf(x[i] - max_val);
        x[i] = e;
        local_sum += e;
    }
    float blk_sum = hipcub::BlockReduce<float, BS>(tmp).Sum(local_sum);
    if (tid == 0)
        sum_val = blk_sum;
    __syncthreads();

    float inv_sum = 1.f / (sum_val + 1e-12f);
    for (int i = tid; i < size; i += step)
        x[i] *= inv_sum;
}

#ifndef BLOCK
#define BLOCK 256
#endif

__global__ void attention_kernel_ref(int pos,
                                     int seq_len,
                                     const bf16 *__restrict__ sq,
                                     float *__restrict__ satt,
                                     bf16 *__restrict__ sxb,
                                     const bf16 *__restrict__ key_cache_layer,
                                     const bf16 *__restrict__ value_cache_layer,
                                     int kv_dim, int kv_mul, int head_size)
{
    extern __shared__ float q_shared[];
    __shared__ float red[BLOCK];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int step = blockDim.x;

    const bf16 *Q = sq + (size_t)h * head_size;
    float *att = satt + (size_t)h * seq_len;
    bf16 *O = sxb + (size_t)h * head_size;

    int limit = pos;
    if (limit >= seq_len)
        limit = seq_len - 1;
    if (limit < 0)
        limit = 0;

    for (int i = tid; i < head_size; i += step)
        q_shared[i] = __bfloat162float(Q[i]);
    __syncthreads();

    const float inv_sqrt_d = rsqrtf((float)head_size);
    const int kv_head_idx = (h / kv_mul);
    const int kv_head_off = kv_head_idx * head_size;

    for (int t = tid; t <= limit; t += step)
    {
        const int base = t * kv_dim + kv_head_off;
        float dot = 0.f;
#pragma unroll 1
        for (int i = 0; i < head_size; ++i)
            dot += q_shared[i] * __bfloat162float(key_cache_layer[base + i]);
        att[t] = dot * inv_sqrt_d;
    }
    __syncthreads();

    float thread_max = -FLT_MAX;
    for (int i = tid; i <= limit; i += step)
        thread_max = fmaxf(thread_max, att[i]);

    red[tid] = thread_max;
    __syncthreads();

    for (int ofs = step >> 1; ofs > 0; ofs >>= 1)
    {
        if (tid < ofs)
            red[tid] = fmaxf(red[tid], red[tid + ofs]);
        __syncthreads();
    }
    const float m = red[0];

    float thread_sum = 0.f;
    for (int i = tid; i <= limit; i += step)
    {
        float e = expf(att[i] - m);
        att[i] = e;
        thread_sum += e;
    }
    red[tid] = thread_sum;
    __syncthreads();

    for (int ofs = step >> 1; ofs > 0; ofs >>= 1)
    {
        if (tid < ofs)
            red[tid] += red[tid + ofs];
        __syncthreads();
    }
    const float inv_sum = 1.f / (red[0] + 1e-12f);

    for (int i = tid; i <= limit; i += step)
        att[i] *= inv_sum;
    __syncthreads();

    for (int i = tid; i < head_size; i += step)
    {
        float v_acc = 0.f;
        for (int t = 0; t <= limit; ++t)
        {
            const int base = t * kv_dim + kv_head_off;
            v_acc += att[t] * __bfloat162float(value_cache_layer[base + i]);
        }
        O[i] = __float2bfloat16(v_acc);
    }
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

    const int B = a.B, H_loc = a.H, KVH_loc = a.KVH, D = a.D, T = a.T, iters = a.iters;
    if (H_loc % KVH_loc)
    {
        std::fprintf(stderr, "H(%d) must be multiple of KVH(%d)\n", H_loc, KVH_loc);
        return 2;
    }
    const int kv_mul = H_loc / KVH_loc;
    std::printf("B=%d H=%d KVH=%d D=%d T=%d iters=%d\n", B, H_loc, KVH_loc, D, T, iters);

    Backend be;

    bf16 *Q_loc[2] = {nullptr, nullptr};
    bf16 *K_loc[2] = {nullptr, nullptr};
    bf16 *V_loc[2] = {nullptr, nullptr};
    float *S_loc[2] = {nullptr, nullptr};
    bf16 *O_tp[2] = {nullptr, nullptr};
    bf16 *O_ref[2] = {nullptr, nullptr};

    const size_t bytes_Q = (size_t)B * H_loc * D * sizeof(bf16);
    const size_t head_stride = (size_t)T * D;
    const size_t prompt_stride = (size_t)KVH_loc * head_stride;
    const size_t bytes_KV = (size_t)B * prompt_stride * sizeof(bf16);
    const size_t bytes_S = (size_t)B * H_loc * T * sizeof(float);
    const size_t bytes_O = (size_t)B * H_loc * D * sizeof(bf16);

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipMalloc(&Q_loc[d], bytes_Q));
        HIP_CALL(hipMalloc(&K_loc[d], bytes_KV));
        HIP_CALL(hipMalloc(&V_loc[d], bytes_KV));
        HIP_CALL(hipMalloc(&S_loc[d], bytes_S));
        HIP_CALL(hipMalloc(&O_tp[d], bytes_O));
        HIP_CALL(hipMalloc(&O_ref[d], bytes_O));
    }

    {
        std::vector<bf16> hQ((size_t)B * H_loc * D);
        std::vector<bf16> hK((size_t)B * KVH_loc * T * D);
        std::vector<bf16> hV((size_t)B * KVH_loc * T * D);
        fill_rand_bf16(hQ, a.seed + 1);
        fill_rand_bf16(hK, a.seed + 2);
        fill_rand_bf16(hV, a.seed + 3);

        for (int d = 0; d < 2; ++d)
        {
            HIP_CALL(hipSetDevice(d));
            HIP_CALL(hipMemcpy(Q_loc[d], hQ.data(), bytes_Q, hipMemcpyHostToDevice));
            HIP_CALL(hipMemcpy(K_loc[d], hK.data(), bytes_KV, hipMemcpyHostToDevice));
            HIP_CALL(hipMemcpy(V_loc[d], hV.data(), bytes_KV, hipMemcpyHostToDevice));
            HIP_CALL(hipMemset(S_loc[d], 0, bytes_S));
            HIP_CALL(hipMemset(O_tp[d], 0, bytes_O));
            HIP_CALL(hipMemset(O_ref[d], 0, bytes_O));
        }
    }

    hipEvent_t e0s, e0e, e1s, e1e;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventCreate(&e0s));
    HIP_CALL(hipEventCreate(&e0e));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventCreate(&e1s));
    HIP_CALL(hipEventCreate(&e1e));

    // 封装成 const 视图，匹配新签名
    const bf16 *Qc[2] = {Q_loc[0], Q_loc[1]};
    const bf16 *Kc[2] = {K_loc[0], K_loc[1]};
    const bf16 *Vc[2] = {V_loc[0], V_loc[1]};
    float *Sc[2] = {S_loc[0], S_loc[1]};
    bf16 *Oc[2] = {O_tp[0], O_tp[1]};

    // warmup
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventRecord(e0s, be.compute_stream(0)));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventRecord(e1s, be.compute_stream(1)));

    be.attention(B, H_loc, D, T, KVH_loc, kv_mul, Qc, Kc, Vc, Sc, Oc);

    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventRecord(e0e, be.compute_stream(0)));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventRecord(e1e, be.compute_stream(1)));
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventSynchronize(e0e));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventSynchronize(e1e));

    float warm0 = 0.f, warm1 = 0.f;
    HIP_CALL(hipEventElapsedTime(&warm0, e0s, e0e));
    HIP_CALL(hipEventElapsedTime(&warm1, e1s, e1e));

    // 正式计时
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventRecord(e0s, be.compute_stream(0)));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventRecord(e1s, be.compute_stream(1)));
    for (int it = 0; it < iters; ++it)
    {
        be.attention(B, H_loc, D, T, KVH_loc, kv_mul, Qc, Kc, Vc, Sc, Oc);
    }
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventRecord(e0e, be.compute_stream(0)));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventRecord(e1e, be.compute_stream(1)));
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipEventSynchronize(e0e));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipEventSynchronize(e1e));

    float ms0 = 0, ms1 = 0;
    HIP_CALL(hipEventElapsedTime(&ms0, e0s, e0e));
    HIP_CALL(hipEventElapsedTime(&ms1, e1s, e1e));
    const double tp_us_per_iter = 1e3 * (double)std::max(ms0, ms1) / iters;
    std::printf("TP+batched per-iter = %.3f us (max dev stream)\n", tp_us_per_iter);

    auto run_baseline_on_dev = [&](int dev) -> double
    {
        HIP_CALL(hipSetDevice(dev));
        hipEvent_t es, ee;
        HIP_CALL(hipEventCreate(&es));
        HIP_CALL(hipEventCreate(&ee));

        for (int b = 0; b < B; ++b)
        {
            const bf16 *sq = Q_loc[dev] + (size_t)b * H_loc * D;
            float *sa = S_loc[dev] + (size_t)b * H_loc * T;
            bf16 *so = O_ref[dev] + (size_t)b * H_loc * D;
            const bf16 *kL = K_loc[dev] + (size_t)b * prompt_stride;
            const bf16 *vL = V_loc[dev] + (size_t)b * prompt_stride;

            dim3 grid(H_loc), block(BLOCK);
            size_t shm = (size_t)D * sizeof(float);
            hipLaunchKernelGGL(attention_kernel_ref, grid, block, shm, be.compute_stream(dev),
                               T - 1, T, sq, sa, so, kL, vL, KVH_loc * D, kv_mul, D);
            HIP_CALL(hipGetLastError());
        }
        HIP_CALL(hipEventRecord(es, be.compute_stream(dev)));
        for (int it = 0; it < iters; ++it)
        {
            for (int b = 0; b < B; ++b)
            {
                const bf16 *sq = Q_loc[dev] + (size_t)b * H_loc * D;
                float *sa = S_loc[dev] + (size_t)b * H_loc * T;
                bf16 *so = O_ref[dev] + (size_t)b * H_loc * D;
                const bf16 *kL = K_loc[dev] + (size_t)b * prompt_stride;
                const bf16 *vL = V_loc[dev] + (size_t)b * prompt_stride;

                dim3 grid(H_loc), block(BLOCK);
                size_t shm = (size_t)D * sizeof(float);
                hipLaunchKernelGGL(attention_kernel_ref, grid, block, shm, be.compute_stream(dev),
                                   T - 1, T, sq, sa, so, kL, vL, KVH_loc * D, kv_mul, D);
            }
        }
        HIP_CALL(hipEventRecord(ee, be.compute_stream(dev)));
        HIP_CALL(hipEventSynchronize(ee));
        float ms = 0.f;
        HIP_CALL(hipEventElapsedTime(&ms, es, ee));
        HIP_CALL(hipEventDestroy(es));
        HIP_CALL(hipEventDestroy(ee));
        return 1e3 * (double)ms / iters;
    };

    double base0_us = run_baseline_on_dev(0);
    double base1_us = run_baseline_on_dev(1);
    double base_us_per_iter = std::max(base0_us, base1_us);
    std::printf("single-GPU launches per-iter = %.3f us\n", base_us_per_iter);

    auto compare_O = [&](int dev, const char *tag)
    {
        std::vector<bf16> h_tp((size_t)B * H_loc * D), h_rf((size_t)B * H_loc * D);
        HIP_CALL(hipSetDevice(dev));
        HIP_CALL(hipMemcpy(h_tp.data(), O_tp[dev], bytes_O, hipMemcpyDeviceToHost));
        HIP_CALL(hipMemcpy(h_rf.data(), O_ref[dev], bytes_O, hipMemcpyDeviceToHost));
        std::vector<float> g(h_tp.size()), r(h_rf.size());
        for (size_t i = 0; i < g.size(); ++i)
        {
            g[i] = b2f(h_tp[i]);
            r[i] = b2f(h_rf[i]);
        }
        Err e = err_stats(g, r);
        print_err(tag, e);
    };
    compare_O(0, "O(dev0)");
    compare_O(1, "O(dev1)");

    HIP_CALL(hipSetDevice(0));
    hipEventDestroy(e0s);
    hipEventDestroy(e0e);
    HIP_CALL(hipSetDevice(1));
    hipEventDestroy(e1s);
    hipEventDestroy(e1e);

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        if (Q_loc[d])
            hipFree(Q_loc[d]);
        if (K_loc[d])
            hipFree(K_loc[d]);
        if (V_loc[d])
            hipFree(V_loc[d]);
        if (S_loc[d])
            hipFree(S_loc[d]);
        if (O_tp[d])
            hipFree(O_tp[d]);
        if (O_ref[d])
            hipFree(O_ref[d]);
    }

    return 0;
}