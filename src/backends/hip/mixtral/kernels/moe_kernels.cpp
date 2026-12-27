#include <kernels/moe_kernels.hpp>
#include <hip/hip_bfloat16.h>
#include <hipcub/hipcub.hpp>
#include <hip/hip_fp16.h>
#ifndef ROUTER_THREADS
#define ROUTER_THREADS 256
#endif

static __global__ void moe_fuesd_kernel(
    const float *__restrict__ logits, const bf16 *__restrict__ X,
    int batch_size, int E, int D, int cap,
    bf16 *__restrict__ XeK, int cap_stride_D,
    int *__restrict__ active_e, int *__restrict__ e2k, int *__restrict__ K_dev,
    PackedRow *__restrict__ packed_rows, bf16 *__restrict__ packed_weight)
{
    extern __shared__ int smem[];
    int *exp_cnt = smem;
    int *flag = smem + E;

    for (int i = threadIdx.x; i < E; i += blockDim.x)
    {
        exp_cnt[i] = 0;
        flag[i] = 0;
    }
    __syncthreads();

    int tid = threadIdx.x;
    for (int b = blockIdx.x; b < batch_size; b += gridDim.x)
    {
        const float *row = logits + b * E;

        float maxv = row[0];
#pragma unroll
        for (int i = 1; i < E; ++i)
            maxv = fmaxf(maxv, row[i]);

        float p0 = -1.f, p1 = -1.f;
        int i0 = 0, i1 = 1;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < E; ++i)
        {
            float v = __expf(row[i] - maxv);
            s += v;
            if (v > p0)
            {
                p1 = p0;
                i1 = i0;
                p0 = v;
                i0 = i;
            }
            else if (v > p1)
            {
                p1 = v;
                i1 = i;
            }
        }
        float inv = 1.f / (p0 + p1 + 1e-12f);
        float w0 = p0 * inv, w1 = p1 * inv;

        int slot0 = atomicAdd(exp_cnt + i0, 1);
        bool ok0 = slot0 < cap;
        int slot1 = -1;
        bool ok1 = false;
        if (!ok0 || i1 != i0)
        {
            slot1 = atomicAdd(exp_cnt + i1, 1);
            ok1 = slot1 < cap;
        }

        float sumw = (ok0 ? w0 : 0.f) + (ok1 ? w1 : 0.f);
        float a0 = ok0 && sumw > 0.f ? w0 / sumw : 0.f;
        float a1 = ok1 && sumw > 0.f ? w1 / sumw : 0.f;

        const bf16 *src = X + b * D;

        if (ok0)
        {
            flag[i0] = 1;

            bf16 *dst0 = XeK + (i0 * cap + slot0) * cap_stride_D;
            for (int d = tid; d < D; d += blockDim.x)
                dst0[d] = src[d];
            packed_rows[2 * b + 0] = {b, i0, slot0};
            packed_weight[2 * b + 0] = __float2bfloat16(a0);
        }
        else
        {
            packed_rows[2 * b + 0] = {-1, -1, -1};
            packed_weight[2 * b + 0] = __float2bfloat16(0.f);
        }

        if (ok1)
        {
            flag[i1] = 1;
            bf16 *dst1 = XeK + (i1 * cap + slot1) * cap_stride_D;
            for (int d = tid; d < D; d += blockDim.x)
                dst1[d] = src[d];
            packed_rows[2 * b + 1] = {b, i1, slot1};
            packed_weight[2 * b + 1] = __float2bfloat16(a1);
        }
        else
        {
            packed_rows[2 * b + 1] = {-1, -1, -1};
            packed_weight[2 * b + 1] = __float2bfloat16(0.f);
        }
    }
    __syncthreads();

    int k = 0;
    if (threadIdx.x == 0)
    {
        for (int e = 0; e < E; ++e)
        {
            if (exp_cnt[e] > 0 || flag[e])
            {
                active_e[k] = e;
                e2k[e] = k;
                ++k;
            }
            else
            {
                e2k[e] = -1;
            }
        }
        *K_dev = k;
    }
    __syncthreads();

    for (int e = threadIdx.x; e < E; e += blockDim.x)
    {
        int kk = e2k[e];
        if (kk < 0 || kk == e)
            continue;

        bf16 *A = XeK + e * cap_stride_D * cap;
        bf16 *batch_size = XeK + kk * cap_stride_D * cap;
        for (int t = 0; t < cap; ++t)
        {
            bf16 *Ar = A + t * cap_stride_D;
            bf16 *Br = batch_size + t * cap_stride_D;
            for (int d = 0; d < D; d += 32)
            {
                int idx = d + (threadIdx.x & 31);
                if (idx < D)
                {
                    bf16 tmp = Ar[idx];
                    Ar[idx] = Br[idx];
                    Br[idx] = tmp;
                }
            }
        }
    }
}

hipError_t launch_moe_router_pack_compact(
    const float *logits, const bf16 *X_norm,
    int batch_size, int E, int D, int cap,
    bf16 *XeK, int cap_stride_D,
    int *active_e, int *e2k, int *K_dev,
    PackedRow *packed_rows, bf16 *packed_weight,
    hipStream_t stream)
{
    size_t shmem = sizeof(int) * (size_t)E * 2;
    dim3 grid(min(batch_size, 128)), blk(256);
    hipLaunchKernelGGL(moe_fuesd_kernel, grid, blk, shmem, stream,
                       logits, X_norm, batch_size, E, D, cap,
                       XeK, cap_stride_D,
                       active_e, e2k, K_dev,
                       packed_rows, packed_weight);
    return hipGetLastError();
}
