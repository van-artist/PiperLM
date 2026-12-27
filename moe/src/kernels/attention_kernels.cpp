#include <hipcub/hipcub.hpp>
#include <utils/utils.hpp>
#include <cfloat>

#ifndef BLOCK
#define BLOCK 256
#endif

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

static __global__ void attention_kernel(int pos,
                                        int seq_len,
                                        const bf16 *__restrict__ sq,
                                        float *__restrict__ satt,
                                        bf16 *__restrict__ sxb,
                                        const bf16 *__restrict__ key_cache_layer,
                                        const bf16 *__restrict__ value_cache_layer,
                                        int kv_dim, int kv_mul, int head_size)
{
    extern __shared__ float smem[];
    float *q_shared = smem;

    __shared__ float red[BLOCK];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;

    const int step = blockDim.x;

    const bf16 *Q = sq + h * head_size;
    float *att = satt + h * seq_len;
    bf16 *O = sxb + h * head_size;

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

static __global__ void attention_kernel_batched(
    int seq_len,
    const bf16 *__restrict__ Q,
    float *__restrict__ att_fp32,
    bf16 *__restrict__ O,
    const bf16 *__restrict__ K_base,
    const bf16 *__restrict__ V_base,
    int head_dim,
    int kv_mul,
    int H_loc,
    int KVH_loc,
    int T)
{
    extern __shared__ float q_smem[];
    __shared__ float red[BLOCK];

    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int step = blockDim.x;

    const int r = b * H_loc + h;

    const size_t pos_stride = (size_t)head_dim;
    const size_t head_stride = (size_t)T * pos_stride;
    const size_t prompt_stride = (size_t)KVH_loc * head_stride;

    const bf16 *Qrow = Q + ((size_t)b * H_loc + h) * (size_t)head_dim;
    float *att = att_fp32 + (size_t)r * (size_t)T;
    bf16 *Orow = O + ((size_t)b * H_loc + h) * (size_t)head_dim;

    int limit = seq_len - 1;
    if (limit >= T)
        limit = T - 1;
    if (limit < 0)
        limit = 0;

    for (int i = tid; i < head_dim; i += step)
        q_smem[i] = __bfloat162float(Qrow[i]);
    __syncthreads();

    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const int kv_head_idx = h / kv_mul;

    const bf16 *K_head0 = K_base + (size_t)b * prompt_stride + (size_t)kv_head_idx * head_stride;
    for (int t = tid; t <= limit; t += step)
    {
        const bf16 *K_t = K_head0 + (size_t)t * pos_stride;
        float dot = 0.f;
#pragma unroll 1
        for (int i = 0; i < head_dim; ++i)
            dot += q_smem[i] * __bfloat162float(K_t[i]);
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
        float e = __expf(att[i] - m);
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

    const bf16 *V_head0 = V_base + (size_t)b * prompt_stride + (size_t)kv_head_idx * head_stride;
    for (int i = tid; i < head_dim; i += step)
    {
        float v_acc = 0.f;
        for (int t = 0; t <= limit; ++t)
        {
            const bf16 *V_t = V_head0 + (size_t)t * pos_stride;
            v_acc += att[t] * __bfloat162float(V_t[i]);
        }
        Orow[i] = __float2bfloat16(v_acc);
    }
}

void launch_attention_fused_batched(
    int B, int H_loc, int KVH_loc,
    int head_dim, int kv_mul, int T, int seq_len,
    const bf16 *Q,
    float *S,
    bf16 *O,
    const bf16 *K_base,
    const bf16 *V_base,
    hipStream_t stream)
{
    if (B <= 0 || H_loc <= 0 || KVH_loc <= 0 || head_dim <= 0 || T <= 0 || seq_len <= 0)
        return;

    dim3 grid((unsigned)H_loc, (unsigned)B);
    dim3 block(BLOCK);
    size_t shmem = sizeof(float) * (size_t)head_dim;

    hipLaunchKernelGGL(attention_kernel_batched, grid, block, shmem, stream,
                       seq_len, Q, S, O, K_base, V_base,
                       head_dim, kv_mul, H_loc, KVH_loc, T);
    HIP_CALL(hipGetLastError());
}