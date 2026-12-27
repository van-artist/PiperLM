#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <cfloat>
#include <utils/utils.hpp>
#ifndef RMSNORM_THREADS
#define RMSNORM_THREADS 256
#endif

__device__ __forceinline__ int compute_T_eff(
    int row, int T, const int *pos_b, int head_num_local, int T_eff_global)
{
    int T_eff = T_eff_global;
    if (T_eff <= 0 && pos_b)
    {
        const int b = row / head_num_local;
        T_eff = pos_b[b] + 1;
    }
    if (T_eff < 1)
        T_eff = 1;
    if (T_eff > T)
        T_eff = T;
    return T_eff;
}

template <int BS>
__global__ void softmax_fp32_to_bf16_kernel(
    const float *__restrict__ logits,
    bf16 *__restrict__ probs_bf16,
    int rows, int T,
    const int *__restrict__ pos_b,
    int head_num_local,
    int T_eff_global)
{
    const int r = blockIdx.x;
    if (r >= rows)
        return;

    const int T_eff = compute_T_eff(r, T, pos_b, head_num_local, T_eff_global);

    const float *row_in = logits + (size_t)r * T;
    bf16 *row_out = probs_bf16 + (size_t)r * T;

    using BlockReduceT = hipcub::BlockReduce<float, BS>;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    __shared__ float s_max, s_sum;

    const int tid = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int c = tid; c < T_eff; c += BS)
    {
        local_max = fmaxf(local_max, row_in[c]);
    }
    float blk_max = BlockReduceT(temp_storage).Reduce(local_max, hipcub::Max());
    if (tid == 0)
        s_max = blk_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int c = tid; c < T_eff; c += BS)
    {
        float e = __expf(row_in[c] - s_max);
        row_out[c] = __float2bfloat16(e);
        local_sum += e;
    }
    float blk_sum = BlockReduceT(temp_storage).Sum(local_sum);
    if (tid == 0)
        s_sum = blk_sum;
    __syncthreads();

    const float inv_sum = 1.f / (s_sum + 1e-12f);
    for (int c = tid; c < T_eff; c += BS)
    {
        float e = __bfloat162float(row_out[c]) * inv_sum;
        row_out[c] = __float2bfloat16(e);
    }
}

void launch_softmax_fp32_to_bf16(
    const float *logits,
    bf16 *probs_bf16,
    int rows, int T,
    const int *pos_b,
    int head_num_local,
    int T_eff_global,
    hipStream_t stream)
{
    if (rows <= 0)
        return;

    if (T <= 64)
    {
        dim3 grid(rows), block(64);
        hipLaunchKernelGGL((softmax_fp32_to_bf16_kernel<64>), grid, block, 0, stream,
                           logits, probs_bf16, rows, T, pos_b, head_num_local, T_eff_global);
    }
    else if (T <= 128)
    {
        dim3 grid(rows), block(128);
        hipLaunchKernelGGL((softmax_fp32_to_bf16_kernel<128>), grid, block, 0, stream,
                           logits, probs_bf16, rows, T, pos_b, head_num_local, T_eff_global);
    }
    else if (T <= 256)
    {
        dim3 grid(rows), block(256);
        hipLaunchKernelGGL((softmax_fp32_to_bf16_kernel<256>), grid, block, 0, stream,
                           logits, probs_bf16, rows, T, pos_b, head_num_local, T_eff_global);
    }
    else
    {
        dim3 grid(rows), block(512);
        hipLaunchKernelGGL((softmax_fp32_to_bf16_kernel<512>), grid, block, 0, stream,
                           logits, probs_bf16, rows, T, pos_b, head_num_local, T_eff_global);
    }
    HIP_CALL(hipGetLastError());
}

template <int BS>
__global__ void softmax_fp32_inplace_kernel(
    float *__restrict__ x,
    const float *__restrict__ add_mask,
    int rows, int T,
    const int *__restrict__ pos_b,
    int head_num_local,
    int T_eff_global)
{
    const int r = blockIdx.x;
    if (r >= rows)
        return;

    float *row = x + (size_t)r * T;
    const float *mask = add_mask ? (add_mask + (size_t)r * T) : nullptr;
    const int T_eff = compute_T_eff(r, T, pos_b, head_num_local, T_eff_global);

    using BlockReduceT = hipcub::BlockReduce<float, BS>;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    __shared__ float s_max, s_sum;

    const int tid = threadIdx.x;

    float local_max = -FLT_MAX;
    for (int c = tid; c < T_eff; c += BS)
    {
        float v = row[c];
        if (mask)
            v += mask[c];
        local_max = fmaxf(local_max, v);
    }
    float blk_max = BlockReduceT(temp_storage).Reduce(local_max, hipcub::Max());
    if (tid == 0)
        s_max = blk_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int c = tid; c < T_eff; c += BS)
    {
        float v = row[c];
        if (mask)
            v += mask[c];
        float e = __expf(v - s_max);
        row[c] = e;
        local_sum += e;
    }
    float blk_sum = BlockReduceT(temp_storage).Sum(local_sum);
    if (tid == 0)
        s_sum = blk_sum;
    __syncthreads();

    const float inv_sum = 1.f / (s_sum + 1e-12f);
    for (int c = tid; c < T_eff; c += BS)
    {
        row[c] *= inv_sum;
    }
}

void launch_softmax_fp32_inplace(
    float *x,
    int rows, int T,
    const float *add_mask,
    const int *pos_b,
    int head_num_local,
    int T_eff_global,
    hipStream_t stream)
{
    if (!x || rows <= 0 || T <= 0)
        return;

    if (T <= 64)
    {
        dim3 grid(rows), block(64);
        hipLaunchKernelGGL((softmax_fp32_inplace_kernel<64>), grid, block, 0, stream,
                           x, add_mask, rows, T, pos_b, head_num_local, T_eff_global);
    }
    else if (T <= 128)
    {
        dim3 grid(rows), block(128);
        hipLaunchKernelGGL((softmax_fp32_inplace_kernel<128>), grid, block, 0, stream,
                           x, add_mask, rows, T, pos_b, head_num_local, T_eff_global);
    }
    else if (T <= 256)
    {
        dim3 grid(rows), block(256);
        hipLaunchKernelGGL((softmax_fp32_inplace_kernel<256>), grid, block, 0, stream,
                           x, add_mask, rows, T, pos_b, head_num_local, T_eff_global);
    }
    else
    {
        dim3 grid(rows), block(512);
        hipLaunchKernelGGL((softmax_fp32_inplace_kernel<512>), grid, block, 0, stream,
                           x, add_mask, rows, T, pos_b, head_num_local, T_eff_global);
    }
    HIP_CALL(hipGetLastError());
}
