#pragma once
#include <cfloat>

namespace piperlm::gpu {
__device__ float find_max(const float *x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; ++i)
    {
        max_val = fmaxf(max_val, x[i]);
    }
    return max_val;
}

template <int BS>
__device__ void softmax_kernel(float *x, int size)
{
    int tid = threadIdx.x;
    int step = BS;
    float local_max = -FLT_MAX;
    for (int i = tid; i < size; i += step)
        local_max = fmaxf(local_max, x[i]);

    using BlockReduce = reduction::BlockReduce<float, BS>;
    __shared__ typename BlockReduce::TempStorage temp;
    __shared__ float max_val;
    __shared__ float sum_val;

    float blk_max = BlockReduce(temp).Reduce(local_max, reduction::Max());
    if (tid == 0)
        max_val = blk_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int i = tid; i < size; i += step)
    {
        float e = __expf(x[i] - max_val);
        x[i] = e;
        local_sum += e;
    }

    float blk_sum = BlockReduce(temp).Sum(local_sum);
    if (tid == 0)
        sum_val = blk_sum;
    __syncthreads();

    float inv_sum = 1.f / (sum_val + 1e-12f);
    for (int i = tid; i < size; i += step)
        x[i] *= inv_sum;
}
} // namespace piperlm::gpu
