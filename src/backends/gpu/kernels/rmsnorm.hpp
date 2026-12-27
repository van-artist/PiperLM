#pragma once

namespace piperlm::gpu {
constexpr int rmsThreads = 256;

__global__ void rmsnorm_kernel(float *y, const float *x, const float *w, int n)
{
    int tid = threadIdx.x;
    int step = blockDim.x;

    __shared__ typename reduction::BlockReduce<float, rmsThreads>::TempStorage tmp;
    __shared__ float shared_sum;

    float local_acc = 0.0f;
    for (int i = tid; i < n; i += step)
    {
        float v = x[i];
        local_acc += v * v;
    }

    float block_sum = reduction::BlockReduce<float, rmsThreads>(tmp).Sum(local_acc);
    if (tid == 0)
    {
        shared_sum = block_sum;
    }
    __syncthreads();

    float inv_norm = rsqrtf(shared_sum / n + 1e-5f);

    for (int i = tid; i < n; i += step)
    {
        y[i] = w[i] * x[i] * inv_norm;
    }
}
} // namespace piperlm::gpu
