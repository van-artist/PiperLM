#pragma once

namespace piperlm::gpu {
__global__ void axpy_kernel(float *y, float *x, float factor, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim)
        return;

    y[idx] += x[idx] * factor;
}
} // namespace piperlm::gpu
