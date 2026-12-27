#pragma once

namespace piperlm::gpu {
__global__ void swiGLLUFunc_kernel(float *headOutput, float *value, int hiddenDim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hiddenDim)
        return;

    float val = headOutput[idx];
    val = val * (1.0f / (1.0f + expf(-val)));
    headOutput[idx] = val * value[idx];
}
} // namespace piperlm::gpu
