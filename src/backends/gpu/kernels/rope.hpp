#pragma once

namespace piperlm::gpu {
__global__ void ropeEncoding_kernel(
    float *q, float *k,
    int headSize, int position,
    int dim, int kvDim)
{
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 >= dim)
        return;

    int headDim = i % headSize;
    float freq = 1.0f / powf(10000.0f, headDim / (float)headSize);
    float theta = position * freq;
    float c = cosf(theta);
    float s = sinf(theta);

#pragma unroll
    for (int v = 0; v < 2; ++v)
    {
        // 只有前 kvDim 维同时旋转 q 和 k，后面的只旋转 q
        if (v == 1 && i >= kvDim)
            break;

        float *vec = (v == 0 ? q : k);
        float x0 = vec[i];
        float x1 = vec[i + 1];
        vec[i] = x0 * c - x1 * s;
        vec[i + 1] = x0 * s + x1 * c;
    }
}
} // namespace piperlm::gpu
