#pragma once

namespace piperlm::gpu {
__global__ void row_gemv_kernel(
    const float *__restrict__ W,
    const float *__restrict__ x,
    float *__restrict__ y,
    int n, int d)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= d)
        return;

    const float *w_row = W + row * n;
    float acc = 0.f;
#pragma unroll 4
    for (int j = 0; j < n; ++j)
        acc += w_row[j] * x[j];

    y[row] = acc;
}
} // namespace piperlm::gpu
