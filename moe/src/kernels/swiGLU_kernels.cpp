#include <hip/hip_runtime.h>
#include <utils/utils.hpp>
#include <math.h>
#include <kernels/swiGLU_kernels.hpp>

__global__ void swiGLU_kernels(bf16 *__restrict__ up,
                               const bf16 *__restrict__ gate,
                               int hiddenDim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hiddenDim)
        return;
    float u = __bfloat162float(up[i]);
    float g = __bfloat162float(gate[i]);
    float silu_g = g / (1.f + expf(-g));
    up[i] = __float2bfloat16(u * silu_g);
}

__global__ void swiGLU_kernels_batch(bf16 *__restrict__ up,
                                     const bf16 *__restrict__ gate,
                                     int hiddenDim, int batch_size)
{
    // 二维布局，block有x和y属性
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch_size || i >= hiddenDim)
        return;
    size_t idx = (size_t)b * (size_t)hiddenDim + (size_t)i;
    float u = __bfloat162float(up[idx]);
    float g = __bfloat162float(gate[idx]);
    float silu_g = g / (1.f + expf(-g));
    up[idx] = __float2bfloat16(u * silu_g);
}
__global__ void k_swiGLU_strided(bf16 *__restrict__ base,
                                 int Hloc, int cap, int K, int rowStride)
{
    int row = blockIdx.y;
    if (row >= K * cap)
        return;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Hloc)
        return;

    bf16 *rowBase = base + (size_t)row * (size_t)rowStride;
    bf16 *up = rowBase;
    bf16 *gate = rowBase + Hloc;

    float u = __bfloat162float(up[i]);
    float g = __bfloat162float(gate[i]);
    float s = g / (1.f + __expf(-g));
    up[i] = __float2bfloat16(u * s);
}
void launch_swiGLU(bf16 *up, const bf16 *gate, int hiddenDim, hipStream_t stream)
{
    if (hiddenDim <= 0)
        return;
    const int block = 256;
    const int grid = (hiddenDim + block - 1) / block;
    hipLaunchKernelGGL(swiGLU_kernels, dim3(grid), dim3(block), 0, stream,
                       up, gate, hiddenDim);
}

void launch_swiGLU_batch(bf16 *up, const bf16 *gate, int hiddenDim, int batch_size, hipStream_t stream)
{
    if (hiddenDim <= 0 || batch_size <= 0)
        return;
    const int block = 256;
    const int gridX = (hiddenDim + block - 1) / block;
    const int gridY = batch_size;
    hipLaunchKernelGGL(swiGLU_kernels_batch, dim3(gridX, gridY), dim3(block), 0, stream,
                       up, gate, hiddenDim, batch_size);
}

void launch_swiGLU_strided_batch(bf16 *base,
                                 int Hloc, int cap, int K,
                                 int rowStrideElems,
                                 hipStream_t stream)
{
    if (Hloc <= 0 || cap <= 0 || K <= 0)
        return;
    const int blk = 256;
    const int gx = (Hloc + blk - 1) / blk;
    const int gy = K * cap;
    hipLaunchKernelGGL(k_swiGLU_strided, dim3(gx, gy), dim3(blk), 0, stream,
                       base, Hloc, cap, K, rowStrideElems);
}
