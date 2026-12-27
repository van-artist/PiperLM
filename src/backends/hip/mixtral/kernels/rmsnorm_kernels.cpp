#include <hip/hip_runtime.h>
#include <utils/utils.hpp>
#include <hipcub/hipcub.hpp>
#include <kernels/rmsnorm_kernels.hpp>

#ifndef RMSNORM_THREADS
#define RMSNORM_THREADS 256
#endif

__global__ void rmsnorm_kernels(bf16 *y,
                                const bf16 *x,
                                const bf16 *w,
                                int n)
{
    int tid = threadIdx.x;
    int step = blockDim.x;
    __shared__ typename hipcub::BlockReduce<float, RMSNORM_THREADS>::TempStorage tmp;
    __shared__ float shared_sum;
    float local_acc = 0.f;
    for (int i = tid; i < n; i += step)
        local_acc += __bfloat162float(x[i]) * __bfloat162float(x[i]);
    float block_sum = hipcub::BlockReduce<float, RMSNORM_THREADS>(tmp).Sum(local_acc);
    if (tid == 0)
        shared_sum = block_sum;
    __syncthreads();
    float inv_norm = rsqrtf(shared_sum / n + 1e-5f);
    for (int i = tid; i < n; i += step)
        y[i] = __float2bfloat16(__bfloat162float(w[i]) * __bfloat162float(x[i]) * inv_norm);
}

__global__ void rmsnorm_kernels_batch(bf16 *__restrict__ y,
                                      const bf16 *__restrict__ x,
                                      const bf16 *__restrict__ w,
                                      int n, int batch_size)
{
    int b = blockIdx.x;
    if (b >= batch_size)
        return;

    int tid = threadIdx.x;

    __shared__ typename hipcub::BlockReduce<float, RMSNORM_THREADS>::TempStorage reduce_storage;
    __shared__ float shared_sum;

    const size_t base = (size_t)b * (size_t)n;

    float local_acc = 0.f;
    for (int i = tid; i < n; i += blockDim.x)
    {
        float vx = __bfloat162float(x[base + i]);
        local_acc += vx * vx;
    }

    float sum = hipcub::BlockReduce<float, RMSNORM_THREADS>(reduce_storage).Sum(local_acc);
    if (tid == 0)
        shared_sum = sum;
    __syncthreads();

    float inv_norm = rsqrtf(shared_sum / n + 1e-5f);

    for (int i = tid; i < n; i += blockDim.x)
    {
        float wi = __bfloat162float(w[i]);
        float xi = __bfloat162float(x[base + i]);
        y[base + i] = __float2bfloat16(wi * xi * inv_norm);
    }
}

void launch_rmsnorm(bf16 *y, const bf16 *x, const bf16 *w, int n, hipStream_t stream)
{
    if (n <= 0)
        return;
#ifndef RMSNORM_THREADS
#define RMSNORM_THREADS 256
#endif
    hipLaunchKernelGGL(rmsnorm_kernels, dim3(1), dim3(RMSNORM_THREADS), 0, stream,
                       y, x, w, n);
}

void launch_rmsnorm_batch(bf16 *y, const bf16 *x, const bf16 *w, int n, int batch_size, hipStream_t stream)
{
    if (n <= 0 || batch_size <= 0)
        return;
#ifndef RMSNORM_THREADS
#define RMSNORM_THREADS 256
#endif
    hipLaunchKernelGGL(rmsnorm_kernels_batch, dim3(batch_size), dim3(RMSNORM_THREADS), 0, stream,
                       y, x, w, n, batch_size);
}