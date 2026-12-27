#include <hip/hip_runtime.h>
#include <utils.hpp>
#include <cfloat>
#include <kernels/sampling_kernels.hpp>

static __global__ void argmax_bf16_kernel(const bf16 *__restrict__ logits,
                                          int V,
                                          int *__restrict__ out_id)
{
    extern __shared__ unsigned char smem[];
    float *svals = reinterpret_cast<float *>(smem);
    int *sidx = reinterpret_cast<int *>(svals + blockDim.x);

    int tid = threadIdx.x;
    float best = -FLT_MAX;
    int best_i = -1;

    for (int i = tid; i < V; i += blockDim.x)
    {
        float v = __bfloat162float(logits[i]);
        if (v > best)
        {
            best = v;
            best_i = i;
        }
    }

    svals[tid] = best;
    sidx[tid] = best_i;
    __syncthreads();

    for (int off = blockDim.x >> 1; off > 0; off >>= 1)
    {
        if (tid < off)
        {
            if (svals[tid + off] > svals[tid])
            {
                svals[tid] = svals[tid + off];
                sidx[tid] = sidx[tid + off];
            }
        }
        __syncthreads();
    }

    if (tid == 0)
        *out_id = sidx[0];
}

void launch_greedy_sampling(const bf16 *logits_V,
                            int V,
                            int *out_id_dev,
                            hipStream_t stream)
{
    const int threads = 256;
    const int shmem = threads * (int)(sizeof(float) + sizeof(int));
    hipLaunchKernelGGL(argmax_bf16_kernel, dim3(1), dim3(threads), shmem, stream,
                       logits_V, V, out_id_dev);
}