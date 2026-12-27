#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <kernels/axpy_kernels.hpp>

__global__ void axpy_bf16_kernels(bf16 *__restrict__ y, const bf16 *__restrict__ x, float a, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        float yi = __bfloat162float(y[i]);
        float xi = __bfloat162float(x[i]);
        y[i] = __float2bfloat16(yi + a * xi);
    }
}

void launch_axpy_bf16(bf16 *y, const bf16 *x, float a, int n, hipStream_t stream)
{
    if (n <= 0)
        return;
    const int block = 256;
    const int grid = (n + block - 1) / block;
    hipLaunchKernelGGL(axpy_bf16_kernels, dim3(grid), dim3(block), 0, stream, y, x, a, n);
}

static __device__ __forceinline__ void axpy_row(
    bf16 *__restrict__ dst, const bf16 *__restrict__ src,
    float a, int D, int tid, int nthreads)
{
    for (int d = tid; d < D; d += nthreads)
    {
        float y = __bfloat162float(dst[d]);
        float x = __bfloat162float(src[d]);
        dst[d] = __float2bfloat16(y + a * x);
    }
}

static __global__ void k_scatter_axpy_bf16_token(
    const bf16 *__restrict__ OeK_base, int cap, int D, int K,
    const PackedRow *__restrict__ packed_rows,
    const bf16 *__restrict__ packed_weight,
    int batch_size, const int *__restrict__ e2k,
    bf16 *__restrict__ Oaccum)
{
    int b = blockIdx.y;
    if (b >= batch_size)
        return;

    int tid = threadIdx.x;
    int nth = blockDim.x;

    int j0 = (b << 1) + 0;
    int j1 = (b << 1) + 1;

    bf16 *dst = Oaccum + (size_t)b * (size_t)D;

    PackedRow r0 = packed_rows[j0];
    if (r0.token >= 0)
    {
        int k = e2k[r0.expert];
        if (k >= 0 && k < K)
        {
            const bf16 *src0 = OeK_base + ((size_t)k * cap + r0.slot) * (size_t)D;
            float a0 = __bfloat162float(packed_weight[j0]);
            axpy_row(dst, src0, a0, D, tid, nth);
        }
    }

    PackedRow r1 = packed_rows[j1];
    if (r1.token >= 0)
    {
        int k = e2k[r1.expert];
        if (k >= 0 && k < K)
        {
            const bf16 *src1 = OeK_base + ((size_t)k * cap + r1.slot) * (size_t)D;
            float a1 = __bfloat162float(packed_weight[j1]);
            axpy_row(dst, src1, a1, D, tid, nth);
        }
    }
}

void launch_scatter_axpy_bf16(const bf16 *OeK_base,
                              int cap, int D, int K,
                              const PackedRow *packed_rows,
                              const bf16 *packed_weight,
                              int batch_size, const int *e2k,
                              bf16 *O_accum,
                              hipStream_t stream)
{
    dim3 grid((unsigned)1, (unsigned)batch_size);
    dim3 block(256);
    hipLaunchKernelGGL(k_scatter_axpy_bf16_token, grid, block, 0, stream,
                       OeK_base, cap, D, K,
                       packed_rows, packed_weight,
                       batch_size, e2k, O_accum);
}
