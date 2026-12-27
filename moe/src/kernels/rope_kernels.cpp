#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <kernels/rope_kernels.hpp>

__global__ void rope_kernels(bf16 *q, bf16 *k,
                             int batch_size, int head_num, int head_dim,
                             const float *cos_tab, const float *sin_tab,
                             int pos)
{
    const int half = head_dim >> 1;
    const int NH = batch_size * head_num;
    const int pairs_total = NH * half;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pairs_total)
        return;

    const int i = tid % half;
    const int t = tid / half;
    const int b = t / head_num;
    const int h = t % head_num;

    const float c = cos_tab[pos * half + i];
    const float s = sin_tab[pos * half + i];

    const int base = (b * head_num + h) * head_dim;
    const int j0 = i;
    const int j1 = i + half;

    if (q)
    {
        float x0 = __bfloat162float(q[base + j0]);
        float x1 = __bfloat162float(q[base + j1]);
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        q[base + j0] = __float2bfloat16(y0);
        q[base + j1] = __float2bfloat16(y1);
    }
    if (k)
    {
        float x0 = __bfloat162float(k[base + j0]);
        float x1 = __bfloat162float(k[base + j1]);
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        k[base + j0] = __float2bfloat16(y0);
        k[base + j1] = __float2bfloat16(y1);
    }
}

__global__ void rope_kernels_batch(bf16 *q, bf16 *k,
                                   int batch_size, int head_num, int head_dim,
                                   const float *cos_tab, const float *sin_tab,
                                   const int *pos_dev)
{
    const int half = head_dim >> 1;
    const int NH = batch_size * head_num;
    const int pairs_total = NH * half;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pairs_total)
        return;

    const int i = tid % half;
    const int t = tid / half;
    const int b = t / head_num;
    const int h = t % head_num;

    const int pos = pos_dev[b];
    const float c = cos_tab[pos * half + i];
    const float s = sin_tab[pos * half + i];

    const int base = (b * head_num + h) * head_dim;
    const int j0 = i;
    const int j1 = i + half;

    if (q)
    {
        float x0 = __bfloat162float(q[base + j0]);
        float x1 = __bfloat162float(q[base + j1]);
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        q[base + j0] = __float2bfloat16(y0);
        q[base + j1] = __float2bfloat16(y1);
    }
    if (k)
    {
        float x0 = __bfloat162float(k[base + j0]);
        float x1 = __bfloat162float(k[base + j1]);
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        k[base + j0] = __float2bfloat16(y0);
        k[base + j1] = __float2bfloat16(y1);
    }
}

__global__ void rope_kernels_fused(bf16 *qk,
                                   int batch_size, int total_head_dum, int head_dim,
                                   const float *cos_tab, const float *sin_tab,
                                   int pos)
{
    const int half = head_dim >> 1;
    const int NH = batch_size * total_head_dum;
    const int pairs_total = NH * half;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pairs_total)
        return;

    const int i = tid % half;
    const int t = tid / half;
    const int b = t / total_head_dum;
    const int h = t % total_head_dum;

    const float c = cos_tab[pos * half + i];
    const float s = sin_tab[pos * half + i];

    const int base = (b * total_head_dum + h) * head_dim;
    const int j0 = i;
    const int j1 = i + half;

    float x0 = __bfloat162float(qk[base + j0]);
    float x1 = __bfloat162float(qk[base + j1]);
    float y0 = x0 * c - x1 * s;
    float y1 = x0 * s + x1 * c;
    qk[base + j0] = __float2bfloat16(y0);
    qk[base + j1] = __float2bfloat16(y1);
}

__global__ void rope_kernels_fused_batch(bf16 *qk,
                                         int batch_size, int total_head_dum, int head_dim,
                                         const float *cos_tab, const float *sin_tab,
                                         const int *pos_dev)
{
    const int half = head_dim >> 1;
    const int NH = batch_size * total_head_dum;
    const int pairs_total = NH * half;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= pairs_total)
        return;

    const int i = tid % half;
    const int t = tid / half;
    const int b = t / total_head_dum;
    const int h = t % total_head_dum;

    const int pos = pos_dev[b];
    const float c = cos_tab[pos * half + i];
    const float s = sin_tab[pos * half + i];

    const int base = (b * total_head_dum + h) * head_dim;
    const int j0 = i;
    const int j1 = i + half;

    float x0 = __bfloat162float(qk[base + j0]);
    float x1 = __bfloat162float(qk[base + j1]);
    float y0 = x0 * c - x1 * s;
    float y1 = x0 * s + x1 * c;
    qk[base + j0] = __float2bfloat16(y0);
    qk[base + j1] = __float2bfloat16(y1);
}

void launch_rope(bf16 *q, bf16 *k,
                 int batch_size, int head_num, int head_dim,
                 const float *cos_tab, const float *sin_tab,
                 int pos,
                 hipStream_t stream)
{
    if (batch_size <= 0 || head_num <= 0 || head_dim <= 0)
        return;
    const int half = head_dim >> 1;
    const long long pairs_total = 1LL * batch_size * head_num * half;
    const int block = 256;
    const int grid = int((pairs_total + block - 1) / block);
    hipLaunchKernelGGL(rope_kernels, dim3(grid), dim3(block), 0, stream,
                       q, k, batch_size, head_num, head_dim, cos_tab, sin_tab, pos);
}

void launch_rope_batch(bf16 *q, bf16 *k,
                       int batch_size, int head_num, int head_dim,
                       const float *cos_tab, const float *sin_tab,
                       const int *pos_dev,
                       hipStream_t stream)
{
    if (batch_size <= 0 || head_num <= 0 || head_dim <= 0)
        return;
    const int half = head_dim >> 1;
    const long long pairs_total = 1LL * batch_size * head_num * half;
    const int block = 256;
    const int grid = int((pairs_total + block - 1) / block);
    hipLaunchKernelGGL(rope_kernels_batch, dim3(grid), dim3(block), 0, stream,
                       q, k, batch_size, head_num, head_dim, cos_tab, sin_tab, pos_dev);
}

void launch_rope_fused(bf16 *qk,
                       int batch_size, int total_head_num, int head_dim,
                       const float *cos_tab, const float *sin_tab,
                       int pos,
                       hipStream_t stream)
{
    if (batch_size <= 0 || total_head_num <= 0 || head_dim <= 0)
        return;
    const int half = head_dim >> 1;
    const long long pairs_total = 1LL * batch_size * total_head_num * half;
    const int block = 256;
    const int grid = int((pairs_total + block - 1) / block);
    hipLaunchKernelGGL(rope_kernels_fused, dim3(grid), dim3(block), 0, stream,
                       qk, batch_size, total_head_num, head_dim, cos_tab, sin_tab, pos);
}

void launch_rope_fused_batch(bf16 *qk,
                             int batch_size, int total_head_num, int head_dim,
                             const float *cos_tab, const float *sin_tab,
                             const int *pos_dev,
                             hipStream_t stream)
{
    if (batch_size <= 0 || total_head_num <= 0 || head_dim <= 0)
        return;
    const int half = head_dim >> 1;
    const long long pairs_total = 1LL * batch_size * total_head_num * half;
    const int block = 256;
    const int grid = int((pairs_total + block - 1) / block);
    hipLaunchKernelGGL(rope_kernels_fused_batch, dim3(grid), dim3(block), 0, stream,
                       qk, batch_size, total_head_num, head_dim, cos_tab, sin_tab, pos_dev);
}