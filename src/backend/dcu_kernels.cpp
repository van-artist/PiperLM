#include "dcu_kernels.hpp"
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <cfloat>
#include <stdio.h>
#include <math.h>
#define BLOCK 64

#define CHECK_HIP_ERROR(err)                                                 \
    {                                                                        \
        if (err != hipSuccess)                                               \
        {                                                                    \
            std::cerr << "HIP Error: " << hipGetErrorString(err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(-1);                                                        \
        }                                                                    \
    }

using BlockReduceF = hipcub::BlockReduce<float, 256>;

const int num_threads_lrg = 1024;
const int num_threads_med = 256;

__device__ float find_max(const float *x, int size)
{
    float max_val = x[0];
    for (int i = 1; i < size; ++i)
    {
        max_val = fmaxf(max_val, x[i]);
    }
    return max_val;
}

__global__ void rmsnorm_kernel(float *y, const float *x, const float *w, int n)
{
    int tid = threadIdx.x;
    int step = blockDim.x;

    __shared__ typename hipcub::BlockReduce<float, 256>::TempStorage tmp;
    __shared__ float shared_sum;

    float local_acc = 0.0f;
    for (int i = tid; i < n; i += step) {
        float v = x[i];
        local_acc += v * v;
    }

    float block_sum = hipcub::BlockReduce<float, 256>(tmp).Sum(local_acc);
    if (tid == 0) {
        shared_sum = block_sum;
    }
    __syncthreads();

    float inv_norm = rsqrtf(shared_sum / n + 1e-5f);

    for (int i = tid; i < n; i += step) {
        y[i] = w[i] * x[i] * inv_norm;
    }
}

__global__ void axpy_kernel(float *y, float *x, float factor, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim)
        return; // 确保不越界

    // 每个线程计算 y[idx] += x[idx] * factor
    y[idx] += x[idx] * factor;
}

__global__ void ropeEncoding_kernel(
        float *q, float *k,
        int headSize, int position,
        int dim, int kvDim)
{
    // 让 thread 只跑偶数下标
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 >= dim) return;        // 越界保护（需要 i+1）

    int headDim = i % headSize;
    float freq = 1.0f / powf(10000.0f, headDim / (float)headSize);
    float theta = position * freq;
    float c = cosf(theta);
    float s = sinf(theta);

    // 先算出要处理哪条向量：0 -> q，1 -> k
    #pragma unroll
    for (int v = 0; v < 2; ++v) {
        // 只有前 kvDim 维同时旋转 q 和 k，后面的只旋转 q
        if (v == 1 && i >= kvDim) break;

        float *vec = (v == 0 ? q : k);
        float x0 = vec[i];
        float x1 = vec[i + 1];
        vec[i]     =  x0 * c - x1 * s;
        vec[i + 1] =  x0 * s + x1 * c;
    }
}


__global__ void gemvQkSeq_kernel(float *q, float *key, float *attentionScores, int pos, int kvDim, int headSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > pos)
        return; // 确保不越界

    float *k = key + idx * kvDim;
    float score = 0.0f;

    // 计算 q 和 k 的点积
    for (int i = 0; i < headSize; ++i)
    {
        score += q[i] * k[i];
    }

    score /= sqrtf((float)headSize);
    attentionScores[idx] = score;
}

 __global__ void weightedV_elementwise_kernel(
    float * __restrict__ headOutput,    // size = headSize
    const float * __restrict__ value,   // size = (pos+1)*kvDim
    const float * __restrict__ att,     // size = pos+1
    int pos,       // 当前时间步 index
    int kvDim,     // value 每个 time-step 的 stride
    int headSize   // 输出向量的维度
) {
    // 线程 i 负责 headOutput[i]
    int i = threadIdx.x;
    if (i >= headSize) return;

    float sum = 0.0f;
    // 累加所有 time-step
    for (int t = 0; t <= pos; ++t) {
        sum += att[t] * value[t * kvDim + i];
    }
    headOutput[i] = sum;
}



__global__ void swiGLLUFunc_kernel(float *headOutput, float *value, int hiddenDim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= hiddenDim)
        return; // 确保不越界

    // 对 headOutput 和 value 执行 SWiGLU 函数
    float val = headOutput[idx];
    val = val * (1.0f / (1.0f + expf(-val)));
    headOutput[idx] = val * value[idx];
}


__global__ void row_gemv_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float*       __restrict__ y,
    int n, int d)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= d) return;

    const float* w_row = W + row * n;
    float acc = 0.f;
    #pragma unroll 4
    for (int j = 0; j < n; ++j)
        acc += w_row[j] * x[j];

    y[row] = acc;
}

template<int BS>
__device__ void softmax_kernel(float *x, int size)
{
    int tid  = threadIdx.x;
    int step = BS;
    float local_max = -FLT_MAX;
    for (int i = tid; i < size; i += step)
        local_max = fmaxf(local_max, x[i]);

    using BlockReduce = hipcub::BlockReduce<float, BS>;
    __shared__ typename BlockReduce::TempStorage temp;
    __shared__ float max_val;
    __shared__ float sum_val;

    float blk_max = BlockReduce(temp).Reduce(local_max, hipcub::Max());
    if (tid == 0) max_val = blk_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int i = tid; i < size; i += step) {
        float e = __expf(x[i] - max_val);
        x[i] = e;
        local_sum += e;
    }

    float blk_sum = BlockReduce(temp).Sum(local_sum);
    if (tid == 0) sum_val = blk_sum;
    __syncthreads();

    float inv_sum = 1.f / (sum_val + 1e-12f);
    for (int i = tid; i < size; i += step)
        x[i] *= inv_sum;
}

__global__ void multi_head_attention_kernel(
    int pos,
    int seq_len,
    float *sq,
    float *satt,
    float *sxb,
    float *key_cache,
    float *value_cache,
    int kv_dim,
    int kv_mul,
    int head_size,
    int loff)
{
    extern __shared__ float q_shared[];
    int h    = blockIdx.x;
    int tid  = threadIdx.x;
    int step = BLOCK;

    float *Q   = sq   + h * head_size;
    float *att = satt + h * seq_len;
    float *O   = sxb  + h * head_size;

    for (int i = tid; i < head_size; i += step)
        q_shared[i] = Q[i];
    __syncthreads();

    for (int t = tid; t <= pos; t += step) {
        int base = loff + t * kv_dim + (h / kv_mul) * head_size;
        float dot = 0.f;
        for (int i = 0; i < head_size; ++i)
            dot += q_shared[i] * key_cache[base + i];
        att[t] = dot * rsqrtf((float)head_size);
    }
    __syncthreads();

    softmax_kernel<BLOCK>(att, pos + 1);
    __syncthreads();

    for (int i = tid; i < head_size; i += step) {
        float v_acc = 0.f;
        for (int t = 0; t <= pos; ++t) {
            int base = loff + t * kv_dim + (h / kv_mul) * head_size;
            v_acc += att[t] * value_cache[base + i];
        }
        O[i] = v_acc;
    }
}

__global__ void flash_attention_kernel(
    const float* Q, const float* K, const float* V, const int N, const int d,
    const int numHeads, const int kvDim, const int headSize, const int pos,
    const float softmax_scale, float* O, float* attentionScores, 
    float* keyCache, float* valueCache) {

    int tx = threadIdx.x;
    int bx = blockIdx.x;
    int by = blockIdx.y;

    int qkv_offset = (bx * gridDim.y * N * d) + (by * N * d);
    int lm_offset = (bx * gridDim.y * N) + (by * N);

    extern __shared__ float sram[];
    int tile_size = kvDim;
    float* Qi = sram;    // Q tensor
    float* Kj = &sram[tile_size];  // K tensor
    float* Vj = &sram[tile_size * 2];  // V tensor
    float* S  = &sram[tile_size * 3];  // Attention scores

    // Load Q, K, V tensors
    for (int i = 0; i < numHeads; i++) {
        for (int x = 0; x < headSize; x++) {
            Qi[(tx * headSize) + x] = Q[qkv_offset + (tile_size * i) + (tx * headSize) + x];
            Kj[(tx * headSize) + x] = K[qkv_offset + (tile_size * i) + (tx * headSize) + x];
            Vj[(tx * headSize) + x] = V[qkv_offset + (tile_size * i) + (tx * headSize) + x];
        }
        __syncthreads();

        // Compute attention scores (QK^T)
        float row_m = -INFINITY;
        for (int y = 0; y < kvDim; y++) {
            float sum = 0;
            for (int x = 0; x < headSize; x++) {
                sum += Qi[(tx * headSize) + x] * Kj[(y * headSize) + x];
            }
            sum *= softmax_scale;
            S[(kvDim * tx) + y] = sum;
            row_m = fmaxf(row_m, sum);
        }

        // Apply softmax on scores
        float row_l = 0;
        for (int y = 0; y < kvDim; y++) {
            S[(kvDim * tx) + y] = __expf(S[(kvDim * tx) + y] - row_m);
            row_l += S[(kvDim * tx) + y];
        }

        // Store attention scores
        attentionScores[qkv_offset + tx] = row_l;

        // Weighted sum of values (V)
        float pv = 0;
        for (int y = 0; y < kvDim; y++) {
            pv += S[(kvDim * tx) + y] * Vj[(y * headSize) + tx];
        }

        O[qkv_offset + tx] = pv / row_l;
        __syncthreads();
    }
}