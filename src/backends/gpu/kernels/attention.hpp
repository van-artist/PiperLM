#pragma once
#include "softmax.hpp"

namespace piperlm::gpu {
constexpr int attentionThreads = 64;

__global__ void gemvQkSeq_kernel(float *q, float *key, float *attentionScores, int pos, int kvDim, int headSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > pos)
        return;

    float *k = key + idx * kvDim;
    float score = 0.0f;

    for (int i = 0; i < headSize; ++i)
    {
        score += q[i] * k[i];
    }

    score /= sqrtf((float)headSize);
    attentionScores[idx] = score;
}

__global__ void weightedV_elementwise_kernel(
    float *__restrict__ headOutput,  // size = headSize
    const float *__restrict__ value, // size = (pos+1)*kvDim
    const float *__restrict__ att,   // size = pos+1
    int pos,
    int kvDim,
    int headSize
)
{
    int i = threadIdx.x;
    if (i >= headSize)
        return;

    float sum = 0.0f;
    for (int t = 0; t <= pos; ++t)
    {
        sum += att[t] * value[t * kvDim + i];
    }
    headOutput[i] = sum;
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
    int h = blockIdx.x;
    int tid = threadIdx.x;
    int step = attentionThreads;

    float *Q = sq + h * head_size;
    float *att = satt + h * seq_len;
    float *O = sxb + h * head_size;

    for (int i = tid; i < head_size; i += step)
        q_shared[i] = Q[i];
    __syncthreads();

    for (int t = tid; t <= pos; t += step)
    {
        int base = loff + t * kv_dim + (h / kv_mul) * head_size;
        float dot = 0.f;
        for (int i = 0; i < head_size; ++i)
            dot += q_shared[i] * key_cache[base + i];
        att[t] = dot * rsqrtf((float)head_size);
    }
    __syncthreads();

    softmax_kernel<attentionThreads>(att, pos + 1);
    __syncthreads();

    for (int i = tid; i < head_size; i += step)
    {
        float v_acc = 0.f;
        for (int t = 0; t <= pos; ++t)
        {
            int base = loff + t * kv_dim + (h / kv_mul) * head_size;
            v_acc += att[t] * value_cache[base + i];
        }
        O[i] = v_acc;
    }
}
} // namespace piperlm::gpu
