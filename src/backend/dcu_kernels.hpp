#pragma once
#include <hip/hip_runtime.h>

__global__ void row_gemv_kernel( const float* __restrict__ W,
                                 const float* __restrict__ x,
                                 float*       __restrict__ y,
                                 int n, int d );
__global__ void axpy_kernel(float *y, float *x, float factor, int dim);
__global__ void ropeEncoding_kernel(float *q, float *k, int headSize, int position, int dim, int kvDim);
__global__ void gemvQkSeq_kernel(float *q, float *key, float *attentionScores, int pos, int kvDim, int headSize);
__global__ void weightedV_elementwise_kernel(
    float * __restrict__ headOutput,   
    const float * __restrict__ value,   
    const float * __restrict__ att,  
    int pos,    
    int kvDim,    
    int headSize  
);
__global__ void swiGLLUFunc_kernel(float *headOutput, float *value, int hiddenDim);
__global__ void fused_mha_kernel(
    const float* __restrict__  q,          // [ numHeads * headSize ]
    const float* __restrict__  k_cache,    // [ seqLen * kvDim ]
    const float* __restrict__  v_cache,    // [ seqLen * kvDim ]
    float* __restrict__        out,        // [ numHeads * headSize ]
    int                        pos,        // 当前生成位置 (0-based)
    int                        seqLen,     // 最大序列长度
    int                        kvDim,      // 每步 KV cache 跨步
    int                        kvMul,      // numHeads / numKvHeads
    int                        headSize);   // 每个 head 的维度

__device__ void softmax_kernel(float *att, int len);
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
    int loff
);
__global__ void rmsnorm_kernel(float *y, const float *x, const float *w, int n);
__global__ void flash_attention_kernel(
    const float* Q, const float* K, const float* V, const int N, const int d,
    const int numHeads, const int kvDim, const int headSize, const int pos,
    const float softmax_scale, float* O, float* attentionScores, 
    float* keyCache, float* valueCache);