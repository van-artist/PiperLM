#include <cmath>
#include <cassert>
#include <cstring>
#include <numeric>
#include <hip/hip_runtime.h>
#include <hipblas.h>
#include <iostream>
#include "backend.hpp"
#include "dcu_kernels.hpp"

#define HIP_CHECK(err)                                           \
    {                                                            \
        if (err != hipSuccess)                                   \
        {                                                        \
            fprintf(stderr, "HIP Error: %s in %s at line %d\n",  \
                    hipGetErrorString(err), __FILE__, __LINE__); \
            exit(-1);                                            \
        }                                                        \
    }

#define CHECK_HIPBLAS(expr)                                          \
    do                                                               \
    {                                                                \
        hipblasStatus_t _status = (expr);                            \
        if (_status != HIPBLAS_STATUS_SUCCESS)                       \
        {                                                            \
            std::cerr << "[hipBLAS] " << __FILE__ << ":" << __LINE__ \
                      << " status=" << _status << std::endl;         \
            exit(EXIT_FAILURE);                                      \
        }                                                            \
    } while (0)

CBackend::CBackend()
{
    for (size_t i = 0; i < 3; i++)
    {
        hipblasCreate(&handle_qkv[i]);
        hipStreamCreate(&stream_qkv[i]);
        hipblasSetStream(handles_qkv[i], streams[i]);
    }

    hipblasCreate(&handle_);
};

CBackend::~CBackend()
{
    for (size_t i = 0; i < 3; i++)
    {
        hipblasDestroy(handle_qkv[i]);
        hipStreamDestroy(stream_qkv[i]);
    }
    hipblasDestroy(handle_);
};

void CBackend::softmax(float *x, int n)
{
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    softmax_kernel<<<numBlocks, blockSize>>>(x, n);
}

void CBackend::matmul(float *o, float *x, float *w, int n, int d)
{
    if (n == 0 || d == 0)
        return;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto check_ptr = [](const char *name, void *p)
    {
        hipPointerAttribute_t attr;
        if (hipPointerGetAttributes(&attr, p) == hipSuccess)
            std::cerr << name << " isDevice=" << attr.memoryType << std::endl;
        else
            std::cerr << name << " hipPointerGetAttributes FAILED" << std::endl;
    };

    CHECK_HIPBLAS(
        hipblasSgemv(handle_, HIPBLAS_OP_T,
                     n, // rows of W  (原始)
                     d, // cols of W
                     &alpha,
                     w, n, // W in column-major, leading dim = n
                     x, 1, // x vector
                     &beta,
                     o, 1) // output
    );
}

// void CBackend::matmul(float *out, float *x, float *w, int n, int d)
// {
//     int threads = 256;
//     int blocks = (d + threads - 1) / threads;
//     row_gemv_kernel<<<blocks, threads>>>(w, x, out, n, d);
//
// }
void CBackend::rmsnorm(float *y, float *x, float *w, int n)
{
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    rmsnorm_kernel<<<numBlocks, blockSize>>>(y, x, w, n);
}

void CBackend::axpy(float *y, float *x, float factor, int dim)
{
    if (dim <= 0)
        return;

    if (x == y)
    {
        float scale = 1.0f + factor;
        CHECK_HIPBLAS(hipblasSscal(handle_, dim, &scale, y, 1));
    }
    else
    {
        CHECK_HIPBLAS(hipblasSaxpy(handle_, dim, &factor, x, 1, y, 1));
    }
}

void CBackend::dot(float *result, float *x1, float *x2, int dim)
{
    if (dim <= 0)
    {
        *result = 0.f;
        return;
    }

    CHECK_HIPBLAS(hipblasSdot(handle_, dim, x1, 1, x2, 1, result));
}
void CBackend::ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim)
{
    int blockSize = 256;
    int numBlocks = (dim + blockSize - 1) / blockSize;
    ropeEncoding_kernel<<<numBlocks, blockSize>>>(q, k, headSize, position, dim, kvDim);
}

void CBackend::gemvQkSeq(float *q, float *key, float *attentionScores, int pos, int kvDim, int headSize)
{
    int blockSize = 256;
    int numBlocks = (pos + blockSize - 1) / blockSize;
    gemvQkSeq_kernel<<<numBlocks, blockSize>>>(q, key, attentionScores, pos, kvDim, headSize);
}

void CBackend::weightedV(
    float *headOutput,
    float *value,
    float *attentionScores,
    int pos,
    int kvDim,
    int headSize)
{
    int threads = headSize < 256 ? headSize : 256;
    weightedV_elementwise_kernel<<<1, threads>>>(
        headOutput,
        value,
        attentionScores,
        pos,
        kvDim,
        headSize);
}

void CBackend::swiGLLUFunc(float *headOutput, float *value, int hiddenDim)
{
    int blockSize = 256;
    int numBlocks = (hiddenDim + blockSize - 1) / blockSize;
    swiGLLUFunc_kernel<<<numBlocks, blockSize>>>(headOutput, value, hiddenDim);
}

void CBackend::matmul_s(float *xout, float *x, float *w, int n, int d, size_t stream_index)
{
    if (n == 0 || d == 0)
        return;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto check_ptr = [](const char *name, void *p)
    {
        hipPointerAttribute_t attr;
        if (hipPointerGetAttributes(&attr, p) == hipSuccess)
            std::cerr << name << " isDevice=" << attr.memoryType << std::endl;
        else
            std::cerr << name << " hipPointerGetAttributes FAILED" << std::endl;
    };

    CHECK_HIPBLAS(
        hipblasSgemv(handle_qkv[stream_index], HIPBLAS_OP_T,
                     n, // rows of W  (原始)
                     d, // cols of W
                     &alpha,
                     w, n, // W in column-major, leading dim = n
                     x, 1, // x vector
                     &beta,
                     o, 1) // output
    );
}

void CBackend::multiHeadAttention(
    int pos,
    int seqLen,
    int nHeads,
    float *sq,
    float *satt,
    float *sxb,
    float *key_cache,
    float *value_cache,
    int kvDim,
    int kvMul,
    int headSize,
    int loff)
{
    const int threads = 64;
    hipLaunchKernelGGL(
        multi_head_attention_kernel,
        dim3(nHeads),
        dim3(threads),
        0,
        0,
        pos,
        seqLen,
        sq,
        satt,
        sxb,
        key_cache,
        value_cache,
        kvDim,
        kvMul,
        headSize,
        loff);
}