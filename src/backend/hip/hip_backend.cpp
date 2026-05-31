#include <cmath>
#include <cassert>
#include <cstring>
#include <cstdlib>
#include <numeric>
#include <hip/hip_runtime.h>
#include <hipblas.h>
#include <iostream>
#include "../../common/hip_check.hpp"
#include "../../device/device.hpp"
#include "hip_backend.hpp"
#include "hip_kernels.hpp"

CHipBackend::CHipBackend()
{
    HIPBLAS_CHECK(hipblasCreate(&handle_));
    Device::malloc(&d_rms_sum, 1);
}

CHipBackend::~CHipBackend()
{
    Device::free(d_rms_sum);
    HIPBLAS_CHECK(hipblasDestroy(handle_));
}

void CHipBackend::matmul(float *o, float *x, float *w, int n, int d)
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

    HIPBLAS_CHECK(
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

void CHipBackend::rmsnorm(float *o, float *x, float *weight, int size)
{
    int threads = 256;
    int blocks = 1;
    rmsnorm_kernel<<<blocks, threads>>>(o, x, weight, size);
}

void CHipBackend::axpy(float *y, float *x, float factor, int dim)
{
    if (dim <= 0)
        return;

    if (x == y)
    {
        float scale = 1.0f + factor;
        HIPBLAS_CHECK(hipblasSscal(handle_, dim, &scale, y, 1));
    }
    else
    {
        HIPBLAS_CHECK(hipblasSaxpy(handle_, dim, &factor, x, 1, y, 1));
    }
}

void CHipBackend::dot(float *result, float *x1, float *x2, int dim)
{
    if (dim <= 0)
    {
        *result = 0.f;
        return;
    }

    HIPBLAS_CHECK(hipblasSdot(handle_, dim, x1, 1, x2, 1, result));
}
void CHipBackend::ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim)
{
    int blockSize = 256;
    int numBlocks = (dim + blockSize - 1) / blockSize;
    ropeEncoding_kernel<<<numBlocks, blockSize>>>(q, k, headSize, position, dim, kvDim);
}

void CHipBackend::gemvQkSeq(float *q, float *key, float *attentionScores, int pos, int kvDim, int headSize)
{
    int blockSize = 256;
    int numBlocks = (pos + blockSize - 1) / blockSize;
    gemvQkSeq_kernel<<<numBlocks, blockSize>>>(q, key, attentionScores, pos, kvDim, headSize);
}

void CHipBackend::weightedV(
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

void CHipBackend::swiGLLU(float *headOutput, float *value, int hiddenDim)
{
    int blockSize = 256;
    int numBlocks = (hiddenDim + blockSize - 1) / blockSize;
    swiGLLU_kernel<<<numBlocks, blockSize>>>(headOutput, value, hiddenDim);
}

void CHipBackend::copyLogitsToHost(float *dst, const float *src, size_t bytes)
{
    Device::copy(dst, src, bytes, DeviceCopyKind::DeviceToHost);
}

void CHipBackend::multiHeadAttention(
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
