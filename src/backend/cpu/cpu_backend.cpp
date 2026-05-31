#include "cpu_backend.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>

#ifdef PIPER_CPU_USE_CBLAS
#ifdef PIPER_CPU_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

namespace
{
void softmax(float *values, int size)
{
    float maxValue = -FLT_MAX;
    for (int i = 0; i < size; ++i)
    {
        maxValue = std::fmax(maxValue, values[i]);
    }

    float sum = 0.0f;
    for (int i = 0; i < size; ++i)
    {
        values[i] = std::exp(values[i] - maxValue);
        sum += values[i];
    }

    const float invSum = 1.0f / (sum + 1e-12f);
    for (int i = 0; i < size; ++i)
    {
        values[i] *= invSum;
    }
}
}

void CpuBackend::matmul(float *out, float *x, float *w, int n, int d)
{
#ifdef PIPER_CPU_USE_CBLAS
    cblas_sgemv(CblasRowMajor,
                CblasNoTrans,
                d,
                n,
                1.0f,
                w,
                n,
                x,
                1,
                0.0f,
                out,
                1);
#else
    for (int row = 0; row < d; ++row)
    {
        float sum = 0.0f;
        const float *wRow = w + row * n;
        for (int col = 0; col < n; ++col)
        {
            sum += wRow[col] * x[col];
        }
        out[row] = sum;
    }
#endif
}

void CpuBackend::rmsnorm(float *out, float *x, float *weight, int size)
{
    float sum = 0.0f;
    for (int i = 0; i < size; ++i)
    {
        sum += x[i] * x[i];
    }

    const float invNorm = 1.0f / std::sqrt(sum / size + 1e-5f);
    for (int i = 0; i < size; ++i)
    {
        out[i] = weight[i] * x[i] * invNorm;
    }
}

void CpuBackend::axpy(float *y, float *x, float factor, int dim)
{
#ifdef PIPER_CPU_USE_CBLAS
    cblas_saxpy(dim, factor, x, 1, y, 1);
#else
    for (int i = 0; i < dim; ++i)
    {
        y[i] += factor * x[i];
    }
#endif
}

void CpuBackend::dot(float *result, float *x1, float *x2, int dim)
{
#ifdef PIPER_CPU_USE_CBLAS
    *result = cblas_sdot(dim, x1, 1, x2, 1);
#else
    float sum = 0.0f;
    for (int i = 0; i < dim; ++i)
    {
        sum += x1[i] * x2[i];
    }
    *result = sum;
#endif
}

void CpuBackend::ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim)
{
    for (int i = 0; i + 1 < dim; i += 2)
    {
        const int headDim = i % headSize;
        const float freq = 1.0f / std::pow(10000.0f, headDim / static_cast<float>(headSize));
        const float theta = position * freq;
        const float c = std::cos(theta);
        const float s = std::sin(theta);

        float q0 = q[i];
        float q1 = q[i + 1];
        q[i] = q0 * c - q1 * s;
        q[i + 1] = q0 * s + q1 * c;

        if (i + 1 < kvDim)
        {
            float k0 = k[i];
            float k1 = k[i + 1];
            k[i] = k0 * c - k1 * s;
            k[i + 1] = k0 * s + k1 * c;
        }
    }
}

void CpuBackend::gemvQkSeq(float *q, float *key, float *att, int pos, int kvDim, int headSize)
{
    for (int t = 0; t <= pos; ++t)
    {
        const float *k = key + t * kvDim;
        float score = 0.0f;
        for (int i = 0; i < headSize; ++i)
        {
            score += q[i] * k[i];
        }
        att[t] = score / std::sqrt(static_cast<float>(headSize));
    }
}

void CpuBackend::weightedV(float *out, float *value, float *att, int pos, int kvDim, int headSize)
{
    for (int i = 0; i < headSize; ++i)
    {
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t)
        {
            sum += att[t] * value[t * kvDim + i];
        }
        out[i] = sum;
    }
}

void CpuBackend::swiGLLU(float *hidden, float *value, int hiddenDim)
{
    for (int i = 0; i < hiddenDim; ++i)
    {
        const float val = hidden[i];
        hidden[i] = val * (1.0f / (1.0f + std::exp(-val))) * value[i];
    }
}

void CpuBackend::copyLogitsToHost(float *dst, const float *src, size_t bytes)
{
    std::memcpy(dst, src, bytes);
}

void CpuBackend::multiHeadAttention(
    int pos,
    int seqLen,
    int nHeads,
    float *sq,
    float *satt,
    float *sxb,
    float *keyCache,
    float *valueCache,
    int kvDim,
    int kvMul,
    int headSize,
    int loff)
{
    for (int h = 0; h < nHeads; ++h)
    {
        float *q = sq + h * headSize;
        float *att = satt + h * seqLen;
        float *out = sxb + h * headSize;

        for (int t = 0; t <= pos; ++t)
        {
            const int base = loff + t * kvDim + (h / kvMul) * headSize;
            float score = 0.0f;
            for (int i = 0; i < headSize; ++i)
            {
                score += q[i] * keyCache[base + i];
            }
            att[t] = score / std::sqrt(static_cast<float>(headSize));
        }

        softmax(att, pos + 1);

        for (int i = 0; i < headSize; ++i)
        {
            float sum = 0.0f;
            for (int t = 0; t <= pos; ++t)
            {
                const int base = loff + t * kvDim + (h / kvMul) * headSize;
                sum += att[t] * valueCache[base + i];
            }
            out[i] = sum;
        }
    }
}
