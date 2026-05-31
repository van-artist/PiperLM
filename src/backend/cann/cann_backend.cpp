#include "cann_backend.hpp"

#include <cfloat>
#include <cmath>
#include <vector>

#include "../../device/device.hpp"

namespace
{
std::vector<float> copyDeviceToHost(const float *src, size_t count)
{
    std::vector<float> host(count);
    if (count > 0)
    {
        Device::copy(host.data(), src, count * sizeof(float), DeviceCopyKind::DeviceToHost);
    }
    return host;
}

void copyHostToDevice(float *dst, const std::vector<float> &src)
{
    if (!src.empty())
    {
        Device::copy(dst, src.data(), src.size() * sizeof(float), DeviceCopyKind::HostToDevice);
    }
}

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

void CannBackend::matmul(float *out, float *x, float *w, int n, int d)
{
    const std::vector<float> hx = copyDeviceToHost(x, n);
    const std::vector<float> hw = copyDeviceToHost(w, static_cast<size_t>(n) * d);
    std::vector<float> hout(d);

    for (int row = 0; row < d; ++row)
    {
        float sum = 0.0f;
        const float *wRow = hw.data() + row * n;
        for (int col = 0; col < n; ++col)
        {
            sum += wRow[col] * hx[col];
        }
        hout[row] = sum;
    }

    copyHostToDevice(out, hout);
}

void CannBackend::rmsnorm(float *out, float *x, float *weight, int size)
{
    const std::vector<float> hx = copyDeviceToHost(x, size);
    const std::vector<float> hweight = copyDeviceToHost(weight, size);
    std::vector<float> hout(size);

    float sum = 0.0f;
    for (int i = 0; i < size; ++i)
    {
        sum += hx[i] * hx[i];
    }

    const float invNorm = 1.0f / std::sqrt(sum / size + 1e-5f);
    for (int i = 0; i < size; ++i)
    {
        hout[i] = hweight[i] * hx[i] * invNorm;
    }

    copyHostToDevice(out, hout);
}

void CannBackend::axpy(float *y, float *x, float factor, int dim)
{
    std::vector<float> hy = copyDeviceToHost(y, dim);
    const std::vector<float> hx = copyDeviceToHost(x, dim);

    for (int i = 0; i < dim; ++i)
    {
        hy[i] += factor * hx[i];
    }

    copyHostToDevice(y, hy);
}

void CannBackend::dot(float *result, float *x1, float *x2, int dim)
{
    const std::vector<float> hx1 = copyDeviceToHost(x1, dim);
    const std::vector<float> hx2 = copyDeviceToHost(x2, dim);

    float sum = 0.0f;
    for (int i = 0; i < dim; ++i)
    {
        sum += hx1[i] * hx2[i];
    }

    Device::copy(result, &sum, sizeof(float), DeviceCopyKind::HostToDevice);
}

void CannBackend::ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim)
{
    std::vector<float> hq = copyDeviceToHost(q, dim);
    std::vector<float> hk = copyDeviceToHost(k, kvDim);

    for (int i = 0; i + 1 < dim; i += 2)
    {
        const int headDim = i % headSize;
        const float freq = 1.0f / std::pow(10000.0f, headDim / static_cast<float>(headSize));
        const float theta = position * freq;
        const float c = std::cos(theta);
        const float s = std::sin(theta);

        const float q0 = hq[i];
        const float q1 = hq[i + 1];
        hq[i] = q0 * c - q1 * s;
        hq[i + 1] = q0 * s + q1 * c;

        if (i + 1 < kvDim)
        {
            const float k0 = hk[i];
            const float k1 = hk[i + 1];
            hk[i] = k0 * c - k1 * s;
            hk[i + 1] = k0 * s + k1 * c;
        }
    }

    copyHostToDevice(q, hq);
    copyHostToDevice(k, hk);
}

void CannBackend::gemvQkSeq(float *q, float *key, float *att, int pos, int kvDim, int headSize)
{
    const std::vector<float> hq = copyDeviceToHost(q, headSize);
    const std::vector<float> hkey = copyDeviceToHost(key, static_cast<size_t>(pos + 1) * kvDim);
    std::vector<float> hatt = copyDeviceToHost(att, pos + 1);

    for (int t = 0; t <= pos; ++t)
    {
        const float *hk = hkey.data() + t * kvDim;
        float score = 0.0f;
        for (int i = 0; i < headSize; ++i)
        {
            score += hq[i] * hk[i];
        }
        hatt[t] = score / std::sqrt(static_cast<float>(headSize));
    }

    copyHostToDevice(att, hatt);
}

void CannBackend::weightedV(float *out, float *value, float *att, int pos, int kvDim, int headSize)
{
    const std::vector<float> hvalue = copyDeviceToHost(value, static_cast<size_t>(pos + 1) * kvDim);
    const std::vector<float> hatt = copyDeviceToHost(att, pos + 1);
    std::vector<float> hout(headSize);

    for (int i = 0; i < headSize; ++i)
    {
        float sum = 0.0f;
        for (int t = 0; t <= pos; ++t)
        {
            sum += hatt[t] * hvalue[t * kvDim + i];
        }
        hout[i] = sum;
    }

    copyHostToDevice(out, hout);
}

void CannBackend::swiGLLU(float *hidden, float *value, int hiddenDim)
{
    std::vector<float> hhidden = copyDeviceToHost(hidden, hiddenDim);
    const std::vector<float> hvalue = copyDeviceToHost(value, hiddenDim);

    for (int i = 0; i < hiddenDim; ++i)
    {
        const float val = hhidden[i];
        hhidden[i] = val * (1.0f / (1.0f + std::exp(-val))) * hvalue[i];
    }

    copyHostToDevice(hidden, hhidden);
}

void CannBackend::copyLogitsToHost(float *dst, const float *src, size_t bytes)
{
    Device::copy(dst, src, bytes, DeviceCopyKind::DeviceToHost);
}

void CannBackend::multiHeadAttention(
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
    const std::vector<float> hsq = copyDeviceToHost(sq, static_cast<size_t>(nHeads) * headSize);
    std::vector<float> hsatt = copyDeviceToHost(satt, static_cast<size_t>(nHeads) * seqLen);
    std::vector<float> hsxb = copyDeviceToHost(sxb, static_cast<size_t>(nHeads) * headSize);

    const size_t cacheCount = static_cast<size_t>(loff) + static_cast<size_t>(pos + 1) * kvDim;
    const std::vector<float> hkeyCache = copyDeviceToHost(keyCache, cacheCount);
    const std::vector<float> hvalueCache = copyDeviceToHost(valueCache, cacheCount);

    for (int h = 0; h < nHeads; ++h)
    {
        const float *q = hsq.data() + h * headSize;
        float *att = hsatt.data() + h * seqLen;
        float *out = hsxb.data() + h * headSize;

        for (int t = 0; t <= pos; ++t)
        {
            const int base = loff + t * kvDim + (h / kvMul) * headSize;
            float score = 0.0f;
            for (int i = 0; i < headSize; ++i)
            {
                score += q[i] * hkeyCache[base + i];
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
                sum += att[t] * hvalueCache[base + i];
            }
            out[i] = sum;
        }
    }

    copyHostToDevice(satt, hsatt);
    copyHostToDevice(sxb, hsxb);
}
