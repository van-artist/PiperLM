#include <piperlm/backend.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace {
class CpuBackend final : public CBackend {
public:
    Buffer allocate(size_t count) override {
        return {new float[count], [](float *p) { delete[] p; }};
    }
    void copy(float *dst, const float *src, size_t n) override { std::copy_n(src, n, dst); }
    void upload(float *dst, const float *src, size_t n) override { copy(dst, src, n); }
    void download(float *dst, const float *src, size_t n) override { copy(dst, src, n); }

    void matmul(float *out, float *x, float *w, int n, int d) override {
        for (int i = 0; i < d; ++i)
            out[i] = std::inner_product(x, x + n, w + size_t(i) * n, 0.f);
    }
    void rmsnorm(float *out, float *x, float *w, int n) override {
        float sum = std::inner_product(x, x + n, x, 0.f);
        float scale = 1.f / std::sqrt(sum / n + 1e-5f);
        for (int i = 0; i < n; ++i) out[i] = w[i] * x[i] * scale;
    }
    void axpy(float *y, float *x, float factor, int dim) override {
        for (int i = 0; i < dim; ++i) y[i] += factor * x[i];
    }
    void swiGLLUFunc(float *gate, float *up, int n) override {
        for (int i = 0; i < n; ++i)
            gate[i] = gate[i] / (1.f + std::exp(-gate[i])) * up[i];
    }
    void ropeEncoding(float *q, float *k, int head, int pos, int dim, int kvDim) override {
        for (int i = 0; i < dim; i += 2) {
            float angle = pos / std::pow(10000.f, float(i % head) / head);
            float c = std::cos(angle), s = std::sin(angle);
            auto rotate = [&](float *v) {
                float a = v[i], b = v[i + 1];
                v[i] = a * c - b * s;
                v[i + 1] = a * s + b * c;
            };
            rotate(q);
            if (i < kvDim) rotate(k);
        }
    }
    void multiHeadAttention(int pos, int seqLen, int heads,
        float *q, float *scores, float *out, float *keys, float *values,
        int kvDim, int kvMul, int headSize, int layerOffset) override {
        for (int h = 0; h < heads; ++h) {
            // GQA 中连续 kvMul 个查询头共用一个 KV 头。
            const int offset = layerOffset + (h / kvMul) * headSize;
            float *query = q + h * headSize;
            float *att = scores + size_t(h) * seqLen;
            for (int t = 0; t <= pos; ++t) {
                float *key = keys + offset + t * kvDim;
                att[t] = std::inner_product(query, query + headSize, key, 0.f)
                         / std::sqrt(float(headSize));
            }
            const float peak = *std::max_element(att, att + pos + 1);
            float sum = 0;
            for (int t = 0; t <= pos; ++t) {
                att[t] = std::exp(att[t] - peak);
                sum += att[t];
            }
            float *result = out + h * headSize;
            std::fill_n(result, headSize, 0.f);
            for (int t = 0; t <= pos; ++t)
                axpy(result, values + offset + t * kvDim, att[t] / sum, headSize);
        }
    }
};
} // namespace

std::unique_ptr<CBackend> createCpuBackend() { return std::make_unique<CpuBackend>(); }
