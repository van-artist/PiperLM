#pragma once
#include <cstddef>
#include <memory>
#include <string>

// 所有长度以 float 元素计。Buffer 持有内存，模型里的裸指针只表示切片。
using Buffer = std::unique_ptr<float[], void (*)(float *)>;

class CBackend {
public:
    virtual ~CBackend() = default;
    virtual Buffer allocate(size_t count) = 0;
    virtual void upload(float *dst, const float *host, size_t count) = 0;
    virtual void download(float *host, const float *src, size_t count) = 0;
    virtual void copy(float *dst, const float *src, size_t count) = 0;

    // W 按行存储，形状为 [d, n]。out[d] = W[d, n] * x[n]。
    virtual void matmul(float *out, float *x, float *w, int n, int d) = 0;
    virtual void rmsnorm(float *out, float *x, float *weight, int size) = 0;
    virtual void axpy(float *y, float *x, float factor, int dim) = 0;
    virtual void ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim) = 0;
    virtual void swiGLLUFunc(float *gate, float *up, int hiddenDim) = 0;
    virtual void multiHeadAttention(int pos, int seqLen, int nHeads,
        float *q, float *scores, float *out, float *keys, float *values,
        int kvDim, int kvMul, int headSize, int layerOffset) = 0;
};

std::unique_ptr<CBackend> createBackend(const std::string &name);
