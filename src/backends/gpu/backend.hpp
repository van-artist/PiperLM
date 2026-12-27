#pragma once
#include <piperlm/backend.hpp>
#include "kernels/attention.hpp"
#include "kernels/axpy.hpp"
#include "kernels/gemv.hpp"
#include "kernels/rmsnorm.hpp"
#include "kernels/rope.hpp"
#include "kernels/swiglu.hpp"

namespace piperlm::gpu {
class GpuBackend : public CBackend {
protected:
    virtual void checkLaunch() = 0;
public:
    void rmsnorm(float *out, float *x, float *weight, int n) override {
        rmsnorm_kernel<<<1, rmsThreads>>>(out, x, weight, n);
        checkLaunch();
    }
    void axpy(float *y, float *x, float factor, int dim) override {
        axpy_kernel<<<(dim + 255) / 256, 256>>>(y, x, factor, dim);
        checkLaunch();
    }
    void ropeEncoding(float *q, float *k, int headSize, int pos, int dim, int kvDim) override {
        ropeEncoding_kernel<<<(dim / 2 + 255) / 256, 256>>>(q, k, headSize, pos, dim, kvDim);
        checkLaunch();
    }
    void swiGLLUFunc(float *gate, float *up, int dim) override {
        swiGLLUFunc_kernel<<<(dim + 255) / 256, 256>>>(gate, up, dim);
        checkLaunch();
    }
    void multiHeadAttention(int pos, int seqLen, int heads,
        float *q, float *scores, float *out, float *keys, float *values,
        int kvDim, int kvMul, int headSize, int layerOffset) override {
        // 每个线程块负责一个头。第三个参数为共享查询向量预留空间。
        multi_head_attention_kernel<<<heads, attentionThreads, headSize * sizeof(float)>>>(
            pos, seqLen, q, scores, out, keys, values, kvDim, kvMul, headSize, layerOffset);
        checkLaunch();
    }
};
} // namespace piperlm::gpu
