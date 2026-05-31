#ifndef HIP_BACKEND_HPP
#define HIP_BACKEND_HPP

#include <cstddef>
#include <hipblas/hipblas.h>

#include "../backend.hpp"

class CHipBackend : public CBackend
{
public:
    CHipBackend();
    ~CHipBackend() override;

    void matmul(float *xout, float *x, float *w, int n, int d) override;
    void rmsnorm(float *o, float *x, float *weight, int size) override;
    void axpy(float *y, float *x, float factor, int dim) override;
    void dot(float *y, float *x1, float *x2, int dim) override;
    void ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim) override;
    void gemvQkSeq(float *q, float *key, float *att, int pos, int kvDim, int headSize) override;
    void weightedV(float *xb, float *value, float *att, int pos, int kvDim, int headSize) override;
    void swiGLLU(float *hb, float *hb2, int hiddenDim) override;
    void copyLogitsToHost(float *dst, const float *src, size_t bytes) override;
    void multiHeadAttention(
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
        int loff) override;

private:
    float *d_rms_sum = nullptr;
    hipblasHandle_t handle_;
};

#endif
