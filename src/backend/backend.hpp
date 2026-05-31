#ifndef BACKEND_HPP
#define BACKEND_HPP

#include <cstddef>

class CBackend
{
public:
    virtual ~CBackend() = default;

    virtual void matmul(float *xout, float *x, float *w, int n, int d) = 0;
    virtual void rmsnorm(float *o, float *x, float *weight, int size) = 0;
    virtual void axpy(float *y, float *x, float factor, int dim) = 0;
    virtual void dot(float *y, float *x1, float *x2, int dim) = 0;
    virtual void ropeEncoding(float *q, float *k, int headSize, int position, int dim, int kvDim) = 0;
    virtual void gemvQkSeq(float *q, float *key, float *att, int pos, int kvDim, int headSize) = 0;
    virtual void weightedV(float *xb, float *value, float *att, int pos, int kvDim, int headSize) = 0;
    virtual void swiGLLU(float *hb, float *hb2, int hiddenDim) = 0;
    virtual void copyLogitsToHost(float *dst, const float *src, size_t bytes) = 0;
    virtual void multiHeadAttention(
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
        int loff) = 0;
};

#endif
