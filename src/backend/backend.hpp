#ifndef BACKEND_HPP
#define BACKEND_HPP
#include <hipblas/hipblas.h>

class CBackend {
public:
  float *d_rms_sum = nullptr;
  hipblasHandle_t handle_;
  void matmul(float *xout, float *x, float *w, int n, int d);
  void rmsnorm(float *o, float *x, float *weight, int size);
  void axpy(float *y, float *x, float factor, int dim);
  void dot(float *y, float *x1, float *x2, int dim);
  void ropeEncoding(float *q, float *k, int headSize, int position, int dim,
                    int kvDim);
  void gemvQkSeq(float *q, float *key, float *att, int pos, int kvDim,
                 int headSize);
  void weightedV(float *xb, float *value, float *att, int pos, int kvDim,
                 int headSize);
  void swiGLLUFunc(float *hb, float *hb2, int hiddenDim);
  void multiHeadAttention(int pos, int seqLen, int nHeads, float *sq,
                          float *satt, float *sxb, float *key_cache,
                          float *value_cache, int kvDim, int kvMul,
                          int headSize, int loff);

  CBackend();
  ~CBackend();
};

#endif
