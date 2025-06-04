#ifndef SAMPLER_HPP
#define SAMPLER_HPP

#include "../backend/backend.hpp"
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <cfloat>
#include <cstdlib>

struct Candidate {
    float probability;
    int   tokenIndex;
};

class CSampler {
public:
    int vocabSize;
    Candidate* candidates = nullptr;    // top-p 时使用
    float*     h_logics   = nullptr;    // future: multinomial sampling
    float      temperature;
    float      topP;
    unsigned long long rngState;

    hipStream_t   sampStream    = nullptr;
    int*          d_idx         = nullptr;   // GPU 上存放“选中 token idx”
    int*          h_idx_pinned  = nullptr;   // Pinned Host 上存放“选中 token idx”
    hipEvent_t    doneEvt[2];               // 双缓冲事件
    size_t        ping          = 0;        // 0 或 1，轮换用

    CSampler();
    ~CSampler();

    void initializeSampler(int vocabSize, float temperature, float topP, unsigned long long rngSeed);
    void freeSampler();

    // 同步调用版本：在 default stream launch ，最后拷回 Host
    int  greedySample_gpu(const float* d_logits, int vocabSize);
    int  sample(const float* logits, CBackend* backend);

    // 异步版本：在指定 stream 上 launch，再异步 memcpy 到 pinned host
    void greedySample_gpu_async(const float* d_logits,
                                int           vocab,
                                int*          h_idxPinned,
                                hipStream_t   stream,
                                hipEvent_t    doneEvent,
                                hipEvent_t    waitOnEvt);
};

#endif
