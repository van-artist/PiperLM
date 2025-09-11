#include "runState.hpp"
#include <iostream>

#define HIP_CALL(expr)                                                  \
    do                                                                  \
    {                                                                   \
        hipError_t _e = (expr);                                         \
        if (_e != hipSuccess)                                           \
        {                                                               \
            std::cerr << "[HIP] " << __FILE__ << ":" << __LINE__ << " " \
                      << hipGetErrorString(_e) << std::endl;            \
            std::exit(EXIT_FAILURE);                                    \
        }                                                               \
    } while (0)

CRunState::CRunState() {};
CRunState::~CRunState() {};

void CRunState::allocateMemory(const CModelConfig *cfg)
{
    const size_t dim = cfg->dim;
    const size_t kvDim = (cfg->dim * cfg->numKvHeads) / cfg->numHeads;
    const size_t ffnHiddenDim = cfg->feedForwardDim;

    auto dcuAlloc = [](float **ptr, size_t n)
    {
        HIP_CALL(hipMalloc(reinterpret_cast<void **>(ptr), n * sizeof(float)));
    };

    dcuAlloc(&currentActivation, dim);
    dcuAlloc(&branchActivation, dim);
    dcuAlloc(&extraBuffer, dim);
    dcuAlloc(&q, dim);
    dcuAlloc(&k, kvDim);
    dcuAlloc(&v, kvDim);
    dcuAlloc(&hiddenBuffer, ffnHiddenDim);
    dcuAlloc(&extraHiddenBuffer, ffnHiddenDim);
    dcuAlloc(&attentionScores, cfg->numHeads * cfg->maxSeqLen);
    dcuAlloc(&logits, cfg->vocabSize);

    const size_t kvPerLayer = cfg->maxSeqLen * kvDim;
    dcuAlloc(&keyCache, cfg->numLayers * kvPerLayer);
    dcuAlloc(&valueCache, cfg->numLayers * kvPerLayer);
}

void CRunState::deallocateMemory()
{
    auto dcuFree = [](float *ptr)
    {
        if (ptr)
            hipFree(ptr);
    };

    dcuFree(currentActivation);
    dcuFree(branchActivation);
    dcuFree(extraBuffer);
    dcuFree(hiddenBuffer);
    dcuFree(extraHiddenBuffer);
    dcuFree(q);
    dcuFree(k);
    dcuFree(v);
    dcuFree(attentionScores);
    dcuFree(logits);
    dcuFree(keyCache);
    dcuFree(valueCache);
}
