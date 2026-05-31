#include "runState.hpp"
#include "../device/device.hpp"
#include <iostream>

RunState::RunState() {};
RunState::~RunState() {};

void RunState::allocateMemory(const ModelConfig *cfg)
{
    const size_t dim = cfg->dim;
    const size_t kvDim = (cfg->dim * cfg->numKvHeads) / cfg->numHeads;
    const size_t ffnHiddenDim = cfg->feedForwardDim;

    auto deviceAlloc = [](float **ptr, size_t n)
    {
        Device::malloc(ptr, n);
    };

    deviceAlloc(&currentActivation, dim);
    deviceAlloc(&branchActivation, dim);
    deviceAlloc(&extraBuffer, dim);
    deviceAlloc(&q, dim);
    deviceAlloc(&k, kvDim);
    deviceAlloc(&v, kvDim);
    deviceAlloc(&hiddenBuffer, ffnHiddenDim);
    deviceAlloc(&extraHiddenBuffer, ffnHiddenDim);
    deviceAlloc(&attentionScores, cfg->numHeads * cfg->maxSeqLen);
    deviceAlloc(&logits, cfg->vocabSize);

    const size_t kvPerLayer = cfg->maxSeqLen * kvDim;
    deviceAlloc(&keyCache, cfg->numLayers * kvPerLayer);
    deviceAlloc(&valueCache, cfg->numLayers * kvPerLayer);
}

void RunState::deallocateMemory()
{
    auto deviceFree = [](float *ptr)
    {
        Device::free(ptr);
    };

    deviceFree(currentActivation);
    deviceFree(branchActivation);
    deviceFree(extraBuffer);
    deviceFree(hiddenBuffer);
    deviceFree(extraHiddenBuffer);
    deviceFree(q);
    deviceFree(k);
    deviceFree(v);
    deviceFree(attentionScores);
    deviceFree(logits);
    deviceFree(keyCache);
    deviceFree(valueCache);
}
