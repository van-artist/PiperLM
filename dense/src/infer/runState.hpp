// runState.hpp
#pragma once
#include "../model/modelConfig.hpp"
#include <hip/hip_runtime.h>

class CRunState {
public:
    CRunState();
    ~CRunState();

    float *currentActivation     = nullptr;   // dim
    float *branchActivation      = nullptr;   // dim
    float *extraBuffer           = nullptr;   // dim
    float *hiddenBuffer          = nullptr;   // ffnHiddenDim
    float *extraHiddenBuffer     = nullptr;   // ffnHiddenDim
    float *q                     = nullptr;   // dim
    float *k                     = nullptr;   // kvDim
    float *v                     = nullptr;   // kvDim
    float *attentionScores       = nullptr;   // numHeads * maxSeqLen
    float *logits                = nullptr;   // vocabSize
    float *keyCache              = nullptr;   // numLayers * maxSeqLen * kvDim
    float *valueCache            = nullptr;   // 同上

    void allocateMemory(const CModelConfig *cfg);
    void deallocateMemory();
};
