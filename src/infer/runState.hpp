// runState.hpp
#pragma once
#include "../model/modelConfig.hpp"

class RunState {
public:
    RunState();
    ~RunState();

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

    void allocateMemory(const ModelConfig *cfg);
    void deallocateMemory();
};
