#pragma once
#include "modelConfig.hpp"
#include <piperlm/backend.hpp>
#include <vector>

class CRunState {
public:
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
    float *valueCache            = nullptr;

    void allocateMemory(const CModelConfig *cfg, CBackend &backend);
private:
    std::vector<Buffer> buffers;
};
