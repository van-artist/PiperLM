#pragma once
#include "../model/modelConfig.hpp"
#include <hip/hip_runtime.h>

class CRunState {
public:
    CRunState();
    ~CRunState();

    // 当前激活值和缓冲区
    float *currentActivation     = nullptr;   // dim
    float *branchActivation      = nullptr;   // dim
    float *extraBuffer           = nullptr;   // dim
    float *hiddenBuffer          = nullptr;   // ffnHiddenDim
    float *extraHiddenBuffer     = nullptr;   // ffnHiddenDim

    // Q/K/V 和注意力得分
    float *q                     = nullptr;   // dim
    float *k                     = nullptr;   // kvDim
    float *v                     = nullptr;   // kvDim
    float *attentionScores       = nullptr;   // numHeads * maxSeqLen

    // 输出和缓存
    float *logits                = nullptr;   // vocabSize
    float *keyCache              = nullptr;   // numLayers * maxSeqLen * kvDim
    float *valueCache            = nullptr;   // 同上

    // 用于 softmax 归一化的辅助变量
    float *l                     = nullptr;   // maxSeqLen * numHeads
    float *m                     = nullptr;   // maxSeqLen * numHeads

    void allocateMemory(const CModelConfig *cfg);
    void deallocateMemory();
};
