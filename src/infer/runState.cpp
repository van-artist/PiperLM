#include "runState.hpp"
#include <iostream>

#define HIP_CALL(expr)                                                         \
    do {                                                                       \
        hipError_t _e = (expr);                                                \
        if (_e != hipSuccess) {                                                \
            std::cerr << "[HIP] " << __FILE__ << ":" << __LINE__ << " "        \
                      << hipGetErrorString(_e) << std::endl;                   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

CRunState::CRunState(){};
CRunState::~CRunState(){};

void gpuAlloc(float **ptr, size_t n) {
    hipError_t err = hipMalloc(reinterpret_cast<void**>(ptr), n * sizeof(float));
    if (err != hipSuccess) {
        std::cerr << "Memory allocation failed for pointer: " << *ptr << " Error: " << hipGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }
}

void CRunState::allocateMemory(const CModelConfig *cfg)
{
    const size_t dim          = cfg->dim;
    const size_t kvDim        = (cfg->dim * cfg->numKvHeads) / cfg->numHeads;
    const size_t ffnHiddenDim = cfg->feedForwardDim;

    gpuAlloc(&currentActivation , dim);
    gpuAlloc(&branchActivation  , dim);
    gpuAlloc(&extraBuffer       , dim);
    gpuAlloc(&q                 , dim);
    gpuAlloc(&k                 , kvDim);
    gpuAlloc(&v                 , kvDim);
    gpuAlloc(&hiddenBuffer      , ffnHiddenDim);
    gpuAlloc(&extraHiddenBuffer , ffnHiddenDim);
    gpuAlloc(&attentionScores   , cfg->numHeads * cfg->maxSeqLen);
    gpuAlloc(&logits            , cfg->vocabSize);

    // 为 softmax 归一化因子分配内存
    gpuAlloc(&l                 , cfg->maxSeqLen * cfg->numHeads);
    gpuAlloc(&m                 , cfg->maxSeqLen * cfg->numHeads);

    const size_t kvPerLayer = cfg->maxSeqLen * kvDim;
    gpuAlloc(&keyCache   , cfg->numLayers * kvPerLayer);
    gpuAlloc(&valueCache , cfg->numLayers * kvPerLayer);
    std::cout << "Q pointer: " << q << std::endl;
    std::cout << "K pointer: " << k << std::endl;
    std::cout << "V pointer: " << v << std::endl;
    std::cout << "l pointer: " << l << std::endl;
    std::cout << "m pointer: " << m << std::endl;

}

void CRunState::deallocateMemory()
{
    auto gpuFree = [](float *ptr) {
        if (ptr) hipFree(ptr);
    };

    gpuFree(currentActivation );  gpuFree(branchActivation );
    gpuFree(extraBuffer);         gpuFree(hiddenBuffer);
    gpuFree(extraHiddenBuffer);   gpuFree(q);
    gpuFree(k);                   gpuFree(v);
    gpuFree(attentionScores);     gpuFree(logits);
    gpuFree(keyCache);            gpuFree(valueCache);

    // 释放 softmax 归一化因子的内存
    gpuFree(l);
    gpuFree(m);
}