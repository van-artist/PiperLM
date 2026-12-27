#include "runState.hpp"

void CRunState::allocateMemory(const CModelConfig *cfg, CBackend &backend)
{
    const size_t dim = cfg->dim;
    const size_t kvDim = (dim / cfg->numHeads) * cfg->numKvHeads;
    const size_t ffn = cfg->feedForwardDim;
    const size_t cache = cfg->numLayers * size_t(cfg->maxSeqLen) * kvDim;

    // buffers 持有分配。k 和 v 在 forward 中直接指向当前层、当前位置的缓存。
    auto allocate = [&](size_t count) {
        buffers.push_back(backend.allocate(count));
        return buffers.back().get();
    };
    currentActivation = allocate(dim);
    branchActivation = allocate(dim);
    extraBuffer = allocate(dim);
    q = allocate(dim);
    hiddenBuffer = allocate(ffn);
    extraHiddenBuffer = allocate(ffn);
    attentionScores = allocate(size_t(cfg->numHeads) * cfg->maxSeqLen);
    logits = allocate(cfg->vocabSize);
    keyCache = allocate(cache);
    valueCache = allocate(cache);
}
