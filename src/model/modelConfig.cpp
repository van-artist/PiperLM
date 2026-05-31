#include "modelConfig.hpp"
ModelConfig::ModelConfig() {

}

ModelConfig::ModelConfig(int dim, int feedForwardDim, int numLayers, int numHeads, 
    int numKvHeads, int vocabSize, int maxSeqLen) {
    this->dim = dim;
    this->feedForwardDim = feedForwardDim;
    this->numLayers = numLayers;
    this->numHeads = numHeads;
    this->numKvHeads = numKvHeads;
    this->vocabSize = vocabSize;
    this->maxSeqLen = maxSeqLen;
}

ModelConfig::~ModelConfig() {

}