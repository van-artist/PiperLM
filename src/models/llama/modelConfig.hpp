#ifndef CMODELCONFIG_HPP
#define CMODELCONFIG_HPP

class CModelConfig{
public:
    int dim;
    int feedForwardDim;
    int numLayers;
    int numHeads;
    int numKvHeads;
    int vocabSize;
    int maxSeqLen;
    CModelConfig();
    CModelConfig(int dim, int feedForwardDim, int numLayers, int numHeads, 
        int numKvHeads, int vocabSize, int maxSeqLen);
    ~CModelConfig();
    
};

#endif