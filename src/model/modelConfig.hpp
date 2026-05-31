#ifndef MODEL_CONFIG_HPP
#define MODEL_CONFIG_HPP

class ModelConfig{
public:
    int dim;            // Transformer 维度
    int feedForwardDim;  // FFN 维度
    int numLayers;       // Transformer层数
    int numHeads;        // query头数
    int numKvHeads;      // 键/值头数
    int vocabSize;      // 词汇表大小
    int maxSeqLen;      // 最大序列长度
    ModelConfig();
    ModelConfig(int dim, int feedForwardDim, int numLayers, int numHeads, 
        int numKvHeads, int vocabSize, int maxSeqLen);
    ~ModelConfig();
    
};

#endif
