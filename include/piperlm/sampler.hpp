#ifndef SAMPLER_HPP
#define SAMPLER_HPP

struct Candidate {
    float probability;
    int tokenIndex;
};

class CSampler{
public:
    int vocabSize;
    Candidate* candidates = nullptr;
    float * h_logics;
    float temperature;
    float topP;
    unsigned long long rngState;
    CSampler();
    ~CSampler();
    void initializeSampler(int vocabSize, float temperature, float topP, unsigned long long rngSeed);
    CSampler(const CSampler &) = delete;
    CSampler &operator=(const CSampler &) = delete;
    int sample(float* logits);
};

#endif
