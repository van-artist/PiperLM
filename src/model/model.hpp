#ifndef MODEL_HPP
#define MODEL_HPP

#include "modelConfig.hpp"
#include <cstdint>
#include <unistd.h>
#include <string>

#include "../infer/runState.hpp"
#include "../backend/backend.hpp"
#include "../tokenizer/tokenizer.hpp"
#include "weights.hpp"

class CModel
{
public:
    CModelConfig config;
    CRunState state;
    int fd;
    float *data;
    ssize_t fileSize;

    Weights w;
    Weights w_d;
    CModel() = default;
    ~CModel();

    virtual void load(const std::string &checkpointPath, CModelConfig *modelConfig, int *fileDescriptor, float **data, ssize_t *totalFileSize);
    virtual void encode(CTokenizer *t, std::string text, int8_t bos, int8_t eos, int *tokens, int *nTokens);
    virtual float *forward(int token, int pos, CBackend *backend);
    virtual char *decode(CTokenizer *t, int prevToken, int token);
    virtual void initializeModel(const std::string checkpointPath);
    virtual void mapWeights(CModelConfig *modelConfig, float *ptr, int sharedWeights);
    virtual void freeModel();
    void mapWeightsFast(const CModelConfig* cfg,
                            const float*        h_ptr,  
                            bool                sharedWeights);
};

#endif
