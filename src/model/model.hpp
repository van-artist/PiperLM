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

class Model
{
public:
    ModelConfig config;
    RunState state;
    int fd;
    float *data;
    ssize_t fileSize;

    Weights w;
    Weights w_d;
    Model() = default;
    ~Model();

    virtual void load(const std::string &checkpointPath, ModelConfig *modelConfig, int *fileDescriptor, float **data, ssize_t *totalFileSize);
    virtual void encode(Tokenizer *t, std::string text, int8_t bos, int8_t eos, int *tokens, int *nTokens);
    virtual float *forward(int token, int pos, Backend *backend);
    virtual char *decode(Tokenizer *t, int prevToken, int token);
    virtual void initializeModel(const std::string checkpointPath);
    virtual void mapWeights(ModelConfig *modelConfig, float *ptr, int sharedWeights);
    virtual void freeModel();
    void mapWeightsFast(const ModelConfig *cfg,
                        const float *h_ptr,
                        bool sharedWeights,
                        size_t availableBytes);
};

#endif
