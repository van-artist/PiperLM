#ifndef INFER_HPP
#define INFER_HPP

#include <cstdint>
#include <memory>
#include <string>

#include "../backend/backend.hpp"
#include "../common/global_state.hpp"
#include "../model/model.hpp"
#include "sampler.hpp"

struct InferConfig
{
    std::string modelPath;
    std::string tokenizerPath;
    ModelType modelType = MODEL_LLAMA;

    int maxSeqLen = 256;
    int steps = 256;

    float temperature = 0.0f;
    float topp = 1.0f;
    uint64_t rngSeed = 0;
};

struct GenerateOptions
{
    bool streamOutput = true;
};

struct GenerateResult
{
    std::string text;
    int generatedTokens = 0;
    long elapsedMs = 0;
};

class Infer
{
public:
    Infer() = default;
    ~Infer() = default;

    Infer(const Infer &) = delete;
    Infer &operator=(const Infer &) = delete;

    void build(const InferConfig &config, Backend &backend);
    GenerateResult generate(const std::string &prompt, const GenerateOptions &options = {});

private:
    InferConfig config_;

    Backend *backend_ = nullptr;

    std::unique_ptr<Model> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<Sampler> sampler_;
};

#endif
