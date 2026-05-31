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

class CInfer
{
public:
    CInfer() = default;
    ~CInfer() = default;

    CInfer(const CInfer &) = delete;
    CInfer &operator=(const CInfer &) = delete;

    void build(const InferConfig &config, CBackend &backend);
    GenerateResult generate(const std::string &prompt, const GenerateOptions &options = {});

private:
    InferConfig config_;

    CBackend *backend_ = nullptr;

    std::unique_ptr<CModel> model_;
    std::unique_ptr<CTokenizer> tokenizer_;
    std::unique_ptr<CSampler> sampler_;
};

#endif
