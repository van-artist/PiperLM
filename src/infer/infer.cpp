#include "infer.hpp"

#include <chrono>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "../model/transformer.hpp"

long timeInMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void printSafeString(const std::string &piece)
{
    if (piece.empty())
    {
        return;
    }
    if (piece.size() == 1)
    {
        unsigned char byteVal = static_cast<unsigned char>(piece[0]);
        if (!(std::isprint(byteVal) || std::isspace(byteVal)))
        {
            return;
        }
    }
    std::cout << piece << std::flush;
}

void CInfer::build(const InferConfig &config, CBackend &backend)
{
    config_ = config;
    backend_ = &backend;

    std::cout << "Building the inference model..." << std::endl;

    if (config.modelType == MODEL_LLAMA)
    {
        std::cout << "[INFO:] Initializing model of type: MODEL_LLAMA" << std::endl;
        model_ = std::make_unique<CTransformer>();
        model_->initializeModel(config.modelPath);
        std::cout << "[INFO:] Model initialized successfully." << std::endl;
    }
    else
    {
        throw std::runtime_error("Unsupported model type.");
    }

    std::cout << "[INFO:] Initializing tokenizer..." << std::endl;
    tokenizer_ = std::make_unique<CTokenizer>();
    tokenizer_->initializeTokenizer(config.tokenizerPath, model_->config.vocabSize);
    std::cout << "[INFO:] Tokenizer initialized successfully." << std::endl;

    std::cout << "[INFO:] Initializing sampler..." << std::endl;
    sampler_ = std::make_unique<CSampler>();
    sampler_->initializeSampler(model_->config.vocabSize,
                                config.temperature,
                                config.topp,
                                config.rngSeed);
    std::cout << "[INFO:] Sampler initialized successfully." << std::endl;
    std::cout << "Model building completed." << std::endl;
}

GenerateResult CInfer::generate(const std::string &prompt, const GenerateOptions &options)
{
    if (backend_ == nullptr || model_ == nullptr || tokenizer_ == nullptr || sampler_ == nullptr)
    {
        throw std::runtime_error("Inference model has not been built.");
    }

    int numPromptTokens = 0;
    std::vector<int> promptTokens(prompt.size() + 3);
    model_->encode(tokenizer_.get(),
                   prompt,
                   1,
                   0,
                   promptTokens.data(),
                   &numPromptTokens);
    if (numPromptTokens < 1)
    {
        throw std::runtime_error("Expected at least one prompt token.");
    }

    std::string result;
    int token = promptTokens[0];
    int pos = 0;
    long start = 0;
    long end = 0;
    long elapsed = 0;

    while (pos < config_.steps)
    {
        float *logits = model_->forward(token, pos, backend_);
        int next;
        if (pos < numPromptTokens - 1)
        {
            next = promptTokens[pos + 1];
        }
        else
        {
            std::vector<float> logitsHost(model_->config.vocabSize);
            backend_->copyLogitsToHost(logitsHost.data(),
                                       logits,
                                       logitsHost.size() * sizeof(float));
            next = sampler_->sample(logitsHost.data());
        }
        ++pos;
        if (next == 1)
        {
            break;
        }

        char *piece = model_->decode(tokenizer_.get(), token, next);
        result += piece;
        if (options.streamOutput)
        {
            printSafeString(piece);
        }
        token = next;
        if (start == 0 && pos >= numPromptTokens)
        {
            start = timeInMs();
        }
    }

    if (options.streamOutput)
    {
        std::puts("");
    }
    if (start > 0)
    {
        end = timeInMs();
        elapsed = end - start;
    }

    return GenerateResult{result, pos - (numPromptTokens - 1), elapsed};
}
