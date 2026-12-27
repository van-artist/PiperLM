#pragma once
#include <piperlm/model.hpp>
#include <piperlm/backend.hpp>
#include "modelConfig.hpp"
#include "runState.hpp"
#include "tokenizer.hpp"
#include "weights.hpp"

namespace piperlm {
class LlamaForCausalLM final : public Model {
public:
    explicit LlamaForCausalLM(const ModelOptions &options);
    int contextLength() const override { return config.maxSeqLen; }
    int vocabSize() const override { return config.vocabSize; }
    bool isStop(int token) const override { return token == 1 || token == 2; }
    std::vector<int> encode(const std::string &text) override { return tokenizer.encode(text); }
    std::string decode(int prev, int token) override { return tokenizer.decode(prev, token); }
    void forward(int token, int pos, float *logits) override;

private:
    std::unique_ptr<CBackend> backend;
    CTokenizer tokenizer;
    CModelConfig config;
    CRunState state;
    Buffer storage{nullptr, nullptr};
    Weights w_d{};

    void loadWeights(const std::string &path);
    void mapWeightsFast(const CModelConfig *cfg, size_t count, bool sharedWeights);
};
} // namespace piperlm
