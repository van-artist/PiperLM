#pragma once
#include <piperlm/model.hpp>
#include <string>
#include <vector>
#include <utility>
#include <memory>
#include <array>

#include <model/Model.hpp>
#include <tokenizer/Tokenizer.hpp>
#include <RuntimeState.hpp>
#include <backend/Backend.hpp>
#include <sampler/Sampler.hpp>
#include <sampler/GreedySampler.hpp>
#include <engine/KVCache.hpp>
#include <hip/hip_runtime.h>

namespace piperlm {
class MixtralForCausalLM final : public Model
{
public:
       explicit MixtralForCausalLM(const ModelOptions &options);
       int contextLength() const override { return max_context_len; }
       int vocabSize() const override { return model.config().vocab_size; }
       bool isStop(int token) const override { return token == model.config().eos_token_id; }
       std::vector<int> encode(const std::string &text) override { return tokenizer_->encode(text); }
       std::string decode(int, int token) override { return tokenizer_->decode({token}); }
       void forward(int token, int position, float *logits) override;

       MixtralForCausalLM(const std::string &model_path,
              int max_context_len,
              int max_batch_size);

       MixtralForCausalLM(const std::string &model_path,
              int max_context_len,
              int max_batch_size,
              std::unique_ptr<Sampler> sampler,
              std::unique_ptr<Tokenizer> tokenizer,
              std::unique_ptr<Backend> backend);
       ~MixtralForCausalLM() override;

       std::vector<std::string> generate(const std::vector<std::string> &prompts,
                                         int batch_size);

       std::pair<double, uint64_t> compute_ppl(const std::vector<std::string> &texts,
                                               int batch_size);

private:
       MixtralTransformer model;
       std::vector<bf16> hostLogits;
       std::unique_ptr<Sampler> sampler_;
       std::unique_ptr<Tokenizer> tokenizer_;
       std::unique_ptr<Backend> backend_;
       std::array<RuntimeState, 2> rts_dev;
       int max_context_len;
       int max_batch_size;
       std::array<KVCache, 2> kv_caches;

       static KVCache make_cache(const ModelConfig &cfg,
                                 int max_context_len,
                                 int batch_size,
                                 int dev)
       {
              HIP_CALL(hipSetDevice(dev));
              return KVCache(max_context_len,
                             cfg.head_dim,
                             cfg.n_kv_heads / 2,
                             cfg.n_layers,
                             batch_size);
       }
};
} // namespace piperlm
