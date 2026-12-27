
#pragma once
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

class Engine
{
public:
       Engine(const std::string &model_path,
              int max_context_len,
              int max_batch_size);

       Engine(const std::string &model_path,
              int max_context_len,
              int max_batch_size,
              std::unique_ptr<Sampler> sampler,
              std::unique_ptr<Tokenizer> tokenizer,
              std::unique_ptr<Backend> backend);
       ~Engine();

       std::vector<std::string> generate(const std::vector<std::string> &prompts,
                                         int batch_size);

       std::pair<double, uint64_t> compute_ppl(const std::vector<std::string> &texts,
                                               int batch_size);

private:
       Model model;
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