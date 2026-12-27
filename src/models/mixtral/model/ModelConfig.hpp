#pragma once
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

class ModelConfig
{
public:
    int dim;
    int n_layers;
    int head_dim;
    int hidden_dim;
    int n_heads;
    int n_kv_heads;
    int context_len;
    int vocab_size;
    int num_experts;
    int top_k_experts;
    std::vector<std::string> architectures;
    float attention_dropout;
    int bos_token_id;
    int eos_token_id;
    std::string hidden_act;
    float initializer_range;
    std::string model_type;
    bool output_router_logits;
    float rms_norm_eps;
    float rope_theta;
    float router_aux_loss_coef;
    int sliding_window;
    bool tie_word_embeddings;
    std::string torch_dtype;
    std::string transformers_version;
    bool use_cache;

    ModelConfig();
    ModelConfig(const std::string &config_json_path);
    ModelConfig(int dim, int n_layers, int head_dim,
                int hidden_dim, int n_heads, int n_kv_heads,
                int context_len, int vocab_size,
                int num_experts, int top_k_experts);
    void loadFromJsonFile(const std::string &path);
    void print() const;
};
