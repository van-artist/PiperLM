#include "ModelConfig.hpp"
#include <fstream>
#include <stdexcept>
#include <iostream>

ModelConfig::ModelConfig()
    : dim(0), n_layers(0), head_dim(0), hidden_dim(0), n_heads(0), n_kv_heads(0),
      context_len(0), vocab_size(0), num_experts(0), top_k_experts(0),
      attention_dropout(0.0f), bos_token_id(-1), eos_token_id(-1),
      hidden_act(""), initializer_range(0.0f), model_type(""),
      output_router_logits(false), rms_norm_eps(0.0f), rope_theta(0.0f),
      router_aux_loss_coef(0.0f), sliding_window(0), tie_word_embeddings(false),
      torch_dtype(""), transformers_version(""), use_cache(false)
{
}

ModelConfig::ModelConfig(const std::string &config_json_path)
    : ModelConfig()
{
    loadFromJsonFile(config_json_path);
}

ModelConfig::ModelConfig(int dim_, int n_layers_, int head_dim_,
                         int hidden_dim_, int n_heads_, int n_kv_heads_,
                         int context_len_, int vocab_size_,
                         int num_experts_, int top_k_experts_)
    : dim(dim_), n_layers(n_layers_), head_dim(head_dim_), hidden_dim(hidden_dim_),
      n_heads(n_heads_), n_kv_heads(n_kv_heads_), context_len(context_len_),
      vocab_size(vocab_size_), num_experts(num_experts_), top_k_experts(top_k_experts_),
      attention_dropout(0.0f), bos_token_id(-1), eos_token_id(-1),
      hidden_act(""), initializer_range(0.0f), model_type(""),
      output_router_logits(false), rms_norm_eps(0.0f), rope_theta(0.0f),
      router_aux_loss_coef(0.0f), sliding_window(0), tie_word_embeddings(false),
      torch_dtype(""), transformers_version(""), use_cache(false)
{
}

void ModelConfig::loadFromJsonFile(const std::string &path)
{
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("无法打开配置文件: " + path);
    json config_json;
    file >> config_json;

    dim = config_json.value("hidden_size", config_json.value("dim", dim));
    n_layers = config_json.value("num_hidden_layers", config_json.value("n_layers", n_layers));
    n_heads = config_json.value("num_attention_heads", n_heads);
    n_kv_heads = config_json.value("num_key_value_heads", n_kv_heads);
    hidden_dim = config_json.value("intermediate_size", hidden_dim);
    context_len = config_json.value("max_position_embeddings", context_len);
    vocab_size = config_json.value("vocab_size", vocab_size);
    num_experts = config_json.value("num_local_experts", num_experts);
    top_k_experts = config_json.value("num_experts_per_tok", top_k_experts);
    architectures = config_json.value("architectures", architectures);
    attention_dropout = config_json.value("attention_dropout", attention_dropout);
    bos_token_id = config_json.value("bos_token_id", bos_token_id);
    eos_token_id = config_json.value("eos_token_id", eos_token_id);
    hidden_act = config_json.value("hidden_act", hidden_act);
    initializer_range = config_json.value("initializer_range", initializer_range);
    model_type = config_json.value("model_type", model_type);
    output_router_logits = config_json.value("output_router_logits", output_router_logits);
    rms_norm_eps = config_json.value("rms_norm_eps", rms_norm_eps);
    rope_theta = config_json.value("rope_theta", rope_theta);
    router_aux_loss_coef = config_json.value("router_aux_loss_coef", router_aux_loss_coef);
    sliding_window = config_json.value("sliding_window", sliding_window);
    tie_word_embeddings = config_json.value("tie_word_embeddings", tie_word_embeddings);
    torch_dtype = config_json.value("torch_dtype", torch_dtype);
    transformers_version = config_json.value("transformers_version", transformers_version);
    use_cache = config_json.value("use_cache", use_cache);

    if (n_heads <= 0 || dim <= 0)
    {
        throw std::runtime_error("bad heads/hidden_size in config");
    }
    if (dim % n_heads != 0)
    {
        throw std::runtime_error("hidden_size % num_attention_heads != 0");
    }
    head_dim = dim / n_heads;

    if (n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0)
    {
        throw std::runtime_error("num_attention_heads % num_key_value_heads != 0");
    }
}

void ModelConfig::print() const
{
    std::cout << "dim=" << dim << "\n";
    std::cout << "n_layers=" << n_layers << "\n";
    std::cout << "head_dim=" << head_dim << "\n";
    std::cout << "hidden_dim=" << hidden_dim << "\n";
    std::cout << "n_heads=" << n_heads << "\n";
    std::cout << "n_kv_heads=" << n_kv_heads << "\n";
    std::cout << "context_len=" << context_len << "\n";
    std::cout << "vocab_size=" << vocab_size << "\n";
    std::cout << "num_experts=" << num_experts << "\n";
    std::cout << "top_k_experts=" << top_k_experts << "\n";
    std::cout << "attention_dropout=" << attention_dropout << "\n";
    std::cout << "bos_token_id=" << bos_token_id << "\n";
    std::cout << "eos_token_id=" << eos_token_id << "\n";
    std::cout << "hidden_act=" << hidden_act << "\n";
    std::cout << "initializer_range=" << initializer_range << "\n";
    std::cout << "model_type=" << model_type << "\n";
    std::cout << "output_router_logits=" << output_router_logits << "\n";
    std::cout << "rms_norm_eps=" << rms_norm_eps << "\n";
    std::cout << "rope_theta=" << rope_theta << "\n";
    std::cout << "router_aux_loss_coef=" << router_aux_loss_coef << "\n";
    std::cout << "sliding_window=" << sliding_window << "\n";
    std::cout << "tie_word_embeddings=" << tie_word_embeddings << "\n";
    std::cout << "torch_dtype=" << torch_dtype << "\n";
    std::cout << "transformers_version=" << transformers_version << "\n";
    std::cout << "use_cache=" << use_cache << "\n";
}
