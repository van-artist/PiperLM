#include <modelConfig.hpp>
#include <model/ModelConfig.hpp>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>

// The dense loader maps seven consecutive signed 32-bit fields.
static_assert(sizeof(CModelConfig) == 28);
static_assert(offsetof(CModelConfig, vocabSize) == 20);

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const std::string mode = argv[1];
    if (mode == "dense") {
        CModelConfig cfg(64, 128, 2, 8, 2, -32000, 512);
        return cfg.dim != 64 || cfg.feedForwardDim != 128 || cfg.numLayers != 2 ||
               cfg.numHeads != 8 || cfg.numKvHeads != 2 ||
               cfg.vocabSize != -32000 || cfg.maxSeqLen != 512;
    }
    if (argc != 3) return 2;
    try {
        ModelConfig cfg(argv[2]);
        return mode != "valid" || cfg.head_dim != 8 || cfg.n_kv_heads != 2 ||
               cfg.bos_token_id != -1 || cfg.use_cache || cfg.n_layers != 0;
    } catch (const std::runtime_error &error) {
        if (mode == "invalid" && std::string(error.what()) ==
            "num_attention_heads % num_key_value_heads != 0") return 0;
        std::cerr << error.what() << '\n';
        return 1;
    }
}
