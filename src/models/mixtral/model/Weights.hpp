#pragma once
#include <array>
#include <cstdint>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>
#include <nlohmann/json.hpp>
#include <utils.hpp>
#include <model/ModelConfig.hpp>
#include <common.hpp>

using json = nlohmann::json;

struct FileInfo
{
    void *device_base_ptr = nullptr;
    size_t data_offset = 0;
    size_t data_size = 0;
    int device = -1;
    std::uintptr_t device_start_addr = 0;
    std::uintptr_t device_end_addr = 0;
    json header_meta;
};

struct TensorMeta
{
    void *device_ptr = nullptr;
    size_t byte_size = 0;
    std::vector<int> shape;
    std::string dtype;
    int device = -1;
};

struct ExpertShardPtrs
{
    const bf16 *W1_row[kMixtralExperts] = {nullptr};
    const bf16 *W3_row[kMixtralExperts] = {nullptr};
    const bf16 *W2_col[kMixtralExperts] = {nullptr};
};

extern ExpertShardPtrs g_expert_ptrs[kTPSize][kMixtralLayers];

struct LayerWeights
{
    bf16 *gamma1 = nullptr;
    bf16 *q_proj = nullptr;
    bf16 *k_proj = nullptr;
    bf16 *v_proj = nullptr;
    bf16 *o_proj = nullptr;
    bf16 *gate = nullptr;

    // W1和W3拼接在一起
    // w1与w3按照输出切分
    bf16 *w13_col = nullptr;
    bf16 *w1_col = nullptr;
    bf16 *w3_col = nullptr;
    bf16 *w2_row = nullptr;
    // w2按照输入切分。最终需要reduce求两边和
    bf16 *gamma2 = nullptr;
};

struct ModelWeights
{
    std::array<LayerWeights, kMixtralLayers> layers{};
    bf16 *embed_tokens = nullptr;
    bf16 *final_norm = nullptr;
    bf16 *lm_head = nullptr;
};

struct TensorAccess
{
    void *ptr;
    int device;
    size_t byte_size;
};

struct DeviceWeights
{
    void *base = nullptr;
    size_t allocated_bytes = 0;
    size_t used_bytes = 0;
};

class TensorRegistry
{
public:
    TensorRegistry() = default;
    ~TensorRegistry();

    void build(const std::unordered_map<std::string, FileInfo> &files,
               const json &weight_map,
               const ModelConfig &cfg,
               int tp_rank);
    const TensorMeta &at(const std::string &tensor) const;
    TensorAccess resolve(const std::string &name) const;
    void *get_tensor_ptr(const std::string &name) const;
    void free();

    ModelWeights weights;
    DeviceWeights device_store;

private:
    std::unordered_map<std::string, TensorMeta> tensor_ptr_map;
};
void load_weights_single_device(const std::string &folder,
                                const ModelConfig &cfg,
                                std::unordered_map<std::string, std::string> &weight_map_out,
                                uint64_t &total_size_out,
                                TensorRegistry &registry,
                                ModelWeights &weights_out,
                                std::unordered_map<std::string, FileInfo> &files_out,
                                int device);