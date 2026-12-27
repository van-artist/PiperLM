#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <engine/KVCache.hpp>
#include <common.hpp>

static inline void hip_free_if(bf16 *&p)
{
    if (p)
    {
        HIP_CALL(hipFree(p));
        p = nullptr;
    }
}

KVCache::KVCache(int max_context_len_, int kv_head_len_, int kv_head_num_, int layer_num_, int batch_size_)
{
    max_context_len = max_context_len_;
    kv_head_len = kv_head_len_;
    kv_head_num = kv_head_num_;
    layer_num = layer_num_;
    batch_size = batch_size_;
    init();
}

KVCache::KVCache(const ModelConfig &cfg, int batch_size)
{
    max_context_len = cfg.context_len;
    kv_head_len = cfg.head_dim;
    kv_head_num = cfg.n_kv_heads / kTPSize;
    layer_num = cfg.n_layers;
    batch_size = batch_size;
    init();
}

KVCache::~KVCache() { free_cache(); }

void KVCache::init()
{
    kv_len = kv_head_len * kv_head_num;
    device_kv_len = kv_len;

    pos_strid = size_t(kv_head_len);
    head_strid = size_t(max_context_len) * pos_strid;
    prompt_strid = size_t(kv_head_num) * head_strid;
    kv_strid = size_t(batch_size) * prompt_strid;
    layer_strid = size_t(2) * kv_strid; // K/V 两块

    kv_cache_size = size_t(layer_num) * layer_strid * sizeof(bf16);
    HIP_CALL(hipMalloc(&kv_cache_base, kv_cache_size));
}

void KVCache::free_cache()
{
    hip_free_if(kv_cache_base);
    kv_cache_size = 0;
}
