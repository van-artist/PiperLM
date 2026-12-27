
#pragma once
#include <utils.hpp>
#include <ModelConfig.hpp>
#include <cstddef>
#include <engine/KVCache.hpp>
#include <vector>
#include <string>
#include <kernels/moe_common.hpp>

class RuntimeState
{
public:
    int head_dim, kv_head_dim;
    int head_num, kv_head_num;
    int device_token_len;
    int full_token_len;
    int batch_size, max_seq_len;

    bf16 *x;
    bf16 *x_full;
    bf16 *x_norm;
    bf16 *q_proj, *k_proj, *v_proj;
    bf16 *q_rope, *k_rope, *v_rope;
    bf16 *att;
    float *scores;
    int *sampled_ids;
    bf16 *attn_out;
    bf16 *logits;

    float *moe_logits_fp32;
    int *router_top_id0;
    int *router_top_id1;
    float *router_top_p0;
    float *router_top_p1;
    int *moe_K_dev;
    int *moe_active_e_dev;
    int *moe_e2k_dev;

    int *moe_cnt_per_e;
    PackedRow *moe_packed_rows_dev;
    bf16 *moe_packed_weight_dev;

    bf16 *moe_XeK_dev;
    bf16 *moe_UeK;
    bf16 *moe_OeK;

    bf16 *moe_O_accum_dev;

    bf16 *x_half_staging;

    size_t x_stride_elems, xnorm_stride_elems;
    size_t q_stride_elems, k_stride_elems, v_stride_elems;
    size_t att_stride_elems, scores_stride_elems, sampled_stride_elems;
    size_t xfull_stride_elems, logits_stride_elems;

    size_t x_half_staging_bytes;

    int active_prompts_ = 0;
    std::vector<int> prompt_positions_;

    RuntimeState();
    ~RuntimeState();

    void allocate(const ModelConfig &cfg, int head_num_local, int kv_head_num_local, int batch_size_);
    void release();

    void reset_active_prompts(int active);
    void reset_prompt(int prompt_idx);
    int cur_pos(int prompt_idx) const;
    void advance_pos(int prompt_idx);

    inline bf16 *x_ptr(int i) const { return x ? x + size_t(i) * x_stride_elems : nullptr; }
    inline bf16 *x_norm_ptr(int i) const { return x_norm ? x_norm + size_t(i) * xnorm_stride_elems : nullptr; }
    inline bf16 *q_ptr(int i) const { return q_proj ? q_proj + size_t(i) * q_stride_elems : nullptr; }
    inline bf16 *k_ptr(int i) const { return k_proj ? k_proj + size_t(i) * k_stride_elems : nullptr; }
    inline bf16 *v_ptr(int i) const { return v_proj ? v_proj + size_t(i) * v_stride_elems : nullptr; }
    inline bf16 *q_rope_ptr(int i) const { return q_rope ? q_rope + size_t(i) * q_stride_elems : nullptr; }
    inline bf16 *k_rope_ptr(int i) const { return k_rope ? k_rope + size_t(i) * k_stride_elems : nullptr; }
    inline bf16 *v_rope_ptr(int i) const { return v_rope ? v_rope + size_t(i) * v_stride_elems : nullptr; }
    inline bf16 *att_ptr(int i) const { return att ? att + size_t(i) * att_stride_elems : nullptr; }
    inline float *scores_ptr(int i) const { return scores ? scores + size_t(i) * scores_stride_elems : nullptr; }
    inline int *sampled_ids_ptr(int i) const { return sampled_ids ? sampled_ids + size_t(i) * sampled_stride_elems : nullptr; }
    inline bf16 *attn_out_ptr(int i) const { return attn_out ? attn_out + size_t(i) * q_stride_elems : nullptr; }
    inline bf16 *x_full_ptr(int i) const { return x_full ? x_full + size_t(i) * xfull_stride_elems : nullptr; }
    inline bf16 *logits_ptr(int i) const { return logits ? logits + size_t(i) * logits_stride_elems : nullptr; }

    void hip_free_if(bf16 *&p)
    {
        if (p)
        {
            HIP_CALL(hipFree(p));
            p = nullptr;
        }
    }
    void hip_free_if(float *&p)
    {
        if (p)
        {
            HIP_CALL(hipFree(p));
            p = nullptr;
        }
    }
    void hip_free_if(int *&p)
    {
        if (p)
        {
            HIP_CALL(hipFree(p));
            p = nullptr;
        }
    }
    void hip_free_if(PackedRow *&p)
    {
        if (p)
        {
            HIP_CALL(hipFree(p));
            p = nullptr;
        }
    }
};