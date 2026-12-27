#include <engine/RuntimeState.hpp>

RuntimeState::RuntimeState()
    : head_dim(0), kv_head_dim(0), head_num(0), kv_head_num(0),
      device_token_len(0), full_token_len(0), batch_size(0), max_seq_len(0),
      x(nullptr), x_full(nullptr), x_norm(nullptr),
      q_proj(nullptr), k_proj(nullptr), v_proj(nullptr),
      q_rope(nullptr), k_rope(nullptr), v_rope(nullptr), att(nullptr),
      scores(nullptr), sampled_ids(nullptr),
      attn_out(nullptr), logits(nullptr),
      moe_logits_fp32(nullptr), router_top_id0(nullptr), router_top_id1(nullptr),
      router_top_p0(nullptr), router_top_p1(nullptr),
      moe_cnt_per_e(nullptr), moe_packed_rows_dev(nullptr), moe_packed_weight_dev(nullptr),
      moe_XeK_dev(nullptr), moe_UeK(nullptr), moe_OeK(nullptr),
      moe_O_accum_dev(nullptr),
      x_half_staging(nullptr),
      x_stride_elems(0), xnorm_stride_elems(0),
      q_stride_elems(0), k_stride_elems(0), v_stride_elems(0),
      att_stride_elems(0), scores_stride_elems(0), sampled_stride_elems(0),
      xfull_stride_elems(0), logits_stride_elems(0),
      x_half_staging_bytes(0)
{
}

RuntimeState::~RuntimeState() { release(); }

void RuntimeState::allocate(const ModelConfig &cfg, int head_num_local, int kv_head_num_local, int batch_size_)
{
    release();

    head_dim = cfg.head_dim;
    kv_head_dim = cfg.head_dim;
    head_num = head_num_local;              // Nhloc
    kv_head_num = kv_head_num_local;        // Nkvloc
    device_token_len = head_num * head_dim; // H/2
    full_token_len = cfg.dim;               // H
    batch_size = batch_size_;
    max_seq_len = cfg.context_len;

    // 步幅（元素）
    x_stride_elems = size_t(device_token_len);
    xnorm_stride_elems = size_t(full_token_len);
    q_stride_elems = size_t(head_num) * size_t(head_dim);
    k_stride_elems = size_t(kv_head_num) * size_t(kv_head_dim);
    v_stride_elems = size_t(kv_head_num) * size_t(kv_head_dim);
    att_stride_elems = size_t(max_seq_len);
    scores_stride_elems = size_t(head_num) * size_t(max_seq_len);
    sampled_stride_elems = size_t(max_seq_len);
    xfull_stride_elems = size_t(full_token_len);
    logits_stride_elems = size_t(cfg.vocab_size);

    const int H = cfg.dim;
    const int Hloc = H / 2;
    // MoE
    const int E = cfg.num_experts;
    const int topk = cfg.top_k_experts;
    const int cap = std::max(1, batch_size * topk);
    const int Hmid = cfg.hidden_dim;
    const int Hmid_loc = Hmid / 2;
    x_half_staging_bytes = (size_t)batch_size * (size_t)Hloc * sizeof(bf16);

    // 主干
    HIP_CALL(hipMalloc(&x, sizeof(bf16) * x_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&x_full, sizeof(bf16) * xfull_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&x_norm, sizeof(bf16) * xnorm_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&q_proj, sizeof(bf16) * q_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&k_proj, sizeof(bf16) * k_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&v_proj, sizeof(bf16) * v_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&q_rope, sizeof(bf16) * q_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&k_rope, sizeof(bf16) * k_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&v_rope, sizeof(bf16) * v_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&att, sizeof(bf16) * att_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&scores, sizeof(float) * scores_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&sampled_ids, sizeof(int) * sampled_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&logits, sizeof(bf16) * logits_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&attn_out, sizeof(bf16) * q_stride_elems * batch_size));
    HIP_CALL(hipMalloc(&moe_K_dev, sizeof(int) * 1));
    HIP_CALL(hipMalloc(&moe_active_e_dev, sizeof(int) * (size_t)E));
    HIP_CALL(hipMalloc(&moe_e2k_dev, sizeof(int) * (size_t)E));

    HIP_CALL(hipMalloc(&x_half_staging, x_half_staging_bytes));

    HIP_CALL(hipMalloc(&moe_logits_fp32, sizeof(float) * (size_t)batch_size * (size_t)E));
    HIP_CALL(hipMalloc(&router_top_id0, sizeof(int) * (size_t)batch_size));
    HIP_CALL(hipMalloc(&router_top_id1, sizeof(int) * (size_t)batch_size));
    HIP_CALL(hipMalloc(&router_top_p0, sizeof(float) * (size_t)batch_size));
    HIP_CALL(hipMalloc(&router_top_p1, sizeof(float) * (size_t)batch_size));

    HIP_CALL(hipMalloc(&moe_cnt_per_e, sizeof(int) * (size_t)E));
    HIP_CALL(hipMalloc(&moe_packed_rows_dev, sizeof(PackedRow) * (size_t)2 * (size_t)batch_size));
    HIP_CALL(hipMalloc(&moe_packed_weight_dev, sizeof(bf16) * (size_t)2 * (size_t)batch_size));

    HIP_CALL(hipMalloc(&moe_XeK_dev, sizeof(bf16) * (size_t)E * (size_t)cap * (size_t)H));
    HIP_CALL(hipMalloc(&moe_UeK, sizeof(bf16) * (size_t)E * (size_t)cap * (size_t)(2 * Hmid_loc)));
    HIP_CALL(hipMalloc(&moe_OeK, sizeof(bf16) * (size_t)E * (size_t)cap * (size_t)H));

    HIP_CALL(hipMalloc(&moe_O_accum_dev, sizeof(bf16) * (size_t)batch_size * (size_t)H));

    prompt_positions_.assign(batch_size, 0);
    active_prompts_ = 0;
}

void RuntimeState::release()
{
    // 主干
    hip_free_if(x);
    hip_free_if(x_full);
    hip_free_if(x_norm);
    hip_free_if(q_proj);
    hip_free_if(k_proj);
    hip_free_if(v_proj);
    hip_free_if(q_rope);
    hip_free_if(k_rope);
    hip_free_if(v_rope);
    hip_free_if(att);
    hip_free_if(scores);
    hip_free_if(sampled_ids);
    hip_free_if(attn_out);
    hip_free_if(logits);

    // MoE
    hip_free_if(moe_logits_fp32);
    hip_free_if(router_top_id0);
    hip_free_if(router_top_id1);
    hip_free_if(router_top_p0);
    hip_free_if(router_top_p1);
    hip_free_if(moe_K_dev);
    hip_free_if(moe_active_e_dev);
    hip_free_if(moe_e2k_dev);
    hip_free_if(moe_cnt_per_e);
    hip_free_if(moe_packed_rows_dev);
    hip_free_if(moe_packed_weight_dev);

    hip_free_if(moe_XeK_dev);
    hip_free_if(moe_UeK);
    hip_free_if(moe_OeK);
    hip_free_if(moe_O_accum_dev);

    hip_free_if(x_half_staging);

    head_dim = kv_head_dim = head_num = kv_head_num = 0;
    device_token_len = full_token_len = 0;
    batch_size = max_seq_len = 0;

    x_stride_elems = xnorm_stride_elems = 0;
    q_stride_elems = k_stride_elems = v_stride_elems = 0;
    att_stride_elems = 0;
    scores_stride_elems = 0;
    sampled_stride_elems = 0;
    xfull_stride_elems = 0;
    logits_stride_elems = 0;
    x_half_staging_bytes = 0;

    active_prompts_ = 0;
    prompt_positions_.clear();
}

void RuntimeState::reset_active_prompts(int active)
{
    active_prompts_ = active;
    if ((int)prompt_positions_.size() < active_prompts_)
        prompt_positions_.resize(active_prompts_, 0);
    for (int i = 0; i < active_prompts_; ++i)
        prompt_positions_[i] = 0;
}

void RuntimeState::reset_prompt(int idx)
{
    if (idx >= (int)prompt_positions_.size())
        prompt_positions_.resize(idx + 1, 0);
    prompt_positions_[idx] = 0;
}

int RuntimeState::cur_pos(int idx) const
{
    return (idx < (int)prompt_positions_.size()) ? prompt_positions_[idx] : 0;
}

void RuntimeState::advance_pos(int idx)
{
    if (idx >= (int)prompt_positions_.size())
        return;
    ++prompt_positions_[idx];
}