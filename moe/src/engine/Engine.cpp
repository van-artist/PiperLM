
#include <engine/Engine.hpp>
#include <stdexcept>
#include <algorithm>
#include <memory>
#include <cmath>

static std::string get_tokenizer_path(const std::string &model_path)
{
    return model_path + "/tokenizer.json";
}

Engine::Engine(const std::string &model_path, int max_context_len_, int max_batch_size_)
    : Engine(model_path,
             max_context_len_,
             max_batch_size_,
             std::make_unique<GreedySampler>(),
             std::make_unique<Tokenizer>(get_tokenizer_path(model_path)),
             std::make_unique<Backend>())
{
}

Engine::Engine(const std::string &model_path,
               int max_context_len_,
               int max_batch_size_,
               std::unique_ptr<Sampler> sampler,
               std::unique_ptr<Tokenizer> tokenizer,
               std::unique_ptr<Backend> backend)
    : model(model_path),
      sampler_(std::move(sampler)),
      tokenizer_(std::move(tokenizer)),
      backend_(std::move(backend)),
      rts_dev(),
      max_context_len(max_context_len_),
      max_batch_size(max_batch_size_),
      kv_caches{
          make_cache(model.config(), max_context_len, max_batch_size, 0),
          make_cache(model.config(), max_context_len, max_batch_size, 1)}
{
    if (!sampler_)
        sampler_ = std::make_unique<GreedySampler>();
    if (!tokenizer_)
        tokenizer_ = std::make_unique<Tokenizer>(get_tokenizer_path(model_path));
    if (!backend_)
        backend_ = std::make_unique<Backend>();

    const auto &cfg = model.config();

    HIP_CALL(hipSetDevice(0));
    rts_dev[0].allocate(
        cfg,
        cfg.n_heads / 2,
        cfg.n_kv_heads / 2,
        max_batch_size);

    HIP_CALL(hipSetDevice(1));
    rts_dev[1].allocate(
        cfg,
        cfg.n_heads / 2,
        cfg.n_kv_heads / 2,
        max_batch_size);

    int can01 = 0, can10 = 0;
    HIP_CALL(hipDeviceCanAccessPeer(&can01, 0, 1));
    HIP_CALL(hipDeviceCanAccessPeer(&can10, 1, 0));
    if (can01)
    {
        HIP_CALL(hipSetDevice(0));
        hipDeviceEnablePeerAccess(1, 0);
    }
    if (can10)
    {
        HIP_CALL(hipSetDevice(1));
        hipDeviceEnablePeerAccess(0, 0);
    }
    // 初始化Backend的rope缓存
    for (int dev = 0; dev < 2; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        backend_->ensure_rope(dev,
                              model.config().head_dim,
                              model.config().context_len,
                              model.config().rope_theta,
                              0);
    }
}

Engine::~Engine()
{
    HIP_CALL(hipSetDevice(0));
    rts_dev[0].release();
    HIP_CALL(hipSetDevice(1));
    rts_dev[1].release();
}

std::vector<std::string> Engine::generate(const std::vector<std::string> &prompts, int batch_size)
{
    std::vector<std::string> outs;
    outs.reserve(prompts.size());

    const int N = static_cast<int>(prompts.size());
    for (int i = 0; i < N; i += batch_size)
    {
        int bs = std::min(batch_size, N - i);
        bs = std::min(bs, max_batch_size);

        std::vector<std::string> chunk(prompts.begin() + i, prompts.begin() + i + bs);

        auto chunk_outs = model.generate(
            chunk,
            *tokenizer_,
            rts_dev,
            kv_caches,
            *backend_);

        outs.insert(outs.end(),
                    std::make_move_iterator(chunk_outs.begin()),
                    std::make_move_iterator(chunk_outs.end()));
    }
    return outs;
}

std::pair<double, uint64_t> Engine::compute_ppl(const std::vector<std::string> &texts, int batch_size)
{
    const auto &cfg = model.config();
    const int V = cfg.vocab_size;

    double sum_nll = 0.0;
    uint64_t valid_tokens = 0;

    std::vector<bf16> logits_bf16(V);

    const int N = static_cast<int>(texts.size());
    for (int base = 0; base < N; base += batch_size)
    {
        int bs = std::min(batch_size, N - base);
        bs = std::min(bs, max_batch_size);

        std::vector<std::vector<int>> all_ids(bs);
        std::vector<int> lengths(bs, 0);
        int max_T = 0;

        // 编码 + 约束长度
        for (int b = 0; b < bs; ++b)
        {
            auto ids = tokenizer_->encode(texts[base + b]);
            if (ids.empty() || ids.front() != cfg.bos_token_id)
                ids.insert(ids.begin(), cfg.bos_token_id);
            if ((int)ids.size() > max_context_len)
                ids.resize(max_context_len);
            lengths[b] = (int)ids.size();
            max_T = std::max(max_T, lengths[b]);
            all_ids[b] = std::move(ids);
        }

        // 若全部长度 < 2，跳过
        bool all_short = true;
        for (int b = 0; b < bs; ++b)
            if (lengths[b] > 1)
            {
                all_short = false;
                break;
            }
        if (all_short)
            continue;

        // 重置 runtime state（统一推进：索引即 0..bs-1）
        HIP_CALL(hipSetDevice(0));
        rts_dev[0].reset_active_prompts(bs);
        HIP_CALL(hipSetDevice(1));
        rts_dev[1].reset_active_prompts(bs);
        for (int b = 0; b < bs; ++b)
        {
            rts_dev[0].reset_prompt(b);
            rts_dev[1].reset_prompt(b);
        }

        // 逐时间步：每步都传满 bs 个 token；只对有效样本计 NLL
        std::vector<int> token_ids(bs, cfg.eos_token_id); // 占位默认 eos
        for (int t = 0; t + 1 < max_T; ++t)
        {
            // 准备这一时刻的输入 token（越界的保持占位）
            for (int b = 0; b < bs; ++b)
            {
                if (t + 1 < lengths[b])
                {
                    token_ids[b] = all_ids[b][t];
                }
                else
                {
                    token_ids[b] = cfg.eos_token_id; // 或者 pad；不参与 loss 计算即可
                }
            }

            // 统一推进：forward 接口已改为不再需要 prompt_idx
            model.forward(token_ids.data(), bs, rts_dev, kv_caches, *backend_);

            // 等 0 号卡算完再拉 logits
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipStreamSynchronize(backend_->compute_stream(0)));

            // 只对有效样本累加 NLL（目标为 t+1 位置）
            for (int b = 0; b < bs; ++b)
            {
                if (t + 1 >= lengths[b])
                    continue; // 无效，跳过

                const int target_id = all_ids[b][t + 1];

                HIP_CALL(hipMemcpy(logits_bf16.data(),
                                   rts_dev[0].logits_ptr(b),
                                   sizeof(bf16) * V,
                                   hipMemcpyDeviceToHost));

                // softmax(logits)[target]，数值稳定：减去最大值
                float m = __bfloat162float(logits_bf16[0]);
                for (int v = 1; v < V; ++v)
                {
                    const float val = __bfloat162float(logits_bf16[v]);
                    if (val > m)
                        m = val;
                }
                double sum_exp = 0.0;
                for (int v = 0; v < V; ++v)
                    sum_exp += std::exp(double(__bfloat162float(logits_bf16[v]) - m));

                const double log_p = double(__bfloat162float(logits_bf16[target_id])) - double(m) - std::log(sum_exp);
                sum_nll += -log_p;
                ++valid_tokens;
            }
        }
    }

    return {sum_nll, valid_tokens};
}