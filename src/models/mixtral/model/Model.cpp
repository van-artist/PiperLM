#include <model/Model.hpp>
#include <string>
#include <model/Weights.hpp>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <algorithm>
#include <utils/utils.hpp>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <iostream>
#include <utils/profiling.hpp>
#include <filesystem>
namespace fs = std::filesystem;

static inline void load_embedding(const ModelConfig &cfg,
                                  const ModelWeights &W,
                                  int device,
                                  int token_id,
                                  bf16 *x_shard,
                                  hipStream_t stream)
{
    const int H = cfg.dim;
    const int Hloc = H / 2;
    const size_t off = size_t(token_id) * size_t(H) + size_t(device) * size_t(Hloc);
    const bf16 *src = W.embed_tokens + off;
    HIP_CALL(hipMemcpyAsync(x_shard, src, sizeof(bf16) * Hloc, hipMemcpyDeviceToDevice, stream));
}

static inline int kv_mul_from_cfg(const ModelConfig &cfg)
{
    return cfg.n_heads / cfg.n_kv_heads;
}

MixtralTransformer::MixtralTransformer() = default;

MixtralTransformer::MixtralTransformer(const std::string &folder)
{
    loadModel(folder);
}

void MixtralTransformer::loadModel(const std::string &folder)
{
    std::string root = folder;
    if (!root.empty() && root.back() == '/')
        root.pop_back();

    config_ = std::make_unique<ModelConfig>(root + "/config.json");
    if (!config_)
        throw std::runtime_error("loadModel: config is null");

    std::array<std::unordered_map<std::string, std::string>, 2> weight_maps;
    std::array<uint64_t, 2> total_sizes{};
    std::array<std::unordered_map<std::string, FileInfo>, 2> files;

    for (int dev = 0; dev < 2; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        registries_[dev].free();
    }

    for (int dev = 0; dev < 2; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        load_weights_single_device(
            root,
            *config_,
            weight_maps[dev],
            total_sizes[dev],
            registries_[dev],
            weights_[dev],
            files[dev],
            dev);
        HIP_CALL(hipDeviceSynchronize());
    }
}

const ModelConfig &MixtralTransformer::config() const
{
    if (!config_)
        throw std::runtime_error("config is null");
    return *config_;
}

std::vector<std::string>
MixtralTransformer::generate(const std::vector<std::string> &prompts,
                Tokenizer &tokenizer,
                std::array<RuntimeState, 2> &rts,
                std::array<KVCache, 2> &kv_caches,
                Backend &backend)
{
    const auto &cfg = *config_;
    const int B = (int)prompts.size();

    if (B > rts[0].batch_size || B > rts[1].batch_size)
        throw std::runtime_error("generate: batch size exceeds RuntimeState capacity");
    if (B > kv_caches[0].batch_size || B > kv_caches[1].batch_size)
        throw std::runtime_error("generate: batch size exceeds KVCache capacity");

    HIP_CALL(hipSetDevice(0));
    rts[0].reset_active_prompts(B);
    HIP_CALL(hipSetDevice(1));
    rts[1].reset_active_prompts(B);

    std::vector<std::vector<int>> input_ids(B);
    std::vector<int> lengths(B, 0);
    int max_prompt_len = 0;
    for (int i = 0; i < B; ++i)
    {
        input_ids[i] = tokenizer.encode(prompts[i]);
        lengths[i] = (int)input_ids[i].size();
        if (lengths[i] > max_prompt_len)
            max_prompt_len = lengths[i];
    }

    for (int i = 0; i < B; ++i)
    {
        rts[0].reset_prompt(i);
        rts[1].reset_prompt(i);
    }

    for (int t = 0; t < max_prompt_len; ++t)
    {
        std::vector<int> act_idx;
        act_idx.reserve(B);
        std::vector<int> act_tok;
        act_tok.reserve(B);

        for (int i = 0; i < B; ++i)
        {
            if (t < lengths[i])
            {
                act_idx.push_back(i);
                act_tok.push_back(input_ids[i][t]);
            }
        }

        const int batch_size = (int)act_idx.size();
        if (batch_size == 0)
            continue;

        forward(act_tok.data(),
                batch_size,
                rts, kv_caches, backend);
    }

    const int eos = cfg.eos_token_id;
    const int max_new_tokens = 128;
    const int maxT = cfg.context_len;

    std::vector<bool> finished(B, false);
    for (int i = 0; i < B; ++i)
        if (!input_ids[i].empty() && input_ids[i].back() == eos)
            finished[i] = true;

    for (int step = 0; step < max_new_tokens; ++step)
    {
        std::vector<int> act_idx;
        act_idx.reserve(B);
        std::vector<int> prev_tok;
        prev_tok.reserve(B);

        for (int i = 0; i < B; ++i)
        {
            if (finished[i])
                continue;
            if (rts[0].cur_pos(i) >= maxT)
            {
                finished[i] = true;
                continue;
            }

            const int prev_id = input_ids[i].empty() ? cfg.bos_token_id : input_ids[i].back();
            act_idx.push_back(i);
            prev_tok.push_back(prev_id);
        }

        const int batch_size = (int)act_idx.size();
        if (batch_size == 0)
            break;

        forward(prev_tok.data(), batch_size, rts, kv_caches, backend);

        for (int k = 0; k < batch_size; ++k)
        {
            const int i = act_idx[k];
            const int pos_just_written = rts[0].cur_pos(i) - 1;

            int next_id = 0;
            HIP_CALL(hipMemcpy(&next_id,
                               rts[0].sampled_ids_ptr(i) + pos_just_written,
                               sizeof(int),
                               hipMemcpyDeviceToHost));
            input_ids[i].push_back(next_id);

            if (next_id == eos || rts[0].cur_pos(i) >= maxT)
                finished[i] = true;
        }

        bool all_done = true;
        for (int i = 0; i < B; ++i)
            if (!finished[i])
            {
                all_done = false;
                break;
            }
        if (all_done)
            break;
    }

    std::vector<std::string> outputs(B);
    for (int i = 0; i < B; ++i)
        outputs[i] = tokenizer.decode(input_ids[i]);
    return outputs;
}

static inline void load_embedding(const ModelConfig &cfg,
                                  const ModelWeights &W,
                                  int token_id,
                                  bf16 *x_full,
                                  hipStream_t stream)
{
    const int H = cfg.dim;
    const size_t off = (size_t)token_id * (size_t)H;
    const bf16 *src = W.embed_tokens + off;
    HIP_CALL(hipMemcpyAsync(x_full, src, sizeof(bf16) * H, hipMemcpyDeviceToDevice, stream));
}

void MixtralTransformer::forward(const int *token_ids,
                    int batch_size,
                    std::array<RuntimeState, 2> &rts,
                    std::array<KVCache, 2> &kv_caches,
                    Backend &backend)
{
    const auto &cfg = *config_;
    const int H = cfg.dim, Hloc = H / 2, L = cfg.n_layers;
    const int Nhloc = cfg.n_heads / 2, Nkvloc = cfg.n_kv_heads / 2, Dh = cfg.head_dim;
    const int kvmul = cfg.n_heads / cfg.n_kv_heads;
    const int E = cfg.num_experts;
    const int topk = cfg.top_k_experts;
    const int Hmid = cfg.hidden_dim;
    const int Hmid_loc = Hmid / 2;

    std::array<hipStream_t, 2> S = {backend.compute_stream(0), backend.compute_stream(1)};

    for (int a = 0; a < batch_size; ++a)
    {
        HIP_CALL(hipSetDevice(0));
        load_embedding(cfg, weights_[0], token_ids[a], rts[0].x_full_ptr(a), S[0]);
        HIP_CALL(hipSetDevice(1));
        load_embedding(cfg, weights_[1], token_ids[a], rts[1].x_full_ptr(a), S[1]);
    }

    for (int l = 0; l < L; ++l)
    {
        HIP_CALL(hipSetDevice(0));
        for (int a = 0; a < batch_size; ++a)
            HIP_CALL(hipMemcpyAsync(rts[0].x_ptr(a), rts[0].x_full_ptr(a) + 0,
                                    sizeof(bf16) * Hloc, hipMemcpyDeviceToDevice, S[0]));
        HIP_CALL(hipSetDevice(1));
        for (int a = 0; a < batch_size; ++a)
            HIP_CALL(hipMemcpyAsync(rts[1].x_ptr(a), rts[1].x_full_ptr(a) + Hloc,
                                    sizeof(bf16) * Hloc, hipMemcpyDeviceToDevice, S[1]));

        HIP_CALL(hipSetDevice(0));
        backend.rmsnorm_batch(
            rts[0].x_norm_ptr(0),
            rts[0].x_full_ptr(0),
            weights_[0].layers[l].gamma1,
            H, batch_size, S[0]);

        HIP_CALL(hipMemcpyPeerAsync(
            rts[1].x_norm_ptr(0), 1,
            rts[0].x_norm_ptr(0), 0,
            (size_t)batch_size * (size_t)H * sizeof(bf16), S[0]));
        HIP_CALL(hipStreamSynchronize(S[0]));

        const long long strideB = (long long)rts[0].xnorm_stride_elems;
        const long long strideQ = (long long)(Nhloc * Dh);
        const long long strideK = (long long)(Nkvloc * Dh);
        const long long strideV = (long long)(Nkvloc * Dh);

        backend.matmul_row_tp2_strided_batched(
            {rts[0].q_ptr(0), rts[1].q_ptr(0)},
            {weights_[0].layers[l].q_proj, weights_[1].layers[l].q_proj},
            {rts[0].x_norm_ptr(0), rts[1].x_norm_ptr(0)},
            Nhloc * Dh, H,
            batch_size,
            Nhloc * Dh, strideQ,
            H, strideB, HIPBLAS_R_32F);

        backend.matmul_row_tp2_strided_batched(
            {rts[0].k_ptr(0), rts[1].k_ptr(0)},
            {weights_[0].layers[l].k_proj, weights_[1].layers[l].k_proj},
            {rts[0].x_norm_ptr(0), rts[1].x_norm_ptr(0)},
            Nkvloc * Dh, H,
            batch_size,
            Nkvloc * Dh, strideK,
            H, strideB, HIPBLAS_R_32F);

        backend.matmul_row_tp2_strided_batched(
            {rts[0].v_ptr(0), rts[1].v_ptr(0)},
            {weights_[0].layers[l].v_proj, weights_[1].layers[l].v_proj},
            {rts[0].x_norm_ptr(0), rts[1].x_norm_ptr(0)},
            Nkvloc * Dh, H,
            batch_size,
            Nkvloc * Dh, strideV,
            H, strideB, HIPBLAS_R_32F);

        for (int a = 0; a < batch_size; ++a)
        {
            const int pos = rts[0].cur_pos(a);
            bf16 *q_dev[2] = {rts[0].q_ptr(a), rts[1].q_ptr(a)};
            bf16 *k_dev[2] = {rts[0].k_ptr(a), rts[1].k_ptr(a)};
            backend.apply_rope_qk_tp(q_dev, Nhloc, k_dev, Nkvloc, 1, Dh, pos);
        }

        {
            const int pos = rts[0].cur_pos(0);
            HIP_CALL(hipSetDevice(0));
            kv_caches[0].write_k_token_batched(l, pos, rts[0].k_ptr(0), rts[0].k_stride_elems, batch_size, S[0]);
            kv_caches[0].write_v_token_batched(l, pos, rts[0].v_ptr(0), rts[0].v_stride_elems, batch_size, S[0]);
            HIP_CALL(hipSetDevice(1));
            kv_caches[1].write_k_token_batched(l, pos, rts[1].k_ptr(0), rts[1].k_stride_elems, batch_size, S[1]);
            kv_caches[1].write_v_token_batched(l, pos, rts[1].v_ptr(0), rts[1].v_stride_elems, batch_size, S[1]);
        }

        {
            const int T_now = rts[0].cur_pos(0) + 1;
            const bf16 *Q_dev[2] = {rts[0].q_ptr(0), rts[1].q_ptr(0)};
            float *Sfp32[2] = {rts[0].scores_ptr(0), rts[1].scores_ptr(0)};
            bf16 *O_dev[2] = {rts[0].attn_out_ptr(0), rts[1].attn_out_ptr(0)};
            const bf16 *K_base_prompt[2] = {kv_caches[0].get_k_layer_base(l), kv_caches[1].get_k_layer_base(l)};
            const bf16 *V_base_prompt[2] = {kv_caches[0].get_v_layer_base(l), kv_caches[1].get_v_layer_base(l)};
            const int T_cap = kv_caches[0].max_context_len;
            backend.attention(batch_size, Nhloc, Dh, T_now, Nkvloc, kvmul, Q_dev, K_base_prompt, V_base_prompt, Sfp32, O_dev, T_cap);
        }

        {
            std::array<bf16 *, 2> C_base = {rts[0].x_norm_ptr(0), rts[1].x_norm_ptr(0)};
            std::array<const bf16 *, 2> Wcol = {weights_[0].layers[l].o_proj, weights_[1].layers[l].o_proj};
            std::array<const bf16 *, 2> X_base = {rts[0].attn_out_ptr(0), rts[1].attn_out_ptr(0)};

            backend.matmul_col_tp2_strided_batched(
                C_base, Wcol, X_base,
                H, Hloc,
                batch_size,
                1, (long long)rts[0].xnorm_stride_elems,
                1, (long long)rts[0].q_stride_elems,
                HIPBLAS_R_32F);

            backend.reduce_sum_tp_strided_batched(
                rts[0].x_norm_ptr(0), rts[1].x_norm_ptr(0),
                H, batch_size, (long long)rts[0].xnorm_stride_elems);

            backend.axpy_bf16_strided_batched(
                0,
                rts[0].x_ptr(0), rts[0].x_stride_elems,
                rts[0].x_norm_ptr(0) + 0, rts[0].xnorm_stride_elems,
                1.f, H / 2, batch_size, S[0]);

            backend.axpy_bf16_strided_batched(
                1,
                rts[1].x_ptr(0), rts[1].x_stride_elems,
                rts[1].x_norm_ptr(0) + (H / 2), rts[1].xnorm_stride_elems,
                1.f, H / 2, batch_size, S[1]);

            HIP_CALL(hipStreamSynchronize(S[0]));
            HIP_CALL(hipStreamSynchronize(S[1]));
        }

        {
            const size_t rows = (size_t)batch_size;
            const size_t width_half = (size_t)Hloc * sizeof(bf16);
            const size_t dpitch_full = (size_t)rts[0].xfull_stride_elems * sizeof(bf16);
            const size_t spitch_half0 = (size_t)rts[0].x_stride_elems * sizeof(bf16);

            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpyPeerAsync(
                rts[0].x_half_staging, 0,
                rts[1].x_ptr(0), 1,
                rows * width_half, S[0]));
            HIP_CALL(hipStreamSynchronize(S[0]));

            HIP_CALL(hipMemcpy2DAsync(
                rts[0].x_full_ptr(0) + 0,
                dpitch_full,
                rts[0].x_ptr(0),
                spitch_half0,
                width_half, rows,
                hipMemcpyDeviceToDevice, S[0]));

            HIP_CALL(hipMemcpy2DAsync(
                rts[0].x_full_ptr(0) + Hloc,
                dpitch_full,
                rts[0].x_half_staging,
                width_half,
                width_half, rows,
                hipMemcpyDeviceToDevice, S[0]));

            HIP_CALL(hipMemcpyPeerAsync(
                rts[1].x_full_ptr(0), 1,
                rts[0].x_full_ptr(0), 0,
                rows * (size_t)H * sizeof(bf16),
                S[0]));

            HIP_CALL(hipStreamSynchronize(S[0]));
        }

        HIP_CALL(hipSetDevice(0));
        backend.rmsnorm_batch(
            rts[0].x_norm_ptr(0),
            rts[0].x_full_ptr(0),
            weights_[0].layers[l].gamma2,
            H, batch_size, S[0]);
        HIP_CALL(hipStreamSynchronize(S[0]));

        HIP_CALL(hipSetDevice(1));
        HIP_CALL(hipMemcpyPeerAsync(
            rts[1].x_norm_ptr(0), 1,
            rts[0].x_norm_ptr(0), 0,
            (size_t)batch_size * (size_t)H * sizeof(bf16),
            S[1]));
        HIP_CALL(hipStreamSynchronize(S[1]));

        for (int dev = 0; dev < 2; ++dev)
        {
            HIP_CALL(hipSetDevice(dev));
            HIP_CALL(hipMemsetAsync(rts[dev].moe_O_accum_dev, 0,
                                    (size_t)batch_size * (size_t)H * sizeof(bf16), S[dev]));
        }

        {
            const int cap = std::max(1, batch_size * topk);

            HIP_CALL(hipSetDevice(0));
            backend.matmul_fp32_strided_batched(
                backend.handle(0),
                rts[0].moe_logits_fp32,
                weights_[0].layers[l].gate,
                rts[0].x_norm_ptr(0),
                E, 1, H,
                1, (long long)E,
                1, (long long)rts[0].xnorm_stride_elems,
                batch_size,
                S[0]);

            bf16 *p0_bf16 = nullptr, *p1_bf16 = nullptr;
            HIP_CALL(hipMalloc(&p0_bf16, sizeof(bf16) * (size_t)batch_size));
            HIP_CALL(hipMalloc(&p1_bf16, sizeof(bf16) * (size_t)batch_size));
            backend.softmax_top2_rows(
                rts[0].moe_logits_fp32, E, batch_size,
                rts[0].router_top_id0, rts[0].router_top_id1,
                p0_bf16, p1_bf16, S[0]);
            std::vector<bf16> h_p0_bf16(batch_size), h_p1_bf16(batch_size);
            HIP_CALL(hipMemcpyAsync(h_p0_bf16.data(), p0_bf16, sizeof(bf16) * (size_t)batch_size, hipMemcpyDeviceToHost, S[0]));
            HIP_CALL(hipMemcpyAsync(h_p1_bf16.data(), p1_bf16, sizeof(bf16) * (size_t)batch_size, hipMemcpyDeviceToHost, S[0]));
            HIP_CALL(hipStreamSynchronize(S[0]));
            std::vector<float> h_p0(batch_size), h_p1(batch_size);
            for (int i = 0; i < batch_size; ++i)
            {
                h_p0[i] = __bfloat162float(h_p0_bf16[i]);
                h_p1[i] = __bfloat162float(h_p1_bf16[i]);
            }
            HIP_CALL(hipMemcpyAsync(rts[0].router_top_p0, h_p0.data(), sizeof(float) * (size_t)batch_size, hipMemcpyHostToDevice, S[0]));
            HIP_CALL(hipMemcpyAsync(rts[0].router_top_p1, h_p1.data(), sizeof(float) * (size_t)batch_size, hipMemcpyHostToDevice, S[0]));
            HIP_CALL(hipFree(p0_bf16));
            HIP_CALL(hipFree(p1_bf16));
            HIP_CALL(hipStreamSynchronize(S[0]));

            int *K_dev = nullptr, *active_e_dev = nullptr, *e2k_dev = nullptr;
            HIP_CALL(hipMalloc(&K_dev, sizeof(int)));
            HIP_CALL(hipMalloc(&active_e_dev, sizeof(int) * (size_t)E));
            HIP_CALL(hipMalloc(&e2k_dev, sizeof(int) * (size_t)E));
            HIP_CALL(hipSetDevice(0));
            backend.moe_build_slots(
                batch_size, E, std::max(1, batch_size * cfg.top_k_experts),
                rts[0].router_top_id0, rts[0].router_top_id1,
                rts[0].router_top_p0, rts[0].router_top_p1,
                rts[0].moe_K_dev,             // [1]
                rts[0].moe_active_e_dev,      // [E]
                rts[0].moe_e2k_dev,           // [E]
                rts[0].moe_cnt_per_e,         // [E] 持久化计数缓存
                rts[0].moe_packed_rows_dev,   // [2*B]
                rts[0].moe_packed_weight_dev, // [2*B]
                S[0]);
            HIP_CALL(hipStreamSynchronize(S[0]));

            HIP_CALL(hipMemcpyPeerAsync(rts[1].moe_packed_rows_dev, 1, rts[0].moe_packed_rows_dev, 0, sizeof(PackedRow) * (size_t)2 * (size_t)batch_size, S[0]));
            HIP_CALL(hipMemcpyPeerAsync(rts[1].moe_packed_weight_dev, 1, rts[0].moe_packed_weight_dev, 0, sizeof(bf16) * (size_t)2 * (size_t)batch_size, S[0]));
            HIP_CALL(hipMemcpyPeerAsync(rts[1].moe_e2k_dev, 1, rts[0].moe_e2k_dev, 0, sizeof(int) * (size_t)E, S[0]));
            HIP_CALL(hipMemcpyPeerAsync(rts[1].moe_K_dev, 1, rts[0].moe_K_dev, 0, sizeof(int), S[0]));
            HIP_CALL(hipStreamSynchronize(S[0]));

            for (int dev = 0; dev < 2; ++dev)
            {
                HIP_CALL(hipSetDevice(dev));
                backend.moe_pack_x_to_XeK(
                    rts[dev].x_norm_ptr(0), batch_size, H, rts[dev].xnorm_stride_elems,
                    rts[dev].moe_XeK_dev, E, cap,
                    rts[dev].moe_packed_rows_dev, S[dev]);
            }

            for (int dev = 0; dev < 2; ++dev)
            {
                HIP_CALL(hipSetDevice(dev));
                backend.moe_w13_grouped(
                    dev,
                    rts[dev].moe_UeK,
                    weights_[dev].layers[l].w13_col,
                    rts[dev].moe_XeK_dev,
                    E, cap, H, Hmid_loc,
                    HIPBLAS_R_32F, S[dev]);
            }

            for (int dev = 0; dev < 2; ++dev)
            {
                HIP_CALL(hipSetDevice(dev));
                backend.swiglu_rows(rts[dev].moe_UeK, E * cap, Hmid_loc, S[dev]);
            }

            for (int dev = 0; dev < 2; ++dev)
            {
                HIP_CALL(hipSetDevice(dev));
                backend.moe_w2_grouped(
                    dev,
                    rts[dev].moe_OeK,
                    weights_[dev].layers[l].w2_row,
                    rts[dev].moe_UeK + Hmid_loc,
                    E, cap, H, Hmid_loc,
                    HIPBLAS_R_32F, S[dev]);
            }

            const size_t elems_eck = (size_t)E * (size_t)cap * (size_t)H;
            backend.reduce_sum_tp_flat(rts[0].moe_OeK, rts[1].moe_OeK, elems_eck);

            int K_host = 0;
            HIP_CALL(hipMemcpyAsync(&K_host, K_dev, sizeof(int), hipMemcpyDeviceToHost, S[0]));
            HIP_CALL(hipStreamSynchronize(S[0]));

            for (int dev = 0; dev < 2; ++dev)
            {
                HIP_CALL(hipSetDevice(dev));
                backend.scatter_axpy_bf16(
                    dev,
                    rts[dev].moe_OeK,
                    cap, H, K_host,
                    rts[dev].moe_packed_rows_dev,
                    rts[dev].moe_packed_weight_dev,
                    batch_size,
                    e2k_dev,
                    rts[dev].moe_O_accum_dev,
                    S[dev]);
            }

            HIP_CALL(hipSetDevice(0));
            backend.axpy_bf16_strided_batched(
                0,
                rts[0].x_ptr(0), rts[0].x_stride_elems,
                rts[0].moe_O_accum_dev + 0, H,
                1.f, H / 2, batch_size, S[0]);
            HIP_CALL(hipSetDevice(1));
            backend.axpy_bf16_strided_batched(
                1,
                rts[1].x_ptr(0), rts[1].x_stride_elems,
                rts[1].moe_O_accum_dev + (H / 2), H,
                1.f, H / 2, batch_size, S[1]);

            HIP_CALL(hipStreamSynchronize(S[0]));
            HIP_CALL(hipStreamSynchronize(S[1]));

            HIP_CALL(hipFree(K_dev));
            HIP_CALL(hipFree(active_e_dev));
            HIP_CALL(hipFree(e2k_dev));
        }

        {
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipStreamSynchronize(S[1]));
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipStreamSynchronize(S[0]));

            const size_t rows = (size_t)batch_size;
            const size_t width_half = (size_t)Hloc * sizeof(bf16);
            const size_t dpitch_full = (size_t)rts[0].xfull_stride_elems * sizeof(bf16);
            const size_t spitch_half0 = (size_t)rts[0].x_stride_elems * sizeof(bf16);

            HIP_CALL(hipMemcpy2DAsync(
                rts[0].x_full_ptr(0) + 0,
                dpitch_full,
                rts[0].x_ptr(0),
                spitch_half0,
                width_half, rows,
                hipMemcpyDeviceToDevice,
                S[0]));

            HIP_CALL(hipMemcpyPeerAsync(
                rts[0].x_half_staging, 0,
                rts[1].x_ptr(0), 1,
                rows * width_half, S[0]));

            HIP_CALL(hipMemcpy2DAsync(
                rts[0].x_full_ptr(0) + Hloc,
                dpitch_full,
                rts[0].x_half_staging,
                width_half,
                width_half, rows,
                hipMemcpyDeviceToDevice, S[0]));

            HIP_CALL(hipMemcpyPeerAsync(
                rts[1].x_full_ptr(0), 1,
                rts[0].x_full_ptr(0), 0,
                rows * (size_t)H * sizeof(bf16),
                S[0]));

            HIP_CALL(hipStreamSynchronize(S[0]));
        }
    }

    HIP_CALL(hipSetDevice(0));
    for (int a = 0; a < batch_size; ++a)
        backend.rmsnorm(rts[0].x_norm_ptr(a), rts[0].x_full_ptr(a), weights_[0].final_norm, H, S[0]);
    HIP_CALL(hipStreamSynchronize(S[0]));

    HIP_CALL(hipSetDevice(1));
    for (int a = 0; a < batch_size; ++a)
        d2d_copy_bf16(rts[1].x_norm_ptr(a), 1, rts[0].x_norm_ptr(a), 0, H);

    HIP_CALL(hipSetDevice(0));
    for (int a = 0; a < batch_size; ++a)
    {
        bf16 *logits_dev = rts[0].logits_ptr(a);
        backend.matmul(logits_dev, weights_[0].lm_head, rts[0].x_norm_ptr(a), cfg.vocab_size, 1, H);
        const int pos = rts[0].cur_pos(a);
        backend.greedy_sampling(0, logits_dev, cfg.vocab_size, rts[0].sampled_ids_ptr(a) + pos, S[0]);
    }
    HIP_CALL(hipStreamSynchronize(S[0]));
    for (int a = 0; a < batch_size; ++a)
    {
        rts[0].advance_pos(a);
        rts[1].advance_pos(a);
    }
}