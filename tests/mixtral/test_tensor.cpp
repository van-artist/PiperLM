#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cassert>

#include <hip/hip_runtime.h>

#include <model/Model.hpp>
#include <model/Weights.hpp>
#include <model/ModelConfig.hpp>
#include <utils.hpp>
#include <common.hpp>

using std::string;
using std::vector;

static inline size_t numel(const vector<int> &shp)
{
    size_t n = 1;
    for (int x : shp)
        n *= (size_t)x;
    return n;
}

struct Expect
{
    enum Kind
    {
        Full,
        ColShard,
        RowShard
    } kind;

    vector<int> full_shape;
};

struct MetaFound
{
    const TensorMeta *meta = nullptr;
    std::string resolved_name;
};

static MetaFound try_get(const TensorRegistry &reg, const std::string &base, int rank)
{

    std::string n1 = base + ".rank" + std::to_string(rank);
    try
    {
        return {&reg.at(n1), n1};
    }
    catch (...)
    {
    }
    try
    {
        return {&reg.at(base), base};
    }
    catch (...)
    {
    }
    return {};
}

static bool check_one(const TensorRegistry &reg,
                      const ModelConfig &cfg,
                      const std::string &base_name,
                      const Expect &exp,
                      int rank,
                      size_t &bytes_this_rank,
                      std::ostream &os)
{
    MetaFound mf = try_get(reg, base_name, rank);
    if (!mf.meta)
    {
        os << "[FAIL] missing tensor: " << base_name << " (rank " << rank << ")\n";
        return false;
    }
    const TensorMeta &m = *mf.meta;
    if (m.device != rank)
    {
        os << "[FAIL] device mismatch: " << mf.resolved_name
           << " device=" << m.device << " expect=" << rank << "\n";
        return false;
    }

    const int TP = kTPSize;
    const int H = cfg.dim;
    const int Hmid = cfg.hidden_dim;
    const int head_dim = cfg.head_dim;
    const int Nkv = cfg.n_kv_heads;
    const int vocab = cfg.vocab_size;

    auto full = exp.full_shape;
    size_t want_bytes = 0;

    auto shape_bytes = [&](const vector<int> &s)
    { return numel(s) * sizeof(bf16); };

    switch (exp.kind)
    {
    case Expect::Full:
    {

        want_bytes = shape_bytes(full);
        break;
    }
    case Expect::ColShard:
    {

        vector<int> local = full;
        if (local.empty())
        {
            os << "[FAIL] invalid full_shape for " << base_name << "\n";
            return false;
        }

        local.back() /= TP;
        want_bytes = shape_bytes(local);
        break;
    }
    case Expect::RowShard:
    {

        vector<int> local = full;
        if (local.empty())
        {
            os << "[FAIL] invalid full_shape for " << base_name << "\n";
            return false;
        }
        local.front() /= TP;
        want_bytes = shape_bytes(local);
        break;
    }
    default:
        return false;
    }

    if (m.byte_size != want_bytes)
    {
        os << "[FAIL] size mismatch: " << mf.resolved_name
           << " got=" << m.byte_size << " expect=" << want_bytes << "\n";
        return false;
    }

    bytes_this_rank = m.byte_size;
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " <model_dir>\n";
        return 2;
    }
    const std::string model_path = argv[1];

    try
    {
        ModelConfig cfg(model_path + "/config.json");

        TensorRegistry reg0, reg1;
        ModelWeights w0, w1;
        std::unordered_map<std::string, std::string> wm0, wm1;
        std::unordered_map<std::string, FileInfo> f0, f1;
        uint64_t total0 = 0, total1 = 0;

        HIP_CALL(hipSetDevice(0));
        load_weights_single_device(model_path, cfg, wm0, total0, reg0, w0, f0, 0);
        HIP_CALL(hipSetDevice(1));
        load_weights_single_device(model_path, cfg, wm1, total1, reg1, w1, f1, 1);
        HIP_CALL(hipDeviceSynchronize());

        const int L = cfg.n_layers;
        const int H = cfg.dim;
        const int Hmid = cfg.hidden_dim;
        const int head_dim = cfg.head_dim;
        const int Nkv = cfg.n_kv_heads;
        const int kv_dim = Nkv * head_dim;
        const int vocab = cfg.vocab_size;

        bool ok = true;

        auto chk_pair = [&](const std::string &name_base,
                            const Expect &expect,
                            const std::vector<int> &full_shape) -> bool
        {
            size_t b0 = 0, b1 = 0;
            bool a = check_one(reg0, cfg, name_base, expect, 0, b0, std::cerr);
            bool b = check_one(reg1, cfg, name_base, expect, 1, b1, std::cerr);
            if (!(a && b))
                return false;

            const size_t full_bytes = numel(full_shape) * sizeof(bf16);
            if (expect.kind == Expect::Full)
            {
                if (b0 != full_bytes || b1 != full_bytes)
                {
                    std::cerr << "[FAIL] full tensor " << name_base << " bytes per rank not full\n";
                    return false;
                }
            }
            else
            {
                if (b0 + b1 != full_bytes)
                {
                    std::cerr << "[FAIL] shard sum bytes mismatch for " << name_base
                              << " got=" << (b0 + b1) << " expect=" << full_bytes << "\n";
                    return false;
                }
            }
            return true;
        };

        ok &= chk_pair("model.embed_tokens", Expect{Expect::Full, {vocab, H}}, {vocab, H});
        ok &= chk_pair("model.norm", Expect{Expect::Full, {H}}, {H});

        // lm_head 特判：rank0 full [vocab, H]；rank1 允许缺失
        {
            MetaFound m0 = try_get(reg0, "lm_head", 0);
            if (!m0.meta)
            {
                std::cerr << "[FAIL] missing lm_head on rank0\n";
                ok = false;
            }
            else
            {
                size_t want = (size_t)vocab * (size_t)H * sizeof(bf16);
                if (m0.meta->byte_size != want)
                {
                    std::cerr << "[FAIL] lm_head bytes rank0\n";
                    ok = false;
                }
            }
            MetaFound m1 = try_get(reg1, "lm_head", 1);
            if (m1.meta)
            {
                std::cerr << "[FAIL] lm_head should be absent on rank1\n";
                ok = false;
            }
        }

        for (int l = 0; l < L; ++l)
        {
            const std::string base = "model.layers." + std::to_string(l) + ".";

            ok &= chk_pair(base + "input_ln.gamma", Expect{Expect::Full, {H}}, {H});
            ok &= chk_pair(base + "self_attn.q_proj.weight", Expect{Expect::ColShard, {H, H}}, {H, H});
            ok &= chk_pair(base + "self_attn.k_proj.weight", Expect{Expect::ColShard, {H, kv_dim}}, {H, kv_dim});
            ok &= chk_pair(base + "self_attn.v_proj.weight", Expect{Expect::ColShard, {H, kv_dim}}, {H, kv_dim});
            ok &= chk_pair(base + "self_attn.o_proj.weight", Expect{Expect::RowShard, {H, H}}, {H, H});
            ok &= chk_pair(base + "moe.gate.weight", Expect{Expect::RowShard, {H, kMixtralExperts}}, {H, kMixtralExperts});
            ok &= chk_pair(base + "moe.w1_col", Expect{Expect::ColShard, {kMixtralExperts, H, Hmid}}, {kMixtralExperts, H, Hmid});
            ok &= chk_pair(base + "moe.w3_col", Expect{Expect::ColShard, {kMixtralExperts, H, Hmid}}, {kMixtralExperts, H, Hmid});
            ok &= chk_pair(base + "moe.w2_row", Expect{Expect::RowShard, {kMixtralExperts * Hmid, H}}, {kMixtralExperts * Hmid, H});
            ok &= chk_pair(base + "post_ln.gamma", Expect{Expect::Full, {H}}, {H});
        }

        std::cout << (ok ? "[ALL PASS]" : "[FAIL]") << " 两设备/两份 Weights 尺寸校验完成\n";
        return ok ? 0 : 1;
    }
    catch (const std::exception &e)
    {
        std::cerr << "[FATAL] " << e.what() << "\n";
        return 2;
    }
}