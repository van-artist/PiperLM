#include <model/Weights.hpp>
#include <hip/hip_runtime.h>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <algorithm>
#include <utils/utils.hpp>
#include <common.hpp>

ExpertShardPtrs g_expert_ptrs[kTPSize][kMixtralLayers];

static inline size_t numel_from_shape(const std::vector<int> &shp)
{
    size_t n = 1;
    for (int x : shp)
        n *= (size_t)x;
    return n;
}

static inline bool is_bf16_dtype(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    return (s == "bf16" || s == "bfloat16");
}

static inline size_t align_up(size_t value, size_t alignment)
{
    if (!alignment)
        return value;
    const size_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

const TensorMeta &TensorRegistry::at(const std::string &tensor) const
{
    auto it = tensor_ptr_map.find(tensor);
    if (it == tensor_ptr_map.end())
        throw std::runtime_error("missing tensor");
    return it->second;
}

TensorRegistry::~TensorRegistry()
{
    try
    {
        free();
    }
    catch (...)
    {
    }
}

TensorAccess TensorRegistry::resolve(const std::string &name) const
{
    const TensorMeta &meta = at(name);
    return {meta.device_ptr, meta.device, meta.byte_size};
}

void *TensorRegistry::get_tensor_ptr(const std::string &name) const
{
    return resolve(name).ptr;
}

void TensorRegistry::free()
{
    tensor_ptr_map.clear();
    weights = ModelWeights{};
    if (device_store.base)
    {
        HIP_CALL(hipFree(device_store.base));
        device_store.base = nullptr;
    }
    device_store.allocated_bytes = 0;
    device_store.used_bytes = 0;
}

void TensorRegistry::build(const std::unordered_map<std::string, FileInfo> &files,
                           const json &weight_map,
                           const ModelConfig &cfg,
                           int tp_rank)
{
    free();

    std::memset(g_expert_ptrs[tp_rank], 0, sizeof(g_expert_ptrs[tp_rank]));

    static_assert(kMixtralLayers == 32, "");
    constexpr size_t kAlignment = 128;

    if (cfg.n_layers != kMixtralLayers)
        throw std::runtime_error("n_layers mismatch");
    if (cfg.num_experts != kMixtralExperts)
        throw std::runtime_error("experts mismatch");
    if (tp_rank < 0 || tp_rank >= kTPSize)
        throw std::runtime_error("bad tp_rank");

    const int H = cfg.dim;
    const int Hmid = cfg.hidden_dim;
    const int Nh = cfg.n_heads;
    const int Nkv = cfg.n_kv_heads;
    const int head_dim = cfg.head_dim;
    const int kv_dim = Nkv * head_dim;
    const int vocab = cfg.vocab_size;
    const int E = cfg.num_experts;

    if ((H % kTPSize) || (Hmid % kTPSize) || (Nh % kTPSize) || (Nkv % kTPSize))
        throw std::runtime_error("tp divisibility");

    const int Hloc = H / kTPSize;
    const int Hmid_loc = Hmid / kTPSize;
    const int Nh_loc = Nh / kTPSize;
    const int Nkv_loc = Nkv / kTPSize;
    const int kv_dim_loc = kv_dim / kTPSize;

    std::unordered_map<std::string, const bf16 *> host_ptrs;
    std::unordered_map<std::string, std::vector<int>> host_shapes;
    host_ptrs.reserve(weight_map.size());

    for (auto &kvv : weight_map.items())
    {
        const std::string tensor_name = kvv.key();
        const std::string file_name = kvv.value().get<std::string>();
        auto fit = files.find(file_name);
        if (fit == files.end())
            throw std::runtime_error("missing file " + file_name);
        const FileInfo &finfo = fit->second;
        if (!finfo.header_meta.contains(tensor_name))
            throw std::runtime_error("missing meta " + tensor_name);

        const json &meta = finfo.header_meta.at(tensor_name);
        const uint64_t s = meta["data_offsets"][0].get<uint64_t>();
        const uint64_t e0 = meta["data_offsets"][1].get<uint64_t>();
        const size_t src_size = (size_t)(e0 - s);

        std::string dtype = meta["dtype"].get<std::string>();
        if (!is_bf16_dtype(dtype))
            throw std::runtime_error("dtype");

        std::vector<int> shape = meta["shape"].get<std::vector<int>>();
        const size_t numel = numel_from_shape(shape);
        if (numel * sizeof(bf16) != src_size)
            throw std::runtime_error("size mismatch " + tensor_name);

        const char *file_base = static_cast<const char *>(finfo.device_base_ptr);
        const bf16 *src_ptr = reinterpret_cast<const bf16 *>(file_base + finfo.data_offset + (size_t)s);

        host_ptrs.emplace(tensor_name, src_ptr);
        host_shapes.emplace(tensor_name, std::move(shape));
    }

    size_t offset = 0;
    auto reserve = [&](size_t bytes)
    { size_t a = align_up(offset, kAlignment); offset = a + bytes; return a; };
    auto assign = [&](size_t off)
    { return reinterpret_cast<bf16 *>(static_cast<char *>(device_store.base) + off); };

    const size_t gamma_bytes_full = (size_t)H * sizeof(bf16);
    const size_t q_bytes = (size_t)H * (size_t)Hloc * sizeof(bf16);
    const size_t k_bytes = (size_t)H * (size_t)kv_dim_loc * sizeof(bf16);
    const size_t v_bytes = k_bytes;
    const size_t o_bytes = (size_t)Hloc * (size_t)H * sizeof(bf16);

    const size_t gate_bytes = (size_t)E * (size_t)H * sizeof(bf16);

    const size_t w13_bytes = (size_t)E * (size_t)(2 * Hmid_loc) * (size_t)H * sizeof(bf16);

    const size_t w2_bytes = (size_t)E * (size_t)H * (size_t)Hmid_loc * sizeof(bf16);
    const size_t embed_bytes = (size_t)vocab * (size_t)H * sizeof(bf16);
    const size_t gate_bytes_full = (size_t)H * (size_t)E * sizeof(bf16);

    const size_t lm_bytes = (tp_rank == 0) ? ((size_t)vocab * (size_t)H * sizeof(bf16)) : 0;

    struct OffL
    {
        size_t gamma1, q, k, v, o, gate, w13, w2, gamma2;
    };
    std::array<OffL, kMixtralLayers> off{};

    for (int l = 0; l < kMixtralLayers; ++l)
    {
        off[l].gamma1 = reserve(gamma_bytes_full);
        off[l].q = reserve(q_bytes);
        off[l].k = reserve(k_bytes);
        off[l].v = reserve(v_bytes);
        off[l].o = reserve(o_bytes);
        off[l].gate = reserve(gate_bytes_full);
        off[l].w13 = reserve(w13_bytes);
        off[l].w2 = reserve(w2_bytes);
        off[l].gamma2 = reserve(gamma_bytes_full);
    }
    const size_t embed_off = reserve(embed_bytes);
    const size_t final_off = reserve(gamma_bytes_full);
    const size_t lm_off = (lm_bytes ? reserve(lm_bytes) : (size_t)0);

    if (offset)
    {
        HIP_CALL(hipMalloc(&device_store.base, align_up(offset, kAlignment)));
        device_store.allocated_bytes = align_up(offset, kAlignment);
        device_store.used_bytes = offset;
    }

    for (auto &L : weights.layers)
        L = LayerWeights{};

    auto reg = [&](const std::string &name, bf16 *ptr, const std::vector<int> &shape)
    {
        TensorMeta m;
        m.device_ptr = ptr;
        m.byte_size = numel_from_shape(shape) * sizeof(bf16);
        m.shape = shape;
        m.dtype = "bfloat16";
        m.device = tp_rank;
        tensor_ptr_map[name] = m;
    };

    auto copy_gamma_full = [&](const bf16 *src, bf16 *dst)
    { HIP_CALL(hipMemcpyAsync(dst, src, gamma_bytes_full, hipMemcpyHostToDevice)); };

    auto copy_col_shard = [&](const bf16 *src, int rows, int cols_total, bf16 *dst)
    {
        const int cols_loc = cols_total / kTPSize;
        const size_t width = (size_t)cols_loc * sizeof(bf16);
        const size_t src_pitch = (size_t)cols_total * sizeof(bf16);
        const size_t dst_pitch = (size_t)cols_loc * sizeof(bf16);
        const bf16 *src_off = src + (size_t)tp_rank * cols_loc;
        HIP_CALL(hipMemcpy2DAsync(dst, dst_pitch, src_off, src_pitch, width, rows, hipMemcpyHostToDevice));
    };

    auto copy_row_shard = [&](const bf16 *src, int rows_total, int cols, bf16 *dst)
    {
        const int rows_loc = rows_total / kTPSize;
        const size_t bytes = (size_t)rows_loc * (size_t)cols * sizeof(bf16);
        const bf16 *src_off = src + (size_t)tp_rank * rows_loc * (size_t)cols;
        HIP_CALL(hipMemcpyAsync(dst, src_off, bytes, hipMemcpyHostToDevice));
    };

    const std::vector<int> gamma_shape_full = {H};
    const std::vector<int> q_shape = {Hloc, H};
    const std::vector<int> k_shape = {kv_dim_loc, H};
    const std::vector<int> v_shape = {kv_dim_loc, H};
    const std::vector<int> o_shape = {H, Hloc};

    const std::vector<int> gate_shape_full = {E, H};
    const std::vector<int> w13_shape = {E, 2 * Hmid_loc, H}; // (2*Hmid_loc, H)
    const std::vector<int> w1_shape = {E, Hmid_loc, H};      // (Hmid_loc, H)
    const std::vector<int> w3_shape = {E, Hmid_loc, H};      // (Hmid_loc, H)
    const std::vector<int> w2_shape = {E, H, Hmid_loc};
    const std::vector<int> embed_shape = {vocab, H};

    for (int l = 0; l < kMixtralLayers; ++l)
    {
        auto &dst = weights.layers[(size_t)l];
        dst.gamma1 = assign(off[l].gamma1);
        dst.q_proj = assign(off[l].q);
        dst.k_proj = assign(off[l].k);
        dst.v_proj = assign(off[l].v);
        dst.o_proj = assign(off[l].o);
        dst.w13_col = assign(off[l].w13);
        dst.w2_row = assign(off[l].w2);
        dst.gamma2 = assign(off[l].gamma2);
        dst.gate = assign(off[l].gate);

        dst.w1_col = dst.w13_col;
        dst.w3_col = dst.w13_col + (size_t)E * (size_t)H * (size_t)Hmid_loc;

        const std::string base = "model.layers." + std::to_string(l) + ".";

        copy_gamma_full(host_ptrs.at(base + "input_layernorm.weight"), dst.gamma1);

        copy_row_shard(host_ptrs.at(base + "self_attn.q_proj.weight"), H, H, dst.q_proj);
        copy_row_shard(host_ptrs.at(base + "self_attn.k_proj.weight"), kv_dim, H, dst.k_proj);
        copy_row_shard(host_ptrs.at(base + "self_attn.v_proj.weight"), kv_dim, H, dst.v_proj);

        copy_col_shard(host_ptrs.at(base + "self_attn.o_proj.weight"), H, H, dst.o_proj);

        {
            const bf16 *src_gate = host_ptrs.at(base + "block_sparse_moe.gate.weight");
            const auto &gshape = host_shapes.at(base + "block_sparse_moe.gate.weight");
            if (gshape.size() != 2 || gshape[0] != E || gshape[1] != H)
                throw std::runtime_error("gate weight expect [E, H]");
            HIP_CALL(hipMemcpyAsync(dst.gate, src_gate, gate_bytes_full, hipMemcpyHostToDevice));
        }

        for (int e = 0; e < kMixtralExperts; ++e)
        {
            const std::string px = base + "block_sparse_moe.experts." + std::to_string(e) + ".";

            bf16 *w13_e = dst.w13_col + (size_t)e * (size_t)(2 * Hmid_loc) * (size_t)H;
            bf16 *w1_dst = w13_e;
            bf16 *w3_dst = w13_e + (size_t)Hmid_loc * (size_t)H;

            copy_row_shard(host_ptrs.at(px + "w1.weight"),
                           Hmid, H, w1_dst);
            copy_row_shard(host_ptrs.at(px + "w3.weight"),
                           Hmid, H, w3_dst);

            bf16 *w2_dst = dst.w2_row + (size_t)e * (size_t)H * (size_t)Hmid_loc;
            copy_col_shard(host_ptrs.at(px + "w2.weight"),
                           H, Hmid, w2_dst);

            g_expert_ptrs[tp_rank][l].W1_row[e] = w1_dst;
            g_expert_ptrs[tp_rank][l].W3_row[e] = w3_dst;
            g_expert_ptrs[tp_rank][l].W2_col[e] = w2_dst;
        }

        copy_gamma_full(host_ptrs.at(base + "post_attention_layernorm.weight"), dst.gamma2);

        auto reg_rank = [&](const std::string &tag, bf16 *p, const std::vector<int> &shp)
        { reg("model.layers." + std::to_string(l) + "." + tag, p, shp); };

        reg_rank("input_ln.gamma", dst.gamma1, gamma_shape_full);
        reg_rank("self_attn.q_proj.weight", dst.q_proj, q_shape);
        reg_rank("self_attn.k_proj.weight", dst.k_proj, k_shape);
        reg_rank("self_attn.v_proj.weight", dst.v_proj, v_shape);
        reg_rank("self_attn.o_proj.weight", dst.o_proj, o_shape);

        reg_rank("moe.gate.weight", dst.gate, gate_shape_full);
        reg_rank("moe.w13_col", dst.w13_col, w13_shape);
        reg_rank("moe.w1_col", dst.w1_col, w1_shape);
        reg_rank("moe.w3_col", dst.w3_col, w3_shape);
        reg_rank("moe.w2_row", dst.w2_row, w2_shape);

        reg_rank("post_ln.gamma", dst.gamma2, gamma_shape_full);
    }

    weights.embed_tokens = assign(embed_off);
    HIP_CALL(hipMemcpyAsync(weights.embed_tokens,
                            host_ptrs.at("model.embed_tokens.weight"),
                            embed_bytes, hipMemcpyHostToDevice));
    reg("model.embed_tokens", weights.embed_tokens, embed_shape);

    weights.final_norm = assign(final_off);
    HIP_CALL(hipMemcpyAsync(weights.final_norm,
                            host_ptrs.at("model.norm.weight"),
                            gamma_bytes_full, hipMemcpyHostToDevice));
    reg("model.norm", weights.final_norm, gamma_shape_full);

    if (tp_rank == 0)
    {
        weights.lm_head = assign(lm_off);
        const auto &lm_shape_host = host_shapes.at("lm_head.weight");
        if (lm_shape_host.size() != 2 || lm_shape_host[0] != vocab || lm_shape_host[1] != H)
            throw std::runtime_error("lm_head: expect [vocab, H]");
        HIP_CALL(hipMemcpyAsync(weights.lm_head,
                                host_ptrs.at("lm_head.weight"),
                                (size_t)vocab * (size_t)H * sizeof(bf16),
                                hipMemcpyHostToDevice));
        reg("lm_head", weights.lm_head, std::vector<int>{vocab, H});
    }
    else
    {
        weights.lm_head = nullptr;
    }

    HIP_CALL(hipDeviceSynchronize());
}

void load_weights_single_device(const std::string &folder,
                                const ModelConfig &cfg,
                                std::unordered_map<std::string, std::string> &weight_map_out,
                                uint64_t &total_size_out,
                                TensorRegistry &registry,
                                ModelWeights &weights_out,
                                std::unordered_map<std::string, FileInfo> &files_out,
                                int device)
{
    std::string index_path = folder;
    if (index_path.back() != '/')
        index_path += '/';
    index_path += "model.safetensors.index.json";

    std::ifstream in(index_path);
    if (!in)
        throw std::runtime_error("open index");
    json index_json;
    in >> index_json;
    total_size_out = index_json["metadata"]["total_size"].get<uint64_t>();

    weight_map_out.clear();
    for (auto &kv : index_json["weight_map"].items())
    {
        weight_map_out[kv.key()] = kv.value().get<std::string>();
    }

    std::vector<std::string> sf_paths;
    sf_paths.reserve(weight_map_out.size());
    for (auto &kv : weight_map_out)
    {
        std::string s = folder;
        if (s.back() != '/')
            s += '/';
        s += kv.second;
        if (std::find(sf_paths.begin(), sf_paths.end(), s) == sf_paths.end())
            sf_paths.push_back(s);
    }
    std::sort(sf_paths.begin(), sf_paths.end());

    std::unordered_map<std::string, FileInfo> host_files;
    for (auto &sf_path : sf_paths)
    {
        std::string file_name = sf_path;
        size_t last_slash = file_name.find_last_of('/');
        if (last_slash != std::string::npos)
            file_name = file_name.substr(last_slash + 1);

        int fd = open(sf_path.c_str(), O_RDONLY);
        if (fd < 0)
            throw std::runtime_error("open " + sf_path);

        struct stat st;
        if (fstat(fd, &st) != 0)
        {
            close(fd);
            throw std::runtime_error("stat " + sf_path);
        }
        size_t file_size = (size_t)st.st_size;

        void *mmapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mmapped == MAP_FAILED)
        {
            close(fd);
            throw std::runtime_error("mmap " + sf_path);
        }

        uint64_t header_len = *(uint64_t *)mmapped;

        FileInfo info;
        info.device_base_ptr = mmapped;
        info.data_offset = sizeof(uint64_t) + (size_t)header_len;
        info.data_size = file_size - info.data_offset;
        info.header_meta = json::parse(std::string(
            (char *)mmapped + sizeof(uint64_t),
            (char *)mmapped + sizeof(uint64_t) + header_len));

        host_files[file_name] = info;
        close(fd);
    }

    json wm = json::object();
    for (auto &kv : weight_map_out)
        wm[kv.first] = kv.second;

    HIP_CALL(hipSetDevice(device));
    registry.build(host_files, wm, cfg, device);
    weights_out = registry.weights;

    for (auto &kv : host_files)
    {
        void *p = kv.second.device_base_ptr;
        size_t total = kv.second.data_offset + kv.second.data_size;
        munmap(p, total);
    }
    files_out = std::move(host_files);
}