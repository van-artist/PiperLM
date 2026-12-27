#include <model/Model.hpp>
#include <tokenizer/Tokenizer.hpp>
#include <backend/Backend.hpp>
#include <engine/RuntimeState.hpp>
#include <engine/KVCache.hpp>
#include <utils.hpp>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

static inline float to_f32(bf16 x) { return __bfloat162float(x); }

static double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b)
{
    if (a.size() != b.size())
        return 1e30;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
        m = std::max(m, std::abs((double)a[i] - b[i]));
    return m;
}

int main(int argc, char **argv)
{
    if (argc < 2 || !*argv[1]) {
        std::cerr << "Usage: " << argv[0] << " MODEL_DIR [options]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const int B = (argc >= 3) ? std::atoi(argv[2]) : 4;
    const int Lpick = (argc >= 4) ? std::atoi(argv[3]) : 0; // 取第几层做对比

    Model model(model_path);
    Backend backend;

    const auto &cfg = model.config();
    const int H = cfg.dim, Hloc = H / 2, Nhloc = cfg.n_heads / 2, Nkvloc = cfg.n_kv_heads / 2, Dh = cfg.head_dim;

    RuntimeState rts0, rts1;
    HIP_CALL(hipSetDevice(0));
    rts0.allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, B);
    HIP_CALL(hipSetDevice(1));
    rts1.allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, B);

    // 广播 RoPE 之类不用；只做到 qkv 前
    std::vector<int> tok(B, cfg.bos_token_id);

    // x_full = Emb(token)
    for (int b = 0; b < B; ++b)
    {
        HIP_CALL(hipSetDevice(0));
        const bf16 *src0 = model.weights(0).embed_tokens + (size_t)tok[b] * (size_t)H;
        HIP_CALL(hipMemcpyAsync(rts0.x_full_ptr(b), src0, sizeof(bf16) * H, hipMemcpyDeviceToDevice, backend.compute_stream(0)));
        HIP_CALL(hipSetDevice(1));
        const bf16 *src1 = model.weights(1).embed_tokens + (size_t)tok[b] * (size_t)H;
        HIP_CALL(hipMemcpyAsync(rts1.x_full_ptr(b), src1, sizeof(bf16) * H, hipMemcpyDeviceToDevice, backend.compute_stream(1)));
    }
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    // split -> x
    HIP_CALL(hipSetDevice(0));
    for (int b = 0; b < B; ++b)
        HIP_CALL(hipMemcpyAsync(rts0.x_ptr(b), rts0.x_full_ptr(b) + 0, sizeof(bf16) * Hloc, hipMemcpyDeviceToDevice, backend.compute_stream(0)));
    HIP_CALL(hipSetDevice(1));
    for (int b = 0; b < B; ++b)
        HIP_CALL(hipMemcpyAsync(rts1.x_ptr(b), rts1.x_full_ptr(b) + Hloc, sizeof(bf16) * Hloc, hipMemcpyDeviceToDevice, backend.compute_stream(1)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    // pre-attn rmsnorm 到 dev0，然后广播到 dev1
    HIP_CALL(hipSetDevice(0));
    backend.rmsnorm_batch(rts0.x_norm_ptr(0), rts0.x_full_ptr(0), model.weights(0).layers[Lpick].gamma1, H, B, backend.compute_stream(0));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipSetDevice(1));
    for (int b = 0; b < B; ++b)
        d2d_copy_bf16(rts1.x_norm_ptr(b), 1, rts0.x_norm_ptr(b), 0, H);

    // 1) 逐样本参考：q_ref/k_ref/v_ref
    for (int b = 0; b < B; ++b)
    {
        backend.matmul_row_tp2({rts0.q_ptr(b), rts1.q_ptr(b)},
                               {model.weights(0).layers[Lpick].q_proj, model.weights(1).layers[Lpick].q_proj},
                               {rts0.x_norm_ptr(b), rts1.x_norm_ptr(b)},
                               Nhloc * Dh, 1, H, {backend.compute_stream(0), backend.compute_stream(1)});
        backend.matmul_row_tp2({rts0.k_ptr(b), rts1.k_ptr(b)},
                               {model.weights(0).layers[Lpick].k_proj, model.weights(1).layers[Lpick].k_proj},
                               {rts0.x_norm_ptr(b), rts1.x_norm_ptr(b)},
                               Nkvloc * Dh, 1, H, {backend.compute_stream(0), backend.compute_stream(1)});
        backend.matmul_row_tp2({rts0.v_ptr(b), rts1.v_ptr(b)},
                               {model.weights(0).layers[Lpick].v_proj, model.weights(1).layers[Lpick].v_proj},
                               {rts0.x_norm_ptr(b), rts1.x_norm_ptr(b)},
                               Nkvloc * Dh, 1, H, {backend.compute_stream(0), backend.compute_stream(1)});
    }
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    // 把参考结果拷回
    const int qsz = Nhloc * Dh, kvsz = Nkvloc * Dh;
    std::vector<float> q_ref(B * 2 * qsz), k_ref(B * 2 * kvsz), v_ref(B * 2 * kvsz);
    {
        for (int b = 0; b < B; ++b)
        {
            std::vector<bf16> tmp0(qsz), tmp1(qsz);
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0.q_ptr(b), sizeof(bf16) * qsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1.q_ptr(b), sizeof(bf16) * qsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < qsz; ++i)
            {
                q_ref[(b * 2 * qsz) + i] = to_f32(tmp0[i]);
            }
            for (int i = 0; i < qsz; ++i)
            {
                q_ref[(b * 2 * qsz) + qsz + i] = to_f32(tmp1[i]);
            }
            tmp0.assign(kvsz, {});
            tmp1.assign(kvsz, {});
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0.k_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1.k_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < kvsz; ++i)
            {
                k_ref[(b * 2 * kvsz) + i] = to_f32(tmp0[i]);
            }
            for (int i = 0; i < kvsz; ++i)
            {
                k_ref[(b * 2 * kvsz) + kvsz + i] = to_f32(tmp1[i]);
            }
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0.v_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1.v_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < kvsz; ++i)
            {
                v_ref[(b * 2 * kvsz) + i] = to_f32(tmp0[i]);
            }
            for (int i = 0; i < kvsz; ++i)
            {
                v_ref[(b * 2 * kvsz) + kvsz + i] = to_f32(tmp1[i]);
            }
        }
    }

    // 2) 错误用法：直接把 n=B 塞进现有 API（会覆盖参考区，所以先清零到另一片）
    RuntimeState rts0_wrong, rts1_wrong;
    HIP_CALL(hipSetDevice(0));
    rts0_wrong.allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, B);
    HIP_CALL(hipSetDevice(1));
    rts1_wrong.allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, B);
    // 拷入同样 x_norm
    for (int b = 0; b < B; ++b)
    {
        HIP_CALL(hipSetDevice(0));
        HIP_CALL(hipMemcpy(rts0_wrong.x_norm_ptr(b), rts0.x_norm_ptr(b), sizeof(bf16) * H, hipMemcpyDeviceToDevice));
        HIP_CALL(hipSetDevice(1));
        HIP_CALL(hipMemcpy(rts1_wrong.x_norm_ptr(b), rts1.x_norm_ptr(b), sizeof(bf16) * H, hipMemcpyDeviceToDevice));
    }
    // 直接 n=B
    backend.matmul_row_tp2({rts0_wrong.q_ptr(0), rts1_wrong.q_ptr(0)},
                           {model.weights(0).layers[Lpick].q_proj, model.weights(1).layers[Lpick].q_proj},
                           {rts0_wrong.x_norm_ptr(0), rts1_wrong.x_norm_ptr(0)},
                           Nhloc * Dh, B, H, {backend.compute_stream(0), backend.compute_stream(1)});
    backend.matmul_row_tp2({rts0_wrong.k_ptr(0), rts1_wrong.k_ptr(0)},
                           {model.weights(0).layers[Lpick].k_proj, model.weights(1).layers[Lpick].k_proj},
                           {rts0_wrong.x_norm_ptr(0), rts1_wrong.x_norm_ptr(0)},
                           Nkvloc * Dh, B, H, {backend.compute_stream(0), backend.compute_stream(1)});
    backend.matmul_row_tp2({rts0_wrong.v_ptr(0), rts1_wrong.v_ptr(0)},
                           {model.weights(0).layers[Lpick].v_proj, model.weights(1).layers[Lpick].v_proj},
                           {rts0_wrong.x_norm_ptr(0), rts1_wrong.x_norm_ptr(0)},
                           Nkvloc * Dh, B, H, {backend.compute_stream(0), backend.compute_stream(1)});
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    std::vector<float> q_wrong(B * 2 * qsz), k_wrong(B * 2 * kvsz), v_wrong(B * 2 * kvsz);
    {
        for (int b = 0; b < B; ++b)
        {
            std::vector<bf16> tmp0(qsz), tmp1(qsz);
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0_wrong.q_ptr(b), sizeof(bf16) * qsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1_wrong.q_ptr(b), sizeof(bf16) * qsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < qsz; ++i)
            {
                q_wrong[(b * 2 * qsz) + i] = to_f32(tmp0[i]);
                q_wrong[(b * 2 * qsz) + qsz + i] = to_f32(tmp1[i]);
            }

            tmp0.assign(kvsz, {});
            tmp1.assign(kvsz, {});
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0_wrong.k_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1_wrong.k_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < kvsz; ++i)
            {
                k_wrong[(b * 2 * kvsz) + i] = to_f32(tmp0[i]);
                k_wrong[(b * 2 * kvsz) + kvsz + i] = to_f32(tmp1[i]);
            }

            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0_wrong.v_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1_wrong.v_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < kvsz; ++i)
            {
                v_wrong[(b * 2 * kvsz) + i] = to_f32(tmp0[i]);
                v_wrong[(b * 2 * kvsz) + kvsz + i] = to_f32(tmp1[i]);
            }
        }
    }

    // 3) 打包修正：把 X 连成 H×B，C 连成 m×B，再一次 GEMM，然后 scatter 回原布局
    RuntimeState rts0_pack, rts1_pack;
    HIP_CALL(hipSetDevice(0));
    rts0_pack.allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, B);
    HIP_CALL(hipSetDevice(1));
    rts1_pack.allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, B);
    // pack X
    bf16 *X0 = nullptr, *X1 = nullptr;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMalloc(&X0, sizeof(bf16) * (size_t)H * (size_t)B));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMalloc(&X1, sizeof(bf16) * (size_t)H * (size_t)B));
    for (int b = 0; b < B; ++b)
    {
        HIP_CALL(hipSetDevice(0));
        HIP_CALL(hipMemcpyAsync(X0 + (size_t)b * (size_t)H, rts0.x_norm_ptr(b), sizeof(bf16) * H, hipMemcpyDeviceToDevice, backend.compute_stream(0)));
        HIP_CALL(hipSetDevice(1));
        HIP_CALL(hipMemcpyAsync(X1 + (size_t)b * (size_t)H, rts1.x_norm_ptr(b), sizeof(bf16) * H, hipMemcpyDeviceToDevice, backend.compute_stream(1)));
    }
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    // C 连续输出缓冲
    bf16 *Q0 = nullptr, *Q1 = nullptr, *K0 = nullptr, *K1 = nullptr, *V0 = nullptr, *V1 = nullptr;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMalloc(&Q0, sizeof(bf16) * (size_t)(Nhloc * Dh) * (size_t)B));
    HIP_CALL(hipMalloc(&K0, sizeof(bf16) * (size_t)(Nkvloc * Dh) * (size_t)B));
    HIP_CALL(hipMalloc(&V0, sizeof(bf16) * (size_t)(Nkvloc * Dh) * (size_t)B));
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMalloc(&Q1, sizeof(bf16) * (size_t)(Nhloc * Dh) * (size_t)B));
    HIP_CALL(hipMalloc(&K1, sizeof(bf16) * (size_t)(Nkvloc * Dh) * (size_t)B));
    HIP_CALL(hipMalloc(&V1, sizeof(bf16) * (size_t)(Nkvloc * Dh) * (size_t)B));

    // 还是用你现有的 matmul_row_tp2，但输入输出都是连续矩阵了，n=B 才成立
    backend.matmul_row_tp2({Q0, Q1},
                           {model.weights(0).layers[Lpick].q_proj, model.weights(1).layers[Lpick].q_proj},
                           {X0, X1},
                           Nhloc * Dh, B, H, {backend.compute_stream(0), backend.compute_stream(1)});
    backend.matmul_row_tp2({K0, K1},
                           {model.weights(0).layers[Lpick].k_proj, model.weights(1).layers[Lpick].k_proj},
                           {X0, X1},
                           Nkvloc * Dh, B, H, {backend.compute_stream(0), backend.compute_stream(1)});
    backend.matmul_row_tp2({V0, V1},
                           {model.weights(0).layers[Lpick].v_proj, model.weights(1).layers[Lpick].v_proj},
                           {X0, X1},
                           Nkvloc * Dh, B, H, {backend.compute_stream(0), backend.compute_stream(1)});
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    // scatter 回 rts*_pack 的分块布局
    for (int b = 0; b < B; ++b)
    {
        HIP_CALL(hipSetDevice(0));
        HIP_CALL(hipMemcpyAsync(rts0_pack.q_ptr(b), Q0 + (size_t)b * (size_t)(Nhloc * Dh), sizeof(bf16) * (Nhloc * Dh), hipMemcpyDeviceToDevice, backend.compute_stream(0)));
        HIP_CALL(hipMemcpyAsync(rts0_pack.k_ptr(b), K0 + (size_t)b * (size_t)(Nkvloc * Dh), sizeof(bf16) * (Nkvloc * Dh), hipMemcpyDeviceToDevice, backend.compute_stream(0)));
        HIP_CALL(hipMemcpyAsync(rts0_pack.v_ptr(b), V0 + (size_t)b * (size_t)(Nkvloc * Dh), sizeof(bf16) * (Nkvloc * Dh), hipMemcpyDeviceToDevice, backend.compute_stream(0)));
        HIP_CALL(hipSetDevice(1));
        HIP_CALL(hipMemcpyAsync(rts1_pack.q_ptr(b), Q1 + (size_t)b * (size_t)(Nhloc * Dh), sizeof(bf16) * (Nhloc * Dh), hipMemcpyDeviceToDevice, backend.compute_stream(1)));
        HIP_CALL(hipMemcpyAsync(rts1_pack.k_ptr(b), K1 + (size_t)b * (size_t)(Nkvloc * Dh), sizeof(bf16) * (Nkvloc * Dh), hipMemcpyDeviceToDevice, backend.compute_stream(1)));
        HIP_CALL(hipMemcpyAsync(rts1_pack.v_ptr(b), V1 + (size_t)b * (size_t)(Nkvloc * Dh), sizeof(bf16) * (Nkvloc * Dh), hipMemcpyDeviceToDevice, backend.compute_stream(1)));
    }
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(0)));
    HIP_CALL(hipStreamSynchronize(backend.compute_stream(1)));

    // 回读 packed 版本
    std::vector<float> q_pack(B * 2 * qsz), k_pack(B * 2 * kvsz), v_pack(B * 2 * kvsz);
    {
        for (int b = 0; b < B; ++b)
        {
            std::vector<bf16> tmp0(qsz), tmp1(qsz);
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0_pack.q_ptr(b), sizeof(bf16) * qsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1_pack.q_ptr(b), sizeof(bf16) * qsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < qsz; ++i)
            {
                q_pack[(b * 2 * qsz) + i] = to_f32(tmp0[i]);
                q_pack[(b * 2 * qsz) + qsz + i] = to_f32(tmp1[i]);
            }

            tmp0.assign(kvsz, {});
            tmp1.assign(kvsz, {});
            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0_pack.k_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1_pack.k_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < kvsz; ++i)
            {
                k_pack[(b * 2 * kvsz) + i] = to_f32(tmp0[i]);
                k_pack[(b * 2 * kvsz) + kvsz + i] = to_f32(tmp1[i]);
            }

            HIP_CALL(hipSetDevice(0));
            HIP_CALL(hipMemcpy(tmp0.data(), rts0_pack.v_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            HIP_CALL(hipSetDevice(1));
            HIP_CALL(hipMemcpy(tmp1.data(), rts1_pack.v_ptr(b), sizeof(bf16) * kvsz, hipMemcpyDeviceToHost));
            for (int i = 0; i < kvsz; ++i)
            {
                v_pack[(b * 2 * kvsz) + i] = to_f32(tmp0[i]);
                v_pack[(b * 2 * kvsz) + kvsz + i] = to_f32(tmp1[i]);
            }
        }
    }

    std::cout.setf(std::ios::fixed);
    std::cout.precision(6);
    std::cout << "[Q] wrong_vs_ref=" << max_abs_diff(q_wrong, q_ref)
              << " packed_vs_ref=" << max_abs_diff(q_pack, q_ref) << "\n";
    std::cout << "[K] wrong_vs_ref=" << max_abs_diff(k_wrong, k_ref)
              << " packed_vs_ref=" << max_abs_diff(k_pack, k_ref) << "\n";
    std::cout << "[V] wrong_vs_ref=" << max_abs_diff(v_wrong, v_ref)
              << " packed_vs_ref=" << max_abs_diff(v_pack, v_ref) << "\n";

    return 0;
}