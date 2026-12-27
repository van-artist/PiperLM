#pragma once
#include <cstddef>
#include <utils/utils.hpp>
#include <ModelConfig.hpp>

class KVCache
{
public:
    KVCache(int max_context_len, int kv_head_len, int kv_head_num, int layer_num, int batch_size);
    KVCache(const ModelConfig &cfg, int batch_size);

    ~KVCache();

    bf16 *kv_cache_base = nullptr;
    int max_context_len = 0;
    int kv_head_len = 0;
    int kv_head_num = 0;
    int kv_len = 0;
    int device_kv_len = 0;
    int layer_num = 0;
    int batch_size = 0;

    size_t kv_cache_size = 0;
    size_t layer_strid = 0;
    size_t kv_strid = 0;
    size_t prompt_strid = 0;
    size_t head_strid = 0;
    size_t pos_strid = 0;

    [[nodiscard]] inline bf16 *get_layer_kv_base(int layer_idx) const noexcept
    {
        return kv_cache_base + size_t(layer_idx) * layer_strid;
    }

    // 便捷：直接取本层 K/V 分区的起始基址，避免手动 +kv_strid
    [[nodiscard]] inline bf16 *get_k_layer_base(int layer_idx) const noexcept
    {
        return kv_cache_base + size_t(layer_idx) * layer_strid + size_t(0) * kv_strid;
    }
    [[nodiscard]] inline bf16 *get_v_layer_base(int layer_idx) const noexcept
    {
        return kv_cache_base + size_t(layer_idx) * layer_strid + size_t(1) * kv_strid;
    }

    // 按 token（固定 prompt,pos）的一整块（所有头）基址：用于2D写入/读取
    [[nodiscard]] inline bf16 *get_k_token_base(int layer_idx, int prompt_idx, int pos_idx) const noexcept
    {
        const size_t off =
            size_t(layer_idx) * layer_strid +
            size_t(0) * kv_strid +
            size_t(prompt_idx) * prompt_strid +
            size_t(0) * head_strid +
            size_t(pos_idx) * pos_strid;
        return kv_cache_base + off;
    }

    [[nodiscard]] inline bf16 *get_v_token_base(int layer_idx, int prompt_idx, int pos_idx) const noexcept
    {
        const size_t off =
            size_t(layer_idx) * layer_strid +
            size_t(1) * kv_strid +
            size_t(prompt_idx) * prompt_strid +
            size_t(0) * head_strid +
            size_t(pos_idx) * pos_strid;
        return kv_cache_base + off;
    }

    // 单个 head 在某 pos 的基址：注意力按 head 取 [T×Dh] 时行距=pos_strid=head_dim
    [[nodiscard]] inline bf16 *get_k_head_base(int layer_idx, int prompt_idx, int head_idx, int pos_idx) const noexcept
    {
        const size_t off =
            size_t(layer_idx) * layer_strid +
            size_t(0) * kv_strid +
            size_t(prompt_idx) * prompt_strid +
            size_t(head_idx) * head_strid +
            size_t(pos_idx) * pos_strid;
        return kv_cache_base + off;
    }

    [[nodiscard]] inline bf16 *get_v_head_base(int layer_idx, int prompt_idx, int head_idx, int pos_idx) const noexcept
    {
        const size_t off =
            size_t(layer_idx) * layer_strid +
            size_t(1) * kv_strid +
            size_t(prompt_idx) * prompt_strid +
            size_t(head_idx) * head_strid +
            size_t(pos_idx) * pos_strid;
        return kv_cache_base + off;
    }

    // 按 token 一次性写所有头：src 需按 [head][head_dim] 连续（每头 head_dim 连续，头与头相邻）
    [[nodiscard]] inline void write_k_token(int layer_idx, int prompt_idx, int pos_idx,
                                            const bf16 *src,
                                            hipStream_t stream = nullptr,
                                            hipMemcpyKind kind = hipMemcpyDeviceToDevice) const noexcept
    {
        bf16 *dst = get_k_token_base(layer_idx, prompt_idx, pos_idx);
        const size_t width_bytes = (size_t)kv_head_len * sizeof(bf16);
        const size_t height_rows = (size_t)kv_head_num;
        const size_t dpitch_bytes = (size_t)head_strid * sizeof(bf16);
        const size_t spitch_bytes = (size_t)kv_head_len * sizeof(bf16);

        if (width_bytes == 0 || height_rows == 0)
            return;

        if (dpitch_bytes == width_bytes && spitch_bytes == width_bytes)
        {
            HIP_CALL(hipMemcpyAsync(dst, src, width_bytes * height_rows, kind, stream));
            return;
        }

        for (size_t r = 0; r < height_rows; ++r)
        {
            const char *srow = reinterpret_cast<const char *>(src) + r * spitch_bytes;
            char *drow = reinterpret_cast<char *>(dst) + r * dpitch_bytes;
            HIP_CALL(hipMemcpyAsync(drow, srow, width_bytes, kind, stream));
        }
    }

    [[nodiscard]] inline void write_v_token(int layer_idx, int prompt_idx, int pos_idx,
                                            const bf16 *src,
                                            hipStream_t stream = nullptr,
                                            hipMemcpyKind kind = hipMemcpyDeviceToDevice) const noexcept
    {
        bf16 *dst = get_v_token_base(layer_idx, prompt_idx, pos_idx);
        const size_t width_bytes = (size_t)kv_head_len * sizeof(bf16);
        const size_t height_rows = (size_t)kv_head_num;
        const size_t dpitch_bytes = (size_t)head_strid * sizeof(bf16);
        const size_t spitch_bytes = (size_t)kv_head_len * sizeof(bf16);

        if (width_bytes == 0 || height_rows == 0)
            return;

        if (dpitch_bytes == width_bytes && spitch_bytes == width_bytes)
        {
            HIP_CALL(hipMemcpyAsync(dst, src, width_bytes * height_rows, kind, stream));
            return;
        }

        for (size_t r = 0; r < height_rows; ++r)
        {
            const char *srow = reinterpret_cast<const char *>(src) + r * spitch_bytes;
            char *drow = reinterpret_cast<char *>(dst) + r * dpitch_bytes;
            HIP_CALL(hipMemcpyAsync(drow, srow, width_bytes, kind, stream));
        }
    }

    inline void write_k_token_batched(int layer_idx, int pos_idx,
                                      const bf16 *src_base,          // 等同 rts[d].k_ptr(0)
                                      size_t src_batch_stride_elems, // 等同 k_stride_elems
                                      int batch_size,
                                      hipStream_t stream = nullptr,
                                      hipMemcpyKind kind = hipMemcpyDeviceToDevice) const
    {
        const size_t width_bytes = (size_t)kv_head_len * sizeof(bf16);          // X: 每行宽
        const size_t height_rows = (size_t)kv_head_num;                         // Y: 行数
        const size_t dst_pitch = (size_t)head_strid * sizeof(bf16);             // 每行步长
        const size_t src_pitch = (size_t)kv_head_len * sizeof(bf16);            // 行连续
        const size_t dst_slice = (size_t)prompt_strid * sizeof(bf16);           // Z: prompt 间距
        const size_t src_slice = (size_t)src_batch_stride_elems * sizeof(bf16); // Z: batch 间距

        if (!batch_size || !width_bytes || !height_rows)
            return;

        // 目的基址：layer_idx / pos_idx 对应第 0 号 prompt 的这个 token 的起点
        bf16 *dst0 = get_k_token_base(layer_idx, /*prompt_idx=*/0, pos_idx);

        hipMemcpy3DParms p{};
        p.kind = kind;

        // 源：pitch = 每行步长；Ysize = 行数；slicePitch = pitch*Ysize（HIP内部按此推导）
        p.srcPtr = make_hipPitchedPtr((void *)src_base, /*pitch*/ src_pitch,
                                      /*xsize*/ (size_t)kv_head_len,
                                      /*ysize*/ height_rows);
        // 目的：同理
        p.dstPtr = make_hipPitchedPtr((void *)dst0, /*pitch*/ dst_pitch,
                                      /*xsize*/ (size_t)kv_head_len,
                                      /*ysize*/ height_rows);

        // 3D 体的尺寸：X=width_bytes, Y=height_rows, Z=batch_size
        p.extent = make_hipExtent(width_bytes, height_rows, (size_t)batch_size);

        // 关键：确保“切片间距”匹配
        // HIP 约定：slicePitch = pitch * ysize。
        // 如果 prompt_strid != head_strid*kv_head_num 或 src_batch_stride != kv_head_len*kv_head_num，
        // 则不能用单次 3D 拷贝，需要回退到 per-sample 的 2D 拷贝。
        if (dst_pitch * height_rows != dst_slice || src_pitch * height_rows != src_slice)
        {
            // 回退：逐样本做一遍 2D 拷贝
            for (int i = 0; i < batch_size; ++i)
            {
                const bf16 *src_i = (const bf16 *)((const char *)src_base + i * src_slice);
                bf16 *dst_i = (bf16 *)((char *)dst0 + i * dst_slice);
                HIP_CALL(hipMemcpy2DAsync(dst_i, dst_pitch, src_i, src_pitch,
                                          width_bytes, height_rows, kind, stream));
            }
            return;
        }

        HIP_CALL(hipMemcpy3DAsync(&p, stream));
    }

    inline void write_v_token_batched(int layer_idx, int pos_idx,
                                      const bf16 *src_base,
                                      size_t src_batch_stride_elems,
                                      int batch_size,
                                      hipStream_t stream = nullptr,
                                      hipMemcpyKind kind = hipMemcpyDeviceToDevice) const
    {
        // 与 K 完全相同，只是目的基址改为 get_v_token_base
        const size_t width_bytes = (size_t)kv_head_len * sizeof(bf16);
        const size_t height_rows = (size_t)kv_head_num;
        const size_t dst_pitch = (size_t)head_strid * sizeof(bf16);
        const size_t src_pitch = (size_t)kv_head_len * sizeof(bf16);
        const size_t dst_slice = (size_t)prompt_strid * sizeof(bf16);
        const size_t src_slice = (size_t)src_batch_stride_elems * sizeof(bf16);

        if (!batch_size || !width_bytes || !height_rows)
            return;

        bf16 *dst0 = get_v_token_base(layer_idx, /*prompt_idx=*/0, pos_idx);

        hipMemcpy3DParms p{};
        p.kind = kind;
        p.srcPtr = make_hipPitchedPtr((void *)src_base, src_pitch, (size_t)kv_head_len, height_rows);
        p.dstPtr = make_hipPitchedPtr((void *)dst0, dst_pitch, (size_t)kv_head_len, height_rows);
        p.extent = make_hipExtent(width_bytes, height_rows, (size_t)batch_size);

        if (dst_pitch * height_rows != dst_slice || src_pitch * height_rows != src_slice)
        {
            for (int i = 0; i < batch_size; ++i)
            {
                const bf16 *src_i = (const bf16 *)((const char *)src_base + i * src_slice);
                bf16 *dst_i = (bf16 *)((char *)dst0 + i * dst_slice);
                HIP_CALL(hipMemcpy2DAsync(dst_i, dst_pitch, src_i, src_pitch,
                                          width_bytes, height_rows, kind, stream));
            }
            return;
        }
        HIP_CALL(hipMemcpy3DAsync(&p, stream));
    }
    // 写单个 head 的一行
    [[nodiscard]] inline void write_k_head(int layer_idx, int prompt_idx, int head_idx, int pos_idx,
                                           const bf16 *src,
                                           hipStream_t stream = nullptr,
                                           hipMemcpyKind kind = hipMemcpyDeviceToDevice) const noexcept
    {
        bf16 *dst = get_k_head_base(layer_idx, prompt_idx, head_idx, pos_idx);
        const size_t bytes = size_t(kv_head_len) * sizeof(bf16);
        HIP_CALL(hipMemcpyAsync(dst, src, bytes, kind, stream));
    }

    [[nodiscard]] inline void write_v_head(int layer_idx, int prompt_idx, int head_idx, int pos_idx,
                                           const bf16 *src,
                                           hipStream_t stream = nullptr,
                                           hipMemcpyKind kind = hipMemcpyDeviceToDevice) const noexcept
    {
        bf16 *dst = get_v_head_base(layer_idx, prompt_idx, head_idx, pos_idx);
        const size_t bytes = size_t(kv_head_len) * sizeof(bf16);
        HIP_CALL(hipMemcpyAsync(dst, src, bytes, kind, stream));
    }

    // 读取接口（token 级别：按 [head][head_dim] 排布回到 dst）
    [[nodiscard]] inline void read_k_token(int layer_idx, int prompt_idx, int pos_idx,
                                           bf16 *dst,
                                           hipStream_t stream = nullptr,
                                           hipMemcpyKind kind = hipMemcpyDeviceToHost) const noexcept
    {
        const bf16 *src = get_k_token_base(layer_idx, prompt_idx, pos_idx);
        const size_t width_bytes = size_t(kv_head_len) * sizeof(bf16);
        const size_t height_rows = size_t(kv_head_num);
        const size_t spitch_bytes = size_t(head_strid) * sizeof(bf16);
        const size_t dpitch_bytes = size_t(kv_head_len) * sizeof(bf16);
        HIP_CALL(hipMemcpy2DAsync(dst, dpitch_bytes, src, spitch_bytes,
                                  width_bytes, height_rows, kind, stream));
    }

    [[nodiscard]] inline void read_v_token(int layer_idx, int prompt_idx, int pos_idx,
                                           bf16 *dst,
                                           hipStream_t stream = nullptr,
                                           hipMemcpyKind kind = hipMemcpyDeviceToHost) const noexcept
    {
        const bf16 *src = get_v_token_base(layer_idx, prompt_idx, pos_idx);
        const size_t width_bytes = size_t(kv_head_len) * sizeof(bf16);
        const size_t height_rows = size_t(kv_head_num);
        const size_t spitch_bytes = size_t(head_strid) * sizeof(bf16);
        const size_t dpitch_bytes = size_t(kv_head_len) * sizeof(bf16);
        HIP_CALL(hipMemcpy2DAsync(dst, dpitch_bytes, src, spitch_bytes,
                                  width_bytes, height_rows, kind, stream));
    }

    // 读取单个 head 一行
    [[nodiscard]] inline void read_k_head(int layer_idx, int prompt_idx, int head_idx, int pos_idx,
                                          bf16 *dst,
                                          hipStream_t stream = nullptr,
                                          hipMemcpyKind kind = hipMemcpyDeviceToHost) const noexcept
    {
        const bf16 *src = get_k_head_base(layer_idx, prompt_idx, head_idx, pos_idx);
        const size_t bytes = size_t(kv_head_len) * sizeof(bf16);
        HIP_CALL(hipMemcpyAsync(dst, src, bytes, kind, stream));
    }

    [[nodiscard]] inline void read_v_head(int layer_idx, int prompt_idx, int head_idx, int pos_idx,
                                          bf16 *dst,
                                          hipStream_t stream = nullptr,
                                          hipMemcpyKind kind = hipMemcpyDeviceToHost) const noexcept
    {
        const bf16 *src = get_v_head_base(layer_idx, prompt_idx, head_idx, pos_idx);
        const size_t bytes = size_t(kv_head_len) * sizeof(bf16);
        HIP_CALL(hipMemcpyAsync(dst, src, bytes, kind, stream));
    }

private:
    void init();
    void free_cache();
};
