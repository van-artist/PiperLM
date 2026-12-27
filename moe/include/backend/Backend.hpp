#pragma once
#include <array>
#include <utils.hpp>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <rccl/rccl.h>
#include <engine/KVCache.hpp>
#include <kernels/moe_kernels.hpp>
#include <kernels/moe_common.hpp>
#include <moe_common.hpp>

struct RopeCacheDev
{
    float *cos = nullptr;
    float *sin = nullptr;
    int max_seq = 0;
    int head_dim = 0;
    float theta = 0.f;
    int pairing_mode = 0;
};
class Backend
{

public:
    hipblasHandle_t handles[2]{};
    ncclComm_t comms_[2]{};
    hipStream_t compute_stream_[2]{};
    hipStream_t comm_stream_[2]{};
    RopeCacheDev rope_cache_[2]{};
    hipEvent_t ev_compute_done_[2]{};
    hipEvent_t ev_comm_done_[2]{};

    Backend();
    ~Backend();

    hipblasHandle_t handle(int dev) const;
    ncclComm_t comm(int dev) const;
    hipStream_t compute_stream(int dev) const;
    hipStream_t comm_stream(int dev) const;

    void set_compute_stream(int dev, hipStream_t s);
    void set_comm_stream(int dev, hipStream_t s);
    void ensure_rope(int dev, int head_dim, int max_seq, float theta, int pairing = 0);
    inline const float *rope_cos(int dev) const { return rope_cache_[dev].cos; }
    inline const float *rope_sin(int dev) const { return rope_cache_[dev].sin; }
    inline int rope_half(int dev) const { return rope_cache_[dev].head_dim / 2; }
    inline int rope_max_seq(int dev) const { return rope_cache_[dev].max_seq; }
    inline int rope_pairing(int dev) const { return rope_cache_[dev].pairing_mode; }
    void matmul(bf16 *C, const bf16 *A, const bf16 *B, int m, int n, int k) const;
    void matmul_fp32(hipblasHandle_t handle, float *C, const bf16 *A, const bf16 *B, int m, int n, int k);
    void matmul_gate_fp32(float *C_fp32,
                          const bf16 *A_w_gate,
                          const bf16 *B_x_full,
                          int E,
                          int n,
                          int H,
                          hipStream_t stream) const;
    void matmul_col_tp2(std::array<bf16 *, 2> C_local,
                        std::array<const bf16 *, 2> A_local,
                        std::array<const bf16 *, 2> B_local,
                        int m,
                        int n_loc,
                        int k,
                        std::array<hipStream_t, 2> compute_stream) const;
    void moe_pack_x_to_XeK(
        const bf16 *X_BH, int B, int H, size_t x_stride_elems,
        bf16 *XeK, int E, int cap,
        const PackedRow *rows,
        hipStream_t stream) const;
    void matmul_col_tp2_batch(std::array<bf16 *, 2> C_local,
                              std::array<const bf16 *, 2> A_local,
                              std::array<const bf16 *, 2> B_local,
                              int m, int n_loc, int k,
                              int batch_count,
                              hipblasStride strideA,
                              hipblasStride strideB,
                              hipblasStride strideC,
                              std::array<hipStream_t, 2> compute_stream) const;

    void matmul_row_tp2(std::array<bf16 *, 2> C_partial,
                        std::array<const bf16 *, 2> A_local,
                        std::array<const bf16 *, 2> B_full,
                        int m, int n, int k_loc,
                        std::array<hipStream_t, 2> compute_stream) const;
    void matmul_col_tp2_strided_batched(
        std::array<bf16 *, 2> C_base,
        std::array<const bf16 *, 2> Wcol,
        std::array<const bf16 *, 2> X_base,
        int m, int k,
        int batch_count,
        int ldc_row, long long strideC,
        int ldb_row, long long strideB,
        hipblasDatatype_t computeType) const;
    void matmul_row_tp2_strided_batched(
        std::array<bf16 *, 2> C_base,
        std::array<const bf16 *, 2> A,
        std::array<const bf16 *, 2> B0,
        int m_loc, int k,
        int batch_count,
        int ldc,
        long long strideC,
        int ldb,
        long long strideB,
        hipblasDatatype_t ctype_compute);

    void matmul_row_tp2_batch(std::array<bf16 *, 2> C_local,
                              std::array<const bf16 *, 2> A_local,
                              std::array<const bf16 *, 2> B_full,
                              int m_loc, int n, int k,
                              int batch_count,
                              hipblasStride strideA, hipblasStride strideB, hipblasStride strideC,
                              std::array<hipStream_t, 2> compute_stream) const;

    void matmul_row_tp2_batch_fp32C(std::array<float *, 2> C_partial,
                                    std::array<const bf16 *, 2> A_local,
                                    std::array<const bf16 *, 2> B_local,
                                    int m, int n, int k_loc,
                                    int batch_count,
                                    hipblasStride strideA, hipblasStride strideB, hipblasStride strideC,
                                    std::array<hipStream_t, 2> compute_stream) const;
    void reduce_sum_tp(bf16 *C_dev[2], size_t elems) const;
    void reduce_sum_tp_batch(bf16 *C_dev[2], size_t elems, int batch_size) const;

    void swiglu(int dev, bf16 *up, const bf16 *gate, int hiddenDim, hipStream_t stream = nullptr) const;
    void swiglu_batch(int dev, bf16 *up, const bf16 *gate, int hiddenDim, int batch_size, hipStream_t stream = nullptr) const;
    void swiglu_tp(bf16 *up_dev[2], const bf16 *gate_dev[2], int hiddenDim, int batch_size,
                   hipStream_t streams[2]) const;

    void apply_rope_qk(int dev, bf16 *q, int Hq_loc, bf16 *k, int Hk_loc,
                       int batch_size, int D, int pos);
    void apply_rope_qk_batch(int dev, bf16 *q, int Hq_loc, bf16 *k, int Hk_loc,
                             int batch_size, int D, const int *pos_dev);

    void apply_rope_qk_tp(bf16 *q_dev[2], int Hq_loc,
                          bf16 *k_dev[2], int Hk_loc,
                          int batch_size, int D, int pos);

    void apply_rope_qk_batch_tp(bf16 *q_dev[2], int Hq_loc,
                                bf16 *k_dev[2], int Hk_loc,
                                int batch_size, int D, const int *pos_dev[2]);

    void rmsnorm(bf16 *y, const bf16 *x, const bf16 *w,
                 int n, hipStream_t stream = nullptr) const;

    void rmsnorm_batch(bf16 *y, const bf16 *x, const bf16 *w,
                       int n, int batch_size, hipStream_t stream = nullptr) const;

    void moe_router_batch(
        int dev,
        const bf16 *W_gate,
        const bf16 *X_norm,
        int batch_size, int H, int E,
        int *top_idx_dev,
        bf16 *top_prob_dev) const;

    void moe_ffn_tp2_batched(
        int batch_size, int D, int Hloc, int E, int cap,

        const bf16 *X_norm_dev[2],
        const bf16 *W_gate_dev[2],

        const bf16 *W13_all_dev[2], const bf16 *W2_all_dev[2],

        float *logits_dev[2],
        bf16 *XeK_dev[2], int cap_stride_D,
        int *active_e_dev[2], int *e2k_dev[2], int *K_dev[2],
        PackedRow *packed_rows_dev[2], bf16 *packed_weight_dev[2],

        bf16 *O_accum_dev[2]);

    void attention(
        int B, int H_loc, int Dh, int seq_len_now,
        int KVH_loc, int kv_mul,
        const bf16 *Q_dev[2],
        const bf16 *K_base_prompt[2],
        const bf16 *V_base_prompt[2],
        float *S_fp32[2],
        bf16 *O_dev[2],
        int T_cap) const;

    void axpy_bf16(int dev,
                   bf16 *y,
                   const bf16 *x,
                   float a,
                   int n,
                   hipStream_t stream = nullptr) const;

    void scatter_axpy_bf16(int dev,
                           const bf16 *OeK_base,
                           int cap, int D, int K,
                           const PackedRow *packed_rows,
                           const bf16 *packed_weight,
                           int batch_size,
                           const int *e2k,
                           bf16 *O_accum,
                           hipStream_t stream = nullptr) const;
    void reduce_sum_tp_strided_batched(
        bf16 *C0_base,
        bf16 *C1_base,
        int H, int batch, long long strideH_elems) const;
    void greedy_sampling(int dev,
                         const bf16 *logits_V,
                         int V,
                         int *out_id_dev,
                         hipStream_t stream) const;

    void axpy_bf16_strided_batched(
        int dev,
        bf16 *y_base, long long strideY,
        const bf16 *x_base, long long strideX,
        float a,
        int n,
        int batch,
        hipStream_t stream = nullptr) const;
    void matmul_fp32_strided_batched(
        hipblasHandle_t handle,
        float *C_base,
        const bf16 *W_rowmajor,
        const bf16 *X_base,
        int E, int n, int H,
        int ldc_row, long long strideC_elems,
        int ldb_row, long long strideB_elems,
        int batch_count,
        hipStream_t stream) const;

    void softmax_top2_rows(
        const float *logits, int E, int B,
        int *top0, int *top1,
        bf16 *p0, bf16 *p1,
        hipStream_t stream) const;

    void moe_build_slots(
        int B, int E, int cap,
        const int *top0, const int *top1,
        const float *p0, const float *p1,
        int *K_dev,       // [1]
        int *active_e,    // [E]
        int *e2k,         // [E]
        int *cnt_per_e,   // [E]  持久化计数缓存（来自 rts[dev].moe_cnt_per_e）
        PackedRow *rows,  // [2*B]
        bf16 *row_weight, // [2*B]
        hipStream_t stream) const;
    void moe_w13_grouped(
        int device,          // 显式指定在哪个 device 上跑
        bf16 *UeK,           // [E, cap, 2*Hmid_loc] 输出
        const bf16 *W13_col, // [E, H, 2*Hmid_loc]   每专家列并行
        const bf16 *XeK,     // [E, cap, H]         分桶后的本卡半幅激活
        int E, int cap, int H, int Hmid_loc,
        hipblasDatatype_t computeType,
        hipStream_t stream) const;

    void swiglu_rows(
        bf16 *UeK,
        int rows,
        int Hmid_loc,
        hipStream_t stream) const;

    void moe_w2_grouped(
        int device,
        bf16 *OeK,
        const bf16 *W2_row, const bf16 *GeK,
        int E, int cap, int H, int Hmid_loc,
        hipblasDatatype_t computeType,
        hipStream_t stream) const;

    void reduce_sum_tp_flat(bf16 *O0, bf16 *O1, size_t elems) const;
    void scatter_axpy_bytoken(
        const bf16 *OeK, int E, int cap, int H,
        const PackedRow *rows, const bf16 *roww,
        bf16 *O_accum, int B, hipStream_t stream) const;
};