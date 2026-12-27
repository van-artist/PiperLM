#include <backend/Backend.hpp>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <utils/utils.hpp>
#include <engine/KVCache.hpp>
#include <kernels/axpy_kernels.hpp>
#include <kernels/moe_kernels.hpp>
#include <kernels/rmsnorm_kernels.hpp>
#include <kernels/rope_kernels.hpp>
#include <kernels/softmax_kernels.hpp>
#include <kernels/swiGLU_kernels.hpp>
#include <kernels/moe_kernels.hpp>
#include <kernels/moe_common.hpp>
#include <hipcub/hipcub.hpp>
#include <kernels/attention_kernels.hpp>
#include <kernels/sampling_kernels.hpp>
#include <cmath>
#ifndef ROUTER_THREADS
#define ROUTER_THREADS 256
#endif

Backend::Backend()
{
    int devs[2] = {0, 1};
    NCCL_CALL(ncclCommInitAll(comms_, 2, devs));
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipStreamCreateWithFlags(&compute_stream_[d], hipStreamNonBlocking));
        HIP_CALL(hipStreamCreateWithFlags(&comm_stream_[d], hipStreamNonBlocking));
        HIPBLAS_CALL(hipblasCreate(&handles[d]));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream_[d]));
        HIP_CALL(hipEventCreateWithFlags(&ev_compute_done_[d], hipEventDisableTiming));
        HIP_CALL(hipEventCreateWithFlags(&ev_comm_done_[d], hipEventDisableTiming));
    }
}

Backend::~Backend()
{
    for (int d = 0; d < 2; ++d)
    {
        if (handles[d])
            hipblasDestroy(handles[d]);
        if (compute_stream_[d])
            hipStreamDestroy(compute_stream_[d]);
        if (comm_stream_[d])
            hipStreamDestroy(comm_stream_[d]);
        if (comms_[d])
            ncclCommDestroy(comms_[d]);
        if (rope_cache_[d].cos)
            hipFree(rope_cache_[d].cos);
        if (rope_cache_[d].sin)
            hipFree(rope_cache_[d].sin);
        if (ev_compute_done_[d])
            hipEventDestroy(ev_compute_done_[d]);
        if (ev_comm_done_[d])
            hipEventDestroy(ev_comm_done_[d]);

        handles[d] = nullptr;
        compute_stream_[d] = nullptr;
        comm_stream_[d] = nullptr;
        comms_[d] = nullptr;
        rope_cache_[d] = {};
        handles[d] = nullptr;
        compute_stream_[d] = nullptr;
        comm_stream_[d] = nullptr;
        comms_[d] = nullptr;
        ev_compute_done_[d] = nullptr;
        ev_comm_done_[d] = nullptr;
    }
}

hipblasHandle_t Backend::handle(int dev) const { return handles[dev]; }
ncclComm_t Backend::comm(int dev) const { return comms_[dev]; }
hipStream_t Backend::compute_stream(int dev) const { return compute_stream_[dev]; }
hipStream_t Backend::comm_stream(int dev) const { return comm_stream_[dev]; }

void Backend::set_compute_stream(int dev, hipStream_t s)
{
    compute_stream_[dev] = s;
    HIPBLAS_CALL(hipblasSetStream(handles[dev], s));
}

void Backend::set_comm_stream(int dev, hipStream_t s)
{
    comm_stream_[dev] = s;
}

void Backend::matmul_col_tp2(std::array<bf16 *, 2> C_local,
                             std::array<const bf16 *, 2> A_local,
                             std::array<const bf16 *, 2> B_local,
                             int m,
                             int n_loc,
                             int k,
                             std::array<hipStream_t, 2> compute_stream) const
{
    const float alpha = 1.f, beta = 0.f;
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream[d]));

        HIPBLAS_CALL(hipblasGemmEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            n_loc, m, k,
            &alpha,
            B_local[d], HIPBLAS_R_16B, n_loc,
            A_local[d], HIPBLAS_R_16B, k,
            &beta,
            C_local[d], HIPBLAS_R_16B, n_loc,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

void Backend::matmul_col_tp2_batch(std::array<bf16 *, 2> C_local,
                                   std::array<const bf16 *, 2> A_local,
                                   std::array<const bf16 *, 2> B_local,
                                   int m, int n_loc, int k,
                                   int batch_count,
                                   hipblasStride strideA,
                                   hipblasStride strideB,
                                   hipblasStride strideC,
                                   std::array<hipStream_t, 2> compute_stream) const
{
    const float alpha = 1.f, beta = 0.f;
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream[d]));
        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            n_loc, m, k,
            &alpha,
            B_local[d], HIPBLAS_R_16B, n_loc, strideB,
            A_local[d], HIPBLAS_R_16B, k, strideA,
            &beta,
            C_local[d], HIPBLAS_R_16B, n_loc, strideC,
            batch_count,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

void Backend::matmul(bf16 *C, const bf16 *A, const bf16 *B, int m, int n, int k) const
{
    int dev = 0;
    HIP_CALL(hipGetDevice(&dev));
    auto h = handles[dev];

    const float alpha = 1.0f;
    const float beta = 0.0f;

    HIPBLAS_CALL(hipblasGemmEx(
        h,
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        n,
        m,
        k,
        &alpha,
        B, HIPBLAS_R_16B, n,
        A, HIPBLAS_R_16B, k,
        &beta,
        C, HIPBLAS_R_16B, n,
        HIPBLAS_R_32F,
        HIPBLAS_GEMM_DEFAULT));
}
void Backend::matmul_fp32(hipblasHandle_t handle, float *C, const bf16 *A, const bf16 *B, int m, int n, int k)
{
    const float alpha = 1.0f, beta = 0.0f;

    hipblasStatus_t st = hipblasGemmEx(
        handle,
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        n, m, k,
        &alpha,
        B, HIPBLAS_R_16B, n,
        A, HIPBLAS_R_16B, k,
        &beta,
        C, HIPBLAS_R_32F, n,
        HIPBLAS_R_32F,
        HIPBLAS_GEMM_DEFAULT);
}
void Backend::matmul_row_tp2(std::array<bf16 *, 2> C_partial,
                             std::array<const bf16 *, 2> A_local,
                             std::array<const bf16 *, 2> B_full,
                             int m_loc, int n, int k,
                             std::array<hipStream_t, 2> compute_stream) const
{
    const float alpha = 1.f, beta = 0.f;
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream[d]));
        HIPBLAS_CALL(hipblasGemmEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            n, m_loc, k,
            &alpha,
            B_full[d], HIPBLAS_R_16B, n,
            A_local[d], HIPBLAS_R_16B, k,
            &beta,
            C_partial[d], HIPBLAS_R_16B, n,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

void Backend::matmul_row_tp2_batch(std::array<bf16 *, 2> C_local,
                                   std::array<const bf16 *, 2> A_local,
                                   std::array<const bf16 *, 2> B_full,
                                   int m_loc, int n, int k,
                                   int batch_count,
                                   hipblasStride strideA, hipblasStride strideB, hipblasStride strideC,
                                   std::array<hipStream_t, 2> compute_stream) const
{
    const float alpha = 1.f, beta = 0.f;
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream[d]));
        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            n,
            m_loc,
            k,
            &alpha,
            B_full[d], HIPBLAS_R_16B, n, strideB,
            A_local[d], HIPBLAS_R_16B, k, strideA,
            &beta,
            C_local[d], HIPBLAS_R_16B, n, strideC,
            batch_count,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
}
void Backend::matmul_row_tp2_strided_batched(
    std::array<bf16 *, 2> C_base,
    std::array<const bf16 *, 2> A,
    std::array<const bf16 *, 2> B0,
    int m_loc, int k,
    int batch_count,
    int ldc,
    long long strideC,
    int ldb,
    long long strideB,
    hipblasDatatype_t ctype_compute = HIPBLAS_R_32F)
{
    const float alpha = 1.f, beta = 0.f;
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream_[d]));

        int m_col = 1, n_col = m_loc, k_col = k;
        int lda_col = 1;
        int ldb_col = k;
        int ldc_col = 1;

        long long strideA = 0;
        long long strideB_col = strideB;
        long long strideC_col = strideC;

        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            m_col, n_col, k_col,
            &alpha,
            B0[d], HIPBLAS_R_16B, lda_col, strideB_col,
            A[d], HIPBLAS_R_16B, ldb_col, strideA,
            &beta,
            C_base[d], HIPBLAS_R_16B, ldc_col, strideC_col,
            batch_count,
            ctype_compute, HIPBLAS_GEMM_DEFAULT));
    }
}

void Backend::matmul_col_tp2_strided_batched(
    std::array<bf16 *, 2> C_base,
    std::array<const bf16 *, 2> Wcol,
    std::array<const bf16 *, 2> X_base,
    int m, int k,
    int batch_count,
    int ldc_row, long long strideC,
    int ldb_row, long long strideB,
    hipblasDatatype_t computeType) const
{
    const float alpha = 1.f, beta = 0.f;

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream_[d]));

        const int m_col = 1;
        const int n_col = m;
        const int k_col = k;

        const int lda_col = ldb_row;
        const int ldb_col = k;
        const int ldc_col = ldc_row;

        const long long strideA = strideB;
        const long long strideBcol = 0;
        const long long strideCcol = strideC;

        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            m_col, n_col, k_col,
            &alpha,
            X_base[d], HIPBLAS_R_16B, lda_col, strideA,
            Wcol[d], HIPBLAS_R_16B, ldb_col, strideBcol,
            &beta,
            C_base[d], HIPBLAS_R_16B, ldc_col, strideCcol,
            batch_count,
            computeType, HIPBLAS_GEMM_DEFAULT));
    }
}

void Backend::reduce_sum_tp(bf16 *C_dev[2], size_t elems) const
{
    if (!elems)
        return;

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventRecord(ev_compute_done_[d], compute_stream_[d]));
        HIP_CALL(hipStreamWaitEvent(comm_stream_[d], ev_compute_done_[d], 0));
    }

    ncclGroupStart();
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        NCCL_CALL(ncclAllReduce(C_dev[d], C_dev[d], elems,
                                ncclBfloat16, ncclSum, comms_[d], comm_stream_[d]));
    }
    ncclGroupEnd();

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventRecord(ev_comm_done_[d], comm_stream_[d]));
        HIP_CALL(hipStreamWaitEvent(compute_stream_[d], ev_comm_done_[d], 0));
    }
}

void Backend::reduce_sum_tp_batch(bf16 *C_dev[2], size_t elems, int batch_size) const
{
    if (!elems || batch_size <= 0)
        return;
    const size_t total = elems * (size_t)batch_size;

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventRecord(ev_compute_done_[d], compute_stream_[d]));
        HIP_CALL(hipStreamWaitEvent(comm_stream_[d], ev_compute_done_[d], 0));
    }

    ncclGroupStart();
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        NCCL_CALL(ncclAllReduce(C_dev[d], C_dev[d], total,
                                ncclBfloat16, ncclSum, comms_[d], comm_stream_[d]));
    }
    ncclGroupEnd();

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventRecord(ev_comm_done_[d], comm_stream_[d]));
        HIP_CALL(hipStreamWaitEvent(compute_stream_[d], ev_comm_done_[d], 0));
    }
}

void Backend::ensure_rope(int dev, int head_dim, int max_seq, float theta, int pairing_mode)
{
    HIP_CALL(hipSetDevice(dev));
    bool need_rebuild =
        rope_cache_[dev].cos == nullptr ||
        rope_cache_[dev].sin == nullptr ||
        rope_cache_[dev].head_dim != head_dim ||
        rope_cache_[dev].theta != theta ||
        rope_cache_[dev].pairing_mode != pairing_mode ||
        rope_cache_[dev].max_seq < max_seq;

    if (!need_rebuild)
        return;

    if (rope_cache_[dev].cos)
        hipFree(rope_cache_[dev].cos);
    if (rope_cache_[dev].sin)
        hipFree(rope_cache_[dev].sin);

    const int half = head_dim / 2;
    const size_t elems = size_t(max_seq) * size_t(half);
    HIP_CALL(hipMalloc(&rope_cache_[dev].cos, elems * sizeof(float)));
    HIP_CALL(hipMalloc(&rope_cache_[dev].sin, elems * sizeof(float)));

    std::vector<float> hcos(elems), hsin(elems);
    for (int pos = 0; pos < max_seq; ++pos)
    {
        for (int i = 0; i < half; ++i)
        {
            double freq = std::pow(theta, -2.0 * i / double(head_dim));
            double ang = double(pos) * freq;
            hcos[pos * half + i] = std::cos(ang);
            hsin[pos * half + i] = std::sin(ang);
        }
    }
    HIP_CALL(hipMemcpy(rope_cache_[dev].cos, hcos.data(), elems * sizeof(float), hipMemcpyHostToDevice));
    HIP_CALL(hipMemcpy(rope_cache_[dev].sin, hsin.data(), elems * sizeof(float), hipMemcpyHostToDevice));

    rope_cache_[dev].max_seq = max_seq;
    rope_cache_[dev].head_dim = head_dim;
    rope_cache_[dev].theta = theta;
    rope_cache_[dev].pairing_mode = pairing_mode;
}

void Backend::apply_rope_qk(int dev, bf16 *q, int Hq_loc, bf16 *k, int Hk_loc,
                            int batch_size, int D, int pos)
{
    HIP_CALL(hipSetDevice(dev));
    ensure_rope(dev, D, rope_cache_[dev].max_seq, rope_cache_[dev].theta, rope_cache_[dev].pairing_mode);

    if (q && batch_size > 0 && Hq_loc > 0)
        launch_rope(q, nullptr, batch_size, Hq_loc, D, rope_cache_[dev].cos, rope_cache_[dev].sin, pos, compute_stream_[dev]);

    if (k && batch_size > 0 && Hk_loc > 0)
        launch_rope(nullptr, k, batch_size, Hk_loc, D, rope_cache_[dev].cos, rope_cache_[dev].sin, pos, compute_stream_[dev]);
}

void Backend::apply_rope_qk_batch(int dev, bf16 *q, int Hq_loc, bf16 *k, int Hk_loc,
                                  int batch_size, int D, const int *pos_dev)
{
    HIP_CALL(hipSetDevice(dev));
    ensure_rope(dev, D, rope_cache_[dev].max_seq, rope_cache_[dev].theta, rope_cache_[dev].pairing_mode);

    if (q && batch_size > 0 && Hq_loc > 0)
        launch_rope_batch(q, nullptr, batch_size, Hq_loc, D, rope_cache_[dev].cos, rope_cache_[dev].sin, pos_dev, compute_stream_[dev]);

    if (k && batch_size > 0 && Hk_loc > 0)
        launch_rope_batch(nullptr, k, batch_size, Hk_loc, D, rope_cache_[dev].cos, rope_cache_[dev].sin, pos_dev, compute_stream_[dev]);
}

void Backend::apply_rope_qk_tp(bf16 *q_dev[2], int Hq_loc,
                               bf16 *k_dev[2], int Hk_loc,
                               int batch_size, int D, int pos)
{
    apply_rope_qk(0, q_dev[0], Hq_loc, k_dev[0], Hk_loc, batch_size, D, pos);
    apply_rope_qk(1, q_dev[1], Hq_loc, k_dev[1], Hk_loc, batch_size, D, pos);
}

void Backend::apply_rope_qk_batch_tp(bf16 *q_dev[2], int Hq_loc,
                                     bf16 *k_dev[2], int Hk_loc,
                                     int batch_size, int D, const int *pos_dev[2])
{
    apply_rope_qk_batch(0, q_dev[0], Hq_loc, k_dev[0], Hk_loc, batch_size, D, pos_dev[0]);
    apply_rope_qk_batch(1, q_dev[1], Hq_loc, k_dev[1], Hk_loc, batch_size, D, pos_dev[1]);
}

void Backend::swiglu(int dev, bf16 *up, const bf16 *gate, int hiddenDim, hipStream_t stream) const
{
    hipStream_t s = stream ? stream : compute_stream_[dev];
    HIP_CALL(hipSetDevice(dev));
    launch_swiGLU(up, gate, hiddenDim, s);
    HIP_CALL(hipGetLastError());
}

void Backend::swiglu_batch(int dev, bf16 *up, const bf16 *gate, int hiddenDim, int batch_size, hipStream_t stream) const
{
    hipStream_t s = stream ? stream : compute_stream_[dev];
    HIP_CALL(hipSetDevice(dev));
    launch_swiGLU_batch(up, gate, hiddenDim, batch_size, s);
    HIP_CALL(hipGetLastError());
}

void Backend::swiglu_tp(bf16 *up_dev[2], const bf16 *gate_dev[2], int hiddenDim, int batch_size,
                        hipStream_t streams[2]) const
{
    for (int d = 0; d < 2; ++d)
    {
        hipStream_t s = streams ? streams[d] : compute_stream_[d];
        swiglu_batch(d, up_dev[d], gate_dev[d], hiddenDim, batch_size, s);
    }
}

void Backend::rmsnorm(bf16 *y, const bf16 *x, const bf16 *w,
                      int n, hipStream_t stream) const
{
    launch_rmsnorm(y, x, w, n, stream);
    HIP_CALL(hipGetLastError());
}

void Backend::rmsnorm_batch(bf16 *y, const bf16 *x, const bf16 *w,
                            int n, int batch_size, hipStream_t stream) const
{
    if (batch_size <= 0)
        return;
    launch_rmsnorm_batch(y, x, w, n, batch_size, stream);
    HIP_CALL(hipGetLastError());
}
void Backend::matmul_gate_fp32(float *C_fp32,
                               const bf16 *A_w_gate,
                               const bf16 *B_x_full,
                               int E,
                               int n,
                               int H,
                               hipStream_t stream) const
{

    int dev = 0;
    HIP_CALL(hipGetDevice(&dev));
    auto h = handles[dev];

    const float alpha = 1.0f;
    const float beta = 0.0f;

    HIPBLAS_CALL(hipblasSetStream(h, stream));
    HIPBLAS_CALL(hipblasGemmEx(
        h,
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        n,
        E,
        H,
        &alpha,
        B_x_full, HIPBLAS_R_16B, H,
        A_w_gate, HIPBLAS_R_16B, E,
        &beta,
        C_fp32, HIPBLAS_R_32F, E,
        HIPBLAS_R_32F,
        HIPBLAS_GEMM_DEFAULT));
}
void Backend::moe_router_batch(
    int dev, const bf16 *W_gate, const bf16 *X_norm,
    int batch_size, int H, int E,
    int *top_idx_dev, bf16 *top_prob_dev) const
{
    auto h = handles[dev];
    auto s = compute_stream_[dev];
    float alpha = 1.f, beta = 0.f;
    float *logits = nullptr;
    HIP_CALL(hipMallocAsync((void **)&logits, sizeof(float) * batch_size * E, s));
    HIPBLAS_CALL(hipblasGemmEx(h,
                               HIPBLAS_OP_N, HIPBLAS_OP_N,
                               E, batch_size, H, &alpha,
                               W_gate, HIPBLAS_R_16B, E,
                               X_norm, HIPBLAS_R_16B, H,
                               &beta, logits, HIPBLAS_R_32F, E,
                               HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));

    if (top_idx_dev && top_prob_dev)
        (launch_moe_router_pack_compact(logits, X_norm, batch_size, E, H, 1,
                                        nullptr, 0, nullptr, nullptr, nullptr,
                                        (PackedRow *)nullptr, (bf16 *)nullptr, s));
    HIP_CALL(hipFreeAsync(logits, s));
}

void Backend::moe_ffn_tp2_batched(
    int batch_size,
    int hidden_size,
    int hidden_loc,
    int num_experts,
    int capacity_per_expert,

    const bf16 *x_norm_dev[2],
    const bf16 *w_gate_dev[2],
    const bf16 *w13_all_dev[2],
    const bf16 *w2_all_dev[2],

    float *logits_dev[2],
    bf16 *x_compact_dev[2],
    int compact_stride_capD,

    int *active_experts_dev[2],
    int *expert_to_kindex_dev[2],
    int *K_dev[2],

    PackedRow *packed_rows_dev[2],
    bf16 *packed_weight_dev[2],
    bf16 *o_accum_dev[2])
{
    const int devices = 2;
    const int B = batch_size;
    const int D = hidden_size;
    const int Hloc = hidden_loc;
    const int D2 = 2 * Hloc;
    const int E = num_experts;
    const int cap = capacity_per_expert;

    for (int dev = 0; dev < devices; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        const float alpha = 1.f, beta = 0.f;
        HIPBLAS_CALL(hipblasSetStream(handles[dev], compute_stream_[dev]));

        HIPBLAS_CALL(hipblasGemmEx(
            handles[dev],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            E, B, D,
            &alpha,
            w_gate_dev[dev], HIPBLAS_R_16B, E,
            x_norm_dev[dev], HIPBLAS_R_16B, D,
            &beta,
            logits_dev[dev], HIPBLAS_R_32F, E,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }

    for (int dev = 0; dev < devices; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        launch_moe_router_pack_compact(
            logits_dev[dev],
            x_norm_dev[dev],
            B, E, D,
            cap,
            x_compact_dev[dev],
            compact_stride_capD,
            active_experts_dev[dev],
            expert_to_kindex_dev[dev],
            K_dev[dev],
            packed_rows_dev[dev],
            packed_weight_dev[dev],
            compute_stream_[dev]);
    }

    int K_host[2] = {0, 0};
    for (int dev = 0; dev < devices; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        HIP_CALL(hipMemcpyAsync(&K_host[dev], K_dev[dev], sizeof(int),
                                hipMemcpyDeviceToHost, compute_stream_[dev]));
    }
    for (int dev = 0; dev < devices; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        HIP_CALL(hipStreamSynchronize(compute_stream_[dev]));
    }

    for (int dev = 0; dev < devices; ++dev)
    {
        const int K = K_host[dev];
        if (K <= 0)
            continue;

        HIP_CALL(hipSetDevice(dev));

        bf16 *w13_compact = nullptr;
        bf16 *w2_compact = nullptr;
        const size_t bytes_w13 = (size_t)K * (size_t)D * (size_t)D2 * sizeof(bf16);
        const size_t bytes_w2 = (size_t)K * (size_t)Hloc * (size_t)D * sizeof(bf16);
        HIP_CALL(hipMalloc(&w13_compact, bytes_w13));
        HIP_CALL(hipMalloc(&w2_compact, bytes_w2));

        std::vector<int> active_e(K);
        HIP_CALL(hipMemcpyAsync(active_e.data(), active_experts_dev[dev], sizeof(int) * K,
                                hipMemcpyDeviceToHost, compute_stream_[dev]));
        HIP_CALL(hipStreamSynchronize(compute_stream_[dev]));

        for (int k = 0; k < K; ++k)
        {
            const int e = active_e[k];

            const bf16 *src_w13 = w13_all_dev[dev] + (size_t)e * (size_t)D * (size_t)D2;
            bf16 *dst_w13 = w13_compact + (size_t)k * (size_t)D * (size_t)D2;
            HIP_CALL(hipMemcpyAsync(dst_w13, src_w13,
                                    (size_t)D * (size_t)D2 * sizeof(bf16),
                                    hipMemcpyDeviceToDevice, compute_stream_[dev]));

            const bf16 *src_w2 = w2_all_dev[dev] + (size_t)e * (size_t)Hloc * (size_t)D;
            bf16 *dst_w2 = w2_compact + (size_t)k * (size_t)Hloc * (size_t)D;
            HIP_CALL(hipMemcpyAsync(dst_w2, src_w2,
                                    (size_t)Hloc * (size_t)D * sizeof(bf16),
                                    hipMemcpyDeviceToDevice, compute_stream_[dev]));
        }

        const float alpha = 1.f, beta = 0.f;
        HIPBLAS_CALL(hipblasSetStream(handles[dev], compute_stream_[dev]));

        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[dev],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            D2, cap, D,
            &alpha,
            w13_compact, HIPBLAS_R_16B, D2, (hipblasStride)((size_t)D * D2),
            x_compact_dev[dev], HIPBLAS_R_16B, D, (hipblasStride)((size_t)cap * D),
            &beta,
            x_compact_dev[dev], HIPBLAS_R_16B, D2, (hipblasStride)((size_t)cap * D2),
            K,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));

        launch_swiGLU_strided_batch(
            x_compact_dev[dev],
            Hloc,
            cap,
            K,
            D2,
            compute_stream_[dev]);

        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[dev],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            D, cap, Hloc,
            &alpha,
            w2_compact, HIPBLAS_R_16B, D, (hipblasStride)((size_t)Hloc * D),
            x_compact_dev[dev], HIPBLAS_R_16B, D2, (hipblasStride)((size_t)cap * D2),
            &beta,
            x_compact_dev[dev], HIPBLAS_R_16B, D, (hipblasStride)((size_t)cap * D),
            K,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));

        launch_scatter_axpy_bf16(
            x_compact_dev[dev],
            cap,
            D,
            K,
            packed_rows_dev[dev],
            packed_weight_dev[dev],
            B,
            expert_to_kindex_dev[dev],
            o_accum_dev[dev],
            compute_stream_[dev]);

        HIP_CALL(hipFree(w13_compact));
        HIP_CALL(hipFree(w2_compact));
    }

    NCCL_CALL(ncclGroupStart());
    for (int dev = 0; dev < devices; ++dev)
    {
        HIP_CALL(hipSetDevice(dev));
        NCCL_CALL(ncclAllReduce(
            (const void *)o_accum_dev[dev],
            (void *)o_accum_dev[dev],
            (size_t)B * (size_t)D,
            ncclBfloat16,
            ncclSum,
            comms_[dev],
            comm_stream_[dev]));
    }
    NCCL_CALL(ncclGroupEnd());
}

void Backend::matmul_row_tp2_batch_fp32C(std::array<float *, 2> C_partial,
                                         std::array<const bf16 *, 2> A_local,
                                         std::array<const bf16 *, 2> B_local,
                                         int m, int n, int k_loc,
                                         int batch_count,
                                         hipblasStride strideA, hipblasStride strideB, hipblasStride strideC,
                                         std::array<hipStream_t, 2> compute_stream) const
{
    const float alpha = 1.f, beta = 0.f;
    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIPBLAS_CALL(hipblasSetStream(handles[d], compute_stream[d]));
        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
            handles[d],
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            n, m, k_loc,
            &alpha,
            B_local[d], HIPBLAS_R_16B, n, strideB,
            A_local[d], HIPBLAS_R_16B, k_loc, strideA,
            &beta,
            C_partial[d], HIPBLAS_R_32F, n, strideC,
            batch_count,
            HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

void Backend::attention(
    int B, int H_loc, int Dh, int seq_len_now,
    int KVH_loc, int kv_mul,
    const bf16 *Q_dev[2],
    const bf16 *K_base_prompt[2],
    const bf16 *V_base_prompt[2],
    float *S_fp32[2],
    bf16 *O_dev[2],
    int T_cap) const
{

    {
        const int d = 0;
        HIP_CALL(hipSetDevice(d));
        launch_attention_fused_batched(
            B, H_loc, KVH_loc,
            Dh, kv_mul,
            T_cap,
            seq_len_now,
            Q_dev[d], S_fp32 ? S_fp32[d] : nullptr, O_dev[d],
            K_base_prompt[d], V_base_prompt[d],
            compute_stream_[d]);
    }

    {
        const int d = 1;
        HIP_CALL(hipSetDevice(d));
        launch_attention_fused_batched(
            B, H_loc, KVH_loc, Dh, kv_mul,
            T_cap, seq_len_now,
            Q_dev[d], S_fp32 ? S_fp32[d] : nullptr, O_dev[d],
            K_base_prompt[d], V_base_prompt[d],
            compute_stream_[d]);
    }
}

void Backend::axpy_bf16(int dev,
                        bf16 *y,
                        const bf16 *x,
                        float a,
                        int n,
                        hipStream_t stream) const
{
    hipStream_t s = stream ? stream : compute_stream_[dev];

    HIP_CALL(hipSetDevice(dev));

    launch_axpy_bf16(y, x, a, n, s);
}

void Backend::scatter_axpy_bf16(int dev,
                                const bf16 *OeK_base,
                                int cap, int D, int K,
                                const PackedRow *packed_rows,
                                const bf16 *packed_weight,
                                int batch_size,
                                const int *e2k,
                                bf16 *O_accum,
                                hipStream_t stream) const
{
    hipStream_t s = stream ? stream : compute_stream_[dev];
    HIP_CALL(hipSetDevice(dev));

    launch_scatter_axpy_bf16(
        OeK_base,
        cap, D, K,
        packed_rows,
        packed_weight,
        batch_size,
        e2k,
        O_accum,
        s);
}

void Backend::greedy_sampling(int dev,
                              const bf16 *logits_V,
                              int V,
                              int *out_id_dev,
                              hipStream_t stream) const
{
    HIP_CALL(hipSetDevice(dev));
    hipStream_t s = stream ? stream : compute_stream_[dev];
    launch_greedy_sampling(logits_V, V, out_id_dev, s);
}

static __global__ void add_inplace_bf16_kernel(bf16 *__restrict__ y,
                                               const bf16 *__restrict__ x,
                                               size_t N)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
    {
        float yi = __bfloat162float(y[i]);
        float xi = __bfloat162float(x[i]);
        y[i] = __float2bfloat16(yi + xi);
    }
}

void Backend::reduce_sum_tp_strided_batched(
    bf16 *C0_base, bf16 *C1_base,
    int H, int batch, long long) const
{
    const size_t elems = (size_t)H * (size_t)batch;
    if (elems == 0)
        return;

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventRecord(ev_compute_done_[d], compute_stream_[d]));
        HIP_CALL(hipStreamWaitEvent(comm_stream_[d], ev_compute_done_[d], 0));
    }

    ncclGroupStart();
    {
        HIP_CALL(hipSetDevice(0));
        NCCL_CALL(ncclAllReduce(C0_base, C0_base, elems,
                                ncclBfloat16, ncclSum, comms_[0], comm_stream_[0]));
        HIP_CALL(hipSetDevice(1));
        NCCL_CALL(ncclAllReduce(C1_base, C1_base, elems,
                                ncclBfloat16, ncclSum, comms_[1], comm_stream_[1]));
    }
    ncclGroupEnd();

    for (int d = 0; d < 2; ++d)
    {
        HIP_CALL(hipSetDevice(d));
        HIP_CALL(hipEventRecord(ev_comm_done_[d], comm_stream_[d]));
        HIP_CALL(hipStreamWaitEvent(compute_stream_[d], ev_comm_done_[d], 0));
    }
}

static __global__ void axpy_bf16_strided_kernel(
    bf16 *__restrict__ y, long long strideY,
    const bf16 *__restrict__ x, long long strideX,
    float a, int n, int batch)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || i >= n)
        return;

    bf16 *yb = y + (size_t)b * (size_t)strideY;
    const bf16 *xb = x + (size_t)b * (size_t)strideX;

    float yi = __bfloat162float(yb[i]);
    float xi = __bfloat162float(xb[i]);
    yb[i] = __float2bfloat16(yi + a * xi);
}

void Backend::axpy_bf16_strided_batched(
    int dev,
    bf16 *y_base, long long strideY,
    const bf16 *x_base, long long strideX,
    float a, int n, int batch, hipStream_t stream) const
{
    hipStream_t s = stream ? stream : compute_stream_[dev];
    HIP_CALL(hipSetDevice(dev));
    const int block = 256;
    const int gridX = (n + block - 1) / block;
    dim3 grid(gridX, batch);
    dim3 blockdim(block);
    hipLaunchKernelGGL(axpy_bf16_strided_kernel, grid, blockdim, 0, s,
                       y_base, strideY, x_base, strideX, a, n, batch);
}

void Backend::matmul_fp32_strided_batched(
    hipblasHandle_t handle,
    float *C_base,
    const bf16 *W_rowmajor,
    const bf16 *X_base,
    int E, int n, int H,
    int ldc_row, long long strideC_elems,
    int ldb_row, long long strideB_elems,
    int batch_count,
    hipStream_t stream) const
{
    const int m_col = 1, n_col = E, k_col = H;
    const float alpha = 1.f, beta = 0.f;

    const int lda_col = ldb_row;
    const int ldb_col = H;
    const int ldc_col = ldc_row;

    const long long strideA_bytes = strideB_elems * sizeof(bf16);
    const long long strideB_bytes = 0;
    const long long strideC_bytes = strideC_elems * sizeof(float);

    HIPBLAS_CALL(hipblasSetStream(handle, stream));
    HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
        handle,
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        m_col, n_col, k_col,
        &alpha,
        X_base, HIPBLAS_R_16B, lda_col, strideA_bytes,
        W_rowmajor, HIPBLAS_R_16B, ldb_col, strideB_bytes,
        &beta,
        C_base, HIPBLAS_R_32F, ldc_col, strideC_bytes,
        batch_count,
        HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
}

__global__ void k_reset_int(int *a, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        a[i] = 0;
}

__global__ void k_build_rows_from_top2(
    int B, int E, int cap,
    const int *__restrict__ top0,
    const int *__restrict__ top1,
    const float *__restrict__ p0,
    const float *__restrict__ p1,
    int *__restrict__ K,
    PackedRow *__restrict__ rows,
    bf16 *__restrict__ roww)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B)
        return;

    const int e0 = top0[b];
    const int e1 = top1[b];
    const float w0 = p0[b];
    const float w1 = p1[b];

    int j0 = (b << 1);
    if (e0 >= 0)
    {
        int slot0 = atomicAdd(&K[e0], 1);
        slot0 = min(slot0, cap - 1);
        rows[j0].token = b;
        rows[j0].expert = e0;
        rows[j0].slot = slot0;
        roww[j0] = __float2bfloat16(w0);
    }
    else
    {
        rows[j0].token = -1;
        roww[j0] = __float2bfloat16(0.f);
    }

    int j1 = j0 + 1;
    if (e1 >= 0)
    {
        int slot1 = atomicAdd(&K[e1], 1);
        slot1 = min(slot1, cap - 1);
        rows[j1].token = b;
        rows[j1].expert = e1;
        rows[j1].slot = slot1;
        roww[j1] = __float2bfloat16(w1);
    }
    else
    {
        rows[j1].token = -1;
        roww[j1] = __float2bfloat16(0.f);
    }
}

__global__ void k_build_active_e_e2k(const int *__restrict__ K, int E,
                                     int *__restrict__ active_e,
                                     int *__restrict__ e2k,
                                     int *__restrict__ K_out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    int kk = 0;
    for (int e = 0; e < E; ++e)
    {
        if (K[e] > 0)
        {
            e2k[e] = kk;
            active_e[kk] = e;
            ++kk;
        }
        else
        {
            e2k[e] = -1;
        }
    }
    *K_out = kk;
}

// Backend.cpp
void Backend::moe_build_slots(
    int B, int E, int cap,
    const int *top0, const int *top1,
    const float *p0, const float *p1,
    int *K_dev, int *active_e, int *e2k,
    int *cnt_per_e,
    PackedRow *rows, bf16 *row_weight,
    hipStream_t stream) const
{
    const int block = 256;
    const int gridE = (E + block - 1) / block;
    const int gridB = (B + block - 1) / block;

    hipLaunchKernelGGL(k_reset_int, dim3(gridE), dim3(block), 0, stream, cnt_per_e, E);

    hipLaunchKernelGGL(
        k_build_rows_from_top2,
        dim3(gridB), dim3(block), 0, stream,
        B, E, cap,
        top0, top1,
        p0, p1,
        cnt_per_e,
        rows, row_weight);

    hipLaunchKernelGGL(
        k_build_active_e_e2k,
        dim3(gridE), dim3(block), 0, stream,
        cnt_per_e, E,
        active_e, e2k, K_dev);

    HIP_CALL(hipGetLastError());
}

__global__ void k_pack_X_to_XeK(
    const bf16 *__restrict__ X_BH, int B, int H, size_t x_stride,
    bf16 *__restrict__ XeK, int E, int cap,
    const PackedRow *__restrict__ rows)
{
    int j = blockIdx.x;
    PackedRow r = rows[j];
    if (r.token < 0)
        return;

    const bf16 *src = X_BH + (size_t)r.token * x_stride;
    bf16 *dst = XeK + ((size_t)r.expert * cap + (size_t)r.slot) * (size_t)H;

    for (int d = threadIdx.x; d < H; d += blockDim.x)
        dst[d] = src[d];
}

void Backend::moe_pack_x_to_XeK(
    const bf16 *X_BH, int B, int H, size_t x_stride_elems,
    bf16 *XeK, int E, int cap,
    const PackedRow *rows,
    hipStream_t stream) const
{
    dim3 grid(2 * B), block(256);
    hipLaunchKernelGGL(k_pack_X_to_XeK, grid, block, 0, stream,
                       X_BH, B, H, x_stride_elems, XeK, E, cap, rows);
    HIP_CALL(hipGetLastError());
}

__global__ void k_swiglu_rows(bf16 *UeK, int rows, int Hmid_loc)
{
    int row = blockIdx.x;
    if (row >= rows)
        return;

    bf16 *gate = UeK + (size_t)row * (size_t)(2 * Hmid_loc) + 0;
    bf16 *up = UeK + (size_t)row * (size_t)(2 * Hmid_loc) + Hmid_loc;

    for (int i = threadIdx.x; i < Hmid_loc; i += blockDim.x)
    {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float sig = 1.f / (1.f + expf(-g));
        up[i] = __float2bfloat16(sig * u);
    }
}

void Backend::swiglu_rows(bf16 *UeK, int rows, int Hmid_loc, hipStream_t stream) const
{
    dim3 grid(rows), block(256);
    hipLaunchKernelGGL(k_swiglu_rows, grid, block, 0, stream, UeK, rows, Hmid_loc);
    HIP_CALL(hipGetLastError());
}

void Backend::moe_w13_grouped(
    int device,
    bf16 *UeK,
    const bf16 *W13_col, const bf16 *XeK,
    int E, int cap, int H, int Hmid_loc,
    hipblasDatatype_t computeType,
    hipStream_t stream) const
{
    const float alpha = 1.f, beta = 0.f;
    const int m = cap;
    const int n = 2 * Hmid_loc;
    const int k = H;

    const int lda = m;
    const int ldb = k;
    const int ldc = m;

    const long long strideA = (long long)cap * (long long)H;
    const long long strideB = (long long)H * (long long)(2 * Hmid_loc);
    const long long strideC = (long long)cap * (long long)(2 * Hmid_loc);

    HIP_CALL(hipSetDevice(device));
    HIPBLAS_CALL(hipblasSetStream(handles[device], stream));

    HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
        handles[device],
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        m, n, k,
        &alpha,
        XeK, HIPBLAS_R_16B, lda, strideA,
        W13_col, HIPBLAS_R_16B, ldb, strideB,
        &beta,
        UeK, HIPBLAS_R_16B, ldc, strideC,
        E, computeType, HIPBLAS_GEMM_DEFAULT));
}

void Backend::moe_w2_grouped(
    int device,
    bf16 *OeK,
    const bf16 *W2_row, const bf16 *GeK,
    int E, int cap, int H, int Hmid_loc,
    hipblasDatatype_t computeType,
    hipStream_t stream) const
{
    const float alpha = 1.f, beta = 0.f;
    const int m = cap;
    const int n = H;
    const int k = Hmid_loc;

    const int lda = m;
    const int ldb = k;
    const int ldc = m;

    const long long strideA = (long long)cap * (long long)Hmid_loc;
    const long long strideB = (long long)Hmid_loc * (long long)H;
    const long long strideC = (long long)cap * (long long)H;

    HIP_CALL(hipSetDevice(device));
    HIPBLAS_CALL(hipblasSetStream(handles[device], stream));

    HIPBLAS_CALL(hipblasGemmStridedBatchedEx(
        handles[device],
        HIPBLAS_OP_N, HIPBLAS_OP_N,
        m, n, k,
        &alpha,
        GeK, HIPBLAS_R_16B, lda, strideA,
        W2_row, HIPBLAS_R_16B, ldb, strideB,
        &beta,
        OeK, HIPBLAS_R_16B, ldc, strideC,
        E, computeType, HIPBLAS_GEMM_DEFAULT));
}

void Backend::reduce_sum_tp_flat(bf16 *buf0, bf16 *buf1, size_t elems) const
{
    bf16 *pair[2] = {buf0, buf1};
    reduce_sum_tp(pair, (int)elems);
}
__global__ void k_scatter_axpy_bytoken(
    const bf16 *__restrict__ OeK, int E, int cap, int H,
    const PackedRow *__restrict__ rows,
    const bf16 *__restrict__ roww,
    bf16 *__restrict__ O_accum,
    int B)
{
    int b = blockIdx.x;
    if (b >= B)
        return;

    int j0 = (b << 1) + 0, j1 = (b << 1) + 1;

    PackedRow r0 = rows[j0];
    PackedRow r1 = rows[j1];
    float w0 = __bfloat162float(roww[j0]);
    float w1 = __bfloat162float(roww[j1]);

    const bf16 *v0 = nullptr;
    const bf16 *v1 = nullptr;
    if (r0.token >= 0)
        v0 = OeK + ((size_t)r0.expert * cap + (size_t)r0.slot) * (size_t)H;
    if (r1.token >= 0)
        v1 = OeK + ((size_t)r1.expert * cap + (size_t)r1.slot) * (size_t)H;

    bf16 *out = O_accum + (size_t)b * (size_t)H;

    for (int d = threadIdx.x; d < H; d += blockDim.x)
    {
        float acc = 0.f;
        if (v0)
            acc += w0 * __bfloat162float(v0[d]);
        if (v1)
            acc += w1 * __bfloat162float(v1[d]);
        out[d] = __float2bfloat16(__bfloat162float(out[d]) + acc);
    }
}
void Backend::scatter_axpy_bytoken(
    const bf16 *OeK, int E, int cap, int H,
    const PackedRow *rows, const bf16 *roww,
    bf16 *O_accum, int B, hipStream_t stream) const
{
    dim3 grid(B), block(256);
    hipLaunchKernelGGL(k_scatter_axpy_bytoken, grid, block, 0, stream,
                       OeK, E, cap, H, rows, roww, O_accum, B);
    HIP_CALL(hipGetLastError());
}
__global__ void softmax_top2_rows_kernel(
    const float *__restrict__ logits,
    int E, int B,
    int *__restrict__ top0, int *__restrict__ top1,
    bf16 *__restrict__ p0_bf16, bf16 *__restrict__ p1_bf16)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    if (b >= B)
        return;

    const float *row = logits + (size_t)b * (size_t)E;

    using BlockReduceF = hipcub::BlockReduce<float, ROUTER_THREADS>;
    __shared__ typename BlockReduceF::TempStorage tmp_f;
    __shared__ float s_max, s_sum;

    float local_max = -FLT_MAX;
    for (int i = tid; i < E; i += blockDim.x)
        local_max = fmaxf(local_max, row[i]);

    float blk_max = BlockReduceF(tmp_f).Reduce(local_max, hipcub::Max());
    if (tid == 0)
        s_max = blk_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int i = tid; i < E; i += blockDim.x)
        local_sum += __expf(row[i] - s_max);

    float blk_sum = BlockReduceF(tmp_f).Sum(local_sum);
    if (tid == 0)
        s_sum = blk_sum;
    __syncthreads();

    const float inv = 1.f / (s_sum + 1e-12f);

    int li0 = -1, li1 = -1;
    float lv0 = -INFINITY, lv1 = -INFINITY;
    for (int i = tid; i < E; i += blockDim.x)
    {
        float v = __expf(row[i] - s_max) * inv;
        if (v > lv0)
        {
            li1 = li0;
            lv1 = lv0;
            li0 = i;
            lv0 = v;
        }
        else if (v > lv1)
        {
            li1 = i;
            lv1 = v;
        }
    }

    struct Top2
    {
        float v0, v1;
        int i0, i1;
    };
    using BlockReduceTop2 = hipcub::BlockReduce<Top2, ROUTER_THREADS>;
    __shared__ typename BlockReduceTop2::TempStorage tmp_t2;

    Top2 in{lv0, lv1, li0, li1};

    auto merge = [] __device__(const Top2 &a, const Top2 &b)
    {
        Top2 r = a;
        auto consider = [&] __device__(float v, int i)
        {
            if (i < 0)
                return;
            if (v > r.v0)
            {
                r.v1 = r.v0;
                r.i1 = r.i0;
                r.v0 = v;
                r.i0 = i;
            }
            else if (v > r.v1)
            {
                r.v1 = v;
                r.i1 = i;
            }
        };
        consider(b.v0, b.i0);
        consider(b.v1, b.i1);
        return r;
    };

    Top2 out = BlockReduceTop2(tmp_t2).Reduce(in, merge);

    if (tid == 0)
    {

        if (out.i1 >= 0)
        {
            float s = out.v0 + out.v1 + 1e-12f;
            top0[b] = out.i0;
            top1[b] = out.i1;
            p0_bf16[b] = __float2bfloat16(out.v0 / s);
            p1_bf16[b] = __float2bfloat16(out.v1 / s);
        }
        else
        {
            top0[b] = out.i0;
            top1[b] = -1;
            p0_bf16[b] = __float2bfloat16(1.f);
            p1_bf16[b] = __float2bfloat16(0.f);
        }
    }
}
void Backend::softmax_top2_rows(
    const float *logits, int E, int B,
    int *top0, int *top1,
    bf16 *p0, bf16 *p1,
    hipStream_t stream) const
{
    dim3 grid(B), block(ROUTER_THREADS);
    hipLaunchKernelGGL(softmax_top2_rows_kernel, grid, block, 0, stream,
                       logits, E, B, top0, top1, p0, p1);
    HIP_CALL(hipGetLastError());
}