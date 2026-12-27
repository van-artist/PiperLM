#pragma once
#include <hip/hip_runtime.h>
#include <utils.hpp>
#include <moe_common.hpp>

hipError_t launch_moe_router_pack_compact(
    const float *logits,
    const bf16 *X_norm,
    int batch_size, int E, int D,
    int cap,

    bf16 *XeK,
    int cap_stride_D,

    int *active_e,
    int *e2k,
    int *K_dev,

    PackedRow *packed_rows,
    bf16 *packed_weight,
    hipStream_t stream);

void launch_softmax_top2_rows(const float *logits, int E, int B,
                              int *top0, int *top1,
                              float *p0, float *p1,
                              hipStream_t stream);