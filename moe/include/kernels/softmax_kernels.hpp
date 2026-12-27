#pragma once
#include <hip/hip_runtime.h>
#include <utils.hpp>

void launch_softmax_kernel(
    float *scores,
    int rows,
    int T,
    const int *pos_b,
    int head_num_local,
    int T_eff_global,
    hipStream_t stream);

void launch_softmax_fp32_to_bf16(
    const float *logits,
    bf16 *probs_bf16,
    int rows, int T,
    const int *pos_b,
    int head_num_local,
    int T_eff_global,
    hipStream_t stream);
void launch_softmax_fp32_inplace(float *x,
                                 int rows,
                                 int cols,
                                 const float *add_mask,
                                 hipStream_t stream);