#pragma once
#include <hip/hip_runtime.h>
#include <utils/utils.hpp>

void launch_rope(bf16 *q, bf16 *k,
                 int batch_size, int head_num, int head_dim,
                 const float *cos_tab, const float *sin_tab,
                 int pos,
                 hipStream_t stream);

void launch_rope_batch(bf16 *q, bf16 *k,
                       int batch_size, int head_num, int head_dim,
                       const float *cos_tab, const float *sin_tab,
                       const int *pos_dev,
                       hipStream_t stream);

void launch_rope_fused(bf16 *qk,
                       int batch_size, int total_head_num, int head_dim,
                       const float *cos_tab, const float *sin_tab,
                       int pos,
                       hipStream_t stream);

void launch_rope_fused_batch(bf16 *qk,
                             int batch_size, int total_head_num, int head_dim,
                             const float *cos_tab, const float *sin_tab,
                             const int *pos_dev,
                             hipStream_t stream);