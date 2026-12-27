#pragma once
#include <hip/hip_runtime.h>
#include <utils/utils.hpp>
#include <moe_common.hpp>

// 连续版本
void launch_axpy_bf16(bf16 *y, const bf16 *x, float a, int n, hipStream_t stream);
// 分散写回版本

void launch_scatter_axpy_bf16(const bf16 *OeK_base,
                              int cap, int D, int K,
                              const PackedRow *packed_rows,
                              const bf16 *packed_weight,
                              int batch_size, const int *e2k,
                              bf16 *O_accum,
                              hipStream_t stream);