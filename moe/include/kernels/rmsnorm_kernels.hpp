#pragma once
#include <hip/hip_runtime.h>
#include <utils/utils.hpp>

void launch_rmsnorm(bf16 *y, const bf16 *x, const bf16 *w, int n, hipStream_t stream);
void launch_rmsnorm_batch(bf16 *y, const bf16 *x, const bf16 *w, int n, int batch_size, hipStream_t stream);