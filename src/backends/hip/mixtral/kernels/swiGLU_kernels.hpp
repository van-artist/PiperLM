#pragma once
#include <hip/hip_runtime.h>
#include <utils/utils.hpp>

void launch_swiGLU(bf16 *up, const bf16 *gate, int hiddenDim, hipStream_t stream);
void launch_swiGLU_batch(bf16 *up, const bf16 *gate, int hiddenDim, int batch_size, hipStream_t stream);
void launch_swiGLU_strided_batch(bf16 *base,
                                 int Hloc, int cap, int K,
                                 int rowStrideElems,
                                 hipStream_t stream);