#pragma once
#include <hip/hip_runtime.h>
#include <utils.hpp>

void launch_greedy_sampling(const bf16 *logits_V,
                            int V,
                            int *out_id_dev,
                            hipStream_t stream);
