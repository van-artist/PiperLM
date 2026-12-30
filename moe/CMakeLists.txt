add_library(piper_moe_config STATIC src/model/ModelConfig.cpp)
target_compile_features(piper_moe_config PUBLIC cxx_std_17)
target_include_directories(piper_moe_config PUBLIC include PRIVATE include/model)
if(NOT PIPER_MOE)
  return()
endif()

add_library(piper_moe STATIC
  src/backend/Backend.cpp
  src/engine/Engine.cpp
  src/engine/KVCache.cpp
  src/engine/RuntimeState.cpp
  src/kernels/attention_kernels.cpp
  src/kernels/axpy_kernels.cpp
  src/kernels/moe_kernels.cpp
  src/kernels/rmsnorm_kernels.cpp
  src/kernels/rope_kernels.cpp
  src/kernels/sampling_kernels.cpp
  src/kernels/softmax_kernels.cpp
  src/kernels/swiGLU_kernels.cpp
  src/model/Model.cpp
  src/model/Weights.cpp
  src/sampler/GreedySampler.cpp
  src/sampler/NucleusSampler.cpp
  src/tokenizer/Tokenizer.cpp
  src/utils/profiling.cpp
  src/utils/utils.cpp)
add_library(PiperLM::moe ALIAS piper_moe)
target_include_directories(piper_moe PUBLIC include include/model include/backend
  include/engine include/sampler include/tokenizer include/utils include/kernels)
target_compile_definitions(piper_moe PUBLIC __HIP_ENABLE_BF16_CONVERSIONS__)
target_link_libraries(piper_moe PUBLIC piper_moe_config hipblas rccl)
if(PIPER_LM_CLI)
  piper_command(piper-moe src/main.cpp PiperLM::moe)
  piper_command(cli_latency src/cli/cli_latency.cpp PiperLM::moe)
  piper_command(cli_ppl src/cli/cli_ppl.cpp PiperLM::moe)
endif()
if(PIPER_TESTS)
  add_subdirectory(tests)
endif()
