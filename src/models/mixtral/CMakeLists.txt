if(NOT PIPER_HIP)
  message(FATAL_ERROR "Mixtral requires PIPER_HIP=ON, hipcc and RCCL")
endif()

set(gpu ${PROJECT_SOURCE_DIR}/src/backends/hip/mixtral)
add_library(mixtral_deps INTERFACE)
target_include_directories(mixtral_deps INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/model
  ${CMAKE_CURRENT_SOURCE_DIR}/engine
  ${CMAKE_CURRENT_SOURCE_DIR}/sampler
  ${CMAKE_CURRENT_SOURCE_DIR}/tokenizer
  ${CMAKE_CURRENT_SOURCE_DIR}/utils
  ${gpu} ${gpu}/backend ${gpu}/kernels)
target_compile_definitions(mixtral_deps INTERFACE PIPER_MIXTRAL __HIP_ENABLE_BF16_CONVERSIONS__)
target_link_libraries(mixtral_deps INTERFACE rccl hipblas)

file(GLOB kernels CONFIGURE_DEPENDS "${gpu}/kernels/*.cpp")
target_sources(piperlm PRIVATE
  mixtral.cpp model/Model.cpp model/ModelConfig.cpp model/Weights.cpp
  engine/KVCache.cpp engine/RuntimeState.cpp
  sampler/GreedySampler.cpp sampler/NucleusSampler.cpp
  tokenizer/Tokenizer.cpp utils/profiling.cpp utils/utils.cpp
  ${gpu}/backend/Backend.cpp ${kernels})
target_link_libraries(piperlm PRIVATE mixtral_deps)
target_link_libraries(piperlm_cli PRIVATE mixtral_deps)
target_sources(piperlm_cli PRIVATE
  ${PROJECT_SOURCE_DIR}/apps/mixtral/latency.cpp
  ${PROJECT_SOURCE_DIR}/apps/mixtral/ppl.cpp)
