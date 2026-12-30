add_library(piper_dense_config STATIC src/model/modelConfig.cpp)
target_compile_features(piper_dense_config PUBLIC cxx_std_17)
target_include_directories(piper_dense_config PUBLIC src/model)
if(NOT PIPER_DENSE)
  return()
endif()

add_library(piper_dense STATIC
  src/backend/backend.cpp
  src/backend/dcu_kernels.cpp
  src/infer/infer.cpp
  src/infer/runState.cpp
  src/infer/sampler.cpp
  src/model/model.cpp
  src/model/tokenIndex.cpp
  src/model/tokenizer.cpp
  src/model/transformer.cpp)
add_library(PiperLM::dense ALIAS piper_dense)
target_include_directories(piper_dense PUBLIC src src/backend src/infer)
target_link_libraries(piper_dense PUBLIC piper_dense_config hipblas)
if(PIPER_LM_CLI)
  piper_command(piper-dense src/main.cpp PiperLM::dense)
endif()
