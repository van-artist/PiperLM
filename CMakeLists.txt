cmake_minimum_required(VERSION 3.21)
project(PiperLM LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(PIPER_CUDA "Add NVIDIA CUDA backend" OFF)
option(PIPER_HIP "Add HIP backend (use hipcc as CXX compiler)" OFF)
option(PIPER_MIXTRAL "Register Mixtral 8x7B on two HIP devices" OFF)
option(PIPER_TESTS "Build diagnostics" OFF)

add_library(piperlm STATIC
  src/inference/generator.cpp
  src/inference/sampler.cpp
  src/models/registry.cpp
  src/backends/factory.cpp
  src/backends/cpu/backend.cpp)
target_include_directories(piperlm PUBLIC include)
if(MSVC)
  target_compile_options(piperlm PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  target_compile_definitions(piperlm PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

add_executable(piperlm_cli apps/main.cpp)
set_target_properties(piperlm_cli PROPERTIES OUTPUT_NAME piperlm)
target_link_libraries(piperlm_cli PRIVATE piperlm)

include(cmake/Backends.cmake)
add_subdirectory(src/models/llama)
if(PIPER_MIXTRAL)
  add_subdirectory(src/models/mixtral)
endif()
if(PIPER_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
