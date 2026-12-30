cmake_minimum_required(VERSION 3.21)
project(PiperLM LANGUAGES CXX)
include(GNUInstallDirs)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(PIPER_DENSE "Build the dense HIP engine" ON)
option(PIPER_MOE "Build the two-device MoE HIP engine" ON)
option(PIPER_TESTS "Build standalone MoE device diagnostics" OFF)
option(PIPER_LM_CLI "Build inference and benchmark commands" ON)
option(PIPER_LM_HOST_TESTS "Test checkpoint metadata without a GPU" ${PROJECT_IS_TOP_LEVEL})
if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
endif()
if(PIPER_TESTS AND NOT PIPER_MOE)
  message(FATAL_ERROR "PIPER_TESTS requires PIPER_MOE. Use PIPER_LM_HOST_TESTS for CPU checks.")
endif()

if(PIPER_DENSE OR PIPER_MOE)
  # Device code lives in .cpp files and must be compiled by a HIP driver.
  include(CheckCXXSourceCompiles)
  check_cxx_source_compiles("
    #include <hip/hip_runtime.h>
    #include <hipblas/hipblas.h>
    #include <hipcub/hipcub.hpp>
    __global__ void probe() {}
    int main() { return 0; }" PIPER_HAS_HIP)
  if(NOT PIPER_HAS_HIP)
    message(FATAL_ERROR "Use hipcc with HIP, hipCUB and hipBLAS in a fresh build directory, or set -DPIPER_DENSE=OFF -DPIPER_MOE=OFF for host tests.")
  endif()
endif()

function(piper_command name source engine)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE ${engine})
  install(TARGETS ${name} RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endfunction()

if(PIPER_DENSE OR PIPER_LM_HOST_TESTS)
  add_subdirectory(dense)
endif()
if(PIPER_MOE OR PIPER_LM_HOST_TESTS)
  add_subdirectory(moe)
endif()
if(PIPER_LM_HOST_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
