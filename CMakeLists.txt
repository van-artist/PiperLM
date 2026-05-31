cmake_minimum_required(VERSION 3.20)

project(PiperLM LANGUAGES CXX)

option(PIPER_ENABLE_CPU "Build the CPU device/runtime backend" ON)
option(PIPER_ENABLE_HIP "Build the HIP device/runtime backend" OFF)
option(PIPER_ENABLE_CANN "Build the Huawei CANN device/runtime backend" OFF)
option(PIPER_CPU_ENABLE_BLAS "Use CBLAS in the CPU backend when available" ON)

if(NOT PIPER_ENABLE_CPU AND NOT PIPER_ENABLE_HIP AND NOT PIPER_ENABLE_CANN)
    message(FATAL_ERROR "At least one backend must be enabled.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PIPER_SOURCES
    src/main.cpp
    src/backend/backend_registry.cpp
    src/common/global_state.cpp
    src/device/device.cpp
    src/infer/infer.cpp
    src/infer/runState.cpp
    src/infer/sampler.cpp
    src/model/model.cpp
    src/model/modelConfig.cpp
    src/model/transformer.cpp
    src/tokenizer/tokenIndex.cpp
    src/tokenizer/tokenizer.cpp
)

if(PIPER_ENABLE_CPU)
    list(APPEND PIPER_SOURCES
        src/backend/cpu/cpu_backend.cpp
        src/backend/cpu/cpu_backend_registration.cpp
        src/device/cpu/cpu_device.cpp
    )
endif()

if(PIPER_ENABLE_CPU AND PIPER_CPU_ENABLE_BLAS)
    include(CheckIncludeFileCXX)
    find_package(BLAS)
    check_include_file_cxx(cblas.h PIPER_HAS_CBLAS_H)
    check_include_file_cxx(Accelerate/Accelerate.h PIPER_HAS_ACCELERATE_H)
    if(BLAS_FOUND AND (PIPER_HAS_CBLAS_H OR PIPER_HAS_ACCELERATE_H))
        set(PIPER_CPU_USE_CBLAS ON)
        message(STATUS "CPU backend: CBLAS enabled")
    else()
        set(PIPER_CPU_USE_CBLAS OFF)
        message(STATUS "CPU backend: CBLAS not found, using built-in kernels")
    endif()
endif()

if(PIPER_ENABLE_HIP)
    enable_language(HIP)
    find_package(hipblas REQUIRED CONFIG)

    list(APPEND PIPER_SOURCES
        src/backend/hip/hip_backend.cpp
        src/backend/hip/hip_backend_registration.cpp
        src/backend/hip/hip_kernels.cpp
        src/device/hip/hip_device.cpp
    )

    set_source_files_properties(
        src/backend/hip/hip_backend.cpp
        src/backend/hip/hip_backend_registration.cpp
        src/backend/hip/hip_kernels.cpp
        src/device/hip/hip_device.cpp
        PROPERTIES LANGUAGE HIP
    )
endif()

if(PIPER_ENABLE_CANN)
    set(CANN_ROOT "" CACHE PATH "Huawei CANN toolkit root, for example /usr/local/Ascend/ascend-toolkit/latest")

    find_path(CANN_INCLUDE_DIR
        NAMES acl/acl.h
        HINTS
            ${CANN_ROOT}
            $ENV{ASCEND_TOOLKIT_HOME}
            /usr/local/Ascend/ascend-toolkit/latest
        PATH_SUFFIXES include
        REQUIRED
    )

    find_library(CANN_ASCENDCL_LIBRARY
        NAMES ascendcl
        HINTS
            ${CANN_ROOT}
            $ENV{ASCEND_TOOLKIT_HOME}
            /usr/local/Ascend/ascend-toolkit/latest
        PATH_SUFFIXES lib64 lib
        REQUIRED
    )

    list(APPEND PIPER_SOURCES
        src/backend/cann/cann_backend.cpp
        src/backend/cann/cann_backend_registration.cpp
        src/device/cann/cann_device.cpp
    )
endif()

add_executable(muduo ${PIPER_SOURCES})

target_include_directories(muduo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/src/infer
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer
)

if(PIPER_ENABLE_HIP)
    target_link_libraries(muduo PRIVATE hip::hipblas)
endif()

if(PIPER_ENABLE_CANN)
    target_include_directories(muduo PRIVATE ${CANN_INCLUDE_DIR})
    target_link_libraries(muduo PRIVATE ${CANN_ASCENDCL_LIBRARY})
endif()

if(PIPER_CPU_USE_CBLAS)
    target_compile_definitions(muduo PRIVATE PIPER_CPU_USE_CBLAS=1)
    if(PIPER_HAS_ACCELERATE_H AND NOT PIPER_HAS_CBLAS_H)
        target_compile_definitions(muduo PRIVATE PIPER_CPU_USE_ACCELERATE=1)
    endif()
    target_link_libraries(muduo PRIVATE BLAS::BLAS)
endif()
