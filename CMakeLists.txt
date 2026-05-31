cmake_minimum_required(VERSION 3.20)

project(PiperLM LANGUAGES CXX)

option(PIPER_ENABLE_CPU "Build the CPU device/runtime backend" ON)
option(PIPER_ENABLE_HIP "Build the HIP device/runtime backend" OFF)

if(NOT PIPER_ENABLE_CPU AND NOT PIPER_ENABLE_HIP)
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
