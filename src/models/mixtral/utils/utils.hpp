#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <iostream>

#ifndef __HIP_ENABLE_BF16_CONVERSIONS__
#define __HIP_ENABLE_BF16_CONVERSIONS__
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#ifndef RMSNORM_THREADS
#define RMSNORM_THREADS 256
#endif

using bf16 = __hip_bfloat16;

#define HIP_CALL(expr)                                                  \
    do                                                                  \
    {                                                                   \
        hipError_t _e = (expr);                                         \
        if (_e != hipSuccess)                                           \
        {                                                               \
            std::cerr << "[HIP] " << __FILE__ << ":" << __LINE__ << " " \
                      << hipGetErrorString(_e) << std::endl;            \
            std::exit(EXIT_FAILURE);                                    \
        }                                                               \
    } while (0)

#define HIPBLAS_CALL(expr)                                           \
    do                                                               \
    {                                                                \
        hipblasStatus_t _status = (expr);                            \
        if (_status != HIPBLAS_STATUS_SUCCESS)                       \
        {                                                            \
            std::cerr << "[hipBLAS] " << __FILE__ << ":" << __LINE__ \
                      << " status=" << _status << std::endl;         \
            exit(EXIT_FAILURE);                                      \
        }                                                            \
    } while (0)

#define NCCL_CALL(expr)                                                \
    do                                                                 \
    {                                                                  \
        ncclResult_t _r = (expr);                                      \
        if (_r != ncclSuccess)                                         \
        {                                                              \
            std::cerr << "[NCCL/RCCL] " << __FILE__ << ":" << __LINE__ \
                      << " " << ncclGetErrorString(_r) << std::endl;   \
            std::exit(EXIT_FAILURE);                                   \
        }                                                              \
    } while (0)
#define RCCL_CALL(expr)                                                  \
    do                                                                   \
    {                                                                    \
        ncclResult_t _r = (expr);                                        \
        if (_r != ncclSuccess)                                           \
        {                                                                \
            std::cerr << "[RCCL] " << __FILE__ << ":" << __LINE__ << " " \
                      << ncclGetErrorString(_r) << std::endl;            \
            std::exit(EXIT_FAILURE);                                     \
        }                                                                \
    } while (0)

void print_hip_devices();
std::vector<std::string> splite(const std::string &str, const std::string &delimiter);
void print_json(nlohmann::json j);
size_t get_file_size(const std::string &path);
void print_ptr_info(const char *name, const void *ptr, size_t nbytes);
void dev_to_host_bf16(const bf16 *dev_ptr, int elems, int device, std::vector<float> &out);
void dev_to_host_bf16_raw(const bf16 *dev_ptr, int elems, int device, std::vector<bf16> &out);
void load_ref_bin(const std::string &path, std::vector<float> &out);
void append_row_from_device_bf16(const bf16 *dev_ptr, int elems, int device, const std::string &path);
void d2d_copy_bf16(bf16 *dst, int dst_dev, const bf16 *src, int src_dev, int elems);
void ensure_dir(const std::string &dir);
bool file_exists(const std::string &path);
void softmax_host(const std::vector<float> &z, std::vector<float> &p);
void print_vec_diff(const char *tag, int layer,
                    const std::vector<float> &got,
                    const std::vector<float> &ref);
