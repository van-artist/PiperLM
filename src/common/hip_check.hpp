#ifndef HIP_CHECK_HPP
#define HIP_CHECK_HPP

#include <cstdlib>
#include <iostream>

#include <hip/hip_runtime.h>
#include <hipblas.h>

#define HIP_CHECK(expr)                                                   \
    do                                                                    \
    {                                                                     \
        hipError_t _status = (expr);                                      \
        if (_status != hipSuccess)                                        \
        {                                                                 \
            std::cerr << "[HIP] " << __FILE__ << ":" << __LINE__ << " "  \
                      << hipGetErrorString(_status) << std::endl;         \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                 \
    } while (0)

#define HIPBLAS_CHECK(expr)                                               \
    do                                                                    \
    {                                                                     \
        hipblasStatus_t _status = (expr);                                 \
        if (_status != HIPBLAS_STATUS_SUCCESS)                            \
        {                                                                 \
            std::cerr << "[hipBLAS] " << __FILE__ << ":" << __LINE__      \
                      << " status=" << _status << std::endl;              \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                 \
    } while (0)

#endif
