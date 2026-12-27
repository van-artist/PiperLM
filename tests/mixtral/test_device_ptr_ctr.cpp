#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <vector>
#include <iostream>

static void h2d_fill_bf16(bf16 *dptr, const std::vector<float> &h, int device)
{
    HIP_CALL(hipSetDevice(device));
    std::vector<bf16> tmp(h.size());
    for (size_t i = 0; i < h.size(); ++i)
        tmp[i] = __float2bfloat16(h[i]);
    HIP_CALL(hipMemcpy(dptr, tmp.data(), tmp.size() * sizeof(bf16), hipMemcpyHostToDevice));
}

__global__ void router_choose_A(bf16 **A_sel_dev, bf16 *A0, bf16 *A1, int which)
{
    if (threadIdx.x == 0 && blockIdx.x == 0)
    {
        *A_sel_dev = (which == 0) ? A0 : A1;
    }
}

int main()
{
    const int dev = 0;
    HIP_CALL(hipSetDevice(dev));

    const int m = 2, k = 2, n = 2;

    bf16 *A0 = nullptr, *A1 = nullptr, *batch_size = nullptr, *C = nullptr;
    HIP_CALL(hipMalloc(&A0, m * k * sizeof(bf16)));
    HIP_CALL(hipMalloc(&A1, m * k * sizeof(bf16)));
    HIP_CALL(hipMalloc(&batch_size, k * n * sizeof(bf16)));
    HIP_CALL(hipMalloc(&C, m * n * sizeof(bf16)));

    h2d_fill_bf16(A0, std::vector<float>(m * k, 1.0f), dev);
    h2d_fill_bf16(A1, std::vector<float>(m * k, 2.0f), dev);
    std::vector<float> Bh(k * n, 0.0f);
    Bh[0] = 1.0f;
    Bh[3] = 1.0f;
    h2d_fill_bf16(batch_size, Bh, dev);

    bf16 **A_sel_host = nullptr;
    bf16 **A_sel_dev = nullptr;
    HIP_CALL(hipHostMalloc((void **)&A_sel_host, sizeof(bf16 *), hipHostMallocMapped));
    HIP_CALL(hipHostGetDevicePointer((void **)&A_sel_dev, A_sel_host, 0));
    *A_sel_host = nullptr;

    hipblasHandle_t h;
    HIPBLAS_CALL(hipblasCreate(&h));
    const float alpha = 1.0f, beta = 0.0f;

    auto run_once = [&](int whichA)
    {
        router_choose_A<<<1, 1>>>(A_sel_dev, A0, A1, whichA);
        HIP_CALL(hipDeviceSynchronize());

        bf16 *A = *A_sel_host;
        HIP_CALL(hipMemset(C, 0, m * n * sizeof(bf16)));

        HIPBLAS_CALL(hipblasGemmEx(
            h,
            HIPBLAS_OP_N, HIPBLAS_OP_N,
            m, n, k,
            &alpha,
            batch_size, HIPBLAS_R_16B, k,
            A, HIPBLAS_R_16B, m,
            &beta,
            C, HIPBLAS_R_16B, m,
            HIPBLAS_R_32F,
            HIPBLAS_GEMM_DEFAULT));

        std::vector<bf16> C_h(m * n);
        HIP_CALL(hipMemcpy(C_h.data(), C, m * n * sizeof(bf16), hipMemcpyDeviceToHost));
        std::cout << "whichA=" << whichA
                  << "  C[0,0]=" << __bfloat162float(C_h[0])
                  << " (expect " << (whichA ? 2 : 1) << ")\n";
    };

    run_once(0);
    run_once(1);

    HIPBLAS_CALL(hipblasDestroy(h));
    HIP_CALL(hipFree(A0));
    HIP_CALL(hipFree(A1));
    HIP_CALL(hipFree(batch_size));
    HIP_CALL(hipFree(C));
    HIP_CALL(hipHostFree(A_sel_host));
    return 0;
}