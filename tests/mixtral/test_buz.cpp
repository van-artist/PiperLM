#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
#include "utils.hpp"

using bf16 = __hip_bfloat16;

__device__ __forceinline__ float swish(float x) { return x * (1.0f / (1.0f + expf(-x))); }

__global__ void swiglu_inplace(bf16 *UV, int cap, int Hloc, int twoH, long long strideBatch, int batchCount)
{
    int e = blockIdx.y;
    if (e >= batchCount)
        return;
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= cap)
        return;
    bf16 *base = UV + e * strideBatch + r * twoH;
    for (int c = 0; c < Hloc; ++c)
    {
        float u = __bfloat162float(base[c]);
        float v = __bfloat162float(base[Hloc + c]);
        base[c] = __float2bfloat16(swish(u) * v);
    }
}

__global__ void zero_pad_unused_rows(bf16 *Xe, const int *Me, int E, int cap, int D)
{
    int e = blockIdx.x;
    if (e >= E)
        return;
    int r = blockIdx.y;
    if (r < Me[e] || r >= cap)
        return;
    bf16 *row = Xe + ((size_t)e * cap + r) * D;
    for (int c = 0; c < D; ++c)
        row[c] = __float2bfloat16(0.f);
}

static void fill_rand_bf16(bf16 *dptr, size_t elems, unsigned seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<bf16> h(elems);
    for (size_t i = 0; i < elems; ++i)
        h[i] = __float2bfloat16(U(rng));
    HIP_CALL(hipMemcpy(dptr, h.data(), elems * sizeof(bf16), hipMemcpyHostToDevice));
}

static float elapsed_ms(hipEvent_t a, hipEvent_t b)
{
    float ms = 0.f;
    HIP_CALL(hipEventElapsedTime(&ms, a, b));
    return ms;
}

int main()
{
    const int D = 4096;
    const int Hloc = 7168;
    const int twoH = 2 * Hloc;
    const int E = 8;
    const int batch_size = 8;
    const int cap = (int)std::ceil((2.0 * batch_size / E) * 1.5);

    std::vector<int> Me_h(E, 0);
    {
        std::mt19937 rng(2025);
        for (int t = 0; t < 2 * batch_size; ++t)
            Me_h[rng() % E]++;
        for (int e = 0; e < E; ++e)
            Me_h[e] = std::min(Me_h[e], cap);
    }
    int K = 0;
    for (int e = 0; e < E; ++e)
        if (Me_h[e] > 0)
            ++K;
    std::vector<int> active_h;
    active_h.reserve(E);
    for (int e = 0; e < E; ++e)
        if (Me_h[e] > 0)
            active_h.push_back(e);

    bf16 *Xe = nullptr, *UV = nullptr, *Oe = nullptr;
    bf16 *W13 = nullptr, *W2 = nullptr;
    HIP_CALL(hipMalloc(&Xe, (size_t)E * cap * D * sizeof(bf16)));
    HIP_CALL(hipMalloc(&UV, (size_t)E * cap * twoH * sizeof(bf16)));
    HIP_CALL(hipMalloc(&Oe, (size_t)E * cap * D * sizeof(bf16)));
    HIP_CALL(hipMalloc(&W13, (size_t)E * D * twoH * sizeof(bf16)));
    HIP_CALL(hipMalloc(&W2, (size_t)E * Hloc * D * sizeof(bf16)));

    fill_rand_bf16(Xe, (size_t)E * cap * D, 1);
    fill_rand_bf16(UV, (size_t)E * cap * twoH, 2);
    HIP_CALL(hipMemset(Oe, 0, (size_t)E * cap * D * sizeof(bf16)));
    fill_rand_bf16(W13, (size_t)E * D * twoH, 3);
    fill_rand_bf16(W2, (size_t)E * Hloc * D, 4);

    int *Me_d = nullptr;
    HIP_CALL(hipMalloc(&Me_d, E * sizeof(int)));
    HIP_CALL(hipMemcpy(Me_d, Me_h.data(), E * sizeof(int), hipMemcpyHostToDevice));
    dim3 gd(E, cap), bd(1, 1, 1);
    zero_pad_unused_rows<<<gd, bd>>>(Xe, Me_d, E, cap, D);
    HIP_CALL(hipGetLastError());

    int *active_d = nullptr;
    if (K > 0)
    {
        HIP_CALL(hipMalloc(&active_d, K * sizeof(int)));
        HIP_CALL(hipMemcpy(active_d, active_h.data(), K * sizeof(int), hipMemcpyHostToDevice));
    }

    const int m1 = cap, k1 = D, n1 = twoH;
    const int m2 = cap, k2 = Hloc, n2 = D;

    const long long strideA1 = (long long)cap * D;
    const long long strideB1 = (long long)D * twoH;
    const long long strideC1 = (long long)cap * twoH;

    const long long strideA2 = (long long)cap * twoH;
    const long long strideB2 = (long long)Hloc * D;
    const long long strideC2 = (long long)cap * D;

    const float alpha = 1.f, beta = 0.f;

    hipblasHandle_t handle;
    HIPBLAS_CALL(hipblasCreate(&handle));
    hipStream_t stream;
    HIP_CALL(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    HIPBLAS_CALL(hipblasSetStream(handle, stream));

    hipEvent_t ev0, ev1;
    HIP_CALL(hipEventCreate(&ev0));
    HIP_CALL(hipEventCreate(&ev1));

    auto bench_batchE = [&]()
    {
        HIP_CALL(hipDeviceSynchronize());
        HIP_CALL(hipEventRecord(ev0, stream));
        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 m1, n1, k1, &alpha, Xe, HIPBLAS_R_16B, m1, strideA1, W13, HIPBLAS_R_16B, k1, strideB1,
                                                 &beta, UV, HIPBLAS_R_16B, m1, strideC1, E, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        dim3 grid((cap + 255) / 256, E);
        dim3 block(256);
        swiglu_inplace<<<grid, block, 0, stream>>>(UV, cap, Hloc, twoH, strideC1, E);
        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 m2, n2, k2, &alpha, UV, HIPBLAS_R_16B, m2, strideA2, W2, HIPBLAS_R_16B, k2, strideB2,
                                                 &beta, Oe, HIPBLAS_R_16B, m2, strideC2, E, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        HIP_CALL(hipEventRecord(ev1, stream));
        HIP_CALL(hipEventSynchronize(ev1));
        float warm = elapsed_ms(ev0, ev1);

        const int iters = 50;
        HIP_CALL(hipEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
        {
            HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     m1, n1, k1, &alpha, Xe, HIPBLAS_R_16B, m1, strideA1, W13, HIPBLAS_R_16B, k1, strideB1,
                                                     &beta, UV, HIPBLAS_R_16B, m1, strideC1, E, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
            dim3 grid2((cap + 255) / 256, E);
            swiglu_inplace<<<grid2, block, 0, stream>>>(UV, cap, Hloc, twoH, strideC1, E);
            HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     m2, n2, k2, &alpha, UV, HIPBLAS_R_16B, m2, strideA2, W2, HIPBLAS_R_16B, k2, strideB2,
                                                     &beta, Oe, HIPBLAS_R_16B, m2, strideC2, E, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        }
        HIP_CALL(hipEventRecord(ev1, stream));
        HIP_CALL(hipEventSynchronize(ev1));
        float avg = elapsed_ms(ev0, ev1) / iters;
        printf("A batch=E avg=%.3f ms warm=%.3f\n", avg, warm);
    };

    auto bench_batchK_compress = [&]()
    {
        if (K == 0)
        {
            printf("batch_size batch=K avg=0.000 ms warm=0.000\n");
            return;
        }

        bf16 *XeK = nullptr, *UVK = nullptr, *OeK = nullptr, *W13K = nullptr, *W2K = nullptr;
        HIP_CALL(hipMalloc(&XeK, (size_t)K * cap * D * sizeof(bf16)));
        HIP_CALL(hipMalloc(&UVK, (size_t)K * cap * twoH * sizeof(bf16)));
        HIP_CALL(hipMalloc(&OeK, (size_t)K * cap * D * sizeof(bf16)));
        HIP_CALL(hipMalloc(&W13K, (size_t)K * D * twoH * sizeof(bf16)));
        HIP_CALL(hipMalloc(&W2K, (size_t)K * Hloc * D * sizeof(bf16)));

        size_t rowBytes_X = (size_t)D * sizeof(bf16);
        size_t pitch_X = rowBytes_X;
        size_t height_X = cap;

        HIP_CALL(hipDeviceSynchronize());
        HIP_CALL(hipEventRecord(ev0, stream));
        for (int k = 0; k < K; ++k)
        {
            int e = active_h[k];
            const bf16 *srcXe = Xe + (long long)e * cap * D;
            bf16 *dstXe = XeK + (long long)k * cap * D;
            HIP_CALL(hipMemcpy2DAsync(dstXe, pitch_X, srcXe, pitch_X, rowBytes_X, height_X, hipMemcpyDeviceToDevice, stream));

            const bf16 *srcW13 = W13 + (long long)e * D * twoH;
            bf16 *dstW13 = W13K + (long long)k * D * twoH;
            HIP_CALL(hipMemcpyAsync(dstW13, srcW13, (size_t)D * twoH * sizeof(bf16), hipMemcpyDeviceToDevice, stream));

            const bf16 *srcW2 = W2 + (long long)e * Hloc * D;
            bf16 *dstW2 = W2K + (long long)k * Hloc * D;
            HIP_CALL(hipMemcpyAsync(dstW2, srcW2, (size_t)Hloc * D * sizeof(bf16), hipMemcpyDeviceToDevice, stream));
        }

        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 m1, n1, k1, &alpha, XeK, HIPBLAS_R_16B, m1, (long long)cap * D, W13K, HIPBLAS_R_16B, k1, (long long)D * twoH,
                                                 &beta, UVK, HIPBLAS_R_16B, m1, (long long)cap * twoH, K, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        dim3 grid((cap + 255) / 256, K);
        dim3 block(256);
        swiglu_inplace<<<grid, block, 0, stream>>>(UVK, cap, Hloc, twoH, (long long)cap * twoH, K);
        HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                 m2, n2, k2, &alpha, UVK, HIPBLAS_R_16B, m2, (long long)cap * twoH, W2K, HIPBLAS_R_16B, k2, (long long)Hloc * D,
                                                 &beta, OeK, HIPBLAS_R_16B, m2, (long long)cap * D, K, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        HIP_CALL(hipEventRecord(ev1, stream));
        HIP_CALL(hipEventSynchronize(ev1));
        float warm = elapsed_ms(ev0, ev1);

        const int iters = 50;
        HIP_CALL(hipEventRecord(ev0, stream));
        for (int it = 0; it < iters; ++it)
        {
            for (int k = 0; k < K; ++k)
            {
                int e = active_h[k];
                const bf16 *srcXe = Xe + (long long)e * cap * D;
                bf16 *dstXe = XeK + (long long)k * cap * D;
                HIP_CALL(hipMemcpy2DAsync(dstXe, pitch_X, srcXe, pitch_X, rowBytes_X, height_X, hipMemcpyDeviceToDevice, stream));
            }
            HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     m1, n1, k1, &alpha, XeK, HIPBLAS_R_16B, m1, (long long)cap * D, W13K, HIPBLAS_R_16B, k1, (long long)D * twoH,
                                                     &beta, UVK, HIPBLAS_R_16B, m1, (long long)cap * twoH, K, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
            dim3 grid2((cap + 255) / 256, K);
            swiglu_inplace<<<grid2, block, 0, stream>>>(UVK, cap, Hloc, twoH, (long long)cap * twoH, K);
            HIPBLAS_CALL(hipblasGemmStridedBatchedEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                                     m2, n2, k2, &alpha, UVK, HIPBLAS_R_16B, m2, (long long)cap * twoH, W2K, HIPBLAS_R_16B, k2, (long long)Hloc * D,
                                                     &beta, OeK, HIPBLAS_R_16B, m2, (long long)cap * D, K, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        }
        HIP_CALL(hipEventRecord(ev1, stream));
        HIP_CALL(hipEventSynchronize(ev1));
        float avg = elapsed_ms(ev0, ev1) / iters;
        printf("batch_size batch=K(compact Xe+W) avg=%.3f ms warm=%.3f\n", avg, warm);

        HIP_CALL(hipFree(XeK));
        HIP_CALL(hipFree(UVK));
        HIP_CALL(hipFree(OeK));
        HIP_CALL(hipFree(W13K));
        HIP_CALL(hipFree(W2K));
    };

    auto bench_per_expert = [&]()
    {
        HIP_CALL(hipDeviceSynchronize());
        HIP_CALL(hipEventRecord(ev0, stream));
        const int iters = 50;
        for (int it = 0; it < iters; ++it)
        {
            for (int e = 0; e < E; ++e)
            {
                if (Me_h[e] == 0)
                    continue;
                const bf16 *A1 = Xe + (long long)e * strideA1;
                const bf16 *B1 = W13 + (long long)e * strideB1;
                bf16 *C1 = UV + (long long)e * strideC1;
                HIPBLAS_CALL(hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                           Me_h[e], n1, k1, &alpha,
                                           A1, HIPBLAS_R_16B, cap,
                                           B1, HIPBLAS_R_16B, k1,
                                           &beta,
                                           C1, HIPBLAS_R_16B, cap,
                                           HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
                dim3 grid((cap + 255) / 256, 1);
                dim3 block(256);
                swiglu_inplace<<<grid, block, 0, stream>>>(C1, cap, Hloc, twoH, strideC1, 1);
                const bf16 *A2 = UV + (long long)e * strideA2;
                const bf16 *B2 = W2 + (long long)e * strideB2;
                bf16 *C2 = Oe + (long long)e * strideC2;
                HIPBLAS_CALL(hipblasGemmEx(handle, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                           Me_h[e], n2, k2, &alpha,
                                           A2, HIPBLAS_R_16B, cap,
                                           B2, HIPBLAS_R_16B, k2,
                                           &beta,
                                           C2, HIPBLAS_R_16B, cap,
                                           HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
            }
        }
        HIP_CALL(hipEventRecord(ev1, stream));
        HIP_CALL(hipEventSynchronize(ev1));
        float avg = elapsed_ms(ev0, ev1) / iters;
        printf("C per-expert(K launches) avg=%.3f ms\n", avg);
    };

    printf("D=%d Hloc=%d E=%d batch_size=%d cap=%d K=%d\n", D, Hloc, E, batch_size, cap, K);
    printf("Me:");
    for (int e = 0; e < E; ++e)
        printf(" %d", Me_h[e]);
    printf("\n");

    bench_batchE();
    bench_batchK_compress();
    bench_per_expert();

    HIPBLAS_CALL(hipblasDestroy(handle));
    HIP_CALL(hipStreamDestroy(stream));
    HIP_CALL(hipEventDestroy(ev0));
    HIP_CALL(hipEventDestroy(ev1));
    HIP_CALL(hipFree(Xe));
    HIP_CALL(hipFree(UV));
    HIP_CALL(hipFree(Oe));
    HIP_CALL(hipFree(W13));
    HIP_CALL(hipFree(W2));
    HIP_CALL(hipFree(Me_d));
    if (active_d)
        HIP_CALL(hipFree(active_d));
    return 0;
}