#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utils.hpp>
#include <kernels/swiGLU_kernels.hpp>

__global__ void swiGLU_kernel(__hip_bfloat16 *__restrict__ up,
                              const __hip_bfloat16 *__restrict__ gate,
                              int hiddenDim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hiddenDim)
        return;
    float u = __bfloat162float(up[i]);
    float g = __bfloat162float(gate[i]);
    float silu_g = g / (1.f + __expf(-g));
    up[i] = __float2bfloat16(u * silu_g);
}

static void err_stats_up(const std::vector<__hip_bfloat16> &A,
                         const std::vector<__hip_bfloat16> &batch_size,
                         int Hloc, int cap, int K, int rowStride)
{
    size_t rows = size_t(K) * size_t(cap);
    double mae = 0, mse = 0;
    float max_abs = 0, max_rel = 0;
    size_t cnt = 0, bad = 0;

    for (size_t r = 0; r < rows; ++r)
    {
        size_t base = r * size_t(rowStride);
        for (int i = 0; i < Hloc; ++i)
        {
            float a = __bfloat162float(A[base + i]);
            float b = __bfloat162float(batch_size[base + i]);
            float ad = fabsf(a - b);
            float rd = (fabsf(b) > 0) ? ad / fabsf(b) : (ad > 0 ? 1.f : 0.f);
            mae += ad;
            mse += double(ad) * double(ad);
            max_abs = std::max(max_abs, ad);
            max_rel = std::max(max_rel, rd);
            ++cnt;
            if (ad > 0.02f && rd > 0.02f)
                ++bad;
        }
    }
    mae /= double(cnt);
    mse /= double(cnt);
    std::printf("compare(strided vs rowwise on up): mae=%.3e rmse=%.3e max_abs=%.3e max_rel=%.3e bad(>2%%)=%zu/%zu\n",
                mae, std::sqrt(mse), max_abs, max_rel, bad, cnt);
}

int main(int argc, char **argv)
{
    const int Hloc = 7168;
    const int cap = 4;
    const int K = 6;
    const int rowStride = Hloc * 2 + 64;
    const int rows = K * cap;
    const int iters = (argc > 1) ? std::atoi(argv[1]) : 200;

    HIP_CALL(hipSetDevice(0));
    hipStream_t s;
    HIP_CALL(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));

    size_t totalElems = size_t(rows) * size_t(rowStride);
    std::vector<__hip_bfloat16> base_init(totalElems);
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> U(-3.f, 3.f);
        for (int r = 0; r < rows; ++r)
        {

            for (int i = 0; i < Hloc; ++i)
                base_init[size_t(r) * rowStride + i] = __float2bfloat16(U(rng));

            for (int i = 0; i < Hloc; ++i)
                base_init[size_t(r) * rowStride + Hloc + i] = __float2bfloat16(U(rng));
        }
    }

    __hip_bfloat16 *dA = nullptr, *dB = nullptr;
    HIP_CALL(hipMalloc(&dA, totalElems * sizeof(__hip_bfloat16)));
    HIP_CALL(hipMalloc(&dB, totalElems * sizeof(__hip_bfloat16)));

    HIP_CALL(hipMemcpy(dA, base_init.data(), totalElems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    launch_swiGLU_strided_batch(dA, Hloc, cap, K, rowStride, s);
    HIP_CALL(hipStreamSynchronize(s));

    HIP_CALL(hipMemcpy(dA, base_init.data(), totalElems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it)
        launch_swiGLU_strided_batch(dA, Hloc, cap, K, rowStride, s);
    HIP_CALL(hipStreamSynchronize(s));
    auto t1 = std::chrono::high_resolution_clock::now();
    double us_strided = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    HIP_CALL(hipMemcpy(dB, base_init.data(), totalElems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    const int threads = 256, blocks = (Hloc + threads - 1) / threads;
    t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it)
    {
        for (int r = 0; r < rows; ++r)
        {
            __hip_bfloat16 *row = dB + size_t(r) * rowStride;
            swiGLU_kernel<<<blocks, threads, 0, s>>>(row, row + Hloc, Hloc);
        }
    }
    HIP_CALL(hipStreamSynchronize(s));
    t1 = std::chrono::high_resolution_clock::now();
    double us_rowloop = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    std::printf("Hloc=%d cap=%d K=%d rowStride=%d iters=%d\n", Hloc, cap, K, rowStride, iters);
    std::printf("strided-batch per-iter = %.3f us\n", us_strided);
    std::printf("rowwise-loop  per-iter = %.3f us\n", us_rowloop);
    std::printf("speedup(strided/rowwise) = %.2fx\n", us_rowloop / us_strided);

    HIP_CALL(hipMemcpy(dA, base_init.data(), totalElems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    HIP_CALL(hipMemcpy(dB, base_init.data(), totalElems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
    launch_swiGLU_strided_batch(dA, Hloc, cap, K, rowStride, s);
    for (int r = 0; r < rows; ++r)
    {
        __hip_bfloat16 *row = dB + size_t(r) * rowStride;
        swiGLU_kernel<<<blocks, threads, 0, s>>>(row, row + Hloc, Hloc);
    }
    HIP_CALL(hipStreamSynchronize(s));

    std::vector<__hip_bfloat16> gotA(totalElems), gotB(totalElems);
    HIP_CALL(hipMemcpy(gotA.data(), dA, totalElems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    HIP_CALL(hipMemcpy(gotB.data(), dB, totalElems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
    err_stats_up(gotA, gotB, Hloc, cap, K, rowStride);

    hipFree(dA);
    hipFree(dB);
    hipStreamDestroy(s);
    return 0;
}