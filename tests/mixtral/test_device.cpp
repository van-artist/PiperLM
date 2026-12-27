#include <hip/hip_runtime.h>
#include <utils/utils.hpp>
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>

static inline float b2f(bf16 v) { return __bfloat162float(v); }
static inline bf16 f2b(float x) { return __float2bfloat16(x); }

static void enable_peer_access(int device, int peer)
{
    HIP_CALL(hipSetDevice(device));
    hipError_t err = hipDeviceEnablePeerAccess(peer, 0);
    if (err == hipErrorPeerAccessAlreadyEnabled)
    {
        hipError_t clear = hipGetLastError();
        if (clear != hipSuccess && clear != hipErrorPeerAccessAlreadyEnabled)
            HIP_CALL(clear);
        return;
    }
    HIP_CALL(err);
}

__global__ void gemv_bf16_f32acc(const bf16 *__restrict__ W, const bf16 *__restrict__ x, bf16 *__restrict__ y, int M, int K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M)
        return;
    const bf16 *wrow = W + (size_t)i * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
    {
        acc = fmaf(__bfloat162float(wrow[k]), __bfloat162float(x[k]), acc);
    }
    y[i] = __float2bfloat16(acc);
}

static void h2d_bf16(int dev, bf16 *dst, const std::vector<bf16> &src)
{
    HIP_CALL(hipSetDevice(dev));
    HIP_CALL(hipMemcpy(dst, src.data(), sizeof(bf16) * src.size(), hipMemcpyHostToDevice));
}
static void d2h_bf16(int dev, std::vector<bf16> &dst, const bf16 *src, size_t n)
{
    dst.resize(n);
    HIP_CALL(hipSetDevice(dev));
    HIP_CALL(hipMemcpy(dst.data(), src, sizeof(bf16) * n, hipMemcpyDeviceToHost));
}

static void cpu_gemv_ref(std::vector<float> &y, const std::vector<bf16> &W, const std::vector<bf16> &x, int M, int K)
{
    y.assign(M, 0.f);
    for (int i = 0; i < M; ++i)
    {
        long double acc = 0;
        const bf16 *wrow = &W[(size_t)i * K];
        for (int k = 0; k < K; ++k)
            acc += (long double)b2f(wrow[k]) * (long double)b2f(x[k]);
        y[i] = (float)acc;
    }
}

static void to_float(std::vector<float> &out, const std::vector<bf16> &in)
{
    out.resize(in.size());
    for (size_t i = 0; i < in.size(); ++i)
        out[i] = b2f(in[i]);
}

static void stats(const char *tag, const std::vector<float> &got, const std::vector<float> &ref)
{
    if (got.size() != ref.size())
    {
        std::fprintf(stderr, "[%s] size mismatch %zu vs %zu\n", tag, got.size(), ref.size());
        return;
    }
    double sum = 0.0, mn = 1e300, mx = -1.0;
    size_t mni = 0, mxi = 0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        double d = std::fabs((double)got[i] - (double)ref[i]);
        sum += d;
        if (d < mn)
        {
            mn = d;
            mni = i;
        }
        if (d > mx)
        {
            mx = d;
            mxi = i;
        }
    }
    std::fprintf(stderr, "[%s] first10\n", tag);
    for (int i = 0; i < 10 && i < (int)got.size(); ++i)
    {
        double d = std::fabs((double)got[i] - (double)ref[i]);
        std::fprintf(stderr, "  idx=%d got=% .9e ref=% .9e abs=% .3e\n", i, (double)got[i], (double)ref[i], d);
    }
    std::fprintf(stderr, "[%s] max idx=%zu got=% .9e ref=% .9e abs=% .3e\n", tag, mxi, (double)got[mxi], (double)ref[mxi], mx);
    std::fprintf(stderr, "[%s] min idx=%zu got=% .9e ref=% .9e abs=% .3e\n", tag, mni, (double)got[mni], (double)ref[mni], mn);
    std::fprintf(stderr, "[%s] mean_abs=%.6e\n", tag, sum / (double)got.size());
}

int main(int argc, char **argv)
{
    int M = 1024, K = 1024;
    if (argc == 3)
    {
        M = std::atoi(argv[1]);
        K = std::atoi(argv[2]);
    }

    int deviceCount = 0;
    HIP_CALL(hipGetDeviceCount(&deviceCount));
    if (deviceCount < 2)
    {
        std::fprintf(stderr, "need at least 2 HIP devices\n");
        return 1;
    }

    int can01 = 0, can10 = 0;
    HIP_CALL(hipDeviceCanAccessPeer(&can01, 0, 1));
    HIP_CALL(hipDeviceCanAccessPeer(&can10, 1, 0));
    if (can01)
        enable_peer_access(0, 1);
    if (can10)
        enable_peer_access(1, 0);

    std::vector<bf16> hW0((size_t)M * K), hW1((size_t)M * K), hx0(K), hx1(K);
    for (int i = 0; i < M * K; ++i)
    {
        float v = std::sin(0.001f * (float)i) + 0.5f * std::cos(0.00077f * (float)i);
        hW0[i] = f2b(v);
        hW1[i] = f2b(v * 1.0001f);
    }
    for (int i = 0; i < K; ++i)
    {
        float v = std::sin(0.0137f * (float)i) + 0.25f;
        hx0[i] = f2b(v);
        hx1[i] = f2b(v * 0.9999f);
    }

    bf16 *dW0 = nullptr, *dx0 = nullptr, *dy0 = nullptr;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMalloc(&dW0, sizeof(bf16) * (size_t)M * K));
    HIP_CALL(hipMalloc(&dx0, sizeof(bf16) * K));
    HIP_CALL(hipMalloc(&dy0, sizeof(bf16) * M));
    h2d_bf16(0, dW0, hW0);
    h2d_bf16(0, dx0, hx0);

    bf16 *dW1 = nullptr, *dx1 = nullptr, *dy1 = nullptr;
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMalloc(&dW1, sizeof(bf16) * (size_t)M * K));
    HIP_CALL(hipMalloc(&dx1, sizeof(bf16) * K));
    HIP_CALL(hipMalloc(&dy1, sizeof(bf16) * M));
    h2d_bf16(1, dW1, hW1);
    h2d_bf16(1, dx1, hx1);

    HIP_CALL(hipSetDevice(0));
    {
        dim3 grid((M + 255) / 256), block(256);
        hipLaunchKernelGGL(gemv_bf16_f32acc, grid, block, 0, 0, dW0, dx0, dy0, M, K);
        HIP_CALL(hipGetLastError());
        HIP_CALL(hipDeviceSynchronize());
    }

    HIP_CALL(hipSetDevice(1));
    {
        dim3 grid((M + 255) / 256), block(256);
        hipLaunchKernelGGL(gemv_bf16_f32acc, grid, block, 0, 0, dW1, dx1, dy1, M, K);
        HIP_CALL(hipGetLastError());
        HIP_CALL(hipDeviceSynchronize());
    }

    bf16 *dx0_on_1 = nullptr;
    bf16 *dy01 = nullptr;
    HIP_CALL(hipSetDevice(1));
    HIP_CALL(hipMalloc(&dx0_on_1, sizeof(bf16) * K));
    HIP_CALL(hipMalloc(&dy01, sizeof(bf16) * M));
    if (can01)
        HIP_CALL(hipMemcpyPeer(dx0_on_1, 1, dx0, 0, sizeof(bf16) * K));
    else
    {
        std::vector<bf16> tmp;
        d2h_bf16(0, tmp, dx0, K);
        h2d_bf16(1, dx0_on_1, tmp);
    }
    {
        dim3 grid((M + 255) / 256), block(256);
        hipLaunchKernelGGL(gemv_bf16_f32acc, grid, block, 0, 0, dW1, dx0_on_1, dy01, M, K);
        HIP_CALL(hipGetLastError());
        HIP_CALL(hipDeviceSynchronize());
    }

    bf16 *dx1_on_0 = nullptr;
    bf16 *dy10 = nullptr;
    HIP_CALL(hipSetDevice(0));
    HIP_CALL(hipMalloc(&dx1_on_0, sizeof(bf16) * K));
    HIP_CALL(hipMalloc(&dy10, sizeof(bf16) * M));
    if (can10)
        HIP_CALL(hipMemcpyPeer(dx1_on_0, 0, dx1, 1, sizeof(bf16) * K));
    else
    {
        std::vector<bf16> tmp;
        d2h_bf16(1, tmp, dx1, K);
        h2d_bf16(0, dx1_on_0, tmp);
    }
    {
        dim3 grid((M + 255) / 256), block(256);
        hipLaunchKernelGGL(gemv_bf16_f32acc, grid, block, 0, 0, dW0, dx1_on_0, dy10, M, K);
        HIP_CALL(hipGetLastError());
        HIP_CALL(hipDeviceSynchronize());
    }

    std::vector<bf16> hy0_b, hy1_b, hy01_b, hy10_b;
    d2h_bf16(0, hy0_b, dy0, M);
    d2h_bf16(1, hy1_b, dy1, M);
    d2h_bf16(1, hy01_b, dy01, M);
    d2h_bf16(0, hy10_b, dy10, M);

    std::vector<float> hy0, hy1, hy01, hy10;
    to_float(hy0, hy0_b);
    to_float(hy1, hy1_b);
    to_float(hy01, hy01_b);
    to_float(hy10, hy10_b);

    std::vector<float> ref0, ref1, ref01, ref10;
    cpu_gemv_ref(ref0, hW0, hx0, M, K);
    cpu_gemv_ref(ref1, hW1, hx1, M, K);
    cpu_gemv_ref(ref01, hW1, hx0, M, K);
    cpu_gemv_ref(ref10, hW0, hx1, M, K);

    stats("dev0_local   (W0*x0)", hy0, ref0);
    stats("dev1_local   (W1*x1)", hy1, ref1);
    stats("dev1_peer_x0 (W1*x0)", hy01, ref01);
    stats("dev0_peer_x1 (W0*x1)", hy10, ref10);

    HIP_CALL(hipSetDevice(0));
    hipFree(dW0);
    hipFree(dx0);
    hipFree(dy0);
    hipFree(dx1_on_0);
    hipFree(dy10);
    HIP_CALL(hipSetDevice(1));
    hipFree(dW1);
    hipFree(dx1);
    hipFree(dy1);
    hipFree(dx0_on_1);
    hipFree(dy01);

    return 0;
}
