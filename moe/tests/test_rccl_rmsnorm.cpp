#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <rccl/rccl.h>
#include <utils/utils.hpp>

#define CHECK_HIP(cmd)                                                                   \
    do                                                                                   \
    {                                                                                    \
        hipError_t e = (cmd);                                                            \
        if (e != hipSuccess)                                                             \
        {                                                                                \
            fprintf(stderr, "HIP %s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)
#define CHECK_HBLAS(cmd)                                                       \
    do                                                                         \
    {                                                                          \
        hipblasStatus_t s = (cmd);                                             \
        if (s != HIPBLAS_STATUS_SUCCESS)                                       \
        {                                                                      \
            fprintf(stderr, "hipBLAS %s:%d %d\n", __FILE__, __LINE__, (int)s); \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)
#define CHECK_RCCL(cmd)                                                                    \
    do                                                                                     \
    {                                                                                      \
        ncclResult_t r = (cmd);                                                            \
        if (r != ncclSuccess)                                                              \
        {                                                                                  \
            fprintf(stderr, "RCCL %s:%d %s\n", __FILE__, __LINE__, ncclGetErrorString(r)); \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

__device__ __forceinline__ float bf2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2bf(float x) { return __float2bfloat16(x); }

__global__ void init_vec(bf16 *x, int n, float base)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += blockDim.x * gridDim.x)
    {
        float v = base + 0.001f * (i & 1023);
        x[i] = f2bf(v);
    }
}
__global__ void init_mat_colmajor(bf16 *w, int k, int n, float s)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    for (; j < n; j += blockDim.x * gridDim.x)
    {
        for (int i = 0; i < k; ++i)
        {
            unsigned u = (unsigned)(i * 1315423911u ^ j * 2654435761u);
            float v = s * (float((u & 1023)) - 512.0f) / 512.0f;
            w[(size_t)j * k + i] = f2bf(v);
        }
    }
}
__global__ void sumsq_1row(const bf16 *x, int n, float *out)
{
    __shared__ float tmp[256];
    int t = threadIdx.x;
    float acc = 0.f;
    for (int i = t; i < n; i += blockDim.x)
    {
        float v = bf2f(x[i]);
        acc += v * v;
    }
    tmp[t] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (t < s)
            tmp[t] += tmp[t + s];
        __syncthreads();
    }
    if (t == 0)
        *out = tmp[0];
}
__global__ void inv_from_sum(const float *sum, int D, float eps, float *out)
{
    if (threadIdx.x == 0)
        *out = rsqrtf((*sum) / (float)D + eps);
}

int main(int argc, char **argv)
{
    int D = (argc > 1) ? std::atoi(argv[1]) : 4096;
    int H = (argc > 2) ? std::atoi(argv[2]) : 4096;
    int iters = (argc > 3) ? std::atoi(argv[3]) : 200;
    int warmup = (argc > 4) ? std::atoi(argv[4]) : 50;
    float eps = 1e-5f;

    int ndev = 0;
    CHECK_HIP(hipGetDeviceCount(&ndev));
    if (ndev < 2)
    {
        fprintf(stderr, "need >=2 gpus\n");
        return 1;
    }
    int d0 = 0, d1 = 1;
    int k_shard = D / 2, n_shard = H / 2;

    hipStream_t s0c, s0p, s1c, s1p;
    CHECK_HIP(hipSetDevice(d0));
    CHECK_HIP(hipStreamCreate(&s0c));
    CHECK_HIP(hipStreamCreate(&s0p));
    CHECK_HIP(hipSetDevice(d1));
    CHECK_HIP(hipStreamCreate(&s1c));
    CHECK_HIP(hipStreamCreate(&s1p));

    hipblasHandle_t h0, h1;
    CHECK_HIP(hipSetDevice(d0));
    CHECK_HBLAS(hipblasCreate(&h0));
    CHECK_HBLAS(hipblasSetStream(h0, s0c));
    CHECK_HBLAS(hipblasSetPointerMode(h0, HIPBLAS_POINTER_MODE_DEVICE));
    CHECK_HIP(hipSetDevice(d1));
    CHECK_HBLAS(hipblasCreate(&h1));
    CHECK_HBLAS(hipblasSetStream(h1, s1c));
    CHECK_HBLAS(hipblasSetPointerMode(h1, HIPBLAS_POINTER_MODE_DEVICE));

    int can = 0;
    CHECK_HIP(hipDeviceCanAccessPeer(&can, d0, d1));
    if (can)
    {
        CHECK_HIP(hipSetDevice(d0));
        hipDeviceEnablePeerAccess(d1, 0);
        CHECK_HIP(hipSetDevice(d1));
        hipDeviceEnablePeerAccess(d0, 0);
    }

    bf16 *x0, *x1, *Wq0, *Wk0, *Wv0, *yq0, *yk0, *yv0;
    bf16 *Wq1, *Wk1, *Wv1, *yq1, *yk1, *yv1;
    float *sum0, *sum1, *inv0, *inv1, *alpha0, *alpha1, *beta0, *beta1;
    CHECK_HIP(hipSetDevice(d0));
    CHECK_HIP(hipMalloc(&x0, (size_t)k_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wq0, (size_t)k_shard * n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wk0, (size_t)k_shard * n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wv0, (size_t)k_shard * n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yq0, (size_t)n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yk0, (size_t)n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yv0, (size_t)n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&sum0, sizeof(float)));
    CHECK_HIP(hipMalloc(&inv0, sizeof(float)));
    CHECK_HIP(hipMalloc(&alpha0, sizeof(float)));
    CHECK_HIP(hipMalloc(&beta0, sizeof(float)));

    CHECK_HIP(hipSetDevice(d1));
    CHECK_HIP(hipMalloc(&x1, (size_t)k_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wq1, (size_t)k_shard * n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wk1, (size_t)k_shard * n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wv1, (size_t)k_shard * n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yq1, (size_t)n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yk1, (size_t)n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yv1, (size_t)n_shard * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&sum1, sizeof(float)));
    CHECK_HIP(hipMalloc(&inv1, sizeof(float)));
    CHECK_HIP(hipMalloc(&alpha1, sizeof(float)));
    CHECK_HIP(hipMalloc(&beta1, sizeof(float)));

    bf16 *x_full, *Wq_full, *Wk_full, *Wv_full, *yq_full, *yk_full, *yv_full;
    CHECK_HIP(hipSetDevice(d0));
    CHECK_HIP(hipMalloc(&x_full, (size_t)D * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wq_full, (size_t)D * H * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wk_full, (size_t)D * H * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&Wv_full, (size_t)D * H * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yq_full, (size_t)H * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yk_full, (size_t)H * sizeof(bf16)));
    CHECK_HIP(hipMalloc(&yv_full, (size_t)H * sizeof(bf16)));

    CHECK_HIP(hipSetDevice(d0));
    init_vec<<<(k_shard + 255) / 256, 256, 0, s0c>>>(x0, k_shard, 1.0f);
    init_mat_colmajor<<<(n_shard + 127) / 128, 128, 0, s0c>>>(Wq0, k_shard, n_shard, 0.01f);
    init_mat_colmajor<<<(n_shard + 127) / 128, 128, 0, s0c>>>(Wk0, k_shard, n_shard, 0.01f);
    init_mat_colmajor<<<(n_shard + 127) / 128, 128, 0, s0c>>>(Wv0, k_shard, n_shard, 0.01f);

    CHECK_HIP(hipSetDevice(d1));
    init_vec<<<(k_shard + 255) / 256, 256, 0, s1c>>>(x1, k_shard, 2.0f);
    init_mat_colmajor<<<(n_shard + 127) / 128, 128, 0, s1c>>>(Wq1, k_shard, n_shard, 0.01f);
    init_mat_colmajor<<<(n_shard + 127) / 128, 128, 0, s1c>>>(Wk1, k_shard, n_shard, 0.01f);
    init_mat_colmajor<<<(n_shard + 127) / 128, 128, 0, s1c>>>(Wv1, k_shard, n_shard, 0.01f);

    CHECK_HIP(hipSetDevice(d0));
    init_mat_colmajor<<<(H + 127) / 128, 128, 0, s0c>>>(Wq_full, D, H, 0.01f);
    init_mat_colmajor<<<(H + 127) / 128, 128, 0, s0c>>>(Wk_full, D, H, 0.01f);
    init_mat_colmajor<<<(H + 127) / 128, 128, 0, s0c>>>(Wv_full, D, H, 0.01f);

    ncclComm_t comms[2];
    int devs[2] = {d0, d1};
    CHECK_RCCL(ncclCommInitAll(comms, 2, devs));
    CHECK_HIP(hipSetDevice(d0));
    CHECK_HIP(hipStreamSynchronize(s0c));
    CHECK_HIP(hipSetDevice(d1));
    CHECK_HIP(hipStreamSynchronize(s1c));

    for (int w = 0; w < warmup; ++w)
    {
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyAsync(x_full, x0, (size_t)k_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c);
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyPeerAsync(x_full + k_shard, d0, x1, d1, (size_t)k_shard * sizeof(bf16), s0p);
        CHECK_HIP(hipSetDevice(d0));
        sumsq_1row<<<1, 256, 0, s0c>>>(x_full, D, sum0);
        CHECK_HIP(hipSetDevice(d0));
        inv_from_sum<<<1, 1, 0, s0c>>>(sum0, D, eps, inv0);
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyAsync(alpha0, inv0, sizeof(float), hipMemcpyDeviceToDevice, s0c);
        CHECK_HIP(hipSetDevice(d0));
        hipMemsetAsync(beta0, 0, sizeof(float), s0c);
        CHECK_HIP(hipSetDevice(d0));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, H, D, alpha0, x_full, HIPBLAS_R_16B, 1, Wq_full, HIPBLAS_R_16B, D, beta0, yq_full, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, H, D, alpha0, x_full, HIPBLAS_R_16B, 1, Wk_full, HIPBLAS_R_16B, D, beta0, yk_full, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, H, D, alpha0, x_full, HIPBLAS_R_16B, 1, Wv_full, HIPBLAS_R_16B, D, beta0, yv_full, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HIP(hipSetDevice(d0));
        CHECK_HIP(hipMemcpyAsync(yq0, yq_full, (size_t)n_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c));
        CHECK_HIP(hipMemcpyAsync(yk0, yk_full, (size_t)n_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c));
        CHECK_HIP(hipMemcpyAsync(yv0, yv_full, (size_t)n_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c));
        CHECK_HIP(hipMemcpyPeerAsync(yq1, d1, yq_full + n_shard, d0, (size_t)n_shard * sizeof(bf16), s0p));
        CHECK_HIP(hipMemcpyPeerAsync(yk1, d1, yk_full + n_shard, d0, (size_t)n_shard * sizeof(bf16), s0p));
        CHECK_HIP(hipMemcpyPeerAsync(yv1, d1, yv_full + n_shard, d0, (size_t)n_shard * sizeof(bf16), s0p));
    }
    hipEvent_t s_beg, s_end;
    CHECK_HIP(hipSetDevice(d0));
    hipEventCreate(&s_beg);
    hipEventCreate(&s_end);
    CHECK_HIP(hipSetDevice(d0));
    hipEventRecord(s_beg, s0c);
    for (int it = 0; it < iters; ++it)
    {
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyAsync(x_full, x0, (size_t)k_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c);
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyPeerAsync(x_full + k_shard, d0, x1, d1, (size_t)k_shard * sizeof(bf16), s0p);
        CHECK_HIP(hipSetDevice(d0));
        sumsq_1row<<<1, 256, 0, s0c>>>(x_full, D, sum0);
        CHECK_HIP(hipSetDevice(d0));
        inv_from_sum<<<1, 1, 0, s0c>>>(sum0, D, eps, inv0);
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyAsync(alpha0, inv0, sizeof(float), hipMemcpyDeviceToDevice, s0c);
        CHECK_HIP(hipSetDevice(d0));
        hipMemsetAsync(beta0, 0, sizeof(float), s0c);
        CHECK_HIP(hipSetDevice(d0));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, H, D, alpha0, x_full, HIPBLAS_R_16B, 1, Wq_full, HIPBLAS_R_16B, D, beta0, yq_full, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, H, D, alpha0, x_full, HIPBLAS_R_16B, 1, Wk_full, HIPBLAS_R_16B, D, beta0, yk_full, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, H, D, alpha0, x_full, HIPBLAS_R_16B, 1, Wv_full, HIPBLAS_R_16B, D, beta0, yv_full, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HIP(hipSetDevice(d0));
        CHECK_HIP(hipMemcpyAsync(yq0, yq_full, (size_t)n_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c));
        CHECK_HIP(hipMemcpyAsync(yk0, yk_full, (size_t)n_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c));
        CHECK_HIP(hipMemcpyAsync(yv0, yv_full, (size_t)n_shard * sizeof(bf16), hipMemcpyDeviceToDevice, s0c));
        CHECK_HIP(hipMemcpyPeerAsync(yq1, d1, yq_full + n_shard, d0, (size_t)n_shard * sizeof(bf16), s0p));
        CHECK_HIP(hipMemcpyPeerAsync(yk1, d1, yk_full + n_shard, d0, (size_t)n_shard * sizeof(bf16), s0p));
        CHECK_HIP(hipMemcpyPeerAsync(yv1, d1, yv_full + n_shard, d0, (size_t)n_shard * sizeof(bf16), s0p));
    }
    CHECK_HIP(hipSetDevice(d0));
    hipEventRecord(s_end, s0c);
    hipEventSynchronize(s_end);
    float ms_single = 0.f;
    CHECK_HIP(hipEventElapsedTime(&ms_single, s_beg, s_end));

    for (int w = 0; w < warmup; ++w)
    {
        CHECK_HIP(hipSetDevice(d0));
        sumsq_1row<<<1, 256, 0, s0c>>>(x0, k_shard, sum0);
        CHECK_HIP(hipSetDevice(d1));
        sumsq_1row<<<1, 256, 0, s1c>>>(x1, k_shard, sum1);
        CHECK_RCCL(ncclGroupStart());
        CHECK_RCCL(ncclAllReduce(sum0, sum0, 1, ncclFloat32, ncclSum, comms[0], s0p));
        CHECK_RCCL(ncclAllReduce(sum1, sum1, 1, ncclFloat32, ncclSum, comms[1], s1p));
        CHECK_RCCL(ncclGroupEnd());
        hipEvent_t e0, e1;
        CHECK_HIP(hipSetDevice(d0));
        hipEventCreate(&e0);
        hipEventRecord(e0, s0p);
        CHECK_HIP(hipStreamWaitEvent(s0c, e0, 0));
        CHECK_HIP(hipSetDevice(d1));
        hipEventCreate(&e1);
        hipEventRecord(e1, s1p);
        CHECK_HIP(hipStreamWaitEvent(s1c, e1, 0));
        CHECK_HIP(hipSetDevice(d0));
        inv_from_sum<<<1, 1, 0, s0c>>>(sum0, D, eps, inv0);
        CHECK_HIP(hipSetDevice(d1));
        inv_from_sum<<<1, 1, 0, s1c>>>(sum1, D, eps, inv1);
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyAsync(alpha0, inv0, sizeof(float), hipMemcpyDeviceToDevice, s0c);
        CHECK_HIP(hipMemsetAsync(beta0, 0, sizeof(float), s0c));
        CHECK_HIP(hipSetDevice(d1));
        hipMemcpyAsync(alpha1, inv1, sizeof(float), hipMemcpyDeviceToDevice, s1c);
        CHECK_HIP(hipMemsetAsync(beta1, 0, sizeof(float), s1c));
        CHECK_HIP(hipSetDevice(d0));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha0, x0, HIPBLAS_R_16B, 1, Wq0, HIPBLAS_R_16B, k_shard, beta0, yq0, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha0, x0, HIPBLAS_R_16B, 1, Wk0, HIPBLAS_R_16B, k_shard, beta0, yk0, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha0, x0, HIPBLAS_R_16B, 1, Wv0, HIPBLAS_R_16B, k_shard, beta0, yv0, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HIP(hipSetDevice(d1));
        CHECK_HBLAS(hipblasGemmEx(h1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha1, x1, HIPBLAS_R_16B, 1, Wq1, HIPBLAS_R_16B, k_shard, beta1, yq1, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha1, x1, HIPBLAS_R_16B, 1, Wk1, HIPBLAS_R_16B, k_shard, beta1, yk1, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha1, x1, HIPBLAS_R_16B, 1, Wv1, HIPBLAS_R_16B, k_shard, beta1, yv1, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
    hipEvent_t t0b, t0e, t1b, t1e;
    CHECK_HIP(hipSetDevice(d0));
    hipEventCreate(&t0b);
    hipEventCreate(&t0e);
    hipEventRecord(t0b, s0c);
    CHECK_HIP(hipSetDevice(d1));
    hipEventCreate(&t1b);
    hipEventCreate(&t1e);
    hipEventRecord(t1b, s1c);

    for (int it = 0; it < iters; ++it)
    {
        CHECK_HIP(hipSetDevice(d0));
        sumsq_1row<<<1, 256, 0, s0c>>>(x0, k_shard, sum0);
        CHECK_HIP(hipSetDevice(d1));
        sumsq_1row<<<1, 256, 0, s1c>>>(x1, k_shard, sum1);
        CHECK_RCCL(ncclGroupStart());
        CHECK_RCCL(ncclAllReduce(sum0, sum0, 1, ncclFloat32, ncclSum, comms[0], s0p));
        CHECK_RCCL(ncclAllReduce(sum1, sum1, 1, ncclFloat32, ncclSum, comms[1], s1p));
        CHECK_RCCL(ncclGroupEnd());
        hipEvent_t e0, e1;
        CHECK_HIP(hipSetDevice(d0));
        hipEventCreate(&e0);
        hipEventRecord(e0, s0p);
        CHECK_HIP(hipStreamWaitEvent(s0c, e0, 0));
        CHECK_HIP(hipSetDevice(d1));
        hipEventCreate(&e1);
        hipEventRecord(e1, s1p);
        CHECK_HIP(hipStreamWaitEvent(s1c, e1, 0));
        CHECK_HIP(hipSetDevice(d0));
        inv_from_sum<<<1, 1, 0, s0c>>>(sum0, D, eps, inv0);
        CHECK_HIP(hipSetDevice(d1));
        inv_from_sum<<<1, 1, 0, s1c>>>(sum1, D, eps, inv1);
        CHECK_HIP(hipSetDevice(d0));
        hipMemcpyAsync(alpha0, inv0, sizeof(float), hipMemcpyDeviceToDevice, s0c);
        CHECK_HIP(hipMemsetAsync(beta0, 0, sizeof(float), s0c));
        CHECK_HIP(hipSetDevice(d1));
        hipMemcpyAsync(alpha1, inv1, sizeof(float), hipMemcpyDeviceToDevice, s1c);
        CHECK_HIP(hipMemsetAsync(beta1, 0, sizeof(float), s1c));
        CHECK_HIP(hipSetDevice(d0));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha0, x0, HIPBLAS_R_16B, 1, Wq0, HIPBLAS_R_16B, k_shard, beta0, yq0, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha0, x0, HIPBLAS_R_16B, 1, Wk0, HIPBLAS_R_16B, k_shard, beta0, yk0, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h0, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha0, x0, HIPBLAS_R_16B, 1, Wv0, HIPBLAS_R_16B, k_shard, beta0, yv0, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HIP(hipSetDevice(d1));
        CHECK_HBLAS(hipblasGemmEx(h1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha1, x1, HIPBLAS_R_16B, 1, Wq1, HIPBLAS_R_16B, k_shard, beta1, yq1, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha1, x1, HIPBLAS_R_16B, 1, Wk1, HIPBLAS_R_16B, k_shard, beta1, yk1, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
        CHECK_HBLAS(hipblasGemmEx(h1, HIPBLAS_OP_N, HIPBLAS_OP_N, 1, n_shard, k_shard, alpha1, x1, HIPBLAS_R_16B, 1, Wv1, HIPBLAS_R_16B, k_shard, beta1, yv1, HIPBLAS_R_16B, 1, HIPBLAS_R_32F, HIPBLAS_GEMM_DEFAULT));
    }
    CHECK_HIP(hipSetDevice(d0));
    hipEventRecord(t0e, s0c);
    hipEventSynchronize(t0e);
    CHECK_HIP(hipSetDevice(d1));
    hipEventRecord(t1e, s1c);
    hipEventSynchronize(t1e);
    float ms_tp0 = 0, ms_tp1 = 0;
    CHECK_HIP(hipSetDevice(d0));
    hipEventElapsedTime(&ms_tp0, t0b, t0e);
    CHECK_HIP(hipSetDevice(d1));
    hipEventElapsedTime(&ms_tp1, t1b, t1e);
    float ms_tp2 = (ms_tp0 > ms_tp1) ? ms_tp0 : ms_tp1;

    printf("M=1 D=%d H=%d iters=%d warmup=%d\n", D, H, iters, warmup);
    printf("Single-GPU(gather->GEMM(alpha=s)->scatter): %.3f ms total, %.3f us/iter\n", ms_single, 1000.0 * ms_single / iters);
    printf("TP-2(col-split, AllReduce 1f, alpha=s):     %.3f ms total, %.3f us/iter\n", ms_tp2, 1000.0 * ms_tp2 / iters);
    printf("Speedup x%.3f\n", ms_single > 0 ? (ms_single / ms_tp2) : 0.0);

    CHECK_HIP(hipSetDevice(d0));
    hipblasDestroy(h0);
    hipStreamDestroy(s0c);
    hipStreamDestroy(s0p);
    hipFree(x0);
    hipFree(Wq0);
    hipFree(Wk0);
    hipFree(Wv0);
    hipFree(yq0);
    hipFree(yk0);
    hipFree(yv0);
    hipFree(sum0);
    hipFree(inv0);
    hipFree(alpha0);
    hipFree(beta0);
    hipFree(x_full);
    hipFree(Wq_full);
    hipFree(Wk_full);
    hipFree(Wv_full);
    hipFree(yq_full);
    hipFree(yk_full);
    hipFree(yv_full);

    CHECK_HIP(hipSetDevice(d1));
    hipblasDestroy(h1);
    hipStreamDestroy(s1c);
    hipStreamDestroy(s1p);
    hipFree(x1);
    hipFree(Wq1);
    hipFree(Wk1);
    hipFree(Wv1);
    hipFree(yq1);
    hipFree(yk1);
    hipFree(yv1);
    hipFree(sum1);
    hipFree(inv1);
    hipFree(alpha1);
    hipFree(beta1);

    ncclCommDestroy(comms[0]);
    ncclCommDestroy(comms[1]);
    return 0;
}