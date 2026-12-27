#include <cstdio>
#include <vector>
#include <thread>
#include <chrono>
#include <algorithm>
#include <hip/hip_runtime.h>
#include <utils.hpp>
#include <kernels/axpy_kernels.hpp>

static void init_vec(std::vector<bf16> &h, float seed)
{
    for (size_t i = 0; i < h.size(); ++i)
    {
        float v = seed + 0.001f * float(i % 1000);
        h[i] = __float2bfloat16(v);
    }
}

struct BatchWorkerCfg
{
    int dev;
    bf16 *x;
    bf16 *y;
    int n_total;
    int iters;
};

static void batch_worker(const BatchWorkerCfg &c)
{
    HIP_CALL(hipSetDevice(c.dev));
    for (int it = 0; it < c.iters; ++it)
        launch_axpy_bf16(c.y, c.x, 1.75f, c.n_total, nullptr);
    HIP_CALL(hipDeviceSynchronize());
}

int main(int argc, char **argv)
{
    const int N_vec = 4096;
    const int iters = (argc > 1) ? std::atoi(argv[1]) : 200000;
    const int max_lanes = 8;

    int devs = 0;
    HIP_CALL(hipGetDeviceCount(&devs));
    if (devs < 2)
    {
        std::fprintf(stderr, "need >= 2 devices\n");
        return 1;
    }

    HIP_CALL(hipSetDevice(0));
    bf16 *x_single = nullptr, *y_single = nullptr;
    HIP_CALL(hipMalloc(&x_single, N_vec * sizeof(bf16)));
    HIP_CALL(hipMalloc(&y_single, N_vec * sizeof(bf16)));
    {
        std::vector<bf16> hx(N_vec), hy(N_vec);
        init_vec(hx, 0.3f);
        init_vec(hy, -0.2f);
        HIP_CALL(hipMemcpy(x_single, hx.data(), N_vec * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(y_single, hy.data(), N_vec * sizeof(bf16), hipMemcpyHostToDevice));
    }

    HIP_CALL(hipSetDevice(0));
    bf16 *x_single_batch = nullptr, *y_single_batch = nullptr;
    HIP_CALL(hipMalloc(&x_single_batch, N_vec * max_lanes * sizeof(bf16)));
    HIP_CALL(hipMalloc(&y_single_batch, N_vec * max_lanes * sizeof(bf16)));
    {
        std::vector<bf16> hx(N_vec * max_lanes), hy(N_vec * max_lanes);
        init_vec(hx, 0.3f);
        init_vec(hy, -0.2f);
        HIP_CALL(hipMemcpy(x_single_batch, hx.data(), hx.size() * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(y_single_batch, hy.data(), hy.size() * sizeof(bf16), hipMemcpyHostToDevice));
    }

    HIP_CALL(hipSetDevice(0));
    bf16 *x0_half_batch = nullptr, *y0_half_batch = nullptr;
    HIP_CALL(hipMalloc(&x0_half_batch, (N_vec / 2) * max_lanes * sizeof(bf16)));
    HIP_CALL(hipMalloc(&y0_half_batch, (N_vec / 2) * max_lanes * sizeof(bf16)));
    {
        std::vector<bf16> hx((N_vec / 2) * max_lanes), hy((N_vec / 2) * max_lanes);
        init_vec(hx, 0.3f);
        init_vec(hy, -0.2f);
        HIP_CALL(hipMemcpy(x0_half_batch, hx.data(), hx.size() * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(y0_half_batch, hy.data(), hy.size() * sizeof(bf16), hipMemcpyHostToDevice));
    }

    HIP_CALL(hipSetDevice(1));
    bf16 *x1_half_batch = nullptr, *y1_half_batch = nullptr;
    HIP_CALL(hipMalloc(&x1_half_batch, (N_vec / 2) * max_lanes * sizeof(bf16)));
    HIP_CALL(hipMalloc(&y1_half_batch, (N_vec / 2) * max_lanes * sizeof(bf16)));
    {
        std::vector<bf16> hx((N_vec / 2) * max_lanes), hy((N_vec / 2) * max_lanes);
        init_vec(hx, 0.3f);
        init_vec(hy, -0.2f);
        HIP_CALL(hipMemcpy(x1_half_batch, hx.data(), hx.size() * sizeof(bf16), hipMemcpyHostToDevice));
        HIP_CALL(hipMemcpy(y1_half_batch, hy.data(), hy.size() * sizeof(bf16), hipMemcpyHostToDevice));
    }

    HIP_CALL(hipSetDevice(0));
    launch_axpy_bf16(y_single, x_single, 1.75f, N_vec, nullptr);
    HIP_CALL(hipDeviceSynchronize());

    HIP_CALL(hipSetDevice(0));
    launch_axpy_bf16(y0_half_batch, x0_half_batch, 1.75f, (N_vec / 2) * max_lanes, nullptr);
    HIP_CALL(hipDeviceSynchronize());
    HIP_CALL(hipSetDevice(1));
    launch_axpy_bf16(y1_half_batch, x1_half_batch, 1.75f, (N_vec / 2) * max_lanes, nullptr);
    HIP_CALL(hipDeviceSynchronize());

    std::printf("iters=%d N_vec=%d\n", iters, N_vec);
    std::printf("lanes | single_call(us/it) | single_batch_concat(us/it) | dual_call_2th(us/it) | dual_batch_concat_2th(us/it) | speedup_batch\n");

    for (int lanes = 1; lanes <= max_lanes; ++lanes)
    {
        HIP_CALL(hipSetDevice(0));
        auto t0_sc = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it)
            launch_axpy_bf16(y_single, x_single, 1.75f, N_vec, nullptr);
        HIP_CALL(hipDeviceSynchronize());
        auto t1_sc = std::chrono::high_resolution_clock::now();
        double single_call_us = std::chrono::duration<double, std::micro>(t1_sc - t0_sc).count() / iters;

        int n_single_batch = N_vec * lanes;
        HIP_CALL(hipSetDevice(0));
        auto t0_sb = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it)
            launch_axpy_bf16(y_single_batch, x_single_batch, 1.75f, n_single_batch, nullptr);
        HIP_CALL(hipDeviceSynchronize());
        auto t1_sb = std::chrono::high_resolution_clock::now();
        double single_batch_us = std::chrono::duration<double, std::micro>(t1_sb - t0_sb).count() / iters;

        int n_half_batch = (N_vec / 2) * lanes;

        auto t0_dc = std::chrono::high_resolution_clock::now();
        std::thread th0([&]
                        {
            HIP_CALL(hipSetDevice(0));
            for(int it=0; it<iters; ++it)
                launch_axpy_bf16(y0_half_batch, x0_half_batch, 1.75f, N_vec/2, nullptr);
            HIP_CALL(hipDeviceSynchronize()); });
        std::thread th1([&]
                        {
            HIP_CALL(hipSetDevice(1));
            for(int it=0; it<iters; ++it)
                launch_axpy_bf16(y1_half_batch, x1_half_batch, 1.75f, N_vec/2, nullptr);
            HIP_CALL(hipDeviceSynchronize()); });
        th0.join();
        th1.join();
        auto t1_dc = std::chrono::high_resolution_clock::now();
        double dual_call_us = std::chrono::duration<double, std::micro>(t1_dc - t0_dc).count() / iters;

        auto t0_db = std::chrono::high_resolution_clock::now();
        std::thread tb0([&]
                        { batch_worker(BatchWorkerCfg{0, x0_half_batch, y0_half_batch, n_half_batch, iters}); });
        std::thread tb1([&]
                        { batch_worker(BatchWorkerCfg{1, x1_half_batch, y1_half_batch, n_half_batch, iters}); });
        tb0.join();
        tb1.join();
        auto t1_db = std::chrono::high_resolution_clock::now();
        double dual_batch_us = std::chrono::duration<double, std::micro>(t1_db - t0_db).count() / iters;

        double sp_b = (dual_batch_us > 0) ? (single_batch_us / dual_batch_us) : 0.0;

        std::printf("%5d | %17.3f | %23.3f | %19.3f | %26.3f | %11.3fx\n",
                    lanes, single_call_us, single_batch_us, dual_call_us, dual_batch_us, sp_b);
    }

    HIP_CALL(hipSetDevice(0));
    hipFree(x_single);
    hipFree(y_single);
    hipFree(x_single_batch);
    hipFree(y_single_batch);
    hipFree(x0_half_batch);
    hipFree(y0_half_batch);
    HIP_CALL(hipSetDevice(1));
    hipFree(x1_half_batch);
    hipFree(y1_half_batch);
    return 0;
}