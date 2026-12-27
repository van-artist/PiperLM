#include <hip/hip_runtime.h>
#include <utils/utils.hpp>
#include <iostream>
#include <vector>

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

int main()
{
    int deviceCount = 0;
    HIP_CALL(hipGetDeviceCount(&deviceCount));
    std::cout << "Device count = " << deviceCount << std::endl;

    if (deviceCount < 2)
    {
        std::cerr << "Need at least 2 GPUs for P2P test." << std::endl;
        return 0;
    }

    int canAccessPeer01 = 0, canAccessPeer10 = 0;
    HIP_CALL(hipDeviceCanAccessPeer(&canAccessPeer01, 0, 1));
    HIP_CALL(hipDeviceCanAccessPeer(&canAccessPeer10, 1, 0));

    std::cout << "GPU0 can access GPU1: " << canAccessPeer01 << std::endl;
    std::cout << "GPU1 can access GPU0: " << canAccessPeer10 << std::endl;

    if (!(canAccessPeer01 && canAccessPeer10))
    {
        std::cerr << "Peer access not supported between GPU0 and GPU1" << std::endl;
        return 0;
    }

    // Enable peer access
    enable_peer_access(0, 1);
    enable_peer_access(1, 0);

    // Allocate memory on each GPU
    size_t N = 1024 * 1024; // 1M elements
    size_t bytes = N * sizeof(int);

    HIP_CALL(hipSetDevice(0));
    int *d_A0;
    HIP_CALL(hipMalloc(&d_A0, bytes));

    HIP_CALL(hipSetDevice(1));
    int *d_B1;
    HIP_CALL(hipMalloc(&d_B1, bytes));

    // Init data on GPU0
    std::vector<int> h_data(N, 42);
    HIP_CALL(hipMemcpy(d_A0, h_data.data(), bytes, hipMemcpyHostToDevice));

    // Copy data GPU0 -> GPU1 using peer access
    HIP_CALL(hipMemcpyPeerAsync(d_B1, 1, d_A0, 0, bytes));

    // Sync to ensure copy done
    HIP_CALL(hipDeviceSynchronize());

    // Copy back from GPU1 to host for verification
    std::vector<int> h_out(N);
    HIP_CALL(hipMemcpy(h_out.data(), d_B1, bytes, hipMemcpyDeviceToHost));

    // Check result
    bool ok = true;
    for (size_t i = 0; i < N; i++)
    {
        if (h_out[i] != 42)
        {
            ok = false;
            std::cerr << "Mismatch at " << i << " : " << h_out[i] << std::endl;
            break;
        }
    }
    std::cout << "P2P copy " << (ok ? "SUCCESS" : "FAIL") << std::endl;

    HIP_CALL(hipFree(d_A0));
    HIP_CALL(hipFree(d_B1));
    return 0;
}
