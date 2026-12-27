#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cublas_v2.h>
#include <stdexcept>

namespace piperlm::gpu { namespace reduction = cub; }
#include "../gpu/backend.hpp"

namespace {
using Handle = cublasHandle_t;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(status));
}
class CudaBackend final : public piperlm::gpu::GpuBackend {
    Handle handle;
public:
    CudaBackend() { check(cublasCreate(&handle)); }
    ~CudaBackend() override { cublasDestroy(handle); }
    Buffer allocate(size_t n) override {
        float *p;
        check(cudaMalloc(&p, n * sizeof(float)));
        return {p, [](float *ptr) { cudaFree(ptr); }};
    }
    void upload(float *dst, const float *src, size_t n) override {
        check(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    }
    void download(float *dst, const float *src, size_t n) override {
        check(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    void copy(float *dst, const float *src, size_t n) override {
        check(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice));
    }
    void matmul(float *out, float *x, float *w, int n, int d) override {
        const float alpha = 1.f, beta = 0.f;
        check(cublasSgemv(handle, CUBLAS_OP_T, n, d, &alpha, w, n, x, 1, &beta, out, 1));
    }
protected:
    void checkLaunch() override { check(cudaGetLastError()); }
};
} // namespace

std::unique_ptr<CBackend> createCudaBackend() {
    return std::make_unique<CudaBackend>();
}
