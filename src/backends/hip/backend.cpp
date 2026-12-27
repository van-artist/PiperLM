#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <hipblas/hipblas.h>
#include <stdexcept>

namespace piperlm::gpu { namespace reduction = hipcub; }
#include "../gpu/backend.hpp"

namespace {
using Handle = hipblasHandle_t;
void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
void check(hipblasStatus_t status) {
    if (status != HIPBLAS_STATUS_SUCCESS) throw std::runtime_error("hipBLAS error " + std::to_string(status));
}
class HipBackend final : public piperlm::gpu::GpuBackend {
    Handle handle;
public:
    HipBackend() { check(hipblasCreate(&handle)); }
    ~HipBackend() override { hipblasDestroy(handle); }
    Buffer allocate(size_t n) override {
        float *p;
        check(hipMalloc(&p, n * sizeof(float)));
        return {p, [](float *ptr) { hipFree(ptr); }};
    }
    void upload(float *dst, const float *src, size_t n) override {
        check(hipMemcpy(dst, src, n * sizeof(float), hipMemcpyHostToDevice));
    }
    void download(float *dst, const float *src, size_t n) override {
        check(hipMemcpy(dst, src, n * sizeof(float), hipMemcpyDeviceToHost));
    }
    void copy(float *dst, const float *src, size_t n) override {
        check(hipMemcpy(dst, src, n * sizeof(float), hipMemcpyDeviceToDevice));
    }
    void matmul(float *out, float *x, float *w, int n, int d) override {
        const float alpha = 1.f, beta = 0.f;
        check(hipblasSgemv(handle, HIPBLAS_OP_T, n, d, &alpha, w, n, x, 1, &beta, out, 1));
    }
protected:
    void checkLaunch() override { check(hipGetLastError()); }
};
} // namespace

std::unique_ptr<CBackend> createHipBackend() {
    return std::make_unique<HipBackend>();
}
