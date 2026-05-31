#include "hip_device.hpp"

#include <hip/hip_runtime.h>

#include "../../common/hip_check.hpp"
#include "../device.hpp"

namespace
{
    hipMemcpyKind toHipMemcpyKind(DeviceCopyKind kind)
    {
        switch (kind)
        {
        case DeviceCopyKind::HostToDevice:
            return hipMemcpyHostToDevice;
        case DeviceCopyKind::DeviceToHost:
            return hipMemcpyDeviceToHost;
        case DeviceCopyKind::DeviceToDevice:
            return hipMemcpyDeviceToDevice;
        }
        return hipMemcpyDefault;
    }

    class CHipDeviceRuntime : public IDeviceRuntime
    {
    public:
        void malloc(void **ptr, size_t bytes) override
        {
            HIP_CHECK(hipMalloc(ptr, bytes));
        }

        void free(void *ptr) override
        {
            HIP_CHECK(hipFree(ptr));
        }

        void copy(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) override
        {
            HIP_CHECK(hipMemcpy(dst, src, bytes, toHipMemcpyKind(kind)));
        }

        void copyAsync(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) override
        {
            HIP_CHECK(hipMemcpyAsync(dst, src, bytes, toHipMemcpyKind(kind), 0));
        }

        void synchronize() override
        {
            HIP_CHECK(hipDeviceSynchronize());
        }

        DeviceMemoryInfo memoryInfo() override
        {
            DeviceMemoryInfo info{};
            HIP_CHECK(hipMemGetInfo(&info.freeBytes, &info.totalBytes));
            return info;
        }
    };

    CHipDeviceRuntime g_hipRuntime;
}

void registerHipDeviceRuntime()
{
    Device::registerRuntime(&g_hipRuntime);
}
