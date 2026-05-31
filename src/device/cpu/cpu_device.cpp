#include "cpu_device.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "../device.hpp"

namespace
{
class CpuDeviceRuntime : public IDeviceRuntime
{
public:
    void malloc(void **ptr, size_t bytes) override
    {
        *ptr = std::malloc(bytes);
        if (*ptr == nullptr && bytes > 0)
        {
            throw std::runtime_error("CPU memory allocation failed.");
        }
    }

    void free(void *ptr) override
    {
        std::free(ptr);
    }

    void copy(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) override
    {
        (void)kind;
        std::memcpy(dst, src, bytes);
    }

    void copyAsync(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) override
    {
        copy(dst, src, bytes, kind);
    }

    void synchronize() override
    {
    }

    DeviceMemoryInfo memoryInfo() override
    {
        return DeviceMemoryInfo{0, 0};
    }
};

CpuDeviceRuntime g_cpuRuntime;
}

void registerCpuDeviceRuntime()
{
    Device::registerRuntime(&g_cpuRuntime);
}
