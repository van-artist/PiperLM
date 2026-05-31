#include "device.hpp"

#include <cstdlib>
#include <iostream>

namespace
{
    IDeviceRuntime *g_runtime = nullptr;
}

namespace Device
{
    void registerRuntime(IDeviceRuntime *runtime)
    {
        g_runtime = runtime;
    }

    IDeviceRuntime &runtime()
    {
        if (g_runtime == nullptr)
        {
            std::cerr << "[ERROR:] Device runtime has not been initialized." << std::endl;
            std::exit(EXIT_FAILURE);
        }
        return *g_runtime;
    }

    void malloc(void **ptr, size_t bytes)
    {
        runtime().malloc(ptr, bytes);
    }

    void free(void *ptr)
    {
        if (ptr != nullptr)
        {
            runtime().free(ptr);
        }
    }

    void copy(void *dst, const void *src, size_t bytes, DeviceCopyKind kind)
    {
        runtime().copy(dst, src, bytes, kind);
    }

    void copyAsync(void *dst, const void *src, size_t bytes, DeviceCopyKind kind)
    {
        runtime().copyAsync(dst, src, bytes, kind);
    }

    void synchronize()
    {
        runtime().synchronize();
    }

    DeviceMemoryInfo memoryInfo()
    {
        return runtime().memoryInfo();
    }
}
