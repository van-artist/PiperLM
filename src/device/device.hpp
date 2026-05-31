#ifndef DEVICE_HPP
#define DEVICE_HPP

#include <cstddef>

enum class DeviceCopyKind
{
    HostToDevice,
    DeviceToHost,
    DeviceToDevice
};

struct DeviceMemoryInfo
{
    size_t freeBytes;
    size_t totalBytes;
};

class IDeviceRuntime
{
public:
    virtual ~IDeviceRuntime() = default;

    virtual void malloc(void **ptr, size_t bytes) = 0;
    virtual void free(void *ptr) = 0;
    virtual void copy(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) = 0;
    virtual void copyAsync(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) = 0;
    virtual void synchronize() = 0;
    virtual DeviceMemoryInfo memoryInfo() = 0;
};

namespace Device
{
    void registerRuntime(IDeviceRuntime *runtime);
    IDeviceRuntime &runtime();

    void malloc(void **ptr, size_t bytes);
    void free(void *ptr);
    void copy(void *dst, const void *src, size_t bytes, DeviceCopyKind kind);
    void copyAsync(void *dst, const void *src, size_t bytes, DeviceCopyKind kind);
    void synchronize();
    DeviceMemoryInfo memoryInfo();

    template <typename T>
    void malloc(T **ptr, size_t count)
    {
        Device::malloc(reinterpret_cast<void **>(ptr), count * sizeof(T));
    }
}

#endif
