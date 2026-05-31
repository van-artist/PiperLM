#include "cann_device.hpp"

#include <acl/acl.h>

#include <stdexcept>
#include <string>

#include "../device.hpp"

namespace
{
void checkAcl(aclError status, const char *expr)
{
    if (status != ACL_SUCCESS)
    {
        throw std::runtime_error(std::string("CANN call failed: ") + expr +
                                 " error=" + std::to_string(static_cast<int>(status)));
    }
}

aclrtMemcpyKind toAclMemcpyKind(DeviceCopyKind kind)
{
    switch (kind)
    {
    case DeviceCopyKind::HostToDevice:
        return ACL_MEMCPY_HOST_TO_DEVICE;
    case DeviceCopyKind::DeviceToHost:
        return ACL_MEMCPY_DEVICE_TO_HOST;
    case DeviceCopyKind::DeviceToDevice:
        return ACL_MEMCPY_DEVICE_TO_DEVICE;
    }
    return ACL_MEMCPY_DEVICE_TO_DEVICE;
}

class CannDeviceRuntime : public IDeviceRuntime
{
public:
    ~CannDeviceRuntime() override
    {
        if (initialized_)
        {
            aclrtResetDevice(deviceId_);
            aclFinalize();
        }
    }

    void initialize()
    {
        if (initialized_)
        {
            return;
        }

        checkAcl(aclInit(nullptr), "aclInit");
        checkAcl(aclrtSetDevice(deviceId_), "aclrtSetDevice");
        initialized_ = true;
    }

    void malloc(void **ptr, size_t bytes) override
    {
        checkAcl(aclrtMalloc(ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }

    void free(void *ptr) override
    {
        checkAcl(aclrtFree(ptr), "aclrtFree");
    }

    void copy(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) override
    {
        checkAcl(aclrtMemcpy(dst, bytes, src, bytes, toAclMemcpyKind(kind)), "aclrtMemcpy");
    }

    void copyAsync(void *dst, const void *src, size_t bytes, DeviceCopyKind kind) override
    {
        copy(dst, src, bytes, kind);
    }

    void synchronize() override
    {
        checkAcl(aclrtSynchronizeDevice(), "aclrtSynchronizeDevice");
    }

    DeviceMemoryInfo memoryInfo() override
    {
        DeviceMemoryInfo info{};
        checkAcl(aclrtGetMemInfo(ACL_HBM_MEM, &info.freeBytes, &info.totalBytes), "aclrtGetMemInfo");
        return info;
    }

private:
    int deviceId_ = 0;
    bool initialized_ = false;
};

CannDeviceRuntime g_cannRuntime;
}

void registerCannDeviceRuntime()
{
    g_cannRuntime.initialize();
    Device::registerRuntime(&g_cannRuntime);
}
