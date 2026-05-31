#include "../backend_registry.hpp"

#include "../../device/hip/hip_device.hpp"
#include "hip_backend.hpp"

namespace
{
std::unique_ptr<Backend> createHipBackend()
{
    return std::unique_ptr<Backend>(new HipBackend());
}

struct HipBackendRegistrar
{
    HipBackendRegistrar()
    {
        BackendRegistry::registerBackend(
            BackendEntry{
                "hip",
                HIP,
                DEVICE_HIP,
                registerHipDeviceRuntime,
                createHipBackend});
    }
};

HipBackendRegistrar registrar;
}
