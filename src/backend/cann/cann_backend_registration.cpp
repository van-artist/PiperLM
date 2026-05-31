#include "../backend_registry.hpp"

#include "../../device/cann/cann_device.hpp"
#include "cann_backend.hpp"

namespace
{
std::unique_ptr<Backend> createCannBackend()
{
    return std::unique_ptr<Backend>(new CannBackend());
}

struct CannBackendRegistrar
{
    CannBackendRegistrar()
    {
        BackendRegistry::registerBackend(
            BackendEntry{
                "cann",
                CANN,
                DEVICE_CANN,
                registerCannDeviceRuntime,
                createCannBackend});
    }
};

CannBackendRegistrar registrar;
}
