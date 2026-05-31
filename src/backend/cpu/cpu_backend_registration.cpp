#include "../backend_registry.hpp"

#include "../../device/cpu/cpu_device.hpp"
#include "cpu_backend.hpp"

namespace
{
std::unique_ptr<Backend> createCpuBackend()
{
    return std::unique_ptr<Backend>(new CpuBackend());
}

struct CpuBackendRegistrar
{
    CpuBackendRegistrar()
    {
        BackendRegistry::registerBackend(
            BackendEntry{
                "cpu",
                CPU,
                DEVICE_CPU,
                registerCpuDeviceRuntime,
                createCpuBackend});
    }
};

CpuBackendRegistrar registrar;
}
