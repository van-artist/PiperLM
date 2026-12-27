#include <piperlm/backend.hpp>
#include <stdexcept>

std::unique_ptr<CBackend> createCpuBackend();
std::unique_ptr<CBackend> createCudaBackend();
std::unique_ptr<CBackend> createHipBackend();

std::unique_ptr<CBackend> createBackend(const std::string &name) {
    if (name == "cpu") return createCpuBackend();
#ifdef PIPER_CUDA
    if (name == "cuda") return createCudaBackend();
#endif
#ifdef PIPER_HIP
    if (name == "hip" || name == "dcu") return createHipBackend();
#endif
    throw std::invalid_argument("Unknown or disabled backend: " + name);
}
