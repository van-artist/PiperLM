#ifndef BACKEND_REGISTRY_HPP
#define BACKEND_REGISTRY_HPP

#include <memory>
#include <string>
#include <vector>

#include "../common/global_state.hpp"
#include "backend.hpp"

struct BackendEntry
{
    std::string name;
    BackendType backendType;
    DeviceType deviceType;
    void (*initializeDevice)();
    std::unique_ptr<Backend> (*createBackend)();
};

namespace BackendRegistry
{
void registerBackend(const BackendEntry &entry);
const BackendEntry &defaultBackend();
const BackendEntry &findByName(const std::string &name);
const BackendEntry &findByType(BackendType backendType);
std::vector<std::string> backendNames();
}

#endif
