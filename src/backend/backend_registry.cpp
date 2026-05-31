#include "backend_registry.hpp"

#include <stdexcept>
#include <vector>

namespace
{
std::vector<BackendEntry> &entries()
{
    static std::vector<BackendEntry> backendEntries;
    return backendEntries;
}
}

namespace BackendRegistry
{
void registerBackend(const BackendEntry &entry)
{
    entries().push_back(entry);
}

const BackendEntry &defaultBackend()
{
    if (entries().empty())
    {
        throw std::runtime_error("No backend has been registered.");
    }
    return entries().front();
}

const BackendEntry &findByName(const std::string &name)
{
    for (const BackendEntry &entry : entries())
    {
        if (entry.name == name)
        {
            return entry;
        }
    }
    throw std::runtime_error("Unsupported backend type: " + name);
}

const BackendEntry &findByType(BackendType backendType)
{
    for (const BackendEntry &entry : entries())
    {
        if (entry.backendType == backendType)
        {
            return entry;
        }
    }
    throw std::runtime_error("Requested backend is not registered in this build.");
}

std::vector<std::string> backendNames()
{
    std::vector<std::string> names;
    for (const BackendEntry &entry : entries())
    {
        names.push_back(entry.name);
    }
    return names;
}
}
