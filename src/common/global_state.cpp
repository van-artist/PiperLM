#include "global_state.hpp"

#include "../backend/backend_registry.hpp"

#include <stdexcept>

GlobalState &GlobalState::instance()
{
    static GlobalState state;
    return state;
}

void GlobalState::reset()
{
    modelPath.clear();
    tokenizerPath.clear();
    prompts.clear();
    modelType = MODEL_LLAMA;
    const BackendEntry &backend = BackendRegistry::defaultBackend();
    backendType = backend.backendType;
    deviceType = backend.deviceType;
}

void GlobalState::setModelType(const std::string &modelTypeName)
{
    if (modelTypeName == "llama")
    {
        modelType = MODEL_LLAMA;
        return;
    }

    throw std::runtime_error("Unsupported model type: " + modelTypeName);
}

void GlobalState::setBackendType(const std::string &backendTypeName)
{
    const BackendEntry &backend = BackendRegistry::findByName(backendTypeName);
    backendType = backend.backendType;
    deviceType = backend.deviceType;
}
