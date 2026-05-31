#include "global_state.hpp"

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
    backendType = HIP;
    deviceType = DEVICE_HIP;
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
    if (backendTypeName == "hip")
    {
        backendType = HIP;
        deviceType = DEVICE_HIP;
        return;
    }

    throw std::runtime_error("Unsupported backend type: " + backendTypeName);
}
