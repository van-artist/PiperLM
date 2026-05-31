#ifndef GLOBAL_STATE_HPP
#define GLOBAL_STATE_HPP

#include <string>
#include <vector>

enum ModelType
{
    MODEL_LLAMA = 0
};

enum BackendType
{
    HIP = 0,
    CPU = 1,
    CANN = 2
};

enum DeviceType
{
    DEVICE_HIP = 0,
    DEVICE_CPU = 1,
    DEVICE_CANN = 2
};

class GlobalState
{
public:
    static GlobalState &instance();

    void reset();
    void setModelType(const std::string &modelTypeName);
    void setBackendType(const std::string &backendTypeName);

    std::string modelPath;
    std::string tokenizerPath;
    std::vector<std::string> prompts;

    ModelType modelType = MODEL_LLAMA;
    BackendType backendType = HIP;
    DeviceType deviceType = DEVICE_HIP;

private:
    GlobalState() = default;
};

#endif
