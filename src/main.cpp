#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <memory>
#include <stdexcept>
#include "backend/hip/hip_backend.hpp"
#include "common/global_state.hpp"
#include "device/hip/hip_device.hpp"
#include "./infer/infer.hpp"

void initializeDevice(DeviceType deviceType)
{
    if (deviceType == DeviceType::DEVICE_HIP)
    {
        std::cout << "[INFO:] Registering HIP device runtime." << std::endl;
        registerHipDeviceRuntime();
        return;
    }

    std::cerr << "[ERROR:] Unsupported device type." << std::endl;
    exit(1);
}

std::unique_ptr<CBackend> initializeBackend(BackendType backendType)
{
    if (backendType == BackendType::HIP)
    {
        std::cout << "[INFO:] Initializing HIP backend." << std::endl;
        return std::unique_ptr<CBackend>(new CHipBackend());
    }

    std::cerr << "[ERROR:] Unsupported backend type." << std::endl;
    exit(1);
}

void parse(int argc, char *argv[], GlobalState &state)
{
    if (argc <= 1 || argv[1] == nullptr || std::string(argv[1]).empty() ||
        argc <= 2 || argv[2] == nullptr || std::string(argv[2]).empty())
    {
        std::cout << "Usage: muduo [model_path] [tokenizer_path] [prompt] [modelType] [backend]" << std::endl;
        exit(1);
    }
    state.modelPath = argv[1];
    state.tokenizerPath = argv[2];

    if (argc > 3 && argv[3] != nullptr && std::string(argv[3]) != "")
    {
        std::string prompt = argv[3];
        std::ifstream infile(prompt);
        if (infile.good())
        {
            std::string line;
            while (std::getline(infile, line))
            {
                if (!line.empty())
                    state.prompts.push_back(line);
            }
            infile.close();
            std::cout << "[MSG:] Loaded prompts from file: " << prompt << std::endl;
        }
        else
        {
            state.prompts.push_back(prompt);
            std::cout << "[MSG:] Using default prompt: " << prompt << std::endl;
        }
    }
    else
    {
        std::cout << "[MSG:] Using default prompt \"once upon a time,\"" << std::endl;
        state.prompts.push_back("once upon a time,");
    }

    if (argc > 4 && argv[4] != nullptr && std::string(argv[4]) != "")
    {
        state.setModelType(argv[4]);
    }

    if (argc > 5 && argv[5] != nullptr && std::string(argv[5]) != "")
    {
        state.setBackendType(argv[5]);
    }
}

std::vector<std::string> loadResponses(const std::string &filename)
{
    std::ifstream inFile(filename);
    std::vector<std::string> responses;
    if (!inFile.is_open())
    {
        std::cerr << "[ERROR:] Can't open file " << filename << std::endl;
        exit(1);
    }

    std::string line, current;
    while (std::getline(inFile, line))
    {
        if (line.empty())
        {
            if (!current.empty())
            {
                responses.push_back(current);
                current.clear();
            }
        }
        else
        {
            if (!current.empty())
                current += "\n";
            current += line;
        }
    }
    if (!current.empty())
    {
        responses.push_back(current);
    }
    return responses;
}

int main(int argc, char *argv[])
{
    GlobalState &state = GlobalState::instance();
    state.reset();
    parse(argc, argv, state);

    initializeDevice(state.deviceType);
    std::unique_ptr<CBackend> backend = initializeBackend(state.backendType);

    InferConfig inferConfig;
    inferConfig.modelPath = state.modelPath;
    inferConfig.tokenizerPath = state.tokenizerPath;
    inferConfig.modelType = state.modelType;

    CInfer infer;
    infer.build(inferConfig, *backend);
    int totalTokens = 0;
    long totalTimeMs = 0;

    std::vector<GenerateResult> results;
    std::vector<std::string> responses = loadResponses("data/responses.txt");

    for (size_t i = 0; i < state.prompts.size(); ++i)
    {
        GenerateResult result = infer.generate(state.prompts[i]);
        if (result.text != responses[i])
        {
            std::cerr << "[ERROR:] Result mismatch at sample " << i + 1 << "!" << std::endl;
        }
        else
        {
            std::cout << "Sample " << i + 1 << " (Result Validation PASS): " << result.generatedTokens
                      << " tokens in " << result.elapsedMs << " ms, throughput = "
                      << (result.generatedTokens / (result.elapsedMs / 1000.0)) << " tokens/s" << std::endl;
            std::cout << std::endl;
        }
        results.emplace_back(result);
        totalTokens += result.generatedTokens;
        totalTimeMs += result.elapsedMs;
    }

    if (totalTimeMs > 0)
    {
        double avgThroughput = totalTokens / (totalTimeMs / 1000.0);
        std::cout << "========== Summary ==========\n";
        std::cout << "Total Samples: " << state.prompts.size() << "\n";
        std::cout << "Total Tokens: " << totalTokens << "\n";
        std::cout << "Total Time: " << totalTimeMs << " ms\n";
        std::cout << "Average Throughput: " << avgThroughput << " tokens/s\n";
    }
}
