#include "mixtral.hpp"
#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

namespace
{
    std::vector<std::string> load_prompts(const std::string &path)
    {
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("open prompts file failed");
        std::vector<std::string> v;
        std::string s;
        while (std::getline(in, s))
            if (!s.empty())
                v.push_back(s);
        if (v.empty())
            throw std::runtime_error("no prompts");
        return v;
    }
}

int mixtral_latency(int argc, char **argv)
{
    if (argc < 5)
        return 1;

    const std::string model_path = argv[1];
    const int max_context_len = std::stoi(argv[2]);
    const int max_batch_size = std::stoi(argv[3]);
    const std::string prompts_file = argv[4];

    try
    {
        auto prompts = load_prompts(prompts_file);
        if (max_context_len <= 0 || max_batch_size <= 0)
            throw std::invalid_argument("context and batch must be positive");
        piperlm::MixtralForCausalLM engine(model_path, max_context_len, max_batch_size);

        if (!prompts.empty())
        {
            auto warm = engine.generate({prompts.front()}, 1);
            HIP_CALL(hipDeviceSynchronize());
        }

        double total_ms = 0.0;
        size_t total_sentences = 0;

        for (size_t i = 0; i < prompts.size(); i += max_batch_size)
        {
            size_t r = std::min(prompts.size() - i, static_cast<size_t>(max_batch_size));
            std::vector<std::string> chunk(prompts.begin() + i, prompts.begin() + i + r);
            auto t0 = std::chrono::steady_clock::now();
            auto outs = engine.generate(chunk, static_cast<int>(r));
            (void)outs;
            HIP_CALL(hipDeviceSynchronize());
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            total_ms += ms;
            total_sentences += r;
        }

        if (total_sentences == 0)
            return 1;

        double sec_per_sentence = (total_ms / 1000.0) / double(total_sentences);
        std::cout.setf(std::ios::fixed);
        std::cout.precision(10);
        std::cout << sec_per_sentence << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
