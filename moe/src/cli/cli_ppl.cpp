#include <engine/Engine.hpp>
#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

namespace
{
    std::vector<std::string> load_sequences(const std::string &path)
    {
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("open dataset file failed");
        std::vector<std::string> v;
        std::string s;
        while (std::getline(in, s))
            if (!s.empty())
                v.push_back(s);
        if (v.empty())
            throw std::runtime_error("no sequences");
        return v;
    }
}

int main(int argc, char **argv)
{
    if (argc < 4)
        return 1;

    const std::string model_path = argv[1];
    const int max_context_len = std::stoi(argv[2]);
    const int max_batch_size = 8;
    const std::string dataset_file = argv[3];

    try
    {
        Engine engine(model_path, max_context_len, max_batch_size);
        auto seqs = load_sequences(dataset_file);

        auto res = engine.compute_ppl(seqs, max_batch_size);
        const double mean_nll = res.first / double(std::max<uint64_t>(1, res.second));
        const double ppl = std::exp(mean_nll);

        std::cout.setf(std::ios::fixed);
        std::cout.precision(10);
        std::cout << ppl << std::endl;
    }
    catch (...)
    {
        return 1;
    }
    return 0;
}
