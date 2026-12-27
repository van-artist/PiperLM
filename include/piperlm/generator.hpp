#pragma once
#include <piperlm/model.hpp>
#include "sampler.hpp"
#include <functional>

namespace piperlm {
struct Generation {
    std::string text;
    int tokens = 0;
};

class Generator {
    Model &model;
    CSampler sampler;
    std::vector<float> logits;
public:
    explicit Generator(Model &model);
    using Stream = std::function<void(const std::string &)>;
    Generation generate(const std::string &prompt, int maxNewTokens, Stream stream = {});
};

} // namespace piperlm
