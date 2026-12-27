#pragma once
#include <vector>
#include <string>

class Sampler
{
public:
    virtual ~Sampler() = default;
    virtual int sample(const std::vector<float> &logits) = 0;
    virtual std::string name() const = 0;
};
