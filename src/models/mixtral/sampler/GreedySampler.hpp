#pragma once
#include <sampler/Sampler.hpp>

class GreedySampler : public Sampler
{
public:
    int sample(const std::vector<float> &logits) override;
    std::string name() const override { return "greedy"; }
};
