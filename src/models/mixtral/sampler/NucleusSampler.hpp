#pragma once
#include <vector>
#include <string>
#include <random>
#include "Sampler.hpp"

class NucleusSampler final : public Sampler
{
public:
    NucleusSampler(float p, float temperature, uint64_t seed = 42);
    int sample(const std::vector<float> &logits) override;
    std::string name() const override;

private:
    float p_;
    float t_;
    std::mt19937_64 rng_;
};