#include <NucleusSampler.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>

NucleusSampler::NucleusSampler(float p, float temperature, uint64_t seed)
    : p_(p), t_(temperature), rng_(seed) {}

int NucleusSampler::sample(const std::vector<float> &logits)
{
    const size_t n = logits.size();
    if (n == 0)
        return -1;
    if (t_ <= 0.f)
    {
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b)
              { return logits[a] > logits[b]; });
    float invT = 1.f / t_;
    std::vector<double> probs(n);
    double sum = 0.0;
    double m = logits[idx[0]] * invT;
    for (size_t j = 0; j < n; ++j)
    {
        double v = std::exp(double(logits[idx[j]] * invT - m));
        probs[j] = v;
        sum += v;
    }
    for (double &p : probs)
        p /= sum;
    double csum = 0.0;
    size_t cutoff = n;
    for (size_t j = 0; j < n; ++j)
    {
        csum += probs[j];
        if (csum >= p_)
        {
            cutoff = j + 1;
            break;
        }
    }
    probs.resize(cutoff);
    idx.resize(cutoff);
    double norm = std::accumulate(probs.begin(), probs.end(), 0.0);
    if (norm <= 0.0 || !std::isfinite(norm))
    {
        return idx[0];
    }
    for (double &q : probs)
        q /= norm;
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return idx[dist(rng_)];
}

std::string NucleusSampler::name() const
{
    return "nucleus";
}