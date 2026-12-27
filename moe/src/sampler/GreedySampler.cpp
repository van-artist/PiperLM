#include <sampler/GreedySampler.hpp>
#include <limits>
#include <algorithm>
#include <iostream>
#include <vector>
#include <cmath>

int GreedySampler::sample(const std::vector<float> &logits)
{
    const int vocab_size = logits.size();

    float max_logit = *std::max_element(logits.begin(), logits.end());

    std::vector<float> probs(vocab_size);
    float sum_exp = 0.0f;
    for (int i = 0; i < vocab_size; ++i)
    {
        probs[i] = std::exp(logits[i] - max_logit);
        sum_exp += probs[i];
    }
    for (int i = 0; i < vocab_size; ++i)
    {
        probs[i] /= sum_exp;
    }

    std::vector<int> indices(vocab_size);
    for (int i = 0; i < vocab_size; ++i)
        indices[i] = i;

    std::partial_sort(indices.begin(), indices.begin() + 10, indices.end(),
                      [&](int a, int b)
                      { return probs[a] > probs[b]; });

    // std::cout << "[Sampler] Top-10 candidates:" << std::endl;
    // for (int i = 0; i < 10; ++i)
    // {
    //     int idx = indices[i];
    //     std::cout << "  idx=" << idx << ", prob=" << probs[idx] << std::endl;
    // }
    return indices[0];
}