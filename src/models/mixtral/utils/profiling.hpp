#pragma once
#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
#include <string>

inline void print_vec_stat(const char *tag, const std::vector<float> &v)
{
    if (v.empty())
    {
        std::fprintf(stderr, "[STAT] %s: empty\n", tag);
        return;
    }
    float vmin = v[0], vmax = v[0];
    double sum = 0.0, sqsum = 0.0;
    for (float x : v)
    {
        vmin = std::min(vmin, x);
        vmax = std::max(vmax, x);
        sum += x;
        sqsum += double(x) * double(x);
    }
    const double mean = sum / double(v.size());
    double var = 0.0;
    for (float x : v)
    {
        const double d = double(x) - mean;
        var += d * d;
    }
    var /= double(v.size());
    const double stddev = std::sqrt(var);
    const double l2 = std::sqrt(sqsum);
    std::fprintf(stderr,
                 "[STAT] %s: n=%zu min=%.6g max=%.6g mean=%.6g std=%.6g l2=%.6g\n",
                 tag, v.size(), vmin, vmax, mean, stddev, l2);
}

inline void print_vec_stat(const std::string &tag, const std::vector<float> &v)
{
    print_vec_stat(tag.c_str(), v);
}

inline void print_topk(const char *tag, const std::vector<float> &v, int k)
{
    if (v.empty() || k <= 0)
    {
        std::fprintf(stderr, "[TOPK] %s: empty or k<=0\n", tag);
        return;
    }
    k = std::min<int>(k, (int)v.size());
    std::vector<int> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b)
                      { return v[a] > v[b]; });
    std::fprintf(stderr, "[TOPK] %s (k=%d):", tag, k);
    for (int i = 0; i < k; ++i)
    {
        int id = idx[i];
        std::fprintf(stderr, " (%d: %.6g)", id, v[id]);
    }
    std::fprintf(stderr, "\n");
}

inline void print_topk(const std::string &tag, const std::vector<float> &v, int k)
{
    print_topk(tag.c_str(), v, k);
}