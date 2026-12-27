#include <string>
#include <utils.hpp>

struct BF16Tensor
{
    bf16 *data = nullptr;
    size_t offset = 0;
    std::vector<size_t> shape;
    inline bf16 *ptr() const
    {
        return data + offset;
    }

    size_t numel() const
    {
        size_t n = 1;
        for (auto d : shape)
            n *= d;
        return n;
    }
};