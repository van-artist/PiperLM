#include <piperlm/generator.hpp>
#include <stdexcept>

namespace piperlm {
Generator::Generator(Model &decoder)
    : model(decoder), logits(model.vocabSize())
{
    sampler.initializeSampler(model.vocabSize(), 0.f, 1.f, 0);
}

Generation Generator::generate(const std::string &prompt, int maxNewTokens, Stream stream)
{
    if (maxNewTokens < 1) throw std::invalid_argument("maxNewTokens must be positive");
    auto ids = model.encode(prompt);
    if (ids.empty() || ids.size() > size_t(model.contextLength()))
        throw std::invalid_argument("prompt is empty or exceeds context length");

    // 预填充：依次写入 KV 缓存，最后一个提示词 token 留给下方的第一次采样。
    int pos = 0;
    while (pos + 1 < int(ids.size())) {
        model.forward(ids[pos], pos, nullptr);
        ++pos;
    }

    Generation result{prompt};
    if (stream) stream(prompt);
    int token = ids.back();
    while (pos < model.contextLength() && result.tokens < maxNewTokens) {
        model.forward(token, pos++, logits.data());
        int next = sampler.sample(logits.data());
        if (model.isStop(next)) break;

        auto piece = model.decode(token, next);
        result.text += piece;
        if (stream) stream(piece);
        ++result.tokens;
        token = next;
    }
    return result;
}

} // namespace piperlm
