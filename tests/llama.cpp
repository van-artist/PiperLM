#include <piperlm/generator.hpp>
#include <piperlm/registry.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
void write(std::ofstream &file, T value) {
    file.write(reinterpret_cast<const char *>(&value), sizeof(value));
}

// 两个查询头共享一个 KV 头。独立输出层让 token 4 在每个位置胜出。
void fixture(const std::string &model, const std::string &vocab, bool shared) {
    constexpr int dim = 4, hidden = 8, kv = 2, size = 259, context = 6;
    std::ofstream f(model, std::ios::binary);
    for (int n : {dim, hidden, 1, 2, 1, shared ? size : -size, context}) write(f, n);
    auto fill = [&](int count, float value) {
        for (int i = 0; i < count; ++i) write(f, value);
    };
    fill(size * dim, 1);                                     // embedding
    fill(dim, 1);                                            // attention RMS
    fill(2 * dim * dim + 2 * dim * kv, 0.125f);             // Q, K, V, O
    fill(dim, 1);                                            // FFN RMS
    fill(3 * dim * hidden, 0);                               // W1, W2, W3
    fill(dim, 1);                                            // final RMS
    if (!shared) {
        fill(context * 2, 0);                                // 旧版 RoPE
        for (int i = 0; i < size; ++i) fill(dim, i == 4 ? 1.f : 0.f);
    }
    std::ofstream t(vocab, std::ios::binary);
    write(t, 8);
    for (int i = 0; i < size; ++i) {
        std::string piece = i == 3 ? " " : i == 4 ? "a" : "t" + std::to_string(i);
        write(t, 0.f);
        write(t, int(piece.size()));
        t << piece;
    }
    require(f.good() && t.good(), "fixture write failed");
}

void compare(const std::string &path, const std::string &vocab,
             const std::string &device, const std::string &prompt) {
    piperlm::ModelRegistry registry;
    auto reference = registry.create("LlamaForCausalLM", {path, vocab, "cpu"});
    auto model = registry.create("llama", {path, vocab, device});
    auto ids = model->encode(prompt);
    require(!ids.empty() && ids.front() == 1, "missing BOS");
    std::vector<float> a(model->vocabSize()), b(a.size());
    float maxError = 0;
    for (int pos = 0; pos < int(ids.size()); ++pos) {
        reference->forward(ids[pos], pos, a.data());
        model->forward(ids[pos], pos, b.data());
        for (size_t i = 0; i < a.size(); ++i) {
            float diff = std::abs(a[i] - b[i]);
            require(diff < 0.002f + 0.0002f * std::abs(a[i]), "logit mismatch");
            maxError = std::max(maxError, diff);
        }
    }
    std::cout << device << " max absolute logit error = " << maxError << '\n';
    piperlm::Generator cpu(*reference), candidate(*model);
    auto expected = cpu.generate(prompt, 16);
    auto actual = candidate.generate(prompt, 16);
    require(actual.text == expected.text, "generation mismatch");
    require(candidate.generate(prompt, 16).text == actual.text, "KV cache reset failed");
}
} // namespace

int main(int argc, char **argv) {
    try {
        const std::string device = argv[1];
        if (argc == 4) {
            compare(argv[2], argv[3], device, "Once upon a time");
            return 0;
        }
        piperlm::ModelRegistry registry;
        const auto path = device + "-tiny.bin", vocab = device + "-vocab.bin";
        for (bool shared : {false, true}) {
            fixture(path, vocab, shared);
            compare(path, vocab, device, "a");
            auto model = registry.create("llama", {path, vocab, device});
            piperlm::Generator infer(*model);
            auto result = infer.generate("a", 10);
            require(result.tokens == 4, "context limit failed");
            if (!shared) require(result.text == "aaaaa", "wrong classifier offset");
            require(infer.generate("a", 1).tokens == 1, "generation limit failed");
            try {
                infer.generate("aaaaaaaa", 1);
                throw std::runtime_error("accepted overlong prompt");
            } catch (const std::invalid_argument &) {}
        }
        std::ofstream(path, std::ios::binary) << "bad";
        try {
            registry.create("llama", {path, vocab, device});
        } catch (const std::runtime_error &) { return 0; }
        throw std::runtime_error("accepted truncated header");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
