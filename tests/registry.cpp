#include <piperlm/generator.hpp>
#include <piperlm/registry.hpp>
#include <iostream>

class ExampleModel final : public piperlm::Model {
public:
    explicit ExampleModel(const piperlm::ModelOptions &) {}
    int contextLength() const override { return 8; }
    int vocabSize() const override { return 5; }
    std::vector<int> encode(const std::string &) override { return {0, 1}; }
    std::string decode(int, int token) override { return token == 2 ? "A" : "B"; }
    bool isStop(int token) const override { return token == 4; }
    void forward(int token, int position, float *scores) override {
        if (token != position || (position == 0) != (scores == nullptr))
            throw std::logic_error("unexpected prefill or decode position");
        if (!scores) return;
        for (int i = 0; i < vocabSize(); ++i) scores[i] = i == token + 1 ? 1.f : 0.f;
    }
};

int main() {
    piperlm::ModelRegistry registry;
    registry.registerModel<ExampleModel>("example");
    auto model = registry.create("example", {});
    piperlm::Generator generator(*model);
    std::string streamed;
    auto result = generator.generate("Q", 5, [&](const std::string &s) { streamed += s; });
    if (result.text != "QAB" || streamed != result.text || result.tokens != 2) return 1;
    if (generator.generate("Q", 1).text != "QA") return 1;
    try {
        registry.registerModel<ExampleModel>("llama");
        return 1;
    } catch (const std::invalid_argument &) {}
    try {
        registry.create("unknown", {});
        return 1;
    } catch (const std::invalid_argument &) {}
}
