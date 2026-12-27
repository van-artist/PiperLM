#include <piperlm/generator.hpp>
#include <piperlm/registry.hpp>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>

#ifdef PIPER_MIXTRAL
int mixtral_latency(int argc, char **argv);
int mixtral_ppl(int argc, char **argv);
#endif

namespace {
void usage() {
    std::cout << "piperlm models\n"
                 "piperlm generate|prefill ARCH CHECKPOINT [--tokenizer FILE] [--backend cpu|cuda|hip]\n"
                 "    [--prompt TEXT | --file FILE] [--max-tokens N]\n";
#ifdef PIPER_MIXTRAL
    std::cout << "piperlm ppl MODEL_DIR CONTEXT FILE\n"
                 "piperlm latency MODEL_DIR CONTEXT BATCH FILE\n";
#endif
}

int positiveInt(const std::string &value) {
    int n = 0;
    auto end = value.data() + value.size();
    auto parsed = std::from_chars(value.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || n <= 0)
        throw std::invalid_argument("expected a positive integer: " + value);
    return n;
}

void prefill(piperlm::Model &model, const std::string &text) {
    auto ids = model.encode(text);
    if (ids.empty() || ids.size() > size_t(model.contextLength()))
        throw std::invalid_argument("prompt is empty or exceeds context length");
    std::vector<float> logits(model.vocabSize());
    for (int i = 0; i < int(ids.size()); ++i) {
        std::cout << "pos=" << i << " id=" << ids[i] << " text="
                  << model.decode(i ? ids[i - 1] : -1, ids[i]) << '\n';
        model.forward(ids[i], i, i + 1 == int(ids.size()) ? logits.data() : nullptr);
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        piperlm::ModelRegistry registry;
        const std::string command = argc > 1 ? argv[1] : "--help";
        if (command == "--help") { usage(); return 0; }
        if (command == "models") {
            for (const auto &name : registry.names()) std::cout << name << '\n';
            return 0;
        }
#ifdef PIPER_MIXTRAL
        if (command == "ppl") return mixtral_ppl(argc - 1, argv + 1);
        if (command == "latency") return mixtral_latency(argc - 1, argv + 1);
#endif
        if (argc < 4 || (command != "generate" && command != "prefill")) {
            usage();
            return 2;
        }
        piperlm::ModelOptions options;
        options.checkpoint = argv[3];
        std::string prompt = "Once upon a time", file;
        bool hasPrompt = false;
        int limit = 256;
        for (int i = 4; i < argc; i += 2) {
            std::string key = argv[i];
            if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
            std::string value = argv[i + 1];
            if (key == "--tokenizer") options.tokenizer = value;
            else if (key == "--backend") options.backend = value;
            else if (key == "--prompt") { prompt = value; hasPrompt = true; }
            else if (key == "--file") file = value;
            else if (key == "--max-tokens") limit = positiveInt(value);
            else throw std::invalid_argument("unknown option: " + key);
        }
        if (!file.empty() && hasPrompt)
            throw std::invalid_argument("choose --file or --prompt");

        auto model = registry.create(argv[2], options);
        piperlm::Generator generator(*model);
        using Clock = std::chrono::steady_clock;
        int samples = 0, tokens = 0;
        const auto start = Clock::now();
        auto run = [&](const std::string &text) {
            ++samples;
            if (command == "prefill") return prefill(*model, text);
            auto result = generator.generate(text, limit, [](const std::string &piece) {
                std::cout << piece << std::flush;
            });
            std::cout << '\n';
            tokens += result.tokens;
        };
        if (file.empty()) run(prompt);
        else {
            std::ifstream input(file);
            if (!input) throw std::runtime_error("cannot open " + file);
            std::string line;
            while (std::getline(input, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) run(line);
            }
        }
        if (!samples) throw std::invalid_argument("empty prompt file");
        double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (command == "generate")
            std::cerr << options.backend << " | " << samples << " prompts | " << tokens
                      << " generated tokens | " << tokens / seconds << " tokens/s\n";
    } catch (const std::exception &e) {
        std::cerr << "PiperLM: " << e.what() << '\n';
        return 1;
    }
}
