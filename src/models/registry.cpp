#include <piperlm/registry.hpp>
#include "llama/llama.hpp"
#ifdef PIPER_MIXTRAL
#include "mixtral/mixtral.hpp"
#endif

namespace piperlm {
ModelRegistry::ModelRegistry() {
    registerModel<LlamaForCausalLM>("llama");
    registerModel<LlamaForCausalLM>("LlamaForCausalLM");
#ifdef PIPER_MIXTRAL
    registerModel<MixtralForCausalLM>("mixtral");
    registerModel<MixtralForCausalLM>("MixtralForCausalLM");
#endif
}

std::unique_ptr<Model> ModelRegistry::create(const std::string &name,
                                              const ModelOptions &options) const {
    auto entry = factories.find(name);
    if (entry == factories.end())
        throw std::invalid_argument("unknown or disabled architecture: " + name +
                                    " (run piperlm models)");
    return entry->second(options);
}

std::vector<std::string> ModelRegistry::names() const {
    std::vector<std::string> result;
    for (const auto &entry : factories) result.push_back(entry.first);
    return result;
}
} // namespace piperlm
