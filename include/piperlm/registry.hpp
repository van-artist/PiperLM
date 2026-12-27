#pragma once
#include <piperlm/model.hpp>
#include <map>
#include <memory>
#include <stdexcept>

namespace piperlm {
class ModelRegistry {
public:
    ModelRegistry();

    template<class T>
    void registerModel(const std::string &name) {
        auto build = [](const ModelOptions &options) -> std::unique_ptr<Model> {
            return std::make_unique<T>(options);
        };
        if (name.empty() || !factories.emplace(name, build).second)
            throw std::invalid_argument("invalid or duplicate model name: " + name);
    }

    std::unique_ptr<Model> create(const std::string &name, const ModelOptions &options) const;
    std::vector<std::string> names() const;

private:
    using Factory = std::unique_ptr<Model> (*)(const ModelOptions &);
    std::map<std::string, Factory> factories;
};
} // namespace piperlm
