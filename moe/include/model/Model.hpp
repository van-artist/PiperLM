#include <sampler/Sampler.hpp>
#include <tokenizer/Tokenizer.hpp>
#include <model/ModelConfig.hpp>
#include <model/TensorInfo.hpp>
#include <utils/utils.hpp>
#include <backend/Backend.hpp>
#include <engine/RuntimeState.hpp>
#include <model/Weights.hpp>

class Model
{
public:
    Model();
    explicit Model(const std::string &folder);
    ~Model() = default;

    void loadModel(const std::string &folder);

    const ModelConfig &config() const;

    // 针对逐token生成
    void generate(const std::vector<std::string> &prompts,
                  Tokenizer &tokenizer,
                  Sampler &sampler,
                  std::array<RuntimeState, 2> &rts_devs,
                  std::array<KVCache, 2> &kv_caches,
                  Backend &backend,
                  const std::function<void(int, const std::string &)> &on_token);

    void forward(const int *token_ids,
                 int batch_size,
                 std::array<RuntimeState, 2> &rts,
                 std::array<KVCache, 2> &kv_caches,
                 Backend &backend);

    // 整句处理，采样在设备端，算完的token不传回host，只有达到最大长度才一起传回然后解码
    std::vector<std::string> generate(const std::vector<std::string> &prompts,
                                      Tokenizer &tokenizer,
                                      std::array<RuntimeState, 2> &rts_devs,
                                      std::array<KVCache, 2> &kv_caches,
                                      Backend &backend);
    inline ModelWeights &weights(int idx)
    {
        return weights_.at(idx);
    }

private:
    std::unique_ptr<ModelConfig> config_;
    std::array<TensorRegistry, 2> registries_;
    std::array<ModelWeights, 2> weights_;
};
