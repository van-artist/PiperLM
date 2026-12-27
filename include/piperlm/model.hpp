#pragma once
#include <string>
#include <vector>

namespace piperlm {
struct ModelOptions {
    std::string checkpoint;
    std::string tokenizer;
    std::string backend = "cpu";
};


// 单序列自回归模型。每次请求从 position=0 开始，后续按顺序追加。
// 预填充时 logits 传 nullptr，避免把不参与采样的结果从显卡复制回来。
class Model {
public:
    virtual ~Model() = default;
    virtual int contextLength() const = 0;
    virtual int vocabSize() const = 0;
    virtual std::vector<int> encode(const std::string &text) = 0;
    virtual std::string decode(int previous, int token) = 0;
    virtual bool isStop(int token) const = 0;
    virtual void forward(int token, int position, float *logits) = 0;
};
} // namespace piperlm
