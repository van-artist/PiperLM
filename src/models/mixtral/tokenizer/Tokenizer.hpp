#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>
#include <unordered_map>

class Tokenizer
{
public:
    explicit Tokenizer(const std::string &json_path);

    std::vector<int> encode(const std::string &text) const;
    std::string decode(const std::vector<int> &ids) const;

    int tokenToId(const std::string &tok) const;
    const std::string &idToToken(int id) const;

private:
    void loadJson(const std::string &path);
    void buildMergeRank(const nlohmann::json &merges);

    static std::string byteToken(unsigned char b);

    std::unordered_map<std::string, int> token2id_;
    std::vector<std::string> id2token_;
    std::unordered_map<std::string, int> pair_rank_;
    size_t max_token_len_{1};
    int unk_{0}, bos_{1}, eos_{2};
};
