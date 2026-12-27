#include <tokenizer/Tokenizer.hpp>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>

using json = nlohmann::json;

static constexpr const char *kSP = u8"\u2581";

Tokenizer::Tokenizer(const std::string &json_path) { loadJson(json_path); }

void Tokenizer::loadJson(const std::string &path)
{
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("cannot open " + path);
    json j;
    f >> j;

    for (const auto &t : j["added_tokens"])
    {
        int id = t["id"];
        const std::string &c = t["content"];
        if (c == "<unk>")
            unk_ = id;
        else if (c == "<s>")
            bos_ = id;
        else if (c == "</s>")
            eos_ = id;
    }

    const auto &vocab = j["model"]["vocab"];
    id2token_.resize(vocab.size());
    for (const auto &kv : vocab.items())
    {
        const std::string &tok = kv.key();
        int id = kv.value();
        id2token_[id] = tok;
        token2id_[tok] = id;
        max_token_len_ = std::max(max_token_len_, tok.size());
    }

    buildMergeRank(j["model"]["merges"]);
}

void Tokenizer::buildMergeRank(const json &merges)
{
    int r = 0;
    for (const auto &m : merges)
    {
        std::string pair = m.get<std::string>();
        pair_rank_[pair] = r++;
    }
}

std::string Tokenizer::byteToken(unsigned char b)
{
    char buf[8];
    sprintf(buf, "<0x%02X>", b);
    return std::string(buf);
}

static inline int utf8_char_len(unsigned char c)
{
    if (c < 0x80)
        return 1;
    if ((c >> 5) == 0x6)
        return 2;
    if ((c >> 4) == 0xE)
        return 3;
    if ((c >> 3) == 0x1E)
        return 4;
    return 1;
}

static std::vector<int> utf8_codepoint_starts(const std::string &s)
{
    std::vector<int> starts;
    starts.reserve(s.size() + 1);
    for (int i = 0; i < (int)s.size();)
    {
        starts.push_back(i);
        int len = utf8_char_len((unsigned char)s[i]);
        len = std::max(1, std::min(len, (int)s.size() - i));
        i += len;
    }
    starts.push_back((int)s.size());
    return starts;
}

std::vector<int> Tokenizer::encode(const std::string &text) const
{
    std::string norm;
    norm.reserve(text.size() + 4);
    norm.append(kSP);
    for (size_t i = 0; i < text.size();)
    {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == ' ')
        {
            norm.append(kSP);
            ++i;
        }
        else
        {
            int len = utf8_char_len(c);
            len = std::max(1, std::min(len, (int)text.size() - (int)i));
            norm.append(text, i, len);
            i += (size_t)len;
        }
    }

    std::vector<int> ids;
    ids.reserve(norm.size() + 1);
    ids.push_back(bos_);

    auto starts = utf8_codepoint_starts(norm);
    const int N = (int)starts.size() - 1;

    int i = 0;
    while (i < N)
    {
        int best_id = -1, best_j = -1;
        for (int j = N; j > i; --j)
        {
            int sb = starts[i], eb = starts[j];
            if (eb - sb > (int)max_token_len_)
                continue;
            auto it = token2id_.find(norm.substr(sb, eb - sb));
            if (it != token2id_.end())
            {
                best_id = it->second;
                best_j = j;
                break;
            }
        }
        if (best_id >= 0)
        {
            ids.push_back(best_id);
            i = best_j;
        }
        else
        {
            int cp_start = starts[i], cp_end = starts[i + 1];
            for (int b = cp_start; b < cp_end; ++b)
            {
                unsigned char ub = (unsigned char)norm[b];
                auto itb = token2id_.find(byteToken(ub));
                ids.push_back(itb != token2id_.end() ? itb->second : unk_);
            }
            ++i;
        }
    }

    return ids;
}

std::string Tokenizer::decode(const std::vector<int> &ids) const
{
    std::string out;
    out.reserve(ids.size() * 4);

    for (int id : ids)
    {
        if (id == bos_)
            continue;
        if (id == eos_)
            break;

        const std::string &tok = id2token_.at((size_t)id);

        if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && tok[2] == 'x' && tok[5] == '>')
        {
            unsigned int v = 0;
            if (std::sscanf(tok.c_str(), "<0x%02X>", &v) == 1)
                out.push_back((char)v);
            else
                out.append(tok);
        }
        else
        {
            out.append(tok);
        }
    }

    std::string::size_type pos = 0;
    while ((pos = out.find(kSP, pos)) != std::string::npos)
    {
        out.replace(pos, std::strlen(kSP), " ");
        pos += 1;
    }
    return out;
}

int Tokenizer::tokenToId(const std::string &t) const
{
    auto it = token2id_.find(t);
    return it == token2id_.end() ? unk_ : it->second;
}
const std::string &Tokenizer::idToToken(int id) const { return id2token_.at(id); }
