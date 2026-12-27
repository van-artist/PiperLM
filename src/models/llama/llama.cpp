#include "llama.hpp"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace piperlm {
LlamaForCausalLM::LlamaForCausalLM(const ModelOptions &options)
    : backend(createBackend(options.backend))
{
  if (options.tokenizer.empty()) throw std::invalid_argument("Llama requires --tokenizer");
  loadWeights(options.checkpoint);
  tokenizer.initializeTokenizer(options.tokenizer, vocabSize());
  state.allocateMemory(&config, *backend);
}

void LlamaForCausalLM::loadWeights(const std::string &path)
{
  // llama2.c v0 的文件头是 7 个 int32，词表大小的符号表示是否共享输出层。
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open checkpoint: " + path);
  int32_t header[7];
  const auto bytes = static_cast<std::streamoff>(file.tellg()) - std::streamoff(sizeof(header));
  file.seekg(0);
  if (!file.read(reinterpret_cast<char *>(header), sizeof(header)) || bytes <= 0 || bytes % sizeof(float))
    throw std::runtime_error("invalid checkpoint header or size");
  auto [dim, ffn, layers, heads, kvHeads, vocab, seq] = header;
  if (dim <= 0 || ffn <= 0 || layers <= 0 || heads <= 0 || kvHeads <= 0 ||
      dim % heads || heads % kvHeads || (dim / heads) % 2 || seq <= 0 ||
      vocab == INT_MIN || std::abs(vocab) < 259)
    throw std::runtime_error("invalid Llama dimensions");
  const int kvDim = dim / heads * kvHeads;
  if (layers > INT_MAX / seq / kvDim || heads > INT_MAX / seq)
    throw std::runtime_error("KV cache exceeds 32-bit kernel offsets");
  config = CModelConfig(dim, ffn, layers, heads, kvHeads, std::abs(vocab), seq);

  const size_t count = bytes / sizeof(float);
  // 先用除法检查最大的层矩阵，避免下方计算张量长度时乘法溢出。
  if (count / layers / dim < size_t(std::max(dim, ffn)))
    throw std::runtime_error("checkpoint too small for layer dimensions");
  storage = backend->allocate(count);
  mapWeightsFast(&config, count, vocab > 0);

  // 分块读入，避免主机再保留一整份权重。
  std::vector<float> chunk(std::min(count, size_t(1 << 20)));
  for (size_t offset = 0; offset < count; ) {
    const size_t n = std::min(chunk.size(), count - offset);
    if (!file.read(reinterpret_cast<char *>(chunk.data()), n * sizeof(float)))
      throw std::runtime_error("truncated checkpoint");
    backend->upload(storage.get() + offset, chunk.data(), n);
    offset += n;
  }
}

void LlamaForCausalLM::mapWeightsFast(const CModelConfig *cfg, size_t count, bool sharedWeights)
{
  const int headSize = cfg->dim / cfg->numHeads;
  const size_t nL = cfg->numLayers;
  size_t offset = 0;
  auto advance = [&](size_t elems) {
    if (elems > count - offset) throw std::runtime_error("truncated weight tensor");
    float *ptr = storage.get() + offset;
    offset += elems;
    return ptr;
  };

  w_d.tokenEmbeddingTable = advance((size_t)cfg->vocabSize * cfg->dim);
  w_d.rmsAttWeight = advance((size_t)nL * cfg->dim);
  w_d.wq = advance((size_t)nL * cfg->dim * cfg->numHeads * headSize);
  w_d.wk = advance((size_t)nL * cfg->dim * cfg->numKvHeads * headSize);
  w_d.wv = advance((size_t)nL * cfg->dim * cfg->numKvHeads * headSize);
  w_d.wo = advance((size_t)nL * cfg->numHeads * headSize * cfg->dim);
  w_d.rmsFfnWeight = advance((size_t)nL * cfg->dim);
  w_d.w1 = advance((size_t)nL * cfg->dim * cfg->feedForwardDim);
  w_d.w2 = advance((size_t)nL * cfg->feedForwardDim * cfg->dim);
  w_d.w3 = advance((size_t)nL * cfg->dim * cfg->feedForwardDim);
  w_d.rmsFinalWeight = advance(cfg->dim);

  // 部分 llama2.c 文件在分类层前保存旧版 RoPE 实部和虚部。
  const size_t classifier = sharedWeights ? 0 : size_t(cfg->vocabSize) * cfg->dim;
  if (count - offset == classifier + size_t(cfg->maxSeqLen) * headSize)
    advance(size_t(cfg->maxSeqLen) * headSize);
  if (!sharedWeights)
  {
    w_d.wcls = advance((size_t)cfg->vocabSize * cfg->dim);
  }
  else
  {
    w_d.wcls = w_d.tokenEmbeddingTable;
  }

  if (offset != count) throw std::runtime_error("unexpected checkpoint layout");
}

void LlamaForCausalLM::forward(int token, int pos, float *logits)
{
  CModelConfig *config = &this->config;
  CRunState *state = &this->state;

  if (pos < 0 || pos >= config->maxSeqLen || token < 0 || token >= config->vocabSize)
    throw std::out_of_range("token or position out of range");

  const int embeddingDim = config->dim;
  const int kvDim = (config->dim / config->numHeads) * config->numKvHeads;
  const int kvHeadMultiplier = config->numHeads / config->numKvHeads;
  const int headSize = embeddingDim / config->numHeads;
  const int ffnHiddenDim = config->feedForwardDim;

  float *tokenEmbedding = w_d.tokenEmbeddingTable + size_t(token) * embeddingDim;
  backend->copy(state->currentActivation, tokenEmbedding, embeddingDim);

  for (uint64_t layer = 0; layer < config->numLayers; ++layer)
  {
    backend->rmsnorm(
        state->branchActivation,
        state->currentActivation,
        w_d.rmsAttWeight + layer * embeddingDim,
        embeddingDim);

    const int kvCacheOffset = layer * config->maxSeqLen * kvDim;
    state->k = state->keyCache + kvCacheOffset + pos * kvDim;
    state->v = state->valueCache + kvCacheOffset + pos * kvDim;

    backend->matmul(
        state->q,
        state->branchActivation,
        w_d.wq + layer * embeddingDim * embeddingDim,
        embeddingDim, embeddingDim);

    backend->matmul(
        state->k,
        state->branchActivation,
        w_d.wk + layer * embeddingDim * kvDim,
        embeddingDim, kvDim);

    backend->matmul(
        state->v,
        state->branchActivation,
        w_d.wv + layer * embeddingDim * kvDim,
        embeddingDim, kvDim);

    backend->ropeEncoding(
        state->q,
        state->k,
        headSize,
        pos,
        embeddingDim,
        kvDim);

    // 注意力只读取当前层从 0 到 pos 的 KV。
    backend->multiHeadAttention(
        pos,
        config->maxSeqLen,
        config->numHeads,
        state->q,
        state->attentionScores,
        state->branchActivation,
        state->keyCache,
        state->valueCache,
        kvDim,
        kvHeadMultiplier,
        headSize,
        kvCacheOffset
    );

    backend->matmul(
        state->extraBuffer,
        state->branchActivation,
        w_d.wo + layer * embeddingDim * embeddingDim,
        embeddingDim, embeddingDim);

    backend->axpy(
        state->currentActivation,
        state->extraBuffer,
        1.0f,
        embeddingDim);

    backend->rmsnorm(
        state->branchActivation,
        state->currentActivation,
        w_d.rmsFfnWeight + layer * embeddingDim,
        embeddingDim);

    backend->matmul(
        state->hiddenBuffer,
        state->branchActivation,
        w_d.w1 + layer * embeddingDim * ffnHiddenDim,
        embeddingDim, ffnHiddenDim);

    backend->matmul(
        state->extraHiddenBuffer,
        state->branchActivation,
        w_d.w3 + layer * embeddingDim * ffnHiddenDim,
        embeddingDim, ffnHiddenDim);

    backend->swiGLLUFunc(
        state->hiddenBuffer,
        state->extraHiddenBuffer,
        ffnHiddenDim);

    backend->matmul(
        state->branchActivation,
        state->hiddenBuffer,
        w_d.w2 + layer * ffnHiddenDim * embeddingDim,
        ffnHiddenDim, embeddingDim);

    backend->axpy(
        state->currentActivation,
        state->branchActivation,
        1.0f,
        embeddingDim);
  }

  backend->rmsnorm(
      state->currentActivation,
      state->currentActivation,
      w_d.rmsFinalWeight,
      embeddingDim);

  backend->matmul(
      state->logits,
      state->currentActivation,
      w_d.wcls,
      embeddingDim,
      config->vocabSize);

  if (logits) backend->download(logits, state->logits, config->vocabSize);
}
} // namespace piperlm
