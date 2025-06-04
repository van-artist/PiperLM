#include "model.hpp"
#include "tokenizer.hpp"
#include "modelConfig.hpp"
#include "../backend/backend.hpp"

#include <cmath>
#include <iostream>
#include <fstream>
#include <fcntl.h>
#include <sys/mman.h>
#include <hip/hip_runtime.h>

#define HIP_CHECK(err)                                           \
    {                                                            \
        if (err != hipSuccess)                                   \
        {                                                        \
            fprintf(stderr, "HIP Error: %s in %s at line %d\n",  \
                    hipGetErrorString(err), __FILE__, __LINE__); \
            exit(-1);                                            \
        }                                                        \
    }

void printMemoryUsage(const char *label)
{
    size_t freeMem, totalMem;
    hipMemGetInfo(&freeMem, &totalMem);
    std::cout << label << ": Free memory = " << freeMem / 1024 / 1024 << " MB, Total memory = " << totalMem / 1024 / 1024 << " MB\n";
}

CModel::~CModel()
{
    freeModel();
}

int compareTokens(const void *a, const void *b)
{
    return strcmp(static_cast<const CTokenIndex *>(a)->token, static_cast<const CTokenIndex *>(b)->token);
}

int getTokenIndex(const char *str, CTokenIndex *vocabSortedList, int vocabSize)
{
    CTokenIndex tok{str};
    CTokenIndex *res = static_cast<CTokenIndex *>(bsearch(&tok, vocabSortedList, vocabSize, sizeof(CTokenIndex), compareTokens));
    return res != nullptr ? res->id : -1;
}
void CModel::encode(CTokenizer *tokenizer, std::string text, int8_t bos, int8_t eos, int *tokens, int *numTokens)
{
    if (text.empty())
    {
        std::cerr << "[ERROR:] Text input is empty and cannot be processed.\n"
                  << std::endl;
        exit(EXIT_FAILURE);
    }
    if (tokenizer == nullptr || tokens == nullptr || numTokens == nullptr)
    {
        std::cerr << "[ERROR:] Invalid input arguments detected. Ensure tokenizer, tokens, and numTokens are properly initialized.\n"
                  << std::endl;
        exit(EXIT_FAILURE);
    }
    if (tokenizer->vocabSortedList == nullptr)
    {
        tokenizer->vocabSortedList = static_cast<CTokenIndex *>(malloc(tokenizer->vocabSize * sizeof(CTokenIndex)));
        for (int i = 0; i < tokenizer->vocabSize; i++)
        {
            tokenizer->vocabSortedList[i].token = tokenizer->vocab[i];
            tokenizer->vocabSortedList[i].id = i;
        }
        qsort(tokenizer->vocabSortedList, tokenizer->vocabSize, sizeof(CTokenIndex), compareTokens);
    }

    char *strBuffer = static_cast<char *>(malloc((tokenizer->maxTokenLength * 2 + 1 + 2) * sizeof(char)));
    size_t strLen = 0;

    *numTokens = 0;

    if (bos)
        tokens[(*numTokens)++] = 1;

    if (text[0] != '\0')
    {
        int dummyPrefix = getTokenIndex(" ", tokenizer->vocabSortedList, tokenizer->vocabSize);
        tokens[(*numTokens)++] = dummyPrefix;
    }

    for (size_t i = 0; i < text.size(); ++i)
    {
        char currentChar = text[i];
        if ((currentChar & 0xC0) != 0x80)
        {
            strLen = 0;
        }

        strBuffer[strLen++] = currentChar;
        strBuffer[strLen] = '\0';

        if (i + 1 < text.size() && (text[i + 1] & 0xC0) == 0x80 && strLen < 4)
        {
            continue;
        }

        int id = getTokenIndex(strBuffer, tokenizer->vocabSortedList, tokenizer->vocabSize);

        if (id != -1)
        {
            tokens[(*numTokens)++] = id;
        }
        else
        {

            // +3: <unk>, <s>, </s>
            for (size_t i = 0; i < strLen; i++)
            {
                tokens[(*numTokens)++] = static_cast<unsigned char>(strBuffer[i]) + 3;
            }
        }
        strLen = 0;
    }

    while (true)
    {
        float bestScore = -1e10;
        int bestId = -1;
        int bestIdx = -1;

        for (int i = 0; i < (*numTokens - 1); i++)
        {
            sprintf(strBuffer, "%s%s", tokenizer->vocab[tokens[i]], tokenizer->vocab[tokens[i + 1]]);
            int id = getTokenIndex(strBuffer, tokenizer->vocabSortedList, tokenizer->vocabSize);
            if (id != -1 && tokenizer->vocabScores[id] > bestScore)
            {
                bestScore = tokenizer->vocabScores[id];
                bestId = id;
                bestIdx = i;
            }
        }

        if (bestIdx == -1)
        {
            break;
        }

        tokens[bestIdx] = bestId;
        for (int i = bestIdx + 1; i < (*numTokens - 1); i++)
        {
            tokens[i] = tokens[i + 1];
        }
        (*numTokens)--;
    }

    if (eos)
        tokens[(*numTokens)++] = 2;

    delete[] strBuffer;
}

char *CModel::decode(CTokenizer *tokenizer, int previousToken, int token)
{
    char *piece = tokenizer->vocab[token];

    if (previousToken == 1 && piece[0] == ' ')
    {
        piece++;
    }
    unsigned char byteVal;
    if (sscanf(piece, "<0x%02hhX>", &byteVal) == 1)
    {
        piece = reinterpret_cast<char *>(tokenizer->bytePieces) + byteVal * 2;
    }
    return piece;
}

void CModel::load(const std::string &checkpointPath, CModelConfig *modelConfig, int *fileDescriptor, float **data, ssize_t *totalFileSize)
{
    std::cout << "[INFO:] Starting to load checkpoint file from: " << checkpointPath << std::endl;

    // Step 1: Open the checkpoint file
    std::ifstream fileStream(checkpointPath, std::ios::binary | std::ios::ate);
    if (!fileStream)
    {
        std::cerr << "[ERROR:] Unable to open checkpoint file: " << checkpointPath << std::endl;
        exit(EXIT_FAILURE);
    }

    // Step 2: Get the total file size
    *totalFileSize = fileStream.tellg();
    std::cout << "[INFO:] Total file size: " << *totalFileSize << " bytes" << std::endl;
    fileStream.seekg(0, std::ios::beg);

    // Step 3: Read the model configuration
    std::cout << "[INFO:] Reading model configuration..." << std::endl;
    fileStream.read(reinterpret_cast<char *>(modelConfig), sizeof(CModelConfig));
    if (!fileStream)
    {
        std::cerr << "[ERROR:] Unable to read model config" << std::endl;
        exit(EXIT_FAILURE);
    }
    std::cout << "[INFO:] Model config read successfully." << std::endl;

    // Step 4: Process shared weights and update vocabSize
    bool sharedWeights = modelConfig->vocabSize > 0;
    modelConfig->vocabSize = std::abs(modelConfig->vocabSize);
    std::cout << "[INFO:] Shared weights: " << (sharedWeights ? "Yes" : "No") << std::endl;
    std::cout << "[INFO:] Updated vocab size: " << modelConfig->vocabSize << std::endl;

    // Step 5: Close the file stream
    fileStream.close();
    std::cout << "[INFO:] File stream closed." << std::endl;

    // Step 6: Open the file descriptor for memory mapping
    std::cout << "[INFO:] Opening file descriptor for memory mapping..." << std::endl;
    *fileDescriptor = open(checkpointPath.c_str(), O_RDONLY);
    if (*fileDescriptor == -1)
    {
        std::cerr << "[ERROR:] Unable to open file descriptor for: " << checkpointPath << std::endl;
        exit(EXIT_FAILURE);
    }
    std::cout << "[INFO:] File descriptor opened successfully." << std::endl;

    // Step 7: Memory-map the file
    std::cout << "[INFO:] Memory-mapping the file..." << std::endl;
    *data = static_cast<float *>(mmap(nullptr, *totalFileSize, PROT_READ, MAP_PRIVATE, *fileDescriptor, 0));
    if (*data == MAP_FAILED)
    {
        std::cerr << "[ERROR:] Unable to memory-map the file: " << checkpointPath << std::endl;
        exit(EXIT_FAILURE);
    }
    std::cout << "[INFO:] Memory-mapping completed." << std::endl;

    // Step 8: Map the weights to memory
    constexpr uint64_t configSizeInFloats = sizeof(CModelConfig) / sizeof(float);
    float *weightsPtr = *data + configSizeInFloats;

    // Step 9: Load the weights into the model
    std::cout << "[INFO:] Mapping weights..." << std::endl;
    mapWeightsFast(modelConfig, weightsPtr, sharedWeights);
    std::cout << "[INFO:] Weights mapping completed." << std::endl;
}

void CModel::initializeModel(const std::string checkpointPath)
{
    std::cout << "[INFO:] Initializing model with checkpoint: " << checkpointPath << std::endl;
    load(checkpointPath, &config, &fd, &data, &fileSize);
    std::cout << "[INFO:] Model loaded successfully." << std::endl;

    // Allocate memory for the model's state
    state.allocateMemory(&config);
    std::cout << "[INFO:] Memory allocated for model state." << std::endl;
}

void CModel::freeModel()
{

    if (data != MAP_FAILED)
    {
        munmap(data, fileSize);
    }

    if (fd != -1)
    {
        close(fd);
    }

    state.deallocateMemory();
}

float *CModel::forward(int token, int pos, CBackend *backend)
{
    CModelConfig *config = &this->config;
    CRunState *state = &this->state;

    // 基本维度
    const int embeddingDim = config->dim;
    const int kvDim = (config->dim * config->numKvHeads) / config->numHeads;
    const int kvHeadMultiplier = config->numHeads / config->numKvHeads;
    const int headSize = embeddingDim / config->numHeads;
    const int ffnHiddenDim = config->feedForwardDim;

    // 0. token embedding → currentActivation
    float *tokenEmbedding = w_d.tokenEmbeddingTable + token * embeddingDim;
    hipMemcpy(state->currentActivation,
              tokenEmbedding,
              embeddingDim * sizeof(float),
              hipMemcpyDeviceToDevice);

    // 1. 逐层执行 Transformer block
    for (uint64_t layer = 0; layer < config->numLayers; ++layer)
    {
        // 1.1 前置 RMSNorm
        backend->rmsnorm(
            state->branchActivation,
            state->currentActivation,
            w_d.rmsAttWeight + layer * embeddingDim,
            embeddingDim);

        // 1.2 准备 KV 写入位置
        const int kvCacheOffset = layer * config->maxSeqLen * kvDim;
        state->k = state->keyCache + kvCacheOffset + pos * kvDim;
        state->v = state->valueCache + kvCacheOffset + pos * kvDim;

        // 1.3 Q/K/V 投影
        backend->matmul_s(
            state->q,
            state->branchActivation,
            w_d.wq + layer * embeddingDim * embeddingDim,
            embeddingDim, embeddingDim, 0);

        backend->matmul_s(
            state->k,
            state->branchActivation,
            w_d.wk + layer * embeddingDim * kvDim,
            embeddingDim, kvDim, 1);

        backend->mamatmul_stmul(
            state->v,
            state->branchActivation,
            w_d.wv + layer * embeddingDim * kvDim,
            embeddingDim, kvDim, 2);

        hipStreamSynchronize(backend->stream_qkv[0]);
        hipStreamSynchronize(backend->stream_qkv[1]);
        hipStreamSynchronize(backend->stream_qkv[2]);
        // 1.4 RoPE 编码
        backend->ropeEncoding(
            state->q,
            state->k,
            headSize,
            pos,
            embeddingDim,
            kvDim);

        // 1.5 多头注意力 —— 用 single-kernel 替换原先的循环
        backend->multiHeadAttention(
            pos,                     // 当前时间步 index
            config->maxSeqLen,       // 最大序列长度
            config->numHeads,        // 总 head 数
            state->q,                // Q 张量：尺寸 [numHeads * headSize]
            state->attentionScores,  // 存放所有 head 的得分：尺寸 [numHeads * maxSeqLen]
            state->branchActivation, // 存放所有 head 的加权输出：尺寸 [numHeads * headSize]
            state->keyCache,         // 整个 key cache 基地址
            state->valueCache,       // 整个 value cache 基地址
            kvDim,                   // 每个 time-step 在 cache 中的跨步
            kvHeadMultiplier,        // numHeads/numKvHeads
            headSize,                // 每个 head 的维度
            kvCacheOffset            // 本层在 keyCache/valueCache 中的偏移（loff）
        );

        // 1.6 残差 + WO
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

        // 1.7 FFN 前置 RMSNorm
        backend->rmsnorm(
            state->branchActivation,
            state->currentActivation,
            w_d.rmsFfnWeight + layer * embeddingDim,
            embeddingDim);

        // 1.8 FFN 两路投影 W1 + W3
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

        // 1.9 SwiGLU 激活
        backend->swiGLLUFunc(
            state->hiddenBuffer,
            state->extraHiddenBuffer,
            ffnHiddenDim);

        // 1.10 FFN W2 投影 + 残差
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

    // 2. 最终 RMSNorm + 输出层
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

    return state->logits;
}

inline void hipMallocAndCopy(void **devicePtr, void *hostPtr, size_t size, hipMemcpyKind direction)
{
    if (hipMalloc(devicePtr, size) != hipSuccess)
    {
        std::cerr << "[ERROR:] Memory allocation failed!" << std::endl;
        exit(EXIT_FAILURE);
    }

    if (hipMemcpy(*devicePtr, hostPtr, size, direction) != hipSuccess)
    {
        std::cerr << "[ERROR:] Memory copy failed!" << std::endl;
        exit(EXIT_FAILURE);
    }
    hipDeviceSynchronize();
}

void CModel::mapWeights(CModelConfig *modelConfig, float *ptr, int sharedWeights)
{
    const int headSize = modelConfig->dim / modelConfig->numHeads;
    const uint64_t numLayers = modelConfig->numLayers;
    float *currentPtr = ptr;
    printMemoryUsage("[INFO:] Start of mapWeights");

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.tokenEmbeddingTable), currentPtr, modelConfig->vocabSize * modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += modelConfig->vocabSize * modelConfig->dim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.rmsAttWeight), currentPtr, numLayers * modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.wq), currentPtr, numLayers * modelConfig->dim * (modelConfig->numHeads * headSize) * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim * (modelConfig->numHeads * headSize);

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.wk), currentPtr, numLayers * modelConfig->dim * (modelConfig->numKvHeads * headSize) * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim * (modelConfig->numKvHeads * headSize);

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.wv), currentPtr, numLayers * modelConfig->dim * (modelConfig->numKvHeads * headSize) * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim * (modelConfig->numKvHeads * headSize);

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.wo), currentPtr, numLayers * (modelConfig->numHeads * headSize) * modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * (modelConfig->numHeads * headSize) * modelConfig->dim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.rmsFfnWeight), currentPtr, numLayers * modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.w1), currentPtr, numLayers * modelConfig->dim * modelConfig->feedForwardDim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim * modelConfig->feedForwardDim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.w2), currentPtr, numLayers * modelConfig->feedForwardDim * modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->feedForwardDim * modelConfig->dim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.w3), currentPtr, numLayers * modelConfig->dim * modelConfig->feedForwardDim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += numLayers * modelConfig->dim * modelConfig->feedForwardDim;

    hipMallocAndCopy(reinterpret_cast<void **>(&w_d.rmsFinalWeight), currentPtr, modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
    currentPtr += modelConfig->dim;

    std::cout << "[INFO:] sharedWeights=" << sharedWeights << std::endl;
    if (!sharedWeights)
    {
        hipMallocAndCopy(reinterpret_cast<void **>(&w_d.wcls), currentPtr, modelConfig->vocabSize * modelConfig->dim * sizeof(float), hipMemcpyHostToDevice);
        std::cout << "[INFO:] sharedWeights copied!" << sharedWeights << std::endl;
    }
    else
    {
        w_d.wcls = w_d.tokenEmbeddingTable;
        std::cout << "[INFO:] sharedWeights set!" << sharedWeights << std::endl;
    }
    printMemoryUsage("[INFO:] End of mapWeights");
}

void CModel::mapWeightsFast(const CModelConfig *cfg,
                            const float *h_ptr,
                            bool sharedWeights)
{
    // -------- 0. 计算总大小（元素） --------
    const int headSize = cfg->dim / cfg->numHeads;
    const uint64_t nL = cfg->numLayers;
    size_t totalElems =
        (size_t)cfg->vocabSize * cfg->dim                           // tokenEmbedding
        + (size_t)nL * cfg->dim                                     // rmsAtt
        + (size_t)nL * cfg->dim * cfg->numHeads * headSize          // Wq
        + (size_t)nL * cfg->dim * cfg->numKvHeads * headSize        // Wk
        + (size_t)nL * cfg->dim * cfg->numKvHeads * headSize        // Wv
        + (size_t)nL * cfg->numHeads * headSize * cfg->dim          // Wo
        + (size_t)nL * cfg->dim                                     // rmsFFN
        + (size_t)nL * cfg->dim * cfg->feedForwardDim               // W1
        + (size_t)nL * cfg->feedForwardDim * cfg->dim               // W2
        + (size_t)nL * cfg->dim * cfg->feedForwardDim               // W3
        + cfg->dim                                                  // rmsFinal
        + (!sharedWeights ? (size_t)cfg->vocabSize * cfg->dim : 0); // Wcls

    size_t totalBytes = totalElems * sizeof(float);

    float *d_base = nullptr;
    HIP_CHECK(hipMalloc(&d_base, totalBytes));

    HIP_CHECK(hipMemcpyAsync(d_base, h_ptr, totalBytes,
                             hipMemcpyHostToDevice, 0 /*default stream*/));

    auto advance = [&](size_t elems) -> float *
    {
        static size_t off = 0;
        float *p = d_base + off;
        off += elems;
        return p;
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

    if (!sharedWeights)
    {
        w_d.wcls = advance((size_t)cfg->vocabSize * cfg->dim);
    }
    else
    {
        w_d.wcls = w_d.tokenEmbeddingTable;
    }

    HIP_CHECK(hipDeviceSynchronize());
    printMemoryUsage("[INFO] mapWeightsFast done");
}
