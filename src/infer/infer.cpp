#include <string>
#include <cstring>
#include <iostream>
#include <chrono>
#include <tuple>
#include <hip/hip_runtime.h>

#include "infer.hpp"
#include "../model/transformer.hpp"
#include "../util.hpp"

CInfer::CInfer()
{
    this->mt = MODEL_LLAMA;
    this->bt = CPU;
    this->model = NULL;
    this->backend = NULL;

    this->maxSeqLen = 256;
    this->temperature = 0.0; // 0.0：贪婪解码
    this->topp = 1.0f;       // 核采样中的top-p值
    this->steps = 256;       // 运行的步骤数
    this->rngSeed = 0;       // 随机数种子 
}

CInfer::~CInfer()
{
    if (this->model != NULL)
    {
        delete this->model;
    }

    if (this->backend != NULL)
    {
        delete this->backend;
    }
}

long timeInMs()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

void printSafeString(const std::string &piece)
{

    if (piece.empty())
    {
        return;
    }
    if (piece.size() == 1)
    {
        unsigned char byteVal = static_cast<unsigned char>(piece[0]);
        if (!(std::isprint(byteVal) || std::isspace(byteVal)))
        {
            return;
        }
    }

    std::cout << piece << std::flush;
}

void CInfer::build(std::string modelPath, std::string tknzrPath, ModelType mt, BackendType bt)
{
    std::cout << "Building the inference model..." << std::endl;

    // Step 1: Model Initialization
    if (mt == MODEL_LLAMA)
    {
        std::cout << "[INFO:] Initializing model of type: MODEL_LLAMA" << std::endl;
        model = new CTransformer();
        model->initializeModel(modelPath);
        std::cout << "[INFO:] Model initialized successfully." << std::endl;
    }
    else
    {
        std::cerr << "[ERROR:] Unsupported model type\n"
                  << std::endl;
        exit(1);
    }

    // Step 2: Backend Initialization
    if (bt == DCU)
    {
        std::cout << "[INFO:] Initializing backend." << std::endl;
        backend = new CBackend();
        std::cout << "[INFO:] Backend initialized successfully." << std::endl;
    }
    else
    {
        std::cerr << "[ERROR:] Unsupported backend type\n"
                  << std::endl;
        exit(1);
    }

    // Step 3: Tokenizer Initialization
    std::cout << "[INFO:] Initializing tokenizer..." << std::endl;
    tokenizer = new CTokenizer();
    tokenizer->initializeTokenizer(tknzrPath, model->config.vocabSize);
    std::cout << "[INFO:] Tokenizer initialized successfully." << std::endl;

    // Step 4: Sampler Initialization
    std::cout << "[INFO:] Initializing sampler..." << std::endl;
    sampler = new CSampler();
    sampler->initializeSampler(model->config.vocabSize, temperature, topp, rngSeed);
    std::cout << "[INFO:] Sampler initialized successfully." << std::endl;

    std::cout << "Model building completed." << std::endl;
}

std::tuple<std::string, int, long> CInfer::generate(std::string prompt)
{
    // 1. Tokenize the prompt
    int  numPromptTokens = 0;
    int *promptTokens    = new int[prompt.size() + 3];  // BOS, EOS, terminator
    model->encode(tokenizer,
                  prompt,
                  /*bos=*/1,
                  /*eos=*/0,
                  promptTokens,
                  &numPromptTokens);
    if (numPromptTokens < 1) {
        std::cerr << "[ERROR:] Something is wrong, expected at least 1 prompt token\n";
        delete[] promptTokens;
        std::exit(EXIT_FAILURE);
    }

    // 2. Prepare generation variables
    std::string result;
    int  token = promptTokens[0];
    int  pos   = 0;
    long start = 0, end = 0, elapsed = 0;

    // 3. Main loop: interleave prompt replay and sampling
    while (pos < steps) {
        // 3.1 Forward pass on current token/position
        float *logits = model->forward(token, pos, backend);


        // 3.2 Decide next token
        int next;
        if (pos < numPromptTokens - 1) {
            // still within prompt → take from promptTokens
            next = promptTokens[pos + 1];
        } else {
            // sampling phase → copy logits back and sample
            // std::vector<float> logits_host(model->config.vocabSize);
            // hipMemcpy(logits_host.data(),
            //           logits,
            //           logits_host.size() * sizeof(float),
            //           hipMemcpyDeviceToHost);
            // next = sampler->sample(logits_host.data(), backend);
            next = sampler->sample(logits, backend);
        }
        ++pos;

        // 3.3 EOS check
        if (next == /*EOS=*/1) {
            break;
        }

        // 3.4 Decode, append, and print
        char *piece = model->decode(tokenizer, token, next);
        result += piece;
        printSafeString(piece);
        token = next;

        // 3.5 Start timing on first generated token
        if (start == 0 && pos >= numPromptTokens) {
            start = timeInMs();
        }
    }
    std::puts("");

    // 4. Compute elapsed time (only generation phase)
    if (start > 0) {
        end     = timeInMs();
        elapsed = end - start;
    }

    // 5. Cleanup and return (genTokens = total positions minus prompt length)
    delete[] promptTokens;
    int genTokens = pos - (numPromptTokens - 1);
    return { result, genTokens, elapsed };
}
