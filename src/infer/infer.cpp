#include <string>
#include <cstring>
#include <iostream>
#include <chrono>
#include <tuple>
#include <vector>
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
    this->temperature = 0.0;
    this->topp = 1.0f;
    this->steps = 256;
    this->rngSeed = 0;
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

    std::cout << "[INFO:] Initializing tokenizer..." << std::endl;
    tokenizer = new CTokenizer();
    tokenizer->initializeTokenizer(tknzrPath, model->config.vocabSize);
    std::cout << "[INFO:] Tokenizer initialized successfully." << std::endl;

    std::cout << "[INFO:] Initializing sampler..." << std::endl;
    sampler = new CSampler();
    sampler->initializeSampler(model->config.vocabSize, temperature, topp, rngSeed);
    std::cout << "[INFO:] Sampler initialized successfully." << std::endl;

    std::cout << "Model building completed." << std::endl;
}

std::tuple<std::string, int, long> CInfer::generate(std::string prompt)
{
    int numPromptTokens = 0;
    int *promptTokens = new int[prompt.size() + 3];
    model->encode(tokenizer,
                  prompt,
                  1,
                  0,
                  promptTokens,
                  &numPromptTokens);
    if (numPromptTokens < 1)
    {
        std::cerr << "[ERROR:] Something is wrong, expected at least 1 prompt token\n";
        delete[] promptTokens;
        std::exit(EXIT_FAILURE);
    }

    std::string result;
    int token = promptTokens[0];
    int pos = 0;
    long start = 0, end = 0, elapsed = 0;

    while (pos < steps)
    {
        float *logits = model->forward(token, pos, backend);

        int next;
        if (pos < numPromptTokens - 1)
        {
            next = promptTokens[pos + 1];
        }
        else
        {
            std::vector<float> logits_host(model->config.vocabSize);
            hipMemcpy(logits_host.data(),
                      logits,
                      logits_host.size() * sizeof(float),
                      hipMemcpyDeviceToHost);
            next = sampler->sample(logits_host.data(), backend);
        }
        ++pos;

        if (next == 1)
        {
            break;
        }

        char *piece = model->decode(tokenizer, token, next);
        result += piece;
        printSafeString(piece);
        token = next;

        if (start == 0 && pos >= numPromptTokens)
        {
            start = timeInMs();
        }
    }
    std::puts("");

    if (start > 0)
    {
        end = timeInMs();
        elapsed = end - start;
    }

    delete[] promptTokens;
    int genTokens = pos - (numPromptTokens - 1);
    return {result, genTokens, elapsed};
}
