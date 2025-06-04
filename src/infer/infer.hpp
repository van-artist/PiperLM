#ifndef INFER_HPP
#define INFER_HPP

#include<string>

#include "../model/model.hpp"
#include "../model/transformer.hpp"
#include "../backend/backend.hpp"
#include "../util.hpp"
#include "sampler.hpp"

class CInfer{
    private:
        enum ModelType mt;
        enum BackendType bt;

        CBackend *backend;
        CModel *model;
        CTokenizer *tokenizer;
        CSampler *sampler;

        int maxSeqLen;
        float temperature;   
        float topp;          
        int steps;
        unsigned long long rngSeed;

    public:
        CInfer();
        ~CInfer();
        
        void build(std::string modelPath, std::string tknzrPath, ModelType mt, BackendType bt);
        std::tuple<std::string, int, long> generate(std::string prompt);
};

#endif