#include <iostream>
#include <string>
#include <vector>
#include <fstream> 
#include "./infer/infer.hpp"
#include "util.hpp"
#include <tuple>
std::string modelPath;
std::string tknzrPath;

ModelType mt;
BackendType bt;
std::vector<std::string> prompts; 

void parse(int argc, char* argv[]){

    if (argc <= 1 || argv[1] == nullptr || std::string(argv[1]).empty() ||
        argc <= 2 || argv[2] == nullptr || std::string(argv[2]).empty()) {
        std::cout << "Usage: piper-dense MODEL TOKENIZER [PROMPT_OR_FILE] [llama] [dcu]" << std::endl;
        exit(1); 
    }
    modelPath = argv[1];
    tknzrPath = argv[2];

    if (argc > 3 && argv[3] != nullptr && std::string(argv[3]) != "") {
        std::string prompt = argv[3];
        std::ifstream infile(prompt);
        if (infile.good()) {
            std::string line;
            while (std::getline(infile, line)) {
                if (!line.empty()) prompts.push_back(line);
            }
            infile.close();
            std::cout << "[MSG:] Loaded prompts from file: " << prompt << std::endl;
        } else {
            prompts.push_back(prompt); 
            std::cout << "[MSG:] Using default prompt: " << prompt << std::endl;
        }
    } else {
        std::cout << "[MSG:] Using default prompt \"once upon a time,\"" << std::endl;  
        prompts.push_back("once upon a time,");
    }

    if (argc > 4 && argv[4] != nullptr && std::string(argv[4]) != "") {
        std::string modelTypeStr = argv[4];
        if (modelTypeStr == "llama") {
            mt = ModelType::MODEL_LLAMA;
        } else {
            std::cout << "Unknown model type: " << modelTypeStr << std::endl;
            exit(1);
        }
    }

    if (argc > 5 && argv[5] != nullptr && std::string(argv[5]) != "") {
        std::string backendStr = argv[5];
        if (backendStr == "dcu") {
            bt = BackendType::DCU;
        } else {
            std::cerr << "[ERROR:] Unsupported backend: " << backendStr << std::endl;
            exit(1);
        }
    }
}

void init(){
    modelPath = "";        
    tknzrPath = "";     
    mt = ModelType::MODEL_LLAMA;  
    bt = BackendType::DCU; 
}

int main(int argc, char* argv[]){
    init();
    parse(argc, argv);

    CInfer infer;
    infer.build(modelPath, tknzrPath, mt, bt);
    int totalTokens = 0;
    long totalTimeMs = 0;
    
    for (const auto &prompt : prompts) {
        auto [output, tokens, timeMs] = infer.generate(prompt);
        totalTokens += tokens;
        totalTimeMs += timeMs;
    }
    
    if (totalTimeMs > 0) {
        double avgThroughput = totalTokens / (totalTimeMs / 1000.0);
        std::cout << "========== Summary ==========\n";
        std::cout << "Total Samples: " << prompts.size() << "\n";
        std::cout << "Total Tokens: " << totalTokens << "\n";
        std::cout << "Total Time: " << totalTimeMs << " ms\n";
        std::cout << "Average Throughput: " << avgThroughput << " tokens/s\n";
    }
}
