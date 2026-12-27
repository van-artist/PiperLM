#ifndef TOKENIZER_HPP
#define TOKENIZER_HPP

#include "tokenIndex.hpp"

#include <string>
#include <vector>

class CTokenizer
{
public:
    char** vocab;
    float* vocabScores;
    CTokenIndex *vocabSortedList;
    int vocabSize;
    unsigned int maxTokenLength;
    unsigned char bytePieces[512]; 
    CTokenizer(); 
    ~CTokenizer(); 
    std::vector<int> encode(const std::string &text);
    std::string decode(int previous, int token) const;
    void initializeTokenizer(std::string tokenizerPath, int vocabSize);
    CTokenizer(const CTokenizer &) = delete;
    CTokenizer &operator=(const CTokenizer &) = delete;
};

#endif
