#include "tokenizer.hpp"
#include <cstring> 
#include <cstdlib>
#include <cstdio>
#include <string>
#include <fstream>
#include <stdexcept>

CTokenizer::CTokenizer() 
{
    this->vocab = nullptr;
    this->vocabScores = nullptr;
    this->vocabSortedList = nullptr;
    this->vocabSize = 0;
    this->maxTokenLength = 0;
    memset(this->bytePieces, 0, sizeof(this->bytePieces)); 
}

CTokenizer::~CTokenizer() 
{
    if (this->vocab) {
        for (int i = 0; i < this->vocabSize; ++i) {
            delete[] this->vocab[i]; 
        }
        delete[] this->vocab;
    }
    delete[] this->vocabScores;
    delete[] this->vocabSortedList;
}
void CTokenizer::initializeTokenizer(std::string tokenizerPath, int vocabSize) {
    this->vocabSize = vocabSize;
    this->vocab = new char*[vocabSize]{};
    this->vocabScores = new float[vocabSize];
    this->vocabSortedList = nullptr;

    for (int i = 0; i < 256; ++i) {
        this->bytePieces[i * 2] = static_cast<unsigned char>(i);
        this->bytePieces[i * 2 + 1] = '\0';
    }
    
    std::ifstream file(tokenizerPath, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open tokenizer: " + tokenizerPath);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.read(reinterpret_cast<char *>(&maxTokenLength), sizeof(maxTokenLength));
    if (!maxTokenLength || maxTokenLength > 1048576)
        throw std::runtime_error("invalid tokenizer header");
    for (int i = 0; i < vocabSize; ++i) {
        int len;
        file.read(reinterpret_cast<char *>(&vocabScores[i]), sizeof(float));
        file.read(reinterpret_cast<char *>(&len), sizeof(len));
        if (len < 0 || static_cast<unsigned>(len) > maxTokenLength)
            throw std::runtime_error("invalid token length");
        vocab[i] = new char[len + 1];
        file.read(vocab[i], len);
        vocab[i][len] = '\0';
    }
}

int compareTokens(const void *a, const void *b)
{
  return strcmp(static_cast<const CTokenIndex *>(a)->token, static_cast<const CTokenIndex *>(b)->token);
}

int getTokenIndex(const char *str, CTokenIndex *vocabSortedList, int vocabSize)
{
  CTokenIndex tok{str, 0};
  CTokenIndex *res = static_cast<CTokenIndex *>(bsearch(&tok, vocabSortedList, vocabSize, sizeof(CTokenIndex), compareTokens));
  return res != nullptr ? res->id : -1;
}
std::vector<int> CTokenizer::encode(const std::string &text)
{
  if (text.empty())
    throw std::invalid_argument("invalid tokenizer input");
  std::vector<int> tokens;
  tokens.reserve(text.size() + 3);
  if (vocabSortedList == nullptr)
  {
    vocabSortedList = new CTokenIndex[vocabSize];
    for (int i = 0; i < vocabSize; i++)
    {
      vocabSortedList[i].token = vocab[i];
      vocabSortedList[i].id = i;
    }
    qsort(vocabSortedList, vocabSize, sizeof(CTokenIndex), compareTokens);
  }

  std::vector<char> scratch(2 * size_t(maxTokenLength) + 5);
  char *strBuffer = scratch.data();
  size_t strLen = 0;

  tokens.push_back(1); // BOS

  if (text[0] != '\0')
  {
    int dummyPrefix = getTokenIndex(" ", vocabSortedList, vocabSize);
    if (dummyPrefix >= 0) tokens.push_back(dummyPrefix);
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

    int id = getTokenIndex(strBuffer, vocabSortedList, vocabSize);

    if (id != -1)
    {
      tokens.push_back(id);
    }
    else
    {

      // +3: <unk>, <s>, </s>
      for (size_t i = 0; i < strLen; i++)
      {
        tokens.push_back(static_cast<unsigned char>(strBuffer[i]) + 3);
      }
    }
    strLen = 0;
  }

  while (true)
  {
    float bestScore = -1e10;
    int bestId = -1;
    int bestIdx = -1;

    for (int i = 0; i < (int(tokens.size()) - 1); i++)
    {
      sprintf(strBuffer, "%s%s", vocab[tokens[i]], vocab[tokens[i + 1]]);
      int id = getTokenIndex(strBuffer, vocabSortedList, vocabSize);
      if (id != -1 && vocabScores[id] > bestScore)
      {
        bestScore = vocabScores[id];
        bestId = id;
        bestIdx = i;
      }
    }

    if (bestIdx == -1)
    {
      break;
    }

    tokens[bestIdx] = bestId;
    for (int i = bestIdx + 1; i < (int(tokens.size()) - 1); i++)
    {
      tokens[i] = tokens[i + 1];
    }
    tokens.pop_back();
  }

  return tokens;
}

std::string CTokenizer::decode(int previousToken, int token) const
{
  const char *piece = vocab[token];

  if (previousToken == 1 && piece[0] == ' ')
  {
    piece++;
  }
  unsigned char byteVal;
  if (sscanf(piece, "<0x%02hhX>", &byteVal) == 1)
  {
    piece = reinterpret_cast<const char *>(bytePieces) + byteVal * 2;
  }
  return piece;
}
