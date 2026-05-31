#include "tokenIndex.hpp"

TokenIndex::TokenIndex() : token(nullptr), id(0) {}  

TokenIndex::TokenIndex(const char* initToken) : id(0)
{
    if (initToken) {
        token = new char[strlen(initToken) + 1];  
        strcpy(token, initToken); 
    } else {
        token = nullptr;
    }
}

TokenIndex::~TokenIndex() 
{
    delete[] token; 
}
