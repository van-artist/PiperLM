#ifndef TOKENINDEX_HPP
#define TOKENINDEX_HPP

#include <cstring>  

class TokenIndex
{
public:
    char* token;  
    int id;     

    TokenIndex();  
    TokenIndex(const char* initToken); 
    ~TokenIndex();  
};

#endif
