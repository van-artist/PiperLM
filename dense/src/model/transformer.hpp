#ifndef CTRANSFORMER_HPP
#define CTRANSFORMER_HPP

#include "model.hpp"
#include "modelConfig.hpp"
#include "../infer/runState.hpp"
#include <unistd.h>
#include <string>

class CTransformer:public CModel{
public:
    CTransformer();
    ~CTransformer(); 
};

#endif