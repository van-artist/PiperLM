#ifndef TRANSFORMER_HPP
#define TRANSFORMER_HPP

#include "model.hpp"
#include "modelConfig.hpp"
#include "../infer/runState.hpp"
#include <unistd.h>
#include <string>

class Transformer:public Model{
public:
    Transformer();
    ~Transformer(); 
};

#endif
