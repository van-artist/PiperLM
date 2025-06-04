#ifndef CTRANSFORMER_HPP
#define CTRANSFORMER_HPP

#include "../infer/runState.hpp"
#include "model.hpp"
#include "modelConfig.hpp"
#include <string>
#include <unistd.h>

class CTransformer : public CModel {
public:
  CTransformer();
  ~CTransformer();
};

#endif