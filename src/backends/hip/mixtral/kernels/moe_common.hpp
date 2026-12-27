#pragma once
#include <utils.hpp>

struct PackedRow
{
    int token;
    int expert;
    int slot;   // 该 expert 内的行号
};