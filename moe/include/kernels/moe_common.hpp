#pragma once
#include <utils.hpp>

struct PackedRow
{
    int token;  // token id
    int expert; // expert id
    int slot;   // 该 expert 内的行号
};