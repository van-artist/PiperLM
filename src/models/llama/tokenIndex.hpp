#pragma once
// 索引借用词表字符串，排序时只交换指针和编号。
struct CTokenIndex {
    const char *token;
    int id;
};
