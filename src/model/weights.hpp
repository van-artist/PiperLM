#pragma once

struct Weights
{
    float *tokenEmbeddingTable;
    float *rmsAttWeight;
    float *rmsFfnWeight;
    float *wq;       
    float *wk;
    float *wv;
    float *w_qkv;    // 拼接后的 [Wq | Wk | Wv]
    float *wo;
    float *w1;
    float *w2;
    float *w3;
    float *rmsFinalWeight;
    float *wcls;
};
