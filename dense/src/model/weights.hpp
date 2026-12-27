#pragma once

struct Weights
{
    float *tokenEmbeddingTable;
    float *rmsAttWeight; // 注意力层的 RMS 权重
    float *rmsFfnWeight; // 前馈网络层的 RMS 权重
    float *wq;
    float *wk;
    float *wv;
    float *wo;
    float *w1;
    float *w2;
    float *w3;
    float *rmsFinalWeight;
    float *wcls;
};
