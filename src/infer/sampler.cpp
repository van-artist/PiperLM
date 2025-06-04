#include "sampler.hpp"
#include <algorithm>
#include <iostream>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <cfloat>
#include <cstring>

// ------------------------------------------------------------------------------------------------
// 工具函数：CPU 上的 Greedy 与 Top-p/Multinomial （这里只保留 Greedy 示例）
// ------------------------------------------------------------------------------------------------
static int GreedySampleCPU(const float *probs, int size)
{
    int bestIdx   = 0;
    float maxProb = probs[0];
    for (int i = 1; i < size; i++) {
        if (probs[i] > maxProb) {
            bestIdx   = i;
            maxProb   = probs[i];
        }
    }
    return bestIdx;
}

// ------------------------------------------------------------------------------------------------
// 构造/析构：只 alloc/free 一次 d_idx、一次 hipHostMalloc，避免重复
// ------------------------------------------------------------------------------------------------
CSampler::CSampler()
    : vocabSize(0),
      candidates(nullptr),
      h_logics(nullptr),
      temperature(0.f),
      topP(1.f),
      rngState(0)
{
    // 创建专属的采样流
    hipStreamCreate(&sampStream);

    // GPU 上只 alloc 一次 d_idx
    hipMalloc(&d_idx, sizeof(int));

    // Pinned Host 上 alloc 两个 int，用于双缓冲
    hipHostMalloc(&h_idx_pinned, 2 * sizeof(int), hipHostMallocPortable);

    // 创建两个 Event，用于信号“异步拷回完成”
    hipEventCreateWithFlags(&doneEvt[0], hipEventDisableTiming);
    hipEventCreateWithFlags(&doneEvt[1], hipEventDisableTiming);
}

CSampler::~CSampler()
{
    // 先销毁 Event，再 Free pinned host，再 Free d_idx，再销毁 stream
    hipEventDestroy(doneEvt[0]);
    hipEventDestroy(doneEvt[1]);

    if (h_idx_pinned) {
        hipHostFree(h_idx_pinned);
        h_idx_pinned = nullptr;
    }

    if (d_idx) {
        hipFree(d_idx);
        d_idx = nullptr;
    }

    hipStreamDestroy(sampStream);

    if (candidates) {
        delete[] candidates;
        candidates = nullptr;
    }
}

// ------------------------------------------------------------------------------------------------
// initializeSampler / freeSampler：可选调用，用于 top-p、multinomial 时申请并初始化候选缓冲
// ------------------------------------------------------------------------------------------------
void CSampler::initializeSampler(int vocabSize_, float temperature_, float topP_, unsigned long long rngSeed)
{
    this->vocabSize   = vocabSize_;
    this->temperature = temperature_;
    this->topP        = topP_;
    this->rngState    = rngSeed;
    // 如果要做 top-p 或 Multinomial sampling，可以分配候选数组：
    if (candidates) delete[] candidates;
    candidates = new Candidate[vocabSize];
}

void CSampler::freeSampler()
{
    if (candidates) {
        delete[] candidates;
        candidates = nullptr;
    }
    // 其余资源在析构时已经释放
}

// ------------------------------------------------------------------------------------------------
// Greedy Sampling 核函数 (单 Block, 256 线程, 规约取 argmax)
// ------------------------------------------------------------------------------------------------
__global__ void greedy_kernel(const float* __restrict__ logits,
                              int                size,
                              int* __restrict__  out_idx)
{
    using Pair = hipcub::KeyValuePair<int, float>;
    // BlockReduce 临时存储
    __shared__ typename hipcub::BlockReduce<Pair, 256>::TempStorage tmp;

    int tid  = threadIdx.x;
    int step = blockDim.x * gridDim.x;  // 这里只有一个 block => gridDim.x==1

    // 1) 每个线程在 “strided” 范围内 找局部最大
    Pair local_max;
    local_max.key   = -1;
    local_max.value = -FLT_MAX;

    for (int i = tid; i < size; i += step) {
        float v = logits[i];
        if (v > local_max.value) {
            local_max.key   = i;
            local_max.value = v;
        }
    }

    // 2) 整个 block 内归约，得到全局最大 Pair
    Pair block_max = hipcub::BlockReduce<Pair, 256>(tmp).Reduce(
        local_max,
        [] __device__ (const Pair &a, const Pair &b) {
            return (a.value > b.value) ? a : b;
        }
    );

    // 3) 线程 0 将结果写回
    if (tid == 0) {
        *out_idx = block_max.key;
    }
}

// ------------------------------------------------------------------------------------------------
// 同步版：在 default stream 上 launch，然后同步拷回 host
// ------------------------------------------------------------------------------------------------
int CSampler::greedySample_gpu(const float* d_logits, int vocabSize_)
{
    constexpr int threads = 256;
    greedy_kernel<<<1, threads>>>(d_logits, vocabSize_, d_idx);

    // 等待完成
    hipDeviceSynchronize();

    // 拷回 Host
    int h_idx = -1;
    hipMemcpy(&h_idx, d_idx, sizeof(int), hipMemcpyDeviceToHost);
    return h_idx;
}

int CSampler::sample(const float* logits, CBackend* /*backend_unused*/)
{
    // 这里仅演示 Greedy Sample
    return greedySample_gpu(logits, vocabSize);
}

// ------------------------------------------------------------------------------------------------
// 异步版：先等 forward 的 stream 事件，再在 sampStream 上 launch，再异步拷回，最后 record doneEvent
// ------------------------------------------------------------------------------------------------
void CSampler::greedySample_gpu_async(const float* d_logits,
                                      int           vocab_,
                                      int*          h_idxPinned,
                                      hipStream_t   stream,
                                      hipEvent_t    doneEvent,
                                      hipEvent_t    waitOnEvt)
{
    // 1) 确保 d_idx 已分配（构造时已 alloc，通常无需再次 malloc）
    //    若业务上有时序需求，也可再次做检查：
    if (!d_idx) {
        hipMalloc(&d_idx, sizeof(int));
    }

    // 2) 让 sampStream 等待“forward 完成”的事件
    hipStreamWaitEvent(sampStream, waitOnEvt, 0);

    // 3) Launch kernel 到 sampStream
    greedy_kernel<<<1, 256, 0, sampStream>>>(d_logits, vocab_, d_idx);

    // 4) 异步拷回结果到 pinned host
    hipMemcpyAsync(h_idxPinned, d_idx, sizeof(int),
                   hipMemcpyDeviceToHost, sampStream);

    // 5) 在 sampStream 上 record doneEvent，表示 “拷回已完成”
    hipEventRecord(doneEvent, sampStream);
}
