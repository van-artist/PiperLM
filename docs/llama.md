# 跟着一个 token 走完推理

建议先在 CPU 上给 `ModelRegistry::create`、`LlamaForCausalLM::mapWeightsFast`、`Generator::generate` 和 `LlamaForCausalLM::forward` 下断点。下面的数字来自 stories15M。用 `python tools/read_llm.py data/stories15M.bin` 可核对自己的文件。

## 1. 一个架构对应一个模型类

模型描述的是网络结构。同一结构的不同大小、不同训练结果可以共用一个类。比如 stories15M 和 stories110M 都走 `LlamaForCausalLM`，维度和层数从文件头读取。Mixtral 的专家路由、权重布局、双卡状态由 `MixtralForCausalLM` 管理。

```cpp
piperlm::ModelRegistry registry;
auto model = registry.create("LlamaForCausalLM",
                             {"data/stories15M.bin", "data/tokenizer.bin", "cpu"});
piperlm::Generator generator(*model);
auto result = generator.generate("Once upon a time", 32);
```

[注册表](../src/models/registry.cpp) 把名称映射到构造函数。调用 `create` 才分配模型内存，返回值 `std::unique_ptr<Model>` 拥有这个实例。生成器借用模型，因此模型必须比生成器活得久。加载两次会得到两个独立的 KV 缓存。

| 问题 | 读哪里 |
| --- | --- |
| 编译时包含哪些平台依赖？ | [Backends.cmake](../cmake/Backends.cmake) |
| 模型要实现哪些操作？ | [Model](../include/piperlm/model.hpp) |
| 如何按架构名称选类？ | [ModelRegistry](../include/piperlm/registry.hpp) |
| 一个请求何时结束？ | [Generator::generate](../src/inference/generator.cpp) |
| 权重怎么排，Transformer 怎么算？ | [LlamaForCausalLM](../src/models/llama/llama.cpp) |
| 双卡上如何执行同一次 forward？ | [MixtralForCausalLM](../src/models/mixtral/mixtral.cpp) 和 [双卡 Transformer](../src/models/mixtral/model/Model.cpp) |
| 一个算子在不同设备上如何实现？ | [后端工厂](../src/backends/factory.cpp)、[CBackend](../include/piperlm/backend.hpp)、[CPU](../src/backends/cpu/backend.cpp)、[GPU](../src/backends/gpu/backend.hpp) |

`Generator` 只依赖 `Model`。它负责预填充、贪心采样和停止判断。每个模型定义自己的分词方法、特殊 token、缓存布局和前向计算。共同约定是 `forward(token, pos, logits)` 在位置 pos 写缓存。当 logits 非空时，调用者提供至少 `vocabSize()` 个主机端 float 的空间，模型写入下一 token 的分数。

## 2. 把连续权重映射为矩阵

文件开头 28 字节是七个 32 位整数。stories15M 的值依次为 288、768、6、6、6、32000、256，对应模型维度、FFN 维度、层数、查询头数、KV 头数、带符号的词表大小、序列上限。

看 `mapWeightsFast` 中的 `advance`。它返回当前地址，再按 **float 元素数** 移动偏移。只有读文件和设备拷贝时才换算成字节。模型的 `storage` 拥有整块权重，`w_d` 里的每一个指针都借用其中一段。

| 第一个元素相对权重区的偏移 | 张量 | 形状 |
| ---: | --- | --- |
| 0 | tokenEmbeddingTable | [32000, 288] |
| 9,216,000 | rmsAttWeight | [6, 288] |
| 9,217,728 | wq | [6, 288, 288] |

观察 `w_d.wq + layer * embeddingDim * embeddingDim`。同一种矩阵的所有层排在一起，所以第 1 层（从 0 开始）比第 0 层多偏移 82,944 个 float。文件头里的词表大小为正时，输出矩阵直接指向 embedding；负数表示文件另存了一份输出矩阵。旧版文件可能额外包含预计算的 RoPE 表，当前实现现场计算旋转角度，加载时跳过该表。

## 3. 从提示词过渡到生成

实际运行 `piperlm prefill llama data/stories15M.bin --tokenizer data/tokenizer.bin --prompt "Once upon a time"`，能看到编号 1、9038、2501、263、931。为了便于说明，下面假设编码得到三个 token，依次为 BOS、A、B。跟踪 [生成循环](../src/inference/generator.cpp) 的前四步。

| pos | 输入 | KV 缓存写入 | 怎样使用输出 |
| ---: | --- | --- | --- |
| 0 | BOS | 位置 0 | 已知下一项为 A |
| 1 | A | 位置 1 | 已知下一项为 B |
| 2 | B | 位置 2 | 取 logits 最大值的编号 C |
| 3 | C | 位置 3 | 继续采样 |

前两步把空指针传给 `forward`，省去读回 logits 的开销。当前 `forward` 仍会计算输出投影。B 只输入一次。新请求从 0 覆盖 KV 缓存，每次注意力只读 0 到当前位置，所以旧请求的尾部不会参与计算。

## 4. 在 forward 里跟一层

1. 用 token 编号选出 embedding 的一行，后端复制 288 个 float 到 `currentActivation`。
2. RMSNorm 之后做 Q、K、V 投影。Q 留在工作区，K 和 V 直接写进 [运行状态](../src/models/llama/runState.cpp) 管理的缓存。写入偏移为 `(layer * maxSeqLen + pos) * kvDim`。
3. RoPE 按位置旋转 Q 和 K。每个头用 Q 与历史 K 点积，除以头维度的平方根，经 softmax 得到权重，再对 V 加权求和。这里每头 48 维。若 8 个查询头共用 2 个 KV 头，查询头编号除以 4 取整就得到对应的 KV 头编号。
4. 输出投影后做残差相加。第二次 RMSNorm 后，W1 和 W3 分别投影到 768 维，SwiGLU 计算 `SiLU(W1 x) * (W3 x)`，W2 投影回 288 维，再加残差。
5. 六层结束后，最终 RMSNorm 和输出矩阵给出 32000 个分数。贪心采样只需要最大值的位置，省去了 softmax。

## 5. 对照 CPU 和 GPU

先看 CPU 的 `matmul`。这里每次处理一个向量，权重按行存储，每一行与输入做内积。再打开 [CUDA](../src/backends/cuda/backend.cu) 或 [HIP](../src/backends/hip/backend.cpp)。BLAS 把同一块内存视为列主序的转置矩阵，所以调用 GEMV 时选择转置，权重无需搬移。

[共享 GPU 算子](../src/backends/gpu/kernels/) 按功能拆分。CUDA 使用 CUB，HIP 使用 hipCUB。两端都继承 `GpuBackend`，可以单独覆盖需要硬件优化的算子。Mixtral 双卡专用实现放在 [hip/mixtral](../src/backends/hip/mixtral/)。

以 [attention.hpp](../src/backends/gpu/kernels/attention.hpp) 为例，每个 block 处理一个头，把 Q 暂存在共享内存。启动的第三个参数为 `headSize * sizeof(float)`，stories15M 每个 block 需要 192 字节。

## 6. 添加一个架构

[tests/registry.cpp](../tests/registry.cpp) 有一个可直接编译运行的 `ExampleModel`。它用固定的分数代替矩阵计算，能让你单独验证提示词是否只处理一次、生成的 A 和 B 是否按顺序输出、停止符是否生效。

1. 在 `src/models/<name>/` 下定义一个继承 `piperlm::Model` 的类。构造函数接收 `const ModelOptions &`，加载权重和分词器。单卡 FP32 模型可以使用 `createBackend(options.backend)`。
2. 实现 `contextLength`、`vocabSize`、`encode`、`decode`、`isStop` 和 `forward`。第一个位置从 0 开始，后续位置顺序递增。每个请求在位置 0 重置或覆盖自己的缓存。
3. 将源码加入 CMake 的 `piperlm` 库，在 [registry.cpp](../src/models/registry.cpp) 引入头文件并调用 `registerModel<MyForCausalLM>("my-model")`。应用也可以给自己的注册表实例直接注册新类。
4. 运行 `piperlm models` 检查注册结果，再用 `piperlm prefill my-model ...` 检查编码，最后测试 `generate`。这三条命令共用注册表，新增类时无需修改命令行和生成循环。

## 7. 练习优化算子

给 `CpuBackend::matmul` 写一个按 4 个元素展开的版本，保留尾部处理。先记录原模型生成结果，再跑 [后端比对](../tests/llama.cpp)，核对输出和 logits。浮点求和顺序改变时可能会有小误差。CPU 自检比较的是同一个后端的不同实例，要检验优化是否改变数值，需保留原实现作为参考或与 GPU 结果比较。

可用 `git show 526e658:dense/src/model/model.cpp` 和 `git show 526e658:dense/src/backend/backend.cpp` 回看重构前的版本。
