# PiperLM

PiperLM 是一个面向学习的 C++17 自回归推理项目。一个架构对应一个模型类，注册表按名称创建实例。命令行和生成循环通过同一个 [Model 接口](include/piperlm/model.hpp) 调用不同模型。

| 模型类 | 注册简称 | 权重与设备 |
| --- | --- | --- |
| [LlamaForCausalLM](src/models/llama/llama.cpp) | `llama` | llama2.c v0 FP32 二进制，CPU、CUDA 或 HIP |
| [MixtralForCausalLM](src/models/mixtral/mixtral.cpp) | `mixtral` | Mixtral 8x7B 分片目录，需额外启用双卡 HIP 和 RCCL |

[中文导读](docs/llama.md) 介绍模型注册、权重映射、KV 缓存与算子实现。[最小模型示例](tests/registry.cpp) 展示如何在不改生成循环的情况下接入新架构。

## 构建

需要 CMake 3.21+ 和 C++17 编译器。下面使用单配置生成器。Windows 可在配置好 MSVC 环境的 Git Bash 里增加 `-G Ninja`。若用 Visual Studio 多配置生成器，构建加 `--config Release`，测试加 `-C Release`，可执行文件位于构建目录的 `Release/` 下。

```sh
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DPIPER_TESTS=ON
cmake --build build-cpu -j 8
ctest --test-dir build-cpu --output-on-failure
./build-cpu/piperlm models
```

默认构建 CPU 版本。每个构建目录可以额外启用一种 GPU 后端。CUDA 需要与主机编译器兼容的 CUDA Toolkit 和 cuBLAS。HIP 需要 hipcc、hipBLAS 和 hipCUB。

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DPIPER_CUDA=ON -DPIPER_TESTS=ON
cmake --build build-cuda -j 8

cmake -S . -B build-hip -DCMAKE_CXX_COMPILER=hipcc -DCMAKE_BUILD_TYPE=Release -DPIPER_HIP=ON
cmake --build build-hip -j 8
```

## 推理

可将 [stories15M.bin](https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin) 和 [tokenizer.bin](https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin) 放在 `data/` 下。模型文件不随仓库提交。这个小模型采用 Llama 架构。当前 Llama 加载器只读取上述二进制格式，尚不支持 GGUF 或 Hugging Face safetensors。

```sh
./build-cpu/piperlm prefill llama data/stories15M.bin --tokenizer data/tokenizer.bin --prompt "Once upon a time"
./build-cpu/piperlm generate llama data/stories15M.bin --tokenizer data/tokenizer.bin --prompt "Once upon a time" --max-tokens 32
./build-cuda/piperlm generate LlamaForCausalLM data/stories15M.bin --tokenizer data/tokenizer.bin --backend cuda --prompt "Once upon a time" --max-tokens 32
```

`models` 列出当前构建的注册名称，类名与简称指向相同模型。`prefill` 逐项显示 token，并执行前向计算。`generate` 使用贪心采样，默认最多新增 256 个 token。可用 `--file prompts.txt` 代替 `--prompt` 逐行处理。后端默认是 CPU，GPU 需要指定 `--backend cuda` 或 `--backend hip`。

## 测试

基础测试自行构造权重。要对照 CPU 与 CUDA 在真实模型上的逐位置 logits 和生成文本，在已经启用 CUDA 的构建目录中执行以下命令。CPU 单独构建时只检查 CPU 实例之间的一致性。

```sh
cmake -S . -B build-cuda -DPIPER_TESTS=ON -DPIPER_TEST_MODEL:FILEPATH=data/stories15M.bin -DPIPER_TEST_TOKENIZER:FILEPATH=data/tokenizer.bin
cmake --build build-cuda
ctest --test-dir build-cuda -V
```

## 可选的 Mixtral 双卡模块

需要 Linux、HIP、RCCL、两张兼容设备，以及包含配置、分词器、索引与权重分片的 Mixtral 8x7B 目录。通用生成接口逐条推理，双卡缓存上限默认 512。原有批量困惑度和延迟测试仍走双卡专用流程。`PIPER_TESTS=ON` 会额外构建 `tests/mixtral/` 下的诊断工具。

```sh
cmake -S . -B build-mixtral -DCMAKE_CXX_COMPILER=hipcc -DCMAKE_BUILD_TYPE=Release -DPIPER_HIP=ON -DPIPER_MIXTRAL=ON
cmake --build build-mixtral
MODEL=data/Mixtral-8x7B-v0.1
./build-mixtral/piperlm generate mixtral "$MODEL" --backend hip --prompt "Hello world" --max-tokens 32
./build-mixtral/piperlm ppl "$MODEL" 512 data/text.txt
./build-mixtral/piperlm latency "$MODEL" 512 8 data/text.txt
```

安装 Python 的 `datasets` 后，可运行 `python tools/benchmark.py "$MODEL" data/test.arrow --build build-mixtral`。
