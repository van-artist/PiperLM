# muduo

## 编译：

CPU-only 平台：

```bash
cmake -S . -B build-cpu -DPIPER_ENABLE_CPU=ON -DPIPER_ENABLE_HIP=OFF
cmake --build build-cpu
```

HIP 平台：

```bash
cmake -S . -B build-hip -DPIPER_ENABLE_CPU=ON -DPIPER_ENABLE_HIP=ON
cmake --build build-hip
```

华为 CANN/NPU 平台：

```bash
cmake -S . -B build-cann -DPIPER_ENABLE_CPU=OFF -DPIPER_ENABLE_HIP=OFF -DPIPER_ENABLE_CANN=ON -DCANN_ROOT=/usr/local/Ascend/ascend-toolkit/latest
cmake --build build-cann
```

## 运行

1. Usage

```bash
./muduo 模型路径 分词器路径 提示词/提示词文件路径 [模型类型] [后端类型]
```

参数说明：

- 模型路径：模型文件的路径。

- 分词器路径：分词器文件的路径。

- 提示词/提示词文件路径：提供给模型的输入提示，可以是一个文本字符串，也可以是包含多个提示词的文件。

- 模型类型（可选）：指定使用的模型类型，如 llama。

- 后端类型（可选）：指定使用的后端，如 hip、cpu 或 cann。

2. 示例

```bash
./muduo data/stories110M.bin data/tokenizer.bin "once upon a time,"
./muduo data/stories110M.bin data/tokenizer.bin data/input_prompt.txt
```

3. 任务提交式运行：最终的评分根据此方式运行输出的吞吐量为准

```bash
sbatch scripts/run_dcu_slurm.sh
```

4. data 部分可以从师大云盘下载：[师大云盘链接](https://pan.bnu.edu.cn/l/t1Yqad)
