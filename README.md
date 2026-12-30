# PiperLM

PiperLM is a C++17 inference project for HIP devices. It contains two independent
engines with separate model formats, tokenizers and memory layouts.

| Target | Workload | Input |
| --- | --- | --- |
| `piper-dense` | Single-device Llama-style text generation | Binary checkpoint and tokenizer |
| `piper-moe` | Two-device Mixtral 8x7B prefill and token inspection | Sharded model directory |
| `cli_ppl`, `cli_latency` | Perplexity and generation latency on two devices | Model directory and one sequence per line |

## Check the project without a GPU

A C++17 compiler and CMake 3.21+ are enough to check the dense header
layout, MoE defaults and invalid attention head counts. No weights are
downloaded. This configuration builds metadata libraries and tests only.

```sh
cmake -S . -B build-host -DPIPER_DENSE=OFF -DPIPER_MOE=OFF
cmake --build build-host -j 2
ctest --test-dir build-host --output-on-failure
```

## Build the HIP engines

Use Linux, CMake 3.21+, hipcc, hipBLAS and hipCUB. The MoE targets also
require RCCL and two compatible devices. Load the HIP toolchain in your shell
so hipcc can find the headers and libraries. Both engines require HIP.

```sh
cmake -S . -B build -DCMAKE_CXX_COMPILER=hipcc -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
```

Alternatively run `make`. Set `-DPIPER_MOE=OFF` for dense only or
`-DPIPER_DENSE=OFF` for MoE only. Enable `-DPIPER_TESTS=ON` to build
the standalone diagnostics in `moe/tests`. Use a fresh build directory
when switching compilers.

The in-tree targets `PiperLM::dense` and `PiperLM::moe` each depend on
their own host configuration library. Pass `-DPIPER_LM_CLI=OFF` to build
without commands. With commands enabled, install them using
`cmake --install build --prefix "$PWD/build/stage"`. Device libraries must
also be available at runtime. See [CONTRIBUTING.md](CONTRIBUTING.md) for
module boundaries and validation requirements.

## Generate text

```sh
./build/piper-dense data/stories110M.bin data/tokenizer.bin "Once upon a time"
```

The third argument can also be a text file with one prompt per line.
The decoder streams tokens and prints aggregate throughput. Inspect the
binary formats with `tools/read_llm.py` and `tools/read_tokenizer.py`.

## Inspect and benchmark Mixtral

Set MODEL to a local directory containing config.json, tokenizer.json,
model.safetensors.index.json and the referenced weight shards. The loader
assumes Mixtral 8x7B tensor names and dimensions. The prefill executable
prints token details and runs a forward pass over the prompt.

```sh
MODEL=data/Mixtral-8x7B-v0.1
./build/piper-moe "$MODEL" 512 "Hello world"
./build/cli_ppl "$MODEL" 512 data/text.txt
./build/cli_latency "$MODEL" 512 8 data/text.txt
```

Here 512 is the context limit and 8 is the maximum latency batch size.
For Arrow datasets, install the Python package `datasets` and run
`python tools/benchmark.py "$MODEL" data/test.arrow`. The script samples
up to five texts with a fixed seed and runs both benchmark commands.
