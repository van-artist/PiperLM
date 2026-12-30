# Working on PiperLM

Start with the host checks in the README. Keep fixtures small and synthetic.
Do not commit weights, prompts from private datasets or profiler dumps.

## Dependency boundaries

| Layer | Responsibility |
| --- | --- |
| `piper_dense_config`, `piper_moe_config` | Host-only metadata types and JSON loading. No HIP includes. |
| `PiperLM::dense` | Single-device decoder, tokenizer, sampler and DCU kernels in `dense/src`. |
| `PiperLM::moe` | Sharded model, runtime state, KV cache, routing and collective operations in `moe`. |
| CLI | Argument parsing, input and reporting in each main file and `moe/src/cli`. |
| Diagnostics | Device-specific programs in `moe/tests`. CPU regression cases live in `tests`. |

Register translation units explicitly in the owning CMake file. Keep engine
targets independent. Their model formats and runtime state differ. The
vendored JSON header in `moe/include/nlohmann` carries its own MIT notice.

## Before submitting

Run the host suite and any affected device diagnostics. Report which checks
ran. Include HIP version, device model and count, checkpoint revision, prompt
length and batch size when reporting device results. For timing changes,
state whether model loading and warm-up are included. Provide a numerical
comparison when changing kernels.
