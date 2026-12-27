#include <iostream>
#include <string>
#include <vector>
#include <cstdlib>

#include <model/Model.hpp>
#include <tokenizer/Tokenizer.hpp>
#include <backend/Backend.hpp>
#include <engine/KVCache.hpp>
#include <RuntimeState.hpp>
#include <utils/utils.hpp>
#include <hip/hip_runtime.h>

int main(int argc, char **argv)
{
  if (argc < 2 || !*argv[1]) {
      std::cerr << "Usage: " << argv[0] << " MODEL_DIR [options]\n";
      return 2;
  }
  const char *model_path = argv[1];
  int max_context_len = (argc >= 3) ? std::atoi(argv[2]) : 512;
  std::string prompt = (argc >= 4) ? argv[3] : "Hello World";

  if (max_context_len <= 0) return 2;
  print_hip_devices();

  std::cout << "[INFO] Loading model from: " << model_path << std::endl;
  Model model(model_path);
  const auto &cfg = model.config();

  Tokenizer tokenizer(std::string(model_path) + "/tokenizer.json");
  Backend backend;

  for (int dev = 0; dev < 2; ++dev)
  {
    HIP_CALL(hipSetDevice(dev));
    backend.ensure_rope(dev, cfg.head_dim, cfg.context_len, cfg.rope_theta, 0);
  }

  std::array<RuntimeState, 2> rts;

  HIP_CALL(hipSetDevice(0));
  rts[0].allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, 1);

  HIP_CALL(hipSetDevice(1));
  rts[1].allocate(cfg, cfg.n_heads / 2, cfg.n_kv_heads / 2, 1);

  HIP_CALL(hipSetDevice(0));
  KVCache kv0(max_context_len, cfg.head_dim, cfg.n_kv_heads / 2, cfg.n_layers, 1);
  HIP_CALL(hipSetDevice(1));
  KVCache kv1(max_context_len, cfg.head_dim, cfg.n_kv_heads / 2, cfg.n_layers, 1);
  std::array<KVCache, 2> kv_caches = {std::move(kv0), std::move(kv1)};

  {
    auto ids_dbg = tokenizer.encode(prompt);
    std::cerr << "[TOK] raw ids:";
    for (int id : ids_dbg)
      std::cerr << " " << id;
    std::cerr << "\n";
  }

  std::vector<int> ids = tokenizer.encode(prompt);
  if (ids.empty() || ids.front() != cfg.bos_token_id)
    ids.insert(ids.begin(), cfg.bos_token_id);
  if ((int)ids.size() > max_context_len)
    ids.resize(max_context_len);

  std::cout << "[TOKENIZE] total=" << ids.size() << "\n";
  for (size_t i = 0; i < ids.size(); ++i)
  {
    std::string piece = tokenizer.decode({ids[i]});
    std::cout << " pos=" << i
              << " id=" << ids[i]
              << " str=\"" << piece << "\"\n";
  }

  HIP_CALL(hipSetDevice(0));
  rts[0].reset_prompt(0);
  HIP_CALL(hipSetDevice(1));
  rts[1].reset_prompt(0);

  std::cout << "[INFO] Prefill tokens: " << ids.size() << std::endl;

  for (size_t t = 0; t < ids.size(); ++t)
  {
    const int token_ids[1] = {ids[t]};
    const int prompt_idx[1] = {0};
    const int batch_size = 1;

    model.forward(token_ids,
                  batch_size,
                  rts,
                  kv_caches,
                  backend);
  }

  HIP_CALL(hipDeviceSynchronize());
  std::cout << "[INFO] Done." << std::endl;

  // HIP_CALL(hipSetDevice(0));
  // rts[0].release();
  // HIP_CALL(hipSetDevice(1));
  // rts[1].release();
  return 0;
}