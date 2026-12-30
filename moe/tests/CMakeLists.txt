foreach(name IN ITEMS attention axpy batched_gemm_tp2 buz d2d device device_ptr_ctr
    fused_mm kvcache mm rccl_rmsnorm rope row_mm swiglu tensor tokenizer)
  add_executable(test_${name} test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE PiperLM::moe)
endforeach()
