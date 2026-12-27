#include <utils/utils.hpp>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>

void launch_attention_fused_batched(
    int B,              // batch_size
    int H_loc,          // 本卡自注意力头数
    int KVH_loc,        // 本卡KV头数
    int head_dim,       // Dh
    int kv_mul,         // = H_loc / KVH_loc
    int T,              // 缓存最大长度(列数)
    int seq_len,        // 本次有效长度(<=T)
    const bf16 *Q,      // [batch_size,H_loc,head_dim]
    float *S,           // [batch_size,H_loc,T] 作为工作区(logits/probs)
    bf16 *O,            // [batch_size,H_loc,head_dim]
    const bf16 *K_base, // [batch_size,KVH_loc,T,head_dim]
    const bf16 *V_base, // [batch_size,KVH_loc,T,head_dim]
    hipStream_t stream);
