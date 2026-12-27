#ifndef GPT2_KERNELS_CUH
#define GPT2_KERNELS_CUH

#include <cuda_runtime.h>
#include "gpt2_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Kernel Dispatch Interface
 * -------------------------
 * Compile with -DUSE_OPTIMIZED_KERNELS=0 (default: KERNEL_MODE=naive) to link
 * against kernels/naive/<name>.cu, or -DUSE_OPTIMIZED_KERNELS=1 (KERNEL_MODE=optimized)
 * to link against kernels/optimized/<name>.cu.
 *
 * Both implementations expose these exact launch functions so src/gpt2.cu and
 * tests/test_gpt2.cu work identically across Phase 1 (Naive) and Phase 2 (sm_75 Opt)!
 */

// 1. Token + Positional Embedding:
//    out[t, c] = wte[d_tokens[t], c] + wpe[pos_offset + t, c]   for t in [0, T), c in [0, C)
void launch_embedding(
    float* out,
    const int* d_tokens,
    const float* wte,
    const float* wpe,
    int T,
    int C,
    int pos_offset,
    cudaStream_t stream
);

// 2. Layer Normalization:
//    out[t, c] = ((inp[t, c] - mean_t) / sqrt(var_t + eps)) * weight[c] + bias[c]
void launch_layernorm(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int C,
    float eps,
    cudaStream_t stream
);

// 3. Linear Projection (Dispatches GEMM when T > 1, GEMV when T == 1):
//    out[t, o] = (bias ? bias[o] : 0.0f) + sum_{i=0..in_features-1} inp[t, i] * weight[o, i]
//    Shapes: inp [T, in_features], weight [out_features, in_features], bias [out_features] or NULL, out [T, out_features]
void launch_linear(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int in_features,
    int out_features,
    cudaStream_t stream
);

// 4. Causal Multi-Head Self-Attention with Head-Major KV Cache:
//    - Unpacks qkv [T, 3*C] -> Q [T, H, D], writes K, V into layer's kv_cache at [pos_offset .. pos_offset+T-1]
//    - Attends over cached positions [0 .. pos_offset + t] for each query token t in [0 .. T-1]
//    - Writes concatenated heads [T, C] to att_out
void launch_causal_attention(
    float* att_out,
    float* att_scores_scratch,
    const float* qkv,
    float* layer_k_cache,
    float* layer_v_cache,
    int T,
    int pos_offset,
    int max_seq_len,
    int num_heads,
    int head_dim,
    cudaStream_t stream
);

// 5. GELU Activation (GPT-2 tanh approximation):
//    out[i] = 0.5f * x * (1.0f + tanhf(sqrt(2/pi) * (x + 0.044715f * x^3)))
void launch_gelu(
    float* out,
    const float* inp,
    int N,
    cudaStream_t stream
);

// 6. Residual Elementwise Add:
//    out[i] = a[i] + b[i]
void launch_residual_add(
    float* out,
    const float* a,
    const float* b,
    int N,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif // GPT2_KERNELS_CUH
