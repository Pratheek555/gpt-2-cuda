#ifndef GPT2_TYPES_H
#define GPT2_TYPES_H

#include <stddef.h>
#include <stdint.h>

// Magic header for models/gpt2_124M.bin: "GPT2CUDA" -> 0x47505432, version 1
#define GPT2_BIN_MAGIC   0x47505432
#define GPT2_BIN_VERSION 1
#define GPT2_NUM_LAYERS  12

typedef struct {
    int max_seq_len;        // 1024 for GPT-2 124M
    int vocab_size;         // 50257
    int padded_vocab_size;  // 50304 (divisible by 64 & 4 for float4 / warp loads)
    int num_layers;         // 12
    int num_heads;          // 12
    int channels;           // 768 (head_dim = channels / num_heads = 64)
} GPT2Config;

/**
 * Contiguous GPU parameter pointers mapped onto a single cudaMalloc buffer.
 * NOTE: All linear weights are stored row-major as [out_features, in_features]
 * (transposed from HuggingFace GPT-2 Conv1D) for coalesced GEMV / GEMM!
 */
typedef struct {
    float* wte;                         // [padded_vocab_size, C] (shared with lm_head)
    float* wpe;                         // [max_seq_len, C]
    float* ln1w[GPT2_NUM_LAYERS];       // [C]
    float* ln1b[GPT2_NUM_LAYERS];       // [C]
    float* qkvw[GPT2_NUM_LAYERS];       // [3*C, C]
    float* qkvb[GPT2_NUM_LAYERS];       // [3*C]
    float* attprojw[GPT2_NUM_LAYERS];   // [C, C]
    float* attprojb[GPT2_NUM_LAYERS];   // [C]
    float* ln2w[GPT2_NUM_LAYERS];       // [C]
    float* ln2b[GPT2_NUM_LAYERS];       // [C]
    float* fcw[GPT2_NUM_LAYERS];        // [4*C, C]
    float* fcb[GPT2_NUM_LAYERS];        // [4*C]
    float* fcprojw[GPT2_NUM_LAYERS];    // [C, 4*C]
    float* fcprojb[GPT2_NUM_LAYERS];    // [C]
    float* lnfw;                        // [C]
    float* lnfb;                        // [C]
} ParameterTensors;

/**
 * Head-major KV Cache on GPU:
 *   k_cache: [L, H, max_seq_len, D]
 *   v_cache: [L, H, max_seq_len, D]
 *
 * Offset helper:
 *   kv_offset(l, h, t, d) = (((l * H + h) * max_seq_len + t) * D) + d
 */
typedef struct {
    float* k_cache;         // [L * H * max_seq_len * D]
    float* v_cache;         // [L * H * max_seq_len * D]
    float* memory_base;     // Underlying contiguous cudaMalloc pointer
    size_t num_floats;
    int current_len;        // Number of cached tokens so far
} KVCache;

/**
 * Reusable scratch buffers on GPU sized for max_seq_len (1024).
 * Reused across all 12 transformer layers (no per-layer scratch bloat!).
 */
typedef struct {
    int*   d_tokens;        // [max_seq_len] device input token IDs
    float* x;               // [max_seq_len, C] residual stream
    float* ln_buf;          // [max_seq_len, C] output of LayerNorm
    float* qkv;             // [max_seq_len, 3*C] QKV projection buffer
    float* att_scores;      // [H, max_seq_len, max_seq_len] (used by naive attention)
    float* att_out;         // [max_seq_len, C] multi-head attention concat output
    float* proj_buf;        // [max_seq_len, C] attention / MLP output projection
    float* mlp_fc;          // [max_seq_len, 4*C] MLP up-projection (3072)
    float* mlp_gelu;        // [max_seq_len, 4*C] MLP GELU output
    float* logits;          // [padded_vocab_size] final token logits on GPU
    float* memory_base;     // Underlying contiguous cudaMalloc pointer
    size_t num_floats;
} ActivationTensors;

typedef struct {
    GPT2Config config;
    ParameterTensors params;
    float* params_memory;
    size_t num_parameters;
    KVCache kv_cache;
    ActivationTensors acts;
    float* h_logits;        // Pinned host buffer [padded_vocab_size] for sampling
} GPT2;

// Memory management functions (implemented in src/memory.cu)
size_t gpt2_compute_param_Offsets(const GPT2Config* cfg, ParameterTensors* ptrs, float* base);
void   gpt2_load_weights(GPT2* model, const char* checkpoint_path);
void   gpt2_alloc_state(GPT2* model);
void   gpt2_reset_kv_cache(GPT2* model);
void   gpt2_free(GPT2* model);

// Forward pass (implemented in src/gpt2.cu)
// Runs T tokens starting at pos_offset, updating kv_cache, and writes final token's
// logits [vocab_size] into model->acts.logits (device) and model->h_logits (host).
void   gpt2_forward(GPT2* model, const int* h_tokens, int T, int pos_offset);

#endif // GPT2_TYPES_H
