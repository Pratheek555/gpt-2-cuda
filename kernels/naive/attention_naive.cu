#include "common.h"
#include "kernels.cuh"
#include <math_constants.h>

/**
 * PHASE 1 (YOUR TURN): Causal Multi-Head Self-Attention with Head-Major KV Cache
 * ------------------------------------------------------------------------------
 * Inputs:
 *   qkv           : [T, 3 * C] where C = num_heads * head_dim (12 * 64 = 768).
 *                   For token t, row `qkv + t * 3 * C` contains:
 *                     Q_t : [0 .. C-1]       -> head h is at offset h * D
 *                     K_t : [C .. 2*C-1]     -> head h is at offset C + h * D
 *                     V_t : [2*C .. 3*C-1]   -> head h is at offset 2*C + h * D
 *   layer_k_cache : [H, max_seq_len, D] for the current layer
 *   layer_v_cache : [H, max_seq_len, D] for the current layer
 *   att_scores    : [H, max_seq_len, max_seq_len] scratch buffer
 *   att_out       : [T, C] concatenated output (token t, head h, dim d -> att_out[t*C + h*D + d])
 *
 * Recommended 2-Kernel Split for Cleanliness & Easy Debugging:
 *   Kernel A (`kv_cache_append_kernel`):
 *     For t in [0, T), h in [0, H), d in [0, D):
 *       int cache_pos = pos_offset + t;
 *       layer_k_cache[(h * max_seq_len + cache_pos) * D + d] = qkv[t * 3*C + C + h*D + d];
 *       layer_v_cache[(h * max_seq_len + cache_pos) * D + d] = qkv[t * 3*C + 2*C + h*D + d];
 *
 *   Kernel B (`causal_mha_naive_kernel`):
 *     For each (head h in [0, H), query step t in [0, T)):
 *       int causal_len = pos_offset + t + 1;  // attend only to k_pos in [0 .. pos_offset + t]
 *       float scale = 1.0f / sqrtf((float)D); // 1/8 = 0.125f for D=64
 *       1. Compute scores[k_pos] = scale * dot(Q[t, h, :], K_cache[h, k_pos, :])  for k_pos in [0, causal_len)
 *       2. Numerically stable softmax over scores[0 .. causal_len - 1] (subtract max, expf, divide by sum)
 *       3. Weighted sum: att_out[t*C + h*D + d] = sum_{k_pos=0..causal_len-1} prob[k_pos] * V_cache[h, k_pos, d]
 */

__global__ void kv_cache_append_kernel(
    float* layer_k_cache,
    float* layer_v_cache,
    const float* qkv,
    int T,
    int pos_offset,
    int max_seq_len,
    int H,
    int D
) {
    int C = H * D;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) {
        return;
    }

    int t = idx / C;
    int within_token = idx % C;
    int h = within_token / D;
    int d = within_token % D;
    int cache_pos = pos_offset + t;
    int cache_index = (h * max_seq_len + cache_pos) * D + d;
    const float* qkv_row = qkv + t * (3 * C);

    layer_k_cache[cache_index] = qkv_row[C + within_token];
    layer_v_cache[cache_index] = qkv_row[2 * C + within_token];
}

__global__ void causal_mha_naive_kernel(
    float* att_out,
    float* att_scores_scratch,
    const float* qkv,
    const float* layer_k_cache,
    const float* layer_v_cache,
    int pos_offset,
    int max_seq_len,
    int H,
    int D
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int C = H * D;
    int visible = pos_offset + t + 1;
    float scale = 1.0f / sqrtf((float)D);

    const float* q = qkv + t * (3 * C) + h * D;
    const float* keys = layer_k_cache + h * max_seq_len * D;
    const float* values = layer_v_cache + h * max_seq_len * D;
    float* scores = att_scores_scratch + (h * max_seq_len + t) * max_seq_len;
    float* out = att_out + t * C + h * D;

    float max_score = -CUDART_INF_F;
    for (int p = 0; p < visible; ++p) {
        const float* k = keys + p * D;
        float dot = 0.0f;
        for (int d = 0; d < D; ++d) {
            dot += q[d] * k[d];
        }
        scores[p] = dot * scale;
        max_score = fmaxf(max_score, scores[p]);
    }

    float sum_exp = 0.0f;
    for (int p = 0; p < visible; ++p) {
        scores[p] = expf(scores[p] - max_score);
        sum_exp += scores[p];
    }
    for (int p = 0; p < visible; ++p) {
        scores[p] /= sum_exp;
    }

    for (int d = 0; d < D; ++d) {
        float sum = 0.0f;
        for (int p = 0; p < visible; ++p) {
            sum += scores[p] * values[p * D + d];
        }
        out[d] = sum;
    }
}

extern "C" void launch_causal_attention(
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
) {
    int C = num_heads * head_dim;
    int append_threads = 256;
    int append_blocks = CEIL_DIV(T * C, append_threads);
    kv_cache_append_kernel<<<append_blocks, append_threads, 0, stream>>>(
        layer_k_cache, layer_v_cache, qkv, T, pos_offset, max_seq_len, num_heads, head_dim
    );
    CUDA_CHECK(cudaGetLastError());

    dim3 mha_blocks(num_heads, T);
    dim3 mha_threads(1);
    causal_mha_naive_kernel<<<mha_blocks, mha_threads, 0, stream>>>(
        att_out, att_scores_scratch, qkv, layer_k_cache, layer_v_cache,
        pos_offset, max_seq_len, num_heads, head_dim
    );
    CUDA_CHECK(cudaGetLastError());
}
