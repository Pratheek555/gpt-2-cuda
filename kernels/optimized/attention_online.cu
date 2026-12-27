#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 2 (YOUR TURN - Turing sm_75 Optimization): Single-Pass Online-Softmax Causal Attention
 * --------------------------------------------------------------------------------------------
 * Eliminates reading/writing the O(H * T^2) `att_scores_scratch` global buffer!
 *
 * sm_75 Design (1 Warp = 32 threads per `(head h, query token t)` pair, D = 64):
 *   - Since `head_dim = 64` and `warpSize = 32`, each lane `lane = threadIdx.x % 32` owns
 *     EXACTLY 2 dimensions: `d0 = 2 * lane` and `d1 = 2 * lane + 1` (or `float2`)!
 *   - Load query into registers once:
 *       float q0 = Q[d0], q1 = Q[d1];
 *   - Maintain running online-softmax state in registers per lane:
 *       float m_prev = -INFINITY;   // running max score
 *       float l_prev = 0.0f;        // running sum of exp(score - m)
 *       float o0 = 0.0f, o1 = 0.0f; // running unnormalized output accumulators for d0, d1
 *   - Loop `k_pos` from `0` to `pos_offset + t`:
 *       1. Dot product: `float partial = q0 * K_cache[k_pos, d0] + q1 * K_cache[k_pos, d1];`
 *          Reduce `partial` across all 32 lanes with `__shfl_xor_sync(0xffffffff, partial, mask)`
 *          so EVERY lane gets the full `score = partial * (1.0f / 8.0f)`!
 *       2. Online Softmax Update (Milakov & Gimelshein 2018 / FlashAttention):
 *            float m_new = fmaxf(m_prev, score);
 *            float alpha = expf(m_prev - m_new);
 *            float p     = expf(score  - m_new);
 *            l_prev      = l_prev * alpha + p;
 *            o0          = o0 * alpha + p * V_cache[k_pos, d0];
 *            o1          = o1 * alpha + p * V_cache[k_pos, d1];
 *            m_prev      = m_new;
 *   - Final normalize & coalesced store:
 *       att_out[t*C + h*D + d0] = o0 / l_prev;
 *       att_out[t*C + h*D + d1] = o1 / l_prev;
 */

__global__ void kv_cache_append_vec_kernel(
    float* __restrict__ layer_k_cache,
    float* __restrict__ layer_v_cache,
    const float* __restrict__ qkv,
    int T,
    int pos_offset,
    int max_seq_len,
    int H,
    int D
) {
    // TODO(you): Coalesced copy of K and V from qkv [T, 3*C] into head-major KV cache [H, max_seq_len, D]
    (void)layer_k_cache; (void)layer_v_cache; (void)qkv;
    (void)T; (void)pos_offset; (void)max_seq_len; (void)H; (void)D;
}

__global__ void causal_mha_online_warp_kernel(
    float* __restrict__ att_out,
    const float* __restrict__ qkv,
    const float* __restrict__ layer_k_cache,
    const float* __restrict__ layer_v_cache,
    int T,
    int pos_offset,
    int max_seq_len,
    int H,
    int D
) {
    // TODO(you): Implement 1-warp-per-(head, query_t) online softmax over [0 .. pos_offset + t]
    (void)att_out; (void)qkv; (void)layer_k_cache; (void)layer_v_cache;
    (void)T; (void)pos_offset; (void)max_seq_len; (void)H; (void)D;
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
    (void)att_scores_scratch; // Not needed by online-softmax kernel!
    int C = num_heads * head_dim;
    int append_threads = 256;
    int append_blocks = CEIL_DIV(T * C, append_threads);
    kv_cache_append_vec_kernel<<<append_blocks, append_threads, 0, stream>>>(
        layer_k_cache, layer_v_cache, qkv, T, pos_offset, max_seq_len, num_heads, head_dim
    );
    CUDA_CHECK(cudaGetLastError());

    dim3 blocks(num_heads, T);
    dim3 threads(32); // 1 warp per (head, query_t)
    causal_mha_online_warp_kernel<<<blocks, threads, 0, stream>>>(
        att_out, qkv, layer_k_cache, layer_v_cache,
        T, pos_offset, max_seq_len, num_heads, head_dim
    );
    CUDA_CHECK(cudaGetLastError());
}
