#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 2 (YOUR TURN - BIGGEST DECODE SPEEDUP): Coalesced Vectorized Warp-Per-Row GEMV (T == 1)
 * ---------------------------------------------------------------------------------------------
 * Why this kernel defines your tokens/sec on GTX 1650:
 *   During single-token autoregressive decode (T == 1), ~95% of bytes moved from GDDR5/GDDR6
 *   VRAM are weight matrices in GEMV:
 *     - QKV:      [2304, 768]
 *     - AttProj:  [768,  768]
 *     - MLP FC:   [3072, 768]
 *     - MLP Proj: [768,  3072]
 *     - LM Head:  [50304, 768]
 *
 * Notice `in_features` is ALWAYS 768 or 3072 (multiples of 128 floats = 32 lanes * float4)!
 *
 * sm_75 Design (WARPS_PER_BLOCK = 8 -> 256 threads/block, 1 warp computes 1 output row `o`):
 *   1. Cache `inp[0 .. in_features-1]` into `__shared__ float s_x[3072]` cooperatively using `float4`
 *      so all 8 warps in the block reuse `s_x` from fast on-chip SRAM instead of global memory.
 *   2. Compute `warp_id = threadIdx.x / 32`, `lane = threadIdx.x % 32`,
 *      `row_o = blockIdx.x * WARPS_PER_BLOCK + warp_id`.
 *   3. Cast row pointer `const float4* w_vec4 = reinterpret_cast<const float4*>(weight + row_o * in_features)`
 *      and `const float4* x_vec4 = reinterpret_cast<const float4*>(s_x)`.
 *   4. Stride across `in_features / 4` by 32:
 *        for (int idx4 = lane; idx4 < in_features / 4; idx4 += 32) {
 *            float4 w = w_vec4[idx4];   // 128-bit coalesced load across warp!
 *            float4 x = x_vec4[idx4];
 *            acc += w.x*x.x + w.y*x.y + w.z*x.z + w.w*x.w;
 *        }
 *   5. Warp-shuffle reduction across the 32 lanes (`__shfl_down_sync`), lane 0 writes
 *      `out[row_o] = acc + (bias ? bias[row_o] : 0.0f)`.
 */
#define GEMV_WARPS_PER_BLOCK 8

__global__ void gemv_warp_vec4_kernel(
    float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int in_features,
    int out_features
) {
    // TODO(you): Implement shared-mem cached x + float4 warp-per-row GEMV + __shfl_down_sync reduction
    (void)out; (void)inp; (void)weight; (void)bias; (void)in_features; (void)out_features;
}

extern "C" void launch_gemv_warp(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int in_features,
    int out_features,
    cudaStream_t stream
) {
    int threads = GEMV_WARPS_PER_BLOCK * 32; // 256
    int blocks = CEIL_DIV(out_features, GEMV_WARPS_PER_BLOCK);
    size_t smem_bytes = (size_t)in_features * sizeof(float); // 3 KB for 768, 12 KB for 3072
    gemv_warp_vec4_kernel<<<blocks, threads, smem_bytes, stream>>>(
        out, inp, weight, bias, in_features, out_features
    );
    CUDA_CHECK(cudaGetLastError());
}
