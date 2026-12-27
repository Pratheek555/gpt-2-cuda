#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 2 (YOUR TURN - Turing sm_75 Optimization): Warp-Shuffle LayerNorm
 * -----------------------------------------------------------------------
 * Why Naive LayerNorm is slow on GTX 1650:
 *   Launching 1 thread per token leaves 31/32 warp lanes idle and issues uncoalesced
 *   strided reads across rows! During T=1 decode, only 1 thread on the entire GPU works!
 *
 * sm_75 Design (1 Block or 1 Warp per Token Row, C = 768):
 *   - Notice 768 = 32 lanes * 24 floats (or 6 float4s per lane!).
 *   - Assign 1 warp (32 threads) or 8 warps (256 threads) per token `t = blockIdx.x`.
 *   - Load `float4` chunks of `inp[t, :]` into registers so you NEVER re-read global memory!
 *   - Accumulate thread-local `sum_x` and `sum_x2` (since Var(X) = E[X^2] - E[X]^2, or Welford).
 *   - Reduce across warp lanes in 5 register-only steps:
 *       for (int offset = 16; offset > 0; offset >>= 1) {
 *           sum_x  += __shfl_down_sync(0xffffffff, sum_x, offset);
 *           sum_x2 += __shfl_down_sync(0xffffffff, sum_x2, offset);
 *       }
 *   - Broadcast `mean` and `inv_std = rsqrtf(var + eps)` with `__shfl_sync(0xffffffff, val, 0)`.
 *   - Write normalized & affine-scaled `float4` directly to `out[t, :]`.
 */
__global__ void layernorm_warp_kernel(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int C,
    float eps
) {
    // TODO(you): Implement warp-shuffle + float4 register-cached LayerNorm for C=768
    (void)out; (void)inp; (void)weight; (void)bias; (void)T; (void)C; (void)eps;
}

extern "C" void launch_layernorm(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int C,
    float eps,
    cudaStream_t stream
) {
    // 1 block of 32 threads (1 warp) or 256 threads per token row
    dim3 blocks(T);
    dim3 threads(32);
    layernorm_warp_kernel<<<blocks, threads, 0, stream>>>(
        out, inp, weight, bias, T, C, eps
    );
    CUDA_CHECK(cudaGetLastError());
}
