#include "common.h"
#include "kernels.cuh"

// Forward declaration of the T=1 warp-GEMV launcher defined in gemv_warp.cu
extern "C" void launch_gemv_warp(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int in_features,
    int out_features,
    cudaStream_t stream
);

/**
 * PHASE 2 (YOUR TURN - Turing sm_75 Optimization): Shared-Memory Tiled GEMM (Prefill T > 1)
 * -----------------------------------------------------------------------------------------
 * Computes: out[T, O] = inp[T, I] * weight[O, I]^T + bias[O]
 *
 * sm_75 Shared-Memory Tiling Strategy (TILE = 32):
 *   -GTX 1650 has up to 64 KB shared memory per SM; two 32x33 FP32 tiles use only 8.4 KB,
 *    allowing multiple 32x32 thread-blocks (1024 threads or 16x16=256 w/ 2x2 micro-tiles) per SM!
 *   - Bank-Conflict Padding: Declare `__shared__ float As[32][33]; __shared__ float Bs[32][33];`
 *     so column/transposed accesses stride by 33 floats instead of 32 (avoiding 32-way bank conflicts).
 *   - Loop `tile_k` over `in_features` in steps of 32:
 *       1. Cooperatively load `As[ty][tx] = inp[(row_t) * I + (tile_k + tx)]` (0 if out-of-bounds)
 *       2. Cooperatively load `Bs[ty][tx] = weight[(col_o_base + ty) * I + (tile_k + tx)]`
 *          (Notice BOTH loads are 100% coalesced along `tx` because `weight` is `[O, I]`!)
 *       3. `__syncthreads();`
 *       4. Accumulate `acc += As[ty][k] * Bs[tx][k]` for `k = 0..31`
 *       5. `__syncthreads();`
 *   - Fuse bias epilogue: `out[row_t * O + col_o] = acc + (bias ? bias[col_o] : 0.0f)`.
 */
#define GEMM_TILE 32

__global__ void gemm_tiled_sm75_kernel(
    float* __restrict__ out,
    const float* __restrict__ inp,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int T,
    int in_features,
    int out_features
) {
    // TODO(you): Implement 32x32 shared-memory tiled GEMM with [32][33] padding + fused bias
    (void)out; (void)inp; (void)weight; (void)bias; (void)T; (void)in_features; (void)out_features;
}

extern "C" void launch_linear(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int in_features,
    int out_features,
    cudaStream_t stream
) {
    if (T == 1) {
        launch_gemv_warp(out, inp, weight, bias, in_features, out_features, stream);
    } else {
        dim3 threads(GEMM_TILE, GEMM_TILE);
        dim3 blocks(CEIL_DIV(out_features, GEMM_TILE), CEIL_DIV(T, GEMM_TILE));
        gemm_tiled_sm75_kernel<<<blocks, threads, 0, stream>>>(
            out, inp, weight, bias, T, in_features, out_features
        );
        CUDA_CHECK(cudaGetLastError());
    }
}
