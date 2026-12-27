#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 1 (YOUR TURN): Naive Linear Projection (GEMM for T > 1, GEMV for T == 1)
 * ------------------------------------------------------------------------------
 * Reference: Adapt from transformer_inference/csrc/inference/kernels/{matmul_fwd.cu, gemv_fwd.cu}
 *
 * IMPORTANT WEIGHT LAYOUT:
 *   scripts/export_gpt2.py transposes GPT-2 Conv1D weights so `weight` has shape:
 *     weight : [out_features, in_features]  (row-major!)
 *     inp    : [T, in_features]
 *     bias   : [out_features] or NULL (NULL is used by tied `lm_head`!)
 *     out    : [T, out_features]
 *
 * Math:
 *   For t in [0, T), o in [0, out_features):
 *     float acc = (bias != NULL) ? bias[o] : 0.0f;
 *     for (int i = 0; i < in_features; i++) {
 *         acc += inp[t * in_features + i] * weight[o * in_features + i];
 *     }
 *     out[t * out_features + o] = acc;
 */
__global__ void linear_gemm_naive_kernel(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int in_features,
    int out_features
) {
    // TODO(you): Map 2D thread (o = col, t = row), compute dot product + optional bias
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // so we are doing affine trasnformation of inp * weight + bias
    // weights are already transposed so don't have to worry about that
    if(row < T && col < out_features ){
        float acc = (bias != NULL) ? bias[col] : 0.0f;
        for(int i  = 0; i < in_features; i++){
            acc += inp[row * in_features + i] * weight[col * in_features + i];
        }
        out[row * out_features + col] = acc; 
    }
    (void)out; (void)inp; (void)weight; (void)bias; (void)T; (void)in_features; (void)out_features;
}

__global__ void linear_gemv_naive_kernel(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int in_features,
    int out_features
) {
    // TODO(you): Specialize for T == 1 decode: 1 thread per output feature o in [0, out_features)
    int idx = blockIdx.x  * blockDim.x + threadIdx.x;

    if(idx < out_features){
        float acc = (bias != NULL) ? bias[idx] : 0.0f;
        for(int i = 0; i < in_features; i++){
            acc += inp[0 * in_features + i] * weight[idx * in_features + i];
        }
        out[idx] = acc;
    }
    (void)out; (void)inp; (void)weight; (void)bias; (void)in_features; (void)out_features;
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
        int threads = 256;
        int blocks = CEIL_DIV(out_features, threads);
        linear_gemv_naive_kernel<<<blocks, threads, 0, stream>>>(
            out, inp, weight, bias, in_features, out_features
        );
    } else {
        dim3 threads(16, 16);
        dim3 blocks(CEIL_DIV(out_features, threads.x), CEIL_DIV(T, threads.y));
        linear_gemm_naive_kernel<<<blocks, threads, 0, stream>>>(
            out, inp, weight, bias, T, in_features, out_features
        );
    }
    CUDA_CHECK(cudaGetLastError());
}
