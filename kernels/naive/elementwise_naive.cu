#include "common.h"
#include "kernels.cuh"
#define sqrt_2_over_pi 0.7978845608028654

/**
 * PHASE 1 (YOUR TURN): Elementwise GELU & Residual Add Kernels
 * ------------------------------------------------------------
 * Reference: Port directly from transformer_inference/csrc/inference/kernels/activation_fwd.cu
 *            and elementwise_fwd.cu!
 *
 * GPT-2 Exact NewGELU Formula:
 *   sqrt_2_over_pi = 0.7978845608028654f
 *   out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + 0.044715f * x * x * x)))
 *
 * Residual Add:
 *   out[i] = a[i] + b[i]
 */
__global__ void gelu_naive_kernel(float* out, const float* inp, int N) {
    // TODO(you): Compute idx, check idx < N, evaluate tanh-approx GELU
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx < N){
        out[idx] = 0.5f * inp[idx] * (1.0f + tanhf(sqrt_2_over_pi * (inp[idx] + 0.044715f * pow(inp[idx], 3))));
    }
    (void)out; (void)inp; (void)N;
}

__global__ void residual_add_naive_kernel(float* out, const float* a, const float* b, int N) {
    // TODO(you): Compute idx, check idx < N, out[idx] = a[idx] + b[idx]
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if(idx < N){
        out[idx] = a[idx] + b[idx];
    }
    (void)out; (void)a; (void)b; (void)N;
}

extern "C" void launch_gelu(float* out, const float* inp, int N, cudaStream_t stream) {
    int threads = 256;
    int blocks = CEIL_DIV(N, threads);
    gelu_naive_kernel<<<blocks, threads, 0, stream>>>(out, inp, N);
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void launch_residual_add(float* out, const float* a, const float* b, int N, cudaStream_t stream) {
    int threads = 256;
    int blocks = CEIL_DIV(N, threads);
    residual_add_naive_kernel<<<blocks, threads, 0, stream>>>(out, a, b, N);
    CUDA_CHECK(cudaGetLastError());
}
