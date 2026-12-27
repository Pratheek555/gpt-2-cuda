#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 2 (YOUR TURN - Turing sm_75 Optimization): Vectorized float4 GELU & Residual Add
 * --------------------------------------------------------------------------------------
 * All hidden dimensions in GPT-2 124M (C = 768, 4*C = 3072) are divisible by 4, so every
 * thread can issue single 128-bit `LDG.E.128` / `STG.E.128` (`float4`) memory transactions.
 */
__device__ __forceinline__ float gpt2_gelu_scalar(float x) {
    const float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

__global__ void gelu_vec4_kernel(float* __restrict__ out, const float* __restrict__ inp, int N4) {
    // TODO(you): Reinterpret inp and out as float4*, apply gpt2_gelu_scalar to .x, .y, .z, .w
    (void)out; (void)inp; (void)N4;
}

__global__ void residual_add_vec4_kernel(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int N4
) {
    // TODO(you): Reinterpret a, b, out as float4*, compute component-wise sum and store float4
    (void)out; (void)a; (void)b; (void)N4;
}

extern "C" void launch_gelu(float* out, const float* inp, int N, cudaStream_t stream) {
    int N4 = N / 4;
    int threads = 256;
    int blocks = CEIL_DIV(N4, threads);
    gelu_vec4_kernel<<<blocks, threads, 0, stream>>>(out, inp, N4);
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void launch_residual_add(float* out, const float* a, const float* b, int N, cudaStream_t stream) {
    int N4 = N / 4;
    int threads = 256;
    int blocks = CEIL_DIV(N4, threads);
    residual_add_vec4_kernel<<<blocks, threads, 0, stream>>>(out, a, b, N4);
    CUDA_CHECK(cudaGetLastError());
}
