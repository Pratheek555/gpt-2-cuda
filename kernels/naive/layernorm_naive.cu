#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 1 (YOUR TURN): Naive Layer Normalization Kernel
 * -----------------------------------------------------
 * Reference: Port directly from your transformer_inference/csrc/inference/kernels/layernorm_fwd.cu!
 *
 * Math for each token row t in [0, T):
 *   1. mean = (1 / C) * sum_{c=0..C-1} inp[t*C + c]
 *   2. var  = (1 / C) * sum_{c=0..C-1} (inp[t*C + c] - mean)^2
 *   3. inv_std = rsqrtf(var + eps)
 *   4. out[t*C + c] = ((inp[t*C + c] - mean) * inv_std) * weight[c] + bias[c]
 *
 * Shapes:
 *   inp    : [T, C]  (C = 768 for GPT-2 124M)
 *   weight : [C]     (gamma)
 *   bias   : [C]     (beta)
 *   out    : [T, C]
 */
__global__ void layernorm_naive_kernel(
    float* out,
    const float* inp,
    const float* weight,
    const float* bias,
    int T,
    int C,
    float eps
) {
    // TODO(you): 1 thread per token row t = blockIdx.x * blockDim.x + threadIdx.x (check t < T)
    int t = blockIdx.x * blockDim.x + threadIdx.x;

    if(t < T){
        // TODO(you): Compute mean, variance, rsqrtf(var + eps), and affine output across c in [0, C)
        float mean = 0.0f;
        float sum  = 0.0f;
        for(int i  = 0; i < C; i++){
            sum += inp[t * C + i];
        }
        mean = sum / C;

        float var_sum = 0.0f;

        for(int i  = 0; i < C; i++){
            var_sum += pow(inp[t * C + i] - mean, 2);
        }

        float var = var_sum / C;

        float inv_std = rsqrtf(var + eps);

        for(int i = 0; i < C; i++){
            out[t * C + i] = ((inp[t*C + i] - mean) * inv_std) * weight[i] + bias[i];
        }


    }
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
    int threads = 32;
    int blocks = CEIL_DIV(T, threads);
    layernorm_naive_kernel<<<blocks, threads, 0, stream>>>(
        out, inp, weight, bias, T, C, eps
    );
    CUDA_CHECK(cudaGetLastError());
}
