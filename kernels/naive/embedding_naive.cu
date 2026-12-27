#include "common.h"
#include "kernels.cuh"

/**
 * PHASE 1 (YOUR TURN): Token + Positional Embedding Kernel
 * --------------------------------------------------------
 * Math:
 *   For token index t in [0, T) and channel c in [0, C):
 *     int tok_id = d_tokens[t];
 *     out[t * C + c] = wte[tok_id * C + c] + wpe[(pos_offset + t) * C + c];
 *
 * Shapes:
 *   d_tokens : [T] (int32 on GPU)
 *   wte      : [Vp, C]
 *   wpe      : [max_seq_len, C]
 *   out      : [T, C]
 *
 * Suggested Launch Config:
 *   1D grid over total elements N = T * C (e.g., threads = 256, blocks = CEIL_DIV(T * C, 256)),
 *   where t = idx / C and c = idx % C.
 */
__global__ void embedding_naive_kernel(
    float* out,
    const int* d_tokens,
    const float* wte,
    const float* wpe,
    int T, // number of tokens being processed at any particular foward pass
    int C, // number of columsn in the embedding d_model
    int pos_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx < T* C){
        int t = idx/C; // tells the row where word present
        int c = idx % C; // tells the column
        out[idx] = wte[d_tokens[t] * C + c] + wpe[(pos_offset + t) * C + c];
    }
    (void)out; (void)d_tokens; (void)wte; (void)wpe; (void)T; (void)C; (void)pos_offset;
}

extern "C" void launch_embedding(
    float* out,
    const int* d_tokens,
    const float* wte,
    const float* wpe,
    int T,
    int C,
    int pos_offset,
    cudaStream_t stream
) {
    int total = T * C;
    int threads = 256;
    int blocks = CEIL_DIV(total, threads);
    embedding_naive_kernel<<<blocks, threads, 0, stream>>>(
        out, d_tokens, wte, wpe, T, C, pos_offset
    );
    CUDA_CHECK(cudaGetLastError());
}
