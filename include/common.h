#ifndef GPT2_COMMON_H
#define GPT2_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,     \
                    cudaGetErrorString(err__));                                 \
            cudaDeviceReset();                                                  \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

static inline double host_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

typedef struct {
    cudaEvent_t start;
    cudaEvent_t stop;
} GpuTimer;

static inline void gpu_timer_init(GpuTimer* t) {
    CUDA_CHECK(cudaEventCreate(&t->start));
    CUDA_CHECK(cudaEventCreate(&t->stop));
}

static inline void gpu_timer_start(GpuTimer* t, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(t->start, stream));
}

static inline float gpu_timer_stop_ms(GpuTimer* t, cudaStream_t stream) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(t->stop, stream));
    CUDA_CHECK(cudaEventSynchronize(t->stop));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t->start, t->stop));
    return ms;
}

static inline void gpu_timer_destroy(GpuTimer* t) {
    CUDA_CHECK(cudaEventDestroy(t->start));
    CUDA_CHECK(cudaEventDestroy(t->stop));
}

#endif // GPT2_COMMON_H
