#ifndef GPT2_SAMPLER_H
#define GPT2_SAMPLER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float    temperature;   // 0.0f = greedy argmax
    int      top_k;         // <= 0 disables top-k filtering (e.g., 40)
    float    top_p;         // >= 1.0f disables nucleus filtering (e.g., 0.9f)
    uint64_t rng_state;     // xorshift64* PRNG state
} Sampler;

void sampler_init(Sampler* s, float temperature, int top_k, float top_p, uint64_t seed);
int  sampler_sample(Sampler* s, const float* logits, int vocab_size);

#ifdef __cplusplus
}
#endif

#endif // GPT2_SAMPLER_H
