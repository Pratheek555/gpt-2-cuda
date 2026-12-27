#include "sampler.h"
#include <stdlib.h>
#include <math.h>

typedef struct {
    int   id;
    float prob;
} TokenProb;

static uint32_t random_u32(uint64_t* state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (uint32_t)((*state * 0x2545F4914F6CDD1DULL) >> 32);
}

static float random_f32(uint64_t* state) {
    return (random_u32(state) >> 8) / 16777216.0f;
}

static int compare_prob_desc(const void* a, const void* b) {
    float pa = ((const TokenProb*)a)->prob;
    float pb = ((const TokenProb*)b)->prob;
    return (pa < pb) ? 1 : (pa > pb ? -1 : 0);
}

void sampler_init(Sampler* s, float temperature, int top_k, float top_p, uint64_t seed) {
    s->temperature = temperature;
    s->top_k       = top_k;
    s->top_p       = top_p;
    s->rng_state   = (seed == 0) ? 1337ULL : seed;
}

int sampler_sample(Sampler* s, const float* logits, int vocab_size) {
    if (s->temperature <= 0.0f) {
        int best_id = 0;
        float best_val = logits[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = i;
            }
        }
        return best_id;
    }

    float max_logit = logits[0];
    for (int i = 1; i < vocab_size; i++) {
        if (logits[i] > max_logit) max_logit = logits[i];
    }

    TokenProb* candidates = (TokenProb*)malloc((size_t)vocab_size * sizeof(TokenProb));
    float inv_temp = 1.0f / s->temperature;
    float sum = 0.0f;
    for (int i = 0; i < vocab_size; i++) {
        float p = expf((logits[i] - max_logit) * inv_temp);
        candidates[i].id = i;
        candidates[i].prob = p;
        sum += p;
    }
    for (int i = 0; i < vocab_size; i++) {
        candidates[i].prob /= sum;
    }

    int limit = vocab_size;
    if ((s->top_k > 0 && s->top_k < vocab_size) || (s->top_p > 0.0f && s->top_p < 1.0f)) {
        qsort(candidates, (size_t)vocab_size, sizeof(TokenProb), compare_prob_desc);
        if (s->top_k > 0 && s->top_k < limit) {
            limit = s->top_k;
        }
        if (s->top_p > 0.0f && s->top_p < 1.0f) {
            float cum = 0.0f;
            for (int i = 0; i < limit; i++) {
                cum += candidates[i].prob;
                if (cum >= s->top_p) {
                    limit = i + 1;
                    break;
                }
            }
        }
    }

    float renorm = 0.0f;
    for (int i = 0; i < limit; i++) renorm += candidates[i].prob;

    float coin = random_f32(&s->rng_state) * renorm;
    float cdf = 0.0f;
    int chosen = candidates[limit - 1].id;
    for (int i = 0; i < limit; i++) {
        cdf += candidates[i].prob;
        if (coin <= cdf) {
            chosen = candidates[i].id;
            break;
        }
    }

    free(candidates);
    return chosen;
}
