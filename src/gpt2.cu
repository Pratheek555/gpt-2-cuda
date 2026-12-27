#include "common.h"
#include "gpt2_types.h"
#include "kernels.cuh"
#include "tokenizer.h"
#include "sampler.h"

#ifndef GPT2_LIBRARY_ONLY
#include <iostream>
#include <string>
#include <unistd.h>
#endif

/**
 * Core GPT-2 Forward Pass (Prefill T > 1 AND Incremental Decode T == 1)
 *
 * Flow across 12 Transformer Blocks (Pre-Norm GPT-2 Architecture):
 *   1. x = wte[tokens] + wpe[pos_offset .. pos_offset + T - 1]         [T, C]
 *   2. For layer l = 0 .. 11:
 *        ln_buf   = LayerNorm(x, ln1w[l], ln1b[l])                     [T, C]
 *        qkv      = Linear(ln_buf, qkvw[l], qkvb[l])                   [T, 3*C]
 *        att_out  = CausalAttentionWithKVCache(qkv, K_cache[l], V_cache[l], pos_offset) [T, C]
 *        proj_buf = Linear(att_out, attprojw[l], attprojb[l])          [T, C]
 *        x        = ResidualAdd(x, proj_buf)                           [T, C]
 *
 *        ln_buf   = LayerNorm(x, ln2w[l], ln2b[l])                     [T, C]
 *        mlp_fc   = Linear(ln_buf, fcw[l], fcb[l])                     [T, 4*C]
 *        mlp_gelu = GELU(mlp_fc)                                       [T, 4*C]
 *        proj_buf = Linear(mlp_gelu, fcprojw[l], fcprojb[l])           [T, C]
 *        x        = ResidualAdd(x, proj_buf)                           [T, C]
 *   3. Final token slice only: last_x = x + (T - 1) * C                [1, C]
 *        last_ln  = LayerNorm(last_x, lnfw, lnfb)                      [1, C]
 *        logits   = Linear(last_ln, wte, NULL)                         [1, Vp]
 */
void gpt2_forward(GPT2* model, const int* h_tokens, int T, int pos_offset) {
    const GPT2Config* cfg = &model->config;
    const int L    = cfg->num_layers;
    const int H    = cfg->num_heads;
    const int C    = cfg->channels;
    const int D    = C / H;
    const int maxT = cfg->max_seq_len;
    const int Vp   = cfg->padded_vocab_size;

    if (pos_offset + T > maxT) {
        fprintf(stderr, "Error: Sequence length %d exceeds max_seq_len %d\n", pos_offset + T, maxT);
        exit(EXIT_FAILURE);
    }

    ParameterTensors* p = &model->params;
    ActivationTensors* a = &model->acts;
    cudaStream_t stream = 0;

    // Copy input token IDs [T] to GPU
    CUDA_CHECK(cudaMemcpyAsync(a->d_tokens, h_tokens, (size_t)T * sizeof(int),
                               cudaMemcpyHostToDevice, stream));

    // 1. Token + Position Embeddings -> a->x [T, C]
    launch_embedding(a->x, a->d_tokens, p->wte, p->wpe, T, C, pos_offset, stream);

    // 2. Transformer Decoder Blocks (L = 12)
    size_t layer_kv_stride = (size_t)H * (size_t)maxT * (size_t)D;

    for (int l = 0; l < L; l++) {
        float* layer_k = model->kv_cache.k_cache + (size_t)l * layer_kv_stride;
        float* layer_v = model->kv_cache.v_cache + (size_t)l * layer_kv_stride;

        // --- Multi-Head Self-Attention Sub-block ---
        launch_layernorm(a->ln_buf, a->x, p->ln1w[l], p->ln1b[l], T, C, 1e-5f, stream);
        launch_linear(a->qkv, a->ln_buf, p->qkvw[l], p->qkvb[l], T, C, 3 * C, stream);
        launch_causal_attention(a->att_out, a->att_scores, a->qkv,
                                layer_k, layer_v, T, pos_offset, maxT, H, D, stream);
        launch_linear(a->proj_buf, a->att_out, p->attprojw[l], p->attprojb[l], T, C, C, stream);
        launch_residual_add(a->x, a->x, a->proj_buf, T * C, stream);

        // --- MLP Feed-Forward Sub-block ---
        launch_layernorm(a->ln_buf, a->x, p->ln2w[l], p->ln2b[l], T, C, 1e-5f, stream);
        launch_linear(a->mlp_fc, a->ln_buf, p->fcw[l], p->fcb[l], T, C, 4 * C, stream);
        launch_gelu(a->mlp_gelu, a->mlp_fc, T * 4 * C, stream);
        launch_linear(a->proj_buf, a->mlp_gelu, p->fcprojw[l], p->fcprojb[l], T, 4 * C, C, stream);
        launch_residual_add(a->x, a->x, a->proj_buf, T * C, stream);
    }

    // 3. Final LayerNorm & Tied Weight LM Head ONLY on the last token (T_last = 1)
    const float* last_hidden = a->x + (size_t)(T - 1) * (size_t)C;
    launch_layernorm(a->ln_buf, last_hidden, p->lnfw, p->lnfb, 1, C, 1e-5f, stream);
    launch_linear(a->logits, a->ln_buf, p->wte, NULL, 1, C, Vp, stream);

    // Copy final token logits back to pinned host buffer for sampling
    CUDA_CHECK(cudaMemcpyAsync(model->h_logits, a->logits, (size_t)Vp * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    model->kv_cache.current_len = pos_offset + T;
}

#ifndef GPT2_LIBRARY_ONLY
static void print_usage(const char* prog) {
    printf("Usage: %s [options] [\"prompt text\"]\n", prog);
    printf("  --model <path>      Path to gpt2_124M.bin (default: models/gpt2_124M.bin)\n");
    printf("  --tokenizer <path>  Path to gpt2_tokenizer.bin (default: models/gpt2_tokenizer.bin)\n");
    printf("  --prompt <text>     Input text prompt (otherwise asks in a terminal)\n");
    printf("  --steps <int>       Number of new tokens to generate (default: 64)\n");
    printf("  --temp <float>      Sampling temperature, 0.0 = greedy (default: 0.0)\n");
    printf("  --topk <int>        Top-K sampling cutoff (default: 40)\n");
    printf("  --topp <float>      Top-P nucleus cutoff (default: 1.0)\n");
    printf("  --seed <int>        RNG seed (default: 42)\n");
}

int main(int argc, char** argv) {
    const char* model_path = "models/gpt2_124M.bin";
    const char* tok_path   = "models/gpt2_tokenizer.bin";
    const char* prompt     = nullptr;
    int steps              = 64;
    float temp             = 0.0f;
    int top_k              = 40;
    float top_p            = 1.0f;
    uint64_t seed          = 42;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--tokenizer") == 0 && i + 1 < argc) tok_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--topk") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--topp") == 0 && i + 1 < argc) top_p = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = (uint64_t)atoll(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0) { print_usage(argv[0]); return 0; }
        else if (argv[i][0] != '-' && prompt == nullptr) prompt = argv[i];
        else {
            fprintf(stderr, "Unexpected argument: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }

    std::string terminal_prompt;
    if (prompt == nullptr && isatty(STDIN_FILENO)) {
        std::cout << "Prompt: " << std::flush;
        if (!std::getline(std::cin, terminal_prompt)) {
            return 0;
        }
        if (terminal_prompt.empty()) {
            fprintf(stderr, "Enter a prompt to generate text.\n");
            return EXIT_FAILURE;
        }
        prompt = terminal_prompt.c_str();
    }
    if (prompt == nullptr) {
        prompt = "Alan Turing theorized that computers would one day";
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("[GPU] %s (sm_%d%d, %.0f MiB VRAM, %d SMs)\n",
           prop.name, prop.major, prop.minor,
           prop.totalGlobalMem / (1024.0 * 1024.0), prop.multiProcessorCount);
    printf("[Mode] %s CUDA kernels\n", USE_OPTIMIZED_KERNELS ? "OPTIMIZED (sm_75 warp/tiled)" : "NAIVE");

    GPT2 model;
    gpt2_load_weights(&model, model_path);
    gpt2_alloc_state(&model);

    GPT2Tokenizer tok;
    if (tokenizer_init(&tok, tok_path) != 0) {
        gpt2_free(&model);
        return EXIT_FAILURE;
    }

    int prompt_tokens[1024];
    int prompt_len = tokenizer_encode(&tok, prompt, prompt_tokens, model.config.max_seq_len);
    if (prompt_len <= 0) {
        prompt_tokens[0] = GPT2_EOT_TOKEN;
        prompt_len = 1;
    }

    if (prompt_len + steps > model.config.max_seq_len) {
        steps = model.config.max_seq_len - prompt_len;
    }

    Sampler sampler;
    sampler_init(&sampler, temp, top_k, top_p, seed);

    printf("\n--- Generating (%d prompt tokens + %d new tokens) ---\n", prompt_len, steps);
    for (int i = 0; i < prompt_len; i++) {
        tokenizer_print_token(&tok, prompt_tokens[i]);
    }

    GpuTimer timer;
    gpu_timer_init(&timer);

    // Phase A: Prefill all prompt tokens at once
    gpu_timer_start(&timer, 0);
    gpt2_forward(&model, prompt_tokens, prompt_len, 0);
    float prefill_ms = gpu_timer_stop_ms(&timer, 0);

    int next_token = sampler_sample(&sampler, model.h_logits, model.config.vocab_size);
    tokenizer_print_token(&tok, next_token);

    // Phase B: Incremental KV-cached 1-token decode loop
    int cur_pos = prompt_len;
    int gen_count = 1;
    gpu_timer_start(&timer, 0);
    for (int s = 1; s < steps; s++) {
        if (next_token == GPT2_EOT_TOKEN) break;
        gpt2_forward(&model, &next_token, 1, cur_pos);
        cur_pos++;
        next_token = sampler_sample(&sampler, model.h_logits, model.config.vocab_size);
        tokenizer_print_token(&tok, next_token);
        gen_count++;
    }
    float decode_ms = gpu_timer_stop_ms(&timer, 0);
    printf("\n-----------------------------------------------------\n");

    int decoded_steps = (gen_count > 1) ? (gen_count - 1) : 1;
    printf("[Perf] Prefill TTFT (%d tokens): %.2f ms (%.2f tok/s)\n",
           prompt_len, prefill_ms, (prompt_len * 1000.0f) / prefill_ms);
    if (gen_count > 1) {
        printf("[Perf] Decode (%d tokens):       %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
               decoded_steps, decode_ms,
               (decoded_steps * 1000.0f) / decode_ms, decode_ms / decoded_steps);
    }

    gpu_timer_destroy(&timer);
    tokenizer_free(&tok);
    gpt2_free(&model);
    return 0;
}
#endif
