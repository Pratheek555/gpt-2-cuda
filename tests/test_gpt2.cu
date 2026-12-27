#define GPT2_LIBRARY_ONLY
#include "../src/gpt2.cu"

#define REF_DEBUG_MAGIC 0x47524547 // "GREG" v2 (8-checkpoint layout)

typedef struct {
    const char* id;
    const char* name;
    const char* file_hint;
    float       max_diff;
    float       tol;
    float       latency_us;
    bool        passed;
} CheckpointResult;

static float max_abs_diff_nonzero(const float* got, const float* ref, int n, bool* is_all_zero) {
    float max_d = 0.0f;
    float max_abs_got = 0.0f;
    for (int i = 0; i < n; i++) {
        float g = got[i];
        if (fabsf(g) > max_abs_got) max_abs_got = fabsf(g);
        float d = fabsf(g - ref[i]);
        if (isnan(d) || d > max_d) {
            max_d = d;
            if (isnan(d)) break;
        }
    }
    if (is_all_zero) *is_all_zero = (max_abs_got == 0.0f);
    return max_d;
}

static float* read_f32_array(FILE* fp, size_t count) {
    float* buf = (float*)malloc(count * sizeof(float));
    if (!buf || fread(buf, sizeof(float), count, fp) != count) {
        fprintf(stderr, "Error: Truncated float array in reference_debug.bin\n");
        exit(EXIT_FAILURE);
    }
    return buf;
}

int main(int argc, char** argv) {
    const char* model_path = (argc > 1) ? argv[1] : "models/gpt2_124M.bin";
    const char* ref_path   = (argc > 2) ? argv[2] : "models/reference_debug.bin";
    const char* json_out   = (argc > 3) ? argv[3] : "models/checkpoint_status.json";

    FILE* rf = fopen(ref_path, "rb");
    if (!rf) {
        fprintf(stderr, "Error: Could not open '%s'\nRun: make verify\n", ref_path);
        return EXIT_FAILURE;
    }

    int32_t rheader[8];
    if (fread(rheader, sizeof(int32_t), 8, rf) != 8 || rheader[0] != REF_DEBUG_MAGIC) {
        fprintf(stderr, "Error: Invalid or outdated reference_debug.bin. Run: make verify\n");
        fclose(rf);
        return EXIT_FAILURE;
    }

    int T = rheader[1];
    int gen_steps  = rheader[2];
    int V = rheader[3];
    int C = rheader[4];

    int* prompt_tokens = (int*)malloc((size_t)T * sizeof(int));
    int* expected_gen  = (int*)malloc((size_t)gen_steps * sizeof(int));
    if (fread(prompt_tokens, sizeof(int32_t), (size_t)T, rf) != (size_t)T ||
        fread(expected_gen, sizeof(int32_t), (size_t)gen_steps, rf) != (size_t)gen_steps) {
        fprintf(stderr, "Error: Truncated tokens in reference_debug.bin\n");
        fclose(rf);
        return EXIT_FAILURE;
    }

    float* ref_emb         = read_f32_array(rf, (size_t)T * C);
    float* ref_l0_ln1      = read_f32_array(rf, (size_t)T * C);
    float* ref_l0_qkv      = read_f32_array(rf, (size_t)T * 3 * C);
    float* ref_l0_att_out  = read_f32_array(rf, (size_t)T * C);
    float* ref_l0_att_proj = read_f32_array(rf, (size_t)T * C);
    float* ref_l0_res1     = read_f32_array(rf, (size_t)T * C);
    float* ref_l0_mlp_fc   = read_f32_array(rf, (size_t)T * 4 * C);
    float* ref_l0_gelu     = read_f32_array(rf, (size_t)T * 4 * C);
    float* ref_logits      = read_f32_array(rf, (size_t)V);
    float* ref_next_logits = read_f32_array(rf, (size_t)V);
    fclose(rf);

    GPT2 model;
    gpt2_load_weights(&model, model_path);
    gpt2_alloc_state(&model);

    const int H = model.config.num_heads;
    const int D = C / H;
    const int maxT = model.config.max_seq_len;

    GpuTimer timer;
    gpu_timer_init(&timer);

    float* h_scratch = (float*)malloc((size_t)T * 4 * (size_t)C * sizeof(float));
    CheckpointResult cps[8];

    // NOTE: Each micro-checkpoint feeds the GOLDEN PyTorch input tensor into your kernel
    // so you can test & pass CP1..CP5 in ANY order independently!

    // --- CP1: Token + Position Embedding ---
    CUDA_CHECK(cudaMemset(model.acts.x, 0, (size_t)T * C * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(model.acts.d_tokens, prompt_tokens, (size_t)T * sizeof(int), cudaMemcpyHostToDevice));
    gpu_timer_start(&timer, 0);
    launch_embedding(model.acts.x, model.acts.d_tokens, model.params.wte, model.params.wpe, T, C, 0, 0);
    float t_cp1 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    CUDA_CHECK(cudaMemcpy(h_scratch, model.acts.x, (size_t)T * C * sizeof(float), cudaMemcpyDeviceToHost));
    bool z1 = false;
    float d1 = max_abs_diff_nonzero(h_scratch, ref_emb, T * C, &z1);
    cps[0] = (CheckpointResult){"CP1", "Token + Position Embedding", "embedding_naive.cu", d1, 1e-5f, t_cp1, !z1 && d1 < 1e-5f};

    // --- CP2: LayerNorm (Layer 0 LN1 on golden ref_emb) ---
    CUDA_CHECK(cudaMemcpy(model.acts.x, ref_emb, (size_t)T * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(model.acts.ln_buf, 0, (size_t)T * C * sizeof(float)));
    gpu_timer_start(&timer, 0);
    launch_layernorm(model.acts.ln_buf, model.acts.x, model.params.ln1w[0], model.params.ln1b[0], T, C, 1e-5f, 0);
    float t_cp2 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    CUDA_CHECK(cudaMemcpy(h_scratch, model.acts.ln_buf, (size_t)T * C * sizeof(float), cudaMemcpyDeviceToHost));
    bool z2 = false;
    float d2 = max_abs_diff_nonzero(h_scratch, ref_l0_ln1, T * C, &z2);
    cps[1] = (CheckpointResult){"CP2", "Layer Normalization", "layernorm_naive.cu", d2, 1e-4f, t_cp2, !z2 && d2 < 1e-4f};

    // --- CP3: Linear Projection GEMM/GEMV (Layer 0 QKV on golden ref_l0_ln1) ---
    CUDA_CHECK(cudaMemcpy(model.acts.ln_buf, ref_l0_ln1, (size_t)T * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(model.acts.qkv, 0, (size_t)T * 3 * C * sizeof(float)));
    gpu_timer_start(&timer, 0);
    launch_linear(model.acts.qkv, model.acts.ln_buf, model.params.qkvw[0], model.params.qkvb[0], T, C, 3 * C, 0);
    float t_cp3 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    CUDA_CHECK(cudaMemcpy(h_scratch, model.acts.qkv, (size_t)T * 3 * C * sizeof(float), cudaMemcpyDeviceToHost));
    bool z3 = false;
    float d3 = max_abs_diff_nonzero(h_scratch, ref_l0_qkv, T * 3 * C, &z3);
    cps[2] = (CheckpointResult){"CP3", "Linear Projection (GEMM & GEMV)", "linear_naive.cu", d3, 5e-4f, t_cp3, !z3 && d3 < 5e-4f};

    // --- CP4: Elementwise NewGELU + Residual Add (on golden tensors) ---
    CUDA_CHECK(cudaMemcpy(model.acts.x, ref_emb, (size_t)T * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(model.acts.proj_buf, ref_l0_att_proj, (size_t)T * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(model.acts.mlp_fc, ref_l0_mlp_fc, (size_t)T * 4 * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(model.acts.ln_buf, 0, (size_t)T * C * sizeof(float)));
    CUDA_CHECK(cudaMemset(model.acts.mlp_gelu, 0, (size_t)T * 4 * C * sizeof(float)));
    gpu_timer_start(&timer, 0);
    launch_residual_add(model.acts.ln_buf, model.acts.x, model.acts.proj_buf, T * C, 0);
    launch_gelu(model.acts.mlp_gelu, model.acts.mlp_fc, T * 4 * C, 0);
    float t_cp4 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    bool zr = false, zg = false;
    CUDA_CHECK(cudaMemcpy(h_scratch, model.acts.ln_buf, (size_t)T * C * sizeof(float), cudaMemcpyDeviceToHost));
    float dr = max_abs_diff_nonzero(h_scratch, ref_l0_res1, T * C, &zr);
    CUDA_CHECK(cudaMemcpy(h_scratch, model.acts.mlp_gelu, (size_t)T * 4 * C * sizeof(float), cudaMemcpyDeviceToHost));
    float dg = max_abs_diff_nonzero(h_scratch, ref_l0_gelu, T * 4 * C, &zg);
    float d4 = (dr > dg) ? dr : dg;
    cps[3] = (CheckpointResult){"CP4", "NewGELU & Residual Add", "elementwise_naive.cu", d4, 1e-4f, t_cp4, !zr && !zg && d4 < 1e-4f};

    // --- CP5: Causal Multi-Head Attention + Head-Major KV Cache (on golden ref_l0_qkv) ---
    CUDA_CHECK(cudaMemcpy(model.acts.qkv, ref_l0_qkv, (size_t)T * 3 * C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(model.acts.att_out, 0, (size_t)T * C * sizeof(float)));
    CUDA_CHECK(cudaMemset(model.kv_cache.memory_base, 0, model.kv_cache.num_floats * sizeof(float)));
    gpu_timer_start(&timer, 0);
    launch_causal_attention(model.acts.att_out, model.acts.att_scores, model.acts.qkv,
                            model.kv_cache.k_cache, model.kv_cache.v_cache, T, 0, maxT, H, D, 0);
    float t_cp5 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    CUDA_CHECK(cudaMemcpy(h_scratch, model.acts.att_out, (size_t)T * C * sizeof(float), cudaMemcpyDeviceToHost));
    bool z5 = false;
    float d5 = max_abs_diff_nonzero(h_scratch, ref_l0_att_out, T * C, &z5);
    cps[4] = (CheckpointResult){"CP5", "Causal MHA + Head-Major KV Cache", "attention_naive.cu", d5, 5e-4f, t_cp5, !z5 && d5 < 5e-4f};

    // --- CP6: Full 12-Layer Prefill Forward Pass ---
    CUDA_CHECK(cudaMemset(model.acts.logits, 0, (size_t)model.config.padded_vocab_size * sizeof(float)));
    gpu_timer_start(&timer, 0);
    gpt2_forward(&model, prompt_tokens, T, 0);
    float t_cp6 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    bool z6 = false;
    float d6 = max_abs_diff_nonzero(model.h_logits, ref_logits, V, &z6);
    int cuda_top1 = 0;
    for (int i = 1; i < V; i++) if (model.h_logits[i] > model.h_logits[cuda_top1]) cuda_top1 = i;
    cps[5] = (CheckpointResult){"CP6", "Full 12-Layer Prefill (50,257 Logits)", "gpt2.cu (T=prompt)", d6, 5e-3f, t_cp6, !z6 && d6 < 5e-3f && cuda_top1 == expected_gen[0]};

    // --- CP7: Incremental T=1 KV-Cached Decode Step ---
    gpu_timer_start(&timer, 0);
    gpt2_forward(&model, &expected_gen[0], 1, T);
    float t_cp7 = gpu_timer_stop_ms(&timer, 0) * 1000.0f;
    bool z7 = false;
    float d7 = max_abs_diff_nonzero(model.h_logits, ref_next_logits, V, &z7);
    int cuda_top2 = 0;
    for (int i = 1; i < V; i++) if (model.h_logits[i] > model.h_logits[cuda_top2]) cuda_top2 = i;
    cps[6] = (CheckpointResult){"CP7", "T=1 KV-Cache Decode Step", "gpt2.cu (T=1)", d7, 5e-3f, t_cp7, !z7 && d7 < 5e-3f && cuda_top2 == expected_gen[1]};

    // --- CP8: 16-Token Greedy Rollout Agreement ---
    int matches = (!z6 && cuda_top1 == expected_gen[0]) + (!z7 && cuda_top2 == expected_gen[1]);
    int cur_tok = cuda_top2;
    gpu_timer_start(&timer, 0);
    for (int s = 2; s < gen_steps; s++) {
        gpt2_forward(&model, &cur_tok, 1, T + s - 1);
        int best = 0;
        for (int i = 1; i < V; i++) if (model.h_logits[i] > model.h_logits[best]) best = i;
        if (!z7 && best == expected_gen[s]) matches++;
        cur_tok = best;
    }
    float t_cp8 = gpu_timer_stop_ms(&timer, 0) * 1000.0f / (float)(gen_steps - 2);
    cps[7] = (CheckpointResult){"CP8", "16-Token Greedy Generation Match", "End-to-End Rollout", (float)(gen_steps - matches), 0.0f, t_cp8, matches == gen_steps};

    printf("\n+-----+---------------------------------------+------------------------+-------------+----------+--------+\n");
    printf("| ID  | Checkpoint Stage                      | Target File            | Max Diff    | Time(us) | Status |\n");
    printf("+-----+---------------------------------------+------------------------+-------------+----------+--------+\n");
    int passed_count = 0;
    for (int i = 0; i < 8; i++) {
        if (cps[i].passed) passed_count++;
        if (i == 7) {
            printf("| %-3s | %-37s | %-22s | %2d/%-2d match | %8.1f | %-6s |\n",
                   cps[i].id, cps[i].name, cps[i].file_hint, matches, gen_steps, cps[i].latency_us,
                   cps[i].passed ? "PASS" : "TODO");
        } else {
            printf("| %-3s | %-37s | %-22s | %11.3e | %8.1f | %-6s |\n",
                   cps[i].id, cps[i].name, cps[i].file_hint, cps[i].max_diff, cps[i].latency_us,
                   cps[i].passed ? "PASS" : "TODO");
        }
    }
    printf("+-----+---------------------------------------+------------------------+-------------+----------+--------+\n");
    printf("Progress: %d / 8 Checkpoints Passed (%s mode)\n\n",
           passed_count, USE_OPTIMIZED_KERNELS ? "OPTIMIZED sm_75" : "NAIVE");

    // Write machine-readable JSON for visual HTML dashboard rendering
    FILE* jf = fopen(json_out, "w");
    if (jf) {
        fprintf(jf, "{\n  \"mode\": \"%s\",\n  \"passed\": %d,\n  \"total\": 8,\n  \"matches\": %d,\n  \"gen_steps\": %d,\n  \"checkpoints\": [\n",
                USE_OPTIMIZED_KERNELS ? "optimized" : "naive", passed_count, matches, gen_steps);
        for (int i = 0; i < 8; i++) {
            fprintf(jf, "    {\"id\": \"%s\", \"name\": \"%s\", \"file\": \"%s\", \"max_diff\": %.6e, \"tol\": %.6e, \"latency_us\": %.2f, \"passed\": %s}%s\n",
                    cps[i].id, cps[i].name, cps[i].file_hint,
                    isnan(cps[i].max_diff) ? 999.0f : cps[i].max_diff,
                    cps[i].tol, cps[i].latency_us,
                    cps[i].passed ? "true" : "false",
                    (i < 7) ? "," : "");
        }
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
    }

    gpu_timer_destroy(&timer);
    free(h_scratch);
    free(prompt_tokens); free(expected_gen);
    free(ref_emb); free(ref_l0_ln1); free(ref_l0_qkv); free(ref_l0_att_out);
    free(ref_l0_att_proj); free(ref_l0_res1); free(ref_l0_mlp_fc); free(ref_l0_gelu);
    free(ref_logits); free(ref_next_logits);
    gpt2_free(&model);

    return (passed_count == 8) ? EXIT_SUCCESS : EXIT_FAILURE;
}
