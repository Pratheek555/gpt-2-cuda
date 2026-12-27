#include "common.h"
#include "gpt2_types.h"

size_t gpt2_compute_param_Offsets(const GPT2Config* cfg, ParameterTensors* ptrs, float* base) {
    const size_t Vp = (size_t)cfg->padded_vocab_size;
    const size_t maxT = (size_t)cfg->max_seq_len;
    const size_t L = (size_t)cfg->num_layers;
    const size_t C = (size_t)cfg->channels;

    size_t offset = 0;
    #define ASSIGN_PTR(field, count) \
        do { if (ptrs && base) { (field) = base + offset; } offset += (count); } while (0)

    ASSIGN_PTR(ptrs->wte, Vp * C);
    ASSIGN_PTR(ptrs->wpe, maxT * C);

    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->ln1w[l], C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->ln1b[l], C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->qkvw[l], 3 * C * C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->qkvb[l], 3 * C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->attprojw[l], C * C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->attprojb[l], C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->ln2w[l], C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->ln2b[l], C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->fcw[l], 4 * C * C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->fcb[l], 4 * C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->fcprojw[l], C * 4 * C); }
    for (size_t l = 0; l < L; l++) { ASSIGN_PTR(ptrs->fcprojb[l], C); }

    ASSIGN_PTR(ptrs->lnfw, C);
    ASSIGN_PTR(ptrs->lnfb, C);

    #undef ASSIGN_PTR
    return offset;
}

void gpt2_load_weights(GPT2* model, const char* checkpoint_path) {
    memset(model, 0, sizeof(GPT2));

    FILE* fp = fopen(checkpoint_path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: Could not open checkpoint '%s'\n"
                        "Run: python3 scripts/export_gpt2.py --out models/gpt2_124M.bin\n",
                checkpoint_path);
        exit(EXIT_FAILURE);
    }

    int32_t header[256];
    if (fread(header, sizeof(int32_t), 256, fp) != 256) {
        fprintf(stderr, "Error: Failed reading 256-int32 header from %s\n", checkpoint_path);
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    if (header[0] != GPT2_BIN_MAGIC || header[1] != GPT2_BIN_VERSION) {
        fprintf(stderr, "Error: Bad magic/version in %s (got 0x%x v%d)\n",
                checkpoint_path, header[0], header[1]);
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    model->config.max_seq_len       = header[2];
    model->config.vocab_size        = header[3];
    model->config.num_layers        = header[4];
    model->config.num_heads         = header[5];
    model->config.channels          = header[6];
    model->config.padded_vocab_size = header[7];

    if (model->config.num_layers != GPT2_NUM_LAYERS) {
        fprintf(stderr, "Error: Expected %d layers, checkpoint has %d\n",
                GPT2_NUM_LAYERS, model->config.num_layers);
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    size_t num_params = gpt2_compute_param_Offsets(&model->config, NULL, NULL);
    model->num_parameters = num_params;

    size_t bytes = num_params * sizeof(float);
    float* h_params = (float*)malloc(bytes);
    if (!h_params) {
        fprintf(stderr, "Error: Host malloc failed for %.2f MiB\n", bytes / (1024.0 * 1024.0));
        fclose(fp);
        exit(EXIT_FAILURE);
    }

    size_t nread = fread(h_params, sizeof(float), num_params, fp);
    fclose(fp);
    if (nread != num_params) {
        fprintf(stderr, "Error: Expected %zu parameter floats, read %zu\n", num_params, nread);
        free(h_params);
        exit(EXIT_FAILURE);
    }

    CUDA_CHECK(cudaMalloc((void**)&model->params_memory, bytes));
    CUDA_CHECK(cudaMemcpy(model->params_memory, h_params, bytes, cudaMemcpyHostToDevice));
    free(h_params);

    gpt2_compute_param_Offsets(&model->config, &model->params, model->params_memory);

    printf("[GPT-2] Loaded %zu params (%.2f MiB VRAM) | L=%d H=%d C=%d V=%d (Vp=%d) T_max=%d\n",
           num_params, bytes / (1024.0 * 1024.0),
           model->config.num_layers, model->config.num_heads, model->config.channels,
           model->config.vocab_size, model->config.padded_vocab_size, model->config.max_seq_len);
}

void gpt2_alloc_state(GPT2* model) {
    const GPT2Config* c = &model->config;
    const size_t maxT = (size_t)c->max_seq_len;
    const size_t L    = (size_t)c->num_layers;
    const size_t H    = (size_t)c->num_heads;
    const size_t C    = (size_t)c->channels;
    const size_t D    = C / H;
    const size_t Vp   = (size_t)c->padded_vocab_size;

    // 1. Contiguous KV Cache Arena: K [L, H, maxT, D] + V [L, H, maxT, D]
    size_t kv_per_tensor = L * H * maxT * D;
    model->kv_cache.num_floats = 2 * kv_per_tensor;
    CUDA_CHECK(cudaMalloc((void**)&model->kv_cache.memory_base, model->kv_cache.num_floats * sizeof(float)));
    CUDA_CHECK(cudaMemset(model->kv_cache.memory_base, 0, model->kv_cache.num_floats * sizeof(float)));
    model->kv_cache.k_cache = model->kv_cache.memory_base;
    model->kv_cache.v_cache = model->kv_cache.memory_base + kv_per_tensor;
    model->kv_cache.current_len = 0;

    // 2. Contiguous Scratch Activations Arena (reused across layers)
    size_t act_floats = 0;
    act_floats += maxT * C;             // x
    act_floats += maxT * C;             // ln_buf
    act_floats += maxT * 3 * C;         // qkv
    act_floats += H * maxT * maxT;      // att_scores
    act_floats += maxT * C;             // att_out
    act_floats += maxT * C;             // proj_buf
    act_floats += maxT * 4 * C;         // mlp_fc
    act_floats += maxT * 4 * C;         // mlp_gelu
    act_floats += Vp;                   // logits

    model->acts.num_floats = act_floats;
    CUDA_CHECK(cudaMalloc((void**)&model->acts.memory_base, act_floats * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&model->acts.d_tokens, maxT * sizeof(int)));

    float* ptr = model->acts.memory_base;
    model->acts.x          = ptr; ptr += maxT * C;
    model->acts.ln_buf     = ptr; ptr += maxT * C;
    model->acts.qkv        = ptr; ptr += maxT * 3 * C;
    model->acts.att_scores = ptr; ptr += H * maxT * maxT;
    model->acts.att_out    = ptr; ptr += maxT * C;
    model->acts.proj_buf   = ptr; ptr += maxT * C;
    model->acts.mlp_fc     = ptr; ptr += maxT * 4 * C;
    model->acts.mlp_gelu   = ptr; ptr += maxT * 4 * C;
    model->acts.logits     = ptr; ptr += Vp;

    // Pinned host memory for fast async D2H of single-token logits [Vp]
    CUDA_CHECK(cudaMallocHost((void**)&model->h_logits, Vp * sizeof(float)));

    printf("[GPT-2] Allocated KV-Cache: %.2f MiB | Scratch Activations: %.2f MiB\n",
           (model->kv_cache.num_floats * sizeof(float)) / (1024.0 * 1024.0),
           (model->acts.num_floats * sizeof(float)) / (1024.0 * 1024.0));
}

void gpt2_reset_kv_cache(GPT2* model) {
    model->kv_cache.current_len = 0;
}

void gpt2_free(GPT2* model) {
    if (model->params_memory)      CUDA_CHECK(cudaFree(model->params_memory));
    if (model->kv_cache.memory_base) CUDA_CHECK(cudaFree(model->kv_cache.memory_base));
    if (model->acts.memory_base)   CUDA_CHECK(cudaFree(model->acts.memory_base));
    if (model->acts.d_tokens)      CUDA_CHECK(cudaFree(model->acts.d_tokens));
    if (model->h_logits)           CUDA_CHECK(cudaFreeHost(model->h_logits));
    memset(model, 0, sizeof(GPT2));
}
