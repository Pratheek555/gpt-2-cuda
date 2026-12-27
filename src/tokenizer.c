#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int tokenizer_init(GPT2Tokenizer* tok, const char* path) {
    memset(tok, 0, sizeof(GPT2Tokenizer));
    for (int i = 0; i < 256; i++) tok->byte_tokens[i] = -1;

    FILE* fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: Could not open tokenizer '%s'\n"
                        "Run: python3 scripts/export_tokenizer.py --out models/gpt2_tokenizer.bin\n",
                path);
        return -1;
    }

    uint32_t header[4];
    if (fread(header, sizeof(uint32_t), 4, fp) != 4 || header[0] != GPT2_TOK_MAGIC) {
        fprintf(stderr, "Error: Invalid tokenizer binary '%s'\n", path);
        fclose(fp);
        return -1;
    }

    tok->vocab_size = header[2];
    tok->num_merges = header[3];

    tok->token_bytes = (char**)calloc(tok->vocab_size, sizeof(char*));
    tok->token_lens  = (uint32_t*)calloc(tok->vocab_size, sizeof(uint32_t));

    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        uint32_t len = 0;
        if (fread(&len, sizeof(uint32_t), 1, fp) != 1) { fclose(fp); return -1; }
        tok->token_lens[i] = len;
        tok->token_bytes[i] = (char*)malloc(len + 1);
        if (len > 0 && fread(tok->token_bytes[i], 1, len, fp) != len) { fclose(fp); return -1; }
        tok->token_bytes[i][len] = '\0';
        if (len == 1) {
            unsigned char b = (unsigned char)tok->token_bytes[i][0];
            if (tok->byte_tokens[b] == -1) {
                tok->byte_tokens[b] = (int32_t)i;
            }
        }
    }

    if (tok->num_merges > 0) {
        tok->merge_left  = (uint32_t*)malloc(tok->num_merges * sizeof(uint32_t));
        tok->merge_right = (uint32_t*)malloc(tok->num_merges * sizeof(uint32_t));
        tok->merge_out   = (uint32_t*)malloc(tok->num_merges * sizeof(uint32_t));
        for (uint32_t m = 0; m < tok->num_merges; m++) {
            uint32_t triple[3];
            if (fread(triple, sizeof(uint32_t), 3, fp) != 3) { fclose(fp); return -1; }
            tok->merge_left[m]  = triple[0];
            tok->merge_right[m] = triple[1];
            tok->merge_out[m]   = triple[2];
        }
    }

    fclose(fp);
    tok->loaded = true;
    return 0;
}

const char* tokenizer_decode_token(const GPT2Tokenizer* tok, int token_id, uint32_t* out_len) {
    if (!tok->loaded || token_id < 0 || (uint32_t)token_id >= tok->vocab_size) {
        if (out_len) *out_len = 0;
        return "";
    }
    if (out_len) *out_len = tok->token_lens[token_id];
    return tok->token_bytes[token_id];
}

void tokenizer_print_token(const GPT2Tokenizer* tok, int token_id) {
    uint32_t len = 0;
    const char* s = tokenizer_decode_token(tok, token_id, &len);
    if (len > 0) {
        fwrite(s, 1, len, stdout);
        fflush(stdout);
    }
}

// Byte-level BPE encoder using exported merge table
int tokenizer_encode(const GPT2Tokenizer* tok, const char* text, int* out_tokens, int max_tokens) {
    if (!tok->loaded || !text || max_tokens <= 0) return 0;

    int n = (int)strlen(text);
    if (n == 0) return 0;
    if (n > max_tokens) n = max_tokens;

    // Initialize sequence as raw byte tokens
    for (int i = 0; i < n; i++) {
        unsigned char b = (unsigned char)text[i];
        out_tokens[i] = tok->byte_tokens[b];
    }

    // Greedily apply lowest-rank BPE merge within non-boundary runs
    while (n >= 2) {
        uint32_t best_rank = tok->num_merges;
        int best_idx = -1;

        for (int i = 0; i < n - 1; i++) {
            uint32_t left = (uint32_t)out_tokens[i];
            uint32_t right = (uint32_t)out_tokens[i + 1];
            // Prevent merging across space start boundaries (GPT-2 pre-tokenization rule approx)
            if (tok->token_lens[right] > 0 && tok->token_bytes[right][0] == ' ' &&
                !(tok->token_lens[left] == 1 && tok->token_bytes[left][0] == ' ')) {
                continue;
            }
            for (uint32_t m = 0; m < best_rank; m++) {
                if (tok->merge_left[m] == left && tok->merge_right[m] == right) {
                    best_rank = m;
                    best_idx = i;
                    break;
                }
            }
        }

        if (best_idx == -1) break;

        out_tokens[best_idx] = (int)tok->merge_out[best_rank];
        for (int j = best_idx + 1; j < n - 1; j++) {
            out_tokens[j] = out_tokens[j + 1];
        }
        n--;
    }

    return n;
}

void tokenizer_free(GPT2Tokenizer* tok) {
    if (!tok->loaded) return;
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        free(tok->token_bytes[i]);
    }
    free(tok->token_bytes);
    free(tok->token_lens);
    free(tok->merge_left);
    free(tok->merge_right);
    free(tok->merge_out);
    memset(tok, 0, sizeof(GPT2Tokenizer));
}
