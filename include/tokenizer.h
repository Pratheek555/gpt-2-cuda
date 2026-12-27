#ifndef GPT2_TOKENIZER_H
#define GPT2_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GPT2_TOK_MAGIC   0x47544F4B  // "GTOK"
#define GPT2_EOT_TOKEN   50256

typedef struct {
    uint32_t vocab_size;
    char**   token_bytes;   // Raw decoded byte sequence per token ID
    uint32_t* token_lens;   // Byte length of each token
    uint32_t num_merges;
    uint32_t* merge_left;   // BPE pair left token ID
    uint32_t* merge_right;  // BPE pair right token ID
    uint32_t* merge_out;    // Merged token ID
    int32_t  byte_tokens[256]; // Initial single-byte -> token ID lookup
    bool     loaded;
} GPT2Tokenizer;

int  tokenizer_init(GPT2Tokenizer* tok, const char* path);
const char* tokenizer_decode_token(const GPT2Tokenizer* tok, int token_id, uint32_t* out_len);
void tokenizer_print_token(const GPT2Tokenizer* tok, int token_id);
int  tokenizer_encode(const GPT2Tokenizer* tok, const char* text, int* out_tokens, int max_tokens);
void tokenizer_free(GPT2Tokenizer* tok);

#ifdef __cplusplus
}
#endif

#endif // GPT2_TOKENIZER_H
