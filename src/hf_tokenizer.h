#ifndef MLX_ASM_HF_TOKENIZER_H
#define MLX_ASM_HF_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#define HF_TOK_MAX_EOS 16

typedef struct {
    const char *str;
    uint32_t    len;
    int32_t     id;
} hf_special_tok_t;

typedef struct {
    uint32_t          vocab_size;
    uint32_t          tok_cap;
    int32_t           bos_id;
    int32_t           eos_id;
    int32_t           pad_id;
    int32_t           eos_ids[HF_TOK_MAX_EOS];
    uint32_t          n_eos;
    int               ignore_merges;

    /* Contiguous arena holding all decoded token strings */
    char             *blob;
    size_t            blob_len;
    size_t            blob_cap;

    /* Indexed by token id [0 .. vocab_size - 1] */
    uint32_t         *tok_off;
    uint16_t         *tok_len;
    uint8_t          *tok_valid;
    uint8_t          *tok_special;

    /* Open-addressing hash table: token bytes -> token id */
    uint32_t          vocab_cap;
    int32_t          *vocab_tab;

    /* Open-addressing hash table: (left_id, right_id) -> (rank, merged_id) */
    uint32_t          merge_cap;
    uint64_t         *merge_keys;
    int32_t          *merge_rank;
    int32_t          *merge_merged;

    /* Special / added tokens */
    hf_special_tok_t *specials;
    uint32_t          n_specials;
    int32_t          *spec_ht_slots;
    uint32_t          spec_ht_mask;
    uint32_t          spec_max_len;
    uint8_t           spec_has_long;
    uint64_t          spec_len_mask[256];

    /* Single-byte UTF-8 GPT-2 token IDs & byte<->UTF-8 tables */
    int32_t           byte_tok_id[256];
    char              byte_to_utf8[256][4];
    uint8_t           byte_to_utf8_len[256];
    int16_t           cp_to_byte[512];
} hf_tokenizer_t;

int    hf_tokenizer_load(hf_tokenizer_t *tok, const char *dir_or_tok_json);
void   hf_tokenizer_free(hf_tokenizer_t *tok);
int    hf_tokenizer_is_eos(const hf_tokenizer_t *tok, int32_t id);
void   hf_tokenizer_add_eos(hf_tokenizer_t *tok, int32_t id);
int32_t hf_tokenizer_find_token(const hf_tokenizer_t *tok, const char *s, size_t len);

size_t hf_tokenizer_encode(const hf_tokenizer_t *tok, const char *text, size_t len,
                           int32_t *out_ids, size_t max_out, int allow_special);
size_t hf_tokenizer_decode_piece(const hf_tokenizer_t *tok, int32_t id,
                                 char *buf, size_t cap);

#endif
