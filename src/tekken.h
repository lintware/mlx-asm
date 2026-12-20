#ifndef MLX_ASM_TEKKEN_H
#define MLX_ASM_TEKKEN_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *bytes;
    uint32_t len;
    uint8_t is_special;
} tekken_entry_t;

typedef struct {
    uint32_t vocab_size;
    uint32_t n_special;
    int32_t bos_id;
    int32_t eos_id;
    tekken_entry_t *entries;
    uint8_t *blob;
    size_t blob_size;
    int32_t *ht_slots;
    uint32_t ht_mask;
    uint32_t n_special_list;
    int32_t *special_ids;
    int32_t *spec_ht_slots;
    uint32_t spec_ht_mask;
    uint32_t spec_max_len;
    uint8_t spec_has_long;
    uint64_t spec_len_mask[256];
    int32_t byte_id[256];
} tekken_t;

int tekken_load(tekken_t *tk, const char *path);
void tekken_free(tekken_t *tk);
size_t tekken_encode(const tekken_t *tk, const char *text, size_t len,
                     int32_t *out_ids, size_t max_out, int allow_special);
size_t tekken_encode_canonical(const tekken_t *tk, const char *text, size_t len,
                               int32_t *out_ids, size_t max_out);
size_t tekken_canonicalize_ids(const tekken_t *tk, const int32_t *in_ids, size_t n_in,
                               int32_t *out_ids, size_t max_out);
size_t tekken_decode(const tekken_t *tk, int32_t id, char *buf, size_t cap);

#endif
