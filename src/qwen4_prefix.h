#ifndef MLX_ASM_QWEN4_PREFIX_H
#define MLX_ASM_QWEN4_PREFIX_H

#include <stddef.h>
#include <stdint.h>

#define Q4_PREFIX_SPLIT_MIN_GAIN 32

static inline size_t q4_shared_prefix(const int32_t *a, size_t a_len, const int32_t *b, size_t b_len)
{
    const size_t n = a_len < b_len ? a_len : b_len;
    size_t i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

static inline size_t q4_prefix_split(const int32_t *prompt, size_t n_prompt, size_t shared, size_t cached,
                                     int32_t turn_start)
{
    size_t at = shared < n_prompt ? shared : n_prompt - 1;
    while (at > 0 && prompt[at] != turn_start) at--;
    return at >= cached + Q4_PREFIX_SPLIT_MIN_GAIN ? at : 0;
}

#endif
