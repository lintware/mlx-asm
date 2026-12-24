#ifndef QWEN4_Q4A_INTERLEAVE_H
#define QWEN4_Q4A_INTERLEAVE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define Q4A_ILV_ROWS 32
#define Q4A_ILV_MAX_K 10240
#define HC_Q8_BLOCK 32
#define HC_Q8_GAIN 64.0f

static inline size_t q4a_matrix_bytes(size_t n_rows, size_t k)
{
    return n_rows * k / 32 * 18;
}

static inline void q4a_interleave_cells(uint8_t *block, size_t n_rows, size_t n_cells, size_t cell, uint8_t *tmp)
{
    const size_t row_bytes = n_cells * cell;
    memcpy(tmp, block, n_rows * row_bytes);
    for (size_t r = 0; r < n_rows; r++)
        for (size_t g = 0; g < n_cells; g++)
            memcpy(block + (g * n_rows + r) * cell, tmp + r * row_bytes + g * cell, cell);
}

static inline void q4a_interleave_block(uint8_t *w, size_t n_rows, size_t k, size_t block)
{
    uint8_t tmp[Q4A_ILV_ROWS * Q4A_ILV_MAX_K / 2];
    const size_t ng = k / 64;
    q4a_interleave_cells(w + block * Q4A_ILV_ROWS * (k / 2), Q4A_ILV_ROWS, ng, 32, tmp);
    q4a_interleave_cells(w + n_rows * (k / 2) + block * Q4A_ILV_ROWS * ng * 4, Q4A_ILV_ROWS, ng, 4, tmp);
}

static inline void q4a_interleave_matrix(uint8_t *w, size_t n_rows, size_t k)
{
    for (size_t b = 0; b < n_rows / Q4A_ILV_ROWS; b++) q4a_interleave_block(w, n_rows, k, b);
}

static inline void bf16_interleave_matrix(uint16_t *w, size_t n_rows, size_t k, uint8_t *tmp)
{
    for (size_t r = 0; r < n_rows; r += Q4A_ILV_ROWS) {
        const size_t rows = n_rows - r < Q4A_ILV_ROWS ? n_rows - r : Q4A_ILV_ROWS;
        q4a_interleave_cells((uint8_t *)(w + r * k), rows, k / 16, 32, tmp);
    }
}

static inline float bf16_bits_to_float(uint16_t v)
{
    const uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static inline size_t hc_q8_matrix_bytes(size_t n_rows, size_t k)
{
    return n_rows * k + n_rows * (k / HC_Q8_BLOCK) * sizeof(__fp16);
}

static inline __fp16 hc_q8_step_not_below(float step)
{
    const __fp16 rounded = (__fp16)step;
    if ((float)rounded >= step) return rounded;
    uint16_t bits;
    __fp16 next;
    memcpy(&bits, &rounded, sizeof bits);
    bits++;
    memcpy(&next, &bits, sizeof next);
    return next;
}

static inline __fp16 hc_q8_quantize_block(const uint16_t *src, int8_t q[HC_Q8_BLOCK])
{
    float x[HC_Q8_BLOCK], peak = 0.0f;
    for (size_t i = 0; i < HC_Q8_BLOCK; i++) {
        x[i] = bf16_bits_to_float(src[i]) * HC_Q8_GAIN;
        if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    }
    const __fp16 step = hc_q8_step_not_below(peak / 127.0f);
    const float inverse = step > 0 ? 1.0f / (float)step : 0.0f;
    for (size_t i = 0; i < HC_Q8_BLOCK; i++) q[i] = (int8_t)lrintf(x[i] * inverse);
    return step;
}

static inline void hc_q8_quantize_rows(const uint16_t *src, uint8_t *dst, size_t n_rows, size_t k, size_t row0)
{
    const size_t rows = n_rows - row0 < Q4A_ILV_ROWS ? n_rows - row0 : Q4A_ILV_ROWS;
    int8_t *codes = (int8_t *)dst + row0 * k;
    __fp16 *steps = (__fp16 *)(dst + n_rows * k) + row0 * (k / HC_Q8_BLOCK);
    for (size_t r = 0; r < rows; r++)
        for (size_t b = 0; b < k / HC_Q8_BLOCK; b++) {
            int8_t q[HC_Q8_BLOCK];
            steps[b * rows + r] = hc_q8_quantize_block(src + (row0 + r) * k + b * HC_Q8_BLOCK, q);
            memcpy(codes + (2 * b * rows + r) * 16, q, 16);
            memcpy(codes + ((2 * b + 1) * rows + r) * 16, q + 16, 16);
        }
}

#endif
