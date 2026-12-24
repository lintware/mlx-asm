#ifndef QWEN4_Q4A_INTERLEAVE_H
#define QWEN4_Q4A_INTERLEAVE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define Q4A_ILV_ROWS 32
#define Q4A_ILV_MAX_K 10240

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

#endif
