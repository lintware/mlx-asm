#define _POSIX_C_SOURCE 200809L
#include "minicpmo.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <mach/task_info.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

double mcpo_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

void mcpo_get_mem_mb(double *rss_mb, double *phys_mb)
{
    if (rss_mb) *rss_mb = 0.0;
    if (phys_mb) *phys_mb = 0.0;
#ifdef __APPLE__
    mach_task_basic_info_data_t binfo;
    mach_msg_type_number_t bcount = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&binfo, &bcount) == KERN_SUCCESS) {
        if (rss_mb) *rss_mb = (double)binfo.resident_size / (1024.0 * 1024.0);
    }
    task_vm_info_data_t vinfo;
    mach_msg_type_number_t vcount = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vinfo, &vcount) == KERN_SUCCESS) {
        if (phys_mb) *phys_mb = (double)vinfo.phys_footprint / (1024.0 * 1024.0);
    }
#else
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp) return;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        unsigned long kb = 0;
        if (sscanf(line, "VmRSS: %lu kB", &kb) == 1) {
            if (rss_mb) *rss_mb = (double)kb / 1024.0;
            if (phys_mb && *phys_mb == 0.0) *phys_mb = (double)kb / 1024.0;
        } else if (sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
            if (phys_mb) *phys_mb = (double)kb / 1024.0;
        }
    }
    fclose(fp);
#endif
}

float mcpo_fp16_to_f32(uint16_t h)
{
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 127 - 14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t mcpo_f32_to_fp16(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t s = (bits >> 16) & 0x8000u;
    int32_t e = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = bits & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half_bit = 1u << (shift - 1);
        uint32_t rounded = (m + half_bit + ((m >> shift) & 1u) - 1u) >> shift;
        return (uint16_t)(s | rounded);
    }
    if (e >= 31) {
        if (e == 143 && m != 0) return (uint16_t)(s | 0x7E00u | (m >> 13));
        return (uint16_t)(s | 0x7C00u);
    }
    uint32_t rounded = m + 0x00000FFFu + ((m >> 13) & 1u);
    if (rounded & 0x00800000u) {
        rounded = 0;
        e++;
        if (e >= 31) return (uint16_t)(s | 0x7C00u);
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | (rounded >> 13));
}

float mcpo_bf16_to_f32(uint16_t b)
{
    uint32_t bits = ((uint32_t)b) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t rd_u16_le(const uint8_t *p)
{
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t rd_u32_le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t rd_u64_le(const uint8_t *p)
{
    return (uint64_t)rd_u32_le(p) | ((uint64_t)rd_u32_le(p + 4) << 32);
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

size_t mcpo_ggml_row_bytes(uint32_t ggml_type, size_t k)
{
    switch (ggml_type) {
        case GGUF_TYPE_F32:  return k * 4;
        case GGUF_TYPE_F16:  return k * 2;
        case GGUF_TYPE_BF16: return k * 2;
        case GGUF_TYPE_Q8_0: return (k / 32) * 34;
        case GGUF_TYPE_Q4_0: return (k / 32) * 18;
        case GGUF_TYPE_Q4_K: return (k / 256) * 144;
        case GGUF_TYPE_Q6_K: return (k / 256) * 210;
        default: return 0;
    }
}

void mcpo_dequant_row(const void *src, uint32_t ggml_type, size_t k, float *dst)
{
    const uint8_t *p = (const uint8_t *)src;
    if (ggml_type == GGUF_TYPE_F32) {
        memcpy(dst, src, k * sizeof(float));
        return;
    }
    if (ggml_type == GGUF_TYPE_F16) {
        for (size_t i = 0; i < k; i++) dst[i] = mcpo_fp16_to_f32(rd_u16_le(p + i * 2));
        return;
    }
    if (ggml_type == GGUF_TYPE_BF16) {
        for (size_t i = 0; i < k; i++) dst[i] = mcpo_bf16_to_f32(rd_u16_le(p + i * 2));
        return;
    }
    if (ggml_type == GGUF_TYPE_Q8_0) {
        size_t nb = k / 32;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *bp = p + b * 34;
            float d = mcpo_fp16_to_f32(rd_u16_le(bp));
            const int8_t *qs = (const int8_t *)(bp + 2);
            for (size_t i = 0; i < 32; i++) dst[b * 32 + i] = d * (float)qs[i];
        }
        return;
    }
    if (ggml_type == GGUF_TYPE_Q4_0) {
        size_t nb = k / 32;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *bp = p + b * 18;
            float d = mcpo_fp16_to_f32(rd_u16_le(bp));
            const uint8_t *qs = bp + 2;
            for (size_t i = 0; i < 16; i++) {
                int lo = (int)(qs[i] & 0x0Fu) - 8;
                int hi = (int)(qs[i] >> 4) - 8;
                dst[b * 32 + i] = d * (float)lo;
                dst[b * 32 + i + 16] = d * (float)hi;
            }
        }
        return;
    }
    if (ggml_type == GGUF_TYPE_Q4_K) {
        size_t nb = k / 256;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *bp = p + b * 144;
            float d = mcpo_fp16_to_f32(rd_u16_le(bp));
            float dmin = mcpo_fp16_to_f32(rd_u16_le(bp + 2));
            const uint8_t *sc = bp + 4;
            const uint8_t *q = bp + 16;
            float *y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s0, m0, s1, m1;
                get_scale_min_k4(is + 0, sc, &s0, &m0);
                get_scale_min_k4(is + 1, sc, &s1, &m1);
                float d1 = d * (float)s0;
                float min1 = dmin * (float)m0;
                float d2 = d * (float)s1;
                float min2 = dmin * (float)m1;
                for (int l = 0; l < 32; l++) y[l] = d1 * (float)(q[l] & 0x0Fu) - min1;
                for (int l = 0; l < 32; l++) y[l + 32] = d2 * (float)(q[l] >> 4) - min2;
                y += 64;
                q += 32;
                is += 2;
            }
        }
        return;
    }
    if (ggml_type == GGUF_TYPE_Q6_K) {
        size_t nb = k / 256;
        for (size_t b = 0; b < nb; b++) {
            const uint8_t *bp = p + b * 210;
            const uint8_t *ql = bp;
            const uint8_t *qh = bp + 128;
            const int8_t *sc = (const int8_t *)(bp + 192);
            float d = mcpo_fp16_to_f32(rd_u16_le(bp + 208));
            float *y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    memset(dst, 0, k * sizeof(float));
}

size_t mcpo_q4a_padded_rows(size_t n_rows)
{
    return (n_rows + 31u) & ~(size_t)31u;
}

size_t mcpo_q4a_matrix_bytes(size_t n_rows, size_t k)
{
    size_t n_pad = mcpo_q4a_padded_rows(n_rows);
    return n_pad * (k / 2u) + n_pad * (k / 64u) * 4u;
}

void mcpo_quantize_rows_to_q4a(const void *src, uint32_t ggml_type,
                               size_t n_rows, size_t k,
                               size_t strip_idx, uint8_t *dst_q4a)
{
    size_t ng = k / 64u;
    size_t n_pad = mcpo_q4a_padded_rows(n_rows);
    size_t row_bytes = mcpo_ggml_row_bytes(ggml_type, k);
    size_t r_start = strip_idx * 32u;
    if (r_start >= n_rows) return;
    size_t r_end = r_start + 32u;
    if (r_end > n_rows) r_end = n_rows;
    uint8_t *dm_all = dst_q4a + n_pad * (k / 2u);
    float *row_f = (float *)malloc(k * sizeof(float));
    if (!row_f) return;

    for (size_t r = r_start; r < r_end; r++) {
        size_t lr = r - r_start;
        mcpo_dequant_row((const uint8_t *)src + r * row_bytes, ggml_type, k, row_f);
        for (size_t g = 0; g < ng; g++) {
            const float *xp = row_f + g * 64u;
            float mn = xp[0];
            float mx = xp[0];
            for (size_t i = 1; i < 64u; i++) {
                if (xp[i] < mn) mn = xp[i];
                if (xp[i] > mx) mx = xp[i];
            }
            float sc = (mx - mn) / 15.0f;
            float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
            uint16_t h_sc = mcpo_f32_to_fp16(sc);
            uint16_t h_mn = mcpo_f32_to_fp16(mn);
            float q_sc = mcpo_fp16_to_f32(h_sc);
            float q_mn = mcpo_fp16_to_f32(h_mn);
            if (q_sc > 1e-12f) inv = 1.0f / q_sc;
            size_t gb = strip_idx * ng + g;
            uint8_t *qd = dst_q4a + (gb * 32u + lr) * 32u;
            for (size_t i = 0; i < 32u; i++) {
                int v0 = (int)lrintf((xp[2u * i] - q_mn) * inv);
                int v1 = (int)lrintf((xp[2u * i + 1u] - q_mn) * inv);
                if (v0 < 0) v0 = 0;
                if (v0 > 15) v0 = 15;
                if (v1 < 0) v1 = 0;
                if (v1 > 15) v1 = 15;
                qd[i] = (uint8_t)((v0 & 0x0F) | ((v1 & 0x0F) << 4));
            }
            uint8_t *dmd = dm_all + (gb * 32u + lr) * 4u;
            dmd[0] = (uint8_t)(h_sc & 0xFFu);
            dmd[1] = (uint8_t)(h_sc >> 8);
            dmd[2] = (uint8_t)(h_mn & 0xFFu);
            dmd[3] = (uint8_t)(h_mn >> 8);
        }
    }
    for (size_t lr = r_end - r_start; lr < 32u; lr++) {
        for (size_t g = 0; g < ng; g++) {
            size_t gb = strip_idx * ng + g;
            memset(dst_q4a + (gb * 32u + lr) * 32u, 0, 32u);
            memset(dm_all + (gb * 32u + lr) * 4u, 0, 4u);
        }
    }
    free(row_f);
}

void mcpo_quantize_matrix_to_q4a(const void *src, uint32_t ggml_type,
                                 size_t n_rows, size_t k, uint8_t *dst_q4a)
{
    size_t n_strips = (n_rows + 31u) / 32u;
    for (size_t s = 0; s < n_strips; s++) {
        mcpo_quantize_rows_to_q4a(src, ggml_type, n_rows, k, s, dst_q4a);
    }
}

void mcpo_dequant_row_q4a(const uint8_t *src_q4a, size_t n_rows, size_t k,
                          size_t row, float *dst)
{
    size_t ng = k / 64u;
    size_t n_pad = mcpo_q4a_padded_rows(n_rows);
    size_t s = row >> 5;
    size_t lr = row & 31u;
    const uint8_t *dm_all = src_q4a + n_pad * (k / 2u);
    for (size_t g = 0; g < ng; g++) {
        size_t gb = s * ng + g;
        const uint8_t *qd = src_q4a + (gb * 32u + lr) * 32u;
        const uint8_t *dmd = dm_all + (gb * 32u + lr) * 4u;
        float sc = mcpo_fp16_to_f32(rd_u16_le(dmd));
        float mn = mcpo_fp16_to_f32(rd_u16_le(dmd + 2));
        for (size_t i = 0; i < 32u; i++) {
            dst[g * 64u + 2u * i] = (float)(qd[i] & 0x0Fu) * sc + mn;
            dst[g * 64u + 2u * i + 1u] = (float)(qd[i] >> 4) * sc + mn;
        }
    }
}

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int bad;
} kv_rd_t;

static int kvr_bytes(kv_rd_t *r, void *out, size_t n)
{
    if ((size_t)(r->end - r->p) < n) {
        r->bad = 1;
        return -1;
    }
    if (out) memcpy(out, r->p, n);
    r->p += n;
    return 0;
}

static uint32_t kvr_u32(kv_rd_t *r)
{
    uint8_t b[4] = {0};
    kvr_bytes(r, b, 4);
    return rd_u32_le(b);
}

static int32_t kvr_i32(kv_rd_t *r)
{
    return (int32_t)kvr_u32(r);
}

static uint64_t kvr_u64(kv_rd_t *r)
{
    uint8_t b[8] = {0};
    kvr_bytes(r, b, 8);
    return rd_u64_le(b);
}

static float kvr_f32(kv_rd_t *r)
{
    uint32_t u = kvr_u32(r);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static int kvr_str(kv_rd_t *r, const char **ptr, uint32_t *len)
{
    uint64_t n = kvr_u64(r);
    if (r->bad || (size_t)(r->end - r->p) < n || n > 0x7FFFFFFFu) {
        r->bad = 1;
        return -1;
    }
    if (ptr) *ptr = (const char *)r->p;
    if (len) *len = (uint32_t)n;
    r->p += n;
    return 0;
}

static int kvr_skip(kv_rd_t *r, uint32_t t, int depth)
{
    if (depth > 8) {
        r->bad = 1;
        return -1;
    }
    switch (t) {
        case 0: case 1: case 7: return kvr_bytes(r, NULL, 1);
        case 2: case 3:         return kvr_bytes(r, NULL, 2);
        case 4: case 5: case 6: return kvr_bytes(r, NULL, 4);
        case 10: case 11: case 12: return kvr_bytes(r, NULL, 8);
        case 8: return kvr_str(r, NULL, NULL);
        case 9: {
            uint32_t et = kvr_u32(r);
            uint64_t cnt = kvr_u64(r);
            if (r->bad) return -1;
            for (uint64_t i = 0; i < cnt; i++) {
                if (kvr_skip(r, et, depth + 1) != 0) return -1;
            }
            return 0;
        }
        default:
            r->bad = 1;
            return -1;
    }
}

static int kv_eq(const char *k, uint32_t kl, const char *lit)
{
    size_t n = strlen(lit);
    return kl == n && memcmp(k, lit, n) == 0;
}

static int kv_ends(const char *k, uint32_t kl, const char *suf)
{
    size_t n = strlen(suf);
    return kl >= n && memcmp(k + kl - n, suf, n) == 0;
}

static uint32_t kvr_uint_scalar(kv_rd_t *r, uint32_t vt)
{
    if (vt == 4) return kvr_u32(r);
    if (vt == 5) return (uint32_t)kvr_i32(r);
    if (vt == 10) return (uint32_t)kvr_u64(r);
    kvr_skip(r, vt, 0);
    return 0;
}

int mcpo_parse_llm_cfg(const gguf_file_t *g, mcpo_llm_cfg_t *cfg)
{
    if (!g || !g->mmap_base || g->mmap_size < 24) return -1;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers = g->n_layers ? g->n_layers : 40u;
    cfg->n_embd = g->n_embd ? g->n_embd : 2048u;
    cfg->n_heads = g->n_heads ? g->n_heads : 16u;
    cfg->n_kv_heads = g->n_kv_heads ? g->n_kv_heads : 2u;
    cfg->head_dim = g->head_dim ? g->head_dim : 256u;
    cfg->n_experts = 256u;
    cfg->n_experts_used = 8u;
    cfg->n_ff_exp = g->n_ff ? g->n_ff : 512u;
    cfg->n_ff_shexp = 512u;
    cfg->ssm_conv_kernel = 4u;
    cfg->ssm_state_size = 128u;
    cfg->ssm_group_count = 16u;
    cfg->ssm_dt_rank = 32u;
    cfg->ssm_inner_size = 4096u;
    cfg->full_attn_interval = 4u;
    cfg->rope_dim = 64u;
    cfg->rope_sections[0] = 11u;
    cfg->rope_sections[1] = 11u;
    cfg->rope_sections[2] = 10u;
    cfg->rope_sections[3] = 0u;
    cfg->rope_theta = g->rope_theta > 0.0f ? g->rope_theta : 10000000.0f;
    cfg->rms_eps = g->rms_eps > 0.0f ? g->rms_eps : 1e-6f;
    cfg->context_len = g->context_len ? g->context_len : 262144u;
    cfg->vocab_size = g->vocab_size;
    cfg->bos_id = g->bos_id;
    cfg->eos_id = g->eos_id;
    cfg->pad_id = 248044u;
    cfg->gdn_head_tiled = 1;
    cfg->norm_add_one = 0;

    kv_rd_t r = { (const uint8_t *)g->mmap_base + 4, (const uint8_t *)g->mmap_base + g->mmap_size, 0 };
    (void)kvr_u32(&r);
    (void)kvr_u64(&r);
    uint64_t n_kv = kvr_u64(&r);
    if (r.bad) return -1;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint32_t kl = 0;
        if (kvr_str(&r, &k, &kl) != 0) return -1;
        uint32_t vt = kvr_u32(&r);
        if (r.bad) return -1;

        if (kv_ends(k, kl, ".expert_count")) {
            cfg->n_experts = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".expert_used_count")) {
            cfg->n_experts_used = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".expert_feed_forward_length")) {
            cfg->n_ff_exp = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".expert_shared_feed_forward_length")) {
            cfg->n_ff_shexp = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".ssm.conv_kernel")) {
            cfg->ssm_conv_kernel = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".ssm.state_size")) {
            cfg->ssm_state_size = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".ssm.group_count")) {
            cfg->ssm_group_count = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".ssm.time_step_rank")) {
            cfg->ssm_dt_rank = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".ssm.inner_size")) {
            cfg->ssm_inner_size = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".full_attention_interval")) {
            cfg->full_attn_interval = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".rope.dimension_count")) {
            cfg->rope_dim = kvr_uint_scalar(&r, vt);
        } else if (kv_ends(k, kl, ".rope.dimension_sections") && vt == 9) {
            uint32_t et = kvr_u32(&r);
            uint64_t cnt = kvr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) {
                uint32_t v = kvr_uint_scalar(&r, et);
                if (j < 4) cfg->rope_sections[j] = v;
            }
        } else if (kv_eq(k, kl, "tokenizer.ggml.padding_token_id")) {
            cfg->pad_id = kvr_uint_scalar(&r, vt);
        } else {
            if (kvr_skip(&r, vt, 0) != 0) return -1;
        }
        if (r.bad) return -1;
    }

    const gguf_tensor_t *emb = gguf_find_tensor(g, "token_embd.weight");
    if (emb && emb->ndims >= 2) {
        cfg->n_embd = (uint32_t)emb->dims[0];
        if (cfg->vocab_size == 0) cfg->vocab_size = (uint32_t)emb->dims[1];
    }
    cfg->n_gdn_layers = 0;
    cfg->n_attn_layers = 0;
    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        if (mcpo_llm_layer_is_gdn(cfg, l)) cfg->n_gdn_layers++;
        else cfg->n_attn_layers++;
    }
    return 0;
}

int mcpo_llm_layer_is_gdn(const mcpo_llm_cfg_t *cfg, uint32_t layer)
{
    if (cfg->full_attn_interval == 0) return 0;
    return ((layer + 1u) % cfg->full_attn_interval) != 0;
}

int mcpo_parse_vision_cfg(const gguf_file_t *g, mcpo_vision_cfg_t *cfg)
{
    if (!g || !g->mmap_base || g->mmap_size < 24) return -1;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers = 27u;
    cfg->n_embd = 1152u;
    cfg->n_ff = 4304u;
    cfg->n_heads = 16u;
    cfg->patch_size = 14u;
    cfg->image_size = 448u;
    cfg->pos_grid = 70u;
    cfg->insert_layer_id = 6u;
    cfg->merger_ff = 17216u;
    cfg->mm_dim = 4608u;
    cfg->out_dim = 2048u;
    cfg->ln_eps = 1e-6f;
    for (int c = 0; c < 3; c++) {
        cfg->norm_mean[c] = 0.5f;
        cfg->norm_std[c] = 0.5f;
    }

    kv_rd_t r = { (const uint8_t *)g->mmap_base + 4, (const uint8_t *)g->mmap_base + g->mmap_size, 0 };
    (void)kvr_u32(&r);
    (void)kvr_u64(&r);
    uint64_t n_kv = kvr_u64(&r);
    if (r.bad) return -1;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint32_t kl = 0;
        if (kvr_str(&r, &k, &kl) != 0) return -1;
        uint32_t vt = kvr_u32(&r);
        if (r.bad) return -1;

        if (kv_eq(k, kl, "clip.vision.block_count")) {
            cfg->n_layers = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "clip.vision.embedding_length")) {
            cfg->n_embd = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "clip.vision.feed_forward_length")) {
            cfg->n_ff = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "clip.vision.attention.head_count")) {
            cfg->n_heads = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "clip.vision.patch_size")) {
            cfg->patch_size = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "clip.vision.image_size")) {
            cfg->image_size = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "clip.vision.attention.layer_norm_epsilon") && vt == 6) {
            cfg->ln_eps = kvr_f32(&r);
        } else if (kv_eq(k, kl, "clip.vision.image_mean") && vt == 9) {
            uint32_t et = kvr_u32(&r);
            uint64_t cnt = kvr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) {
                float v = (et == 6) ? kvr_f32(&r) : 0.5f;
                if (j < 3) cfg->norm_mean[j] = v;
            }
        } else if (kv_eq(k, kl, "clip.vision.image_std") && vt == 9) {
            uint32_t et = kvr_u32(&r);
            uint64_t cnt = kvr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) {
                float v = (et == 6) ? kvr_f32(&r) : 0.5f;
                if (j < 3) cfg->norm_std[j] = v;
            }
        } else if (kv_eq(k, kl, "clip.vision.wa_layer_indexes") && vt == 9) {
            uint32_t et = kvr_u32(&r);
            uint64_t cnt = kvr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) {
                uint32_t v = kvr_uint_scalar(&r, et);
                if (j == 0) cfg->insert_layer_id = v;
            }
        } else {
            if (kvr_skip(&r, vt, 0) != 0) return -1;
        }
        if (r.bad) return -1;
    }

    cfg->head_dim = cfg->n_heads ? (cfg->n_embd / cfg->n_heads) : 0u;
    const gguf_tensor_t *pos = gguf_find_tensor(g, "v.position_embd.weight");
    if (pos && pos->ndims >= 2) {
        uint32_t side = (uint32_t)lrint(sqrt((double)pos->dims[1]));
        if (side * side == pos->dims[1]) cfg->pos_grid = side;
    }
    const gguf_tensor_t *mup = gguf_find_tensor(g, "v.vit_merger.ds_ffn_up.weight");
    if (mup && mup->ndims >= 2) cfg->merger_ff = (uint32_t)mup->dims[1];
    const gguf_tensor_t *mmd = gguf_find_tensor(g, "mm.down.weight");
    if (mmd && mmd->ndims >= 2) {
        cfg->mm_dim = (uint32_t)mmd->dims[0];
        cfg->out_dim = (uint32_t)mmd->dims[1];
    }
    return 0;
}

int mcpo_parse_audio_cfg(const gguf_file_t *g, mcpo_audio_cfg_t *cfg)
{
    if (!g || !g->mmap_base || g->mmap_size < 24) return -1;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_layers = 24u;
    cfg->d_model = 1024u;
    cfg->n_heads = 16u;
    cfg->n_ff = 4096u;
    cfg->n_mel = 80u;
    cfg->n_fft_bins = 201u;
    cfg->max_source_pos = 1500u;
    cfg->pool_step = 5u;
    cfg->out_dim = 2048u;
    cfg->ln_eps = 1e-5f;

    kv_rd_t r = { (const uint8_t *)g->mmap_base + 4, (const uint8_t *)g->mmap_base + g->mmap_size, 0 };
    (void)kvr_u32(&r);
    (void)kvr_u64(&r);
    uint64_t n_kv = kvr_u64(&r);
    if (r.bad) return -1;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint32_t kl = 0;
        if (kvr_str(&r, &k, &kl) != 0) return -1;
        uint32_t vt = kvr_u32(&r);
        if (r.bad) return -1;

        if (kv_eq(k, kl, "encoder_layers") || kv_eq(k, kl, "num_hidden_layers")) {
            cfg->n_layers = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "d_model")) {
            cfg->d_model = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "encoder_attention_heads")) {
            cfg->n_heads = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "encoder_ffn_dim")) {
            cfg->n_ff = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "n_mel")) {
            cfg->n_mel = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "n_fft")) {
            cfg->n_fft_bins = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "audio_pool_step")) {
            cfg->pool_step = kvr_uint_scalar(&r, vt);
        } else if (kv_eq(k, kl, "filters") && vt == 9) {
            uint32_t et = kvr_u32(&r);
            uint64_t cnt = kvr_u64(&r);
            if (et == 6 && (size_t)(r.end - r.p) >= cnt * 4u) {
                cfg->mel_filters = (const float *)r.p;
                r.p += cnt * 4u;
            } else {
                for (uint64_t j = 0; j < cnt; j++) {
                    if (kvr_skip(&r, et, 1) != 0) return -1;
                }
            }
        } else {
            if (kvr_skip(&r, vt, 0) != 0) return -1;
        }
        if (r.bad) return -1;
    }

    cfg->head_dim = cfg->n_heads ? (cfg->d_model / cfg->n_heads) : 0u;
    const gguf_tensor_t *pos = gguf_find_tensor(g, "encoder.positional_embedding");
    if (pos && pos->ndims >= 2) cfg->max_source_pos = (uint32_t)pos->dims[1];
    const gguf_tensor_t *p2 = gguf_find_tensor(g, "audio_projector.linear2.weight");
    if (p2 && p2->ndims >= 2) cfg->out_dim = (uint32_t)p2->dims[1];
    return 0;
}

size_t mcpo_format_chat_prompt(const char *system_msg, const char *user_msg,
                               int enable_thinking, char *out, size_t cap)
{
    size_t n = 0;
    if (system_msg && system_msg[0]) {
        int w = snprintf(out + n, cap - n, "<|im_start|>system\n%s<|im_end|>\n", system_msg);
        if (w < 0 || (size_t)w >= cap - n) return 0;
        n += (size_t)w;
    }
    const char *tail = enable_thinking
        ? "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n"
        : "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    int w = snprintf(out + n, cap - n, tail, user_msg ? user_msg : "");
    if (w < 0 || (size_t)w >= cap - n) return 0;
    return n + (size_t)w;
}

static uint64_t xorshift64star(uint64_t *s)
{
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

typedef struct {
    int32_t id;
    float val;
} tok_cand_t;

static int cmp_cand_desc(const void *a, const void *b)
{
    const tok_cand_t *ca = (const tok_cand_t *)a;
    const tok_cand_t *cb = (const tok_cand_t *)b;
    return (cb->val > ca->val) - (cb->val < ca->val);
}

int mcpo_sample_token(const float *logits, uint32_t vocab_size,
                      const mcpo_gen_params_t *p, uint64_t *rng_state)
{
    if (!p || p->temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = logits[0];
        for (uint32_t i = 1; i < vocab_size; i++) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best_id = (int32_t)i;
            }
        }
        return best_id;
    }

    int k = (p->top_k > 0 && (uint32_t)p->top_k < vocab_size) ? p->top_k : 64;
    tok_cand_t *cands = (tok_cand_t *)malloc((size_t)k * sizeof(tok_cand_t));
    if (!cands) return 0;
    int count = 0;
    float min_v = -1e30f;
    int min_i = 0;
    for (uint32_t i = 0; i < vocab_size; i++) {
        float v = logits[i];
        if (count < k) {
            cands[count].id = (int32_t)i;
            cands[count].val = v;
            if (count == 0 || v < min_v) {
                min_v = v;
                min_i = count;
            }
            count++;
        } else if (v > min_v) {
            cands[min_i].id = (int32_t)i;
            cands[min_i].val = v;
            min_v = cands[0].val;
            min_i = 0;
            for (int j = 1; j < k; j++) {
                if (cands[j].val < min_v) {
                    min_v = cands[j].val;
                    min_i = j;
                }
            }
        }
    }
    qsort(cands, (size_t)count, sizeof(tok_cand_t), cmp_cand_desc);

    float inv_t = 1.0f / p->temperature;
    float mx = cands[0].val * inv_t;
    float sum = 0.0f;
    for (int i = 0; i < count; i++) {
        cands[i].val = expf(cands[i].val * inv_t - mx);
        sum += cands[i].val;
    }
    float cutoff = (p->top_p > 0.0f && p->top_p < 1.0f) ? (p->top_p * sum) : sum;
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < count; i++) {
        cum += cands[i].val;
        keep = i + 1;
        if (cum >= cutoff) break;
    }
    double u = (double)(xorshift64star(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    float target = (float)(u * (double)cum);
    float acc = 0.0f;
    int32_t chosen = cands[keep - 1].id;
    for (int i = 0; i < keep; i++) {
        acc += cands[i].val;
        if (acc >= target) {
            chosen = cands[i].id;
            break;
        }
    }
    free(cands);
    return chosen;
}

int mcpo_load_wav_16k(const char *path, float **out_pcm, size_t *out_n)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 44) {
        fclose(fp);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz);
    if (!buf) {
        fclose(fp);
        return -1;
    }
    if (fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) {
        free(buf);
        return -1;
    }

    uint16_t audio_fmt = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t *data_ptr = NULL;
    uint32_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= (size_t)fsz) {
        uint32_t csz = rd_u32_le(buf + pos + 4);
        if (pos + 8 + csz > (size_t)fsz) break;
        if (memcmp(buf + pos, "fmt ", 4) == 0 && csz >= 16) {
            audio_fmt = rd_u16_le(buf + pos + 8);
            channels = rd_u16_le(buf + pos + 10);
            sample_rate = rd_u32_le(buf + pos + 12);
            bits_per_sample = rd_u16_le(buf + pos + 22);
        } else if (memcmp(buf + pos, "data", 4) == 0) {
            data_ptr = buf + pos + 8;
            data_size = csz;
        }
        pos += 8 + csz + (csz & 1u);
    }

    if (!data_ptr || channels == 0 || sample_rate == 0) {
        free(buf);
        return -1;
    }
    size_t bytes_per_sample = bits_per_sample / 8u;
    if (bytes_per_sample == 0) {
        free(buf);
        return -1;
    }
    size_t n_frames = data_size / (bytes_per_sample * channels);
    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) {
        free(buf);
        return -1;
    }
    for (size_t i = 0; i < n_frames; i++) {
        double acc = 0.0;
        for (uint16_t c = 0; c < channels; c++) {
            const uint8_t *sp = data_ptr + (i * channels + c) * bytes_per_sample;
            if (audio_fmt == 1 && bits_per_sample == 16) {
                int16_t v = (int16_t)rd_u16_le(sp);
                acc += (double)v / 32768.0;
            } else if (audio_fmt == 3 && bits_per_sample == 32) {
                uint32_t u = rd_u32_le(sp);
                float f;
                memcpy(&f, &u, sizeof(f));
                acc += (double)f;
            }
        }
        mono[i] = (float)(acc / (double)channels);
    }
    free(buf);

    if (sample_rate == 16000u) {
        *out_pcm = mono;
        *out_n = n_frames;
        return 0;
    }
    size_t out_len = (size_t)((uint64_t)n_frames * 16000u / sample_rate);
    if (out_len == 0) out_len = 1;
    float *res = (float *)malloc(out_len * sizeof(float));
    if (!res) {
        free(mono);
        return -1;
    }
    double ratio = (double)sample_rate / 16000.0;
    for (size_t i = 0; i < out_len; i++) {
        double src_pos = (double)i * ratio;
        size_t i0 = (size_t)src_pos;
        size_t i1 = (i0 + 1 < n_frames) ? (i0 + 1) : (n_frames - 1);
        double frac = src_pos - (double)i0;
        res[i] = (float)((1.0 - frac) * mono[i0] + frac * mono[i1]);
    }
    free(mono);
    *out_pcm = res;
    *out_n = out_len;
    return 0;
}

static float g_stft_hann[400];
static float g_stft_cos[201 * 400];
static float g_stft_sin[201 * 400];
static int g_stft_ready = 0;

static void ensure_stft_tables(void)
{
    if (g_stft_ready) return;
    const uint32_t n_fft = 400u;
    const uint32_t n_bins = 201u;
    for (uint32_t i = 0; i < n_fft; i++) {
        g_stft_hann[i] = 0.5f * (1.0f - cosf((float)(2.0 * M_PI * (double)i / (double)n_fft)));
    }
    for (uint32_t k = 0; k < n_bins; k++) {
        double w = 2.0 * M_PI * (double)k / (double)n_fft;
        for (uint32_t n = 0; n < n_fft; n++) {
            g_stft_cos[k * n_fft + n] = (float)cos(w * (double)n);
            g_stft_sin[k * n_fft + n] = (float)(-sin(w * (double)n));
        }
    }
    g_stft_ready = 1;
}

int mcpo_audio_wav_to_mel(const float *pcm, size_t n_samples,
                          const float *mel_filters, uint32_t n_mel, uint32_t n_fft_bins,
                          float **out_mel, uint32_t *out_frames)
{
    const uint32_t n_fft = 400u;
    const uint32_t hop = 160u;
    const uint32_t pad = n_fft / 2u;
    if (!pcm || n_samples == 0 || !mel_filters || n_fft_bins != (n_fft / 2u + 1u)) return -1;

    ensure_stft_tables();
    uint32_t n_frames = (uint32_t)(n_samples / hop);
    if (n_frames == 0) n_frames = 1;

    float *mel = (float *)malloc((size_t)n_mel * n_frames * sizeof(float));
    if (!mel) return -1;

#ifdef __APPLE__
    float *frame_max = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!frame_max) { free(mel); return -1; }
    dispatch_apply(n_frames, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t f_sz) {
        uint32_t f = (uint32_t)f_sz;
        float frame[400];
        float mag2[201];
        int64_t center = (int64_t)(f * hop);
        for (uint32_t i = 0; i < n_fft; i++) {
            int64_t idx = center + (int64_t)i - (int64_t)pad;
            if (idx < 0) idx = -idx;
            if (idx >= (int64_t)n_samples) idx = 2 * (int64_t)n_samples - 2 - idx;
            if (idx < 0) idx = 0;
            if (idx >= (int64_t)n_samples) idx = (int64_t)n_samples - 1;
            frame[i] = pcm[idx] * g_stft_hann[i];
        }
        for (uint32_t k = 0; k < n_fft_bins; k++) {
            const float *ct = g_stft_cos + k * n_fft;
            const float *st = g_stft_sin + k * n_fft;
            float re0 = 0.0f, re1 = 0.0f, re2 = 0.0f, re3 = 0.0f;
            float im0 = 0.0f, im1 = 0.0f, im2 = 0.0f, im3 = 0.0f;
            for (uint32_t n = 0; n < n_fft; n += 4u) {
                float f0 = frame[n], f1 = frame[n + 1u], f2 = frame[n + 2u], f3 = frame[n + 3u];
                re0 += f0 * ct[n];      im0 += f0 * st[n];
                re1 += f1 * ct[n + 1u]; im1 += f1 * st[n + 1u];
                re2 += f2 * ct[n + 2u]; im2 += f2 * st[n + 2u];
                re3 += f3 * ct[n + 3u]; im3 += f3 * st[n + 3u];
            }
            float re = (re0 + re1) + (re2 + re3);
            float im = (im0 + im1) + (im2 + im3);
            mag2[k] = re * re + im * im;
        }
        float fmax = -1e30f;
        for (uint32_t m = 0; m < n_mel; m++) {
            const float *filt = mel_filters + (size_t)m * n_fft_bins;
            float acc = 0.0f;
            for (uint32_t k = 0; k < n_fft_bins; k++) acc += filt[k] * mag2[k];
            if (acc < 1e-10f) acc = 1e-10f;
            float lg = log10f(acc);
            mel[(size_t)m * n_frames + f] = lg;
            if (lg > fmax) fmax = lg;
        }
        frame_max[f] = fmax;
    });
    float max_log = -1e30f;
    for (uint32_t f = 0; f < n_frames; f++) {
        if (frame_max[f] > max_log) max_log = frame_max[f];
    }
    free(frame_max);
#else
    float frame[400];
    float mag2[201];
    float max_log = -1e30f;

    for (uint32_t f = 0; f < n_frames; f++) {
        int64_t center = (int64_t)(f * hop);
        for (uint32_t i = 0; i < n_fft; i++) {
            int64_t idx = center + (int64_t)i - (int64_t)pad;
            if (idx < 0) idx = -idx;
            if (idx >= (int64_t)n_samples) idx = 2 * (int64_t)n_samples - 2 - idx;
            if (idx < 0) idx = 0;
            if (idx >= (int64_t)n_samples) idx = (int64_t)n_samples - 1;
            frame[i] = pcm[idx] * g_stft_hann[i];
        }
        for (uint32_t k = 0; k < n_fft_bins; k++) {
            const float *ct = g_stft_cos + k * n_fft;
            const float *st = g_stft_sin + k * n_fft;
            float re0 = 0.0f, re1 = 0.0f, re2 = 0.0f, re3 = 0.0f;
            float im0 = 0.0f, im1 = 0.0f, im2 = 0.0f, im3 = 0.0f;
            for (uint32_t n = 0; n < n_fft; n += 4u) {
                float f0 = frame[n], f1 = frame[n + 1u], f2 = frame[n + 2u], f3 = frame[n + 3u];
                re0 += f0 * ct[n];      im0 += f0 * st[n];
                re1 += f1 * ct[n + 1u]; im1 += f1 * st[n + 1u];
                re2 += f2 * ct[n + 2u]; im2 += f2 * st[n + 2u];
                re3 += f3 * ct[n + 3u]; im3 += f3 * st[n + 3u];
            }
            float re = (re0 + re1) + (re2 + re3);
            float im = (im0 + im1) + (im2 + im3);
            mag2[k] = re * re + im * im;
        }
        for (uint32_t m = 0; m < n_mel; m++) {
            const float *filt = mel_filters + (size_t)m * n_fft_bins;
            float acc = 0.0f;
            for (uint32_t k = 0; k < n_fft_bins; k++) acc += filt[k] * mag2[k];
            if (acc < 1e-10f) acc = 1e-10f;
            float lg = log10f(acc);
            mel[(size_t)m * n_frames + f] = lg;
            if (lg > max_log) max_log = lg;
        }
    }
#endif

    float floor_v = max_log - 8.0f;
    size_t total = (size_t)n_mel * n_frames;
    for (size_t i = 0; i < total; i++) {
        float v = mel[i] < floor_v ? floor_v : mel[i];
        mel[i] = (v + 4.0f) * 0.25f;
    }

    *out_mel = mel;
    *out_frames = n_frames;
    return 0;
}

int mcpo_load_image_ppm(const char *path, uint8_t **out_rgb, uint32_t *out_w, uint32_t *out_h)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    char magic[3] = {0};
    if (fscanf(fp, "%2s", magic) != 1 || strcmp(magic, "P6") != 0) {
        fclose(fp);
        return -1;
    }
    int c = fgetc(fp);
    while (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '#') {
        if (c == '#') {
            while ((c = fgetc(fp)) != '\n' && c != EOF) {}
        }
        c = fgetc(fp);
    }
    ungetc(c, fp);
    unsigned w = 0, h = 0, maxv = 0;
    if (fscanf(fp, "%u %u %u", &w, &h, &maxv) != 3 || maxv != 255 || w == 0 || h == 0) {
        fclose(fp);
        return -1;
    }
    (void)fgetc(fp);
    size_t nb = (size_t)w * h * 3u;
    uint8_t *rgb = (uint8_t *)malloc(nb);
    if (!rgb) {
        fclose(fp);
        return -1;
    }
    if (fread(rgb, 1, nb, fp) != nb) {
        free(rgb);
        fclose(fp);
        return -1;
    }
    fclose(fp);
    *out_rgb = rgb;
    *out_w = w;
    *out_h = h;
    return 0;
}

void mcpo_preprocess_image_rgb(const uint8_t *rgb, uint32_t src_w, uint32_t src_h,
                               uint32_t dst_h, uint32_t dst_w,
                               const float mean[3], const float stdv[3],
                               float *out_chw)
{
    for (uint32_t y = 0; y < dst_h; y++) {
        float sy = ((float)y + 0.5f) * (float)src_h / (float)dst_h - 0.5f;
        if (sy < 0.0f) sy = 0.0f;
        uint32_t y0 = (uint32_t)sy;
        uint32_t y1 = (y0 + 1 < src_h) ? (y0 + 1) : (src_h - 1);
        float fy = sy - (float)y0;
        for (uint32_t x = 0; x < dst_w; x++) {
            float sx = ((float)x + 0.5f) * (float)src_w / (float)dst_w - 0.5f;
            if (sx < 0.0f) sx = 0.0f;
            uint32_t x0 = (uint32_t)sx;
            uint32_t x1 = (x0 + 1 < src_w) ? (x0 + 1) : (src_w - 1);
            float fx = sx - (float)x0;
            for (uint32_t c = 0; c < 3; c++) {
                float p00 = (float)rgb[(y0 * src_w + x0) * 3u + c];
                float p01 = (float)rgb[(y0 * src_w + x1) * 3u + c];
                float p10 = (float)rgb[(y1 * src_w + x0) * 3u + c];
                float p11 = (float)rgb[(y1 * src_w + x1) * 3u + c];
                float v = (p00 * (1.0f - fx) + p01 * fx) * (1.0f - fy) +
                          (p10 * (1.0f - fx) + p11 * fx) * fy;
                float norm = (v / 255.0f - mean[c]) / stdv[c];
                out_chw[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] = norm;
            }
        }
    }
}

static inline float silu_f(float x)
{
    return x / (1.0f + expf(-x));
}

static inline float sigmoid_f(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

static inline float softplus_f(float x)
{
    return x > 20.0f ? x : log1pf(expf(x));
}

static inline float gelu_exact_f(float x)
{
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

static inline float gelu_tanh_f(float x)
{
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static void rmsnorm_f32(const float *x, const float *w, uint32_t n, float eps, int add_one, float *out)
{
    double ss = 0.0;
    for (uint32_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        float wi = add_one ? (1.0f + w[i]) : w[i];
        out[i] = x[i] * inv * wi;
    }
}

static void layernorm_f32(const float *x, const float *w, const float *b, uint32_t n, float eps, float *out)
{
    double mean = 0.0;
    for (uint32_t i = 0; i < n; i++) mean += (double)x[i];
    mean /= (double)n;
    double var = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf((float)(var / (double)n) + eps);
    for (uint32_t i = 0; i < n; i++) {
        float v = ((float)((double)x[i] - mean)) * inv;
        if (w) v *= w[i];
        if (b) v += b[i];
        out[i] = v;
    }
}

static void matvec_gguf(const gguf_file_t *g, const gguf_tensor_t *t,
                        const float *x, float *y, uint32_t n_rows, uint32_t k,
                        uint64_t slice_idx, float *tmp_row)
{
    const uint8_t *base = (const uint8_t *)gguf_tensor_data(g, t);
    size_t row_bytes = mcpo_ggml_row_bytes(t->ggml_type, k);
    base += slice_idx * (size_t)n_rows * row_bytes;
    for (uint32_t r = 0; r < n_rows; r++) {
        mcpo_dequant_row(base + (size_t)r * row_bytes, t->ggml_type, k, tmp_row);
        double acc = 0.0;
        for (uint32_t j = 0; j < k; j++) acc += (double)tmp_row[j] * (double)x[j];
        y[r] = (float)acc;
    }
}

static void matmul_gguf_bias(const gguf_file_t *g, const gguf_tensor_t *tw,
                             const gguf_tensor_t *tb, const float *x,
                             uint32_t n_tok, uint32_t n_out, uint32_t k,
                             float *y, float *tmp_row)
{
    const uint8_t *wbase = (const uint8_t *)gguf_tensor_data(g, tw);
    size_t row_bytes = mcpo_ggml_row_bytes(tw->ggml_type, k);
    float *bias_f = NULL;
    if (tb) {
        bias_f = (float *)malloc(n_out * sizeof(float));
        if (bias_f) mcpo_dequant_row(gguf_tensor_data(g, tb), tb->ggml_type, n_out, bias_f);
    }
    for (uint32_t r = 0; r < n_out; r++) {
        mcpo_dequant_row(wbase + (size_t)r * row_bytes, tw->ggml_type, k, tmp_row);
        float bv = bias_f ? bias_f[r] : 0.0f;
        for (uint32_t t = 0; t < n_tok; t++) {
            const float *xt = x + (size_t)t * k;
            double acc = (double)bv;
            for (uint32_t j = 0; j < k; j++) acc += (double)tmp_row[j] * (double)xt[j];
            y[(size_t)t * n_out + r] = (float)acc;
        }
    }
    free(bias_f);
}

typedef struct {
    int is_gdn;
    const gguf_tensor_t *attn_norm;
    const gguf_tensor_t *post_norm;
    const gguf_tensor_t *attn_qkv;
    const gguf_tensor_t *attn_gate;
    const gguf_tensor_t *ssm_alpha;
    const gguf_tensor_t *ssm_beta;
    const gguf_tensor_t *ssm_a;
    const gguf_tensor_t *ssm_dt;
    const gguf_tensor_t *ssm_conv1d;
    const gguf_tensor_t *ssm_norm;
    const gguf_tensor_t *ssm_out;
    const gguf_tensor_t *attn_q;
    const gguf_tensor_t *attn_k;
    const gguf_tensor_t *attn_v;
    const gguf_tensor_t *attn_o;
    const gguf_tensor_t *attn_q_norm;
    const gguf_tensor_t *attn_k_norm;
    const gguf_tensor_t *ffn_gate_inp;
    const gguf_tensor_t *ffn_gate_exps;
    const gguf_tensor_t *ffn_up_exps;
    const gguf_tensor_t *ffn_down_exps;
    const gguf_tensor_t *ffn_gate_inp_shexp;
    const gguf_tensor_t *ffn_gate_shexp;
    const gguf_tensor_t *ffn_up_shexp;
    const gguf_tensor_t *ffn_down_shexp;
} cpu_llm_layer_t;

struct mcpo_cpu_llm {
    gguf_file_t gguf;
    mcpo_llm_cfg_t cfg;
    uint32_t max_ctx;
    uint32_t pos;
    const gguf_tensor_t *tok_embd;
    const gguf_tensor_t *output_norm;
    const gguf_tensor_t *output;
    cpu_llm_layer_t *layers;
    float **conv_states;
    float **ssm_states;
    float **k_caches;
    float **v_caches;
    float *row_tmp;
};

static const gguf_tensor_t *find_layer_t(const gguf_file_t *g, uint32_t l, const char *suf)
{
    char name[128];
    snprintf(name, sizeof(name), "blk.%u.%s", l, suf);
    return gguf_find_tensor(g, name);
}

mcpo_cpu_llm_t *mcpo_cpu_llm_create(const char *gguf_path, uint32_t max_ctx)
{
    mcpo_cpu_llm_t *c = (mcpo_cpu_llm_t *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    if (gguf_open(&c->gguf, gguf_path) != 0) {
        free(c);
        return NULL;
    }
    if (mcpo_parse_llm_cfg(&c->gguf, &c->cfg) != 0) {
        gguf_close(&c->gguf);
        free(c);
        return NULL;
    }
    c->max_ctx = max_ctx ? max_ctx : 2048u;
    c->tok_embd = gguf_find_tensor(&c->gguf, "token_embd.weight");
    c->output_norm = gguf_find_tensor(&c->gguf, "output_norm.weight");
    c->output = gguf_find_tensor(&c->gguf, "output.weight");
    if (!c->output) c->output = c->tok_embd;
    if (!c->tok_embd || !c->output_norm || !c->output) {
        mcpo_cpu_llm_destroy(c);
        return NULL;
    }

    uint32_t nl = c->cfg.n_layers;
    c->layers = (cpu_llm_layer_t *)calloc(nl, sizeof(cpu_llm_layer_t));
    c->conv_states = (float **)calloc(nl, sizeof(float *));
    c->ssm_states = (float **)calloc(nl, sizeof(float *));
    c->k_caches = (float **)calloc(nl, sizeof(float *));
    c->v_caches = (float **)calloc(nl, sizeof(float *));

    uint32_t qkv_dim = c->cfg.ssm_group_count * c->cfg.ssm_state_size * 2u + c->cfg.ssm_inner_size;
    uint32_t max_k = c->cfg.n_embd;
    if (c->cfg.ssm_inner_size > max_k) max_k = c->cfg.ssm_inner_size;
    if (c->cfg.n_heads * c->cfg.head_dim > max_k) max_k = c->cfg.n_heads * c->cfg.head_dim;
    if (c->cfg.n_ff_exp > max_k) max_k = c->cfg.n_ff_exp;
    if (qkv_dim > max_k) max_k = qkv_dim;
    c->row_tmp = (float *)malloc((size_t)max_k * sizeof(float));

    for (uint32_t l = 0; l < nl; l++) {
        cpu_llm_layer_t *ly = &c->layers[l];
        ly->is_gdn = mcpo_llm_layer_is_gdn(&c->cfg, l);
        ly->attn_norm = find_layer_t(&c->gguf, l, "attn_norm.weight");
        ly->post_norm = find_layer_t(&c->gguf, l, "post_attention_norm.weight");
        ly->ffn_gate_inp = find_layer_t(&c->gguf, l, "ffn_gate_inp.weight");
        ly->ffn_gate_exps = find_layer_t(&c->gguf, l, "ffn_gate_exps.weight");
        ly->ffn_up_exps = find_layer_t(&c->gguf, l, "ffn_up_exps.weight");
        ly->ffn_down_exps = find_layer_t(&c->gguf, l, "ffn_down_exps.weight");
        ly->ffn_gate_inp_shexp = find_layer_t(&c->gguf, l, "ffn_gate_inp_shexp.weight");
        ly->ffn_gate_shexp = find_layer_t(&c->gguf, l, "ffn_gate_shexp.weight");
        ly->ffn_up_shexp = find_layer_t(&c->gguf, l, "ffn_up_shexp.weight");
        ly->ffn_down_shexp = find_layer_t(&c->gguf, l, "ffn_down_shexp.weight");
        if (!ly->attn_norm || !ly->post_norm || !ly->ffn_gate_inp ||
            !ly->ffn_gate_exps || !ly->ffn_up_exps || !ly->ffn_down_exps) {
            mcpo_cpu_llm_destroy(c);
            return NULL;
        }
        if (ly->is_gdn) {
            ly->attn_qkv = find_layer_t(&c->gguf, l, "attn_qkv.weight");
            ly->attn_gate = find_layer_t(&c->gguf, l, "attn_gate.weight");
            ly->ssm_alpha = find_layer_t(&c->gguf, l, "ssm_alpha.weight");
            ly->ssm_beta = find_layer_t(&c->gguf, l, "ssm_beta.weight");
            ly->ssm_a = find_layer_t(&c->gguf, l, "ssm_a");
            ly->ssm_dt = find_layer_t(&c->gguf, l, "ssm_dt.bias");
            ly->ssm_conv1d = find_layer_t(&c->gguf, l, "ssm_conv1d.weight");
            ly->ssm_norm = find_layer_t(&c->gguf, l, "ssm_norm.weight");
            ly->ssm_out = find_layer_t(&c->gguf, l, "ssm_out.weight");
            if (!ly->attn_qkv || !ly->attn_gate || !ly->ssm_alpha || !ly->ssm_beta ||
                !ly->ssm_a || !ly->ssm_dt || !ly->ssm_conv1d || !ly->ssm_norm || !ly->ssm_out) {
                mcpo_cpu_llm_destroy(c);
                return NULL;
            }
            size_t csz = (size_t)(c->cfg.ssm_conv_kernel - 1u) * qkv_dim;
            size_t ssz = (size_t)c->cfg.ssm_dt_rank * c->cfg.ssm_state_size * c->cfg.ssm_state_size;
            c->conv_states[l] = (float *)calloc(csz, sizeof(float));
            c->ssm_states[l] = (float *)calloc(ssz, sizeof(float));
        } else {
            ly->attn_q = find_layer_t(&c->gguf, l, "attn_q.weight");
            ly->attn_k = find_layer_t(&c->gguf, l, "attn_k.weight");
            ly->attn_v = find_layer_t(&c->gguf, l, "attn_v.weight");
            ly->attn_o = find_layer_t(&c->gguf, l, "attn_output.weight");
            ly->attn_q_norm = find_layer_t(&c->gguf, l, "attn_q_norm.weight");
            ly->attn_k_norm = find_layer_t(&c->gguf, l, "attn_k_norm.weight");
            if (!ly->attn_q || !ly->attn_k || !ly->attn_v || !ly->attn_o ||
                !ly->attn_q_norm || !ly->attn_k_norm) {
                mcpo_cpu_llm_destroy(c);
                return NULL;
            }
            size_t kvsz = (size_t)c->max_ctx * c->cfg.n_kv_heads * c->cfg.head_dim;
            c->k_caches[l] = (float *)calloc(kvsz, sizeof(float));
            c->v_caches[l] = (float *)calloc(kvsz, sizeof(float));
        }
    }
    return c;
}

void mcpo_cpu_llm_destroy(mcpo_cpu_llm_t *c)
{
    if (!c) return;
    if (c->layers) {
        for (uint32_t l = 0; l < c->cfg.n_layers; l++) {
            free(c->conv_states[l]);
            free(c->ssm_states[l]);
            free(c->k_caches[l]);
            free(c->v_caches[l]);
        }
    }
    free(c->conv_states);
    free(c->ssm_states);
    free(c->k_caches);
    free(c->v_caches);
    free(c->layers);
    free(c->row_tmp);
    gguf_close(&c->gguf);
    free(c);
}

void mcpo_cpu_llm_reset(mcpo_cpu_llm_t *c)
{
    if (!c) return;
    c->pos = 0;
    uint32_t qkv_dim = c->cfg.ssm_group_count * c->cfg.ssm_state_size * 2u + c->cfg.ssm_inner_size;
    size_t csz = (size_t)(c->cfg.ssm_conv_kernel - 1u) * qkv_dim;
    size_t ssz = (size_t)c->cfg.ssm_dt_rank * c->cfg.ssm_state_size * c->cfg.ssm_state_size;
    size_t kvsz = (size_t)c->max_ctx * c->cfg.n_kv_heads * c->cfg.head_dim;
    for (uint32_t l = 0; l < c->cfg.n_layers; l++) {
        if (c->conv_states[l]) memset(c->conv_states[l], 0, csz * sizeof(float));
        if (c->ssm_states[l]) memset(c->ssm_states[l], 0, ssz * sizeof(float));
        if (c->k_caches[l]) memset(c->k_caches[l], 0, kvsz * sizeof(float));
        if (c->v_caches[l]) memset(c->v_caches[l], 0, kvsz * sizeof(float));
    }
}

const mcpo_llm_cfg_t *mcpo_cpu_llm_cfg(const mcpo_cpu_llm_t *c)
{
    return c ? &c->cfg : NULL;
}

int mcpo_cpu_llm_embed_token(const mcpo_cpu_llm_t *c, int32_t token_id, float *out_emb)
{
    if (!c || token_id < 0 || (uint32_t)token_id >= c->cfg.vocab_size) return -1;
    const uint8_t *base = (const uint8_t *)gguf_tensor_data(&c->gguf, c->tok_embd);
    size_t rb = mcpo_ggml_row_bytes(c->tok_embd->ggml_type, c->cfg.n_embd);
    mcpo_dequant_row(base + (size_t)token_id * rb, c->tok_embd->ggml_type, c->cfg.n_embd, out_emb);
    return 0;
}

static int cpu_llm_step_embed(mcpo_cpu_llm_t *c, const float *emb_in, float *out_logits)
{
    const mcpo_llm_cfg_t *cfg = &c->cfg;
    uint32_t D = cfg->n_embd;
    uint32_t HK = cfg->ssm_group_count;
    uint32_t HV = cfg->ssm_dt_rank;
    uint32_t SD = cfg->ssm_state_size;
    uint32_t qkv_dim = HK * SD * 2u + HV * SD;
    uint32_t v_dim = HV * SD;
    uint32_t full_q_dim = cfg->n_heads * cfg->head_dim * 2u;
    uint32_t kv_dim = cfg->n_kv_heads * cfg->head_dim;
    uint32_t n_ff = cfg->n_ff_exp;
    uint32_t n_shexp = cfg->n_ff_shexp;

    float *x = (float *)malloc(D * sizeof(float));
    float *xn = (float *)malloc(D * sizeof(float));
    float *w_norm = (float *)malloc(D * sizeof(float));
    float *sub_out = (float *)malloc(D * sizeof(float));
    float *qkv = (float *)malloc(qkv_dim * sizeof(float));
    float *conv_out = (float *)malloc(qkv_dim * sizeof(float));
    float *z_buf = (float *)malloc(v_dim * sizeof(float));
    float *alpha_buf = (float *)malloc(HV * sizeof(float));
    float *beta_buf = (float *)malloc(HV * sizeof(float));
    float *gdn_out = (float *)malloc(v_dim * sizeof(float));
    float *qfull = (float *)malloc(full_q_dim * sizeof(float));
    float *k_cur = (float *)malloc(kv_dim * sizeof(float));
    float *v_cur = (float *)malloc(kv_dim * sizeof(float));
    float *attn_out = (float *)malloc((size_t)cfg->n_heads * cfg->head_dim * sizeof(float));
    float *r_logits = (float *)malloc(cfg->n_experts * sizeof(float));
    float *e_gate = (float *)malloc((n_ff > n_shexp ? n_ff : n_shexp) * sizeof(float));
    float *e_up = (float *)malloc((n_ff > n_shexp ? n_ff : n_shexp) * sizeof(float));
    float *e_down = (float *)malloc(D * sizeof(float));
    float *scores = (float *)malloc(c->max_ctx * sizeof(float));
    float *conv_w = (float *)malloc((size_t)cfg->ssm_conv_kernel * qkv_dim * sizeof(float));

    memcpy(x, emb_in, D * sizeof(float));

    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        const cpu_llm_layer_t *ly = &c->layers[l];
        mcpo_dequant_row(gguf_tensor_data(&c->gguf, ly->attn_norm), ly->attn_norm->ggml_type, D, w_norm);
        rmsnorm_f32(x, w_norm, D, cfg->rms_eps, cfg->norm_add_one, xn);

        if (ly->is_gdn) {
            matvec_gguf(&c->gguf, ly->attn_qkv, xn, qkv, qkv_dim, D, 0, c->row_tmp);
            matvec_gguf(&c->gguf, ly->attn_gate, xn, z_buf, v_dim, D, 0, c->row_tmp);
            matvec_gguf(&c->gguf, ly->ssm_alpha, xn, alpha_buf, HV, D, 0, c->row_tmp);
            matvec_gguf(&c->gguf, ly->ssm_beta, xn, beta_buf, HV, D, 0, c->row_tmp);

            const float *ssm_a = (const float *)gguf_tensor_data(&c->gguf, ly->ssm_a);
            const float *ssm_dt = (const float *)gguf_tensor_data(&c->gguf, ly->ssm_dt);
            const float *ssm_nw = (const float *)gguf_tensor_data(&c->gguf, ly->ssm_norm);
            mcpo_dequant_row(gguf_tensor_data(&c->gguf, ly->ssm_conv1d), ly->ssm_conv1d->ggml_type,
                             (size_t)cfg->ssm_conv_kernel * qkv_dim, conv_w);

            uint32_t ck = cfg->ssm_conv_kernel;
            uint32_t hist = ck - 1u;
            float *cs = c->conv_states[l];
            for (uint32_t ch = 0; ch < qkv_dim; ch++) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < hist; j++) {
                    acc += cs[(size_t)ch * hist + j] * conv_w[(size_t)ch * ck + j];
                }
                acc += qkv[ch] * conv_w[(size_t)ch * ck + hist];
                for (uint32_t j = 0; j + 1 < hist; j++) {
                    cs[(size_t)ch * hist + j] = cs[(size_t)ch * hist + j + 1];
                }
                if (hist > 0) cs[(size_t)ch * hist + hist - 1] = qkv[ch];
                conv_out[ch] = silu_f(acc);
            }

            for (uint32_t h = 0; h < HK * 2u; h++) {
                float *p = conv_out + (size_t)h * SD;
                double sq = 0.0;
                for (uint32_t i = 0; i < SD; i++) sq += (double)p[i] * (double)p[i];
                float inv = 1.0f / sqrtf((float)sq + cfg->rms_eps);
                for (uint32_t i = 0; i < SD; i++) p[i] *= inv;
            }

            float q_scale = 1.0f / sqrtf((float)SD);
            for (uint32_t h = 0; h < HV; h++) {
                uint32_t kh = cfg->gdn_head_tiled ? (h % HK) : (h / (HV / HK));
                const float *qh = conv_out + (size_t)kh * SD;
                const float *khp = conv_out + (size_t)(HK + kh) * SD;
                const float *vh = conv_out + (size_t)(2u * HK + h) * SD;
                float beta = sigmoid_f(beta_buf[h]);
                float g_val = ssm_a[h] * softplus_f(alpha_buf[h] + ssm_dt[h]);
                float g_exp = expf(g_val);
                float *st = c->ssm_states[l] + (size_t)h * SD * SD;

                float y_h[256];
                for (uint32_t r = 0; r < SD; r++) {
                    float *sr = st + (size_t)r * SD;
                    double sk = 0.0;
                    for (uint32_t i = 0; i < SD; i++) {
                        sr[i] *= g_exp;
                        sk += (double)sr[i] * (double)khp[i];
                    }
                    float delta = (vh[r] - (float)sk) * beta;
                    double yv = 0.0;
                    for (uint32_t i = 0; i < SD; i++) {
                        sr[i] += khp[i] * delta;
                        yv += (double)sr[i] * (double)qh[i];
                    }
                    y_h[r] = (float)yv * q_scale;
                }
                double ss = 0.0;
                for (uint32_t r = 0; r < SD; r++) ss += (double)y_h[r] * (double)y_h[r];
                float inv = 1.0f / sqrtf((float)(ss / (double)SD) + cfg->rms_eps);
                const float *zh = z_buf + (size_t)h * SD;
                float *oh = gdn_out + (size_t)h * SD;
                for (uint32_t r = 0; r < SD; r++) {
                    oh[r] = (y_h[r] * inv * ssm_nw[r]) * silu_f(zh[r]);
                }
            }
            matvec_gguf(&c->gguf, ly->ssm_out, gdn_out, sub_out, D, v_dim, 0, c->row_tmp);
        } else {
            matvec_gguf(&c->gguf, ly->attn_q, xn, qfull, full_q_dim, D, 0, c->row_tmp);
            matvec_gguf(&c->gguf, ly->attn_k, xn, k_cur, kv_dim, D, 0, c->row_tmp);
            matvec_gguf(&c->gguf, ly->attn_v, xn, v_cur, kv_dim, D, 0, c->row_tmp);

            float qn_w[512];
            float kn_w[512];
            mcpo_dequant_row(gguf_tensor_data(&c->gguf, ly->attn_q_norm), ly->attn_q_norm->ggml_type, cfg->head_dim, qn_w);
            mcpo_dequant_row(gguf_tensor_data(&c->gguf, ly->attn_k_norm), ly->attn_k_norm->ggml_type, cfg->head_dim, kn_w);

            uint32_t hd = cfg->head_dim;
            uint32_t rdim = cfg->rope_dim;
            uint32_t half_r = rdim / 2u;

            for (uint32_t h = 0; h < cfg->n_heads; h++) {
                float *qh = qfull + (size_t)h * hd * 2u;
                rmsnorm_f32(qh, qn_w, hd, cfg->rms_eps, cfg->norm_add_one, qh);
                for (uint32_t i = 0; i < half_r; i++) {
                    float freq = powf(cfg->rope_theta, -2.0f * (float)i / (float)rdim);
                    float ang = (float)c->pos * freq;
                    float cs = cosf(ang);
                    float sn = sinf(ang);
                    float x0 = qh[i];
                    float x1 = qh[i + half_r];
                    qh[i] = x0 * cs - x1 * sn;
                    qh[i + half_r] = x0 * sn + x1 * cs;
                }
            }
            for (uint32_t h = 0; h < cfg->n_kv_heads; h++) {
                float *kh = k_cur + (size_t)h * hd;
                rmsnorm_f32(kh, kn_w, hd, cfg->rms_eps, cfg->norm_add_one, kh);
                for (uint32_t i = 0; i < half_r; i++) {
                    float freq = powf(cfg->rope_theta, -2.0f * (float)i / (float)rdim);
                    float ang = (float)c->pos * freq;
                    float cs = cosf(ang);
                    float sn = sinf(ang);
                    float x0 = kh[i];
                    float x1 = kh[i + half_r];
                    kh[i] = x0 * cs - x1 * sn;
                    kh[i + half_r] = x0 * sn + x1 * cs;
                }
                memcpy(c->k_caches[l] + ((size_t)c->pos * cfg->n_kv_heads + h) * hd, kh, hd * sizeof(float));
                memcpy(c->v_caches[l] + ((size_t)c->pos * cfg->n_kv_heads + h) * hd,
                       v_cur + (size_t)h * hd, hd * sizeof(float));
            }

            uint32_t n_kv = c->pos + 1u;
            uint32_t gqa = cfg->n_heads / cfg->n_kv_heads;
            float scale = 1.0f / sqrtf((float)hd);
            for (uint32_t h = 0; h < cfg->n_heads; h++) {
                uint32_t kvh = h / gqa;
                const float *qh = qfull + (size_t)h * hd * 2u;
                const float *gh = qh + hd;
                float mx = -1e30f;
                for (uint32_t t = 0; t < n_kv; t++) {
                    const float *kt = c->k_caches[l] + ((size_t)t * cfg->n_kv_heads + kvh) * hd;
                    double dot = 0.0;
                    for (uint32_t i = 0; i < hd; i++) dot += (double)qh[i] * (double)kt[i];
                    float sc = (float)dot * scale;
                    scores[t] = sc;
                    if (sc > mx) mx = sc;
                }
                double lsum = 0.0;
                for (uint32_t t = 0; t < n_kv; t++) {
                    scores[t] = expf(scores[t] - mx);
                    lsum += (double)scores[t];
                }
                float inv_l = 1.0f / (float)lsum;
                float *oh = attn_out + (size_t)h * hd;
                memset(oh, 0, hd * sizeof(float));
                for (uint32_t t = 0; t < n_kv; t++) {
                    float w = scores[t] * inv_l;
                    const float *vt = c->v_caches[l] + ((size_t)t * cfg->n_kv_heads + kvh) * hd;
                    for (uint32_t i = 0; i < hd; i++) oh[i] += w * vt[i];
                }
                for (uint32_t i = 0; i < hd; i++) oh[i] *= sigmoid_f(gh[i]);
            }
            matvec_gguf(&c->gguf, ly->attn_o, attn_out, sub_out, D, cfg->n_heads * hd, 0, c->row_tmp);
        }

        for (uint32_t i = 0; i < D; i++) x[i] += sub_out[i];

        mcpo_dequant_row(gguf_tensor_data(&c->gguf, ly->post_norm), ly->post_norm->ggml_type, D, w_norm);
        rmsnorm_f32(x, w_norm, D, cfg->rms_eps, cfg->norm_add_one, xn);

        matvec_gguf(&c->gguf, ly->ffn_gate_inp, xn, r_logits, cfg->n_experts, D, 0, c->row_tmp);
        float rmx = r_logits[0];
        for (uint32_t e = 1; e < cfg->n_experts; e++) {
            if (r_logits[e] > rmx) rmx = r_logits[e];
        }
        double rsum = 0.0;
        for (uint32_t e = 0; e < cfg->n_experts; e++) {
            r_logits[e] = expf(r_logits[e] - rmx);
            rsum += (double)r_logits[e];
        }
        for (uint32_t e = 0; e < cfg->n_experts; e++) r_logits[e] /= (float)rsum;

        uint32_t top_ids[32];
        float top_w[32];
        uint32_t topk = cfg->n_experts_used;
        for (uint32_t k = 0; k < topk; k++) {
            uint32_t bi = 0;
            float bv = -1.0f;
            for (uint32_t e = 0; e < cfg->n_experts; e++) {
                if (r_logits[e] > bv) {
                    bv = r_logits[e];
                    bi = e;
                }
            }
            top_ids[k] = bi;
            top_w[k] = bv;
            r_logits[bi] = -2.0f;
        }
        float wsum = 0.0f;
        for (uint32_t k = 0; k < topk; k++) wsum += top_w[k];
        float inv_w = wsum > 0.0f ? (1.0f / wsum) : 1.0f;
        for (uint32_t k = 0; k < topk; k++) top_w[k] *= inv_w;

        memset(sub_out, 0, D * sizeof(float));
        for (uint32_t k = 0; k < topk; k++) {
            uint32_t eid = top_ids[k];
            matvec_gguf(&c->gguf, ly->ffn_gate_exps, xn, e_gate, n_ff, D, eid, c->row_tmp);
            matvec_gguf(&c->gguf, ly->ffn_up_exps, xn, e_up, n_ff, D, eid, c->row_tmp);
            for (uint32_t i = 0; i < n_ff; i++) e_gate[i] = silu_f(e_gate[i]) * e_up[i];
            matvec_gguf(&c->gguf, ly->ffn_down_exps, e_gate, e_down, D, n_ff, eid, c->row_tmp);
            float wk = top_w[k];
            for (uint32_t i = 0; i < D; i++) sub_out[i] += wk * e_down[i];
        }

        if (ly->ffn_gate_shexp && ly->ffn_up_shexp && ly->ffn_down_shexp && ly->ffn_gate_inp_shexp) {
            float sh_logit = 0.0f;
            matvec_gguf(&c->gguf, ly->ffn_gate_inp_shexp, xn, &sh_logit, 1u, D, 0, c->row_tmp);
            float sh_w = sigmoid_f(sh_logit);
            matvec_gguf(&c->gguf, ly->ffn_gate_shexp, xn, e_gate, n_shexp, D, 0, c->row_tmp);
            matvec_gguf(&c->gguf, ly->ffn_up_shexp, xn, e_up, n_shexp, D, 0, c->row_tmp);
            for (uint32_t i = 0; i < n_shexp; i++) e_gate[i] = silu_f(e_gate[i]) * e_up[i];
            matvec_gguf(&c->gguf, ly->ffn_down_shexp, e_gate, e_down, D, n_shexp, 0, c->row_tmp);
            for (uint32_t i = 0; i < D; i++) sub_out[i] += sh_w * e_down[i];
        }

        for (uint32_t i = 0; i < D; i++) x[i] += sub_out[i];
    }

    c->pos++;

    if (out_logits) {
        mcpo_dequant_row(gguf_tensor_data(&c->gguf, c->output_norm), c->output_norm->ggml_type, D, w_norm);
        rmsnorm_f32(x, w_norm, D, cfg->rms_eps, cfg->norm_add_one, xn);
        matvec_gguf(&c->gguf, c->output, xn, out_logits, cfg->vocab_size, D, 0, c->row_tmp);
    }

    free(x);
    free(xn);
    free(w_norm);
    free(sub_out);
    free(qkv);
    free(conv_out);
    free(z_buf);
    free(alpha_buf);
    free(beta_buf);
    free(gdn_out);
    free(qfull);
    free(k_cur);
    free(v_cur);
    free(attn_out);
    free(r_logits);
    free(e_gate);
    free(e_up);
    free(e_down);
    free(scores);
    free(conv_w);
    return 0;
}

int mcpo_cpu_llm_forward_embeds(mcpo_cpu_llm_t *c, const float *embeds, size_t n_tok,
                                float *out_logits)
{
    if (!c || !embeds || n_tok == 0) return -1;
    if (c->pos + n_tok > c->max_ctx) return -1;
    for (size_t t = 0; t < n_tok; t++) {
        float *lg = (t + 1 == n_tok) ? out_logits : NULL;
        if (cpu_llm_step_embed(c, embeds + t * c->cfg.n_embd, lg) != 0) return -1;
    }
    return 0;
}

int mcpo_cpu_llm_forward_tokens(mcpo_cpu_llm_t *c, const int32_t *tokens, size_t n_tok,
                                float *out_logits)
{
    if (!c || !tokens || n_tok == 0) return -1;
    float *emb = (float *)malloc(c->cfg.n_embd * sizeof(float));
    if (!emb) return -1;
    for (size_t t = 0; t < n_tok; t++) {
        if (mcpo_cpu_llm_embed_token(c, tokens[t], emb) != 0) {
            free(emb);
            return -1;
        }
        float *lg = (t + 1 == n_tok) ? out_logits : NULL;
        if (cpu_llm_step_embed(c, emb, lg) != 0) {
            free(emb);
            return -1;
        }
    }
    free(emb);
    return 0;
}

struct mcpo_cpu_vision {
    gguf_file_t gguf;
    mcpo_vision_cfg_t cfg;
};

mcpo_cpu_vision_t *mcpo_cpu_vision_create(const char *gguf_path)
{
    mcpo_cpu_vision_t *v = (mcpo_cpu_vision_t *)calloc(1, sizeof(*v));
    if (!v) return NULL;
    if (gguf_open(&v->gguf, gguf_path) != 0) {
        free(v);
        return NULL;
    }
    if (mcpo_parse_vision_cfg(&v->gguf, &v->cfg) != 0) {
        gguf_close(&v->gguf);
        free(v);
        return NULL;
    }
    return v;
}

void mcpo_cpu_vision_destroy(mcpo_cpu_vision_t *v)
{
    if (!v) return;
    gguf_close(&v->gguf);
    free(v);
}

const mcpo_vision_cfg_t *mcpo_cpu_vision_cfg(const mcpo_cpu_vision_t *v)
{
    return v ? &v->cfg : NULL;
}

static void cpu_sdpa_bidirectional(const float *q, const float *k, const float *v,
                                   uint32_t seq_len, uint32_t n_heads, uint32_t head_dim,
                                   float *out)
{
    uint32_t dim = n_heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);
    float *sc = (float *)malloc(seq_len * sizeof(float));
    for (uint32_t h = 0; h < n_heads; h++) {
        for (uint32_t i = 0; i < seq_len; i++) {
            const float *qi = q + (size_t)i * dim + (size_t)h * head_dim;
            float mx = -1e30f;
            for (uint32_t j = 0; j < seq_len; j++) {
                const float *kj = k + (size_t)j * dim + (size_t)h * head_dim;
                double d = 0.0;
                for (uint32_t u = 0; u < head_dim; u++) d += (double)qi[u] * (double)kj[u];
                sc[j] = (float)d * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            double lsum = 0.0;
            for (uint32_t j = 0; j < seq_len; j++) {
                sc[j] = expf(sc[j] - mx);
                lsum += (double)sc[j];
            }
            float inv = 1.0f / (float)lsum;
            float *oi = out + (size_t)i * dim + (size_t)h * head_dim;
            memset(oi, 0, head_dim * sizeof(float));
            for (uint32_t j = 0; j < seq_len; j++) {
                float w = sc[j] * inv;
                const float *vj = v + (size_t)j * dim + (size_t)h * head_dim;
                for (uint32_t u = 0; u < head_dim; u++) oi[u] += w * vj[u];
            }
        }
    }
    free(sc);
}

int mcpo_cpu_vision_encode(const mcpo_cpu_vision_t *v, const float *pixel_chw,
                           uint32_t img_h, uint32_t img_w,
                           float **out_embeds, uint32_t *out_tokens)
{
    if (!v || !pixel_chw || !out_embeds || !out_tokens) return -1;
    const mcpo_vision_cfg_t *cfg = &v->cfg;
    uint32_t P = cfg->patch_size;
    uint32_t D = cfg->n_embd;
    uint32_t F = cfg->n_ff;
    uint32_t H_p = img_h / P;
    uint32_t W_p = img_w / P;
    if (H_p < 4 || W_p < 4 || (H_p % 4) != 0 || (W_p % 4) != 0) return -1;
    uint32_t seq = H_p * W_p;

    const gguf_tensor_t *tpw = gguf_find_tensor(&v->gguf, "v.patch_embd.weight");
    const gguf_tensor_t *tpb = gguf_find_tensor(&v->gguf, "v.patch_embd.bias");
    const gguf_tensor_t *tpos = gguf_find_tensor(&v->gguf, "v.position_embd.weight");
    if (!tpw || !tpb || !tpos) return -1;

    uint32_t patch_in = 3u * P * P;
    float *patches = (float *)malloc((size_t)seq * patch_in * sizeof(float));
    float *hidden = (float *)malloc((size_t)seq * D * sizeof(float));
    float *normed = (float *)malloc((size_t)seq * D * sizeof(float));
    float *q = (float *)malloc((size_t)seq * D * sizeof(float));
    float *k = (float *)malloc((size_t)seq * D * sizeof(float));
    float *val = (float *)malloc((size_t)seq * D * sizeof(float));
    float *attn_o = (float *)malloc((size_t)seq * D * sizeof(float));
    float *proj_o = (float *)malloc((size_t)seq * D * sizeof(float));
    float *mlp_h = (float *)malloc((size_t)seq * (F > cfg->merger_ff ? F : cfg->merger_ff) * sizeof(float));
    size_t max_row = F > cfg->merger_ff ? F : cfg->merger_ff;
    if (cfg->mm_dim > max_row) max_row = cfg->mm_dim;
    if (patch_in > max_row) max_row = patch_in;
    float *tmp_row = (float *)malloc(max_row * sizeof(float));

    for (uint32_t py = 0; py < H_p; py++) {
        for (uint32_t px = 0; px < W_p; px++) {
            float *dst = patches + ((size_t)py * W_p + px) * patch_in;
            for (uint32_t c = 0; c < 3; c++) {
                for (uint32_t dy = 0; dy < P; dy++) {
                    for (uint32_t dx = 0; dx < P; dx++) {
                        dst[(c * P + dy) * P + dx] =
                            pixel_chw[((size_t)c * img_h + py * P + dy) * img_w + px * P + dx];
                    }
                }
            }
        }
    }
    matmul_gguf_bias(&v->gguf, tpw, tpb, patches, seq, D, patch_in, hidden, tmp_row);

    uint32_t pside = cfg->pos_grid;
    const uint8_t *pos_base = (const uint8_t *)gguf_tensor_data(&v->gguf, tpos);
    size_t pos_rb = mcpo_ggml_row_bytes(tpos->ggml_type, D);
    for (uint32_t py = 0; py < H_p; py++) {
        uint32_t by = (uint32_t)floor(((double)py / (double)H_p) * (double)pside);
        if (by >= pside) by = pside - 1u;
        for (uint32_t px = 0; px < W_p; px++) {
            uint32_t bx = (uint32_t)floor(((double)px / (double)W_p) * (double)pside);
            if (bx >= pside) bx = pside - 1u;
            uint32_t pid = by * pside + bx;
            mcpo_dequant_row(pos_base + (size_t)pid * pos_rb, tpos->ggml_type, D, tmp_row);
            float *ht = hidden + ((size_t)py * W_p + px) * D;
            for (uint32_t d = 0; d < D; d++) ht[d] += tmp_row[d];
        }
    }

    uint32_t cur_h = H_p;
    uint32_t cur_w = W_p;
    uint32_t cur_seq = seq;

    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "v.blk.%u.ln1.weight", l);
        const gguf_tensor_t *ln1w = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln1.bias", l);
        const gguf_tensor_t *ln1b = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_q.weight", l);
        const gguf_tensor_t *qw = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_q.bias", l);
        const gguf_tensor_t *qb = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_k.weight", l);
        const gguf_tensor_t *kw = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_k.bias", l);
        const gguf_tensor_t *kb = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_v.weight", l);
        const gguf_tensor_t *vw = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_v.bias", l);
        const gguf_tensor_t *vb = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_out.weight", l);
        const gguf_tensor_t *ow = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_out.bias", l);
        const gguf_tensor_t *ob = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln2.weight", l);
        const gguf_tensor_t *ln2w = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln2.bias", l);
        const gguf_tensor_t *ln2b = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_down.weight", l);
        const gguf_tensor_t *fdw = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_down.bias", l);
        const gguf_tensor_t *fdb = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_up.weight", l);
        const gguf_tensor_t *fuw = gguf_find_tensor(&v->gguf, nm);
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_up.bias", l);
        const gguf_tensor_t *fub = gguf_find_tensor(&v->gguf, nm);

        const gguf_tensor_t *fc1w = (fdw && fdw->dims[0] == D) ? fdw : fuw;
        const gguf_tensor_t *fc1b = (fc1w == fdw) ? fdb : fub;
        const gguf_tensor_t *fc2w = (fc1w == fdw) ? fuw : fdw;
        const gguf_tensor_t *fc2b = (fc1w == fdw) ? fub : fdb;

        const float *w1 = (const float *)gguf_tensor_data(&v->gguf, ln1w);
        const float *b1 = (const float *)gguf_tensor_data(&v->gguf, ln1b);
        for (uint32_t t = 0; t < cur_seq; t++) {
            layernorm_f32(hidden + (size_t)t * D, w1, b1, D, cfg->ln_eps, normed + (size_t)t * D);
        }
        matmul_gguf_bias(&v->gguf, qw, qb, normed, cur_seq, D, D, q, tmp_row);
        matmul_gguf_bias(&v->gguf, kw, kb, normed, cur_seq, D, D, k, tmp_row);
        matmul_gguf_bias(&v->gguf, vw, vb, normed, cur_seq, D, D, val, tmp_row);
        cpu_sdpa_bidirectional(q, k, val, cur_seq, cfg->n_heads, cfg->head_dim, attn_o);
        matmul_gguf_bias(&v->gguf, ow, ob, attn_o, cur_seq, D, D, proj_o, tmp_row);
        for (size_t i = 0; i < (size_t)cur_seq * D; i++) hidden[i] += proj_o[i];

        const float *w2 = (const float *)gguf_tensor_data(&v->gguf, ln2w);
        const float *b2 = (const float *)gguf_tensor_data(&v->gguf, ln2b);
        for (uint32_t t = 0; t < cur_seq; t++) {
            layernorm_f32(hidden + (size_t)t * D, w2, b2, D, cfg->ln_eps, normed + (size_t)t * D);
        }
        matmul_gguf_bias(&v->gguf, fc1w, fc1b, normed, cur_seq, F, D, mlp_h, tmp_row);
        for (size_t i = 0; i < (size_t)cur_seq * F; i++) mlp_h[i] = gelu_tanh_f(mlp_h[i]);
        matmul_gguf_bias(&v->gguf, fc2w, fc2b, mlp_h, cur_seq, D, F, proj_o, tmp_row);
        for (size_t i = 0; i < (size_t)cur_seq * D; i++) hidden[i] += proj_o[i];

        if (l == cfg->insert_layer_id && gguf_find_tensor(&v->gguf, "v.vit_merger.ln1.weight")) {
            const gguf_tensor_t *mln1w = gguf_find_tensor(&v->gguf, "v.vit_merger.ln1.weight");
            const gguf_tensor_t *mln1b = gguf_find_tensor(&v->gguf, "v.vit_merger.ln1.bias");
            const gguf_tensor_t *mqw = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_q.weight");
            const gguf_tensor_t *mqb = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_q.bias");
            const gguf_tensor_t *mkw = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_k.weight");
            const gguf_tensor_t *mkb = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_k.bias");
            const gguf_tensor_t *mvw = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_v.weight");
            const gguf_tensor_t *mvb = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_v.bias");
            const gguf_tensor_t *mow = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_out.weight");
            const gguf_tensor_t *mob = gguf_find_tensor(&v->gguf, "v.vit_merger.attn_out.bias");
            const gguf_tensor_t *mdlnw = gguf_find_tensor(&v->gguf, "v.vit_merger.ds_ln.weight");
            const gguf_tensor_t *mdlnb = gguf_find_tensor(&v->gguf, "v.vit_merger.ds_ln.bias");
            const gguf_tensor_t *mf1w = gguf_find_tensor(&v->gguf, "v.vit_merger.ds_ffn_up.weight");
            const gguf_tensor_t *mf1b = gguf_find_tensor(&v->gguf, "v.vit_merger.ds_ffn_up.bias");
            const gguf_tensor_t *mf2w = gguf_find_tensor(&v->gguf, "v.vit_merger.ds_ffn_down.weight");
            const gguf_tensor_t *mf2b = gguf_find_tensor(&v->gguf, "v.vit_merger.ds_ffn_down.bias");

            const float *mw1 = (const float *)gguf_tensor_data(&v->gguf, mln1w);
            const float *mb1 = (const float *)gguf_tensor_data(&v->gguf, mln1b);
            for (uint32_t t = 0; t < cur_seq; t++) {
                layernorm_f32(hidden + (size_t)t * D, mw1, mb1, D, cfg->ln_eps, normed + (size_t)t * D);
            }
            matmul_gguf_bias(&v->gguf, mqw, mqb, normed, cur_seq, D, D, q, tmp_row);
            matmul_gguf_bias(&v->gguf, mkw, mkb, normed, cur_seq, D, D, k, tmp_row);
            matmul_gguf_bias(&v->gguf, mvw, mvb, normed, cur_seq, D, D, val, tmp_row);

            uint32_t mh = cur_h / 2u;
            uint32_t mw = cur_w / 2u;
            float wq[4 * 2048];
            float wk[4 * 2048];
            float wv[4 * 2048];
            float wo[4 * 2048];
            for (uint32_t wy = 0; wy < mh; wy++) {
                for (uint32_t wx = 0; wx < mw; wx++) {
                    uint32_t idxs[4] = {
                        (wy * 2u + 0u) * cur_w + (wx * 2u + 0u),
                        (wy * 2u + 0u) * cur_w + (wx * 2u + 1u),
                        (wy * 2u + 1u) * cur_w + (wx * 2u + 0u),
                        (wy * 2u + 1u) * cur_w + (wx * 2u + 1u)
                    };
                    for (int u = 0; u < 4; u++) {
                        memcpy(wq + (size_t)u * D, q + (size_t)idxs[u] * D, D * sizeof(float));
                        memcpy(wk + (size_t)u * D, k + (size_t)idxs[u] * D, D * sizeof(float));
                        memcpy(wv + (size_t)u * D, val + (size_t)idxs[u] * D, D * sizeof(float));
                    }
                    cpu_sdpa_bidirectional(wq, wk, wv, 4u, cfg->n_heads, cfg->head_dim, wo);
                    for (int u = 0; u < 4; u++) {
                        memcpy(attn_o + (size_t)idxs[u] * D, wo + (size_t)u * D, D * sizeof(float));
                    }
                }
            }
            matmul_gguf_bias(&v->gguf, mow, mob, attn_o, cur_seq, D, D, proj_o, tmp_row);
            for (size_t i = 0; i < (size_t)cur_seq * D; i++) hidden[i] += proj_o[i];

            uint32_t next_seq = mh * mw;
            uint32_t d4 = 4u * D;
            float *merged = (float *)malloc((size_t)next_seq * d4 * sizeof(float));
            float *mres = (float *)malloc((size_t)next_seq * D * sizeof(float));
            float *mnorm = (float *)malloc((size_t)next_seq * d4 * sizeof(float));
            for (uint32_t wy = 0; wy < mh; wy++) {
                for (uint32_t wx = 0; wx < mw; wx++) {
                    uint32_t m_idx = wy * mw + wx;
                    uint32_t idxs[4] = {
                        (wy * 2u + 0u) * cur_w + (wx * 2u + 0u),
                        (wy * 2u + 0u) * cur_w + (wx * 2u + 1u),
                        (wy * 2u + 1u) * cur_w + (wx * 2u + 0u),
                        (wy * 2u + 1u) * cur_w + (wx * 2u + 1u)
                    };
                    float *mdst = merged + (size_t)m_idx * d4;
                    float *rdst = mres + (size_t)m_idx * D;
                    memset(rdst, 0, D * sizeof(float));
                    for (int u = 0; u < 4; u++) {
                        const float *src = hidden + (size_t)idxs[u] * D;
                        memcpy(mdst + (size_t)u * D, src, D * sizeof(float));
                        for (uint32_t d = 0; d < D; d++) rdst[d] += 0.25f * src[d];
                    }
                }
            }
            const float *dw = (const float *)gguf_tensor_data(&v->gguf, mdlnw);
            const float *db = (const float *)gguf_tensor_data(&v->gguf, mdlnb);
            for (uint32_t t = 0; t < next_seq; t++) {
                layernorm_f32(merged + (size_t)t * d4, dw, db, d4, cfg->ln_eps, mnorm + (size_t)t * d4);
            }
            matmul_gguf_bias(&v->gguf, mf1w, mf1b, mnorm, next_seq, cfg->merger_ff, d4, mlp_h, tmp_row);
            for (size_t i = 0; i < (size_t)next_seq * cfg->merger_ff; i++) mlp_h[i] = gelu_tanh_f(mlp_h[i]);
            matmul_gguf_bias(&v->gguf, mf2w, mf2b, mlp_h, next_seq, D, cfg->merger_ff, hidden, tmp_row);
            for (size_t i = 0; i < (size_t)next_seq * D; i++) hidden[i] += mres[i];

            free(merged);
            free(mres);
            free(mnorm);
            cur_h = mh;
            cur_w = mw;
            cur_seq = next_seq;
        }
    }

    const gguf_tensor_t *plnw = gguf_find_tensor(&v->gguf, "v.post_ln.weight");
    const gguf_tensor_t *plnb = gguf_find_tensor(&v->gguf, "v.post_ln.bias");
    if (plnw && plnb) {
        const float *pw = (const float *)gguf_tensor_data(&v->gguf, plnw);
        const float *pb = (const float *)gguf_tensor_data(&v->gguf, plnb);
        for (uint32_t t = 0; t < cur_seq; t++) {
            layernorm_f32(hidden + (size_t)t * D, pw, pb, D, cfg->ln_eps, hidden + (size_t)t * D);
        }
    }

    uint32_t oh = cur_h / 2u;
    uint32_t ow = cur_w / 2u;
    uint32_t n_out = oh * ow;
    uint32_t d4 = 4u * D;
    float *rm_in = (float *)malloc((size_t)n_out * d4 * sizeof(float));
    float *rm_norm = (float *)malloc((size_t)n_out * d4 * sizeof(float));
    float *rm_mid = (float *)malloc((size_t)n_out * d4 * sizeof(float));
    float *final_emb = (float *)malloc((size_t)n_out * cfg->out_dim * sizeof(float));

    for (uint32_t wy = 0; wy < oh; wy++) {
        for (uint32_t wx = 0; wx < ow; wx++) {
            uint32_t oidx = wy * ow + wx;
            uint32_t idxs[4] = {
                (wy * 2u + 0u) * cur_w + (wx * 2u + 0u),
                (wy * 2u + 0u) * cur_w + (wx * 2u + 1u),
                (wy * 2u + 1u) * cur_w + (wx * 2u + 0u),
                (wy * 2u + 1u) * cur_w + (wx * 2u + 1u)
            };
            float *dst = rm_in + (size_t)oidx * d4;
            for (int u = 0; u < 4; u++) {
                memcpy(dst + (size_t)u * D, hidden + (size_t)idxs[u] * D, D * sizeof(float));
            }
        }
    }

    const gguf_tensor_t *mm_nw = gguf_find_tensor(&v->gguf, "mm.input_norm.weight");
    const gguf_tensor_t *mm_nb = gguf_find_tensor(&v->gguf, "mm.input_norm.bias");
    const gguf_tensor_t *mm_uw = gguf_find_tensor(&v->gguf, "mm.up.weight");
    const gguf_tensor_t *mm_ub = gguf_find_tensor(&v->gguf, "mm.up.bias");
    const gguf_tensor_t *mm_dw = gguf_find_tensor(&v->gguf, "mm.down.weight");
    const gguf_tensor_t *mm_db = gguf_find_tensor(&v->gguf, "mm.down.bias");

    const float *mnw = (const float *)gguf_tensor_data(&v->gguf, mm_nw);
    const float *mnb = (const float *)gguf_tensor_data(&v->gguf, mm_nb);
    for (uint32_t t = 0; t < n_out; t++) {
        layernorm_f32(rm_in + (size_t)t * d4, mnw, mnb, d4, cfg->ln_eps, rm_norm + (size_t)t * d4);
    }
    matmul_gguf_bias(&v->gguf, mm_uw, mm_ub, rm_norm, n_out, d4, d4, rm_mid, tmp_row);
    for (size_t i = 0; i < (size_t)n_out * d4; i++) rm_mid[i] = gelu_exact_f(rm_mid[i]);
    matmul_gguf_bias(&v->gguf, mm_dw, mm_db, rm_mid, n_out, cfg->out_dim, d4, final_emb, tmp_row);

    free(patches);
    free(hidden);
    free(normed);
    free(q);
    free(k);
    free(val);
    free(attn_o);
    free(proj_o);
    free(mlp_h);
    free(tmp_row);
    free(rm_in);
    free(rm_norm);
    free(rm_mid);

    *out_embeds = final_emb;
    *out_tokens = n_out;
    return 0;
}

struct mcpo_cpu_audio {
    gguf_file_t gguf;
    mcpo_audio_cfg_t cfg;
};

mcpo_cpu_audio_t *mcpo_cpu_audio_create(const char *gguf_path)
{
    mcpo_cpu_audio_t *a = (mcpo_cpu_audio_t *)calloc(1, sizeof(*a));
    if (!a) return NULL;
    if (gguf_open(&a->gguf, gguf_path) != 0) {
        free(a);
        return NULL;
    }
    if (mcpo_parse_audio_cfg(&a->gguf, &a->cfg) != 0) {
        gguf_close(&a->gguf);
        free(a);
        return NULL;
    }
    return a;
}

void mcpo_cpu_audio_destroy(mcpo_cpu_audio_t *a)
{
    if (!a) return;
    gguf_close(&a->gguf);
    free(a);
}

const mcpo_audio_cfg_t *mcpo_cpu_audio_cfg(const mcpo_cpu_audio_t *a)
{
    return a ? &a->cfg : NULL;
}

static void cpu_conv1d_k3(const gguf_file_t *g, const gguf_tensor_t *tw,
                          const gguf_tensor_t *tb, const float *in_ct,
                          uint32_t c_in, uint32_t t_in, uint32_t c_out, uint32_t stride,
                          float *out_tc)
{
    uint32_t t_out = (t_in + 2u - 3u) / stride + 1u;
    const uint8_t *wbase = (const uint8_t *)gguf_tensor_data(g, tw);
    const float *bias = (const float *)gguf_tensor_data(g, tb);
    size_t row_elems = (size_t)c_in * 3u;
    size_t row_bytes = mcpo_ggml_row_bytes(tw->ggml_type, row_elems);
    float *wrow = (float *)malloc(row_elems * sizeof(float));
    for (uint32_t oc = 0; oc < c_out; oc++) {
        mcpo_dequant_row(wbase + (size_t)oc * row_bytes, tw->ggml_type, row_elems, wrow);
        float bv = bias[oc];
        for (uint32_t t = 0; t < t_out; t++) {
            double acc = (double)bv;
            int64_t t0 = (int64_t)(t * stride) - 1;
            for (uint32_t ic = 0; ic < c_in; ic++) {
                const float *wi = wrow + (size_t)ic * 3u;
                for (int64_t k = 0; k < 3; k++) {
                    int64_t ti = t0 + k;
                    if (ti >= 0 && ti < (int64_t)t_in) {
                        acc += (double)wi[k] * (double)in_ct[(size_t)ic * t_in + (size_t)ti];
                    }
                }
            }
            out_tc[(size_t)t * c_out + oc] = gelu_exact_f((float)acc);
        }
    }
    free(wrow);
}

int mcpo_cpu_audio_encode_mel(const mcpo_cpu_audio_t *a, const float *mel,
                              uint32_t n_frames, float **out_embeds, uint32_t *out_tokens)
{
    if (!a || !mel || n_frames < 2 || !out_embeds || !out_tokens) return -1;
    const mcpo_audio_cfg_t *cfg = &a->cfg;
    uint32_t D = cfg->d_model;
    uint32_t F = cfg->n_ff;
    uint32_t t1 = n_frames;
    uint32_t t2 = (t1 + 2u - 3u) / 2u + 1u;

    const gguf_tensor_t *c1w = gguf_find_tensor(&a->gguf, "encoder.conv1.weight");
    const gguf_tensor_t *c1b = gguf_find_tensor(&a->gguf, "encoder.conv1.bias");
    const gguf_tensor_t *c2w = gguf_find_tensor(&a->gguf, "encoder.conv2.weight");
    const gguf_tensor_t *c2b = gguf_find_tensor(&a->gguf, "encoder.conv2.bias");
    const gguf_tensor_t *pos = gguf_find_tensor(&a->gguf, "encoder.positional_embedding");
    const gguf_tensor_t *lnpw = gguf_find_tensor(&a->gguf, "encoder.ln_post.weight");
    const gguf_tensor_t *lnpb = gguf_find_tensor(&a->gguf, "encoder.ln_post.bias");
    const gguf_tensor_t *p1w = gguf_find_tensor(&a->gguf, "audio_projector.linear1.weight");
    const gguf_tensor_t *p1b = gguf_find_tensor(&a->gguf, "audio_projector.linear1.bias");
    const gguf_tensor_t *p2w = gguf_find_tensor(&a->gguf, "audio_projector.linear2.weight");
    const gguf_tensor_t *p2b = gguf_find_tensor(&a->gguf, "audio_projector.linear2.bias");
    if (!c1w || !c1b || !c2w || !c2b || !pos || !lnpw || !lnpb || !p1w || !p1b || !p2w || !p2b) {
        return -1;
    }

    float *c1_tc = (float *)malloc((size_t)t1 * D * sizeof(float));
    float *c1_ct = (float *)malloc((size_t)D * t1 * sizeof(float));
    float *hidden = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *normed = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *q = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *k = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *val = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *attn_o = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *proj_o = (float *)malloc((size_t)t2 * D * sizeof(float));
    float *mlp_h = (float *)malloc((size_t)t2 * F * sizeof(float));
    size_t max_r = F > cfg->out_dim ? F : cfg->out_dim;
    float *tmp_row = (float *)malloc(max_r * sizeof(float));

    cpu_conv1d_k3(&a->gguf, c1w, c1b, mel, cfg->n_mel, t1, D, 1u, c1_tc);
    for (uint32_t t = 0; t < t1; t++) {
        for (uint32_t c = 0; c < D; c++) {
            c1_ct[(size_t)c * t1 + t] = c1_tc[(size_t)t * D + c];
        }
    }
    cpu_conv1d_k3(&a->gguf, c2w, c2b, c1_ct, D, t1, D, 2u, hidden);

    const float *pos_data = (const float *)gguf_tensor_data(&a->gguf, pos);
    for (uint32_t t = 0; t < t2; t++) {
        uint32_t pi = (t < cfg->max_source_pos) ? t : (cfg->max_source_pos - 1u);
        const float *pe = pos_data + (size_t)pi * D;
        float *ht = hidden + (size_t)t * D;
        for (uint32_t d = 0; d < D; d++) ht[d] += pe[d];
    }

    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        char nm[96];
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn_ln.weight", l);
        const gguf_tensor_t *ln1w = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn_ln.bias", l);
        const gguf_tensor_t *ln1b = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.query.weight", l);
        const gguf_tensor_t *qw = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.query.bias", l);
        const gguf_tensor_t *qb = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.key.weight", l);
        const gguf_tensor_t *kw = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.value.weight", l);
        const gguf_tensor_t *vw = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.value.bias", l);
        const gguf_tensor_t *vb = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.out.weight", l);
        const gguf_tensor_t *ow = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.out.bias", l);
        const gguf_tensor_t *ob = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp_ln.weight", l);
        const gguf_tensor_t *ln2w = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp_ln.bias", l);
        const gguf_tensor_t *ln2b = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.0.weight", l);
        const gguf_tensor_t *m0w = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.0.bias", l);
        const gguf_tensor_t *m0b = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.2.weight", l);
        const gguf_tensor_t *m2w = gguf_find_tensor(&a->gguf, nm);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.2.bias", l);
        const gguf_tensor_t *m2b = gguf_find_tensor(&a->gguf, nm);

        const float *w1 = (const float *)gguf_tensor_data(&a->gguf, ln1w);
        const float *b1 = (const float *)gguf_tensor_data(&a->gguf, ln1b);
        for (uint32_t t = 0; t < t2; t++) {
            layernorm_f32(hidden + (size_t)t * D, w1, b1, D, cfg->ln_eps, normed + (size_t)t * D);
        }
        matmul_gguf_bias(&a->gguf, qw, qb, normed, t2, D, D, q, tmp_row);
        matmul_gguf_bias(&a->gguf, kw, NULL, normed, t2, D, D, k, tmp_row);
        matmul_gguf_bias(&a->gguf, vw, vb, normed, t2, D, D, val, tmp_row);
        cpu_sdpa_bidirectional(q, k, val, t2, cfg->n_heads, cfg->head_dim, attn_o);
        matmul_gguf_bias(&a->gguf, ow, ob, attn_o, t2, D, D, proj_o, tmp_row);
        for (size_t i = 0; i < (size_t)t2 * D; i++) hidden[i] += proj_o[i];

        const float *w2 = (const float *)gguf_tensor_data(&a->gguf, ln2w);
        const float *b2 = (const float *)gguf_tensor_data(&a->gguf, ln2b);
        for (uint32_t t = 0; t < t2; t++) {
            layernorm_f32(hidden + (size_t)t * D, w2, b2, D, cfg->ln_eps, normed + (size_t)t * D);
        }
        matmul_gguf_bias(&a->gguf, m0w, m0b, normed, t2, F, D, mlp_h, tmp_row);
        for (size_t i = 0; i < (size_t)t2 * F; i++) mlp_h[i] = gelu_exact_f(mlp_h[i]);
        matmul_gguf_bias(&a->gguf, m2w, m2b, mlp_h, t2, D, F, proj_o, tmp_row);
        for (size_t i = 0; i < (size_t)t2 * D; i++) hidden[i] += proj_o[i];
    }

    const float *pw = (const float *)gguf_tensor_data(&a->gguf, lnpw);
    const float *pb = (const float *)gguf_tensor_data(&a->gguf, lnpb);
    for (uint32_t t = 0; t < t2; t++) {
        layernorm_f32(hidden + (size_t)t * D, pw, pb, D, cfg->ln_eps, hidden + (size_t)t * D);
    }

    uint32_t od = cfg->out_dim;
    float *proj1 = (float *)malloc((size_t)t2 * od * sizeof(float));
    float *proj2 = (float *)malloc((size_t)t2 * od * sizeof(float));
    matmul_gguf_bias(&a->gguf, p1w, p1b, hidden, t2, od, D, proj1, tmp_row);
    for (size_t i = 0; i < (size_t)t2 * od; i++) {
        if (proj1[i] < 0.0f) proj1[i] = 0.0f;
    }
    matmul_gguf_bias(&a->gguf, p2w, p2b, proj1, t2, od, od, proj2, tmp_row);

    uint32_t step = cfg->pool_step ? cfg->pool_step : 5u;
    uint32_t n_out = t2 / step;
    if (n_out == 0) n_out = 1u;
    float *pooled = (float *)calloc((size_t)n_out * od, sizeof(float));
    for (uint32_t o = 0; o < n_out; o++) {
        uint32_t t_start = o * step;
        uint32_t t_end = t_start + step;
        if (t_end > t2) t_end = t2;
        float inv = 1.0f / (float)(t_end - t_start);
        float *dst = pooled + (size_t)o * od;
        for (uint32_t t = t_start; t < t_end; t++) {
            const float *src = proj2 + (size_t)t * od;
            for (uint32_t d = 0; d < od; d++) dst[d] += src[d] * inv;
        }
    }

    free(c1_tc);
    free(c1_ct);
    free(hidden);
    free(normed);
    free(q);
    free(k);
    free(val);
    free(attn_o);
    free(proj_o);
    free(mlp_h);
    free(tmp_row);
    free(proj1);
    free(proj2);

    *out_embeds = pooled;
    *out_tokens = n_out;
    return 0;
}
