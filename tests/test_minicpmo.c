#define _POSIX_C_SOURCE 200809L
#include "../src/minicpmo.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} buf_t;

static void b_grow(buf_t *b, size_t add)
{
    if (b->len + add <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2 : 4096;
    while (ncap < b->len + add) ncap *= 2;
    b->data = (uint8_t *)realloc(b->data, ncap);
    b->cap = ncap;
}

static void b_bytes(buf_t *b, const void *p, size_t n)
{
    b_grow(b, n);
    memcpy(b->data + b->len, p, n);
    b->len += n;
}

static void b_u32(buf_t *b, uint32_t v) { b_bytes(b, &v, 4); }
static void b_u64(buf_t *b, uint64_t v) { b_bytes(b, &v, 8); }
static void b_f32(buf_t *b, float v) { b_bytes(b, &v, 4); }
static void b_str(buf_t *b, const char *s)
{
    uint64_t l = (uint64_t)strlen(s);
    b_u64(b, l);
    b_bytes(b, s, (size_t)l);
}

static void b_kv_u32(buf_t *b, const char *k, uint32_t v) { b_str(b, k); b_u32(b, 4u); b_u32(b, v); }
static void b_kv_f32(buf_t *b, const char *k, float v) { b_str(b, k); b_u32(b, 6u); b_f32(b, v); }
static void b_kv_str(buf_t *b, const char *k, const char *v) { b_str(b, k); b_u32(b, 8u); b_str(b, v); }

typedef struct {
    char name[128];
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint8_t *raw;
    size_t nbytes;
} syn_tensor_t;

static float det_val(uint64_t seed, size_t idx, float scale)
{
    uint64_t x = seed * 6364136223846793005ULL + (uint64_t)idx * 1442695040888963407ULL + 1ULL;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    int32_t s = (int32_t)(x & 0xFFFFu) - 32768;
    return ((float)s / 32768.0f) * scale;
}

static void quant_q8_0_row(const float *src, size_t k, uint8_t *dst)
{
    size_t nb = k / 32u;
    for (size_t b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; i++) {
            float a = fabsf(src[b * 32 + i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        uint16_t hd = mcpo_f32_to_fp16(d);
        float qd = mcpo_fp16_to_f32(hd);
        float inv = qd > 0.0f ? (1.0f / qd) : 0.0f;
        uint8_t *bp = dst + b * 34u;
        bp[0] = (uint8_t)(hd & 0xFFu);
        bp[1] = (uint8_t)(hd >> 8);
        int8_t *qs = (int8_t *)(bp + 2);
        for (size_t i = 0; i < 32; i++) {
            int q = (int)lrintf(src[b * 32 + i] * inv);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            qs[i] = (int8_t)q;
        }
    }
}

static void quant_q4_k_row(const float *src, size_t k, uint8_t *dst)
{
    size_t nb = k / 256u;
    for (size_t b = 0; b < nb; b++) {
        uint8_t *bp = dst + b * 144u;
        memset(bp, 0, 144u);
        float scales[8], mins[8];
        float max_sc = 0.0f, max_mn = 0.0f;
        for (int sb = 0; sb < 8; sb++) {
            const float *sp = src + b * 256u + sb * 32u;
            float mn = sp[0], mx = sp[0];
            for (int i = 1; i < 32; i++) {
                if (sp[i] < mn) mn = sp[i];
                if (sp[i] > mx) mx = sp[i];
            }
            if (mn > 0.0f) mn = 0.0f;
            scales[sb] = (mx - mn) / 15.0f;
            mins[sb] = -mn;
            if (scales[sb] > max_sc) max_sc = scales[sb];
            if (mins[sb] > max_mn) max_mn = mins[sb];
        }
        float d = max_sc / 63.0f;
        float dmin = max_mn / 63.0f;
        uint16_t hd = mcpo_f32_to_fp16(d);
        uint16_t hdm = mcpo_f32_to_fp16(dmin);
        float qd = mcpo_fp16_to_f32(hd);
        float qdm = mcpo_fp16_to_f32(hdm);
        bp[0] = (uint8_t)(hd & 0xFFu);
        bp[1] = (uint8_t)(hd >> 8);
        bp[2] = (uint8_t)(hdm & 0xFFu);
        bp[3] = (uint8_t)(hdm >> 8);
        uint8_t qsc[8], qmn[8];
        for (int sb = 0; sb < 8; sb++) {
            int s = qd > 0.0f ? (int)lrintf(scales[sb] / qd) : 0;
            int m = qdm > 0.0f ? (int)lrintf(mins[sb] / qdm) : 0;
            if (s < 0) s = 0;
            if (s > 63) s = 63;
            if (m < 0) m = 0;
            if (m > 63) m = 63;
            qsc[sb] = (uint8_t)s;
            qmn[sb] = (uint8_t)m;
        }
        uint8_t *sc = bp + 4;
        for (int j = 0; j < 4; j++) {
            sc[j] = (uint8_t)(qsc[j] | ((qsc[j + 4] >> 4) << 6));
            sc[j + 4] = (uint8_t)(qmn[j] | ((qmn[j + 4] >> 4) << 6));
            sc[j + 8] = (uint8_t)((qsc[j + 4] & 0x0Fu) | ((qmn[j + 4] & 0x0Fu) << 4));
        }
        uint8_t *qs = bp + 16;
        for (int j = 0; j < 4; j++) {
            float d1 = qd * (float)qsc[2 * j];
            float m1 = qdm * (float)qmn[2 * j];
            float d2 = qd * (float)qsc[2 * j + 1];
            float m2 = qdm * (float)qmn[2 * j + 1];
            const float *p1 = src + b * 256u + (size_t)j * 64u;
            const float *p2 = p1 + 32u;
            for (int l = 0; l < 32; l++) {
                int v1 = d1 > 0.0f ? (int)lrintf((p1[l] + m1) / d1) : 0;
                int v2 = d2 > 0.0f ? (int)lrintf((p2[l] + m2) / d2) : 0;
                if (v1 < 0) v1 = 0;
                if (v1 > 15) v1 = 15;
                if (v2 < 0) v2 = 0;
                if (v2 > 15) v2 = 15;
                qs[j * 32 + l] = (uint8_t)((v1 & 0x0F) | ((v2 & 0x0F) << 4));
            }
        }
    }
}

static void quant_q6_k_row(const float *src, size_t k, uint8_t *dst)
{
    size_t nb = k / 256u;
    for (size_t b = 0; b < nb; b++) {
        uint8_t *bp = dst + b * 210u;
        memset(bp, 0, 210u);
        float amax = 0.0f;
        for (int i = 0; i < 256; i++) {
            float a = fabsf(src[b * 256u + i]);
            if (a > amax) amax = a;
        }
        float d = amax / (31.0f * 16.0f);
        uint16_t hd = mcpo_f32_to_fp16(d);
        float qd = mcpo_fp16_to_f32(hd);
        bp[208] = (uint8_t)(hd & 0xFFu);
        bp[209] = (uint8_t)(hd >> 8);
        int8_t *sc = (int8_t *)(bp + 192);
        for (int g = 0; g < 16; g++) sc[g] = 16;
        float step = qd * 16.0f;
        float inv = step > 0.0f ? (1.0f / step) : 0.0f;
        uint8_t *ql = bp;
        uint8_t *qh = bp + 128;
        for (int h = 0; h < 2; h++) {
            const float *base = src + b * 256u + (size_t)h * 128u;
            for (int l = 0; l < 32; l++) {
                int q1 = (int)lrintf(base[l + 0] * inv) + 32;
                int q2 = (int)lrintf(base[l + 32] * inv) + 32;
                int q3 = (int)lrintf(base[l + 64] * inv) + 32;
                int q4 = (int)lrintf(base[l + 96] * inv) + 32;
                if (q1 < 0) q1 = 0;
                if (q1 > 63) q1 = 63;
                if (q2 < 0) q2 = 0;
                if (q2 > 63) q2 = 63;
                if (q3 < 0) q3 = 0;
                if (q3 > 63) q3 = 63;
                if (q4 < 0) q4 = 0;
                if (q4 > 63) q4 = 63;
                ql[h * 64 + l] = (uint8_t)((q1 & 0x0F) | ((q3 & 0x0F) << 4));
                ql[h * 64 + l + 32] = (uint8_t)((q2 & 0x0F) | ((q4 & 0x0F) << 4));
                qh[h * 32 + l] = (uint8_t)(((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                           (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
        }
    }
}

static void add_syn_tensor(syn_tensor_t **arr, size_t *cnt, size_t *cap,
                           const char *name, uint32_t ndims, const uint64_t *dims,
                           uint32_t ggml_type, uint64_t seed, float scale, float bias_val)
{
    if (*cnt == *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *arr = (syn_tensor_t *)realloc(*arr, *cap * sizeof(syn_tensor_t));
    }
    syn_tensor_t *t = &(*arr)[(*cnt)++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims;
    uint64_t rows = 1;
    for (uint32_t d = 0; d < ndims; d++) {
        t->dims[d] = dims[d];
        if (d > 0) rows *= dims[d];
    }
    t->ggml_type = ggml_type;
    size_t k = (size_t)dims[0];
    size_t rb = mcpo_ggml_row_bytes(ggml_type, k);
    t->nbytes = (size_t)rows * rb;
    t->raw = (uint8_t *)calloc(1, t->nbytes);
    float *row = (float *)malloc(k * sizeof(float));
    for (uint64_t r = 0; r < rows; r++) {
        for (size_t j = 0; j < k; j++) {
            row[j] = bias_val + det_val(seed, (size_t)r * k + j, scale);
        }
        uint8_t *dst = t->raw + (size_t)r * rb;
        if (ggml_type == GGUF_TYPE_F32) {
            memcpy(dst, row, k * sizeof(float));
        } else if (ggml_type == GGUF_TYPE_F16) {
            for (size_t j = 0; j < k; j++) {
                uint16_t h = mcpo_f32_to_fp16(row[j]);
                dst[2 * j] = (uint8_t)(h & 0xFFu);
                dst[2 * j + 1] = (uint8_t)(h >> 8);
            }
        } else if (ggml_type == GGUF_TYPE_Q8_0) {
            quant_q8_0_row(row, k, dst);
        } else if (ggml_type == GGUF_TYPE_Q4_K) {
            quant_q4_k_row(row, k, dst);
        } else if (ggml_type == GGUF_TYPE_Q6_K) {
            quant_q6_k_row(row, k, dst);
        }
    }
    free(row);
}

static int write_gguf_file(const char *path, const buf_t *kv_buf, uint64_t n_kv,
                           const syn_tensor_t *ts, size_t nt)
{
    buf_t hdr = {0};
    b_bytes(&hdr, "GGUF", 4);
    b_u32(&hdr, 3u);
    b_u64(&hdr, (uint64_t)nt);
    b_u64(&hdr, n_kv);
    b_bytes(&hdr, kv_buf->data, kv_buf->len);

    uint64_t off = 0;
    for (size_t i = 0; i < nt; i++) {
        b_str(&hdr, ts[i].name);
        b_u32(&hdr, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) b_u64(&hdr, ts[i].dims[d]);
        b_u32(&hdr, ts[i].ggml_type);
        b_u64(&hdr, off);
        off = (off + ts[i].nbytes + 31u) & ~(uint64_t)31u;
    }
    size_t aligned_hdr = (hdr.len + 31u) & ~(size_t)31u;
    while (hdr.len < aligned_hdr) {
        uint8_t z = 0;
        b_bytes(&hdr, &z, 1);
    }

    FILE *fp = fopen(path, "wb");
    if (!fp) {
        free(hdr.data);
        return -1;
    }
    fwrite(hdr.data, 1, hdr.len, fp);
    uint8_t zeros[32] = {0};
    for (size_t i = 0; i < nt; i++) {
        fwrite(ts[i].raw, 1, ts[i].nbytes, fp);
        size_t pad = ((ts[i].nbytes + 31u) & ~(size_t)31u) - ts[i].nbytes;
        if (pad) fwrite(zeros, 1, pad, fp);
    }
    fclose(fp);
    free(hdr.data);
    return 0;
}

static int build_synthetic_llm(const char *path, uint32_t mat_type, uint32_t dn_type)
{
    uint32_t nl = 4u, D = 256u, n_heads = 4u, n_kv = 2u, hd = 128u;
    uint32_t hk = 4u, hv = 8u, sd = 64u, ck = 4u;
    uint32_t n_exp = 8u, topk = 2u, n_ff = 256u, vocab = 64u;
    uint32_t qkv_dim = (2u * hk + hv) * sd;
    uint32_t v_dim = hv * sd;

    buf_t kv = {0};
    uint64_t n_kv_entries = 0;
    b_kv_str(&kv, "general.architecture", "qwen35moe"); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.block_count", nl); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.embedding_length", D); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.feed_forward_length", n_ff); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.attention.head_count", n_heads); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.attention.head_count_kv", n_kv); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.attention.key_length", hd); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.context_length", 1024u); n_kv_entries++;
    b_kv_f32(&kv, "qwen35moe.rope.freq_base", 10000000.0f); n_kv_entries++;
    b_kv_f32(&kv, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.expert_count", n_exp); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.expert_used_count", topk); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.expert_feed_forward_length", n_ff); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.expert_shared_feed_forward_length", n_ff); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.ssm.conv_kernel", ck); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.ssm.state_size", sd); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.ssm.group_count", hk); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.ssm.time_step_rank", hv); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.ssm.inner_size", v_dim); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.full_attention_interval", 4u); n_kv_entries++;
    b_kv_u32(&kv, "qwen35moe.rope.dimension_count", 32u); n_kv_entries++;

    syn_tensor_t *ts = NULL;
    size_t nt = 0, cap = 0;
    uint64_t s = 100;
    uint64_t d2[4];
    d2[0] = D; d2[1] = vocab;
    add_syn_tensor(&ts, &nt, &cap, "token_embd.weight", 2, d2, mat_type, s++, 0.15f, 0.0f);
    d2[0] = D;
    add_syn_tensor(&ts, &nt, &cap, "output_norm.weight", 1, d2, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
    d2[0] = D; d2[1] = vocab;
    add_syn_tensor(&ts, &nt, &cap, "output.weight", 2, d2, dn_type, s++, 0.12f, 0.0f);

    for (uint32_t l = 0; l < nl; l++) {
        char nm[128];
        d2[0] = D;
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
        snprintf(nm, sizeof(nm), "blk.%u.post_attention_norm.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.1f, 1.0f);

        if ((l + 1u) % 4u != 0u) {
            d2[0] = D; d2[1] = qkv_dim;
            snprintf(nm, sizeof(nm), "blk.%u.attn_qkv.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, dn_type, s++, 0.08f, 0.0f);
            d2[0] = D; d2[1] = v_dim;
            snprintf(nm, sizeof(nm), "blk.%u.attn_gate.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
            d2[0] = D; d2[1] = hv;
            snprintf(nm, sizeof(nm), "blk.%u.ssm_alpha.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.05f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_beta.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.05f, 0.0f);
            d2[0] = hv;
            snprintf(nm, sizeof(nm), "blk.%u.ssm_a", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.2f, -0.5f);
            snprintf(nm, sizeof(nm), "blk.%u.ssm_dt.bias", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.1f, 0.2f);
            d2[0] = ck; d2[1] = qkv_dim;
            snprintf(nm, sizeof(nm), "blk.%u.ssm_conv1d.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, GGUF_TYPE_F32, s++, 0.2f, 0.0f);
            d2[0] = sd;
            snprintf(nm, sizeof(nm), "blk.%u.ssm_norm.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
            d2[0] = v_dim; d2[1] = D;
            snprintf(nm, sizeof(nm), "blk.%u.ssm_out.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
        } else {
            d2[0] = D; d2[1] = n_heads * hd * 2u;
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
            d2[0] = D; d2[1] = n_kv * hd;
            snprintf(nm, sizeof(nm), "blk.%u.attn_k.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_v.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, dn_type, s++, 0.08f, 0.0f);
            d2[0] = n_heads * hd; d2[1] = D;
            snprintf(nm, sizeof(nm), "blk.%u.attn_output.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
            d2[0] = hd;
            snprintf(nm, sizeof(nm), "blk.%u.attn_q_norm.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
            snprintf(nm, sizeof(nm), "blk.%u.attn_k_norm.weight", l);
            add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
        }

        d2[0] = D; d2[1] = n_exp;
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, GGUF_TYPE_F32, s++, 0.1f, 0.0f);
        {
            float *rw = (float *)ts[nt - 1].raw;
            for (uint32_t e = 0; e < n_exp; e++) {
                rw[e * D + (e % D)] += 4.0f * (float)(e + 1u) / (float)n_exp;
            }
        }
        d2[0] = D;
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_inp_shexp.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 1, d2, GGUF_TYPE_F32, s++, 0.2f, 0.0f);
        d2[0] = D; d2[1] = n_ff; d2[2] = n_exp;
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_exps.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 3, d2, mat_type, s++, 0.08f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_exps.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 3, d2, mat_type, s++, 0.08f, 0.0f);
        d2[0] = n_ff; d2[1] = D; d2[2] = n_exp;
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_exps.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 3, d2, dn_type, s++, 0.08f, 0.0f);
        d2[0] = D; d2[1] = n_ff;
        snprintf(nm, sizeof(nm), "blk.%u.ffn_gate_shexp.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
        snprintf(nm, sizeof(nm), "blk.%u.ffn_up_shexp.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, mat_type, s++, 0.08f, 0.0f);
        d2[0] = n_ff; d2[1] = D;
        snprintf(nm, sizeof(nm), "blk.%u.ffn_down_shexp.weight", l);
        add_syn_tensor(&ts, &nt, &cap, nm, 2, d2, dn_type, s++, 0.08f, 0.0f);
    }

    int rc = write_gguf_file(path, &kv, n_kv_entries, ts, nt);
    free(kv.data);
    for (size_t i = 0; i < nt; i++) free(ts[i].raw);
    free(ts);
    return rc;
}

static int build_synthetic_vision(const char *path)
{
    uint32_t nl = 2u, D = 64u, F = 128u, n_heads = 4u, P = 4u, img_sz = 16u;
    uint32_t pside = 4u, mff = 128u, out_d = 64u;
    buf_t kv = {0};
    uint64_t n_kv = 0;
    b_kv_str(&kv, "general.architecture", "clip"); n_kv++;
    b_kv_u32(&kv, "clip.vision.block_count", nl); n_kv++;
    b_kv_u32(&kv, "clip.vision.embedding_length", D); n_kv++;
    b_kv_u32(&kv, "clip.vision.feed_forward_length", F); n_kv++;
    b_kv_u32(&kv, "clip.vision.attention.head_count", n_heads); n_kv++;
    b_kv_u32(&kv, "clip.vision.patch_size", P); n_kv++;
    b_kv_u32(&kv, "clip.vision.image_size", img_sz); n_kv++;
    b_kv_f32(&kv, "clip.vision.attention.layer_norm_epsilon", 1e-6f); n_kv++;
    b_str(&kv, "clip.vision.wa_layer_indexes"); b_u32(&kv, 9u); b_u32(&kv, 5u); b_u64(&kv, 1u); b_u32(&kv, 0u); n_kv++;

    syn_tensor_t *ts = NULL;
    size_t nt = 0, cap = 0;
    uint64_t s = 500;
    uint64_t d4[4];
    d4[0] = P; d4[1] = P; d4[2] = 3; d4[3] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.patch_embd.weight", 4, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    d4[0] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.patch_embd.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = D; d4[1] = pside * pside;
    add_syn_tensor(&ts, &nt, &cap, "v.position_embd.weight", 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);

    for (uint32_t l = 0; l < nl; l++) {
        char nm[96];
        d4[0] = D;
        snprintf(nm, sizeof(nm), "v.blk.%u.ln1.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln1.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln2.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.ln2.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        d4[0] = D; d4[1] = D;
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_q.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_k.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_v.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_out.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        d4[0] = D;
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_q.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_k.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_v.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "v.blk.%u.attn_out.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        d4[0] = D; d4[1] = F;
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_down.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        d4[0] = F;
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_down.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        d4[0] = F; d4[1] = D;
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_up.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        d4[0] = D;
        snprintf(nm, sizeof(nm), "v.blk.%u.ffn_up.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    }

    d4[0] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ln1.weight", 1, d4, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ln1.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = D; d4[1] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_q.weight", 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_k.weight", 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_v.weight", 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_out.weight", 2, d4, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    d4[0] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_q.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_k.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_v.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.attn_out.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = 4 * D;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ds_ln.weight", 1, d4, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ds_ln.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = 4 * D; d4[1] = mff;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ds_ffn_up.weight", 2, d4, GGUF_TYPE_F16, s++, 0.08f, 0.0f);
    d4[0] = mff;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ds_ffn_up.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = mff; d4[1] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ds_ffn_down.weight", 2, d4, GGUF_TYPE_F16, s++, 0.08f, 0.0f);
    d4[0] = D;
    add_syn_tensor(&ts, &nt, &cap, "v.vit_merger.ds_ffn_down.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);

    add_syn_tensor(&ts, &nt, &cap, "v.post_ln.weight", 1, d4, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
    add_syn_tensor(&ts, &nt, &cap, "v.post_ln.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);

    d4[0] = 4 * D;
    add_syn_tensor(&ts, &nt, &cap, "mm.input_norm.weight", 1, d4, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
    add_syn_tensor(&ts, &nt, &cap, "mm.input_norm.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = 4 * D; d4[1] = 4 * D;
    add_syn_tensor(&ts, &nt, &cap, "mm.up.weight", 2, d4, GGUF_TYPE_F16, s++, 0.08f, 0.0f);
    d4[0] = 4 * D;
    add_syn_tensor(&ts, &nt, &cap, "mm.up.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d4[0] = 4 * D; d4[1] = out_d;
    add_syn_tensor(&ts, &nt, &cap, "mm.down.weight", 2, d4, GGUF_TYPE_F16, s++, 0.08f, 0.0f);
    d4[0] = out_d;
    add_syn_tensor(&ts, &nt, &cap, "mm.down.bias", 1, d4, GGUF_TYPE_F32, s++, 0.05f, 0.0f);

    int rc = write_gguf_file(path, &kv, n_kv, ts, nt);
    free(kv.data);
    for (size_t i = 0; i < nt; i++) free(ts[i].raw);
    free(ts);
    return rc;
}

static int build_synthetic_audio(const char *path)
{
    uint32_t nl = 2u, D = 64u, F = 128u, n_heads = 4u, n_mel = 16u, out_d = 64u;
    buf_t kv = {0};
    uint64_t n_kv = 0;
    b_kv_str(&kv, "general.architecture", "whisper"); n_kv++;
    b_kv_u32(&kv, "encoder_layers", nl); n_kv++;
    b_kv_u32(&kv, "d_model", D); n_kv++;
    b_kv_u32(&kv, "encoder_attention_heads", n_heads); n_kv++;
    b_kv_u32(&kv, "encoder_ffn_dim", F); n_kv++;
    b_kv_u32(&kv, "n_mel", n_mel); n_kv++;
    b_kv_u32(&kv, "n_fft", 201u); n_kv++;
    b_kv_u32(&kv, "audio_pool_step", 5u); n_kv++;

    syn_tensor_t *ts = NULL;
    size_t nt = 0, cap = 0;
    uint64_t s = 900;
    uint64_t d3[4];
    d3[0] = 3; d3[1] = n_mel; d3[2] = D;
    add_syn_tensor(&ts, &nt, &cap, "encoder.conv1.weight", 3, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    d3[0] = 1; d3[1] = D;
    add_syn_tensor(&ts, &nt, &cap, "encoder.conv1.bias", 2, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d3[0] = 3; d3[1] = D; d3[2] = D;
    add_syn_tensor(&ts, &nt, &cap, "encoder.conv2.weight", 3, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    d3[0] = 1; d3[1] = D;
    add_syn_tensor(&ts, &nt, &cap, "encoder.conv2.bias", 2, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d3[0] = D; d3[1] = 64u;
    add_syn_tensor(&ts, &nt, &cap, "encoder.positional_embedding", 2, d3, GGUF_TYPE_F32, s++, 0.1f, 0.0f);
    d3[0] = D;
    add_syn_tensor(&ts, &nt, &cap, "encoder.ln_post.weight", 1, d3, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
    add_syn_tensor(&ts, &nt, &cap, "encoder.ln_post.bias", 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);

    for (uint32_t l = 0; l < nl; l++) {
        char nm[96];
        d3[0] = D;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn_ln.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn_ln.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp_ln.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.1f, 1.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp_ln.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        d3[0] = D; d3[1] = D;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.query.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.key.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.value.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.out.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        d3[0] = D;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.query.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.value.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.attn.out.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        d3[0] = D; d3[1] = F;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.0.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        d3[0] = F;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.0.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
        d3[0] = F; d3[1] = D;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.2.weight", l); add_syn_tensor(&ts, &nt, &cap, nm, 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
        d3[0] = D;
        snprintf(nm, sizeof(nm), "encoder.blocks.%u.mlp.2.bias", l); add_syn_tensor(&ts, &nt, &cap, nm, 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    }

    d3[0] = D; d3[1] = out_d;
    add_syn_tensor(&ts, &nt, &cap, "audio_projector.linear1.weight", 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    d3[0] = out_d;
    add_syn_tensor(&ts, &nt, &cap, "audio_projector.linear1.bias", 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);
    d3[0] = out_d; d3[1] = out_d;
    add_syn_tensor(&ts, &nt, &cap, "audio_projector.linear2.weight", 2, d3, GGUF_TYPE_F16, s++, 0.1f, 0.0f);
    d3[0] = out_d;
    add_syn_tensor(&ts, &nt, &cap, "audio_projector.linear2.bias", 1, d3, GGUF_TYPE_F32, s++, 0.05f, 0.0f);

    int rc = write_gguf_file(path, &kv, n_kv, ts, nt);
    free(kv.data);
    for (size_t i = 0; i < nt; i++) free(ts[i].raw);
    free(ts);
    return rc;
}

static double cosine_sim(const float *a, const float *b, size_t n, float *out_max_abs)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    if (out_max_abs) *out_max_abs = mx;
    return (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
}

static int test_quants(void)
{
    float src[256];
    for (int i = 0; i < 256; i++) src[i] = det_val(77, (size_t)i, 2.0f);
    uint8_t b8[256 / 32 * 34], b4k[144], b6k[210];
    float d8[256], d4k[256], d6k[256];
    quant_q8_0_row(src, 256, b8);
    quant_q4_k_row(src, 256, b4k);
    quant_q6_k_row(src, 256, b6k);
    mcpo_dequant_row(b8, GGUF_TYPE_Q8_0, 256, d8);
    mcpo_dequant_row(b4k, GGUF_TYPE_Q4_K, 256, d4k);
    mcpo_dequant_row(b6k, GGUF_TYPE_Q6_K, 256, d6k);

    float m8 = 0, m4 = 0, m6 = 0;
    double c8 = cosine_sim(src, d8, 256, &m8);
    double c4 = cosine_sim(src, d4k, 256, &m4);
    double c6 = cosine_sim(src, d6k, 256, &m6);
    printf("  quants: Q8_0 cos=%.6f max=%.4f | Q4_K cos=%.6f max=%.4f | Q6_K cos=%.6f max=%.4f\n",
           c8, m8, c4, m4, c6, m6);
    if (c8 < 0.9999 || c4 < 0.995 || c6 < 0.999) return 1;

    float mat[40 * 256];
    for (size_t i = 0; i < 40 * 256; i++) mat[i] = det_val(88, i, 1.5f);
    uint8_t *q4a = (uint8_t *)malloc(mcpo_q4a_matrix_bytes(40, 256));
    mcpo_quantize_matrix_to_q4a(mat, GGUF_TYPE_F32, 40, 256, q4a);
    float dq[256];
    float worst = 0.0f;
    double min_cos = 1.0;
    for (size_t r = 0; r < 40; r++) {
        mcpo_dequant_row_q4a(q4a, 40, 256, r, dq);
        float mr = 0.0f;
        double cr = cosine_sim(mat + r * 256, dq, 256, &mr);
        if (mr > worst) worst = mr;
        if (cr < min_cos) min_cos = cr;
    }
    free(q4a);
    printf("  Q4A planar (40x256): min_cos=%.6f max_err=%.4f\n", min_cos, worst);
    return (min_cos < 0.995) ? 1 : 0;
}

#ifdef AI_HAS_METAL
typedef struct {
    int32_t *ids;
    int cap;
    int cnt;
} sam_cap_t;

static int sam_cap_cb(int32_t tid, const char *piece, size_t plen, int n_gen, double elapsed, void *u)
{
    (void)piece;
    (void)plen;
    (void)n_gen;
    (void)elapsed;
    sam_cap_t *c = (sam_cap_t *)u;
    if (c->cnt < c->cap) c->ids[c->cnt++] = tid;
    return 0;
}
#endif

static int test_cpu_and_metal(void)
{
    const char *llm_q4k_path = "/tmp/test_mcpo_llm_q4k.gguf";
    const char *llm_q8_path = "/tmp/test_mcpo_llm_q8.gguf";
    const char *vis_path = "/tmp/test_mcpo_vis.gguf";
    const char *aud_path = "/tmp/test_mcpo_aud.gguf";

    if (build_synthetic_llm(llm_q4k_path, GGUF_TYPE_Q4_K, GGUF_TYPE_Q6_K) != 0) return 1;
    if (build_synthetic_llm(llm_q8_path, GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0) != 0) return 1;
    if (build_synthetic_vision(vis_path) != 0) return 1;
    if (build_synthetic_audio(aud_path) != 0) return 1;

    int32_t prompt[16] = { 1, 7, 13, 5, 29, 3, 19, 2, 41, 8, 17, 23, 31, 4, 9, 15 };
    int32_t dec_tok = 11;

    mcpo_cpu_llm_t *cpu_q4k = mcpo_cpu_llm_create(llm_q4k_path, 256);
    mcpo_cpu_llm_t *cpu_q8 = mcpo_cpu_llm_create(llm_q8_path, 256);
    if (!cpu_q4k || !cpu_q8) return 1;
    float lg_q4k_pf[64], lg_q4k_dec[64], lg_q8_pf[64], lg_q8_dec[64];
    mcpo_cpu_llm_forward_tokens(cpu_q4k, prompt, 16, lg_q4k_pf);
    mcpo_cpu_llm_forward_tokens(cpu_q4k, &dec_tok, 1, lg_q4k_dec);
    mcpo_cpu_llm_forward_tokens(cpu_q8, prompt, 16, lg_q8_pf);
    mcpo_cpu_llm_forward_tokens(cpu_q8, &dec_tok, 1, lg_q8_dec);

    for (int i = 0; i < 64; i++) {
        if (!isfinite(lg_q4k_pf[i]) || !isfinite(lg_q4k_dec[i]) ||
            !isfinite(lg_q8_pf[i]) || !isfinite(lg_q8_dec[i])) return 1;
    }
    printf("  CPU LLM Q4_K/Q6_K & Q8_0: finite logits verified (argmax_pf=%d, argmax_dec=%d)\n",
           mcpo_sample_token(lg_q4k_pf, 64, NULL, NULL),
           mcpo_sample_token(lg_q4k_dec, 64, NULL, NULL));

    mcpo_cpu_vision_t *cvis = mcpo_cpu_vision_create(vis_path);
    float chw[3 * 16 * 16];
    for (int i = 0; i < 3 * 16 * 16; i++) chw[i] = det_val(31, (size_t)i, 1.0f);
    float *cvis_out = NULL;
    uint32_t cvis_tok = 0;
    if (mcpo_cpu_vision_encode(cvis, chw, 16, 16, &cvis_out, &cvis_tok) != 0 || cvis_tok != 1u) return 1;
    printf("  CPU Vision ViT + merger + resampler: %u tokens, e[0]=%.4f\n", cvis_tok, cvis_out[0]);

    mcpo_cpu_audio_t *caud = mcpo_cpu_audio_create(aud_path);
    float mel[16 * 20];
    for (int i = 0; i < 16 * 20; i++) mel[i] = det_val(47, (size_t)i, 1.0f);
    float *caud_out = NULL;
    uint32_t caud_tok = 0;
    if (mcpo_cpu_audio_encode_mel(caud, mel, 20, &caud_out, &caud_tok) != 0 || caud_tok != 2u) return 1;
    printf("  CPU Audio Whisper + projector + avgpool5: %u tokens, e[0]=%.4f\n", caud_tok, caud_out[0]);

    int fail = 0;

#ifdef AI_HAS_METAL
    mcpo_opts_t opts;
    memset(&opts, 0, sizeof(opts));
    opts.max_ctx = 256u;
    opts.max_batch = 4u;
    opts.weight_mode = MCPO_W_NATIVE;
    opts.metal4_mode = MCPO_M4_AUTO;
    opts.vision_path = vis_path;
    opts.audio_path = aud_path;

    mcpo_metal_engine_t *m_q4k = mcpo_metal_create(llm_q4k_path, &opts);
    if (!m_q4k) return 1;
    int32_t g_pf_tok = 0, g_dec_tok = 0;
    float mg_pf[64], mg_dec[64];
    mcpo_metal_prefill_tokens(m_q4k, prompt, 16, &g_pf_tok);
    mcpo_metal_get_logits(m_q4k, mg_pf);
    mcpo_metal_decode_step(m_q4k, dec_tok, &g_dec_tok);
    mcpo_metal_get_logits(m_q4k, mg_dec);

    float max_pf = 0.0f, max_dec = 0.0f;
    double cos_pf = cosine_sim(lg_q4k_pf, mg_pf, 64, &max_pf);
    double cos_dec = cosine_sim(lg_q4k_dec, mg_dec, 64, &max_dec);
    printf("  Metal(%s, m4=%d) Q4_K/Q6_K vs CPU: prefill cos=%.6f max=%.5f | decode cos=%.6f max=%.5f\n",
           mcpo_metal_device_name(m_q4k), mcpo_metal_is_metal4(m_q4k), cos_pf, max_pf, cos_dec, max_dec);
    if (cos_pf < 0.999 || cos_dec < 0.999) fail = 1;

    float *mvis_out = NULL;
    uint32_t mvis_tok = 0;
    double vsec = 0.0;
    if (mcpo_metal_vision_encode(m_q4k, chw, 16, 16, &mvis_out, &mvis_tok, &vsec) != 0) fail = 1;
    else {
        float mv = 0.0f;
        double cv = cosine_sim(cvis_out, mvis_out, (size_t)cvis_tok * 64u, &mv);
        printf("  Metal Vision vs CPU: cos=%.6f max=%.5f (%.2f ms)\n", cv, mv, vsec * 1e3);
        if (cv < 0.999) fail = 1;
        free(mvis_out);
    }

    float *maud_out = NULL;
    uint32_t maud_tok = 0;
    double asec = 0.0;
    if (mcpo_metal_audio_encode_mel(m_q4k, mel, 20, &maud_out, &maud_tok, &asec) != 0) fail = 1;
    else {
        float ma = 0.0f;
        double ca = cosine_sim(caud_out, maud_out, (size_t)caud_tok * 64u, &ma);
        printf("  Metal Audio vs CPU: cos=%.6f max=%.5f (%.2f ms)\n", ca, ma, asec * 1e3);
        if (ca < 0.999) fail = 1;
        free(maud_out);
    }
    mcpo_metal_destroy(m_q4k);

    opts.vision_path = NULL;
    opts.audio_path = NULL;
    mcpo_metal_engine_t *m_q8 = mcpo_metal_create(llm_q8_path, &opts);
    if (!m_q8) return 1;
    mcpo_metal_prefill_tokens(m_q8, prompt, 16, &g_pf_tok);
    mcpo_metal_get_logits(m_q8, mg_pf);
    mcpo_metal_decode_step(m_q8, dec_tok, &g_dec_tok);
    mcpo_metal_get_logits(m_q8, mg_dec);
    cos_pf = cosine_sim(lg_q8_pf, mg_pf, 64, &max_pf);
    cos_dec = cosine_sim(lg_q8_dec, mg_dec, 64, &max_dec);
    printf("  Metal Q8_0 vs CPU: prefill cos=%.6f max=%.5f | decode cos=%.6f max=%.5f\n",
           cos_pf, max_pf, cos_dec, max_dec);
    if (cos_pf < 0.999 || cos_dec < 0.999) fail = 1;
    mcpo_metal_destroy(m_q8);

    opts.weight_mode = MCPO_W_Q4A;
    opts.metal4_mode = MCPO_M4_OFF;
    mcpo_metal_engine_t *m_q4a_m3 = mcpo_metal_create(llm_q8_path, &opts);
    if (!m_q4a_m3) return 1;
    float q4a_m3_pf[64], q4a_m3_dec[64];
    mcpo_metal_prefill_tokens(m_q4a_m3, prompt, 16, &g_pf_tok);
    mcpo_metal_get_logits(m_q4a_m3, q4a_m3_pf);
    mcpo_metal_decode_step(m_q4a_m3, dec_tok, &g_dec_tok);
    mcpo_metal_get_logits(m_q4a_m3, q4a_m3_dec);
    cos_pf = cosine_sim(lg_q8_pf, q4a_m3_pf, 64, &max_pf);
    cos_dec = cosine_sim(lg_q8_dec, q4a_m3_dec, 64, &max_dec);
    printf("  Metal3 Q4A vs Q8_0 CPU: prefill cos=%.6f max=%.5f | decode cos=%.6f max=%.5f\n",
           cos_pf, max_pf, cos_dec, max_dec);
    if (cos_pf < 0.65 || cos_dec < 0.65) fail = 1;

    opts.metal4_mode = MCPO_M4_AUTO;
    mcpo_metal_engine_t *m_q4a = mcpo_metal_create(llm_q8_path, &opts);
    if (!m_q4a) return 1;
    mcpo_metal_prefill_tokens(m_q4a, prompt, 16, &g_pf_tok);
    mcpo_metal_get_logits(m_q4a, mg_pf);
    mcpo_metal_decode_step(m_q4a, dec_tok, &g_dec_tok);
    mcpo_metal_get_logits(m_q4a, mg_dec);
    cos_pf = cosine_sim(q4a_m3_pf, mg_pf, 64, &max_pf);
    cos_dec = cosine_sim(q4a_m3_dec, mg_dec, 64, &max_dec);
    printf("  Metal(m4=%d) Q4A vs Metal3 Q4A: prefill cos=%.6f max=%.5f | decode cos=%.6f max=%.5f\n",
           mcpo_metal_is_metal4(m_q4a), cos_pf, max_pf, cos_dec, max_dec);
    if (cos_pf < 0.9999 || cos_dec < 0.9999) fail = 1;

    int32_t prompt32[32];
    for (int i = 0; i < 32; i++) prompt32[i] = (int32_t)((i * 7 + 3) % 64);
    int32_t g32_m3 = 0, g32_m4 = 0, gd32_m3 = 0, gd32_m4 = 0;
    mcpo_metal_reset(m_q4a_m3);
    mcpo_metal_reset(m_q4a);
    mcpo_metal_prefill_tokens(m_q4a_m3, prompt32, 32, &g32_m3);
    mcpo_metal_get_logits(m_q4a_m3, q4a_m3_pf);
    mcpo_metal_decode_step(m_q4a_m3, dec_tok, &gd32_m3);
    mcpo_metal_get_logits(m_q4a_m3, q4a_m3_dec);
    mcpo_metal_prefill_tokens(m_q4a, prompt32, 32, &g32_m4);
    mcpo_metal_get_logits(m_q4a, mg_pf);
    mcpo_metal_decode_step(m_q4a, dec_tok, &gd32_m4);
    mcpo_metal_get_logits(m_q4a, mg_dec);
    cos_pf = cosine_sim(q4a_m3_pf, mg_pf, 64, &max_pf);
    cos_dec = cosine_sim(q4a_m3_dec, mg_dec, 64, &max_dec);
    printf("  Metal(m4=%d) Q4A M=32 INT8 vs M3: prefill cos=%.6f max=%.5f arg=(%d,%d) | decode cos=%.6f max=%.5f arg=(%d,%d)\n",
           mcpo_metal_is_metal4(m_q4a), cos_pf, max_pf, g32_m3, g32_m4, cos_dec, max_dec, gd32_m3, gd32_m4);
    if (cos_pf < 0.99 || cos_dec < 0.99 || g32_m3 != g32_m4 || gd32_m3 != gd32_m4) fail = 1;

    int32_t batch_out[16];
    double bpf = 0, bdec = 0, btps = 0;
    if (mcpo_metal_generate_batch(m_q4a, 4, prompt, 16, 4, batch_out, &bpf, &bdec, &btps) != 0) fail = 1;
    for (int s = 1; s < 4; s++) {
        for (int t = 0; t < 4; t++) {
            if (batch_out[s * 4 + t] != batch_out[t]) fail = 1;
        }
    }
    printf("  Metal Q4A B=4 determinism: PASS (%.1f agg tok/s)\n", btps);

    int32_t ar_ids[64], sam_ids[64];
    sam_cap_t cap_ar = { ar_ids, 64, 0 };
    sam_cap_t cap_sam = { sam_ids, 64, 0 };
    mcpo_gen_params_t gp_ar = { 0.0f, 1.0f, 0, 64, 1u, 0 };
    mcpo_gen_params_t gp_sam = { 0.0f, 1.0f, 0, 64, 1u, 7 };
    mcpo_gen_stats_t st_ar, st_sam;
    if (mcpo_metal_generate(m_q4a, prompt, 16, &gp_ar, sam_cap_cb, &cap_ar, &st_ar) != 0 ||
        mcpo_metal_generate(m_q4a, prompt, 16, &gp_sam, sam_cap_cb, &cap_sam, &st_sam) != 0) {
        fail = 1;
    } else {
        int sam_diff = (cap_ar.cnt != cap_sam.cnt) ? 1 : 0;
        for (int t = 0; t < cap_ar.cnt && t < cap_sam.cnt; t++) {
            if (ar_ids[t] != sam_ids[t]) sam_diff++;
        }
        printf("  Metal Q4A SAM parity: %d/%d match (diff=%d, acc=%.2f)\n",
               cap_sam.cnt - sam_diff, cap_ar.cnt, sam_diff, st_sam.sam_accept_mean);
        if (sam_diff != 0) fail = 1;
    }
    mcpo_metal_destroy(m_q4a_m3);
    mcpo_metal_destroy(m_q4a);
#endif

    free(cvis_out);
    free(caud_out);
    mcpo_cpu_vision_destroy(cvis);
    mcpo_cpu_audio_destroy(caud);
    mcpo_cpu_llm_destroy(cpu_q4k);
    mcpo_cpu_llm_destroy(cpu_q8);
    unlink(llm_q4k_path);
    unlink(llm_q8_path);
    unlink(vis_path);
    unlink(aud_path);
    return fail;
}

int main(void)
{
    printf("Running MiniCPM-o 5.5 engine tests...\n");
    if (test_quants() != 0) {
        fprintf(stderr, "FAIL: test_quants\n");
        return 1;
    }
    if (test_cpu_and_metal() != 0) {
        fprintf(stderr, "FAIL: test_cpu_and_metal\n");
        return 1;
    }
    printf("ALL MINICPM-O 5.5 TESTS PASSED!\n");
    return 0;
}
