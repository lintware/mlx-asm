#ifndef __APPLE__
#define _POSIX_C_SOURCE 200809L
#endif
#include "tinyasr.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef TASR_HAVE_ZLIB
#include <zlib.h>
#endif
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>

static inline float32x4_t fast_exp4_neon(float32x4_t x)
{
    x = vmaxq_f32(x, vdupq_n_f32(-87.3f));
    float32x4_t fx = vrndaq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(x, fx, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, fx, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t emm = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(emm));
}

static inline float32x4_t fast_sigmoid4_neon(float32x4_t x)
{
    float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, fast_exp4_neon(vnegq_f32(x))));
}

static inline float32x4_t fast_tanh4_neon(float32x4_t x)
{
    float32x4_t ax = vabsq_f32(x);
    float32x4_t e = fast_exp4_neon(vmulq_f32(ax, vdupq_n_f32(-2.0f)));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t t = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
    return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(t), sign));
}
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

void tasr_engine_opts_defaults(tasr_engine_opts_t *opt)
{
    memset(opt, 0, sizeof(*opt));
    opt->weight_mode = TASR_W_AUTO;
    opt->metal4_mode = TASR_M4_AUTO;
    opt->dec_mode = TASR_DEC_AUTO;
    opt->use_residency = 1;
    opt->profile_stages = 0;
}

float tasr_f16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h >> 15);
    uint32_t e = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t m = (uint32_t)(h & 0x3ffu);
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s << 31;
        } else {
            uint32_t exp_v = 127u - 15u + 1u;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                exp_v--;
            }
            bits = (s << 31) | (exp_v << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        bits = (s << 31) | (0xffu << 23) | (m << 13);
    } else {
        bits = (s << 31) | ((e + 127u - 15u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

uint16_t tasr_f32_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000u) >> 13));
    } else if (e >= 31) {
        if (e == 143 && m != 0u) return (uint16_t)(s | 0x7e00u);
        return (uint16_t)(s | 0x7c00u);
    }
    uint32_t h = s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13);
    return (uint16_t)h;
}

static uint32_t hash_str(const char *s)
{
    uint32_t h = 2166136261u;
    while (*s) {
        h ^= (uint8_t)*s++;
        h *= 16777619u;
    }
    return h;
}

static char *tasr_strdup(const char *s)
{
    if (!s) return NULL;
    size_t n = strlen(s);
    char *p = malloc(n + 1u);
    if (p) memcpy(p, s, n + 1u);
    return p;
}

static uint8_t *read_file_maybe_gz(const char *path, size_t *out_len)
{
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long fsz = ftell(fp);
    if (fsz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *raw = malloc((size_t)fsz);
    if (!raw) { fclose(fp); return NULL; }
    if (fread(raw, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(raw);
        fclose(fp);
        return NULL;
    }
    fclose(fp);

    if (fsz >= 2 && raw[0] == 0x1fu && raw[1] == 0x8bu) {
#ifdef TASR_HAVE_ZLIB
        z_stream zs;
        memset(&zs, 0, sizeof(zs));
        if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) {
            free(raw);
            return NULL;
        }
        size_t cap = (size_t)fsz * 2u;
        if (cap < 65536u) cap = 65536u;
        uint8_t *out = malloc(cap);
        if (!out) { inflateEnd(&zs); free(raw); return NULL; }
        zs.next_in = raw;
        zs.avail_in = (uInt)fsz;
        size_t total = 0;
        int ret = Z_OK;
        while (ret != Z_STREAM_END) {
            if (total == cap) {
                cap *= 2u;
                uint8_t *tmp = realloc(out, cap);
                if (!tmp) { free(out); inflateEnd(&zs); free(raw); return NULL; }
                out = tmp;
            }
            zs.next_out = out + total;
            zs.avail_out = (uInt)(cap - total);
            ret = inflate(&zs, Z_NO_FLUSH);
            if (ret != Z_OK && ret != Z_STREAM_END) {
                free(out);
                inflateEnd(&zs);
                free(raw);
                return NULL;
            }
            total = cap - zs.avail_out;
        }
        inflateEnd(&zs);
        free(raw);
        *out_len = total;
        return out;
#else
        free(raw);
        return NULL;
#endif
    }
    *out_len = (size_t)fsz;
    return raw;
}

typedef struct {
    const uint8_t *b;
    size_t len;
    size_t pos;
} tzf_cur_t;

static int cur_u8(tzf_cur_t *c, uint8_t *v)
{
    if (c->pos + 1u > c->len) return -1;
    *v = c->b[c->pos++];
    return 0;
}

static int cur_u16(tzf_cur_t *c, uint16_t *v)
{
    if (c->pos + 2u > c->len) return -1;
    *v = (uint16_t)c->b[c->pos] | ((uint16_t)c->b[c->pos + 1u] << 8);
    c->pos += 2u;
    return 0;
}

static int cur_u32(tzf_cur_t *c, uint32_t *v)
{
    if (c->pos + 4u > c->len) return -1;
    *v = (uint32_t)c->b[c->pos]
       | ((uint32_t)c->b[c->pos + 1u] << 8)
       | ((uint32_t)c->b[c->pos + 2u] << 16)
       | ((uint32_t)c->b[c->pos + 3u] << 24);
    c->pos += 4u;
    return 0;
}

static int cur_i32(tzf_cur_t *c, int32_t *v)
{
    uint32_t u = 0;
    if (cur_u32(c, &u) != 0) return -1;
    memcpy(v, &u, sizeof(u));
    return 0;
}

static int cur_align4(tzf_cur_t *c)
{
    size_t pad = (4u - (c->pos & 3u)) & 3u;
    if (c->pos + pad > c->len) return -1;
    c->pos += pad;
    return 0;
}

static char *cur_str(tzf_cur_t *c)
{
    uint16_t n = 0;
    if (cur_u16(c, &n) != 0) return NULL;
    if (c->pos + n > c->len) return NULL;
    char *s = malloc((size_t)n + 1u);
    if (!s) return NULL;
    memcpy(s, c->b + c->pos, n);
    s[n] = '\0';
    c->pos += n;
    return s;
}

int tasr_tzf_open_mem(const uint8_t *data, size_t len, tasr_tzf_t *out)
{
    memset(out, 0, sizeof(*out));
    if (!data || len < 8u) return -1;
    if (memcmp(data, "TZF", 3) != 0 || data[3] < '1' || data[3] > '7') return -1;
    out->buf = (uint8_t *)data;
    out->len = len;
    out->owns_buf = 0;
    out->version = (uint32_t)(data[3] - '0');
    int v2 = out->version >= 2u;
    int v3 = out->version >= 3u;

    tzf_cur_t c = {data, len, 4u};
    uint32_t n_cfg = 0;
    if (cur_u32(&c, &n_cfg) != 0 || n_cfg > 65536u) goto fail;
    out->n_cfg = n_cfg;
    out->cfg = calloc(n_cfg ? n_cfg : 1u, sizeof(tasr_cfg_kv_t));
    if (!out->cfg) goto fail;
    for (uint32_t i = 0; i < n_cfg; i++) {
        out->cfg[i].key = cur_str(&c);
        if (!out->cfg[i].key || cur_i32(&c, &out->cfg[i].val) != 0) goto fail;
    }

    if (v3) {
        uint32_t n_text = 0;
        if (cur_u32(&c, &n_text) != 0 || n_text > 65536u) goto fail;
        out->n_text = n_text;
        out->text = calloc(n_text ? n_text : 1u, sizeof(tasr_text_kv_t));
        if (!out->text) goto fail;
        for (uint32_t i = 0; i < n_text; i++) {
            out->text[i].key = cur_str(&c);
            out->text[i].val = cur_str(&c);
            if (!out->text[i].key || !out->text[i].val) goto fail;
        }
    }

    uint32_t nt = 0;
    if (cur_u32(&c, &nt) != 0 || nt > 65536u) goto fail;
    out->n_tensors = nt;
    out->tensors = calloc(nt ? nt : 1u, sizeof(tasr_tensor_meta_t));
    if (!out->tensors) goto fail;
    for (uint32_t i = 0; i < nt; i++) {
        tasr_tensor_meta_t *tm = &out->tensors[i];
        tm->name = cur_str(&c);
        if (!tm->name) goto fail;
        uint8_t is_int = 0;
        if (v2) {
            if (cur_u8(&c, &is_int) != 0) goto fail;
        }
        tm->is_int = (is_int == 1u) ? 1u : 0u;
        uint8_t nd = 0;
        if (cur_u8(&c, &nd) != 0 || nd > 6u) goto fail;
        tm->ndim = nd;
        uint64_t nelem = 1u;
        for (uint8_t d = 0; d < nd; d++) {
            if (cur_u32(&c, &tm->dims[d]) != 0) goto fail;
            if (tm->dims[d] > 0u && nelem > UINT64_MAX / tm->dims[d]) goto fail;
            nelem *= tm->dims[d];
        }
        if (!tm->is_int) {
            if (cur_align4(&c) != 0) goto fail;
            uint64_t rlen = nelem * 4u;
            if (c.pos + rlen > c.len) goto fail;
            tm->raw_off = c.pos;
            tm->raw_len = rlen;
            c.pos += (size_t)rlen;
        } else {
            uint8_t bits = 0, st = 0;
            uint32_t grp = 0;
            if (cur_u8(&c, &bits) != 0 || cur_u32(&c, &grp) != 0 || cur_u8(&c, &st) != 0) goto fail;
            if (nd == 0u || nelem == 0u || grp == 0u || (bits != 4u && bits != 8u)) goto fail;
            if (cur_align4(&c) != 0) goto fail;
            uint64_t rows = tm->dims[0];
            uint64_t cols = nelem / rows;
            uint64_t row_pad = ((cols + grp - 1u) / grp) * grp;
            uint64_t total = rows * row_pad;
            uint64_t raw_len = (bits == 8u) ? total : ((total + 1u) / 2u);
            if (c.pos + raw_len > c.len) goto fail;
            tm->bits = bits;
            tm->group = grp;
            tm->row_padded = (uint32_t)row_pad;
            tm->scale_f16 = (st == 1u) ? 1u : 0u;
            tm->raw_off = c.pos;
            tm->raw_len = raw_len;
            c.pos += (size_t)raw_len;
            if (cur_align4(&c) != 0) goto fail;
            uint64_t ns = total / grp;
            uint64_t slen = ns * (tm->scale_f16 ? 2u : 4u);
            if (c.pos + slen > c.len) goto fail;
            tm->scale_off = c.pos;
            tm->scale_len = slen;
            c.pos += (size_t)slen;
        }
    }

    uint32_t np = 0;
    if (cur_u32(&c, &np) != 0 || np > 262144u) goto fail;
    out->n_pieces = np;
    out->pieces = calloc(np ? np : 1u, sizeof(char *));
    if (!out->pieces) goto fail;
    for (uint32_t i = 0; i < np; i++) {
        out->pieces[i] = cur_str(&c);
        if (!out->pieces[i]) goto fail;
    }

    uint32_t hcap = 16u;
    while (hcap < nt * 2u + 16u) hcap <<= 1;
    out->ht_slots = malloc(hcap * sizeof(int32_t));
    if (!out->ht_slots) goto fail;
    for (uint32_t i = 0; i < hcap; i++) out->ht_slots[i] = -1;
    out->ht_mask = hcap - 1u;
    for (uint32_t i = 0; i < nt; i++) {
        uint32_t slot = hash_str(out->tensors[i].name) & out->ht_mask;
        while (out->ht_slots[slot] != -1) slot = (slot + 1u) & out->ht_mask;
        out->ht_slots[slot] = (int32_t)i;
    }
    return 0;

fail:
    tasr_tzf_close(out);
    return -1;
}

int tasr_tzf_open(const char *path, tasr_tzf_t *out)
{
    memset(out, 0, sizeof(*out));
    size_t len = 0;
    uint8_t *buf = read_file_maybe_gz(path, &len);
    if (!buf) return -1;
    int rc = tasr_tzf_open_mem(buf, len, out);
    if (rc != 0) {
        free(buf);
        return -1;
    }
    out->owns_buf = 1;
    return 0;
}

void tasr_tzf_close(tasr_tzf_t *tzf)
{
    if (!tzf) return;
    if (tzf->cfg) {
        for (uint32_t i = 0; i < tzf->n_cfg; i++) free(tzf->cfg[i].key);
        free(tzf->cfg);
    }
    if (tzf->text) {
        for (uint32_t i = 0; i < tzf->n_text; i++) {
            free(tzf->text[i].key);
            free(tzf->text[i].val);
        }
        free(tzf->text);
    }
    if (tzf->tensors) {
        for (uint32_t i = 0; i < tzf->n_tensors; i++) free(tzf->tensors[i].name);
        free(tzf->tensors);
    }
    free(tzf->ht_slots);
    if (tzf->pieces) {
        for (uint32_t i = 0; i < tzf->n_pieces; i++) free(tzf->pieces[i]);
        free(tzf->pieces);
    }
    if (tzf->owns_buf) free(tzf->buf);
    memset(tzf, 0, sizeof(*tzf));
}

int tasr_tzf_cfg_i32(const tasr_tzf_t *tzf, const char *key, int32_t *out)
{
    for (uint32_t i = 0; i < tzf->n_cfg; i++) {
        if (strcmp(tzf->cfg[i].key, key) == 0) {
            if (out) *out = tzf->cfg[i].val;
            return 0;
        }
    }
    return -1;
}

const char *tasr_tzf_text(const tasr_tzf_t *tzf, const char *key)
{
    for (uint32_t i = 0; i < tzf->n_text; i++) {
        if (strcmp(tzf->text[i].key, key) == 0) return tzf->text[i].val;
    }
    return NULL;
}

const tasr_tensor_meta_t *tasr_tzf_find(const tasr_tzf_t *tzf, const char *name)
{
    if (!tzf || !tzf->ht_slots) return NULL;
    uint32_t slot = hash_str(name) & tzf->ht_mask;
    while (tzf->ht_slots[slot] != -1) {
        int32_t idx = tzf->ht_slots[slot];
        if (strcmp(tzf->tensors[idx].name, name) == 0) return &tzf->tensors[idx];
        slot = (slot + 1u) & tzf->ht_mask;
    }
    return NULL;
}

static inline float read_scale(const uint8_t *sbase, uint8_t f16, size_t idx)
{
    if (f16) {
        uint16_t h;
        memcpy(&h, sbase + idx * 2u, 2u);
        return tasr_f16_to_f32(h);
    }
    float f;
    memcpy(&f, sbase + idx * 4u, 4u);
    return f;
}

static inline int8_t read_code(const uint8_t *rbase, uint8_t bits, size_t idx)
{
    if (bits == 8u) return (int8_t)rbase[idx];
    uint8_t b = rbase[idx >> 1];
    int v = (idx & 1u) ? (int)(b >> 4) : (int)(b & 0xfu);
    return (int8_t)(v - 8);
}

int tasr_tzf_read_f32(const tasr_tzf_t *tzf, const char *name, float *dst, size_t expected_n)
{
    const tasr_tensor_meta_t *t = tasr_tzf_find(tzf, name);
    if (!t) return -1;
    size_t nelem = 1u;
    for (uint8_t d = 0; d < t->ndim; d++) nelem *= t->dims[d];
    if (expected_n != 0u && nelem != expected_n) return -1;
    if (!t->is_int) {
        memcpy(dst, tzf->buf + t->raw_off, nelem * sizeof(float));
        return 0;
    }
    size_t rows = t->dims[0];
    size_t cols = nelem / rows;
    size_t rp = t->row_padded;
    size_t grp = t->group;
    size_t ng = rp / grp;
    const uint8_t *rbase = tzf->buf + t->raw_off;
    const uint8_t *sbase = tzf->buf + t->scale_off;
    for (size_t r = 0; r < rows; r++) {
        for (size_t c = 0; c < cols; c++) {
            float s = read_scale(sbase, t->scale_f16, r * ng + c / grp);
            dst[r * cols + c] = (float)read_code(rbase, t->bits, r * rp + c) * s;
        }
    }
    return 0;
}

static uint32_t utf8_next(const char *s, size_t *pos)
{
    const uint8_t *u = (const uint8_t *)s;
    size_t p = *pos;
    if (u[p] == 0u) return 0u;
    uint8_t c0 = u[p];
    if (c0 < 0x80u) { *pos = p + 1u; return c0; }
    if ((c0 & 0xe0u) == 0xc0u && u[p + 1u]) {
        *pos = p + 2u;
        return ((uint32_t)(c0 & 0x1fu) << 6) | (uint32_t)(u[p + 1u] & 0x3fu);
    }
    if ((c0 & 0xf0u) == 0xe0u && u[p + 1u] && u[p + 2u]) {
        *pos = p + 3u;
        return ((uint32_t)(c0 & 0x0fu) << 12)
             | ((uint32_t)(u[p + 1u] & 0x3fu) << 6)
             | (uint32_t)(u[p + 2u] & 0x3fu);
    }
    if ((c0 & 0xf8u) == 0xf0u && u[p + 1u] && u[p + 2u] && u[p + 3u]) {
        *pos = p + 4u;
        return ((uint32_t)(c0 & 0x07u) << 18)
             | ((uint32_t)(u[p + 1u] & 0x3fu) << 12)
             | ((uint32_t)(u[p + 2u] & 0x3fu) << 6)
             | (uint32_t)(u[p + 3u] & 0x3fu);
    }
    *pos = p + 1u;
    return c0;
}

static size_t utf8_encode(uint32_t cp, char out[4])
{
    if (cp < 0x80u) { out[0] = (char)cp; return 1u; }
    if (cp < 0x800u) {
        out[0] = (char)(0xc0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        out[0] = (char)(0xe0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3fu));
        out[2] = (char)(0x80u | (cp & 0x3fu));
        return 3u;
    }
    out[0] = (char)(0xf0u | (cp >> 18));
    out[1] = (char)(0x80u | ((cp >> 12) & 0x3fu));
    out[2] = (char)(0x80u | ((cp >> 6) & 0x3fu));
    out[3] = (char)(0x80u | (cp & 0x3fu));
    return 4u;
}

static int cfg_range(const tasr_tzf_t *tzf, const char *key, uint32_t lo, uint32_t hi, uint32_t *out)
{
    int32_t v = 0;
    if (tasr_tzf_cfg_i32(tzf, key, &v) != 0) return -1;
    if (v < 0 || (uint32_t)v < lo || (uint32_t)v > hi) return -1;
    *out = (uint32_t)v;
    return 0;
}

void tasr_config_free(tasr_config_t *cfg)
{
    if (!cfg) return;
    for (uint32_t i = 0; i < cfg->n_langs && i < TASR_MAX_LANGS; i++) {
        free(cfg->langs[i].own);
        free(cfg->langs[i].ends);
        free(cfg->langs[i].trim);
    }
    memset(cfg, 0, sizeof(*cfg));
}

int tasr_tzf_parse_config(const tasr_tzf_t *tzf, tasr_config_t *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    if (cfg_range(tzf, "left_context", 0u, 1024u, &cfg->left_context) != 0) return -1;
    if (cfg_range(tzf, "chunk", 1u, 512u, &cfg->chunk) != 0) return -1;
    if (cfg_range(tzf, "context", 1u, 16u, &cfg->context) != 0) return -1;
    if (cfg_range(tzf, "n_stacks", 1u, TASR_MAX_STACKS, &cfg->n_stacks) != 0) return -1;
    if (cfg_range(tzf, "n_langs", 1u, TASR_MAX_LANGS, &cfg->n_langs) != 0) return -1;
    if (cfg_range(tzf, "shared", 0u, 65536u, &cfg->shared) != 0) return -1;
    if (cfg_range(tzf, "lang_size", 0u, 65536u, &cfg->lang_size) != 0) return -1;

    int32_t arch_i = 0;
    const char *arch_s = tasr_tzf_text(tzf, "arch");
    if ((arch_s && strcmp(arch_s, "zapformer") == 0) ||
        (tasr_tzf_cfg_i32(tzf, "arch", &arch_i) == 0 && arch_i == 1)) {
        cfg->arch = TASR_ARCH_ZAPFORMER;
    } else {
        cfg->arch = TASR_ARCH_ZIPFORMER2;
    }

    int32_t c2k = 0;
    if (tasr_tzf_cfg_i32(tzf, "dec_conv2_k", &c2k) == 0) {
        if (c2k < 0 || c2k > 16) return -1;
        cfg->dec_conv2_k = (uint32_t)c2k;
    }
    int32_t fba = 1;
    if (tasr_tzf_cfg_i32(tzf, "first_block_all", &fba) == 0) {
        cfg->first_block_all = (fba != 0) ? 1u : 0u;
    } else {
        cfg->first_block_all = 1u;
    }

    cfg->ds_max = 1u;
    for (uint32_t s = 0; s < cfg->n_stacks; s++) {
        char k[64];
        snprintf(k, sizeof(k), "encoder_dim.%u", s);
        if (cfg_range(tzf, k, 4u, 4096u, &cfg->encoder_dim[s]) != 0) return -1;
        snprintf(k, sizeof(k), "num_encoder_layers.%u", s);
        if (cfg_range(tzf, k, 1u, TASR_MAX_LAYERS, &cfg->num_layers[s]) != 0) return -1;
        snprintf(k, sizeof(k), "downsampling_factor.%u", s);
        if (cfg_range(tzf, k, 1u, 64u, &cfg->ds_factor[s]) != 0) return -1;
        snprintf(k, sizeof(k), "num_heads.%u", s);
        if (cfg_range(tzf, k, 1u, 64u, &cfg->num_heads[s]) != 0) return -1;
        snprintf(k, sizeof(k), "query_head_dim.%u", s);
        if (cfg_range(tzf, k, 1u, 1024u, &cfg->qd[s]) != 0) return -1;
        snprintf(k, sizeof(k), "pos_head_dim.%u", s);
        if (cfg_range(tzf, k, 1u, 1024u, &cfg->pd[s]) != 0) return -1;
        snprintf(k, sizeof(k), "value_head_dim.%u", s);
        if (tasr_tzf_cfg_i32(tzf, k, NULL) == 0) {
            if (cfg_range(tzf, k, 1u, 1024u, &cfg->vd[s]) != 0) return -1;
        }
        snprintf(k, sizeof(k), "cnn_module_kernel.%u", s);
        uint32_t kmin = (cfg->arch == TASR_ARCH_ZAPFORMER) ? 0u : 1u;
        if (cfg_range(tzf, k, kmin, 255u, &cfg->cnn_kernel[s]) != 0) return -1;
        if (cfg->ds_factor[s] > cfg->ds_max) cfg->ds_max = cfg->ds_factor[s];
    }

    cfg->d0 = cfg->encoder_dim[0];
    if (cfg->arch == TASR_ARCH_ZAPFORMER) {
        int32_t ods = 2;
        if (tasr_tzf_cfg_i32(tzf, "output_downsampling_factor", &ods) == 0) {
            if (ods < 1 || ods > 16) return -1;
            cfg->out_ds = (uint32_t)ods;
        } else {
            cfg->out_ds = 2u;
        }
        if (cfg->ds_max % cfg->out_ds != 0u) return -1;
        cfg->enc_dim = cfg->d0 * cfg->out_ds;
    } else {
        if (cfg_range(tzf, "pos_dim", 2u, 1024u, &cfg->pos_dim) != 0) return -1;
        cfg->out_ds = 2u;
        uint32_t md = cfg->d0;
        for (uint32_t s = 0; s < cfg->n_stacks; s++) {
            if (cfg->encoder_dim[s] > md) md = cfg->encoder_dim[s];
        }
        cfg->enc_dim = md;
    }

    const tasr_tensor_meta_t *t_emb = tasr_tzf_find(tzf, "decoder.embedding.weight");
    const tasr_tensor_meta_t *t_jenc = tasr_tzf_find(tzf, "joiner.encoder_proj.weight");
    const tasr_tensor_meta_t *t_jout = tasr_tzf_find(tzf, "joiner.output_linear.weight");
    if (!t_emb || !t_jenc || !t_jout || t_emb->ndim < 2u) return -1;
    cfg->dec_dim = t_emb->dims[1];
    cfg->joiner_dim = t_jenc->dims[0];
    cfg->vocab = t_jout->dims[0];
    if (cfg->dec_dim == 0u || (cfg->dec_dim % 4u) != 0u || cfg->vocab == 0u) return -1;

    const tasr_tensor_meta_t *t_dur = tasr_tzf_find(tzf, "joiner.duration_linear.weight");
    if (t_dur) {
        cfg->has_tdt = 1;
        cfg->n_dur = t_dur->dims[0];
        if (cfg->n_dur < 2u) return -1;
    }
    const tasr_tensor_meta_t *t_lstm = tasr_tzf_find(tzf, "decoder.lstm.bias_hh_l0");
    if (t_lstm) {
        cfg->has_lstm = 1;
        cfg->lstm_hidden = t_lstm->dims[0] / 4u;
    }
    cfg->has_eou = tasr_tzf_find(tzf, "eou_head.e.0.weight") != NULL ? 1 : 0;
    cfg->has_lang_dec = tasr_tzf_find(tzf, "lang_dec.weight") != NULL ? 1 : 0;

    static const char *const legacy_v2[9] = {"en", "ru", "uk", "es", "it", "pt", "uz", "fa", "km"};
    for (uint32_t k = 0; k < cfg->n_langs; k++) {
        tasr_lang_t *lg = &cfg->langs[k];
        lg->full_stop = '.';
        lg->units = TASR_UNITS_WORD;
        char key[64];
        snprintf(key, sizeof(key), "lang.%u", k);
        const char *code = tasr_tzf_text(tzf, key);
        if (code && code[0]) {
            snprintf(lg->code, sizeof(lg->code), "%s", code);
            snprintf(key, sizeof(key), "lang.%u.full_stop", k);
            const char *fs = tasr_tzf_text(tzf, key);
            if (fs && fs[0]) { size_t p = 0; lg->full_stop = utf8_next(fs, &p); }
            snprintf(key, sizeof(key), "lang.%u.quotes", k);
            const char *qs = tasr_tzf_text(tzf, key);
            if (qs && qs[0]) {
                size_t p = 0;
                uint32_t q0 = utf8_next(qs, &p);
                uint32_t q1 = utf8_next(qs, &p);
                if (q0 && q1) { lg->quote_open = q0; lg->quote_close = q1; lg->has_quotes = 1; }
            }
            snprintf(key, sizeof(key), "lang.%u.own", k);
            const char *own = tasr_tzf_text(tzf, key);
            if (own) lg->own = tasr_strdup(own);
            snprintf(key, sizeof(key), "lang.%u.ends", k);
            const char *ends = tasr_tzf_text(tzf, key);
            if (ends) lg->ends = tasr_strdup(ends);
            snprintf(key, sizeof(key), "lang.%u.trim", k);
            const char *trim = tasr_tzf_text(tzf, key);
            if (trim) lg->trim = tasr_strdup(trim);
            snprintf(key, sizeof(key), "lang.%u.syllables", k);
            int32_t syl = 0;
            if (tasr_tzf_cfg_i32(tzf, key, &syl) == 0 && syl != 0) lg->units = TASR_UNITS_KHMER;
            snprintf(key, sizeof(key), "lang.%u.units", k);
            const char *un = tasr_tzf_text(tzf, key);
            if (un) {
                if (strcmp(un, "char") == 0) lg->units = TASR_UNITS_CHAR;
                else if (strcmp(un, "khmer") == 0) lg->units = TASR_UNITS_KHMER;
                else if (strcmp(un, "word") == 0) lg->units = TASR_UNITS_WORD;
                else return -1;
            }
        } else {
            int32_t idx = -1;
            if (tasr_tzf_cfg_i32(tzf, key, &idx) == 0 && idx >= 0 && idx < 9) {
                snprintf(lg->code, sizeof(lg->code), "%s", legacy_v2[idx]);
            } else if (cfg->n_langs == 3u) {
                static const char *const l3[3] = {"en", "ru", "uk"};
                snprintf(lg->code, sizeof(lg->code), "%s", l3[k]);
            } else if (cfg->n_langs == 4u) {
                static const char *const l4[4] = {"en", "es", "it", "pt"};
                snprintf(lg->code, sizeof(lg->code), "%s", l4[k]);
            } else {
                return -1;
            }
            if (strcmp(lg->code, "uk") == 0) lg->own = tasr_strdup("\xd2\x91\xd2\x90");
            if (strcmp(lg->code, "km") == 0) {
                lg->full_stop = 0x17d4u;
                lg->quote_open = 0x201cu;
                lg->quote_close = 0x201du;
                lg->has_quotes = 1;
                lg->units = TASR_UNITS_KHMER;
            }
        }
    }

    cfg->vad_on = 0.5f;
    cfg->vad_off = 0.35f;
    const char *von = tasr_tzf_text(tzf, "vad_on");
    const char *voff = tasr_tzf_text(tzf, "vad_off");
    if (von) {
        char *endp = NULL;
        float v = strtof(von, &endp);
        if (!endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 1.0f) return -1;
        cfg->vad_on = v;
        cfg->vad_off = v * 0.7f;
    }
    if (voff) {
        char *endp = NULL;
        float v = strtof(voff, &endp);
        if (!endp || *endp != '\0' || !isfinite(v) || v < 0.0f || v > 1.0f) return -1;
        cfg->vad_off = v;
    }
    if (cfg->vad_off > cfg->vad_on) return -1;
    return 0;
}

static int lang_eq_ci(const char *a, size_t alen, const char *b, size_t blen)
{
    if (alen != blen) return 0;
    for (size_t i = 0; i < alen; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if ((ca == '-' || ca == '_') && (cb == '-' || cb == '_')) continue;
        if (tolower(ca) != tolower(cb)) return 0;
    }
    return 1;
}

int tasr_find_lang(const tasr_config_t *cfg, const char *lang)
{
    if (!cfg || !lang) return -1;
    while (*lang && isspace((unsigned char)*lang)) lang++;
    size_t len = strlen(lang);
    while (len > 0u && isspace((unsigned char)lang[len - 1u])) len--;
    if (len == 0u) return -1;
    for (size_t i = 0; i < len; i++) {
        if (lang[i] == ',' || lang[i] == ';' || lang[i] == ' ' || lang[i] == '|' || lang[i] == '+') return -1;
    }
    for (uint32_t k = 0; k < cfg->n_langs; k++) {
        if (lang_eq_ci(cfg->langs[k].code, strlen(cfg->langs[k].code), lang, len)) return (int)k;
    }
    for (uint32_t k = 0; k < cfg->n_langs; k++) {
        const char *c = cfg->langs[k].code;
        size_t p = 0;
        while (c[p] && c[p] != '-' && c[p] != '_') p++;
        if (lang_eq_ci(c, p, lang, len)) return (int)k;
    }
    return -1;
}

static double mel_scale_d(double f)
{
    return 1127.0 * log(1.0 + f / 700.0);
}

void tasr_fbank_init(tasr_fbank_t *fb)
{
    memset(fb, 0, sizeof(*fb));
    for (uint32_t i = 0; i < TASR_FBANK_WIN; i++) {
        double a = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i / (double)(TASR_FBANK_WIN - 1u));
        fb->window[i] = (float)pow(a, 0.85);
    }
    for (uint32_t k = 0; k < TASR_FBANK_FFT / 2u; k++) {
        double a = -2.0 * M_PI * (double)k / (double)TASR_FBANK_FFT;
        fb->tw_re[k] = (float)cos(a);
        fb->tw_im[k] = (float)sin(a);
    }
    double lo = mel_scale_d(20.0);
    double hi = mel_scale_d(7600.0);
    double delta = (hi - lo) / (double)(TASR_FBANK_BINS + 1u);
    uint32_t total = 0;
    for (uint32_t b = 0; b < TASR_FBANK_BINS; b++) {
        double l = lo + (double)b * delta;
        double r = lo + (double)(b + 2u) * delta;
        for (uint32_t i = 0; i < TASR_FBANK_FFT / 2u; i++) {
            double m = mel_scale_d((double)i * 16000.0 / (double)TASR_FBANK_FFT);
            if (m > l && m < r) total++;
        }
    }
    fb->mel_w = malloc(total * sizeof(float));
    fb->mel_w_total = total;
    uint32_t pos = 0;
    for (uint32_t b = 0; b < TASR_FBANK_BINS; b++) {
        double l = lo + (double)b * delta;
        double c = lo + (double)(b + 1u) * delta;
        double r = lo + (double)(b + 2u) * delta;
        uint32_t first = UINT32_MAX;
        uint32_t cnt = 0;
        fb->mel_off[b] = pos;
        for (uint32_t i = 0; i < TASR_FBANK_FFT / 2u; i++) {
            double m = mel_scale_d((double)i * 16000.0 / (double)TASR_FBANK_FFT);
            if (m > l && m < r) {
                if (first == UINT32_MAX) first = i;
                double wv = (m <= c) ? ((m - l) / (c - l)) : ((r - m) / (r - c));
                fb->mel_w[pos++] = (float)wv;
                cnt++;
            }
        }
        fb->mel_first[b] = (first == UINT32_MAX) ? 0u : first;
        fb->mel_len[b] = cnt;
    }
}

void tasr_fbank_free(tasr_fbank_t *fb)
{
    if (!fb) return;
    free(fb->mel_w);
    memset(fb, 0, sizeof(*fb));
}

size_t tasr_fbank_num_frames(size_t n_samples)
{
    return (n_samples + TASR_FBANK_SHIFT / 2u) / TASR_FBANK_SHIFT;
}

size_t tasr_fbank_num_ready(size_t n_samples)
{
    if (n_samples < 280u) return 0u;
    return (n_samples - 280u) / TASR_FBANK_SHIFT + 1u;
}

static void fbank_fft256(const tasr_fbank_t *fb, float re[256], float im[256])
{
    uint32_t j = 0;
    for (uint32_t i = 1u; i < 256u; i++) {
        uint32_t bit = 128u;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j |= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= 256u; len <<= 1) {
        uint32_t step = TASR_FBANK_FFT / len;
        uint32_t half = len >> 1;
        for (uint32_t s = 0; s < 256u; s += len) {
            for (uint32_t k = 0; k < half; k++) {
                float c = fb->tw_re[k * step];
                float d = fb->tw_im[k * step];
                uint32_t a = s + k;
                uint32_t b = a + half;
                float xr = re[b] * c - im[b] * d;
                float xi = re[b] * d + im[b] * c;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
    }
}

void tasr_fbank_frame(const tasr_fbank_t *fb, const float *pcm, size_t off, size_t len,
                      size_t frame_idx, float *out80)
{
    int64_t n = (int64_t)(off + len);
    int64_t start = (int64_t)(frame_idx * TASR_FBANK_SHIFT) + (int64_t)(TASR_FBANK_SHIFT / 2u) - (int64_t)(TASR_FBANK_WIN / 2u);
    float w[TASR_FBANK_WIN];
    if (start >= (int64_t)off && (size_t)start + TASR_FBANK_WIN <= off + len) {
        memcpy(w, pcm + ((size_t)start - off), sizeof(w));
    } else {
        for (uint32_t j = 0; j < TASR_FBANK_WIN; j++) {
            int64_t s = start + (int64_t)j;
            while (s < 0 || s >= n) {
                s = (s < 0) ? (-s - 1) : (2 * n - 1 - s);
            }
            w[j] = pcm[(size_t)s - off];
        }
    }
    float mean = 0.0f;
    for (uint32_t j = 0; j < TASR_FBANK_WIN; j++) mean += w[j];
    mean /= (float)TASR_FBANK_WIN;
    for (uint32_t j = 0; j < TASR_FBANK_WIN; j++) w[j] -= mean;
    for (uint32_t j = TASR_FBANK_WIN - 1u; j >= 1u; j--) w[j] -= 0.97f * w[j - 1u];
    w[0] -= 0.97f * w[0];

    float re[256], im[256];
    memset(re, 0, sizeof(re));
    memset(im, 0, sizeof(im));
    for (uint32_t k = 0; k < TASR_FBANK_WIN / 2u; k++) {
        re[k] = w[2u * k] * fb->window[2u * k];
        im[k] = w[2u * k + 1u] * fb->window[2u * k + 1u];
    }
    fbank_fft256(fb, re, im);

    float pw[256];
    float x0 = re[0] + im[0];
    pw[0] = x0 * x0;
    for (uint32_t k = 1u; k < 128u; k++) {
        uint32_t nk = 256u - k;
        float zr = re[k], zi = im[k];
        float znr = re[nk], zni = im[nk];
        float er = 0.5f * (zr + znr), ei = 0.5f * (zi - zni);
        float or_v = 0.5f * (zi + zni), oi_v = 0.5f * (znr - zr);
        float c = fb->tw_re[k], s = fb->tw_im[k];
        float tr = or_v * c - oi_v * s;
        float ti = or_v * s + oi_v * c;
        float ar = er + tr, ai = ei + ti;
        float br = er - tr, bi = ti - ei;
        pw[k] = ar * ar + ai * ai;
        pw[nk] = br * br + bi * bi;
    }
    pw[128] = re[128] * re[128] + im[128] * im[128];

    for (uint32_t b = 0; b < TASR_FBANK_BINS; b++) {
        uint32_t f0 = fb->mel_first[b];
        uint32_t ml = fb->mel_len[b];
        const float *mw = fb->mel_w + fb->mel_off[b];
        float e = 0.0f;
        for (uint32_t i = 0; i < ml; i++) e += mw[i] * pw[f0 + i];
        if (e < 1.1920929e-7f) e = 1.1920929e-7f;
        out80[b] = logf(e);
    }
}

void tasr_fbank_compute(const tasr_fbank_t *fb, const float *pcm, size_t n_samples,
                        size_t lo, size_t hi, float *out)
{
    for (size_t i = lo; i < hi; i++) {
        tasr_fbank_frame(fb, pcm, 0u, n_samples, i, out + (i - lo) * TASR_FBANK_BINS);
    }
}

typedef struct {
    char *name;
    float *vals;
    size_t n;
} onnx_tensor_t;

typedef struct {
    onnx_tensor_t *items;
    size_t n;
    size_t cap;
} onnx_bag_t;

static int pb_varint(const uint8_t *b, size_t len, size_t *p, uint64_t *out)
{
    uint64_t v = 0;
    for (uint32_t sh = 0; sh < 64u; sh += 7u) {
        if (*p >= len) return -1;
        uint8_t c = b[(*p)++];
        v |= (uint64_t)(c & 0x7fu) << sh;
        if ((c & 0x80u) == 0u) { *out = v; return 0; }
    }
    return -1;
}

static int pb_skip_or_read(const uint8_t *b, size_t len, size_t *p, uint32_t *fnum,
                           uint32_t *wtype, uint64_t *v_var, const uint8_t **v_bytes,
                           size_t *v_blen, uint32_t *v_f32)
{
    if (*p >= len) return 0;
    uint64_t key = 0;
    if (pb_varint(b, len, p, &key) != 0) return -1;
    *fnum = (uint32_t)(key >> 3);
    *wtype = (uint32_t)(key & 7u);
    *v_var = 0;
    *v_bytes = NULL;
    *v_blen = 0;
    *v_f32 = 0;
    if (*wtype == 0u) {
        if (pb_varint(b, len, p, v_var) != 0) return -1;
    } else if (*wtype == 1u) {
        if (*p + 8u > len) return -1;
        *p += 8u;
    } else if (*wtype == 2u) {
        uint64_t n = 0;
        if (pb_varint(b, len, p, &n) != 0 || *p + n > len) return -1;
        *v_bytes = b + *p;
        *v_blen = (size_t)n;
        *p += (size_t)n;
    } else if (*wtype == 5u) {
        if (*p + 4u > len) return -1;
        memcpy(v_f32, b + *p, 4u);
        *p += 4u;
    } else {
        return -1;
    }
    return 1;
}

static void bag_push(onnx_bag_t *bag, char *name, float *vals, size_t n)
{
    if (!name) { free(vals); return; }
    if (bag->n == bag->cap) {
        size_t ncap = bag->cap ? bag->cap * 2u : 64u;
        onnx_tensor_t *ni = realloc(bag->items, ncap * sizeof(onnx_tensor_t));
        if (!ni) { free(name); free(vals); return; }
        bag->items = ni;
        bag->cap = ncap;
    }
    bag->items[bag->n].name = name;
    bag->items[bag->n].vals = vals;
    bag->items[bag->n].n = n;
    bag->n++;
}

static int onnx_parse_tensor(const uint8_t *b, size_t len, char **out_name, float **out_vals, size_t *out_n)
{
    *out_name = NULL;
    *out_vals = NULL;
    *out_n = 0;
    int64_t ty = 0;
    size_t nelem = 1u;
    int has_dims = 0;
    const uint8_t *raw = NULL;
    size_t raw_len = 0;
    float *f_arr = NULL;
    size_t f_n = 0, f_cap = 0;
    size_t p = 0;
    uint32_t fn, wt, vf32;
    uint64_t vv;
    const uint8_t *vb;
    size_t vbl;
    int st;
    while ((st = pb_skip_or_read(b, len, &p, &fn, &wt, &vv, &vb, &vbl, &vf32)) > 0) {
        if (fn == 1u) {
            has_dims = 1;
            if (wt == 0u) {
                nelem *= (size_t)vv;
            } else if (wt == 2u) {
                size_t q = 0;
                uint64_t d = 0;
                while (q < vbl && pb_varint(vb, vbl, &q, &d) == 0) nelem *= (size_t)d;
            }
        } else if (fn == 2u && wt == 0u) {
            ty = (int64_t)vv;
        } else if (fn == 4u) {
            if (wt == 5u) {
                if (f_n == f_cap) {
                    f_cap = f_cap ? f_cap * 2u : 16u;
                    f_arr = realloc(f_arr, f_cap * sizeof(float));
                }
                float fv;
                memcpy(&fv, &vf32, 4u);
                f_arr[f_n++] = fv;
            } else if (wt == 2u) {
                size_t cnt = vbl / 4u;
                f_arr = realloc(f_arr, (f_n + cnt) * sizeof(float));
                memcpy(f_arr + f_n, vb, cnt * 4u);
                f_n += cnt;
                f_cap = f_n;
            }
        } else if (fn == 8u && wt == 2u) {
            free(*out_name);
            *out_name = malloc(vbl + 1u);
            if (*out_name) { memcpy(*out_name, vb, vbl); (*out_name)[vbl] = '\0'; }
        } else if (fn == 9u && wt == 2u) {
            raw = vb;
            raw_len = vbl;
        }
    }
    if (st < 0) { free(f_arr); free(*out_name); *out_name = NULL; return -1; }
    if (ty == 1) {
        if (raw && raw_len > 0u) {
            size_t cnt = raw_len / 4u;
            float *v = malloc(cnt * sizeof(float));
            if (v) memcpy(v, raw, cnt * sizeof(float));
            free(f_arr);
            *out_vals = v;
            *out_n = cnt;
            return 0;
        }
        *out_vals = f_arr;
        *out_n = f_n;
        return 0;
    }
    (void)has_dims;
    (void)nelem;
    free(f_arr);
    return 0;
}

static int onnx_parse_graph(const uint8_t *b, size_t len, onnx_bag_t *bag, int depth);

static int onnx_parse_node(const uint8_t *b, size_t len, onnx_bag_t *bag, int depth)
{
    char *op = NULL;
    char *out_name = NULL;
    float *c_vals = NULL;
    size_t c_n = 0;
    size_t p = 0;
    uint32_t fn, wt, vf32;
    uint64_t vv;
    const uint8_t *vb;
    size_t vbl;
    int st;
    while ((st = pb_skip_or_read(b, len, &p, &fn, &wt, &vv, &vb, &vbl, &vf32)) > 0) {
        if (fn == 2u && wt == 2u && !out_name) {
            out_name = malloc(vbl + 1u);
            if (out_name) { memcpy(out_name, vb, vbl); out_name[vbl] = '\0'; }
        } else if (fn == 4u && wt == 2u) {
            free(op);
            op = malloc(vbl + 1u);
            if (op) { memcpy(op, vb, vbl); op[vbl] = '\0'; }
        } else if (fn == 5u && wt == 2u) {
            size_t ap = 0;
            uint32_t afn, awt, af32;
            uint64_t avv;
            const uint8_t *avb;
            size_t avbl;
            while (pb_skip_or_read(vb, vbl, &ap, &afn, &awt, &avv, &avb, &avbl, &af32) > 0) {
                if (afn == 5u && awt == 2u) {
                    char *tn = NULL;
                    free(c_vals);
                    c_vals = NULL;
                    c_n = 0;
                    onnx_parse_tensor(avb, avbl, &tn, &c_vals, &c_n);
                    free(tn);
                } else if (afn == 6u && awt == 2u) {
                    onnx_parse_graph(avb, avbl, bag, depth + 1);
                }
            }
        }
    }
    if (op && strcmp(op, "Constant") == 0 && out_name && c_vals) {
        bag_push(bag, out_name, c_vals, c_n);
        out_name = NULL;
        c_vals = NULL;
    }
    free(op);
    free(out_name);
    free(c_vals);
    return st < 0 ? -1 : 0;
}

static int onnx_parse_graph(const uint8_t *b, size_t len, onnx_bag_t *bag, int depth)
{
    if (depth > 8) return -1;
    size_t p = 0;
    uint32_t fn, wt, vf32;
    uint64_t vv;
    const uint8_t *vb;
    size_t vbl;
    int st;
    while ((st = pb_skip_or_read(b, len, &p, &fn, &wt, &vv, &vb, &vbl, &vf32)) > 0) {
        if (fn == 1u && wt == 2u) {
            if (onnx_parse_node(vb, vbl, bag, depth) != 0) return -1;
        } else if (fn == 5u && wt == 2u) {
            char *tn = NULL;
            float *tv = NULL;
            size_t tcnt = 0;
            if (onnx_parse_tensor(vb, vbl, &tn, &tv, &tcnt) != 0) return -1;
            if (tn && tv) bag_push(bag, tn, tv, tcnt);
            else { free(tn); free(tv); }
        }
    }
    return st < 0 ? -1 : 0;
}

static float *bag_take(const onnx_bag_t *bag, const char *pfx, const char *name, size_t expected_n)
{
    char full[256];
    snprintf(full, sizeof(full), "%s%s", pfx, name);
    for (size_t i = 0; i < bag->n; i++) {
        if (strcmp(bag->items[i].name, full) == 0 && bag->items[i].n == expected_n) {
            float *dst = malloc(expected_n * sizeof(float));
            if (dst) memcpy(dst, bag->items[i].vals, expected_n * sizeof(float));
            return dst;
        }
    }
    return NULL;
}

int tasr_vad_load_onnx(const uint8_t *data, size_t len, tasr_vad_t *vad)
{
    memset(vad, 0, sizeof(*vad));
    onnx_bag_t bag;
    memset(&bag, 0, sizeof(bag));
    size_t p = 0;
    uint32_t fn, wt, vf32;
    uint64_t vv;
    const uint8_t *vb;
    size_t vbl;
    int found = 0;
    while (pb_skip_or_read(data, len, &p, &fn, &wt, &vv, &vb, &vbl, &vf32) > 0) {
        if (fn == 7u && wt == 2u) {
            if (onnx_parse_graph(vb, vbl, &bag, 0) != 0) goto fail;
            found = 1;
        }
    }
    if (!found) goto fail;

    const char *pfx = "16k/";
    float *test_b = bag_take(&bag, pfx, "stft.forward_basis_buffer", 258u * 256u);
    if (!test_b) {
        pfx = "If_0_then_branch__Inline_0__";
        test_b = bag_take(&bag, pfx, "stft.forward_basis_buffer", 258u * 256u);
    }
    if (!test_b) goto fail;
    vad->basis = test_b;

    static const uint32_t cins[4] = {129u, 128u, 64u, 64u};
    static const uint32_t couts[4] = {128u, 64u, 64u, 128u};
    static const uint32_t strides[4] = {1u, 2u, 2u, 1u};
    for (int i = 0; i < 4; i++) {
        char wn[64], bn[64];
        snprintf(wn, sizeof(wn), "encoder.%d.reparam_conv.weight", i);
        snprintf(bn, sizeof(bn), "encoder.%d.reparam_conv.bias", i);
        vad->convs[i].cin = cins[i];
        vad->convs[i].cout = couts[i];
        vad->convs[i].stride = strides[i];
        vad->convs[i].w = bag_take(&bag, pfx, wn, (size_t)couts[i] * cins[i] * 3u);
        vad->convs[i].b = bag_take(&bag, pfx, bn, couts[i]);
        if (!vad->convs[i].w || !vad->convs[i].b) goto fail;
    }

    float *bi = bag_take(&bag, pfx, "decoder.rnn.bias_ih", 4u * TASR_VAD_H);
    float *bh = bag_take(&bag, pfx, "decoder.rnn.bias_hh", 4u * TASR_VAD_H);
    vad->w_ih = bag_take(&bag, pfx, "decoder.rnn.weight_ih", 4u * TASR_VAD_H * TASR_VAD_H);
    vad->w_hh = bag_take(&bag, pfx, "decoder.rnn.weight_hh", 4u * TASR_VAD_H * TASR_VAD_H);
    vad->out_w = bag_take(&bag, pfx, "decoder.decoder.2.weight", TASR_VAD_H);
    float *ob = bag_take(&bag, pfx, "decoder.decoder.2.bias", 1u);
    if (!bi || !bh || !vad->w_ih || !vad->w_hh || !vad->out_w || !ob) {
        free(bi); free(bh); free(ob);
        goto fail;
    }
    vad->b = malloc(4u * TASR_VAD_H * sizeof(float));
    for (uint32_t i = 0; i < 4u * TASR_VAD_H; i++) vad->b[i] = bi[i] + bh[i];
    vad->out_b = ob[0];
    free(bi); free(bh); free(ob);

    for (size_t i = 0; i < bag.n; i++) { free(bag.items[i].name); free(bag.items[i].vals); }
    free(bag.items);
    return 0;

fail:
    for (size_t i = 0; i < bag.n; i++) { free(bag.items[i].name); free(bag.items[i].vals); }
    free(bag.items);
    tasr_vad_free(vad);
    return -1;
}

int tasr_vad_load_file(const char *path, tasr_vad_t *vad)
{
    size_t len = 0;
    uint8_t *buf = read_file_maybe_gz(path, &len);
    if (!buf) return -1;
    int rc = tasr_vad_load_onnx(buf, len, vad);
    free(buf);
    return rc;
}

void tasr_vad_free(tasr_vad_t *vad)
{
    if (!vad) return;
    free(vad->basis);
    for (int i = 0; i < 4; i++) { free(vad->convs[i].w); free(vad->convs[i].b); }
    free(vad->w_ih);
    free(vad->w_hh);
    free(vad->b);
    free(vad->out_w);
    memset(vad, 0, sizeof(*vad));
}

void tasr_vad_state_init(tasr_vad_state_t *st)
{
    memset(st, 0, sizeof(*st));
}

static void matmul_f32_nt(const float *A, uint32_t M, const float *W, uint32_t N, uint32_t K,
                          const float *bias, float *C)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    if (M <= 8u || N <= 16u || (uint64_t)M * N * K < 32768u) {
        uint32_t n = 0;
        for (; n + 4u <= N; n += 4u) {
            const float *w0 = W + (size_t)(n + 0u) * K;
            const float *w1 = W + (size_t)(n + 1u) * K;
            const float *w2 = W + (size_t)(n + 2u) * K;
            const float *w3 = W + (size_t)(n + 3u) * K;
            float b0 = bias ? bias[n + 0u] : 0.0f;
            float b1 = bias ? bias[n + 1u] : 0.0f;
            float b2 = bias ? bias[n + 2u] : 0.0f;
            float b3 = bias ? bias[n + 3u] : 0.0f;
            for (uint32_t r = 0; r < M; r++) {
                const float *ar = A + (size_t)r * K;
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                uint32_t k = 0;
                for (; k + 4u <= K; k += 4u) {
                    float32x4_t av = vld1q_f32(ar + k);
                    a0 = vfmaq_f32(a0, av, vld1q_f32(w0 + k));
                    a1 = vfmaq_f32(a1, av, vld1q_f32(w1 + k));
                    a2 = vfmaq_f32(a2, av, vld1q_f32(w2 + k));
                    a3 = vfmaq_f32(a3, av, vld1q_f32(w3 + k));
                }
                float s0 = b0 + vaddvq_f32(a0), s1 = b1 + vaddvq_f32(a1);
                float s2 = b2 + vaddvq_f32(a2), s3 = b3 + vaddvq_f32(a3);
                for (; k < K; k++) {
                    float av = ar[k];
                    s0 += av * w0[k]; s1 += av * w1[k];
                    s2 += av * w2[k]; s3 += av * w3[k];
                }
                C[(size_t)r * N + n + 0u] = s0;
                C[(size_t)r * N + n + 1u] = s1;
                C[(size_t)r * N + n + 2u] = s2;
                C[(size_t)r * N + n + 3u] = s3;
            }
        }
        for (; n < N; n++) {
            const float *wn = W + (size_t)n * K;
            float bv = bias ? bias[n] : 0.0f;
            for (uint32_t r = 0; r < M; r++) {
                const float *ar = A + (size_t)r * K;
                float32x4_t acc = vdupq_n_f32(0.0f);
                uint32_t k = 0;
                for (; k + 4u <= K; k += 4u) acc = vfmaq_f32(acc, vld1q_f32(ar + k), vld1q_f32(wn + k));
                float s = bv + vaddvq_f32(acc);
                for (; k < K; k++) s += ar[k] * wn[k];
                C[(size_t)r * N + n] = s;
            }
        }
        return;
    }
#endif
#ifdef __APPLE__
    if (M == 1u) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)N, (int)K, 1.0f, W, (int)K, A, 1, 0.0f, C, 1);
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)N, (int)K,
                    1.0f, A, (int)K, W, (int)K, 0.0f, C, (int)N);
    }
    if (bias) {
        for (uint32_t r = 0; r < M; r++) {
            float *cr = C + (size_t)r * N;
            for (uint32_t c = 0; c < N; c++) cr[c] += bias[c];
        }
    }
#else
    for (uint32_t r = 0; r < M; r++) {
        const float *ar = A + (size_t)r * K;
        float *cr = C + (size_t)r * N;
        for (uint32_t c = 0; c < N; c++) {
            const float *wr = W + (size_t)c * K;
            float acc = bias ? bias[c] : 0.0f;
            for (uint32_t k = 0; k < K; k++) acc += ar[k] * wr[k];
            cr[c] = acc;
        }
    }
#endif
}

float tasr_vad_chunk(const tasr_vad_t *vad, tasr_vad_state_t *st, const float *pcm512)
{
    float a[TASR_VAD_CTX + TASR_VAD_CHUNK + 64u];
    memcpy(a, st->ctx, TASR_VAD_CTX * sizeof(float));
    memcpy(a + TASR_VAD_CTX, pcm512, TASR_VAD_CHUNK * sizeof(float));
    uint32_t n = TASR_VAD_CTX + TASR_VAD_CHUNK;
    for (uint32_t i = 0; i < 64u; i++) a[n + i] = a[n - 2u - i];
    memcpy(st->ctx, pcm512 + TASR_VAD_CHUNK - TASR_VAD_CTX, TASR_VAD_CTX * sizeof(float));

    float frames[4u * 256u];
    for (uint32_t i = 0; i < 4u; i++) memcpy(frames + i * 256u, a + i * 128u, 256u * sizeof(float));
    float spec[4u * 258u];
    matmul_f32_nt(frames, 4u, vad->basis, 258u, 256u, NULL, spec);

    float h0[4u * 129u], h1[4u * 128u], col[4u * 129u * 3u];
    for (uint32_t i = 0; i < 4u; i++) {
        for (uint32_t k = 0; k < 129u; k++) {
            float re = spec[i * 258u + k], im = spec[i * 258u + 129u + k];
            h0[i * 129u + k] = sqrtf(re * re + im * im);
        }
    }
    float *cur = h0;
    float *nxt = h1;
    uint32_t tf = 4u, ch = 129u;
    for (int ci = 0; ci < 4; ci++) {
        const tasr_vad_conv_t *cv = &vad->convs[ci];
        uint32_t out_t = (tf - 1u) / cv->stride + 1u;
        memset(col, 0, (size_t)out_t * ch * 3u * sizeof(float));
        for (uint32_t t = 0; t < out_t; t++) {
            float *row = col + (size_t)t * ch * 3u;
            for (uint32_t j = 0; j < 3u; j++) {
                int32_t src = (int32_t)(t * cv->stride + j) - 1;
                if (src < 0 || (uint32_t)src >= tf) continue;
                const float *s = cur + (size_t)src * ch;
                for (uint32_t k = 0; k < ch; k++) row[k * 3u + j] = s[k];
            }
        }
        matmul_f32_nt(col, out_t, cv->w, cv->cout, ch * 3u, cv->b, nxt);
        for (uint32_t i = 0; i < out_t * cv->cout; i++) if (nxt[i] < 0.0f) nxt[i] = 0.0f;
        float *tmp = cur; cur = nxt; nxt = tmp;
        tf = out_t;
        ch = cv->cout;
    }

    float gi[4u * TASR_VAD_H], gh[4u * TASR_VAD_H];
    matmul_f32_nt(cur, 1u, vad->w_ih, 4u * TASR_VAD_H, TASR_VAD_H, vad->b, gi);
    matmul_f32_nt(st->h, 1u, vad->w_hh, 4u * TASR_VAD_H, TASR_VAD_H, NULL, gh);
    for (uint32_t j = 0; j < TASR_VAD_H; j++) {
        float ig = 1.0f / (1.0f + expf(-(gi[j] + gh[j])));
        float fg = 1.0f / (1.0f + expf(-(gi[TASR_VAD_H + j] + gh[TASR_VAD_H + j])));
        float cg = tanhf(gi[2u * TASR_VAD_H + j] + gh[2u * TASR_VAD_H + j]);
        float og = 1.0f / (1.0f + expf(-(gi[3u * TASR_VAD_H + j] + gh[3u * TASR_VAD_H + j])));
        st->c[j] = fg * st->c[j] + ig * cg;
        st->h[j] = og * tanhf(st->c[j]);
    }
    float z = vad->out_b;
    for (uint32_t j = 0; j < TASR_VAD_H; j++) {
        float hv = st->h[j] > 0.0f ? st->h[j] : 0.0f;
        z += hv * vad->out_w[j];
    }
    return 1.0f / (1.0f + expf(-z));
}

void tasr_vad_run_batch(const tasr_vad_t *vad, const float *pcm, size_t n_chunks, float *out_probs)
{
    if (n_chunks == 0u) return;
    float *frames = malloc(n_chunks * 4u * 256u * sizeof(float));
    float *spec = malloc(n_chunks * 4u * 258u * sizeof(float));
    float *cur = malloc(n_chunks * 4u * 129u * sizeof(float));
    float *nxt = malloc(n_chunks * 4u * 128u * sizeof(float));
    float *col = malloc(n_chunks * 4u * 129u * 3u * sizeof(float));
    for (size_t c = 0; c < n_chunks; c++) {
        float a[TASR_VAD_CTX + TASR_VAD_CHUNK + 64u];
        if (c == 0u) memset(a, 0, TASR_VAD_CTX * sizeof(float));
        else memcpy(a, pcm + c * TASR_VAD_CHUNK - TASR_VAD_CTX, TASR_VAD_CTX * sizeof(float));
        memcpy(a + TASR_VAD_CTX, pcm + c * TASR_VAD_CHUNK, TASR_VAD_CHUNK * sizeof(float));
        uint32_t n = TASR_VAD_CTX + TASR_VAD_CHUNK;
        for (uint32_t i = 0; i < 64u; i++) a[n + i] = a[n - 2u - i];
        for (uint32_t i = 0; i < 4u; i++) {
            memcpy(frames + (c * 4u + i) * 256u, a + i * 128u, 256u * sizeof(float));
        }
    }
    matmul_f32_nt(frames, (uint32_t)(n_chunks * 4u), vad->basis, 258u, 256u, NULL, spec);
    free(frames);
    for (size_t i = 0; i < n_chunks * 4u; i++) {
        for (uint32_t k = 0; k < 129u; k++) {
            float re = spec[i * 258u + k], im = spec[i * 258u + 129u + k];
            cur[i * 129u + k] = sqrtf(re * re + im * im);
        }
    }
    free(spec);

    uint32_t tf = 4u, ch = 129u;
    for (int ci = 0; ci < 4; ci++) {
        const tasr_vad_conv_t *cv = &vad->convs[ci];
        uint32_t out_t = (tf - 1u) / cv->stride + 1u;
        size_t total_out = n_chunks * out_t;
        memset(col, 0, total_out * ch * 3u * sizeof(float));
        for (size_t c = 0; c < n_chunks; c++) {
            const float *cin_c = cur + c * tf * ch;
            for (uint32_t t = 0; t < out_t; t++) {
                float *row = col + (c * out_t + t) * ch * 3u;
                for (uint32_t j = 0; j < 3u; j++) {
                    int32_t src = (int32_t)(t * cv->stride + j) - 1;
                    if (src < 0 || (uint32_t)src >= tf) continue;
                    const float *s = cin_c + (size_t)src * ch;
                    for (uint32_t k = 0; k < ch; k++) row[k * 3u + j] = s[k];
                }
            }
        }
        matmul_f32_nt(col, (uint32_t)total_out, cv->w, cv->cout, ch * 3u, cv->b, nxt);
        size_t nn = total_out * cv->cout;
        for (size_t i = 0; i < nn; i++) if (nxt[i] < 0.0f) nxt[i] = 0.0f;
        float *tmp = cur; cur = nxt; nxt = tmp;
        tf = out_t;
        ch = cv->cout;
    }
    free(col);
    free(nxt);

    float *gi_all = malloc(n_chunks * 4u * TASR_VAD_H * sizeof(float));
    matmul_f32_nt(cur, (uint32_t)n_chunks, vad->w_ih, 4u * TASR_VAD_H, TASR_VAD_H, vad->b, gi_all);
    free(cur);

    float h[TASR_VAD_H], cell[TASR_VAD_H], gh[4u * TASR_VAD_H];
    memset(h, 0, sizeof(h));
    memset(cell, 0, sizeof(cell));
    for (size_t c = 0; c < n_chunks; c++) {
        const float *gi = gi_all + c * 4u * TASR_VAD_H;
        matmul_f32_nt(h, 1u, vad->w_hh, 4u * TASR_VAD_H, TASR_VAD_H, NULL, gh);
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t zacc = vdupq_n_f32(0.0f);
        float32x4_t zero = vdupq_n_f32(0.0f);
        for (uint32_t j = 0; j < TASR_VAD_H; j += 4u) {
            float32x4_t ig = fast_sigmoid4_neon(vaddq_f32(vld1q_f32(gi + j), vld1q_f32(gh + j)));
            float32x4_t fg = fast_sigmoid4_neon(vaddq_f32(vld1q_f32(gi + TASR_VAD_H + j), vld1q_f32(gh + TASR_VAD_H + j)));
            float32x4_t cg = fast_tanh4_neon(vaddq_f32(vld1q_f32(gi + 2u * TASR_VAD_H + j), vld1q_f32(gh + 2u * TASR_VAD_H + j)));
            float32x4_t og = fast_sigmoid4_neon(vaddq_f32(vld1q_f32(gi + 3u * TASR_VAD_H + j), vld1q_f32(gh + 3u * TASR_VAD_H + j)));
            float32x4_t cv = vfmaq_f32(vmulq_f32(fg, vld1q_f32(cell + j)), ig, cg);
            float32x4_t hv = vmulq_f32(og, fast_tanh4_neon(cv));
            vst1q_f32(cell + j, cv);
            vst1q_f32(h + j, hv);
            zacc = vfmaq_f32(zacc, vmaxq_f32(hv, zero), vld1q_f32(vad->out_w + j));
        }
        float z = vad->out_b + vaddvq_f32(zacc);
#else
        for (uint32_t j = 0; j < TASR_VAD_H; j++) {
            float ig = 1.0f / (1.0f + expf(-(gi[j] + gh[j])));
            float fg = 1.0f / (1.0f + expf(-(gi[TASR_VAD_H + j] + gh[TASR_VAD_H + j])));
            float cg = tanhf(gi[2u * TASR_VAD_H + j] + gh[2u * TASR_VAD_H + j]);
            float og = 1.0f / (1.0f + expf(-(gi[3u * TASR_VAD_H + j] + gh[3u * TASR_VAD_H + j])));
            cell[j] = fg * cell[j] + ig * cg;
            h[j] = og * tanhf(cell[j]);
        }
        float z = vad->out_b;
        for (uint32_t j = 0; j < TASR_VAD_H; j++) {
            float hv = h[j] > 0.0f ? h[j] : 0.0f;
            z += hv * vad->out_w[j];
        }
#endif
        out_probs[c] = 1.0f / (1.0f + expf(-z));
    }
    free(gi_all);
}

static int load_cpu_lin(const tasr_tzf_t *tzf, const char *wname, const char *bname,
                        uint32_t exp_n, uint32_t exp_k, tasr_cpu_lin_t *out)
{
    memset(out, 0, sizeof(*out));
    const tasr_tensor_meta_t *tw = tasr_tzf_find(tzf, wname);
    if (!tw || tw->ndim < 1u) return -1;
    uint32_t rows = tw->dims[0];
    size_t nelem = 1u;
    for (uint8_t d = 0; d < tw->ndim; d++) nelem *= tw->dims[d];
    uint32_t cols = (uint32_t)(nelem / rows);
    if ((exp_n != 0u && rows != exp_n) || (exp_k != 0u && cols != exp_k)) return -1;
    out->N = rows;
    out->K = cols;
    out->w_f32 = malloc((size_t)rows * cols * sizeof(float));
    if (!out->w_f32) return -1;
    if (tasr_tzf_read_f32(tzf, wname, out->w_f32, (size_t)rows * cols) != 0) {
        free(out->w_f32);
        out->w_f32 = NULL;
        return -1;
    }
    if (tw->is_int && tw->bits == 8u && tw->row_padded == cols && (tw->group == cols || tw->group == 64u)) {
        uint32_t ng = cols / tw->group;
        out->w_i8 = malloc((size_t)rows * cols);
        out->s_i8 = malloc((size_t)rows * ng * sizeof(float));
        if (out->w_i8 && out->s_i8) {
            memcpy(out->w_i8, tzf->buf + tw->raw_off, (size_t)rows * cols);
            const uint8_t *sbase = tzf->buf + tw->scale_off;
            for (size_t i = 0; i < (size_t)rows * ng; i++) out->s_i8[i] = read_scale(sbase, tw->scale_f16, i);
            out->i8_group = tw->group;
            out->has_i8 = 1;
        }
    }
    if (bname) {
        out->b = malloc(rows * sizeof(float));
        if (!out->b || tasr_tzf_read_f32(tzf, bname, out->b, rows) != 0) {
            free(out->w_f32); free(out->w_i8); free(out->s_i8); free(out->b);
            memset(out, 0, sizeof(*out));
            return -1;
        }
    }
    return 0;
}

static void free_cpu_lin(tasr_cpu_lin_t *l)
{
    free(l->w_f32);
    free(l->w_i8);
    free(l->s_i8);
    free(l->b);
    memset(l, 0, sizeof(*l));
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static void quantize_f32_row_i8(const float *ar, uint32_t K, int8_t *qr, float *out_scale)
{
    float32x4_t vmax = vdupq_n_f32(0.0f);
    for (uint32_t k = 0; k < K; k += 16u) {
        float32x4_t v0 = vabsq_f32(vld1q_f32(ar + k));
        float32x4_t v1 = vabsq_f32(vld1q_f32(ar + k + 4u));
        float32x4_t v2 = vabsq_f32(vld1q_f32(ar + k + 8u));
        float32x4_t v3 = vabsq_f32(vld1q_f32(ar + k + 12u));
        vmax = vmaxq_f32(vmax, vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
    }
    float amax = vmaxvq_f32(vmax);
    float d = amax * (1.0f / 127.0f);
    float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    *out_scale = d;
    float32x4_t vinv = vdupq_n_f32(inv);
    for (uint32_t k = 0; k < K; k += 16u) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar + k), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar + k + 4u), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar + k + 8u), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(ar + k + 12u), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(qr + k, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
}

static inline float32x4_t sdot_hsum4(int32x4_t a0, int32x4_t a1, int32x4_t a2, int32x4_t a3)
{
    int32x4_t p0 = vpaddq_s32(a0, a1);
    int32x4_t p1 = vpaddq_s32(a2, a3);
    return vcvtq_f32_s32(vpaddq_s32(p0, p1));
}

static void lin_i8_sdot_block(const tasr_cpu_lin_t *l, const int8_t *aq, const float *asc,
                              uint32_t M, float *C)
{
    uint32_t N = l->N, K = l->K;
    uint32_t n = 0;
    if (M == 4u) {
        const int8_t *q0 = aq, *q1 = aq + K, *q2 = aq + 2u * K, *q3 = aq + 3u * K;
        float32x4_t sc0 = vdupq_n_f32(asc[0]), sc1 = vdupq_n_f32(asc[1]);
        float32x4_t sc2 = vdupq_n_f32(asc[2]), sc3 = vdupq_n_f32(asc[3]);
        for (; n + 4u <= N; n += 4u) {
            const int8_t *w0 = l->w_i8 + (size_t)(n + 0u) * K;
            const int8_t *w1 = l->w_i8 + (size_t)(n + 1u) * K;
            const int8_t *w2 = l->w_i8 + (size_t)(n + 2u) * K;
            const int8_t *w3 = l->w_i8 + (size_t)(n + 3u) * K;
            int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
            int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
            int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
            int32x4_t a30 = vdupq_n_s32(0), a31 = vdupq_n_s32(0), a32 = vdupq_n_s32(0), a33 = vdupq_n_s32(0);
            for (uint32_t k = 0; k < K; k += 16u) {
                int8x16_t v0 = vld1q_s8(q0 + k), v1 = vld1q_s8(q1 + k);
                int8x16_t v2 = vld1q_s8(q2 + k), v3 = vld1q_s8(q3 + k);
                int8x16_t u0 = vld1q_s8(w0 + k), u1 = vld1q_s8(w1 + k);
                int8x16_t u2 = vld1q_s8(w2 + k), u3 = vld1q_s8(w3 + k);
                a00 = vdotq_s32(a00, v0, u0); a01 = vdotq_s32(a01, v0, u1);
                a02 = vdotq_s32(a02, v0, u2); a03 = vdotq_s32(a03, v0, u3);
                a10 = vdotq_s32(a10, v1, u0); a11 = vdotq_s32(a11, v1, u1);
                a12 = vdotq_s32(a12, v1, u2); a13 = vdotq_s32(a13, v1, u3);
                a20 = vdotq_s32(a20, v2, u0); a21 = vdotq_s32(a21, v2, u1);
                a22 = vdotq_s32(a22, v2, u2); a23 = vdotq_s32(a23, v2, u3);
                a30 = vdotq_s32(a30, v3, u0); a31 = vdotq_s32(a31, v3, u1);
                a32 = vdotq_s32(a32, v3, u2); a33 = vdotq_s32(a33, v3, u3);
            }
            float32x4_t ws = vld1q_f32(l->s_i8 + n);
            float32x4_t bv = l->b ? vld1q_f32(l->b + n) : vdupq_n_f32(0.0f);
            vst1q_f32(C + 0u * N + n, vfmaq_f32(bv, sdot_hsum4(a00, a01, a02, a03), vmulq_f32(ws, sc0)));
            vst1q_f32(C + 1u * N + n, vfmaq_f32(bv, sdot_hsum4(a10, a11, a12, a13), vmulq_f32(ws, sc1)));
            vst1q_f32(C + 2u * N + n, vfmaq_f32(bv, sdot_hsum4(a20, a21, a22, a23), vmulq_f32(ws, sc2)));
            vst1q_f32(C + 3u * N + n, vfmaq_f32(bv, sdot_hsum4(a30, a31, a32, a33), vmulq_f32(ws, sc3)));
        }
    } else if (M == 3u) {
        const int8_t *q0 = aq, *q1 = aq + K, *q2 = aq + 2u * K;
        float32x4_t sc0 = vdupq_n_f32(asc[0]), sc1 = vdupq_n_f32(asc[1]), sc2 = vdupq_n_f32(asc[2]);
        for (; n + 4u <= N; n += 4u) {
            const int8_t *w0 = l->w_i8 + (size_t)(n + 0u) * K;
            const int8_t *w1 = l->w_i8 + (size_t)(n + 1u) * K;
            const int8_t *w2 = l->w_i8 + (size_t)(n + 2u) * K;
            const int8_t *w3 = l->w_i8 + (size_t)(n + 3u) * K;
            int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
            int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
            int32x4_t a20 = vdupq_n_s32(0), a21 = vdupq_n_s32(0), a22 = vdupq_n_s32(0), a23 = vdupq_n_s32(0);
            for (uint32_t k = 0; k < K; k += 16u) {
                int8x16_t v0 = vld1q_s8(q0 + k), v1 = vld1q_s8(q1 + k), v2 = vld1q_s8(q2 + k);
                int8x16_t u0 = vld1q_s8(w0 + k), u1 = vld1q_s8(w1 + k);
                int8x16_t u2 = vld1q_s8(w2 + k), u3 = vld1q_s8(w3 + k);
                a00 = vdotq_s32(a00, v0, u0); a01 = vdotq_s32(a01, v0, u1);
                a02 = vdotq_s32(a02, v0, u2); a03 = vdotq_s32(a03, v0, u3);
                a10 = vdotq_s32(a10, v1, u0); a11 = vdotq_s32(a11, v1, u1);
                a12 = vdotq_s32(a12, v1, u2); a13 = vdotq_s32(a13, v1, u3);
                a20 = vdotq_s32(a20, v2, u0); a21 = vdotq_s32(a21, v2, u1);
                a22 = vdotq_s32(a22, v2, u2); a23 = vdotq_s32(a23, v2, u3);
            }
            float32x4_t ws = vld1q_f32(l->s_i8 + n);
            float32x4_t bv = l->b ? vld1q_f32(l->b + n) : vdupq_n_f32(0.0f);
            vst1q_f32(C + 0u * N + n, vfmaq_f32(bv, sdot_hsum4(a00, a01, a02, a03), vmulq_f32(ws, sc0)));
            vst1q_f32(C + 1u * N + n, vfmaq_f32(bv, sdot_hsum4(a10, a11, a12, a13), vmulq_f32(ws, sc1)));
            vst1q_f32(C + 2u * N + n, vfmaq_f32(bv, sdot_hsum4(a20, a21, a22, a23), vmulq_f32(ws, sc2)));
        }
    } else if (M == 2u) {
        const int8_t *q0 = aq, *q1 = aq + K;
        float32x4_t sc0 = vdupq_n_f32(asc[0]), sc1 = vdupq_n_f32(asc[1]);
        for (; n + 4u <= N; n += 4u) {
            const int8_t *w0 = l->w_i8 + (size_t)(n + 0u) * K;
            const int8_t *w1 = l->w_i8 + (size_t)(n + 1u) * K;
            const int8_t *w2 = l->w_i8 + (size_t)(n + 2u) * K;
            const int8_t *w3 = l->w_i8 + (size_t)(n + 3u) * K;
            int32x4_t a00 = vdupq_n_s32(0), a01 = vdupq_n_s32(0), a02 = vdupq_n_s32(0), a03 = vdupq_n_s32(0);
            int32x4_t a10 = vdupq_n_s32(0), a11 = vdupq_n_s32(0), a12 = vdupq_n_s32(0), a13 = vdupq_n_s32(0);
            for (uint32_t k = 0; k < K; k += 16u) {
                int8x16_t v0 = vld1q_s8(q0 + k), v1 = vld1q_s8(q1 + k);
                int8x16_t u0 = vld1q_s8(w0 + k), u1 = vld1q_s8(w1 + k);
                int8x16_t u2 = vld1q_s8(w2 + k), u3 = vld1q_s8(w3 + k);
                a00 = vdotq_s32(a00, v0, u0); a01 = vdotq_s32(a01, v0, u1);
                a02 = vdotq_s32(a02, v0, u2); a03 = vdotq_s32(a03, v0, u3);
                a10 = vdotq_s32(a10, v1, u0); a11 = vdotq_s32(a11, v1, u1);
                a12 = vdotq_s32(a12, v1, u2); a13 = vdotq_s32(a13, v1, u3);
            }
            float32x4_t ws = vld1q_f32(l->s_i8 + n);
            float32x4_t bv = l->b ? vld1q_f32(l->b + n) : vdupq_n_f32(0.0f);
            vst1q_f32(C + 0u * N + n, vfmaq_f32(bv, sdot_hsum4(a00, a01, a02, a03), vmulq_f32(ws, sc0)));
            vst1q_f32(C + 1u * N + n, vfmaq_f32(bv, sdot_hsum4(a10, a11, a12, a13), vmulq_f32(ws, sc1)));
        }
    } else {
        const int8_t *q0 = aq;
        float32x4_t sc0 = vdupq_n_f32(asc[0]);
        for (; n + 4u <= N; n += 4u) {
            const int8_t *w0 = l->w_i8 + (size_t)(n + 0u) * K;
            const int8_t *w1 = l->w_i8 + (size_t)(n + 1u) * K;
            const int8_t *w2 = l->w_i8 + (size_t)(n + 2u) * K;
            const int8_t *w3 = l->w_i8 + (size_t)(n + 3u) * K;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
            for (uint32_t k = 0; k < K; k += 32u) {
                int8x16_t qv0 = vld1q_s8(q0 + k), qv1 = vld1q_s8(q0 + k + 16u);
                a0 = vdotq_s32(a0, qv0, vld1q_s8(w0 + k));
                a1 = vdotq_s32(a1, qv0, vld1q_s8(w1 + k));
                a2 = vdotq_s32(a2, qv0, vld1q_s8(w2 + k));
                a3 = vdotq_s32(a3, qv0, vld1q_s8(w3 + k));
                a0 = vdotq_s32(a0, qv1, vld1q_s8(w0 + k + 16u));
                a1 = vdotq_s32(a1, qv1, vld1q_s8(w1 + k + 16u));
                a2 = vdotq_s32(a2, qv1, vld1q_s8(w2 + k + 16u));
                a3 = vdotq_s32(a3, qv1, vld1q_s8(w3 + k + 16u));
            }
            float32x4_t ws = vld1q_f32(l->s_i8 + n);
            float32x4_t bv = l->b ? vld1q_f32(l->b + n) : vdupq_n_f32(0.0f);
            vst1q_f32(C + n, vfmaq_f32(bv, sdot_hsum4(a0, a1, a2, a3), vmulq_f32(ws, sc0)));
        }
    }
    for (; n < N; n++) {
        const int8_t *wn = l->w_i8 + (size_t)n * K;
        float ws = l->s_i8[n];
        float bv = l->b ? l->b[n] : 0.0f;
        for (uint32_t r = 0; r < M; r++) {
            const int8_t *qr = aq + (size_t)r * K;
            int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0);
            uint32_t k = 0;
            for (; k + 32u <= K; k += 32u) {
                acc0 = vdotq_s32(acc0, vld1q_s8(qr + k), vld1q_s8(wn + k));
                acc1 = vdotq_s32(acc1, vld1q_s8(qr + k + 16u), vld1q_s8(wn + k + 16u));
            }
            int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
            for (; k < K; k++) sum += (int32_t)qr[k] * (int32_t)wn[k];
            C[(size_t)r * N + n] = bv + (float)sum * asc[r] * ws;
        }
    }
}

static void lin_apply_i8_g64(const tasr_cpu_lin_t *l, const float *A, uint32_t M, float *C)
{
    uint32_t N = l->N, K = l->K, ng = K >> 6;
    int8_t aq_stack[16 * 512];
    int8_t *aq = ((size_t)M * K <= sizeof(aq_stack)) ? aq_stack : malloc((size_t)M * K);
    float asc_stack[16 * 16];
    float *asc = ((size_t)M * ng <= sizeof(asc_stack) / sizeof(float)) ? asc_stack : malloc((size_t)M * ng * sizeof(float));
    for (uint32_t r = 0; r < M; r++) {
        for (uint32_t g = 0; g < ng; g++) {
            quantize_f32_row_i8(A + (size_t)r * K + g * 64u, 64u, aq + (size_t)r * K + g * 64u, &asc[(size_t)r * ng + g]);
        }
    }
    uint32_t n = 0;
    for (; n + 4u <= N; n += 4u) {
        const int8_t *w0 = l->w_i8 + (size_t)(n + 0u) * K;
        const int8_t *w1 = l->w_i8 + (size_t)(n + 1u) * K;
        const int8_t *w2 = l->w_i8 + (size_t)(n + 2u) * K;
        const int8_t *w3 = l->w_i8 + (size_t)(n + 3u) * K;
        const float *ws0 = l->s_i8 + (size_t)(n + 0u) * ng;
        const float *ws1 = l->s_i8 + (size_t)(n + 1u) * ng;
        const float *ws2 = l->s_i8 + (size_t)(n + 2u) * ng;
        const float *ws3 = l->s_i8 + (size_t)(n + 3u) * ng;
        float b0 = l->b ? l->b[n + 0u] : 0.0f;
        float b1 = l->b ? l->b[n + 1u] : 0.0f;
        float b2 = l->b ? l->b[n + 2u] : 0.0f;
        float b3 = l->b ? l->b[n + 3u] : 0.0f;
        for (uint32_t r = 0; r < M; r++) {
            const int8_t *qr = aq + (size_t)r * K;
            const float *as = asc + (size_t)r * ng;
            float acc0 = b0, acc1 = b1, acc2 = b2, acc3 = b3;
            for (uint32_t g = 0; g < ng; g++) {
                uint32_t k = g * 64u;
                int8x16_t q0 = vld1q_s8(qr + k), q1 = vld1q_s8(qr + k + 16u);
                int8x16_t q2 = vld1q_s8(qr + k + 32u), q3 = vld1q_s8(qr + k + 48u);
                int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(w0 + k)), q1, vld1q_s8(w0 + k + 16u));
                s0 = vdotq_s32(vdotq_s32(s0, q2, vld1q_s8(w0 + k + 32u)), q3, vld1q_s8(w0 + k + 48u));
                int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(w1 + k)), q1, vld1q_s8(w1 + k + 16u));
                s1 = vdotq_s32(vdotq_s32(s1, q2, vld1q_s8(w1 + k + 32u)), q3, vld1q_s8(w1 + k + 48u));
                int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(w2 + k)), q1, vld1q_s8(w2 + k + 16u));
                s2 = vdotq_s32(vdotq_s32(s2, q2, vld1q_s8(w2 + k + 32u)), q3, vld1q_s8(w2 + k + 48u));
                int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0, vld1q_s8(w3 + k)), q1, vld1q_s8(w3 + k + 16u));
                s3 = vdotq_s32(vdotq_s32(s3, q2, vld1q_s8(w3 + k + 32u)), q3, vld1q_s8(w3 + k + 48u));
                float ag = as[g];
                acc0 += (float)vaddvq_s32(s0) * ag * ws0[g];
                acc1 += (float)vaddvq_s32(s1) * ag * ws1[g];
                acc2 += (float)vaddvq_s32(s2) * ag * ws2[g];
                acc3 += (float)vaddvq_s32(s3) * ag * ws3[g];
            }
            C[(size_t)r * N + n + 0u] = acc0;
            C[(size_t)r * N + n + 1u] = acc1;
            C[(size_t)r * N + n + 2u] = acc2;
            C[(size_t)r * N + n + 3u] = acc3;
        }
    }
    for (; n < N; n++) {
        const int8_t *wn = l->w_i8 + (size_t)n * K;
        const float *ws = l->s_i8 + (size_t)n * ng;
        float bv = l->b ? l->b[n] : 0.0f;
        for (uint32_t r = 0; r < M; r++) {
            const int8_t *qr = aq + (size_t)r * K;
            const float *as = asc + (size_t)r * ng;
            float acc = bv;
            for (uint32_t g = 0; g < ng; g++) {
                uint32_t k = g * 64u;
                int32x4_t a0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qr + k), vld1q_s8(wn + k));
                int32x4_t a1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qr + k + 16u), vld1q_s8(wn + k + 16u));
                a0 = vdotq_s32(a0, vld1q_s8(qr + k + 32u), vld1q_s8(wn + k + 32u));
                a1 = vdotq_s32(a1, vld1q_s8(qr + k + 48u), vld1q_s8(wn + k + 48u));
                acc += (float)vaddvq_s32(vaddq_s32(a0, a1)) * as[g] * ws[g];
            }
            C[(size_t)r * N + n] = acc;
        }
    }
    if (aq != aq_stack) free(aq);
    if (asc != asc_stack) free(asc);
}
#endif

static void lin_apply_i8_per_row(const tasr_cpu_lin_t *l, const float *A, uint32_t M, float *C)
{
    uint32_t N = l->N, K = l->K;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (l->i8_group == 64u && K != 64u) {
        lin_apply_i8_g64(l, A, M, C);
        return;
    }
    int8_t aq_stack[16 * 512];
    int8_t *aq = ((size_t)M * K <= sizeof(aq_stack)) ? aq_stack : malloc((size_t)M * K);
    float ascale[16];
    float *asc = (M <= 16u) ? ascale : malloc(M * sizeof(float));
    for (uint32_t r = 0; r < M; r++) {
        quantize_f32_row_i8(A + (size_t)r * K, K, aq + (size_t)r * K, &asc[r]);
    }
    for (uint32_t r0 = 0; r0 < M; r0 += 4u) {
        uint32_t bm = (M - r0 >= 4u) ? 4u : (M - r0);
        lin_i8_sdot_block(l, aq + (size_t)r0 * K, asc + r0, bm, C + (size_t)r0 * N);
    }
    if (aq != aq_stack) free(aq);
    if (asc != ascale) free(asc);
#else
    matmul_f32_nt(A, M, l->w_f32, N, K, l->b, C);
#endif
}

static void lin_apply_dec(const tasr_cpu_lin_t *l, const float *A, uint32_t M,
                          tasr_dec_mode_t mode, float *C)
{
    if (mode != TASR_DEC_AMX && l->has_i8 && (l->K & 31u) == 0u) {
        lin_apply_i8_per_row(l, A, M, C);
        return;
    }
    matmul_f32_nt(A, M, l->w_f32, l->N, l->K, l->b, C);
}

static int piece_has_any_char(const char *piece, const char *chars)
{
    if (!piece || !chars || !chars[0]) return 0;
    size_t p = 0;
    uint32_t cp;
    while ((cp = utf8_next(piece, &p)) != 0u) {
        size_t q = 0;
        uint32_t c2;
        while ((c2 = utf8_next(chars, &q)) != 0u) {
            if (cp == c2) return 1;
        }
    }
    return 0;
}

int tasr_decoder_load(const tasr_tzf_t *tzf, const tasr_config_t *cfg,
                      tasr_dec_mode_t dec_mode, tasr_decoder_t *dec)
{
    memset(dec, 0, sizeof(*dec));
    dec->cfg = *cfg;
    for (uint32_t k = 0; k < cfg->n_langs; k++) {
        dec->cfg.langs[k].own = tasr_strdup(cfg->langs[k].own);
        dec->cfg.langs[k].ends = tasr_strdup(cfg->langs[k].ends);
        dec->cfg.langs[k].trim = tasr_strdup(cfg->langs[k].trim);
    }
    dec->dec_mode = dec_mode;
    dec->n_pieces = tzf->n_pieces;
    dec->pieces = calloc(tzf->n_pieces ? tzf->n_pieces : 1u, sizeof(char *));
    for (uint32_t i = 0; i < tzf->n_pieces; i++) dec->pieces[i] = tasr_strdup(tzf->pieces[i]);

    uint32_t d = cfg->dec_dim;
    const tasr_tensor_meta_t *t_emb = tasr_tzf_find(tzf, "decoder.embedding.weight");
    if (!t_emb) goto fail;
    uint32_t emb_rows = t_emb->dims[0];
    if (t_emb->is_int && t_emb->bits == 8u && t_emb->row_padded == d && t_emb->group == d) {
        dec->dec_emb_is_i8 = 1;
        dec->dec_emb_i8 = malloc((size_t)emb_rows * d);
        dec->dec_emb_s = malloc(emb_rows * sizeof(float));
        memcpy(dec->dec_emb_i8, tzf->buf + t_emb->raw_off, (size_t)emb_rows * d);
        const uint8_t *sb = tzf->buf + t_emb->scale_off;
        for (uint32_t r = 0; r < emb_rows; r++) dec->dec_emb_s[r] = read_scale(sb, t_emb->scale_f16, r);
    } else {
        dec->dec_emb_f32 = malloc((size_t)emb_rows * d * sizeof(float));
        if (tasr_tzf_read_f32(tzf, "decoder.embedding.weight", dec->dec_emb_f32, (size_t)emb_rows * d) != 0) goto fail;
    }

    dec->has_conv2 = (cfg->dec_conv2_k > 1u) ? 1 : 0;
    dec->k2 = cfg->dec_conv2_k;
    dec->k1 = dec->has_conv2 ? (cfg->context - dec->k2 + 1u) : cfg->context;
    float *dc_raw = malloc((size_t)d * 4u * dec->k1 * sizeof(float));
    if (!dc_raw || tasr_tzf_read_f32(tzf, "decoder.conv.weight", dc_raw, (size_t)d * 4u * dec->k1) != 0) {
        free(dc_raw);
        goto fail;
    }
    uint32_t ng = d / 4u;
    dec->dec_conv_packed = malloc((size_t)ng * dec->k1 * 16u * sizeof(float));
    for (uint32_t g = 0; g < ng; g++) {
        for (uint32_t l = 0; l < 4u; l++) {
            uint32_t o = g * 4u + l;
            for (uint32_t i = 0; i < 4u; i++) {
                for (uint32_t k = 0; k < dec->k1; k++) {
                    dec->dec_conv_packed[(size_t)(g * dec->k1 + k) * 16u + i * 4u + l] =
                        dc_raw[((size_t)o * 4u + i) * dec->k1 + k];
                }
            }
        }
    }
    free(dc_raw);

    if (dec->has_conv2) {
        dec->c2_dw_w = malloc((size_t)d * dec->k2 * sizeof(float));
        dec->c2_dw_b = malloc(d * sizeof(float));
        if (tasr_tzf_read_f32(tzf, "decoder.conv2_dw.weight", dec->c2_dw_w, (size_t)d * dec->k2) != 0) goto fail;
        if (tasr_tzf_read_f32(tzf, "decoder.conv2_dw.bias", dec->c2_dw_b, d) != 0) goto fail;
        if (load_cpu_lin(tzf, "decoder.conv2_in.weight", "decoder.conv2_in.bias", d, d, &dec->c2_in) != 0) goto fail;
        if (load_cpu_lin(tzf, "decoder.conv2_out.weight", NULL, d, d / 2u, &dec->c2_out) != 0) goto fail;
        if (tasr_tzf_read_f32(tzf, "decoder.conv2_gate.g", &dec->c2_gate, 1u) != 0) goto fail;
    }

    if (cfg->has_lstm) {
        dec->has_lstm = 1;
        dec->lstm_hidden = cfg->lstm_hidden;
        uint32_t H = cfg->lstm_hidden;
        if (load_cpu_lin(tzf, "decoder.lstm.weight_ih_l0", NULL, 4u * H, d, &dec->lstm_ih) != 0) goto fail;
        float *b1 = malloc(4u * H * sizeof(float));
        float *b2 = malloc(4u * H * sizeof(float));
        if (tasr_tzf_read_f32(tzf, "decoder.lstm.bias_ih_l0", b1, 4u * H) != 0 ||
            tasr_tzf_read_f32(tzf, "decoder.lstm.bias_hh_l0", b2, 4u * H) != 0) {
            free(b1); free(b2); goto fail;
        }
        dec->lstm_ih.b = malloc(4u * H * sizeof(float));
        for (uint32_t i = 0; i < 4u * H; i++) dec->lstm_ih.b[i] = b1[i] + b2[i];
        free(b1); free(b2);
        if (load_cpu_lin(tzf, "decoder.lstm.weight_hh_l0", NULL, 4u * H, H, &dec->lstm_hh) != 0) goto fail;
        if (load_cpu_lin(tzf, "decoder.lstm_proj.weight", NULL, d, H, &dec->lstm_proj) != 0) goto fail;
        if (tasr_tzf_read_f32(tzf, "decoder.lstm_gate_m.g", &dec->lstm_gate, 1u) != 0) goto fail;
    }

    if (cfg->has_lang_dec) {
        const tasr_tensor_meta_t *tld = tasr_tzf_find(tzf, "lang_dec.weight");
        size_t nld = (size_t)tld->dims[0] * tld->dims[1];
        float *tmp = malloc(nld * sizeof(float));
        if (tasr_tzf_read_f32(tzf, "lang_dec.weight", tmp, nld) != 0) { free(tmp); goto fail; }
        dec->lang_dec = malloc((size_t)cfg->n_langs * d * sizeof(float));
        memcpy(dec->lang_dec, tmp, (size_t)cfg->n_langs * d * sizeof(float));
        free(tmp);
    }

    if (load_cpu_lin(tzf, "joiner.encoder_proj.weight", "joiner.encoder_proj.bias",
                     cfg->joiner_dim, cfg->enc_dim, &dec->joiner_enc) != 0) goto fail;
    if (load_cpu_lin(tzf, "joiner.decoder_proj.weight", "joiner.decoder_proj.bias",
                     cfg->joiner_dim, d, &dec->joiner_dec) != 0) goto fail;

    tasr_cpu_lin_t full_out;
    if (load_cpu_lin(tzf, "joiner.output_linear.weight", "joiner.output_linear.bias",
                     cfg->vocab, cfg->joiner_dim, &full_out) != 0) goto fail;

    uint32_t jd = cfg->joiner_dim;
    for (uint32_t k = 0; k < cfg->n_langs; k++) {
        size_t tlen = 1u;
        for (uint32_t j = 0; j < cfg->n_langs; j++) {
            if (j != k && cfg->langs[j].own) tlen += strlen(cfg->langs[j].own);
        }
        char *theirs = calloc(tlen, 1u);
        for (uint32_t j = 0; j < cfg->n_langs; j++) {
            if (j == k || !cfg->langs[j].own) continue;
            size_t p = 0;
            uint32_t cp;
            while ((cp = utf8_next(cfg->langs[j].own, &p)) != 0u) {
                char enc[5];
                size_t el = utf8_encode(cp, enc);
                enc[el] = '\0';
                if (!cfg->langs[k].own || !piece_has_any_char(cfg->langs[k].own, enc)) {
                    strcat(theirs, enc);
                }
            }
        }
        uint32_t first = (cfg->first_block_all || k == 0u) ? (cfg->shared + cfg->lang_size) : cfg->shared;
        uint32_t max_ids = first + (k != 0u ? cfg->lang_size : 0u);
        uint32_t *ids = malloc(max_ids * sizeof(uint32_t));
        uint32_t nid = 0;
        for (uint32_t id = 0; id < first; id++) {
            if (id < dec->n_pieces && piece_has_any_char(dec->pieces[id], theirs)) continue;
            ids[nid++] = id;
        }
        if (k != 0u) {
            uint32_t s0 = cfg->shared + k * cfg->lang_size;
            uint32_t s1 = s0 + cfg->lang_size;
            for (uint32_t id = s0; id < s1; id++) {
                if (id < dec->n_pieces && piece_has_any_char(dec->pieces[id], theirs)) continue;
                ids[nid++] = id;
            }
        }
        free(theirs);
        tasr_lang_out_t *lo = &dec->lang_out[k];
        lo->ids = ids;
        lo->n_ids = nid;
        lo->out.N = nid;
        lo->out.K = jd;
        lo->out.w_f32 = malloc((size_t)nid * jd * sizeof(float));
        lo->out.b = malloc(nid * sizeof(float));
        if (full_out.has_i8) {
            uint32_t ng = jd / full_out.i8_group;
            lo->out.w_i8 = malloc((size_t)nid * jd);
            lo->out.s_i8 = malloc((size_t)nid * ng * sizeof(float));
            lo->out.i8_group = full_out.i8_group;
            lo->out.has_i8 = 1;
        }
        for (uint32_t j = 0; j < nid; j++) {
            uint32_t id = ids[j];
            memcpy(lo->out.w_f32 + (size_t)j * jd, full_out.w_f32 + (size_t)id * jd, jd * sizeof(float));
            lo->out.b[j] = full_out.b[id];
            if (full_out.has_i8) {
                uint32_t ng = jd / full_out.i8_group;
                memcpy(lo->out.w_i8 + (size_t)j * jd, full_out.w_i8 + (size_t)id * jd, jd);
                memcpy(lo->out.s_i8 + (size_t)j * ng, full_out.s_i8 + (size_t)id * ng, ng * sizeof(float));
            }
        }
    }
    free_cpu_lin(&full_out);

    if (cfg->has_tdt) {
        dec->has_dur = 1;
        if (load_cpu_lin(tzf, "joiner.duration_linear.weight", "joiner.duration_linear.bias",
                         cfg->n_dur, jd, &dec->dur) != 0) goto fail;
    }

    if (cfg->has_eou) {
        dec->has_eou = 1;
        if (load_cpu_lin(tzf, "eou_head.e.0.weight", "eou_head.e.0.bias", 0u, cfg->enc_dim, &dec->eou_e) != 0) goto fail;
        uint32_t hd = dec->eou_e.N;
        dec->eou_pos = malloc((size_t)TASR_HEAD_K * hd * sizeof(float));
        if (tasr_tzf_read_f32(tzf, "eou_head.pos", dec->eou_pos, (size_t)TASR_HEAD_K * hd) != 0) goto fail;
        if (load_cpu_lin(tzf, "eou_head.att.weight", "eou_head.att.bias", 1u, hd, &dec->eou_att) != 0) goto fail;
        if (load_cpu_lin(tzf, "eou_head.d.0.weight", "eou_head.d.0.bias", 0u, d, &dec->eou_d) != 0) goto fail;
        if (load_cpu_lin(tzf, "eou_head.out.0.weight", "eou_head.out.0.bias", 0u, 2u * hd + dec->eou_d.N, &dec->eou_out0) != 0) goto fail;
        if (load_cpu_lin(tzf, "eou_head.out.2.weight", "eou_head.out.2.bias", 0u, dec->eou_out0.N, &dec->eou_out2) != 0) goto fail;
    }
    return 0;

fail:
    tasr_decoder_free(dec);
    return -1;
}

void tasr_decoder_free(tasr_decoder_t *dec)
{
    if (!dec) return;
    tasr_config_free(&dec->cfg);
    if (dec->pieces) {
        for (uint32_t i = 0; i < dec->n_pieces; i++) free(dec->pieces[i]);
        free(dec->pieces);
    }
    free(dec->dec_emb_f32);
    free(dec->dec_emb_i8);
    free(dec->dec_emb_s);
    free(dec->dec_conv_packed);
    free(dec->c2_dw_w);
    free(dec->c2_dw_b);
    free_cpu_lin(&dec->c2_in);
    free_cpu_lin(&dec->c2_out);
    free_cpu_lin(&dec->lstm_ih);
    free_cpu_lin(&dec->lstm_hh);
    free_cpu_lin(&dec->lstm_proj);
    free(dec->lang_dec);
    free_cpu_lin(&dec->joiner_enc);
    free_cpu_lin(&dec->joiner_dec);
    for (uint32_t k = 0; k < TASR_MAX_LANGS; k++) {
        free_cpu_lin(&dec->lang_out[k].out);
        free(dec->lang_out[k].ids);
    }
    free_cpu_lin(&dec->dur);
    free_cpu_lin(&dec->eou_e);
    free(dec->eou_pos);
    free_cpu_lin(&dec->eou_att);
    free_cpu_lin(&dec->eou_d);
    free_cpu_lin(&dec->eou_out0);
    free_cpu_lin(&dec->eou_out2);
    memset(dec, 0, sizeof(*dec));
}

static void dec_emb_row(const tasr_decoder_t *dec, uint32_t id, float *out)
{
    uint32_t d = dec->cfg.dec_dim;
    if (dec->dec_emb_is_i8) {
        float sc = dec->dec_emb_s[id];
        const int8_t *q = dec->dec_emb_i8 + (size_t)id * d;
        for (uint32_t i = 0; i < d; i++) out[i] = (float)q[i] * sc;
    } else {
        memcpy(out, dec->dec_emb_f32 + (size_t)id * d, d * sizeof(float));
    }
}

static void dec_conv_g4(const float *packed, const float *rows, uint32_t d, uint32_t k1, float *out)
{
    uint32_t ng = d >> 2;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t zero = vdupq_n_f32(0.0f);
    for (uint32_t g = 0; g < ng; g++) {
        float32x4_t acc = zero;
        for (uint32_t k = 0; k < k1; k++) {
            float32x4_t xv = vld1q_f32(rows + (size_t)k * d + g * 4u);
            const float *wp = packed + (size_t)(g * k1 + k) * 16u;
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 0u), xv, 0);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 4u), xv, 1);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 8u), xv, 2);
            acc = vfmaq_laneq_f32(acc, vld1q_f32(wp + 12u), xv, 3);
        }
        vst1q_f32(out + g * 4u, vmaxq_f32(acc, zero));
    }
#else
    for (uint32_t g = 0; g < ng; g++) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t k = 0; k < k1; k++) {
            const float *xr = rows + (size_t)k * d + g * 4u;
            const float *wp = packed + (size_t)(g * k1 + k) * 16u;
            for (uint32_t i = 0; i < 4u; i++) {
                float xv = xr[i];
                a0 += xv * wp[i * 4u + 0u];
                a1 += xv * wp[i * 4u + 1u];
                a2 += xv * wp[i * 4u + 2u];
                a3 += xv * wp[i * 4u + 3u];
            }
        }
        out[g * 4u + 0u] = a0 > 0.0f ? a0 : 0.0f;
        out[g * 4u + 1u] = a1 > 0.0f ? a1 : 0.0f;
        out[g * 4u + 2u] = a2 > 0.0f ? a2 : 0.0f;
        out[g * 4u + 3u] = a3 > 0.0f ? a3 : 0.0f;
    }
#endif
}

static void dec_conv2_pre(const tasr_decoder_t *dec, const uint32_t *ctx_tail, float *dw, float *last_h1)
{
    uint32_t d = dec->cfg.dec_dim;
    uint32_t c = dec->cfg.context;
    uint32_t k2 = dec->k2;
    uint32_t k1 = dec->k1;
    float rows[16 * 512];
    float h1[16 * 512];
    for (uint32_t i = 0; i < c; i++) dec_emb_row(dec, ctx_tail[i], rows + (size_t)i * d);
    for (uint32_t t = 0; t < k2; t++) {
        dec_conv_g4(dec->dec_conv_packed, rows + (size_t)t * d, d, k1, h1 + (size_t)t * d);
    }
    for (uint32_t o = 0; o < d; o++) {
        float acc = dec->c2_dw_b[o];
        for (uint32_t t = 0; t < k2; t++) acc += dec->c2_dw_w[(size_t)o * k2 + t] * h1[(size_t)t * d + o];
        dw[o] = acc;
    }
    memcpy(last_h1, h1 + (size_t)(k2 - 1u) * d, d * sizeof(float));
}

static void dec_decoder_y(const tasr_decoder_t *dec, const uint32_t *ctx_tail, float *y)
{
    uint32_t d = dec->cfg.dec_dim;
    uint32_t c = dec->cfg.context;
    if (dec->has_conv2) {
        float dw[512], vg[512], mid[256], res[512];
        dec_conv2_pre(dec, ctx_tail, dw, y);
        lin_apply_dec(&dec->c2_in, dw, 1u, dec->dec_mode, vg);
        uint32_t half = d >> 1;
        for (uint32_t j = 0; j < half; j++) {
            float g = vg[half + j];
            mid[j] = vg[j] * (g / (1.0f + expf(-g)));
        }
        lin_apply_dec(&dec->c2_out, mid, 1u, dec->dec_mode, res);
        for (uint32_t o = 0; o < d; o++) y[o] += dec->c2_gate * res[o];
        return;
    }
    float rows[16 * 512];
    for (uint32_t i = 0; i < c; i++) dec_emb_row(dec, ctx_tail[i], rows + (size_t)i * d);
    dec_conv_g4(dec->dec_conv_packed, rows, d, c, y);
}

static void lstm_step_one(const tasr_decoder_t *dec, const float *x, float *h, float *c)
{
    uint32_t H = dec->lstm_hidden;
    float g_stack[4 * 512], r_stack[4 * 512];
    float *g = (H <= 512u) ? g_stack : malloc(4u * H * sizeof(float));
    float *r = (H <= 512u) ? r_stack : malloc(4u * H * sizeof(float));
    lin_apply_dec(&dec->lstm_ih, x, 1u, dec->dec_mode, g);
    lin_apply_dec(&dec->lstm_hh, h, 1u, dec->dec_mode, r);
    for (uint32_t j = 0; j < H; j++) {
        float ig = 1.0f / (1.0f + expf(-(g[j] + r[j])));
        float fg = 1.0f / (1.0f + expf(-(g[H + j] + r[H + j])));
        float gg = tanhf(g[2u * H + j] + r[2u * H + j]);
        float og = 1.0f / (1.0f + expf(-(g[3u * H + j] + r[3u * H + j])));
        c[j] = fg * c[j] + ig * gg;
        h[j] = og * tanhf(c[j]);
    }
    if (g != g_stack) free(g);
    if (r != r_stack) free(r);
}

typedef struct {
    uint32_t ctx[16];
    float out[512];
    float h_in[512];
    float c_in[512];
    float *h_ext;
    float *c_ext;
    uint32_t lang;
    uint32_t skip;
    uint32_t run;
} dec_state_t;

static inline float *dec_h(dec_state_t *st) { return st->h_ext ? st->h_ext : st->h_in; }
static inline float *dec_c(dec_state_t *st) { return st->c_ext ? st->c_ext : st->c_in; }

static void dec_state_compute_out(const tasr_decoder_t *dec, dec_state_t *st)
{
    uint32_t d = dec->cfg.dec_dim;
    float y[512];
    dec_decoder_y(dec, st->ctx, y);
    if (dec->has_lstm) {
        float p[512];
        lin_apply_dec(&dec->lstm_proj, dec_h(st), 1u, dec->dec_mode, p);
        for (uint32_t i = 0; i < d; i++) y[i] += dec->lstm_gate * p[i];
    }
    if (dec->lang_dec) {
        const float *lv = dec->lang_dec + (size_t)st->lang * d;
        for (uint32_t i = 0; i < d; i++) y[i] += lv[i];
    }
    lin_apply_dec(&dec->joiner_dec, y, 1u, dec->dec_mode, st->out);
}

static void dec_state_init(const tasr_decoder_t *dec, uint32_t lang, dec_state_t *st)
{
    memset(st, 0, sizeof(*st));
    st->lang = lang;
    if (dec->has_lstm) {
        if (dec->lstm_hidden > 512u) {
            st->h_ext = calloc(dec->lstm_hidden, sizeof(float));
            st->c_ext = calloc(dec->lstm_hidden, sizeof(float));
        }
        float emb0[512];
        dec_emb_row(dec, 0u, emb0);
        lstm_step_one(dec, emb0, dec_h(st), dec_c(st));
    }
    dec_state_compute_out(dec, st);
}

static void dec_state_clone(const tasr_decoder_t *dec, const dec_state_t *src, dec_state_t *dst)
{
    memcpy(dst->ctx, src->ctx, sizeof(dst->ctx));
    memcpy(dst->out, src->out, sizeof(dst->out));
    dst->lang = src->lang;
    dst->skip = src->skip;
    dst->run = src->run;
    dst->h_ext = NULL;
    dst->c_ext = NULL;
    if (dec->has_lstm) {
        const float *sh = src->h_ext ? src->h_ext : src->h_in;
        const float *sc = src->c_ext ? src->c_ext : src->c_in;
        if (dec->lstm_hidden > 512u) {
            dst->h_ext = malloc(dec->lstm_hidden * sizeof(float));
            dst->c_ext = malloc(dec->lstm_hidden * sizeof(float));
        }
        memcpy(dec_h(dst), sh, dec->lstm_hidden * sizeof(float));
        memcpy(dec_c(dst), sc, dec->lstm_hidden * sizeof(float));
    }
}

static void dec_state_free(dec_state_t *st)
{
    free(st->h_ext);
    free(st->c_ext);
    st->h_ext = NULL;
    st->c_ext = NULL;
}

static void dec_state_push_ctx(dec_state_t *st, uint32_t c_len, uint32_t tok)
{
    for (uint32_t i = 0; i + 1u < c_len; i++) st->ctx[i] = st->ctx[i + 1u];
    st->ctx[c_len - 1u] = tok;
}

static void dec_state_advance(const tasr_decoder_t *dec, dec_state_t *st, uint32_t tok)
{
    dec_state_push_ctx(st, dec->cfg.context, tok);
    if (dec->has_lstm) {
        float emb[512];
        dec_emb_row(dec, tok, emb);
        lstm_step_one(dec, emb, dec_h(st), dec_c(st));
    }
    dec_state_compute_out(dec, st);
}

#define IH_CACHE_SLOTS 256u

typedef struct {
    uint32_t ids[IH_CACHE_SLOTS];
    float *rows[IH_CACHE_SLOTS];
} ih_cache_t;

static void ih_cache_free(ih_cache_t *c)
{
    for (uint32_t i = 0; i < IH_CACHE_SLOTS; i++) free(c->rows[i]);
    memset(c, 0, sizeof(*c));
}

static inline const float *ih_cache_get(const ih_cache_t *c, uint32_t id)
{
    uint32_t slot = id & (IH_CACHE_SLOTS - 1u);
    return (c->rows[slot] && c->ids[slot] == id) ? c->rows[slot] : NULL;
}

static void ih_cache_put(ih_cache_t *c, uint32_t id, const float *row, uint32_t len)
{
    uint32_t slot = id & (IH_CACHE_SLOTS - 1u);
    if (!c->rows[slot]) c->rows[slot] = malloc(len * sizeof(float));
    c->ids[slot] = id;
    memcpy(c->rows[slot], row, len * sizeof(float));
}

static void dec_advance_batch(const tasr_decoder_t *dec, dec_state_t **decs, const uint32_t *ids,
                              uint32_t n, ih_cache_t *ihc)
{
    if (n == 0u) return;
    uint32_t d = dec->cfg.dec_dim;
    uint32_t jd = dec->cfg.joiner_dim;
    float ys_s[16 * 512], outs_s[16 * 512];
    float *ys = ((size_t)n * d <= 16u * 512u) ? ys_s : malloc((size_t)n * d * sizeof(float));
    if (dec->has_conv2) {
        float dws_s[16 * 512], vg_s[16 * 512], mids_s[16 * 256], res_s[16 * 512];
        float *dws = ((size_t)n * d <= 16u * 512u) ? dws_s : malloc((size_t)n * d * sizeof(float));
        for (uint32_t b = 0; b < n; b++) {
            dec_state_push_ctx(decs[b], dec->cfg.context, ids[b]);
            dec_conv2_pre(dec, decs[b]->ctx, dws + (size_t)b * d, ys + (size_t)b * d);
        }
        float *vg = ((size_t)n * d <= 16u * 512u) ? vg_s : malloc((size_t)n * d * sizeof(float));
        lin_apply_dec(&dec->c2_in, dws, n, dec->dec_mode, vg);
        uint32_t half = d >> 1;
        float *mids = ((size_t)n * half <= 16u * 256u) ? mids_s : malloc((size_t)n * half * sizeof(float));
        for (uint32_t b = 0; b < n; b++) {
            const float *vgr = vg + (size_t)b * d;
            float *mr = mids + (size_t)b * half;
            for (uint32_t j = 0; j < half; j++) {
                float g = vgr[half + j];
                mr[j] = vgr[j] * (g / (1.0f + expf(-g)));
            }
        }
        float *res = ((size_t)n * d <= 16u * 512u) ? res_s : malloc((size_t)n * d * sizeof(float));
        lin_apply_dec(&dec->c2_out, mids, n, dec->dec_mode, res);
        for (size_t i = 0; i < (size_t)n * d; i++) ys[i] += dec->c2_gate * res[i];
        if (dws != dws_s) free(dws);
        if (vg != vg_s) free(vg);
        if (mids != mids_s) free(mids);
        if (res != res_s) free(res);
    } else {
        for (uint32_t b = 0; b < n; b++) {
            dec_state_push_ctx(decs[b], dec->cfg.context, ids[b]);
            dec_decoder_y(dec, decs[b]->ctx, ys + (size_t)b * d);
        }
    }

    if (dec->has_lstm) {
        uint32_t H = dec->lstm_hidden;
        float hp_s[16 * 512], g_s[16 * 2048], r_s[16 * 2048], p_s[16 * 512];
        float *hp = ((size_t)n * H <= 16u * 512u) ? hp_s : malloc((size_t)n * H * sizeof(float));
        for (uint32_t b = 0; b < n; b++) memcpy(hp + (size_t)b * H, dec_h(decs[b]), H * sizeof(float));
        float *g = ((size_t)n * 4u * H <= 16u * 2048u) ? g_s : malloc((size_t)n * 4u * H * sizeof(float));
        uint8_t hit[16];
        uint32_t new_ids[16];
        uint32_t n_new = 0;
        for (uint32_t b = 0; b < n; b++) {
            const float *cached = ih_cache_get(ihc, ids[b]);
            if (cached) {
                memcpy(g + (size_t)b * 4u * H, cached, 4u * H * sizeof(float));
                hit[b] = 1u;
            } else {
                hit[b] = 0u;
                int dup = 0;
                for (uint32_t j = 0; j < n_new; j++) if (new_ids[j] == ids[b]) { dup = 1; break; }
                if (!dup && n_new < 16u) new_ids[n_new++] = ids[b];
            }
        }
        if (n_new > 0u) {
            float ex_s[16 * 512], gi_s[16 * 2048];
            float *ex = ((size_t)n_new * d <= 16u * 512u) ? ex_s : malloc((size_t)n_new * d * sizeof(float));
            for (uint32_t j = 0; j < n_new; j++) dec_emb_row(dec, new_ids[j], ex + (size_t)j * d);
            float *gi = ((size_t)n_new * 4u * H <= 16u * 2048u) ? gi_s : malloc((size_t)n_new * 4u * H * sizeof(float));
            lin_apply_dec(&dec->lstm_ih, ex, n_new, dec->dec_mode, gi);
            if (ex != ex_s) free(ex);
            for (uint32_t b = 0; b < n; b++) {
                if (!hit[b]) {
                    for (uint32_t j = 0; j < n_new; j++) {
                        if (new_ids[j] == ids[b]) {
                            memcpy(g + (size_t)b * 4u * H, gi + (size_t)j * 4u * H, 4u * H * sizeof(float));
                            break;
                        }
                    }
                }
            }
            for (uint32_t j = 0; j < n_new; j++) ih_cache_put(ihc, new_ids[j], gi + (size_t)j * 4u * H, 4u * H);
            if (gi != gi_s) free(gi);
        }
        float *r = ((size_t)n * 4u * H <= 16u * 2048u) ? r_s : malloc((size_t)n * 4u * H * sizeof(float));
        lin_apply_dec(&dec->lstm_hh, hp, n, dec->dec_mode, r);
        for (size_t i = 0; i < (size_t)n * 4u * H; i++) g[i] += r[i];
        for (uint32_t b = 0; b < n; b++) {
            const float *gb = g + (size_t)b * 4u * H;
            float *ch = dec_c(decs[b]);
            float *hh = dec_h(decs[b]);
#if defined(__aarch64__) && defined(__ARM_NEON)
            uint32_t j = 0;
            for (; j + 4u <= H; j += 4u) {
                float32x4_t ig = fast_sigmoid4_neon(vld1q_f32(gb + j));
                float32x4_t fg = fast_sigmoid4_neon(vld1q_f32(gb + H + j));
                float32x4_t gg = fast_tanh4_neon(vld1q_f32(gb + 2u * H + j));
                float32x4_t og = fast_sigmoid4_neon(vld1q_f32(gb + 3u * H + j));
                float32x4_t cv = vfmaq_f32(vmulq_f32(fg, vld1q_f32(ch + j)), ig, gg);
                float32x4_t hv = vmulq_f32(og, fast_tanh4_neon(cv));
                vst1q_f32(ch + j, cv);
                vst1q_f32(hh + j, hv);
            }
            for (; j < H; j++) {
                float ig = 1.0f / (1.0f + expf(-gb[j]));
                float fg = 1.0f / (1.0f + expf(-gb[H + j]));
                float gg = tanhf(gb[2u * H + j]);
                float og = 1.0f / (1.0f + expf(-gb[3u * H + j]));
                ch[j] = fg * ch[j] + ig * gg;
                hh[j] = og * tanhf(ch[j]);
            }
#else
            for (uint32_t j = 0; j < H; j++) {
                float ig = 1.0f / (1.0f + expf(-gb[j]));
                float fg = 1.0f / (1.0f + expf(-gb[H + j]));
                float gg = tanhf(gb[2u * H + j]);
                float og = 1.0f / (1.0f + expf(-gb[3u * H + j]));
                ch[j] = fg * ch[j] + ig * gg;
                hh[j] = og * tanhf(ch[j]);
            }
#endif
            memcpy(hp + (size_t)b * H, hh, H * sizeof(float));
        }
        float *p = ((size_t)n * d <= 16u * 512u) ? p_s : malloc((size_t)n * d * sizeof(float));
        lin_apply_dec(&dec->lstm_proj, hp, n, dec->dec_mode, p);
        for (size_t i = 0; i < (size_t)n * d; i++) ys[i] += dec->lstm_gate * p[i];
        if (hp != hp_s) free(hp);
        if (g != g_s) free(g);
        if (r != r_s) free(r);
        if (p != p_s) free(p);
    }

    if (dec->lang_dec) {
        for (uint32_t b = 0; b < n; b++) {
            const float *lv = dec->lang_dec + (size_t)decs[b]->lang * d;
            float *yr = ys + (size_t)b * d;
            for (uint32_t i = 0; i < d; i++) yr[i] += lv[i];
        }
    }

    float *outs = ((size_t)n * jd <= 16u * 512u) ? outs_s : malloc((size_t)n * jd * sizeof(float));
    lin_apply_dec(&dec->joiner_dec, ys, n, dec->dec_mode, outs);
    for (uint32_t b = 0; b < n; b++) memcpy(decs[b]->out, outs + (size_t)b * jd, jd * sizeof(float));
    if (outs != outs_s) free(outs);
    if (ys != ys_s) free(ys);
}

static float log_sum_exp_f32(const float *v, uint32_t n, float m)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t vm = vdupq_n_f32(m);
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        s0 = vaddq_f32(s0, fast_exp4_neon(vsubq_f32(vld1q_f32(v + i), vm)));
        s1 = vaddq_f32(s1, fast_exp4_neon(vsubq_f32(vld1q_f32(v + i + 4u), vm)));
    }
    double s = (double)vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < n; i++) s += exp((double)(v[i] - m));
    return m + (float)log(s);
#else
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) s += exp((double)(v[i] - m));
    return m + (float)log(s);
#endif
}

static float max_f32_arr(const float *v, uint32_t n)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    uint32_t i = 0;
    float m = v[0];
    if (n >= 8u) {
        float32x4_t m0 = vld1q_f32(v);
        float32x4_t m1 = vld1q_f32(v + 4u);
        for (i = 8u; i + 8u <= n; i += 8u) {
            m0 = vmaxq_f32(m0, vld1q_f32(v + i));
            m1 = vmaxq_f32(m1, vld1q_f32(v + i + 4u));
        }
        m = vmaxvq_f32(vmaxq_f32(m0, m1));
    }
    for (; i < n; i++) if (v[i] > m) m = v[i];
    return m;
#else
    float m = v[0];
    for (uint32_t i = 1u; i < n; i++) if (v[i] > m) m = v[i];
    return m;
#endif
}

static void joint_tanh_rows(const float *ep_row, dec_state_t *const *decs, uint32_t nh, uint32_t jd, float *out)
{
#if defined(__aarch64__) && defined(__ARM_NEON)
    for (uint32_t b = 0; b < nh; b++) {
        float *hr = out + (size_t)b * jd;
        const float *dr = decs[b]->out;
        uint32_t j = 0;
        for (; j + 4u <= jd; j += 4u) {
            vst1q_f32(hr + j, fast_tanh4_neon(vaddq_f32(vld1q_f32(ep_row + j), vld1q_f32(dr + j))));
        }
        for (; j < jd; j++) hr[j] = tanhf(ep_row[j] + dr[j]);
    }
#else
    for (uint32_t b = 0; b < nh; b++) {
        float *hr = out + (size_t)b * jd;
        const float *dr = decs[b]->out;
        for (uint32_t j = 0; j < jd; j++) hr[j] = tanhf(ep_row[j] + dr[j]);
    }
#endif
}

typedef struct {
    int32_t prev;
    tasr_token_t tok;
} tok_node_t;

typedef struct {
    tok_node_t *nodes;
    uint32_t n;
    uint32_t cap;
} tok_arena_t;

static int32_t arena_push(tok_arena_t *a, int32_t prev, tasr_token_t tk)
{
    if (a->n == a->cap) {
        uint32_t nc = a->cap ? a->cap * 2u : 4096u;
        a->nodes = realloc(a->nodes, nc * sizeof(tok_node_t));
        a->cap = nc;
    }
    int32_t idx = (int32_t)a->n;
    a->nodes[a->n].prev = prev;
    a->nodes[a->n].tok = tk;
    a->n++;
    return idx;
}

typedef struct {
    dec_state_t *states;
    uint32_t *refcnt;
    uint32_t *free_ids;
    uint32_t n_alloc;
    uint32_t cap;
    uint32_t n_free;
} dec_pool_t;

static uint32_t pool_alloc(dec_pool_t *p)
{
    if (p->n_free > 0u) {
        uint32_t id = p->free_ids[--p->n_free];
        p->refcnt[id] = 1u;
        return id;
    }
    if (p->n_alloc == p->cap) {
        uint32_t nc = p->cap ? p->cap * 2u : 64u;
        p->states = realloc(p->states, nc * sizeof(dec_state_t));
        p->refcnt = realloc(p->refcnt, nc * sizeof(uint32_t));
        p->free_ids = realloc(p->free_ids, nc * sizeof(uint32_t));
        p->cap = nc;
    }
    uint32_t id = p->n_alloc++;
    memset(&p->states[id], 0, sizeof(dec_state_t));
    p->refcnt[id] = 1u;
    return id;
}

static inline void pool_retain(dec_pool_t *p, uint32_t id)
{
    p->refcnt[id]++;
}

static inline void pool_release(dec_pool_t *p, uint32_t id)
{
    if (--p->refcnt[id] == 0u) {
        dec_state_free(&p->states[id]);
        p->free_ids[p->n_free++] = id;
    }
}

static uint32_t pool_make_unique(dec_pool_t *p, const tasr_decoder_t *dec, uint32_t id)
{
    if (p->refcnt[id] == 1u) return id;
    uint32_t nid = pool_alloc(p);
    dec_state_clone(dec, &p->states[id], &p->states[nid]);
    pool_release(p, id);
    return nid;
}

static void pool_free(dec_pool_t *p)
{
    for (uint32_t i = 0; i < p->n_alloc; i++) {
        if (p->refcnt[i] > 0u) dec_state_free(&p->states[i]);
    }
    free(p->states);
    free(p->refcnt);
    free(p->free_ids);
    memset(p, 0, sizeof(*p));
}

typedef struct {
    uint32_t state_id;
    int32_t tok_tail;
    uint32_t n_toks;
    uint32_t pending;
    float logp;
    uint64_t tok_hash;
} beam_hyp_t;

static int hyp_same(const tok_arena_t *ar, const beam_hyp_t *a, const beam_hyp_t *b)
{
    if (a->n_toks != b->n_toks || a->tok_hash != b->tok_hash) return 0;
    int32_t pa = a->tok_tail, pb = b->tok_tail;
    while (pa >= 0 && pb >= 0) {
        if (pa == pb) return 1;
        if (ar->nodes[pa].tok.id != ar->nodes[pb].tok.id) return 0;
        pa = ar->nodes[pa].prev;
        pb = ar->nodes[pb].prev;
    }
    return pa == pb;
}

typedef struct {
    beam_hyp_t *items;
    uint32_t n;
    uint32_t cap;
} hyp_vec_t;

static void hvec_push_merge(dec_pool_t *pool, const tok_arena_t *ar, hyp_vec_t *v, beam_hyp_t hy)
{
    for (uint32_t i = 0; i < v->n; i++) {
        if (hyp_same(ar, &v->items[i], &hy)) {
            float a = v->items[i].logp > hy.logp ? v->items[i].logp : hy.logp;
            float b = v->items[i].logp < hy.logp ? v->items[i].logp : hy.logp;
            v->items[i].logp = a + logf(1.0f + expf(b - a));
            pool_release(pool, hy.state_id);
            return;
        }
    }
    if (v->n == v->cap) {
        uint32_t nc = v->cap ? v->cap * 2u : 8u;
        v->items = realloc(v->items, nc * sizeof(beam_hyp_t));
        v->cap = nc;
    }
    v->items[v->n++] = hy;
}

static void hvec_free(dec_pool_t *pool, hyp_vec_t *v)
{
    for (uint32_t i = 0; i < v->n; i++) pool_release(pool, v->items[i].state_id);
    free(v->items);
    memset(v, 0, sizeof(*v));
}

static uint32_t extract_hyp_toks(const tok_arena_t *ar, const beam_hyp_t *hy, tasr_token_t **out_toks)
{
    if (hy->n_toks == 0u) return 0u;
    tasr_token_t *arr = malloc(hy->n_toks * sizeof(tasr_token_t));
    int32_t p = hy->tok_tail;
    for (int32_t k = (int32_t)hy->n_toks - 1; k >= 0 && p >= 0; k--) {
        arr[k] = ar->nodes[p].tok;
        p = ar->nodes[p].prev;
    }
    *out_toks = arr;
    return hy->n_toks;
}

void tasr_decoder_project_enc(const tasr_decoder_t *dec, const float *enc, uint32_t te, float *out_ep)
{
    lin_apply_dec(&dec->joiner_enc, enc, te, dec->dec_mode, out_ep);
}

uint32_t tasr_decoder_search_ep(const tasr_decoder_t *dec, const float *ep, uint32_t te,
                                uint32_t lang, uint32_t beam,
                                tasr_token_t **out_toks, uint32_t *out_steps)
{
    *out_toks = NULL;
    if (out_steps) *out_steps = 0;
    if (te == 0u || lang >= dec->cfg.n_langs) return 0u;
    uint32_t jd = dec->cfg.joiner_dim;
    const tasr_lang_out_t *lo = &dec->lang_out[lang];
    uint32_t vn = lo->n_ids;
    uint32_t steps = 0;

    if (beam <= 1u) {
        dec_state_t st;
        dec_state_init(dec, lang, &st);
        float *h = malloc(jd * sizeof(float));
        float *logit = malloc(vn * sizeof(float));
        tasr_token_t *toks = NULL;
        uint32_t ntok = 0, ctok = 0;
        if (dec->has_dur) {
            uint32_t dn = dec->dur.N;
            float dl[16];
            uint32_t i = 0;
            while (i < te) {
                dec_state_t *sp[1] = {&st};
                joint_tanh_rows(ep + (size_t)i * jd, sp, 1u, jd, h);
                lin_apply_dec(&lo->out, h, 1u, dec->dec_mode, logit);
                lin_apply_dec(&dec->dur, h, 1u, dec->dec_mode, dl);
                steps++;
                uint32_t best = 0;
                float m = logit[0];
                for (uint32_t k = 1u; k < vn; k++) {
                    if (logit[k] > m) { m = logit[k]; best = k; }
                }
                uint32_t id = lo->ids[best];
                uint32_t d;
                if (id == 0u) {
                    d = 1u;
                    for (uint32_t k = 2u; k < dn; k++) if (dl[k] > dl[d]) d = k;
                    st.run = 0;
                } else {
                    d = 0u;
                    for (uint32_t k = 1u; k < dn; k++) if (dl[k] > dl[d]) d = k;
                    float lse = log_sum_exp_f32(logit, vn, m);
                    if (ntok == ctok) {
                        ctok = ctok ? ctok * 2u : 32u;
                        toks = realloc(toks, ctok * sizeof(tasr_token_t));
                    }
                    toks[ntok++] = (tasr_token_t){id, i, m - lse};
                    dec_state_advance(dec, &st, id);
                    st.run = (d == 0u) ? (st.run + 1u) : 0u;
                    if (st.run >= TASR_TDT_MAX_SYM) { d = 1u; st.run = 0u; }
                }
                i += d;
            }
        } else {
            for (uint32_t i = 0; i < te; i++) {
                for (uint32_t s = 0; s < 3u; s++) {
                    dec_state_t *sp[1] = {&st};
                    joint_tanh_rows(ep + (size_t)i * jd, sp, 1u, jd, h);
                    lin_apply_dec(&lo->out, h, 1u, dec->dec_mode, logit);
                    steps++;
                    uint32_t best = 0;
                    float m = logit[0];
                    for (uint32_t k = 1u; k < vn; k++) {
                        if (logit[k] > m) { m = logit[k]; best = k; }
                    }
                    uint32_t id = lo->ids[best];
                    if (id == 0u) break;
                    float lse = log_sum_exp_f32(logit, vn, m);
                    if (ntok == ctok) {
                        ctok = ctok ? ctok * 2u : 32u;
                        toks = realloc(toks, ctok * sizeof(tasr_token_t));
                    }
                    toks[ntok++] = (tasr_token_t){id, i, m - lse};
                    dec_state_advance(dec, &st, id);
                }
            }
        }
        dec_state_free(&st);
        free(h);
        free(logit);
        *out_toks = toks;
        if (out_steps) *out_steps = steps;
        return ntok;
    }

    if (beam > 16u) beam = 16u;
    ih_cache_t ihc;
    memset(&ihc, 0, sizeof(ihc));
    dec_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    tok_arena_t arena;
    memset(&arena, 0, sizeof(arena));
    float *hrows = malloc((size_t)beam * jd * sizeof(float));
    float *lgall = malloc((size_t)beam * vn * sizeof(float));

    if (dec->has_dur) {
        uint32_t dn = dec->dur.N;
        float *ldall = malloc((size_t)beam * dn * sizeof(float));
        float ld[16];
        hyp_vec_t *buckets = calloc(te, sizeof(hyp_vec_t));
        hyp_vec_t done;
        memset(&done, 0, sizeof(done));
        uint32_t sid0 = pool_alloc(&pool);
        dec_state_init(dec, lang, &pool.states[sid0]);
        beam_hyp_t h0 = {sid0, -1, 0u, 0u, 0.0f, 0ull};
        hvec_push_merge(&pool, &arena, &buckets[0], h0);

        for (uint32_t i = 0; i < te; i++) {
            hyp_vec_t cur = buckets[i];
            memset(&buckets[i], 0, sizeof(hyp_vec_t));
            for (uint32_t rnd = 0; rnd <= TASR_TDT_MAX_SYM; rnd++) {
                if (cur.n == 0u) break;
                uint32_t keep = cur.n < beam ? cur.n : beam;
                for (uint32_t j = 0; j < keep; j++) {
                    uint32_t best = j;
                    for (uint32_t m = j + 1u; m < cur.n; m++) {
                        if (cur.items[m].logp > cur.items[best].logp) best = m;
                    }
                    if (best != j) {
                        beam_hyp_t tmp = cur.items[j];
                        cur.items[j] = cur.items[best];
                        cur.items[best] = tmp;
                    }
                }
                for (uint32_t j = keep; j < cur.n; j++) pool_release(&pool, cur.items[j].state_id);
                cur.n = keep;

                uint32_t p_sids[16];
                uint32_t pids[16];
                uint32_t npend = 0;
                for (uint32_t j = 0; j < cur.n; j++) {
                    if (cur.items[j].pending) {
                        cur.items[j].pending = 0u;
                        cur.items[j].state_id = pool_make_unique(&pool, dec, cur.items[j].state_id);
                        p_sids[npend] = cur.items[j].state_id;
                        pids[npend] = arena.nodes[cur.items[j].tok_tail].tok.id;
                        npend++;
                    }
                }
                if (npend > 0u) {
                    dec_state_t *pdecs[16];
                    for (uint32_t j = 0; j < npend; j++) pdecs[j] = &pool.states[p_sids[j]];
                    dec_advance_batch(dec, pdecs, pids, npend, &ihc);
                }

                dec_state_t *ade[16];
                for (uint32_t j = 0; j < cur.n; j++) ade[j] = &pool.states[cur.items[j].state_id];
                joint_tanh_rows(ep + (size_t)i * jd, ade, cur.n, jd, hrows);
                lin_apply_dec(&lo->out, hrows, cur.n, dec->dec_mode, lgall);
                lin_apply_dec(&dec->dur, hrows, cur.n, dec->dec_mode, ldall);
                steps++;

                hyp_vec_t stay;
                memset(&stay, 0, sizeof(stay));
                for (uint32_t hi = 0; hi < cur.n; hi++) {
                    const float *lgr = lgall + (size_t)hi * vn;
                    float mg = max_f32_arr(lgr, vn);
                    float lseg = log_sum_exp_f32(lgr, vn, mg);

                    const float *ldr = ldall + (size_t)hi * dn;
                    float md = ldr[0];
                    for (uint32_t k = 1u; k < dn; k++) if (ldr[k] > md) md = ldr[k];
                    float lsed = log_sum_exp_f32(ldr, dn, md);
                    for (uint32_t k = 0; k < dn; k++) ld[k] = ldr[k] - lsed;

                    uint32_t top_idx[16];
                    float top_val[16];
                    uint32_t ntop = 0;
                    uint32_t kk = beam < vn ? beam : vn;
                    float thresh = -1e30f;
                    for (uint32_t k = 0; k < vn; k++) {
                        float val = lgr[k];
                        if (val > thresh) {
                            uint32_t pos = ntop;
                            while (pos > 0u && val > top_val[pos - 1u]) pos--;
                            uint32_t end_p = ntop < kk ? ntop : (kk - 1u);
                            for (uint32_t m = end_p; m > pos; m--) {
                                top_val[m] = top_val[m - 1u];
                                top_idx[m] = top_idx[m - 1u];
                            }
                            top_val[pos] = val;
                            top_idx[pos] = k;
                            if (ntop < kk) ntop++;
                            if (ntop == kk) thresh = top_val[kk - 1u];
                        }
                    }
                    for (uint32_t t = 0; t < ntop; t++) top_val[t] -= lseg;

                    float cand_sc[16];
                    uint32_t cand_k[16], cand_d[16];
                    float cand_lp[16];
                    uint32_t ncand = 0;
                    for (uint32_t t = 0; t < ntop; t++) {
                        uint32_t k = top_idx[t];
                        for (uint32_t d = 0; d < dn; d++) {
                            if (lo->ids[k] == 0u && d == 0u) continue;
                            float sc = cur.items[hi].logp + top_val[t] + ld[d];
                            if (ncand < beam || sc > cand_sc[ncand - 1u]) {
                                uint32_t pos = ncand;
                                while (pos > 0u && sc > cand_sc[pos - 1u]) pos--;
                                uint32_t end_p = ncand < beam ? ncand : (beam - 1u);
                                for (uint32_t m = end_p; m > pos; m--) {
                                    cand_sc[m] = cand_sc[m - 1u];
                                    cand_k[m] = cand_k[m - 1u];
                                    cand_d[m] = cand_d[m - 1u];
                                    cand_lp[m] = cand_lp[m - 1u];
                                }
                                cand_sc[pos] = sc;
                                cand_k[pos] = k;
                                cand_d[pos] = d;
                                cand_lp[pos] = top_val[t];
                                if (ncand < beam) ncand++;
                            }
                        }
                    }

                    for (uint32_t c = 0; c < ncand; c++) {
                        uint32_t k = cand_k[c];
                        uint32_t d = cand_d[c];
                        uint32_t id = lo->ids[k];
                        beam_hyp_t nh = cur.items[hi];
                        pool_retain(&pool, nh.state_id);
                        nh.logp = cand_sc[c];
                        if (id != 0u) {
                            nh.tok_tail = arena_push(&arena, nh.tok_tail, (tasr_token_t){id, i, cand_lp[c]});
                            nh.n_toks++;
                            nh.tok_hash = (nh.tok_hash ^ (uint64_t)id) * 1099511628211ull;
                            nh.pending = 1u;
                        }
                        if (d == 0u) hvec_push_merge(&pool, &arena, &stay, nh);
                        else if (i + d >= te) hvec_push_merge(&pool, &arena, &done, nh);
                        else hvec_push_merge(&pool, &arena, &buckets[i + d], nh);
                    }
                }
                hvec_free(&pool, &cur);
                cur = stay;
            }
            for (uint32_t j = 0; j < cur.n; j++) {
                beam_hyp_t hy = cur.items[j];
                if (hy.pending) {
                    uint32_t id = (hy.tok_tail >= 0) ? arena.nodes[hy.tok_tail].tok.id : 0u;
                    hy.state_id = pool_make_unique(&pool, dec, hy.state_id);
                    dec_state_advance(dec, &pool.states[hy.state_id], id);
                    hy.pending = 0u;
                }
                if (i + 1u >= te) hvec_push_merge(&pool, &arena, &done, hy);
                else hvec_push_merge(&pool, &arena, &buckets[i + 1u], hy);
            }
            free(cur.items);
        }
        uint32_t best_i = 0;
        for (uint32_t j = 1u; j < done.n; j++) {
            if (done.items[j].logp > done.items[best_i].logp) best_i = j;
        }
        uint32_t out_n = (done.n > 0u) ? extract_hyp_toks(&arena, &done.items[best_i], out_toks) : 0u;
        hvec_free(&pool, &done);
        free(buckets);
        free(ldall);
        free(hrows);
        free(lgall);
        pool_free(&pool);
        free(arena.nodes);
        ih_cache_free(&ihc);
        if (out_steps) *out_steps = steps;
        return out_n;
    }

    hyp_vec_t hyps;
    memset(&hyps, 0, sizeof(hyps));
    uint32_t sid0 = pool_alloc(&pool);
    dec_state_init(dec, lang, &pool.states[sid0]);
    beam_hyp_t h0 = {sid0, -1, 0u, 0u, 0.0f, 0ull};
    hvec_push_merge(&pool, &arena, &hyps, h0);

    for (uint32_t i = 0; i < te; i++) {
        dec_state_t *ade[16];
        for (uint32_t j = 0; j < hyps.n; j++) ade[j] = &pool.states[hyps.items[j].state_id];
        joint_tanh_rows(ep + (size_t)i * jd, ade, hyps.n, jd, hrows);
        lin_apply_dec(&lo->out, hrows, hyps.n, dec->dec_mode, lgall);
        steps++;

        float cand_sc[16], cand_lp[16];
        uint32_t cand_hi[16], cand_k[16];
        uint32_t ncand = 0;
        for (uint32_t hi = 0; hi < hyps.n; hi++) {
            const float *lgr = lgall + (size_t)hi * vn;
            float mg = max_f32_arr(lgr, vn);
            float lseg = log_sum_exp_f32(lgr, vn, mg);
            float base_lp = hyps.items[hi].logp - lseg;
            float thresh = (ncand == beam) ? (cand_sc[beam - 1u] - base_lp) : -1e30f;
            for (uint32_t k = 0; k < vn; k++) {
                float val = lgr[k];
                if (val > thresh) {
                    float lp = val - lseg;
                    float sc = hyps.items[hi].logp + lp;
                    uint32_t pos = ncand;
                    while (pos > 0u && sc > cand_sc[pos - 1u]) pos--;
                    uint32_t end_p = ncand < beam ? ncand : (beam - 1u);
                    for (uint32_t m = end_p; m > pos; m--) {
                        cand_sc[m] = cand_sc[m - 1u];
                        cand_lp[m] = cand_lp[m - 1u];
                        cand_hi[m] = cand_hi[m - 1u];
                        cand_k[m] = cand_k[m - 1u];
                    }
                    cand_sc[pos] = sc;
                    cand_lp[pos] = lp;
                    cand_hi[pos] = hi;
                    cand_k[pos] = k;
                    if (ncand < beam) ncand++;
                    if (ncand == beam) thresh = cand_sc[beam - 1u] - base_lp;
                }
            }
        }
        hyp_vec_t next;
        memset(&next, 0, sizeof(next));
        for (uint32_t c = 0; c < ncand; c++) {
            uint32_t id = lo->ids[cand_k[c]];
            beam_hyp_t nh = hyps.items[cand_hi[c]];
            pool_retain(&pool, nh.state_id);
            nh.logp = cand_sc[c];
            if (id != 0u) {
                nh.tok_tail = arena_push(&arena, nh.tok_tail, (tasr_token_t){id, i, cand_lp[c]});
                nh.n_toks++;
                nh.tok_hash = (nh.tok_hash ^ (uint64_t)id) * 1099511628211ull;
                nh.pending = 1u;
            }
            hvec_push_merge(&pool, &arena, &next, nh);
        }
        hvec_free(&pool, &hyps);
        uint32_t p_sids[16];
        uint32_t pids[16];
        uint32_t npend = 0;
        for (uint32_t j = 0; j < next.n; j++) {
            if (next.items[j].pending) {
                next.items[j].pending = 0u;
                next.items[j].state_id = pool_make_unique(&pool, dec, next.items[j].state_id);
                p_sids[npend] = next.items[j].state_id;
                pids[npend] = arena.nodes[next.items[j].tok_tail].tok.id;
                npend++;
            }
        }
        if (npend > 0u) {
            dec_state_t *pdecs[16];
            for (uint32_t j = 0; j < npend; j++) pdecs[j] = &pool.states[p_sids[j]];
            dec_advance_batch(dec, pdecs, pids, npend, &ihc);
        }
        hyps = next;
    }

    uint32_t best_i = 0;
    for (uint32_t j = 1u; j < hyps.n; j++) {
        if (hyps.items[j].logp > hyps.items[best_i].logp) best_i = j;
    }
    uint32_t out_n = (hyps.n > 0u) ? extract_hyp_toks(&arena, &hyps.items[best_i], out_toks) : 0u;
    hvec_free(&pool, &hyps);
    free(hrows);
    free(lgall);
    pool_free(&pool);
    free(arena.nodes);
    ih_cache_free(&ihc);
    if (out_steps) *out_steps = steps;
    return out_n;
}

static float gelu_exact(float v)
{
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

static float eou_prob_from_y(const tasr_decoder_t *dec, const float *enc, uint32_t te, const float *y)
{
    uint32_t valid = te < TASR_HEAD_K ? te : TASR_HEAD_K;
    uint32_t ed = dec->cfg.enc_dim;
    uint32_t hd = dec->eou_e.N;
    float *h = malloc((size_t)valid * hd * sizeof(float));
    matmul_f32_nt(enc + (size_t)(te - valid) * ed, valid, dec->eou_e.w_f32, hd, ed, dec->eou_e.b, h);
    for (uint32_t i = 0; i < valid * hd; i++) h[i] = gelu_exact(h[i]);
    for (uint32_t i = 0; i < valid; i++) {
        const float *p = dec->eou_pos + (size_t)(TASR_HEAD_K - valid + i) * hd;
        float *hr = h + (size_t)i * hd;
        for (uint32_t j = 0; j < hd; j++) hr[j] += p[j];
    }
    float sc[TASR_HEAD_K];
    matmul_f32_nt(h, valid, dec->eou_att.w_f32, 1u, hd, dec->eou_att.b, sc);
    float m = sc[0];
    for (uint32_t i = 1u; i < valid; i++) if (sc[i] > m) m = sc[i];
    float wts[TASR_HEAD_K], z = 0.0f;
    for (uint32_t i = 0; i < valid; i++) { wts[i] = expf(sc[i] - m); z += wts[i]; }
    float *x = calloc(2u * hd + dec->eou_d.N, sizeof(float));
    for (uint32_t i = 0; i < valid; i++) {
        float w = wts[i] / z;
        const float *hr = h + (size_t)i * hd;
        for (uint32_t j = 0; j < hd; j++) x[j] += w * hr[j];
    }
    memcpy(x + hd, h + (size_t)(valid - 1u) * hd, hd * sizeof(float));
    free(h);
    matmul_f32_nt(y, 1u, dec->eou_d.w_f32, dec->eou_d.N, dec->cfg.dec_dim, dec->eou_d.b, x + 2u * hd);
    for (uint32_t i = 0; i < dec->eou_d.N; i++) x[2u * hd + i] = gelu_exact(x[2u * hd + i]);
    float *y0 = malloc(dec->eou_out0.N * sizeof(float));
    matmul_f32_nt(x, 1u, dec->eou_out0.w_f32, dec->eou_out0.N, 2u * hd + dec->eou_d.N, dec->eou_out0.b, y0);
    for (uint32_t i = 0; i < dec->eou_out0.N; i++) y0[i] = gelu_exact(y0[i]);
    float out_v = 0.0f;
    matmul_f32_nt(y0, 1u, dec->eou_out2.w_f32, 1u, dec->eou_out0.N, dec->eou_out2.b, &out_v);
    free(x);
    free(y0);
    return 1.0f / (1.0f + expf(-out_v));
}

float tasr_decoder_eou_prob(const tasr_decoder_t *dec, const float *enc, uint32_t te,
                            const tasr_token_t *toks, uint32_t n_toks)
{
    if (!dec->has_eou || te == 0u) return -1.0f;
    uint32_t c_len = dec->cfg.context;
    uint32_t ctx_tail[16];
    memset(ctx_tail, 0, sizeof(ctx_tail));
    for (uint32_t i = 0; i < n_toks; i++) {
        if (toks[i].id == TASR_EOU_TOKEN) continue;
        for (uint32_t j = 0; j + 1u < c_len; j++) ctx_tail[j] = ctx_tail[j + 1u];
        ctx_tail[c_len - 1u] = toks[i].id;
    }
    float y[512];
    dec_decoder_y(dec, ctx_tail, y);
    if (dec->has_lstm) {
        float *hs = calloc(dec->lstm_hidden, sizeof(float));
        float *cs = calloc(dec->lstm_hidden, sizeof(float));
        float emb[512];
        dec_emb_row(dec, 0u, emb);
        lstm_step_one(dec, emb, hs, cs);
        for (uint32_t i = 0; i < n_toks; i++) {
            if (toks[i].id == TASR_EOU_TOKEN) continue;
            dec_emb_row(dec, toks[i].id, emb);
            lstm_step_one(dec, emb, hs, cs);
        }
        float p[512];
        lin_apply_dec(&dec->lstm_proj, hs, 1u, dec->dec_mode, p);
        for (uint32_t i = 0; i < dec->cfg.dec_dim; i++) y[i] += dec->lstm_gate * p[i];
        free(hs); free(cs);
    }
    return eou_prob_from_y(dec, enc, te, y);
}

float tasr_decoder_greedy_eou(const tasr_decoder_t *dec, const float *enc, const float *ep,
                              uint32_t te, uint32_t lang, uint32_t *out_steps)
{
    if (out_steps) *out_steps = 0;
    if (!dec->has_eou || te == 0u || lang >= dec->cfg.n_langs) return -1.0f;
    uint32_t jd = dec->cfg.joiner_dim;
    const tasr_lang_out_t *lo = &dec->lang_out[lang];
    uint32_t vn = lo->n_ids;
    dec_state_t st;
    dec_state_init(dec, lang, &st);
    float h[512];
    float *logit = malloc(vn * sizeof(float));
    tasr_token_t *toks = NULL;
    uint32_t ntok = 0, ctok = 0, steps = 0;
    int saw_eou_tok = 0;

    if (dec->has_dur) {
        uint32_t dn = dec->dur.N;
        float dl[16];
        uint32_t i = 0;
        while (i < te) {
            dec_state_t *sp[1] = {&st};
            joint_tanh_rows(ep + (size_t)i * jd, sp, 1u, jd, h);
            lin_apply_dec(&lo->out, h, 1u, dec->dec_mode, logit);
            lin_apply_dec(&dec->dur, h, 1u, dec->dec_mode, dl);
            steps++;
            uint32_t best = 0;
            float m = logit[0];
            for (uint32_t k = 1u; k < vn; k++) {
                if (logit[k] > m) { m = logit[k]; best = k; }
            }
            uint32_t id = lo->ids[best];
            uint32_t d;
            if (id == 0u) {
                d = 1u;
                for (uint32_t k = 2u; k < dn; k++) if (dl[k] > dl[d]) d = k;
                st.run = 0;
            } else {
                d = 0u;
                for (uint32_t k = 1u; k < dn; k++) if (dl[k] > dl[d]) d = k;
                if (id == TASR_EOU_TOKEN) saw_eou_tok = 1;
                if (ntok == ctok) {
                    ctok = ctok ? ctok * 2u : 32u;
                    toks = realloc(toks, ctok * sizeof(tasr_token_t));
                }
                toks[ntok++] = (tasr_token_t){id, i, 0.0f};
                dec_state_advance(dec, &st, id);
                st.run = (d == 0u) ? (st.run + 1u) : 0u;
                if (st.run >= TASR_TDT_MAX_SYM) { d = 1u; st.run = 0u; }
            }
            i += d;
        }
    } else {
        for (uint32_t i = 0; i < te; i++) {
            for (uint32_t s = 0; s < 3u; s++) {
                dec_state_t *sp[1] = {&st};
                joint_tanh_rows(ep + (size_t)i * jd, sp, 1u, jd, h);
                lin_apply_dec(&lo->out, h, 1u, dec->dec_mode, logit);
                steps++;
                uint32_t best = 0;
                float m = logit[0];
                for (uint32_t k = 1u; k < vn; k++) {
                    if (logit[k] > m) { m = logit[k]; best = k; }
                }
                uint32_t id = lo->ids[best];
                if (id == 0u) break;
                if (id == TASR_EOU_TOKEN) saw_eou_tok = 1;
                if (ntok == ctok) {
                    ctok = ctok ? ctok * 2u : 32u;
                    toks = realloc(toks, ctok * sizeof(tasr_token_t));
                }
                toks[ntok++] = (tasr_token_t){id, i, 0.0f};
                dec_state_advance(dec, &st, id);
            }
        }
    }
    free(logit);
    if (out_steps) *out_steps = steps;
    float prob;
    if (!saw_eou_tok) {
        float y[512];
        dec_decoder_y(dec, st.ctx, y);
        if (dec->has_lstm) {
            float p[512];
            lin_apply_dec(&dec->lstm_proj, dec_h(&st), 1u, dec->dec_mode, p);
            for (uint32_t i = 0; i < dec->cfg.dec_dim; i++) y[i] += dec->lstm_gate * p[i];
        }
        prob = eou_prob_from_y(dec, enc, te, y);
    } else {
        prob = tasr_decoder_eou_prob(dec, enc, te, toks, ntok);
    }
    free(toks);
    dec_state_free(&st);
    return prob;
}

static int is_alnum_cp(uint32_t cp)
{
    if (cp < 128u) return isalnum((int)cp) != 0;
    if (cp >= 0x00c0u && cp <= 0x024fu) return 1;
    if (cp >= 0x0400u && cp <= 0x04ffu) return 1;
    if (cp >= 0x0600u && cp <= 0x06ffu) return 1;
    if (cp >= 0x0900u && cp <= 0x17ffu) return 1;
    if (cp >= 0x2e80u && cp <= 0x9fffu) return 1;
    if (cp >= 0xac00u && cp <= 0xd7afu) return 1;
    return 0;
}

static int str_has_alnum(const char *s)
{
    size_t p = 0;
    uint32_t cp;
    while ((cp = utf8_next(s, &p)) != 0u) {
        if (is_alnum_cp(cp)) return 1;
    }
    return 0;
}

static int ends_with_sentence_mark(const char *w, const tasr_lang_t *lg)
{
    size_t len = strlen(w);
    if (len == 0u) return 0;
    size_t p = 0;
    uint32_t prev = 0, last = 0;
    uint32_t cp;
    while ((cp = utf8_next(w, &p)) != 0u) {
        prev = last;
        last = cp;
    }
    if (last == '"' || last == 0x00bbu) last = prev;
    if (last == '.' || last == '?' || last == '!' || last == 0x2026u || last == 0x17d4u || last == 0x061fu) return 1;
    if (lg && lg->ends) {
        size_t q = 0;
        uint32_t ec;
        while ((ec = utf8_next(lg->ends, &q)) != 0u) {
            if (last == ec) return 1;
        }
    }
    return 0;
}

static int is_trim_cp(uint32_t cp, const tasr_lang_t *lg)
{
    if (cp == ',' || cp == ';' || cp == ':' || cp == '-' ||
        cp == 0x2014u || cp == 0x2013u || cp == 0x060cu || cp == 0x061bu) return 1;
    if (lg && lg->trim) {
        size_t q = 0;
        uint32_t tc;
        while ((tc = utf8_next(lg->trim, &q)) != 0u) {
            if (cp == tc) return 1;
        }
    }
    return 0;
}

void tasr_tokens_to_words(const tasr_config_t *cfg, char *const *pieces, uint32_t n_pieces,
                          uint32_t lang, const tasr_token_t *toks, uint32_t n_toks,
                          const uint8_t *voiced, size_t n_voiced, double from_sec,
                          int add_end_mark, tasr_word_t **out_words, uint32_t *out_n)
{
    *out_words = NULL;
    *out_n = 0;
    typedef struct {
        char *w;
        double t;
        double te;
        double tw;
    } raw_w_t;
    raw_w_t *ws = NULL;
    uint32_t nw = 0, cw = 0;

    for (uint32_t i = 0; i < n_toks; i++) {
        if (toks[i].id == TASR_EOU_TOKEN || toks[i].id >= n_pieces) continue;
        const char *p = pieces[toks[i].id];
        if (!p || !p[0]) continue;
        double tm = (double)toks[i].frame * 0.04;
        int starts_word = ((uint8_t)p[0] == 0xe2u && (uint8_t)p[1] == 0x96u && (uint8_t)p[2] == 0x81u);
        if (nw > 0u && !starts_word) {
            size_t old_l = strlen(ws[nw - 1u].w);
            size_t add_l = strlen(p);
            ws[nw - 1u].w = realloc(ws[nw - 1u].w, old_l + add_l + 1u);
            memcpy(ws[nw - 1u].w + old_l, p, add_l + 1u);
            ws[nw - 1u].te = tm;
            if (str_has_alnum(p)) ws[nw - 1u].tw = tm;
        } else {
            const char *s = starts_word ? (p + 3u) : p;
            if (!s[0]) continue;
            if (nw == cw) {
                cw = cw ? cw * 2u : 32u;
                ws = realloc(ws, cw * sizeof(raw_w_t));
            }
            ws[nw].w = tasr_strdup(s);
            ws[nw].t = tm;
            ws[nw].te = tm;
            ws[nw].tw = tm;
            nw++;
        }
    }

    const tasr_lang_t *lg = (cfg && lang < cfg->n_langs) ? &cfg->langs[lang] : NULL;
    if (add_end_mark && nw > 0u && lg && !ends_with_sentence_mark(ws[nw - 1u].w, lg)) {
        char *s = ws[nw - 1u].w;
        size_t len = strlen(s);
        while (len > 0u) {
            size_t p = 0, last_p = 0;
            uint32_t cp = 0, last_cp = 0;
            while ((cp = utf8_next(s, &p)) != 0u) { last_p = p; last_cp = cp; }
            if (!is_trim_cp(last_cp, lg)) break;
            size_t prev_p = 0;
            p = 0;
            while (p < last_p) { prev_p = p; utf8_next(s, &p); }
            s[prev_p] = '\0';
            len = prev_p;
        }
        char mark[5];
        size_t ml = utf8_encode(lg->full_stop ? lg->full_stop : '.', mark);
        mark[ml] = '\0';
        ws[nw - 1u].w = realloc(ws[nw - 1u].w, len + ml + 1u);
        memcpy(ws[nw - 1u].w + len, mark, ml + 1u);
    }

    if (nw == 0u) { free(ws); return; }

    const double lag = 0.32;
    int64_t *sa = malloc(nw * sizeof(int64_t));
    int64_t *sb = malloc(nw * sizeof(int64_t));
    double from = from_sec;
    for (uint32_t i = 0; i < nw; i++) {
        int64_t a0 = (int64_t)llround((ws[i].t - lag) / 0.04);
        int64_t fr = (int64_t)llround(from / 0.04);
        if (a0 < fr) a0 = fr;
        double end_t = (ws[i].tw > ws[i].t ? ws[i].tw : ws[i].t) + 0.04 - lag;
        int64_t b = (int64_t)llround(end_t / 0.04);
        if (b < a0 + 1) b = a0 + 1;
        int64_t a = a0;
        if (voiced && n_voiced > 0u) {
            while (b - a > 1 && a >= 0 && (size_t)a < n_voiced && voiced[a] == 0u) a++;
            while (b - a > 1 && b - 1 >= 0 && (size_t)(b - 1) < n_voiced && voiced[b - 1] == 0u) b--;
        }
        sa[i] = a;
        sb[i] = b;
        from = (double)b * 0.04;
    }
    for (uint32_t i = 1u; i < nw; i++) {
        if (sa[i] - sb[i - 1u] <= 3) sb[i - 1u] = sa[i];
    }

    tasr_word_t *out = calloc(nw, sizeof(tasr_word_t));
    for (uint32_t i = 0; i < nw; i++) {
        out[i].text = ws[i].w;
        out[i].start = (float)((double)sa[i] * 0.04);
        out[i].end = (float)((double)sb[i] * 0.04);
        out[i].join = 0;
    }
    free(sa);
    free(sb);
    free(ws);
    *out_words = out;
    *out_n = nw;
}

char *tasr_words_join(const tasr_word_t *words, uint32_t n_words)
{
    size_t total = 1u;
    for (uint32_t i = 0; i < n_words; i++) total += strlen(words[i].text) + 1u;
    char *s = malloc(total);
    if (!s) return NULL;
    size_t pos = 0;
    for (uint32_t i = 0; i < n_words; i++) {
        if (i > 0u && !words[i].join) s[pos++] = ' ';
        size_t l = strlen(words[i].text);
        memcpy(s + pos, words[i].text, l);
        pos += l;
    }
    s[pos] = '\0';
    return s;
}

void tasr_words_free(tasr_word_t *words, uint32_t n_words)
{
    if (!words) return;
    for (uint32_t i = 0; i < n_words; i++) free(words[i].text);
    free(words);
}

static char *normalize_text_for_eval(const char *s)
{
    size_t len = strlen(s);
    char *out = malloc(len * 2u + 2u);
    size_t p = 0, op = 0;
    int prev_sp = 1;
    uint32_t cp;
    while ((cp = utf8_next(s, &p)) != 0u) {
        if (cp < 128u) {
            if (isalnum((int)cp)) {
                out[op++] = (char)tolower((int)cp);
                prev_sp = 0;
            } else if (!prev_sp) {
                out[op++] = ' ';
                prev_sp = 1;
            }
        } else if (is_alnum_cp(cp)) {
            if (cp >= 0x0410u && cp <= 0x042fu) cp += 0x20u;
            else if (cp == 0x0401u) cp = 0x0451u;
            op += utf8_encode(cp, out + op);
            prev_sp = 0;
        } else if (!prev_sp) {
            out[op++] = ' ';
            prev_sp = 1;
        }
    }
    if (op > 0u && out[op - 1u] == ' ') op--;
    out[op] = '\0';
    return out;
}

static uint32_t edit_distance_u32(const uint32_t *a, uint32_t na, const uint32_t *b, uint32_t nb)
{
    uint32_t *prev = malloc((nb + 1u) * sizeof(uint32_t));
    uint32_t *curr = malloc((nb + 1u) * sizeof(uint32_t));
    for (uint32_t j = 0; j <= nb; j++) prev[j] = j;
    for (uint32_t i = 1u; i <= na; i++) {
        curr[0] = i;
        for (uint32_t j = 1u; j <= nb; j++) {
            uint32_t sub = prev[j - 1u] + (a[i - 1u] == b[j - 1u] ? 0u : 1u);
            uint32_t del = prev[j] + 1u;
            uint32_t ins = curr[j - 1u] + 1u;
            uint32_t m = sub < del ? sub : del;
            if (ins < m) m = ins;
            curr[j] = m;
        }
        uint32_t *t = prev; prev = curr; curr = t;
    }
    uint32_t ans = prev[nb];
    free(prev);
    free(curr);
    return ans;
}

static uint32_t split_words_hashes(const char *s, uint32_t **out_h)
{
    uint32_t *arr = NULL;
    uint32_t n = 0, cap = 0;
    const char *p = s;
    while (*p) {
        while (*p == ' ') p++;
        if (!*p) break;
        const char *q = p;
        while (*q && *q != ' ') q++;
        uint32_t h = 2166136261u;
        for (const char *c = p; c < q; c++) { h ^= (uint8_t)*c; h *= 16777619u; }
        if (n == cap) { cap = cap ? cap * 2u : 32u; arr = realloc(arr, cap * sizeof(uint32_t)); }
        arr[n++] = h;
        p = q;
    }
    *out_h = arr;
    return n;
}

static uint32_t utf8_to_cps(const char *s, uint32_t **out_cp)
{
    uint32_t *arr = NULL;
    uint32_t n = 0, cap = 0;
    size_t p = 0;
    uint32_t cp;
    while ((cp = utf8_next(s, &p)) != 0u) {
        if (n == cap) { cap = cap ? cap * 2u : 64u; arr = realloc(arr, cap * sizeof(uint32_t)); }
        arr[n++] = cp;
    }
    *out_cp = arr;
    return n;
}

void tasr_eval_wer_cer(const char *ref_text, const char *hyp_text,
                       double *out_wer, double *out_cer,
                       uint32_t *out_w_edits, uint32_t *out_w_ref,
                       uint32_t *out_c_edits, uint32_t *out_c_ref)
{
    char *rn = normalize_text_for_eval(ref_text ? ref_text : "");
    char *hn = normalize_text_for_eval(hyp_text ? hyp_text : "");
    uint32_t *rw = NULL, *hw = NULL;
    uint32_t nrw = split_words_hashes(rn, &rw);
    uint32_t nhw = split_words_hashes(hn, &hw);
    uint32_t wed = edit_distance_u32(rw, nrw, hw, nhw);

    uint32_t *rc = NULL, *hc = NULL;
    uint32_t nrc = utf8_to_cps(rn, &rc);
    uint32_t nhc = utf8_to_cps(hn, &hc);
    uint32_t ced = edit_distance_u32(rc, nrc, hc, nhc);

    if (out_wer) *out_wer = nrw ? ((double)wed / (double)nrw) : (nhw ? 1.0 : 0.0);
    if (out_cer) *out_cer = nrc ? ((double)ced / (double)nrc) : (nhc ? 1.0 : 0.0);
    if (out_w_edits) *out_w_edits = wed;
    if (out_w_ref) *out_w_ref = nrw;
    if (out_c_edits) *out_c_edits = ced;
    if (out_c_ref) *out_c_ref = nrc;

    free(rn); free(hn);
    free(rw); free(hw);
    free(rc); free(hc);
}

int tasr_wav_load(const char *path, float **out_pcm, size_t *out_samples, uint32_t *out_sr)
{
    *out_pcm = NULL;
    *out_samples = 0;
    if (out_sr) *out_sr = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz < 44) { fclose(fp); return -1; }
    rewind(fp);
    uint8_t *buf = malloc((size_t)fsz);
    if (!buf || fread(buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        free(buf); fclose(fp); return -1;
    }
    fclose(fp);
    if (memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) {
        free(buf); return -1;
    }
    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sr = 0;
    const uint8_t *data_ptr = NULL;
    uint32_t data_sz = 0;
    size_t pos = 12u;
    while (pos + 8u <= (size_t)fsz) {
        uint32_t csz = (uint32_t)buf[pos + 4u] | ((uint32_t)buf[pos + 5u] << 8)
                     | ((uint32_t)buf[pos + 6u] << 16) | ((uint32_t)buf[pos + 7u] << 24);
        if (pos + 8u + csz > (size_t)fsz) break;
        if (memcmp(buf + pos, "fmt ", 4) == 0 && csz >= 16u) {
            audio_fmt = (uint16_t)buf[pos + 8u] | ((uint16_t)buf[pos + 9u] << 8);
            channels = (uint16_t)buf[pos + 10u] | ((uint16_t)buf[pos + 11u] << 8);
            sr = (uint32_t)buf[pos + 12u] | ((uint32_t)buf[pos + 13u] << 8)
               | ((uint32_t)buf[pos + 14u] << 16) | ((uint32_t)buf[pos + 15u] << 24);
            bits = (uint16_t)buf[pos + 22u] | ((uint16_t)buf[pos + 23u] << 8);
        } else if (memcmp(buf + pos, "data", 4) == 0) {
            data_ptr = buf + pos + 8u;
            data_sz = csz;
        }
        pos += 8u + csz + (csz & 1u);
    }
    if (!data_ptr || channels == 0u || sr == 0u) { free(buf); return -1; }
    uint32_t bps = bits / 8u;
    if (bps == 0u) { free(buf); return -1; }
    size_t n_frames = data_sz / ((size_t)channels * bps);
    float *pcm = malloc(n_frames * sizeof(float));
    if (!pcm) { free(buf); return -1; }

    for (size_t i = 0; i < n_frames; i++) {
        double sum = 0.0;
        for (uint16_t ch = 0; ch < channels; ch++) {
            const uint8_t *p = data_ptr + ((size_t)i * channels + ch) * bps;
            if (audio_fmt == 1u && bits == 16u) {
                int16_t s = (int16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
                sum += (double)s / 32768.0;
            } else if (audio_fmt == 1u && bits == 24u) {
                int32_t s = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16));
                if (s & 0x800000) s |= ~0xffffff;
                sum += (double)s / 8388608.0;
            } else if (audio_fmt == 3u && bits == 32u) {
                float f;
                memcpy(&f, p, 4u);
                sum += (double)f;
            } else {
                free(pcm); free(buf); return -1;
            }
        }
        pcm[i] = (float)(sum / (double)channels);
    }
    free(buf);
    *out_pcm = pcm;
    *out_samples = n_frames;
    if (out_sr) *out_sr = sr;
    return 0;
}

double tasr_cosine_f32(const float *a, const float *b, size_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / sqrt(na * nb);
}

float tasr_max_abs_f32(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}
