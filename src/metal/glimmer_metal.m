#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../glimmer.h"
#include "../hf_tokenizer.h"
#include "../ngram_sam.h"
#include "../safetensors.h"
#include "nc_radix_cache.h"

/* ============================================================================
 * Utilities & Minimal JSON Helpers
 * ============================================================================ */

static double gl_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *gl_skip_ws(const char *p, const char *end)
{
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *gl_json_str(const char *p, const char *end, const char **s, size_t *len)
{
    p = gl_skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    p++;
    const char *st = p;
    while (p < end && *p != '"') {
        if (*p == '\\' && p + 1 < end) p += 2;
        else p++;
    }
    if (p >= end) return NULL;
    *s = st;
    *len = (size_t)(p - st);
    return p + 1;
}

static const char *gl_json_skip(const char *p, const char *end)
{
    p = gl_skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        const char *s;
        size_t l;
        return gl_json_str(p, end, &s, &l);
    }
    if (*p == '{' || *p == '[') {
        int depth = 1;
        p++;
        while (p < end && depth > 0) {
            if (*p == '"') {
                p++;
                while (p < end && *p != '"') {
                    if (*p == '\\' && p + 1 < end) p += 2;
                    else p++;
                }
                if (p < end) p++;
            } else if (*p == '{' || *p == '[') {
                depth++;
                p++;
            } else if (*p == '}' || *p == ']') {
                depth--;
                p++;
            } else {
                p++;
            }
        }
        return depth == 0 ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static const char *gl_json_num(const char *p, const char *end, double *out)
{
    p = gl_skip_ws(p, end);
    if (p >= end) return NULL;
    char buf[64];
    size_t n = 0;
    while (p < end && n + 1 < sizeof(buf) &&
           (isdigit((unsigned char)*p) || *p == '-' || *p == '+' || *p == '.' ||
            *p == 'e' || *p == 'E')) {
        buf[n++] = *p++;
    }
    if (n == 0) return NULL;
    buf[n] = '\0';
    char *ep = NULL;
    double v = strtod(buf, &ep);
    if (ep == buf) return NULL;
    *out = v;
    return p;
}

static const char *gl_json_bool(const char *p, const char *end, int *out)
{
    p = gl_skip_ws(p, end);
    if (p + 4 <= end && memcmp(p, "true", 4) == 0) { *out = 1; return p + 4; }
    if (p + 5 <= end && memcmp(p, "false", 5) == 0) { *out = 0; return p + 5; }
    return NULL;
}

static char *gl_read_file(const char *path, size_t *out_len)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 16L * 1024L * 1024L) { fclose(f); return NULL; }
    rewind(f);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    buf[sz] = '\0';
    *out_len = (size_t)sz;
    return buf;
}

/* ============================================================================
 * Config & Quantization Parsing
 * ============================================================================ */

typedef struct {
    char name[192];
    int  bits;
    int  group_size;
    char mode[24];
} gl_quant_override_t;

typedef struct {
    glimmer_model_desc_t desc;
    uint8_t             *layer_is_sliding;
    float               *layer_rope_theta;
    gl_quant_override_t *overrides;
    uint32_t             n_overrides;
    uint32_t             cap_overrides;
} gl_parsed_cfg_t;

static void add_override(gl_parsed_cfg_t *pc, const char *k, size_t klen,
                         int bits, int gs, const char *mode, size_t mlen)
{
    if (pc->n_overrides >= pc->cap_overrides) {
        uint32_t nc = pc->cap_overrides ? pc->cap_overrides * 2 : 64;
        gl_quant_override_t *no = realloc(pc->overrides, (size_t)nc * sizeof(gl_quant_override_t));
        if (!no) return;
        pc->overrides = no;
        pc->cap_overrides = nc;
    }
    gl_quant_override_t *ov = &pc->overrides[pc->n_overrides++];
    memset(ov, 0, sizeof(*ov));
    size_t cl = (klen < sizeof(ov->name) - 1) ? klen : sizeof(ov->name) - 1;
    memcpy(ov->name, k, cl);
    ov->name[cl] = '\0';
    ov->bits = bits;
    ov->group_size = gs;
    size_t ml = (mlen < sizeof(ov->mode) - 1) ? mlen : sizeof(ov->mode) - 1;
    if (mode && ml > 0) memcpy(ov->mode, mode, ml);
    ov->mode[ml] = '\0';
}

static void add_eos_id(int32_t *eos_ids, uint32_t *n_eos, int32_t id)
{
    if (id < 0) return;
    for (uint32_t i = 0; i < *n_eos; i++) {
        if (eos_ids[i] == id) return;
    }
    if (*n_eos < GLIMMER_MAX_EOS) eos_ids[(*n_eos)++] = id;
}

static void parse_quant_block(gl_parsed_cfg_t *pc, const char *p, const char *end)
{
    p = gl_skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;
    while (p < end) {
        p = gl_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k;
        size_t kl;
        p = gl_json_str(p, end, &k, &kl);
        if (!p) break;
        p = gl_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = gl_skip_ws(p, end);
        if (kl == 4 && memcmp(k, "bits", 4) == 0) {
            double v;
            const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.quant_bits = (int)v; p = np; }
            else p = gl_json_skip(p, end);
        } else if (kl == 10 && memcmp(k, "group_size", 10) == 0) {
            double v;
            const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.quant_group_size = (int)v; p = np; }
            else p = gl_json_skip(p, end);
        } else if (kl == 4 && memcmp(k, "mode", 4) == 0) {
            const char *vs;
            size_t vl;
            const char *np = gl_json_str(p, end, &vs, &vl);
            if (np) {
                size_t cl = vl < sizeof(pc->desc.quant_mode) - 1 ? vl : sizeof(pc->desc.quant_mode) - 1;
                memcpy(pc->desc.quant_mode, vs, cl);
                pc->desc.quant_mode[cl] = '\0';
                p = np;
            } else {
                p = gl_json_skip(p, end);
            }
        } else if (p < end && *p == '{') {
            int bits = pc->desc.quant_bits > 0 ? pc->desc.quant_bits : 4;
            int gs = pc->desc.quant_group_size > 0 ? pc->desc.quant_group_size : 64;
            const char *ms = NULL;
            size_t ml = 0;
            p++;
            while (p < end) {
                p = gl_skip_ws(p, end);
                if (p >= end) break;
                if (*p == '}') { p++; break; }
                const char *ok;
                size_t okl;
                p = gl_json_str(p, end, &ok, &okl);
                if (!p) break;
                p = gl_skip_ws(p, end);
                if (p >= end || *p != ':') break;
                p++;
                p = gl_skip_ws(p, end);
                if (okl == 4 && memcmp(ok, "bits", 4) == 0) {
                    double v;
                    const char *np = gl_json_num(p, end, &v);
                    if (np) { bits = (int)v; p = np; }
                    else p = gl_json_skip(p, end);
                } else if (okl == 10 && memcmp(ok, "group_size", 10) == 0) {
                    double v;
                    const char *np = gl_json_num(p, end, &v);
                    if (np) { gs = (int)v; p = np; }
                    else p = gl_json_skip(p, end);
                } else if (okl == 4 && memcmp(ok, "mode", 4) == 0) {
                    const char *np = gl_json_str(p, end, &ms, &ml);
                    if (np) p = np;
                    else p = gl_json_skip(p, end);
                } else {
                    p = gl_json_skip(p, end);
                }
                if (!p) break;
                p = gl_skip_ws(p, end);
                if (p < end && *p == ',') p++;
            }
            add_override(pc, k, kl, bits, gs, ms, ml);
            pc->desc.n_quant_overrides++;
        } else {
            p = gl_json_skip(p, end);
        }
        if (!p) break;
        p = gl_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
}

static void parse_text_cfg_block(gl_parsed_cfg_t *pc, const char *p, const char *end, int is_nested)
{
    p = gl_skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;

    while (p < end) {
        p = gl_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k;
        size_t kl;
        p = gl_json_str(p, end, &k, &kl);
        if (!p) break;
        p = gl_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = gl_skip_ws(p, end);

        if (kl == 10 && memcmp(k, "model_type", 10) == 0) {
            const char *vs; size_t vl;
            const char *np = gl_json_str(p, end, &vs, &vl);
            if (np) {
                char *dst = is_nested ? pc->desc.text_model_type : pc->desc.model_type;
                size_t cap = sizeof(pc->desc.model_type);
                size_t cl = vl < cap - 1 ? vl : cap - 1;
                memcpy(dst, vs, cl); dst[cl] = '\0';
                p = np;
            } else p = gl_json_skip(p, end);
        } else if (kl == 11 && memcmp(k, "text_config", 11) == 0 && *p == '{') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            parse_text_cfg_block(pc, p, se, 1);
            p = se;
        } else if ((kl == 12 && memcmp(k, "quantization", 12) == 0) ||
                   (kl == 19 && memcmp(k, "quantization_config", 19) == 0)) {
            if (*p == '{') {
                const char *se = gl_json_skip(p, end);
                if (!se) break;
                /* Reset override count only if we haven't seen overrides yet, to avoid double counting */
                if (pc->n_overrides == 0) parse_quant_block(pc, p, se);
                p = se;
            } else p = gl_json_skip(p, end);
        } else if (kl == 17 && memcmp(k, "num_hidden_layers", 17) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.n_layers = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 11 && memcmp(k, "hidden_size", 11) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.hidden_size = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 17 && memcmp(k, "intermediate_size", 17) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.intermediate_size = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 19 && memcmp(k, "num_attention_heads", 19) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.n_heads = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 19 && memcmp(k, "num_key_value_heads", 19) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.n_kv_heads = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 8 && memcmp(k, "head_dim", 8) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.head_dim = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 10 && memcmp(k, "vocab_size", 10) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.vocab_size = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 14 && memcmp(k, "sliding_window", 14) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.sliding_window = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 25 && memcmp(k, "max_position_embeddings", 25) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.max_pos_emb = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 12 && memcmp(k, "rms_norm_eps", 12) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.rms_norm_eps = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 13 && memcmp(k, "post_norm_eps", 13) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.post_norm_eps = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 15 && memcmp(k, "qk_scale_factor", 15) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.qk_scale_factor = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 17 && memcmp(k, "output_multiplier", 17) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.output_multiplier = v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 23 && memcmp(k, "final_logit_softcapping", 23) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.logit_softcap = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 10 && memcmp(k, "rope_theta", 10) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.rope_theta = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 15 && memcmp(k, "rope_parameters", 15) == 0 && *p == '{') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            const char *rp = p + 1;
            while (rp < se) {
                rp = gl_skip_ws(rp, se);
                if (rp >= se || *rp == '}') break;
                const char *rk; size_t rkl;
                rp = gl_json_str(rp, se, &rk, &rkl);
                if (!rp) break;
                rp = gl_skip_ws(rp, se);
                if (rp >= se || *rp != ':') break;
                rp++;
                if (rkl == 10 && memcmp(rk, "rope_theta", 10) == 0) {
                    double v; const char *np = gl_json_num(rp, se, &v);
                    if (np) { pc->desc.rope_theta = (float)v; rp = np; }
                    else rp = gl_json_skip(rp, se);
                } else {
                    rp = gl_json_skip(rp, se);
                }
                if (!rp) break;
                rp = gl_skip_ws(rp, se);
                if (rp < se && *rp == ',') rp++;
            }
            p = se;
        } else if (kl == 19 && memcmp(k, "tie_word_embeddings", 19) == 0) {
            int bv = 0; const char *np = gl_json_bool(p, end, &bv);
            if (np) { pc->desc.tie_word_embeddings = bv; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 12 && memcmp(k, "bos_token_id", 12) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.bos_id = (int32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 12 && memcmp(k, "pad_token_id", 12) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { pc->desc.pad_id = (int32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 12 && memcmp(k, "eos_token_id", 12) == 0) {
            if (*p == '[') {
                p++;
                while (p < end) {
                    p = gl_skip_ws(p, end);
                    if (p >= end || *p == ']') { if (p < end) p++; break; }
                    double v; const char *np = gl_json_num(p, end, &v);
                    if (np) { add_eos_id(pc->desc.eos_ids, &pc->desc.n_eos, (int32_t)v); p = np; }
                    else { p = gl_json_skip(p, end); if (!p) break; }
                    p = gl_skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
            } else {
                double v; const char *np = gl_json_num(p, end, &v);
                if (np) { add_eos_id(pc->desc.eos_ids, &pc->desc.n_eos, (int32_t)v); p = np; }
                else p = gl_json_skip(p, end);
            }
        } else if (kl == 11 && memcmp(k, "layer_types", 11) == 0 && *p == '[') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            uint32_t cap = 128, idx = 0;
            uint8_t *arr = realloc(pc->layer_is_sliding, cap);
            if (arr) {
                pc->layer_is_sliding = arr;
                const char *ap = p + 1;
                while (ap < se) {
                    ap = gl_skip_ws(ap, se);
                    if (ap >= se || *ap == ']') break;
                    const char *vs; size_t vl;
                    ap = gl_json_str(ap, se, &vs, &vl);
                    if (!ap) break;
                    if (idx >= cap) {
                        cap *= 2;
                        uint8_t *na = realloc(pc->layer_is_sliding, cap);
                        if (!na) break;
                        pc->layer_is_sliding = na;
                    }
                    pc->layer_is_sliding[idx++] = (vl >= 7 && memcmp(vs, "sliding", 7) == 0) ? 1 : 0;
                    ap = gl_skip_ws(ap, se);
                    if (ap < se && *ap == ',') ap++;
                }
            }
            p = se;
        } else if (kl == 16 && memcmp(k, "layer_rope_theta", 16) == 0 && *p == '[') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            uint32_t cap = 128, idx = 0;
            float *arr = realloc(pc->layer_rope_theta, cap * sizeof(float));
            if (arr) {
                pc->layer_rope_theta = arr;
                const char *ap = p + 1;
                while (ap < se) {
                    ap = gl_skip_ws(ap, se);
                    if (ap >= se || *ap == ']') break;
                    double v = 0.0;
                    ap = gl_json_num(ap, se, &v);
                    if (!ap) break;
                    if (idx >= cap) {
                        cap *= 2;
                        float *na = realloc(pc->layer_rope_theta, cap * sizeof(float));
                        if (!na) break;
                        pc->layer_rope_theta = na;
                    }
                    pc->layer_rope_theta[idx++] = (float)v;
                    ap = gl_skip_ws(ap, se);
                    if (ap < se && *ap == ',') ap++;
                }
            }
            p = se;
        } else {
            p = gl_json_skip(p, end);
        }
        if (!p) break;
        p = gl_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
}

static void gl_parsed_cfg_free(gl_parsed_cfg_t *pc)
{
    free(pc->layer_is_sliding);
    free(pc->layer_rope_theta);
    free(pc->overrides);
    memset(pc, 0, sizeof(*pc));
}

static int parse_model_config(const char *model_dir, gl_parsed_cfg_t *pc)
{
    memset(pc, 0, sizeof(*pc));
    pc->desc.n_layers = 52;
    pc->desc.hidden_size = 6656;
    pc->desc.intermediate_size = 19968;
    pc->desc.n_heads = 32;
    pc->desc.n_kv_heads = 2;
    pc->desc.head_dim = 128;
    pc->desc.vocab_size = 202048;
    pc->desc.sliding_window = 2048;
    pc->desc.max_pos_emb = 1048576;
    pc->desc.rms_norm_eps = 1e-5f;
    pc->desc.post_norm_eps = 1e-8f;
    pc->desc.qk_scale_factor = 3.87f;
    pc->desc.output_multiplier = 0.19611613513818404;
    pc->desc.logit_softcap = 20.0f;
    pc->desc.rope_theta = 500000.0f;
    pc->desc.bos_id = -1;
    pc->desc.pad_id = -1;

    char cfg_path[1200];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", model_dir);
    size_t sz = 0;
    char *buf = gl_read_file(cfg_path, &sz);
    if (!buf) return -1;
    parse_text_cfg_block(pc, buf, buf + sz, 0);
    free(buf);
    return 0;
}

static void parse_draft_cfg_json(glimmer_draft_desc_t *dd, const char *p, const char *end)
{
    p = gl_skip_ws(p, end);
    if (p >= end || *p != '{') return;
    p++;
    while (p < end) {
        p = gl_skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k; size_t kl;
        p = gl_json_str(p, end, &k, &kl);
        if (!p) break;
        p = gl_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p++;
        p = gl_skip_ws(p, end);

        if (kl == 17 && memcmp(k, "num_hidden_layers", 17) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->n_layers = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 11 && memcmp(k, "hidden_size", 11) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->hidden_size = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 17 && memcmp(k, "intermediate_size", 17) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->intermediate_size = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 19 && memcmp(k, "num_attention_heads", 19) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->n_heads = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 19 && memcmp(k, "num_key_value_heads", 19) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->n_kv_heads = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 8 && memcmp(k, "head_dim", 8) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->head_dim = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 10 && memcmp(k, "vocab_size", 10) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->vocab_size = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 14 && memcmp(k, "sliding_window", 14) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->sliding_window = (uint32_t)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 12 && memcmp(k, "rms_norm_eps", 12) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->rms_norm_eps = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 9 && memcmp(k, "is_causal", 9) == 0) {
            int bv = 0; const char *np = gl_json_bool(p, end, &bv);
            if (np) { dd->is_causal = bv; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 10 && memcmp(k, "rope_theta", 10) == 0) {
            double v; const char *np = gl_json_num(p, end, &v);
            if (np) { dd->rope_theta = (float)v; p = np; } else p = gl_json_skip(p, end);
        } else if (kl == 15 && memcmp(k, "rope_parameters", 15) == 0 && *p == '{') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            parse_draft_cfg_json(dd, p, se);
            p = se;
        } else if (kl == 12 && memcmp(k, "eos_token_id", 12) == 0) {
            if (*p == '[') {
                p++;
                while (p < end) {
                    p = gl_skip_ws(p, end);
                    if (p >= end || *p == ']') { if (p < end) p++; break; }
                    double v; const char *np = gl_json_num(p, end, &v);
                    if (np) { add_eos_id(dd->eos_ids, &dd->n_eos, (int32_t)v); p = np; }
                    else { p = gl_json_skip(p, end); if (!p) break; }
                    p = gl_skip_ws(p, end);
                    if (p < end && *p == ',') p++;
                }
            } else {
                double v; const char *np = gl_json_num(p, end, &v);
                if (np) { add_eos_id(dd->eos_ids, &dd->n_eos, (int32_t)v); p = np; }
                else p = gl_json_skip(p, end);
            }
        } else if (kl == 13 && memcmp(k, "dflash_config", 13) == 0 && *p == '{') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            const char *dp = p + 1;
            while (dp < se) {
                dp = gl_skip_ws(dp, se);
                if (dp >= se || *dp == '}') break;
                const char *dk; size_t dkl;
                dp = gl_json_str(dp, se, &dk, &dkl);
                if (!dp) break;
                dp = gl_skip_ws(dp, se);
                if (dp >= se || *dp != ':') break;
                dp++;
                dp = gl_skip_ws(dp, se);
                if (dkl == 10 && memcmp(dk, "block_size", 10) == 0) {
                    double v; const char *np = gl_json_num(dp, se, &v);
                    if (np) { dd->block_size = (uint32_t)v; dp = np; } else dp = gl_json_skip(dp, se);
                } else if (dkl == 13 && memcmp(dk, "mask_token_id", 13) == 0) {
                    double v; const char *np = gl_json_num(dp, se, &v);
                    if (np) { dd->mask_token_id = (int32_t)v; dp = np; } else dp = gl_json_skip(dp, se);
                } else if (dkl == 16 && memcmp(dk, "conv_kernel_size", 16) == 0) {
                    double v; const char *np = gl_json_num(dp, se, &v);
                    if (np) { dd->conv_kernel_size = (uint32_t)v; dp = np; } else dp = gl_json_skip(dp, se);
                } else if (dkl == 15 && memcmp(dk, "conv_group_size", 15) == 0) {
                    double v; const char *np = gl_json_num(dp, se, &v);
                    if (np) { dd->conv_group_size = (uint32_t)v; dp = np; } else dp = gl_json_skip(dp, se);
                } else if (dkl == 13 && memcmp(dk, "selector_rank", 13) == 0) {
                    double v; const char *np = gl_json_num(dp, se, &v);
                    if (np) { dd->selector_rank = (uint32_t)v; dp = np; } else dp = gl_json_skip(dp, se);
                } else if (dkl == 14 && memcmp(dk, "selector_top_k", 14) == 0) {
                    double v; const char *np = gl_json_num(dp, se, &v);
                    if (np) { dd->selector_top_k = (uint32_t)v; dp = np; } else dp = gl_json_skip(dp, se);
                } else if (dkl == 16 && memcmp(dk, "target_layer_ids", 16) == 0 && *dp == '[') {
                    dp++;
                    dd->n_target_layers = 0;
                    while (dp < se) {
                        dp = gl_skip_ws(dp, se);
                        if (dp >= se || *dp == ']') { if (dp < se) dp++; break; }
                        double v; const char *np = gl_json_num(dp, se, &v);
                        if (np) {
                            if (dd->n_target_layers < GLIMMER_MAX_DRAFT_TARGET_LAYERS) {
                                dd->target_layer_ids[dd->n_target_layers++] = (uint32_t)v;
                            }
                            dp = np;
                        } else { dp = gl_json_skip(dp, se); if (!dp) break; }
                        dp = gl_skip_ws(dp, se);
                        if (dp < se && *dp == ',') dp++;
                    }
                } else {
                    dp = gl_json_skip(dp, se);
                }
                if (!dp) break;
                dp = gl_skip_ws(dp, se);
                if (dp < se && *dp == ',') dp++;
            }
            p = se;
        } else if ((kl == 19 && memcmp(k, "quantization_config", 19) == 0) && *p == '{') {
            const char *se = gl_json_skip(p, end);
            if (!se) break;
            const char *qp = p + 1;
            while (qp < se) {
                qp = gl_skip_ws(qp, se);
                if (qp >= se || *qp == '}') break;
                const char *qk; size_t qkl;
                qp = gl_json_str(qp, se, &qk, &qkl);
                if (!qp) break;
                qp = gl_skip_ws(qp, se);
                if (qp >= se || *qp != ':') break;
                qp++;
                qp = gl_skip_ws(qp, se);
                if (qkl == 12 && memcmp(qk, "quant_method", 12) == 0) {
                    const char *vs; size_t vl;
                    const char *np = gl_json_str(qp, se, &vs, &vl);
                    if (np) {
                        size_t cl = vl < sizeof(dd->quant_method) - 1 ? vl : sizeof(dd->quant_method) - 1;
                        memcpy(dd->quant_method, vs, cl); dd->quant_method[cl] = '\0';
                        qp = np;
                    } else qp = gl_json_skip(qp, se);
                } else if (qkl == 4 && memcmp(qk, "bits", 4) == 0) {
                    double v; const char *np = gl_json_num(qp, se, &v);
                    if (np) { dd->quant_bits = (int)v; qp = np; } else qp = gl_json_skip(qp, se);
                } else if (qkl == 10 && memcmp(qk, "group_size", 10) == 0) {
                    double v; const char *np = gl_json_num(qp, se, &v);
                    if (np) { dd->quant_group_size = (int)v; qp = np; } else qp = gl_json_skip(qp, se);
                } else {
                    qp = gl_json_skip(qp, se);
                }
                if (!qp) break;
                qp = gl_skip_ws(qp, se);
                if (qp < se && *qp == ',') qp++;
            }
            p = se;
        } else {
            p = gl_json_skip(p, end);
        }
        if (!p) break;
        p = gl_skip_ws(p, end);
        if (p < end && *p == ',') p++;
    }
}

static void detect_prefixes(const st_model_t *st, glimmer_model_desc_t *d)
{
    if (st_find(st, "language_model.model.embed_tokens.weight") ||
        st_find(st, "language_model.model.layers.0.input_layernorm.weight")) {
        snprintf(d->prefix, sizeof(d->prefix), "language_model.model.");
    } else if (st_find(st, "model.embed_tokens.weight") ||
               st_find(st, "model.layers.0.input_layernorm.weight")) {
        snprintf(d->prefix, sizeof(d->prefix), "model.");
    } else {
        d->prefix[0] = '\0';
    }

    if (st_find(st, "lm_head.weight")) {
        snprintf(d->head_prefix, sizeof(d->head_prefix), "lm_head");
    } else if (st_find(st, "language_model.lm_head.weight")) {
        snprintf(d->head_prefix, sizeof(d->head_prefix), "language_model.lm_head");
    } else {
        snprintf(d->head_prefix, sizeof(d->head_prefix), "%sembed_tokens", d->prefix);
    }
}

int glimmer_is_model_dir(const char *path)
{
    if (!path || !path[0]) return 0;
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    char cfg_path[1200];
    if (S_ISDIR(st.st_mode)) {
        snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", path);
    } else {
        return 0;
    }
    size_t sz = 0;
    char *buf = gl_read_file(cfg_path, &sz);
    if (!buf) return 0;
    gl_parsed_cfg_t pc;
    memset(&pc, 0, sizeof(pc));
    parse_text_cfg_block(&pc, buf, buf + sz, 0);
    int is_gl = (strcmp(pc.desc.model_type, "muse_glimmer") == 0 ||
                 strcmp(pc.desc.model_type, "muse_glimmer_text") == 0 ||
                 strcmp(pc.desc.text_model_type, "muse_glimmer_text") == 0);
    if (!is_gl && strstr(buf, "MuseGlimmerForConditionalGeneration") != NULL) is_gl = 1;
    free(buf);
    gl_parsed_cfg_free(&pc);
    return is_gl;
}

int glimmer_inspect_model_dir(const char *model_dir, glimmer_model_desc_t *out)
{
    if (!model_dir || !out) return -1;
    gl_parsed_cfg_t pc;
    if (parse_model_config(model_dir, &pc) != 0) return -1;
    st_model_t st;
    if (st_model_open(&st, model_dir) != 0) {
        gl_parsed_cfg_free(&pc);
        return -1;
    }
    detect_prefixes(&st, &pc.desc);
    pc.desc.n_tensors = st.n_tensors;
    pc.desc.n_shards = st.n_shards;
    *out = pc.desc;
    st_model_close(&st);
    gl_parsed_cfg_free(&pc);
    return 0;
}

int glimmer_inspect_draft_dir(const char *draft_dir, glimmer_draft_desc_t *out)
{
    if (!draft_dir || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->n_layers = 5;
    out->hidden_size = 6656;
    out->intermediate_size = 19968;
    out->n_heads = 32;
    out->n_kv_heads = 8;
    out->head_dim = 128;
    out->vocab_size = 202048;
    out->sliding_window = 2048;
    out->block_size = 16;
    out->conv_kernel_size = 2;
    out->conv_group_size = 16;
    out->selector_rank = 256;
    out->selector_top_k = 16;
    out->mask_token_id = 201818;
    out->rms_norm_eps = 1e-5f;
    out->rope_theta = 500000.0f;

    char cfg_path[1200];
    snprintf(cfg_path, sizeof(cfg_path), "%s/config.json", draft_dir);
    size_t sz = 0;
    char *buf = gl_read_file(cfg_path, &sz);
    if (!buf) return -1;
    parse_draft_cfg_json(out, buf, buf + sz);
    free(buf);

    snprintf(cfg_path, sizeof(cfg_path), "%s/packed_quant_config.json", draft_dir);
    char *pbuf = gl_read_file(cfg_path, &sz);
    if (pbuf) {
        if (strstr(pbuf, "fractional_q4") && !out->quant_method[0]) {
            snprintf(out->quant_method, sizeof(out->quant_method), "fractional_q4");
        }
        const char *gs = strstr(pbuf, "\"group_size\"");
        if (gs) {
            const char *col = strchr(gs, ':');
            if (col) {
                double v = 0;
                if (gl_json_num(col + 1, pbuf + sz, &v) && v > 0) out->quant_group_size = (int)v;
            }
        }
        free(pbuf);
    }

    st_model_t st;
    if (st_model_open(&st, draft_dir) != 0) return -1;
    out->n_tensors = st.n_tensors;
    for (uint32_t i = 0; i < st.n_tensors; i++) {
        const st_tensor_t *t = &st.tensors[i];
        size_t nl = strlen(t->name);
        if (nl > 14 && strcmp(t->name + nl - 14, ".weight_packed") == 0) {
            out->n_fq4_matrices++;
        } else if (t->dtype == ST_BF16) {
            out->n_bf16_tensors++;
        }
    }
    st_model_close(&st);
    return 0;
}

/* ============================================================================
 * Metal Buffer & Weight Structures
 * ============================================================================ */

typedef enum {
    GL_LIN_NONE = 0,
    GL_LIN_DENSE = 1,
    GL_LIN_AFFINE4 = 2,
    GL_LIN_AFFINE8 = 3,
    GL_LIN_FQ4 = 4
} gl_lin_kind_t;

static uint32_t st_to_scalar_dtype(st_dtype_t dt)
{
    if (dt == ST_BF16) return 0u;
    if (dt == ST_F16) return 1u;
    if (dt == ST_F32) return 2u;
    return 0xFFFFFFFFu;
}

/* Parameter structs matching glimmer.metal */
typedef struct { uint32_t N, K, T, group_size, bits, scale_dtype, add_res, pad; } gl_affine_p_t;
typedef struct { uint32_t N, K, T, dtype, add_res, pad[3]; } gl_dense_p_t;
typedef struct { uint32_t N, K, T, group_size, add_res, pad[3]; } gl_fq4_p_t;
typedef struct { uint32_t T, vocab, hidden, group_size, bits, scale_dtype, pad[2]; } gl_embed_p_t;
typedef struct { uint32_t T, hidden, mode, w_dtype, add_res; float eps; uint32_t pad[2]; } gl_norm_p_t;
typedef struct { uint32_t T, n_heads, n_kv_heads, head_dim; float eps, qk_scale; uint32_t has_weights, pad; } gl_qk_norm_p_t;
typedef struct { uint32_t T, n_heads, head_dim, start_pos; float rope_theta; uint32_t pad[3]; } gl_rope_p_t;
typedef struct { uint32_t T, n_kv_heads, head_dim, start_pos, max_ctx, layer_idx, n_layers, pad; } gl_kv_store_p_t;
typedef struct { uint32_t T, start_pos, n_heads, n_kv_heads, head_dim, sliding_window, kv_is_bf16, has_gate; } gl_attn_p_t;
typedef struct { uint32_t n; float output_multiplier, softcap; uint32_t pad; } gl_softcap_p_t;
typedef struct { uint32_t rows, hidden, conv_group_size, finish, w_dtype, pad[3]; } gl_dconv_p_t;
typedef struct { uint32_t rows, ctx_len, n_heads, n_kv_heads, head_dim, sliding_window, is_causal, layer_idx, n_layers, pad[3]; } gl_dattn_p_t;
typedef struct { uint32_t rows, vocab, pad[2]; } gl_topk_p_t;
typedef struct { uint32_t rows, vocab, rank; int32_t anchor; } gl_sel_p_t;
typedef struct { uint32_t T, hidden, n_target_layers, slot; } gl_cap_p_t;

@interface GlimmerBufRef : NSObject
@property (nonatomic, strong) id<MTLBuffer> buf;
@property (nonatomic, assign) uint64_t off;
@property (nonatomic, assign) uint32_t dtype;
@end
@implementation GlimmerBufRef
@end

@interface GlimmerLin : NSObject
@property (nonatomic, assign) gl_lin_kind_t kind;
@property (nonatomic, strong) id<MTLBuffer> wBuf;
@property (nonatomic, strong) id<MTLBuffer> sBuf;
@property (nonatomic, strong) id<MTLBuffer> bBuf;
@property (nonatomic, assign) uint64_t wOff;
@property (nonatomic, assign) uint64_t sOff;
@property (nonatomic, assign) uint64_t bOff;
@property (nonatomic, assign) uint32_t N;
@property (nonatomic, assign) uint32_t K;
@property (nonatomic, assign) uint32_t groupSize;
@property (nonatomic, assign) uint32_t dtype;
@end
@implementation GlimmerLin
@end

@interface GlimmerLayer : NSObject
@property (nonatomic, strong) GlimmerBufRef *inputNorm;
@property (nonatomic, strong) GlimmerBufRef *postAttnNorm;
@property (nonatomic, strong) GlimmerBufRef *preFfnNorm;
@property (nonatomic, strong) GlimmerBufRef *postFfnNorm;
@property (nonatomic, strong) GlimmerLin *qProj;
@property (nonatomic, strong) GlimmerLin *kProj;
@property (nonatomic, strong) GlimmerLin *vProj;
@property (nonatomic, strong) GlimmerLin *oProj;
@property (nonatomic, strong) GlimmerLin *gateProj;
@property (nonatomic, strong) GlimmerLin *mlpGate;
@property (nonatomic, strong) GlimmerLin *mlpUp;
@property (nonatomic, strong) GlimmerLin *mlpDown;
@property (nonatomic, strong) id<MTLBuffer> kvCache;
@property (nonatomic, assign) uint8_t isSliding;
@property (nonatomic, assign) float ropeTheta;
@property (nonatomic, assign) int32_t draftTapSlot;
@end
@implementation GlimmerLayer
@end

@interface GlimmerDraftLayer : NSObject
@property (nonatomic, strong) GlimmerBufRef *inputNorm;
@property (nonatomic, strong) GlimmerBufRef *postAttnNorm;
@property (nonatomic, strong) GlimmerBufRef *qNorm;
@property (nonatomic, strong) GlimmerBufRef *kNorm;
@property (nonatomic, strong) GlimmerBufRef *attnConvBase;
@property (nonatomic, strong) GlimmerLin *attnConvKp;
@property (nonatomic, strong) GlimmerBufRef *mlpConvBase;
@property (nonatomic, strong) GlimmerLin *mlpConvKp;
@property (nonatomic, strong) GlimmerLin *qProj;
@property (nonatomic, strong) GlimmerLin *kProj;
@property (nonatomic, strong) GlimmerLin *vProj;
@property (nonatomic, strong) GlimmerLin *oProj;
@property (nonatomic, strong) GlimmerLin *mlpGate;
@property (nonatomic, strong) GlimmerLin *mlpUp;
@property (nonatomic, strong) GlimmerLin *mlpDown;
@end
@implementation GlimmerDraftLayer
@end

@interface GlimmerCtx : NSObject {
@public
    st_model_t stTarget;
    st_model_t stDraft;
    int stTargetOpen;
    int stDraftOpen;
    hf_tokenizer_t tok;
    int tokOpen;
    glimmer_model_desc_t desc;
    glimmer_draft_desc_t ddesc;
    int hasDraft;
    uint32_t maxCtx;
    int nDraft;
    NSUInteger pageSize;
    char devName[128];
    char quantName[64];
}
@property (nonatomic, strong) id<MTLDevice> dev;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLLibrary> lib;
@property (nonatomic, strong) NSMutableArray<id<MTLBuffer>> *ownedBufs;

/* Pipelines */
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Mv;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Mm;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8Mv;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8Mm;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseMv;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseMm;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Mv;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Mm;
@property (nonatomic, strong) id<MTLComputePipelineState> pEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> pRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pQkNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pRope;
@property (nonatomic, strong) id<MTLComputePipelineState> pKvStore;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnGate;
@property (nonatomic, strong) id<MTLComputePipelineState> pSwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pVecAdd;
@property (nonatomic, strong) id<MTLComputePipelineState> pSoftcap;
@property (nonatomic, strong) id<MTLComputePipelineState> pArgmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pCaptureH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftConv;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftKvStore;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftAttn;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftTopk16;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftSelChain;

/* Target Weights */
@property (nonatomic, strong) GlimmerLin *embedTokens;
@property (nonatomic, strong) GlimmerLin *lmHead;
@property (nonatomic, strong) GlimmerBufRef *finalNorm;
@property (nonatomic, strong) NSMutableArray<GlimmerLayer *> *layers;

/* Draft Weights */
@property (nonatomic, strong) GlimmerLin *draftFc;
@property (nonatomic, strong) GlimmerBufRef *draftHiddenNorm;
@property (nonatomic, strong) GlimmerBufRef *draftFinalNorm;
@property (nonatomic, strong) GlimmerLin *draftSelProj;
@property (nonatomic, strong) GlimmerBufRef *draftPredCb;
@property (nonatomic, strong) GlimmerBufRef *draftSuccCb;
@property (nonatomic, strong) GlimmerBufRef *draftMaskEmb;
@property (nonatomic, strong) NSMutableArray<GlimmerDraftLayer *> *draftLayers;
@property (nonatomic, strong) id<MTLBuffer> draftKv;

/* Target & Draft Scratch Buffers */
@property (nonatomic, assign) uint32_t scratchCapT;
@property (nonatomic, strong) id<MTLBuffer> bToks;
@property (nonatomic, strong) id<MTLBuffer> bX;
@property (nonatomic, strong) id<MTLBuffer> bNorm;
@property (nonatomic, strong) id<MTLBuffer> bSub;
@property (nonatomic, strong) id<MTLBuffer> bQ;
@property (nonatomic, strong) id<MTLBuffer> bK;
@property (nonatomic, strong) id<MTLBuffer> bV;
@property (nonatomic, strong) id<MTLBuffer> bGate;
@property (nonatomic, strong) id<MTLBuffer> bAttn;
@property (nonatomic, strong) id<MTLBuffer> bFfGate;
@property (nonatomic, strong) id<MTLBuffer> bFfUp;
@property (nonatomic, strong) id<MTLBuffer> bLogits;
@property (nonatomic, strong) id<MTLBuffer> bArgmax;
@property (nonatomic, strong) id<MTLBuffer> bCapturedH;

@property (nonatomic, strong) id<MTLBuffer> bDraftToks;
@property (nonatomic, strong) id<MTLBuffer> bDraftX;
@property (nonatomic, strong) id<MTLBuffer> bDraftNorm;
@property (nonatomic, strong) id<MTLBuffer> bDraftDyn;
@property (nonatomic, strong) id<MTLBuffer> bDraftConv;
@property (nonatomic, strong) id<MTLBuffer> bDraftQ;
@property (nonatomic, strong) id<MTLBuffer> bDraftK;
@property (nonatomic, strong) id<MTLBuffer> bDraftV;
@property (nonatomic, strong) id<MTLBuffer> bDraftAttn;
@property (nonatomic, strong) id<MTLBuffer> bDraftProj;
@property (nonatomic, strong) id<MTLBuffer> bDraftFfGate;
@property (nonatomic, strong) id<MTLBuffer> bDraftFfUp;
@property (nonatomic, strong) id<MTLBuffer> bDraftLogits;
@property (nonatomic, strong) id<MTLBuffer> bDraftSelH;
@property (nonatomic, strong) id<MTLBuffer> bDraftCandIds;
@property (nonatomic, strong) id<MTLBuffer> bDraftCandVals;
@property (nonatomic, strong) id<MTLBuffer> bDraftOutIds;
@end

@implementation GlimmerCtx
- (void)dealloc
{
    _embedTokens = nil;
    _lmHead = nil;
    _finalNorm = nil;
    _layers = nil;
    _draftFc = nil;
    _draftHiddenNorm = nil;
    _draftFinalNorm = nil;
    _draftSelProj = nil;
    _draftPredCb = nil;
    _draftSuccCb = nil;
    _draftMaskEmb = nil;
    _draftLayers = nil;
    [_ownedBufs removeAllObjects];
    _ownedBufs = nil;
    if (stTargetOpen) { st_model_close(&stTarget); stTargetOpen = 0; }
    if (stDraftOpen) { st_model_close(&stDraft); stDraftOpen = 0; }
    if (tokOpen) { hf_tokenizer_free(&tok); tokOpen = 0; }
}
@end

/* ============================================================================
 * Shader Compilation & Tensor Wrapping
 * ============================================================================ */

static id<MTLComputePipelineState> gl_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "glimmer: shader function %s not found\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "glimmer: PSO %s failed: %s\n", name.UTF8String,
                err.localizedDescription.UTF8String);
    }
    return pso;
}

static int gl_compile_shaders(GlimmerCtx *ctx, const char *shader_path)
{
    const char *path = (shader_path && shader_path[0]) ? shader_path : "src/metal/glimmer.metal";
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path]
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) {
        fprintf(stderr, "glimmer: failed to read %s: %s\n", path,
                err.localizedDescription.UTF8String);
        return -1;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
    }
    ctx.lib = [ctx.dev newLibraryWithSource:src options:opts error:&err];
    if (!ctx.lib) {
        fprintf(stderr, "glimmer: Metal compile failed:\n%s\n",
                err.localizedDescription.UTF8String);
        return -1;
    }
    ctx.pAffine4Mv    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_f32");
    ctx.pAffine4Mm    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matmul_f32");
    ctx.pAffine8Mv    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine8_matvec_f32");
    ctx.pAffine8Mm    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine8_matmul_f32");
    ctx.pDenseMv      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_matvec_f32");
    ctx.pDenseMm      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_matmul_f32");
    ctx.pFq4Mv        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_matvec_f32");
    ctx.pFq4Mm        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_matmul_f32");
    ctx.pEmbed        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_embed_f32");
    ctx.pRmsNorm      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_rmsnorm_f32");
    ctx.pQkNorm       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_qk_norm_f32");
    ctx.pRope         = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_rope_half_split_f32");
    ctx.pKvStore      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_kv_store_bf16");
    ctx.pAttnGate     = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_attn_gate_f32");
    ctx.pSwiGlu       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_swiglu_f32");
    ctx.pVecAdd       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_vec_add_f32");
    ctx.pSoftcap      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_softcap_f32");
    ctx.pArgmax       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_argmax_f32");
    ctx.pCaptureH     = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_capture_h_f32");
    ctx.pDraftConv    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_conv_f32");
    ctx.pDraftKvStore = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_context_kv_store_f32");
    ctx.pDraftAttn    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_attn_f32");
    ctx.pDraftTopk16  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_topk16_f32");
    ctx.pDraftSelChain = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_select_chain_f32");

    if (!ctx.pAffine4Mv || !ctx.pAffine4Mm || !ctx.pAffine8Mv || !ctx.pAffine8Mm ||
        !ctx.pDenseMv || !ctx.pDenseMm || !ctx.pFq4Mv || !ctx.pFq4Mm ||
        !ctx.pEmbed || !ctx.pRmsNorm || !ctx.pQkNorm || !ctx.pRope ||
        !ctx.pKvStore || !ctx.pAttnGate || !ctx.pSwiGlu || !ctx.pVecAdd ||
        !ctx.pSoftcap || !ctx.pArgmax || !ctx.pCaptureH || !ctx.pDraftConv ||
        !ctx.pDraftKvStore || !ctx.pDraftAttn || !ctx.pDraftTopk16 || !ctx.pDraftSelChain) {
        return -1;
    }
    return 0;
}

static GlimmerBufRef *gl_wrap_tensor(GlimmerCtx *ctx, const st_model_t *st, const st_tensor_t *t)
{
    if (!t) return nil;
    const st_shard_t *sh = &st->shards[t->shard];
    if (t->offset + t->nbytes > sh->file_size) return nil;
    uint64_t pg = (uint64_t)ctx->pageSize;
    uint64_t st_off = t->offset & ~(pg - 1ULL);
    uint64_t en_off = (t->offset + t->nbytes + pg - 1ULL) & ~(pg - 1ULL);
    uint64_t file_al = ((uint64_t)sh->file_size + pg - 1ULL) & ~(pg - 1ULL);
    if (en_off > file_al) en_off = file_al;
    uint64_t len = en_off - st_off;
    id<MTLBuffer> mb = [ctx.dev newBufferWithBytesNoCopy:(uint8_t *)sh->base + st_off
                                                  length:(NSUInteger)len
                                                 options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                             deallocator:nil];
    if (!mb) {
        /* Fallback copy if file tail isn't page-aligned for NoCopy */
        mb = [ctx.dev newBufferWithBytes:(uint8_t *)sh->base + t->offset
                                  length:(NSUInteger)t->nbytes
                                 options:MTLResourceStorageModeShared];
        if (!mb) return nil;
        [ctx.ownedBufs addObject:mb];
        GlimmerBufRef *r = [GlimmerBufRef new];
        r.buf = mb;
        r.off = 0;
        r.dtype = st_to_scalar_dtype(t->dtype);
        return r;
    }
    [ctx.ownedBufs addObject:mb];
    GlimmerBufRef *r = [GlimmerBufRef new];
    r.buf = mb;
    r.off = t->offset - st_off;
    r.dtype = st_to_scalar_dtype(t->dtype);
    return r;
}

static GlimmerBufRef *gl_load_buf(GlimmerCtx *ctx, const st_model_t *st, const char *name)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "glimmer: missing tensor %s\n", name);
        return nil;
    }
    GlimmerBufRef *r = gl_wrap_tensor(ctx, st, t);
    if (!r || r.dtype == 0xFFFFFFFFu) {
        fprintf(stderr, "glimmer: unsupported scalar tensor dtype for %s\n", name);
        return nil;
    }
    return r;
}

static const gl_quant_override_t *find_override(const gl_parsed_cfg_t *pc, const char *base_name)
{
    if (!pc) return NULL;
    for (uint32_t i = 0; i < pc->n_overrides; i++) {
        if (strcmp(pc->overrides[i].name, base_name) == 0) return &pc->overrides[i];
    }
    return NULL;
}

static GlimmerLin *gl_load_lin(GlimmerCtx *ctx, const st_model_t *st, const char *base_name,
                               int default_bits, int default_gs, const gl_parsed_cfg_t *pc,
                               uint32_t exp_N, uint32_t exp_K)
{
    char n_w[512], n_s[512], n_b[512], n_wp[512], n_ws[512], n_wo[512];
    snprintf(n_wp, sizeof(n_wp), "%s.weight_packed", base_name);
    snprintf(n_ws, sizeof(n_ws), "%s.weight_scale", base_name);
    snprintf(n_wo, sizeof(n_wo), "%s.weight_offset", base_name);

    const st_tensor_t *twp = st_find(st, n_wp);
    if (twp) {
        const st_tensor_t *tws = st_find(st, n_ws);
        const st_tensor_t *two = st_find(st, n_wo);
        if (!tws || !two || twp->ndim != 2 || tws->ndim != 2 || two->ndim != 2 ||
            twp->dtype != ST_U8 || tws->dtype != ST_F16 || two->dtype != ST_F16) {
            fprintf(stderr, "glimmer: invalid fractional_q4 tensors for %s\n", base_name);
            return nil;
        }
        uint32_t N = (uint32_t)twp->shape[0];
        uint32_t K = (uint32_t)twp->shape[1] * 2U;
        uint32_t n_groups = (uint32_t)tws->shape[1];
        if (N != exp_N || K != exp_K || n_groups == 0 || (K % n_groups) != 0) {
            fprintf(stderr, "glimmer: shape mismatch for %s (%u x %u vs expected %u x %u)\n",
                    base_name, N, K, exp_N, exp_K);
            return nil;
        }
        GlimmerBufRef *rw = gl_wrap_tensor(ctx, st, twp);
        GlimmerBufRef *rs = gl_wrap_tensor(ctx, st, tws);
        GlimmerBufRef *ro = gl_wrap_tensor(ctx, st, two);
        if (!rw || !rs || !ro) return nil;
        GlimmerLin *lin = [GlimmerLin new];
        lin.kind = GL_LIN_FQ4;
        lin.wBuf = rw.buf; lin.wOff = rw.off;
        lin.sBuf = rs.buf; lin.sOff = rs.off;
        lin.bBuf = ro.buf; lin.bOff = ro.off;
        lin.N = N; lin.K = K;
        lin.groupSize = K / n_groups;
        lin.dtype = 1;
        return lin;
    }

    snprintf(n_w, sizeof(n_w), "%s.weight", base_name);
    snprintf(n_s, sizeof(n_s), "%s.scales", base_name);
    snprintf(n_b, sizeof(n_b), "%s.biases", base_name);
    const st_tensor_t *tw = st_find(st, n_w);
    const st_tensor_t *ts = st_find(st, n_s);
    const st_tensor_t *tb = st_find(st, n_b);
    if (!tw || tw->ndim != 2) {
        fprintf(stderr, "glimmer: missing/invalid weight %s\n", n_w);
        return nil;
    }

    if (ts && tb && tw->dtype == ST_U32) {
        const gl_quant_override_t *ov = find_override(pc, base_name);
        int bits = ov ? ov->bits : (default_bits > 0 ? default_bits : 4);
        int gs = ov ? ov->group_size : (default_gs > 0 ? default_gs : 64);
        uint32_t N = (uint32_t)tw->shape[0];
        uint32_t K_from_w = (uint32_t)tw->shape[1] * (uint32_t)(32 / bits);
        if (ts->ndim != 2 || tb->ndim != 2 || ts->shape[0] != N || tb->shape[0] != N ||
            ts->shape[1] != tb->shape[1] || ts->shape[1] == 0) {
            fprintf(stderr, "glimmer: invalid scales/biases for %s\n", base_name);
            return nil;
        }
        uint32_t n_groups = (uint32_t)ts->shape[1];
        if (K_from_w != exp_K) {
            /* Check if override bits wasn't matched by prefix; infer bits from K_from_w */
            if ((uint32_t)tw->shape[1] * 8U == exp_K) bits = 4;
            else if ((uint32_t)tw->shape[1] * 4U == exp_K) bits = 8;
            else {
                fprintf(stderr, "glimmer: affine shape mismatch for %s (N=%u K=%u vs %u x %u)\n",
                        base_name, N, K_from_w, exp_N, exp_K);
                return nil;
            }
        }
        if (N != exp_N || (exp_K % n_groups) != 0) {
            fprintf(stderr, "glimmer: affine group mismatch for %s\n", base_name);
            return nil;
        }
        gs = (int)(exp_K / n_groups);
        uint32_t sdt = st_to_scalar_dtype(ts->dtype);
        if (sdt == 0xFFFFFFFFu || st_to_scalar_dtype(tb->dtype) != sdt) {
            fprintf(stderr, "glimmer: unsupported scale/bias dtype for %s\n", base_name);
            return nil;
        }
        GlimmerBufRef *rw = gl_wrap_tensor(ctx, st, tw);
        GlimmerBufRef *rs = gl_wrap_tensor(ctx, st, ts);
        GlimmerBufRef *rb = gl_wrap_tensor(ctx, st, tb);
        if (!rw || !rs || !rb) return nil;
        GlimmerLin *lin = [GlimmerLin new];
        lin.kind = (bits == 8) ? GL_LIN_AFFINE8 : GL_LIN_AFFINE4;
        lin.wBuf = rw.buf; lin.wOff = rw.off;
        lin.sBuf = rs.buf; lin.sOff = rs.off;
        lin.bBuf = rb.buf; lin.bOff = rb.off;
        lin.N = N; lin.K = exp_K;
        lin.groupSize = (uint32_t)gs;
        lin.dtype = sdt;
        return lin;
    }

    /* Unquantized dense tensor (F32 / F16 / BF16) */
    uint32_t dt = st_to_scalar_dtype(tw->dtype);
    if (dt == 0xFFFFFFFFu || (uint32_t)tw->shape[0] != exp_N || (uint32_t)tw->shape[1] != exp_K) {
        fprintf(stderr, "glimmer: dense weight mismatch for %s\n", n_w);
        return nil;
    }
    GlimmerBufRef *rw = gl_wrap_tensor(ctx, st, tw);
    if (!rw) return nil;
    GlimmerLin *lin = [GlimmerLin new];
    lin.kind = GL_LIN_DENSE;
    lin.wBuf = rw.buf; lin.wOff = rw.off;
    lin.N = exp_N; lin.K = exp_K;
    lin.dtype = dt;
    return lin;
}

/* ============================================================================
 * Command Encoding Helpers
 * ============================================================================ */

static void gl_enc_lin(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, GlimmerLin *lin,
                       id<MTLBuffer> yBuf, uint64_t yOff,
                       id<MTLBuffer> xBuf, uint64_t xOff,
                       uint32_t T, uint32_t addRes)
{
    if (lin.kind == GL_LIN_AFFINE4 || lin.kind == GL_LIN_AFFINE8) {
        gl_affine_p_t p = { lin.N, lin.K, T, lin.groupSize, (lin.kind == GL_LIN_AFFINE8) ? 8u : 4u, lin.dtype, addRes, 0 };
        id<MTLComputePipelineState> pso = (T == 1)
            ? ((lin.kind == GL_LIN_AFFINE8) ? ctx.pAffine8Mv : ctx.pAffine4Mv)
            : ((lin.kind == GL_LIN_AFFINE8) ? ctx.pAffine8Mm : ctx.pAffine4Mm);
        [enc setComputePipelineState:pso];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
        [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
        [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
        [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
        [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        NSUInteger ntgx = (lin.N + 3u) >> 2;
        NSUInteger ntgy = (T == 1) ? 1u : ((T + 7u) >> 3);
        [enc dispatchThreadgroups:MTLSizeMake(ntgx, ntgy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (lin.kind == GL_LIN_FQ4) {
        gl_fq4_p_t p = { lin.N, lin.K, T, lin.groupSize, addRes, {0, 0, 0} };
        [enc setComputePipelineState:(T == 1) ? ctx.pFq4Mv : ctx.pFq4Mm];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
        [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
        [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
        [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
        [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        NSUInteger ntgx = (lin.N + 3u) >> 2;
        NSUInteger ntgy = (T == 1) ? 1u : ((T + 7u) >> 3);
        [enc dispatchThreadgroups:MTLSizeMake(ntgx, ntgy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        gl_dense_p_t p = { lin.N, lin.K, T, lin.dtype, addRes, {0, 0, 0} };
        [enc setComputePipelineState:(T == 1) ? ctx.pDenseMv : ctx.pDenseMm];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
        [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
        [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        NSUInteger ntgx = (lin.N + 3u) >> 2;
        NSUInteger ntgy = (T == 1) ? 1u : ((T + 7u) >> 3);
        [enc dispatchThreadgroups:MTLSizeMake(ntgx, ntgy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void gl_enc_rmsnorm(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> outBuf, uint64_t outOff,
                           id<MTLBuffer> xBuf, uint64_t xOff,
                           GlimmerBufRef *wRef, uint32_t T, uint32_t hidden,
                           uint32_t mode, uint32_t addRes, float eps)
{
    gl_norm_p_t p = { T, hidden, mode, wRef ? wRef.dtype : 0u, addRes, eps, {0, 0} };
    [enc setComputePipelineState:ctx.pRmsNorm];
    [enc setBuffer:outBuf offset:(NSUInteger)outOff atIndex:0];
    [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:1];
    [enc setBuffer:(wRef ? wRef.buf : xBuf) offset:(NSUInteger)(wRef ? wRef.off : 0) atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gl_enc_embed(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> outBuf, id<MTLBuffer> tokBuf, uint32_t T)
{
    GlimmerLin *emb = ctx.embedTokens;
    uint32_t bits = (emb.kind == GL_LIN_AFFINE4) ? 4u : ((emb.kind == GL_LIN_AFFINE8) ? 8u : 0u);
    gl_embed_p_t p = { T, emb.N, emb.K, emb.groupSize ? emb.groupSize : 64u, bits, emb.dtype, {0, 0} };
    [enc setComputePipelineState:ctx.pEmbed];
    [enc setBuffer:outBuf offset:0 atIndex:0];
    [enc setBuffer:tokBuf offset:0 atIndex:1];
    [enc setBuffer:emb.wBuf offset:(NSUInteger)emb.wOff atIndex:2];
    [enc setBuffer:(emb.sBuf ? emb.sBuf : emb.wBuf) offset:(NSUInteger)(emb.sBuf ? emb.sOff : 0) atIndex:3];
    [enc setBuffer:(emb.bBuf ? emb.bBuf : emb.wBuf) offset:(NSUInteger)(emb.bBuf ? emb.bOff : 0) atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(emb.K, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static int gl_ensure_scratch(GlimmerCtx *ctx, uint32_t needT)
{
    if (needT <= ctx.scratchCapT) return 0;
    uint32_t cap = ctx.scratchCapT ? ctx.scratchCapT : 16u;
    while (cap < needT) cap *= 2u;
    MTLResourceOptions opts = MTLResourceStorageModeShared;

    uint32_t H = ctx->desc.hidden_size;
    uint32_t Qw = ctx->desc.n_heads * ctx->desc.head_dim;
    uint32_t KVw = ctx->desc.n_kv_heads * ctx->desc.head_dim;
    uint32_t FF = ctx->desc.intermediate_size;
    uint32_t V = ctx->desc.vocab_size;

    ctx.bToks   = [ctx.dev newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opts];
    ctx.bX      = [ctx.dev newBufferWithLength:(size_t)cap * H * sizeof(float) options:opts];
    ctx.bNorm   = [ctx.dev newBufferWithLength:(size_t)cap * H * sizeof(float) options:opts];
    ctx.bSub    = [ctx.dev newBufferWithLength:(size_t)cap * H * sizeof(float) options:opts];
    ctx.bQ      = [ctx.dev newBufferWithLength:(size_t)cap * Qw * sizeof(float) options:opts];
    ctx.bK      = [ctx.dev newBufferWithLength:(size_t)cap * KVw * sizeof(float) options:opts];
    ctx.bV      = [ctx.dev newBufferWithLength:(size_t)cap * KVw * sizeof(float) options:opts];
    ctx.bGate   = [ctx.dev newBufferWithLength:(size_t)cap * Qw * sizeof(float) options:opts];
    ctx.bAttn   = [ctx.dev newBufferWithLength:(size_t)cap * Qw * sizeof(float) options:opts];
    ctx.bFfGate = [ctx.dev newBufferWithLength:(size_t)cap * FF * sizeof(float) options:opts];
    ctx.bFfUp   = [ctx.dev newBufferWithLength:(size_t)cap * FF * sizeof(float) options:opts];
    uint32_t logit_rows = cap < 32u ? cap : 32u;
    ctx.bLogits = [ctx.dev newBufferWithLength:(size_t)logit_rows * V * sizeof(float) options:opts];
    ctx.bArgmax = [ctx.dev newBufferWithLength:(size_t)logit_rows * sizeof(int32_t) options:opts];
    if (!ctx.bToks || !ctx.bX || !ctx.bNorm || !ctx.bSub || !ctx.bQ || !ctx.bK ||
        !ctx.bV || !ctx.bGate || !ctx.bAttn || !ctx.bFfGate || !ctx.bFfUp ||
        !ctx.bLogits || !ctx.bArgmax) {
        return -1;
    }
    if (ctx->hasDraft) {
        uint32_t ntap = ctx->ddesc.n_target_layers;
        ctx.bCapturedH = [ctx.dev newBufferWithLength:(size_t)cap * ntap * H * sizeof(float) options:opts];
        if (!ctx.bCapturedH) return -1;
    }
    ctx.scratchCapT = cap;
    return 0;
}

static int gl_alloc_draft_scratch(GlimmerCtx *ctx)
{
    if (!ctx->hasDraft) return 0;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    uint32_t B = ctx->ddesc.block_size > 16u ? ctx->ddesc.block_size : 16u;
    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t Qw = ctx->ddesc.n_heads * ctx->ddesc.head_dim;
    uint32_t KVw = ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim;
    uint32_t FF = ctx->ddesc.intermediate_size;
    uint32_t cgs = ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u;
    uint32_t DynW = 4u * (H / cgs);
    uint32_t V = ctx->ddesc.vocab_size;
    uint32_t R = ctx->ddesc.selector_rank ? ctx->ddesc.selector_rank : 256u;

    /* Scratch capacity covers max(B, prefill_chunk) for context commit */
    uint32_t max_rows = 512u;
    if (B > max_rows) max_rows = B;

    ctx.bDraftToks    = [ctx.dev newBufferWithLength:(size_t)B * sizeof(int32_t) options:opts];
    ctx.bDraftX       = [ctx.dev newBufferWithLength:(size_t)max_rows * H * sizeof(float) options:opts];
    ctx.bDraftNorm    = [ctx.dev newBufferWithLength:(size_t)B * H * sizeof(float) options:opts];
    ctx.bDraftDyn     = [ctx.dev newBufferWithLength:(size_t)B * DynW * sizeof(float) options:opts];
    ctx.bDraftConv    = [ctx.dev newBufferWithLength:(size_t)B * H * sizeof(float) options:opts];
    ctx.bDraftQ       = [ctx.dev newBufferWithLength:(size_t)B * Qw * sizeof(float) options:opts];
    ctx.bDraftK       = [ctx.dev newBufferWithLength:(size_t)max_rows * KVw * sizeof(float) options:opts];
    ctx.bDraftV       = [ctx.dev newBufferWithLength:(size_t)max_rows * KVw * sizeof(float) options:opts];
    ctx.bDraftAttn    = [ctx.dev newBufferWithLength:(size_t)B * Qw * sizeof(float) options:opts];
    ctx.bDraftProj    = [ctx.dev newBufferWithLength:(size_t)B * H * sizeof(float) options:opts];
    ctx.bDraftFfGate  = [ctx.dev newBufferWithLength:(size_t)B * FF * sizeof(float) options:opts];
    ctx.bDraftFfUp    = [ctx.dev newBufferWithLength:(size_t)B * FF * sizeof(float) options:opts];
    ctx.bDraftLogits  = [ctx.dev newBufferWithLength:(size_t)B * V * sizeof(float) options:opts];
    ctx.bDraftSelH    = [ctx.dev newBufferWithLength:(size_t)B * R * sizeof(float) options:opts];
    ctx.bDraftCandIds = [ctx.dev newBufferWithLength:(size_t)B * 16u * sizeof(int32_t) options:opts];
    ctx.bDraftCandVals = [ctx.dev newBufferWithLength:(size_t)B * 16u * sizeof(float) options:opts];
    ctx.bDraftOutIds  = [ctx.dev newBufferWithLength:(size_t)B * sizeof(int32_t) options:opts];

    size_t dkv_bytes = (size_t)ctx->maxCtx * ctx->ddesc.n_layers * 2u * KVw * sizeof(uint16_t);
    ctx.draftKv = [ctx.dev newBufferWithLength:dkv_bytes options:opts];
    if (!ctx.bDraftToks || !ctx.bDraftX || !ctx.bDraftNorm || !ctx.bDraftDyn ||
        !ctx.bDraftConv || !ctx.bDraftQ || !ctx.bDraftK || !ctx.bDraftV ||
        !ctx.bDraftAttn || !ctx.bDraftProj || !ctx.bDraftFfGate || !ctx.bDraftFfUp ||
        !ctx.bDraftLogits || !ctx.bDraftSelH || !ctx.bDraftCandIds ||
        !ctx.bDraftCandVals || !ctx.bDraftOutIds || !ctx.draftKv) {
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Target & Draft Forward Passes
 * ============================================================================ */

/* need_logits: 0 = none, 1 = last row only, 2 = all T rows */
static int gl_forward_tokens(GlimmerCtx *ctx, const int32_t *tokens, uint32_t T,
                             uint32_t start_pos, int need_logits, int capture_draft_h,
                             double *gpu_sec)
{
    if (T == 0 || start_pos + T > ctx->maxCtx) return -1;
    if (gl_ensure_scratch(ctx, T) != 0) return -1;

    @autoreleasepool {
        memcpy(ctx.bToks.contents, tokens, (size_t)T * sizeof(int32_t));
        uint32_t H = ctx->desc.hidden_size;
        uint32_t Qw = ctx->desc.n_heads * ctx->desc.head_dim;
        uint32_t KVw = ctx->desc.n_kv_heads * ctx->desc.head_dim;
        uint32_t FF = ctx->desc.intermediate_size;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        gl_enc_embed(ctx, enc, ctx.bX, ctx.bToks, T);
        /* Unweighted token norm before layer 0 */
        gl_enc_rmsnorm(ctx, enc, ctx.bX, 0, ctx.bX, 0, nil, T, H, 0u, 0u, ctx->desc.rms_norm_eps);

        for (uint32_t li = 0; li < ctx->desc.n_layers; li++) {
            GlimmerLayer *ly = ctx.layers[li];
            /* Pre-attention centered RMSNorm */
            gl_enc_rmsnorm(ctx, enc, ctx.bNorm, 0, ctx.bX, 0, ly.inputNorm, T, H, 2u, 0u, ctx->desc.rms_norm_eps);

            gl_enc_lin(ctx, enc, ly.qProj, ctx.bQ, 0, ctx.bNorm, 0, T, 0u);
            gl_enc_lin(ctx, enc, ly.kProj, ctx.bK, 0, ctx.bNorm, 0, T, 0u);
            gl_enc_lin(ctx, enc, ly.vProj, ctx.bV, 0, ctx.bNorm, 0, T, 0u);
            gl_enc_lin(ctx, enc, ly.gateProj, ctx.bGate, 0, ctx.bNorm, 0, T, 0u);

            gl_qk_norm_p_t qkp = { T, ctx->desc.n_heads, ctx->desc.n_kv_heads, ctx->desc.head_dim,
                                   ctx->desc.rms_norm_eps, ctx->desc.qk_scale_factor, 0u, 0u };
            [enc setComputePipelineState:ctx.pQkNorm];
            [enc setBuffer:ctx.bQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bK offset:0 atIndex:1];
            [enc setBuffer:ctx.bQ offset:0 atIndex:2];
            [enc setBuffer:ctx.bK offset:0 atIndex:3];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T * (ctx->desc.n_heads + ctx->desc.n_kv_heads), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            if (ly.ropeTheta > 0.0f) {
                gl_rope_p_t rpq = { T, ctx->desc.n_heads, ctx->desc.head_dim, start_pos, ly.ropeTheta, {0, 0, 0} };
                [enc setComputePipelineState:ctx.pRope];
                [enc setBuffer:ctx.bQ offset:0 atIndex:0];
                [enc setBytes:&rpq length:sizeof(rpq) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(ctx->desc.head_dim >> 1, ctx->desc.n_heads, T)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                gl_rope_p_t rpk = { T, ctx->desc.n_kv_heads, ctx->desc.head_dim, start_pos, ly.ropeTheta, {0, 0, 0} };
                [enc setComputePipelineState:ctx.pRope];
                [enc setBuffer:ctx.bK offset:0 atIndex:0];
                [enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(ctx->desc.head_dim >> 1, ctx->desc.n_kv_heads, T)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            gl_kv_store_p_t ksp = { T, ctx->desc.n_kv_heads, ctx->desc.head_dim, start_pos, ctx->maxCtx, li, ctx->desc.n_layers, 0 };
            [enc setComputePipelineState:ctx.pKvStore];
            [enc setBuffer:ly.kvCache offset:0 atIndex:0];
            [enc setBuffer:ctx.bK offset:0 atIndex:1];
            [enc setBuffer:ctx.bV offset:0 atIndex:2];
            [enc setBytes:&ksp length:sizeof(ksp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(KVw, T, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            uint32_t sw = ly.isSliding ? ctx->desc.sliding_window : 0u;
            gl_attn_p_t ap = { T, start_pos, ctx->desc.n_heads, ctx->desc.n_kv_heads, ctx->desc.head_dim, sw, 1u, 1u };
            [enc setComputePipelineState:ctx.pAttnGate];
            [enc setBuffer:ctx.bAttn offset:0 atIndex:0];
            [enc setBuffer:ctx.bQ offset:0 atIndex:1];
            [enc setBuffer:ly.kvCache offset:0 atIndex:2];
            [enc setBuffer:ctx.bGate offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->desc.n_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            (void)Qw;
            gl_enc_lin(ctx, enc, ly.oProj, ctx.bSub, 0, ctx.bAttn, 0, T, 0u);
            /* Post-attention centered RMSNorm + residual add */
            gl_enc_rmsnorm(ctx, enc, ctx.bX, 0, ctx.bSub, 0, ly.postAttnNorm, T, H, 2u, 1u, ctx->desc.post_norm_eps);

            /* Pre-FFN centered RMSNorm */
            gl_enc_rmsnorm(ctx, enc, ctx.bNorm, 0, ctx.bX, 0, ly.preFfnNorm, T, H, 2u, 0u, ctx->desc.rms_norm_eps);
            gl_enc_lin(ctx, enc, ly.mlpGate, ctx.bFfGate, 0, ctx.bNorm, 0, T, 0u);
            gl_enc_lin(ctx, enc, ly.mlpUp, ctx.bFfUp, 0, ctx.bNorm, 0, T, 0u);

            uint32_t n_ff = T * FF;
            [enc setComputePipelineState:ctx.pSwiGlu];
            [enc setBuffer:ctx.bFfGate offset:0 atIndex:0];
            [enc setBuffer:ctx.bFfGate offset:0 atIndex:1];
            [enc setBuffer:ctx.bFfUp offset:0 atIndex:2];
            [enc setBytes:&n_ff length:sizeof(n_ff) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gl_enc_lin(ctx, enc, ly.mlpDown, ctx.bSub, 0, ctx.bFfGate, 0, T, 0u);
            /* Post-FFN centered RMSNorm + residual add */
            gl_enc_rmsnorm(ctx, enc, ctx.bX, 0, ctx.bSub, 0, ly.postFfnNorm, T, H, 2u, 1u, ctx->desc.post_norm_eps);

            if (capture_draft_h && ctx->hasDraft && ly.draftTapSlot >= 0) {
                gl_cap_p_t cp = { T, H, ctx->ddesc.n_target_layers, (uint32_t)ly.draftTapSlot };
                [enc setComputePipelineState:ctx.pCaptureH];
                [enc setBuffer:ctx.bCapturedH offset:0 atIndex:0];
                [enc setBuffer:ctx.bX offset:0 atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(H, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        if (need_logits > 0) {
            uint32_t l_rows = (need_logits == 2) ? T : 1u;
            uint64_t x_off = (need_logits == 2) ? 0ULL : (uint64_t)(T - 1u) * H * sizeof(float);
            gl_enc_rmsnorm(ctx, enc, ctx.bNorm, 0, ctx.bX, x_off, ctx.finalNorm, l_rows, H, 1u, 0u, ctx->desc.rms_norm_eps);
            gl_enc_lin(ctx, enc, ctx.lmHead, ctx.bLogits, 0, ctx.bNorm, 0, l_rows, 0u);

            gl_softcap_p_t scp = { l_rows * ctx->desc.vocab_size, (float)ctx->desc.output_multiplier, ctx->desc.logit_softcap, 0u };
            [enc setComputePipelineState:ctx.pSoftcap];
            [enc setBuffer:ctx.bLogits offset:0 atIndex:0];
            [enc setBytes:&scp length:sizeof(scp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(scp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gl_topk_p_t akp = { l_rows, ctx->desc.vocab_size, {0, 0} };
            [enc setComputePipelineState:ctx.pArgmax];
            [enc setBuffer:ctx.bArgmax offset:0 atIndex:0];
            [enc setBuffer:ctx.bLogits offset:0 atIndex:1];
            [enc setBytes:&akp length:sizeof(akp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(l_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        return 0;
    }
}

static int gl_run_head_on_bx(GlimmerCtx *ctx, double *gpu_sec)
{
    @autoreleasepool {
        uint32_t H = ctx->desc.hidden_size;
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        gl_enc_rmsnorm(ctx, enc, ctx.bNorm, 0, ctx.bX, 0, ctx.finalNorm, 1u, H, 1u, 0u, ctx->desc.rms_norm_eps);
        gl_enc_lin(ctx, enc, ctx.lmHead, ctx.bLogits, 0, ctx.bNorm, 0, 1u, 0u);

        gl_softcap_p_t scp = { ctx->desc.vocab_size, (float)ctx->desc.output_multiplier, ctx->desc.logit_softcap, 0u };
        [enc setComputePipelineState:ctx.pSoftcap];
        [enc setBuffer:ctx.bLogits offset:0 atIndex:0];
        [enc setBytes:&scp length:sizeof(scp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(scp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        gl_topk_p_t akp = { 1u, ctx->desc.vocab_size, {0, 0} };
        [enc setComputePipelineState:ctx.pArgmax];
        [enc setBuffer:ctx.bArgmax offset:0 atIndex:0];
        [enc setBuffer:ctx.bLogits offset:0 atIndex:1];
        [enc setBytes:&akp length:sizeof(akp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        return 0;
    }
}

static int gl_draft_commit_ctx(GlimmerCtx *ctx, uint32_t T_commit, uint32_t start_pos, double *gpu_sec)
{
    if (!ctx->hasDraft || T_commit == 0) return 0;
    if (start_pos + T_commit > ctx->maxCtx) return -1;
    @autoreleasepool {
        uint32_t H = ctx->ddesc.hidden_size;
        uint32_t KVw = ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* fc(captured_h) -> hidden_norm */
        gl_enc_lin(ctx, enc, ctx.draftFc, ctx.bDraftX, 0, ctx.bCapturedH, 0, T_commit, 0u);
        gl_enc_rmsnorm(ctx, enc, ctx.bDraftX, 0, ctx.bDraftX, 0, ctx.draftHiddenNorm,
                       T_commit, H, 1u, 0u, ctx->ddesc.rms_norm_eps);

        for (uint32_t dl = 0; dl < ctx->ddesc.n_layers; dl++) {
            GlimmerDraftLayer *dly = ctx.draftLayers[dl];
            gl_enc_lin(ctx, enc, dly.kProj, ctx.bDraftK, 0, ctx.bDraftX, 0, T_commit, 0u);
            gl_enc_lin(ctx, enc, dly.vProj, ctx.bDraftV, 0, ctx.bDraftX, 0, T_commit, 0u);

            gl_qk_norm_p_t qkp = { T_commit, 0u, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                   ctx->ddesc.rms_norm_eps, 1.0f, 1u, 0u };
            [enc setComputePipelineState:ctx.pQkNorm];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:2];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:3];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T_commit * ctx->ddesc.n_kv_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gl_rope_p_t rpk = { T_commit, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim, start_pos, ctx->ddesc.rope_theta, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pRope];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:0];
            [enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(ctx->ddesc.head_dim >> 1, ctx->ddesc.n_kv_heads, T_commit)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            gl_kv_store_p_t ksp = { T_commit, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                    start_pos, ctx->maxCtx, dl, ctx->ddesc.n_layers, 0 };
            [enc setComputePipelineState:ctx.pDraftKvStore];
            [enc setBuffer:ctx.draftKv offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftV offset:0 atIndex:2];
            [enc setBytes:&ksp length:sizeof(ksp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(KVw, T_commit, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        return 0;
    }
}

static int gl_draft_propose(GlimmerCtx *ctx, int32_t anchor_tok, uint32_t ctx_len,
                            int n_draft, int32_t *out_draft_toks, double *gpu_sec)
{
    if (!ctx->hasDraft || n_draft <= 0) return -1;
    uint32_t rows = (uint32_t)(1 + n_draft);
    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t FF = ctx->ddesc.intermediate_size;
    uint32_t cgs = ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u;

    @autoreleasepool {
        int32_t *dt = (int32_t *)ctx.bDraftToks.contents;
        dt[0] = anchor_tok;
        for (int i = 1; i <= n_draft; i++) dt[i] = ctx->ddesc.mask_token_id;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* Draft reads target embed_tokens as stored (no tokenNorm) */
        gl_enc_embed(ctx, enc, ctx.bDraftX, ctx.bDraftToks, rows);

        /* Optional mask_embedding override for rows 1..n_draft */
        if (ctx.draftMaskEmb) {
            /* Copy on host after embed or skip if none; 30B assistant uses embed_tokens[201818] */
        }

        for (uint32_t dl = 0; dl < ctx->ddesc.n_layers; dl++) {
            GlimmerDraftLayer *dly = ctx.draftLayers[dl];

            /* Attention block with dynamic conv */
            gl_enc_rmsnorm(ctx, enc, ctx.bDraftNorm, 0, ctx.bDraftX, 0, dly.inputNorm,
                           rows, H, 1u, 0u, ctx->ddesc.rms_norm_eps);
            gl_enc_lin(ctx, enc, dly.attnConvKp, ctx.bDraftDyn, 0, ctx.bDraftNorm, 0, rows, 0u);

            gl_dconv_p_t cp0 = { rows, H, cgs, 0u, dly.attnConvBase.dtype, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pDraftConv];
            [enc setBuffer:ctx.bDraftConv offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftNorm offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
            [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:3];
            [enc setBuffer:ctx.bDraftX offset:0 atIndex:4];
            [enc setBytes:&cp0 length:sizeof(cp0) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gl_enc_lin(ctx, enc, dly.qProj, ctx.bDraftQ, 0, ctx.bDraftConv, 0, rows, 0u);
            gl_enc_lin(ctx, enc, dly.kProj, ctx.bDraftK, 0, ctx.bDraftConv, 0, rows, 0u);
            gl_enc_lin(ctx, enc, dly.vProj, ctx.bDraftV, 0, ctx.bDraftConv, 0, rows, 0u);

            gl_qk_norm_p_t qkp = { rows, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                   ctx->ddesc.rms_norm_eps, 1.0f, 1u, 0u };
            [enc setComputePipelineState:ctx.pQkNorm];
            [enc setBuffer:ctx.bDraftQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:2];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:3];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows * (ctx->ddesc.n_heads + ctx->ddesc.n_kv_heads), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gl_rope_p_t rpq = { rows, ctx->ddesc.n_heads, ctx->ddesc.head_dim, ctx_len, ctx->ddesc.rope_theta, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pRope];
            [enc setBuffer:ctx.bDraftQ offset:0 atIndex:0];
            [enc setBytes:&rpq length:sizeof(rpq) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(ctx->ddesc.head_dim >> 1, ctx->ddesc.n_heads, rows)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            gl_rope_p_t rpk = { rows, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim, ctx_len, ctx->ddesc.rope_theta, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pRope];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:0];
            [enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(ctx->ddesc.head_dim >> 1, ctx->ddesc.n_kv_heads, rows)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            gl_dattn_p_t dap = { rows, ctx_len, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                 ctx->ddesc.sliding_window, (uint32_t)ctx->ddesc.is_causal, dl, ctx->ddesc.n_layers, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pDraftAttn];
            [enc setBuffer:ctx.bDraftAttn offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftQ offset:0 atIndex:1];
            [enc setBuffer:ctx.draftKv offset:0 atIndex:2];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:3];
            [enc setBuffer:ctx.bDraftV offset:0 atIndex:4];
            [enc setBytes:&dap length:sizeof(dap) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->ddesc.n_heads, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gl_enc_lin(ctx, enc, dly.oProj, ctx.bDraftProj, 0, ctx.bDraftAttn, 0, rows, 0u);

            gl_dconv_p_t cp1 = { rows, H, cgs, 1u, dly.attnConvBase.dtype, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pDraftConv];
            [enc setBuffer:ctx.bDraftX offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftProj offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
            [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:3];
            [enc setBuffer:ctx.bDraftX offset:0 atIndex:4];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            /* MLP block with dynamic conv */
            gl_enc_rmsnorm(ctx, enc, ctx.bDraftNorm, 0, ctx.bDraftX, 0, dly.postAttnNorm,
                           rows, H, 1u, 0u, ctx->ddesc.rms_norm_eps);
            gl_enc_lin(ctx, enc, dly.mlpConvKp, ctx.bDraftDyn, 0, ctx.bDraftNorm, 0, rows, 0u);

            gl_dconv_p_t mp0 = { rows, H, cgs, 0u, dly.mlpConvBase.dtype, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pDraftConv];
            [enc setBuffer:ctx.bDraftConv offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftNorm offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
            [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:3];
            [enc setBuffer:ctx.bDraftX offset:0 atIndex:4];
            [enc setBytes:&mp0 length:sizeof(mp0) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gl_enc_lin(ctx, enc, dly.mlpGate, ctx.bDraftFfGate, 0, ctx.bDraftConv, 0, rows, 0u);
            gl_enc_lin(ctx, enc, dly.mlpUp, ctx.bDraftFfUp, 0, ctx.bDraftConv, 0, rows, 0u);

            uint32_t n_ff = rows * FF;
            [enc setComputePipelineState:ctx.pSwiGlu];
            [enc setBuffer:ctx.bDraftFfGate offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftFfGate offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftFfUp offset:0 atIndex:2];
            [enc setBytes:&n_ff length:sizeof(n_ff) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(n_ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gl_enc_lin(ctx, enc, dly.mlpDown, ctx.bDraftProj, 0, ctx.bDraftFfGate, 0, rows, 0u);

            gl_dconv_p_t mp1 = { rows, H, cgs, 1u, dly.mlpConvBase.dtype, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pDraftConv];
            [enc setBuffer:ctx.bDraftX offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftProj offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
            [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:3];
            [enc setBuffer:ctx.bDraftX offset:0 atIndex:4];
            [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
            [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        /* Final norm + shared target lm_head (NO softcap, NO output_multiplier) on proposal rows 1..n_draft */
        uint32_t prop_rows = (uint32_t)n_draft;
        uint64_t prop_off = (uint64_t)H * sizeof(float);
        gl_enc_rmsnorm(ctx, enc, ctx.bDraftNorm, 0, ctx.bDraftX, prop_off, ctx.draftFinalNorm,
                       prop_rows, H, 1u, 0u, ctx->ddesc.rms_norm_eps);
        gl_enc_lin(ctx, enc, ctx.lmHead, ctx.bDraftLogits, 0, ctx.bDraftNorm, 0, prop_rows, 0u);

        if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb &&
            ctx.draftPredCb.dtype == 0u && ctx.draftSuccCb.dtype == 0u) {
            gl_enc_lin(ctx, enc, ctx.draftSelProj, ctx.bDraftSelH, 0, ctx.bDraftNorm, 0, prop_rows, 0u);

            gl_topk_p_t tkp = { prop_rows, ctx->ddesc.vocab_size, {0, 0} };
            [enc setComputePipelineState:ctx.pDraftTopk16];
            [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftLogits offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(prop_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            gl_sel_p_t sp = { prop_rows, ctx->ddesc.vocab_size, ctx->ddesc.selector_rank, anchor_tok };
            [enc setComputePipelineState:ctx.pDraftSelChain];
            [enc setBuffer:ctx.bDraftOutIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:2];
            [enc setBuffer:ctx.bDraftSelH offset:0 atIndex:3];
            [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:4];
            [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            gl_topk_p_t akp = { prop_rows, ctx->ddesc.vocab_size, {0, 0} };
            [enc setComputePipelineState:ctx.pArgmax];
            [enc setBuffer:ctx.bDraftOutIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftLogits offset:0 atIndex:1];
            [enc setBytes:&akp length:sizeof(akp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(prop_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        if (gpu_sec) {
            double dt_s = cb.GPUEndTime - cb.GPUStartTime;
            if (dt_s > 0.0) *gpu_sec += dt_s;
        }
        memcpy(out_draft_toks, ctx.bDraftOutIds.contents, (size_t)n_draft * sizeof(int32_t));
        return 0;
    }
}

/* ============================================================================
 * Sampling Helper
 * ============================================================================ */

typedef struct {
    int32_t id;
    float   p;
} gl_cand_t;

static int cmp_cand_desc(const void *a, const void *b)
{
    const gl_cand_t *ca = (const gl_cand_t *)a;
    const gl_cand_t *cb = (const gl_cand_t *)b;
    return (ca->p < cb->p) ? 1 : ((ca->p > cb->p) ? -1 : 0);
}

static int32_t sample_logits_cpu(const float *logits, uint32_t vocab, float temp, float top_p,
                                 int top_k, uint64_t *rng)
{
    if (temp <= 1e-5f) {
        int32_t best_i = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = (int32_t)i; }
        }
        return best_i;
    }

    float max_l = -INFINITY;
    for (uint32_t i = 0; i < vocab; i++) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    float inv_t = 1.0f / temp;
    uint32_t k_cap = (top_k > 0 && (uint32_t)top_k < vocab) ? (uint32_t)top_k : 256u;
    if (k_cap > vocab) k_cap = vocab;

    gl_cand_t *cands = malloc(k_cap * sizeof(gl_cand_t));
    if (!cands) return 0;
    uint32_t n_cands = 0;
    float min_v = -INFINITY;
    uint32_t min_idx = 0;

    for (uint32_t i = 0; i < vocab; i++) {
        float lv = logits[i];
        if (n_cands < k_cap) {
            cands[n_cands++] = (gl_cand_t){ (int32_t)i, lv };
            if (n_cands == k_cap) {
                min_v = cands[0].p; min_idx = 0;
                for (uint32_t j = 1; j < k_cap; j++) {
                    if (cands[j].p < min_v) { min_v = cands[j].p; min_idx = j; }
                }
            }
        } else if (lv > min_v) {
            cands[min_idx] = (gl_cand_t){ (int32_t)i, lv };
            min_v = cands[0].p; min_idx = 0;
            for (uint32_t j = 1; j < k_cap; j++) {
                if (cands[j].p < min_v) { min_v = cands[j].p; min_idx = j; }
            }
        }
    }

    qsort(cands, n_cands, sizeof(gl_cand_t), cmp_cand_desc);
    double sum = 0.0;
    for (uint32_t i = 0; i < n_cands; i++) {
        cands[i].p = expf((cands[i].p - max_l) * inv_t);
        sum += (double)cands[i].p;
    }
    if (sum <= 0.0) { int32_t r = cands[0].id; free(cands); return r; }
    for (uint32_t i = 0; i < n_cands; i++) cands[i].p = (float)((double)cands[i].p / sum);

    float cum = 0.0f;
    uint32_t keep = n_cands;
    if (top_p > 0.0f && top_p < 1.0f) {
        for (uint32_t i = 0; i < n_cands; i++) {
            cum += cands[i].p;
            if (cum >= top_p) { keep = i + 1; break; }
        }
    } else {
        cum = 1.0f;
    }

    uint64_t x = *rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *rng = x;
    double u = (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    float target = (float)(u * (double)cum);
    float acc = 0.0f;
    int32_t chosen = cands[0].id;
    for (uint32_t i = 0; i < keep; i++) {
        acc += cands[i].p;
        if (acc >= target) { chosen = cands[i].id; break; }
    }
    free(cands);
    return chosen;
}

/* ============================================================================
 * Engine Lifecycle & Generation
 * ============================================================================ */

struct glimmer_engine {
    void             *box; /* bridged GlimmerCtx */
    nc_radix_cache_t *radix;
    nc_sam_t          sam;
    int               sam_ok;
    int32_t          *live_ids;
    size_t            live_cap;
    pthread_mutex_t   mu;
};

glimmer_engine_t *glimmer_engine_create(const char *model_dir, const char *shader_path,
                                        const char *draft_dir, uint32_t max_ctx, int n_draft)
{
    if (!model_dir) return NULL;
    @autoreleasepool {
        GlimmerCtx *ctx = [GlimmerCtx new];
        ctx.dev = MTLCreateSystemDefaultDevice();
        if (!ctx.dev) return NULL;
        ctx.queue = [ctx.dev newCommandQueue];
        if (!ctx.queue) return NULL;
        ctx.ownedBufs = [NSMutableArray array];
        ctx->pageSize = (NSUInteger)sysconf(_SC_PAGESIZE);
        if (ctx->pageSize == 0) ctx->pageSize = 16384;
        snprintf(ctx->devName, sizeof(ctx->devName), "%s",
                 ctx.dev.name ? ctx.dev.name.UTF8String : "Apple GPU");

        if (gl_compile_shaders(ctx, shader_path) != 0) return NULL;

        gl_parsed_cfg_t pc;
        if (parse_model_config(model_dir, &pc) != 0) {
            fprintf(stderr, "glimmer: failed to read %s/config.json\n", model_dir);
            return NULL;
        }
        if (st_model_open(&ctx->stTarget, model_dir) != 0) {
            fprintf(stderr, "glimmer: failed to open safetensors in %s\n", model_dir);
            gl_parsed_cfg_free(&pc);
            return NULL;
        }
        ctx->stTargetOpen = 1;
        detect_prefixes(&ctx->stTarget, &pc.desc);
        ctx->desc = pc.desc;

        if (hf_tokenizer_load(&ctx->tok, model_dir) != 0) {
            fprintf(stderr, "glimmer: failed to load tokenizer in %s\n", model_dir);
            gl_parsed_cfg_free(&pc);
            return NULL;
        }
        ctx->tokOpen = 1;
        if (ctx->desc.bos_id >= 0 && ctx->tok.bos_id < 0) ctx->tok.bos_id = ctx->desc.bos_id;
        for (uint32_t i = 0; i < ctx->desc.n_eos; i++) hf_tokenizer_add_eos(&ctx->tok, ctx->desc.eos_ids[i]);
        if (ctx->desc.n_eos == 0 && ctx->tok.n_eos > 0) {
            for (uint32_t i = 0; i < ctx->tok.n_eos && i < GLIMMER_MAX_EOS; i++) {
                add_eos_id(ctx->desc.eos_ids, &ctx->desc.n_eos, ctx->tok.eos_ids[i]);
            }
        }

        uint32_t mctx = max_ctx;
        if (mctx == 0 || mctx == 500000u) mctx = 8192u;
        if (ctx->desc.max_pos_emb > 0 && mctx > ctx->desc.max_pos_emb) mctx = ctx->desc.max_pos_emb;
        ctx->maxCtx = mctx;
        ctx->nDraft = (n_draft >= 0) ? n_draft : 7;

        /* Optional DFlash-2 draft model */
        if (draft_dir && draft_dir[0]) {
            if (glimmer_inspect_draft_dir(draft_dir, &ctx->ddesc) != 0) {
                fprintf(stderr, "glimmer: failed to inspect draft %s\n", draft_dir);
                gl_parsed_cfg_free(&pc);
                return NULL;
            }
            if (st_model_open(&ctx->stDraft, draft_dir) != 0) {
                fprintf(stderr, "glimmer: failed to open draft safetensors %s\n", draft_dir);
                gl_parsed_cfg_free(&pc);
                return NULL;
            }
            ctx->stDraftOpen = 1;
            ctx->hasDraft = 1;
            for (uint32_t i = 0; i < ctx->ddesc.n_eos; i++) {
                hf_tokenizer_add_eos(&ctx->tok, ctx->ddesc.eos_ids[i]);
            }
            if (ctx->nDraft <= 0) ctx->nDraft = 7;
            if ((uint32_t)ctx->nDraft >= ctx->ddesc.block_size && ctx->ddesc.block_size > 1u) {
                ctx->nDraft = (int)(ctx->ddesc.block_size - 1u);
            }
        }

        /* Load target weights */
        const char *pfx = ctx->desc.prefix;
        char tname[512];
        int dbits = ctx->desc.quant_bits;
        int dgs = ctx->desc.quant_group_size;

        snprintf(tname, sizeof(tname), "%sembed_tokens", pfx);
        ctx.embedTokens = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc,
                                      ctx->desc.vocab_size, ctx->desc.hidden_size);
        if (!ctx.embedTokens) { gl_parsed_cfg_free(&pc); return NULL; }

        if (strcmp(ctx->desc.head_prefix, tname) == 0) {
            ctx.lmHead = ctx.embedTokens;
        } else {
            ctx.lmHead = gl_load_lin(ctx, &ctx->stTarget, ctx->desc.head_prefix, dbits, dgs, &pc,
                                     ctx->desc.vocab_size, ctx->desc.hidden_size);
            if (!ctx.lmHead) { gl_parsed_cfg_free(&pc); return NULL; }
        }

        snprintf(tname, sizeof(tname), "%snorm.weight", pfx);
        ctx.finalNorm = gl_load_buf(ctx, &ctx->stTarget, tname);
        if (!ctx.finalNorm) { gl_parsed_cfg_free(&pc); return NULL; }

        ctx.layers = [NSMutableArray arrayWithCapacity:ctx->desc.n_layers];
        uint32_t Qw = ctx->desc.n_heads * ctx->desc.head_dim;
        uint32_t KVw = ctx->desc.n_kv_heads * ctx->desc.head_dim;
        size_t kv_bytes = (size_t)ctx->maxCtx * 2u * KVw * sizeof(uint16_t);

        for (uint32_t li = 0; li < ctx->desc.n_layers; li++) {
            GlimmerLayer *ly = [GlimmerLayer new];
            ly.isSliding = pc.layer_is_sliding ? pc.layer_is_sliding[li] : ((li % 4u != 3u) ? 1 : 0);
            if (pc.layer_rope_theta) ly.ropeTheta = pc.layer_rope_theta[li];
            else ly.ropeTheta = ly.isSliding ? ctx->desc.rope_theta : 0.0f;

            ly.draftTapSlot = -1;
            if (ctx->hasDraft) {
                for (uint32_t ti = 0; ti < ctx->ddesc.n_target_layers; ti++) {
                    if (ctx->ddesc.target_layer_ids[ti] == li) { ly.draftTapSlot = (int32_t)ti; break; }
                }
            }

            snprintf(tname, sizeof(tname), "%slayers.%u.input_layernorm.weight", pfx, li);
            ly.inputNorm = gl_load_buf(ctx, &ctx->stTarget, tname);
            snprintf(tname, sizeof(tname), "%slayers.%u.post_attention_layernorm.weight", pfx, li);
            ly.postAttnNorm = gl_load_buf(ctx, &ctx->stTarget, tname);
            snprintf(tname, sizeof(tname), "%slayers.%u.pre_feedforward_layernorm.weight", pfx, li);
            ly.preFfnNorm = gl_load_buf(ctx, &ctx->stTarget, tname);
            snprintf(tname, sizeof(tname), "%slayers.%u.post_feedforward_layernorm.weight", pfx, li);
            ly.postFfnNorm = gl_load_buf(ctx, &ctx->stTarget, tname);

            snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.q_proj", pfx, li);
            ly.qProj = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, Qw, ctx->desc.hidden_size);
            snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.k_proj", pfx, li);
            ly.kProj = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, KVw, ctx->desc.hidden_size);
            snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.v_proj", pfx, li);
            ly.vProj = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, KVw, ctx->desc.hidden_size);
            snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.o_proj", pfx, li);
            ly.oProj = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, ctx->desc.hidden_size, Qw);
            snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.gate_proj", pfx, li);
            ly.gateProj = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, Qw, ctx->desc.hidden_size);

            snprintf(tname, sizeof(tname), "%slayers.%u.mlp.gate_proj", pfx, li);
            ly.mlpGate = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, ctx->desc.intermediate_size, ctx->desc.hidden_size);
            snprintf(tname, sizeof(tname), "%slayers.%u.mlp.up_proj", pfx, li);
            ly.mlpUp = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, ctx->desc.intermediate_size, ctx->desc.hidden_size);
            snprintf(tname, sizeof(tname), "%slayers.%u.mlp.down_proj", pfx, li);
            ly.mlpDown = gl_load_lin(ctx, &ctx->stTarget, tname, dbits, dgs, &pc, ctx->desc.hidden_size, ctx->desc.intermediate_size);

            ly.kvCache = [ctx.dev newBufferWithLength:kv_bytes options:MTLResourceStorageModeShared];

            if (!ly.inputNorm || !ly.postAttnNorm || !ly.preFfnNorm || !ly.postFfnNorm ||
                !ly.qProj || !ly.kProj || !ly.vProj || !ly.oProj || !ly.gateProj ||
                !ly.mlpGate || !ly.mlpUp || !ly.mlpDown || !ly.kvCache) {
                gl_parsed_cfg_free(&pc);
                return NULL;
            }
            [ctx.layers addObject:ly];
        }

        if (ctx.embedTokens.kind == GL_LIN_AFFINE4) {
            snprintf(ctx->quantName, sizeof(ctx->quantName), "MLX-AF4-g%u", ctx.embedTokens.groupSize);
        } else if (ctx.embedTokens.kind == GL_LIN_AFFINE8) {
            snprintf(ctx->quantName, sizeof(ctx->quantName), "MLX-AF8-g%u", ctx.embedTokens.groupSize);
        } else {
            snprintf(ctx->quantName, sizeof(ctx->quantName), "Dense-BF16/F32");
        }
        gl_parsed_cfg_free(&pc);

        /* Load DFlash-2 draft weights */
        if (ctx->hasDraft) {
            uint32_t dH = ctx->ddesc.hidden_size;
            uint32_t dQw = ctx->ddesc.n_heads * ctx->ddesc.head_dim;
            uint32_t dKVw = ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim;
            uint32_t dFF = ctx->ddesc.intermediate_size;
            uint32_t cgs = ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u;
            uint32_t dynW = 4u * (dH / cgs);
            uint32_t fcK = dH * ctx->ddesc.n_target_layers;

            ctx.draftFc = gl_load_lin(ctx, &ctx->stDraft, "fc", 4, 256, NULL, dH, fcK);
            ctx.draftHiddenNorm = gl_load_buf(ctx, &ctx->stDraft, "hidden_norm.weight");
            ctx.draftFinalNorm = gl_load_buf(ctx, &ctx->stDraft, "norm.weight");
            if (!ctx.draftFc || !ctx.draftHiddenNorm || !ctx.draftFinalNorm) return NULL;

            if (st_find(&ctx->stDraft, "candidate_selector.hidden_projection.weight") &&
                st_find(&ctx->stDraft, "candidate_selector.predecessor_codebook") &&
                st_find(&ctx->stDraft, "candidate_selector.successor_codebook")) {
                ctx.draftSelProj = gl_load_lin(ctx, &ctx->stDraft, "candidate_selector.hidden_projection",
                                               0, 0, NULL, ctx->ddesc.selector_rank, dH);
                ctx.draftPredCb = gl_load_buf(ctx, &ctx->stDraft, "candidate_selector.predecessor_codebook");
                ctx.draftSuccCb = gl_load_buf(ctx, &ctx->stDraft, "candidate_selector.successor_codebook");
            }
            if (st_find(&ctx->stDraft, "mask_embedding")) {
                ctx.draftMaskEmb = gl_load_buf(ctx, &ctx->stDraft, "mask_embedding");
            }

            ctx.draftLayers = [NSMutableArray arrayWithCapacity:ctx->ddesc.n_layers];
            for (uint32_t dl = 0; dl < ctx->ddesc.n_layers; dl++) {
                GlimmerDraftLayer *dly = [GlimmerDraftLayer new];
                snprintf(tname, sizeof(tname), "layers.%u.input_layernorm.weight", dl);
                dly.inputNorm = gl_load_buf(ctx, &ctx->stDraft, tname);
                snprintf(tname, sizeof(tname), "layers.%u.post_attention_layernorm.weight", dl);
                dly.postAttnNorm = gl_load_buf(ctx, &ctx->stDraft, tname);
                snprintf(tname, sizeof(tname), "layers.%u.self_attn.q_norm.weight", dl);
                dly.qNorm = gl_load_buf(ctx, &ctx->stDraft, tname);
                snprintf(tname, sizeof(tname), "layers.%u.self_attn.k_norm.weight", dl);
                dly.kNorm = gl_load_buf(ctx, &ctx->stDraft, tname);

                snprintf(tname, sizeof(tname), "layers.%u.attention_conv.base_kernel", dl);
                dly.attnConvBase = gl_load_buf(ctx, &ctx->stDraft, tname);
                snprintf(tname, sizeof(tname), "layers.%u.attention_conv.kernel_projection", dl);
                dly.attnConvKp = gl_load_lin(ctx, &ctx->stDraft, tname, 0, 0, NULL, dynW, dH);

                snprintf(tname, sizeof(tname), "layers.%u.mlp_conv.base_kernel", dl);
                dly.mlpConvBase = gl_load_buf(ctx, &ctx->stDraft, tname);
                snprintf(tname, sizeof(tname), "layers.%u.mlp_conv.kernel_projection", dl);
                dly.mlpConvKp = gl_load_lin(ctx, &ctx->stDraft, tname, 0, 0, NULL, dynW, dH);

                snprintf(tname, sizeof(tname), "layers.%u.self_attn.q_proj", dl);
                dly.qProj = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dQw, dH);
                snprintf(tname, sizeof(tname), "layers.%u.self_attn.k_proj", dl);
                dly.kProj = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dKVw, dH);
                snprintf(tname, sizeof(tname), "layers.%u.self_attn.v_proj", dl);
                dly.vProj = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dKVw, dH);
                snprintf(tname, sizeof(tname), "layers.%u.self_attn.o_proj", dl);
                dly.oProj = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dH, dQw);

                snprintf(tname, sizeof(tname), "layers.%u.mlp.gate_proj", dl);
                dly.mlpGate = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dFF, dH);
                snprintf(tname, sizeof(tname), "layers.%u.mlp.up_proj", dl);
                dly.mlpUp = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dFF, dH);
                snprintf(tname, sizeof(tname), "layers.%u.mlp.down_proj", dl);
                dly.mlpDown = gl_load_lin(ctx, &ctx->stDraft, tname, 4, 256, NULL, dH, dFF);

                if (!dly.inputNorm || !dly.postAttnNorm || !dly.qNorm || !dly.kNorm ||
                    !dly.attnConvBase || !dly.attnConvKp || !dly.mlpConvBase || !dly.mlpConvKp ||
                    !dly.qProj || !dly.kProj || !dly.vProj || !dly.oProj ||
                    !dly.mlpGate || !dly.mlpUp || !dly.mlpDown) {
                    return NULL;
                }
                [ctx.draftLayers addObject:dly];
            }
            if (gl_alloc_draft_scratch(ctx) != 0) return NULL;
        }

        if (gl_ensure_scratch(ctx, 32u) != 0) return NULL;

        glimmer_engine_t *eng = calloc(1, sizeof(glimmer_engine_t));
        if (!eng) return NULL;
        eng->box = (void *)CFBridgingRetain(ctx);
        pthread_mutex_init(&eng->mu, NULL);
        eng->live_cap = ctx->maxCtx;
        eng->live_ids = malloc(eng->live_cap * sizeof(int32_t));
        if (!ctx->hasDraft && ctx->nDraft > 0) {
            if (nc_sam_init(&eng->sam, ctx->maxCtx) == 0) eng->sam_ok = 1;
        }

        /* Configure Radix Prefix KV Cache */
        nc_radix_hw_t rhw;
        memset(&rhw, 0, sizeof(rhw));
        rhw.max_ctx = ctx->maxCtx;
        rhw.h_final_bytes = (size_t)ctx->desc.hidden_size * sizeof(float);
        for (uint32_t li = 0; li < ctx->desc.n_layers && rhw.n_kv_bufs < NC_RADIX_MAX_KV_BUFS; li++) {
            GlimmerLayer *ly = ctx.layers[li];
            rhw.kv_bufs[rhw.n_kv_bufs].ptr = ly.kvCache.contents;
            rhw.kv_bufs[rhw.n_kv_bufs].stride = 2u * (size_t)KVw * sizeof(uint16_t);
            rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 0;
            rhw.n_kv_bufs++;
        }
        if (ctx->hasDraft && ctx.draftKv && rhw.n_kv_bufs < NC_RADIX_MAX_KV_BUFS) {
            uint32_t dKVw = ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim;
            rhw.kv_bufs[rhw.n_kv_bufs].ptr = ctx.draftKv.contents;
            rhw.kv_bufs[rhw.n_kv_bufs].stride = (size_t)ctx->ddesc.n_layers * 2u * dKVw * sizeof(uint16_t);
            rhw.kv_bufs[rhw.n_kv_bufs].is_mtp = 0;
            rhw.n_kv_bufs++;
        }
        rhw.max_kv_bytes = (ctx->desc.n_layers <= 8u) ? (64ULL * 1024ULL * 1024ULL) : (1024ULL * 1024ULL * 1024ULL);
        const char *kv_env = getenv("MLXASM_RADIX_KV_MB");
        if (kv_env && atoi(kv_env) >= 16) rhw.max_kv_bytes = (size_t)atoi(kv_env) * 1024ULL * 1024ULL;
        rhw.max_gdn_slots = 32;
        if (rhw.n_kv_bufs == (int)(ctx->desc.n_layers + (ctx->hasDraft ? 1u : 0u))) {
            eng->radix = nc_radix_create(&rhw);
        }

        return eng;
    }
}

void glimmer_engine_destroy(glimmer_engine_t *eng)
{
    if (!eng) return;
    nc_radix_destroy(eng->radix);
    eng->radix = NULL;
    if (eng->sam_ok) nc_sam_free(&eng->sam);
    free(eng->live_ids);
    @autoreleasepool {
        if (eng->box) {
            GlimmerCtx *ctx = (__bridge_transfer GlimmerCtx *)eng->box;
            (void)ctx;
            eng->box = NULL;
        }
    }
    pthread_mutex_destroy(&eng->mu);
    free(eng);
}

uint32_t glimmer_engine_max_ctx(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->maxCtx;
}

uint32_t glimmer_engine_vocab_size(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->desc.vocab_size;
}

const char *glimmer_engine_device_name(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return "";
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->devName;
}

const char *glimmer_engine_quant_name(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return "";
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->quantName;
}

int glimmer_engine_has_draft(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->hasDraft;
}

int glimmer_engine_n_draft(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->nDraft;
}

int32_t glimmer_engine_bos_id(const glimmer_engine_t *eng)
{
    if (!eng || !eng->box) return -1;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return ctx->tok.bos_id;
}

int glimmer_engine_is_eos(const glimmer_engine_t *eng, int32_t id)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return hf_tokenizer_is_eos(&ctx->tok, id);
}

int32_t glimmer_engine_find_token(const glimmer_engine_t *eng, const char *s, size_t len)
{
    if (!eng || !eng->box) return -1;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return hf_tokenizer_find_token(&ctx->tok, s, len);
}

size_t glimmer_engine_tokenize(const glimmer_engine_t *eng, const char *text, size_t len,
                                int32_t *out_ids, size_t max_out, int allow_special)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return hf_tokenizer_encode(&ctx->tok, text, len, out_ids, max_out, allow_special);
}

size_t glimmer_engine_detokenize(const glimmer_engine_t *eng, int32_t id, char *buf, size_t cap)
{
    if (!eng || !eng->box) return 0;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    return hf_tokenizer_decode_piece(&ctx->tok, id, buf, cap);
}

const float *glimmer_engine_last_logits(const glimmer_engine_t *eng, uint32_t *out_vocab)
{
    if (!eng || !eng->box) return NULL;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    if (out_vocab) *out_vocab = ctx->desc.vocab_size;
    return ctx.bLogits ? (const float *)ctx.bLogits.contents : NULL;
}

int glimmer_engine_generate(glimmer_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                            const glimmer_gen_params_t *params, glimmer_token_cb cb, void *user_ctx,
                            glimmer_gen_stats_t *out_stats)
{
    if (!eng || !eng->box || !prompt_ids || n_prompt == 0) return -1;
    pthread_mutex_lock(&eng->mu);
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
        if (n_prompt >= ctx->maxCtx) {
            pthread_mutex_unlock(&eng->mu);
            return -1;
        }

        int max_new = (params && params->max_tokens > 0) ? params->max_tokens : 256;
        float temp = params ? params->temperature : 0.0f;
        float top_p = (params && params->top_p > 0.0f) ? params->top_p : 1.0f;
        int top_k = params ? params->top_k : 0;
        int do_sample = (temp > 1e-5f);
        uint64_t rng = (params && params->seed != 0) ? params->seed : 0;
        if (rng == 0) {
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            rng = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uint64_t)(uintptr_t)&rng;
            if (rng == 0) rng = 0x9e3779b97f4a7c15ULL;
        }

        nc_radix_match_t rmatch = { NULL, 0, 0 };
        if (eng->radix) rmatch = nc_radix_match(eng->radix, prompt_ids, n_prompt);
        size_t cached_prefix = rmatch.cached_len;
        nc_radix_restore_stats_t rstats = {0};
        if (rmatch.best_node) nc_radix_pin_path(rmatch.best_node);

        double t_pf0 = gl_now_sec();
        double gpu_pf = 0.0;
        int32_t next = -1;
        uint32_t H = ctx->desc.hidden_size;

        if (rmatch.best_node && cached_prefix > 0) {
            if (gl_ensure_scratch(ctx, (n_prompt > cached_prefix) ? (uint32_t)(n_prompt - cached_prefix) : 1u) != 0 ||
                nc_radix_restore(eng->radix, rmatch.best_node, (float *)ctx.bX.contents, &rstats) != 0) {
                cached_prefix = 0;
            }
        } else {
            cached_prefix = 0;
        }

        if (eng->live_ids) {
            memcpy(eng->live_ids, prompt_ids, n_prompt * sizeof(int32_t));
        }

        uint32_t pos = (uint32_t)cached_prefix;
        if (pos == n_prompt) {
            if (gl_run_head_on_bx(ctx, &gpu_pf) != 0) {
                if (rmatch.best_node) nc_radix_unpin_path(rmatch.best_node);
                pthread_mutex_unlock(&eng->mu);
                return -1;
            }
            next = do_sample
                ? sample_logits_cpu((const float *)ctx.bLogits.contents, ctx->desc.vocab_size, temp, top_p, top_k, &rng)
                : ((const int32_t *)ctx.bArgmax.contents)[0];
        } else {
            const uint32_t pf_chunk = 512u;
            while (pos < n_prompt) {
                uint32_t end = pos + pf_chunk;
                if (end > n_prompt) end = (uint32_t)n_prompt;
                uint32_t chunk = end - pos;
                int is_last = (end == n_prompt);

                if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, chunk);
                if (gl_forward_tokens(ctx, prompt_ids + pos, chunk, pos, is_last ? 1 : 0,
                                      ctx->hasDraft, &gpu_pf) != 0) {
                    if (rmatch.best_node) nc_radix_unpin_path(rmatch.best_node);
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                if (ctx->hasDraft) {
                    if (gl_draft_commit_ctx(ctx, chunk, pos, &gpu_pf) != 0) {
                        if (rmatch.best_node) nc_radix_unpin_path(rmatch.best_node);
                        pthread_mutex_unlock(&eng->mu);
                        return -1;
                    }
                }
                pos += chunk;
                if (eng->radix) {
                    const float *h_last = (const float *)ctx.bX.contents + (size_t)(chunk - 1u) * H;
                    nc_radix_insert(eng->radix, prompt_ids, pos, h_last,
                                    is_last ? NC_RADIX_PRIO_PROMPT : NC_RADIX_PRIO_STRIDE);
                }
                if (is_last) {
                    next = do_sample
                        ? sample_logits_cpu((const float *)ctx.bLogits.contents, ctx->desc.vocab_size, temp, top_p, top_k, &rng)
                        : ((const int32_t *)ctx.bArgmax.contents)[0];
                }
            }
        }
        if (rmatch.best_node) nc_radix_unpin_path(rmatch.best_node);
        double t_pf = gl_now_sec() - t_pf0;

        if (eng->sam_ok) {
            nc_sam_sync_prompt(&eng->sam, prompt_ids, n_prompt);
        }

        double t_dec0 = gl_now_sec();
        double gpu_dec = 0.0;
        int n_gen = 0;
        int total_drafted = 0;
        int total_accepted = 0;
        int stop_reason = 0;
        int last_h_row = -1;
        char piece[256];
        int32_t draft_toks[32];
        int32_t verify_toks[32];

        while (n_gen < max_new && pos < ctx->maxCtx) {
            if (hf_tokenizer_is_eos(&ctx->tok, next)) {
                stop_reason = 1;
                break;
            }

            /* How many draft tokens can we attempt alongside `next`? */
            int d = 0;
            if (!do_sample && ctx->nDraft > 0 && n_gen + 1 < max_new && pos + 1u < ctx->maxCtx) {
                d = ctx->nDraft;
                if (d > max_new - n_gen - 1) d = max_new - n_gen - 1;
                if (pos + (uint32_t)d >= ctx->maxCtx) d = (int)(ctx->maxCtx - pos - 1u);
                if (ctx->hasDraft && ctx->ddesc.block_size > 1u && d > (int)(ctx->ddesc.block_size - 1u)) {
                    d = (int)(ctx->ddesc.block_size - 1u);
                }
                if (d > 15) d = 15;
            }

            if (ctx->hasDraft && d > 0) {
                if (gl_draft_propose(ctx, next, pos, d, draft_toks, &gpu_dec) != 0) {
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                /* Truncate draft block if draft hit EOS */
                int d_eff = 0;
                for (int i = 0; i < d; i++) {
                    draft_toks[d_eff++] = draft_toks[i];
                    if (hf_tokenizer_is_eos(&ctx->tok, draft_toks[i])) break;
                }
                d = d_eff;
                verify_toks[0] = next;
                for (int i = 0; i < d; i++) verify_toks[1 + i] = draft_toks[i];

                uint32_t v_len = (uint32_t)(1 + d);
                if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, v_len);
                if (gl_forward_tokens(ctx, verify_toks, v_len, pos, 2, 1, &gpu_dec) != 0) {
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                const int32_t *preds = (const int32_t *)ctx.bArgmax.contents;

                /* Emit anchor `next` */
                if (eng->live_ids && pos < eng->live_cap) eng->live_ids[pos] = next;
                n_gen++;
                if (cb) {
                    size_t pl = hf_tokenizer_decode_piece(&ctx->tok, next, piece, sizeof(piece));
                    if (cb(next, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                        stop_reason = 2;
                        pos += 1u;
                        last_h_row = 0;
                        break;
                    }
                }

                int n_acc = 0;
                int abort_cb = 0;
                for (int k = 0; k < d; k++) {
                    if (preds[k] == draft_toks[k]) {
                        n_acc++;
                        int32_t tok_k = draft_toks[k];
                        if (eng->live_ids && pos + (uint32_t)n_acc < eng->live_cap) {
                            eng->live_ids[pos + (uint32_t)n_acc] = tok_k;
                        }
                        if (hf_tokenizer_is_eos(&ctx->tok, tok_k)) {
                            stop_reason = 1;
                            break;
                        }
                        n_gen++;
                        if (cb) {
                            size_t pl = hf_tokenizer_decode_piece(&ctx->tok, tok_k, piece, sizeof(piece));
                            if (cb(tok_k, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                                stop_reason = 2;
                                abort_cb = 1;
                                break;
                            }
                        }
                        if (n_gen >= max_new) break;
                    } else {
                        break;
                    }
                }
                total_drafted += d;
                total_accepted += n_acc;

                uint32_t kept = (uint32_t)(1 + n_acc);
                if (gl_draft_commit_ctx(ctx, kept, pos, &gpu_dec) != 0) {
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                pos += kept;
                last_h_row = n_acc;
                if (abort_cb || stop_reason != 0 || n_gen >= max_new) break;
                next = preds[n_acc];
            } else if (!ctx->hasDraft && eng->sam_ok && d > 0) {
                nc_sam_append(&eng->sam, next);
                nc_sam_match_t sm = nc_sam_draft_direct(&eng->sam, 2, d, draft_toks);
                if (sm.n_draft > 0) {
                    int ds = sm.n_draft;
                    verify_toks[0] = next;
                    for (int i = 0; i < ds; i++) verify_toks[1 + i] = draft_toks[i];
                    uint32_t v_len = (uint32_t)(1 + ds);
                    if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, v_len);
                    if (gl_forward_tokens(ctx, verify_toks, v_len, pos, 2, 0, &gpu_dec) != 0) {
                        pthread_mutex_unlock(&eng->mu);
                        return -1;
                    }
                    const int32_t *preds = (const int32_t *)ctx.bArgmax.contents;

                    if (eng->live_ids && pos < eng->live_cap) eng->live_ids[pos] = next;
                    n_gen++;
                    if (cb) {
                        size_t pl = hf_tokenizer_decode_piece(&ctx->tok, next, piece, sizeof(piece));
                        if (cb(next, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                            stop_reason = 2;
                            pos += 1u;
                            last_h_row = 0;
                            break;
                        }
                    }

                    int n_acc = 0;
                    int abort_cb = 0;
                    for (int k = 0; k < ds; k++) {
                        if (preds[k] == draft_toks[k]) {
                            n_acc++;
                            int32_t tok_k = draft_toks[k];
                            nc_sam_append(&eng->sam, tok_k);
                            if (eng->live_ids && pos + (uint32_t)n_acc < eng->live_cap) {
                                eng->live_ids[pos + (uint32_t)n_acc] = tok_k;
                            }
                            if (hf_tokenizer_is_eos(&ctx->tok, tok_k)) {
                                stop_reason = 1;
                                break;
                            }
                            n_gen++;
                            if (cb) {
                                size_t pl = hf_tokenizer_decode_piece(&ctx->tok, tok_k, piece, sizeof(piece));
                                if (cb(tok_k, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                                    stop_reason = 2;
                                    abort_cb = 1;
                                    break;
                                }
                            }
                            if (n_gen >= max_new) break;
                        } else {
                            break;
                        }
                    }
                    total_drafted += ds;
                    total_accepted += n_acc;
                    pos += (uint32_t)(1 + n_acc);
                    last_h_row = n_acc;
                    if (abort_cb || stop_reason != 0 || n_gen >= max_new) break;
                    next = preds[n_acc];
                    continue;
                }
                /* Fallback to single token step below if SAM had 0 draft */
                goto single_step;
            } else {
single_step:
                if (eng->live_ids && pos < eng->live_cap) eng->live_ids[pos] = next;
                n_gen++;
                if (cb) {
                    size_t pl = hf_tokenizer_decode_piece(&ctx->tok, next, piece, sizeof(piece));
                    if (cb(next, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                        stop_reason = 2;
                        break;
                    }
                }
                if (n_gen >= max_new || pos + 1u >= ctx->maxCtx) break;
                if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, 1u);
                if (gl_forward_tokens(ctx, &next, 1u, pos, 1, ctx->hasDraft, &gpu_dec) != 0) {
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                if (ctx->hasDraft) {
                    if (gl_draft_commit_ctx(ctx, 1u, pos, &gpu_dec) != 0) {
                        pthread_mutex_unlock(&eng->mu);
                        return -1;
                    }
                }
                pos += 1u;
                last_h_row = 0;
                next = do_sample
                    ? sample_logits_cpu((const float *)ctx.bLogits.contents, ctx->desc.vocab_size, temp, top_p, top_k, &rng)
                    : ((const int32_t *)ctx.bArgmax.contents)[0];
            }
        }

        if (eng->radix && pos > n_prompt && pos <= eng->live_cap && last_h_row >= 0) {
            nc_radix_insert(eng->radix, eng->live_ids, pos,
                            (const float *)ctx.bX.contents + (size_t)last_h_row * H, NC_RADIX_PRIO_DECODE);
        }

        double t_dec = gl_now_sec() - t_dec0;
        if (out_stats) {
            out_stats->prompt_tokens = n_prompt;
            out_stats->cached_tokens = cached_prefix;
            out_stats->gen_tokens = n_gen;
            out_stats->prefill_sec = t_pf;
            out_stats->decode_sec = t_dec;
            size_t new_pf = n_prompt > cached_prefix ? (n_prompt - cached_prefix) : 1;
            out_stats->prefill_tps = (double)new_pf / (t_pf > 0.0 ? t_pf : 1e-9);
            out_stats->decode_tps = (double)(n_gen > 0 ? n_gen : 1) / (t_dec > 0.0 ? t_dec : 1e-9);
            out_stats->gpu_decode_tps = (gpu_dec > 0.0) ? ((double)(n_gen > 0 ? n_gen : 1) / gpu_dec) : 0.0;
            out_stats->accept_rate = (total_drafted > 0) ? (100.0 * (double)total_accepted / (double)total_drafted) : 0.0;
            out_stats->mean_accept = (total_drafted > 0 && ctx->nDraft > 0)
                ? ((double)total_accepted / ((double)total_drafted / (double)ctx->nDraft)) : 0.0;
            out_stats->stop_reason = stop_reason;
        }
        pthread_mutex_unlock(&eng->mu);
        return 0;
    }
}

static int gl_cli_cb(int32_t token_id, const char *piece, size_t piece_len,
                     int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)token_id;
    (void)n_gen;
    (void)elapsed_sec;
    (void)user_ctx;
    fwrite(piece, 1, piece_len, stdout);
    fflush(stdout);
    return 0;
}

int mlxasm_run_glimmer(const char *model_dir, const char *shader_path, const char *draft_dir,
                       const char *prompt, int max_new, int raw, int n_draft, uint32_t max_ctx)
{
    double t0 = gl_now_sec();
    glimmer_engine_t *eng = glimmer_engine_create(model_dir, shader_path, draft_dir, max_ctx, n_draft);
    if (!eng) {
        fprintf(stderr, "glimmer: failed to initialize engine\n");
        return -1;
    }
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    fprintf(stderr,
            "Loaded %s: arch=%s layers=%u dim=%u ff=%u heads=%u/%u vocab=%u quant=%s draft=%s (%.3fs, %s)\n",
            model_dir,
            ctx->desc.text_model_type[0] ? ctx->desc.text_model_type : ctx->desc.model_type,
            ctx->desc.n_layers, ctx->desc.hidden_size, ctx->desc.intermediate_size,
            ctx->desc.n_heads, ctx->desc.n_kv_heads, ctx->desc.vocab_size,
            ctx->quantName, ctx->hasDraft ? "DFlash2" : "ngram-sam",
            gl_now_sec() - t0, ctx->devName);

    char formatted[8192];
    if (raw) {
        snprintf(formatted, sizeof(formatted), "%s", prompt);
    } else {
        snprintf(formatted, sizeof(formatted),
                 "<|begin_of_text|><|start|>system<|message|>"
                 "Reasoning strength: 256.\n\nUse the appropriate recipient for each message:\n\n"
                 "- \"self\": private reasoning and tool planning.\n"
                 "- \"user\": messages that end the assistant turn.<|eot|>"
                 "<|start|>user<|message|>%s<|eot|><|start|>assistant",
                 prompt);
    }

    size_t cap = ctx->maxCtx;
    int32_t *pids = malloc(cap * sizeof(int32_t));
    size_t np = glimmer_engine_tokenize(eng, formatted, strlen(formatted), pids, cap, 1);
    if (np == 0) {
        free(pids);
        glimmer_engine_destroy(eng);
        return -1;
    }
    fprintf(stderr, "Prompt tokens: %zu | Max new: %d\n", np, max_new);

    glimmer_gen_params_t gp = { 0.0f, 1.0f, 0, max_new, 0 };
    glimmer_gen_stats_t gs = {0};
    int rc = glimmer_engine_generate(eng, pids, np, &gp, gl_cli_cb, NULL, &gs);
    printf("\n");
    fprintf(stderr,
            "[perf] prefill: %.1f tok/s (cached=%zu) | decode: %.1f tok/s | GPU: %.1f tok/s | gen=%d | accept=%.1f%%\n",
            gs.prefill_tps, gs.cached_tokens, gs.decode_tps, gs.gpu_decode_tps, gs.gen_tokens, gs.accept_rate);

    free(pids);
    glimmer_engine_destroy(eng);
    return rc;
}

/* ============================================================================
 * Low-Level Metal Kernel Unit Test Harness (for tests/test_glimmer.c)
 * ============================================================================ */

struct glimmer_test_ctx {
    void *box; /* GlimmerCtx */
};

glimmer_test_ctx_t *glimmer_test_ctx_create(const char *shader_path)
{
    @autoreleasepool {
        GlimmerCtx *ctx = [GlimmerCtx new];
        ctx.dev = MTLCreateSystemDefaultDevice();
        if (!ctx.dev) return NULL;
        ctx.queue = [ctx.dev newCommandQueue];
        if (!ctx.queue) return NULL;
        ctx.ownedBufs = [NSMutableArray array];
        ctx->pageSize = (NSUInteger)sysconf(_SC_PAGESIZE);
        if (gl_compile_shaders(ctx, shader_path) != 0) return NULL;
        glimmer_test_ctx_t *tc = calloc(1, sizeof(glimmer_test_ctx_t));
        tc->box = (void *)CFBridgingRetain(ctx);
        return tc;
    }
}

void glimmer_test_ctx_destroy(glimmer_test_ctx_t *tc)
{
    if (!tc) return;
    @autoreleasepool {
        if (tc->box) {
            GlimmerCtx *ctx = (__bridge_transfer GlimmerCtx *)tc->box;
            (void)ctx;
            tc->box = NULL;
        }
    }
    free(tc);
}

static size_t gl_dtype_sz(int dt)
{
    return (dt == 2) ? 4u : 2u;
}

int glimmer_test_affine_matvec(glimmer_test_ctx_t *tc, int bits, int group_size, int scale_dtype,
                               const uint32_t *w_packed, const void *scales, const void *biases,
                               const float *x, float *y, uint32_t N, uint32_t K)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t pcols = K / (uint32_t)(32 / bits);
        size_t ngrp = K / (uint32_t)group_size;
        size_t ssz = gl_dtype_sz(scale_dtype);

        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w_packed length:N * pcols * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithBytes:scales length:N * ngrp * ssz options:opts];
        id<MTLBuffer> bB = [ctx.dev newBufferWithBytes:biases length:N * ngrp * ssz options:opts];
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x length:K * sizeof(float) options:opts];

        gl_affine_p_t p = { N, K, 1u, (uint32_t)group_size, (uint32_t)bits, (uint32_t)scale_dtype, 0u, 0u };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(bits == 8) ? ctx.pAffine8Mv : ctx.pAffine4Mv];
        [enc setBuffer:bY offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBuffer:bB offset:0 atIndex:3];
        [enc setBuffer:bX offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, N * sizeof(float));
        return 0;
    }
}

int glimmer_test_affine_embed(glimmer_test_ctx_t *tc, int bits, int group_size, int scale_dtype,
                              const uint32_t *w_packed, const void *scales, const void *biases,
                              const int32_t *tokens, float *out, uint32_t T, uint32_t vocab, uint32_t hidden)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t pcols = hidden / (uint32_t)(32 / bits);
        size_t ngrp = hidden / (uint32_t)group_size;
        size_t ssz = gl_dtype_sz(scale_dtype);

        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:(size_t)T * hidden * sizeof(float) options:opts];
        id<MTLBuffer> bTok = [ctx.dev newBufferWithBytes:tokens length:T * sizeof(int32_t) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w_packed length:(size_t)vocab * pcols * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithBytes:scales length:(size_t)vocab * ngrp * ssz options:opts];
        id<MTLBuffer> bB = [ctx.dev newBufferWithBytes:biases length:(size_t)vocab * ngrp * ssz options:opts];

        gl_embed_p_t p = { T, vocab, hidden, (uint32_t)group_size, (uint32_t)bits, (uint32_t)scale_dtype, {0, 0} };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pEmbed];
        [enc setBuffer:bOut offset:0 atIndex:0];
        [enc setBuffer:bTok offset:0 atIndex:1];
        [enc setBuffer:bW offset:0 atIndex:2];
        [enc setBuffer:bS offset:0 atIndex:3];
        [enc setBuffer:bB offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(hidden, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, bOut.contents, (size_t)T * hidden * sizeof(float));
        return 0;
    }
}

int glimmer_test_fq4_matvec(glimmer_test_ctx_t *tc, int group_size,
                            const uint8_t *w_packed, const uint16_t *scales_f16, const uint16_t *offsets_f16,
                            const float *x, float *y, uint32_t N, uint32_t K)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t ngrp = K / (uint32_t)group_size;

        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithBytes:w_packed length:(size_t)N * (K / 2u) options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithBytes:scales_f16 length:(size_t)N * ngrp * sizeof(uint16_t) options:opts];
        id<MTLBuffer> bO = [ctx.dev newBufferWithBytes:offsets_f16 length:(size_t)N * ngrp * sizeof(uint16_t) options:opts];
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x length:K * sizeof(float) options:opts];

        gl_fq4_p_t p = { N, K, 1u, (uint32_t)group_size, 0u, {0, 0, 0} };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pFq4Mv];
        [enc setBuffer:bY offset:0 atIndex:0];
        [enc setBuffer:bW offset:0 atIndex:1];
        [enc setBuffer:bS offset:0 atIndex:2];
        [enc setBuffer:bO offset:0 atIndex:3];
        [enc setBuffer:bX offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) >> 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, N * sizeof(float));
        return 0;
    }
}

int glimmer_test_rmsnorm(glimmer_test_ctx_t *tc, int mode, int w_dtype,
                         const float *x, const void *w, float *out,
                         uint32_t T, uint32_t hidden, float eps)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:(size_t)T * hidden * sizeof(float) options:opts];
        id<MTLBuffer> bX   = [ctx.dev newBufferWithBytes:x length:(size_t)T * hidden * sizeof(float) options:opts];
        id<MTLBuffer> bW   = w ? [ctx.dev newBufferWithBytes:w length:(size_t)hidden * gl_dtype_sz(w_dtype) options:opts] : bX;

        gl_norm_p_t p = { T, hidden, (uint32_t)mode, (uint32_t)w_dtype, 0u, eps, {0, 0} };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pRmsNorm];
        [enc setBuffer:bOut offset:0 atIndex:0];
        [enc setBuffer:bX offset:0 atIndex:1];
        [enc setBuffer:bW offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, bOut.contents, (size_t)T * hidden * sizeof(float));
        return 0;
    }
}

int glimmer_test_qk_norm_scale(glimmer_test_ctx_t *tc, const float *q_in, const float *k_in,
                               float *q_out, float *k_out,
                               uint32_t T, uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                               float eps, float qk_scale)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t qsz = (size_t)T * n_heads * head_dim * sizeof(float);
        size_t ksz = (size_t)T * n_kv_heads * head_dim * sizeof(float);
        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q_in length:qsz options:opts];
        id<MTLBuffer> bK = [ctx.dev newBufferWithBytes:k_in length:ksz options:opts];

        gl_qk_norm_p_t p = { T, n_heads, n_kv_heads, head_dim, eps, qk_scale, 0u, 0u };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pQkNorm];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bQ offset:0 atIndex:2];
        [enc setBuffer:bK offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T * (n_heads + n_kv_heads), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(q_out, bQ.contents, qsz);
        memcpy(k_out, bK.contents, ksz);
        return 0;
    }
}

int glimmer_test_rope_half_split(glimmer_test_ctx_t *tc, const float *in, float *out,
                                 uint32_t T, uint32_t n_heads, uint32_t head_dim,
                                 uint32_t start_pos, float rope_theta)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        size_t sz = (size_t)T * n_heads * head_dim * sizeof(float);
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:in length:sz options:MTLResourceStorageModeShared];
        gl_rope_p_t p = { T, n_heads, head_dim, start_pos, rope_theta, {0, 0, 0} };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pRope];
        [enc setBuffer:bX offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(head_dim >> 1, n_heads, T) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, bX.contents, sz);
        return 0;
    }
}

int glimmer_test_gated_attn(glimmer_test_ctx_t *tc,
                            const float *q, const float *k_cache, const float *v_cache, const float *gate,
                            float *out, uint32_t q_pos, uint32_t n_heads, uint32_t n_kv_heads,
                            uint32_t head_dim, uint32_t sliding_window)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t n_ctx = q_pos + 1u;
        uint32_t kv_dim = n_kv_heads * head_dim;
        /* Interleave F32 [pos][2][kv_dim] matching kv_is_bf16=0 */
        id<MTLBuffer> bKV = [ctx.dev newBufferWithLength:(size_t)n_ctx * 2u * kv_dim * sizeof(float) options:opts];
        float *kvp = (float *)bKV.contents;
        for (uint32_t p = 0; p < n_ctx; p++) {
            memcpy(kvp + (size_t)p * 2u * kv_dim, k_cache + (size_t)p * kv_dim, kv_dim * sizeof(float));
            memcpy(kvp + (size_t)p * 2u * kv_dim + kv_dim, v_cache + (size_t)p * kv_dim, kv_dim * sizeof(float));
        }
        size_t qsz = (size_t)n_heads * head_dim * sizeof(float);
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:qsz options:opts];
        id<MTLBuffer> bQ   = [ctx.dev newBufferWithBytes:q length:qsz options:opts];
        id<MTLBuffer> bG   = [ctx.dev newBufferWithBytes:gate length:qsz options:opts];

        gl_attn_p_t ap = { 1u, q_pos, n_heads, n_kv_heads, head_dim, sliding_window, 0u, 1u };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pAttnGate];
        [enc setBuffer:bOut offset:0 atIndex:0];
        [enc setBuffer:bQ offset:0 atIndex:1];
        [enc setBuffer:bKV offset:0 atIndex:2];
        [enc setBuffer:bG offset:0 atIndex:3];
        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, bOut.contents, qsz);
        return 0;
    }
}

int glimmer_test_swiglu(glimmer_test_ctx_t *tc, const float *gate, const float *up, float *out, uint32_t n)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:(size_t)n * sizeof(float) options:opts];
        id<MTLBuffer> bG   = [ctx.dev newBufferWithBytes:gate length:(size_t)n * sizeof(float) options:opts];
        id<MTLBuffer> bU   = [ctx.dev newBufferWithBytes:up length:(size_t)n * sizeof(float) options:opts];
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pSwiGlu];
        [enc setBuffer:bOut offset:0 atIndex:0];
        [enc setBuffer:bG offset:0 atIndex:1];
        [enc setBuffer:bU offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(n) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, bOut.contents, (size_t)n * sizeof(float));
        return 0;
    }
}

int glimmer_test_softcap(glimmer_test_ctx_t *tc, float *logits, uint32_t n,
                         double output_multiplier, float softcap)
{
    if (!tc || !tc->box) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        id<MTLBuffer> bL = [ctx.dev newBufferWithBytes:logits length:(size_t)n * sizeof(float) options:MTLResourceStorageModeShared];
        gl_softcap_p_t scp = { n, (float)output_multiplier, softcap, 0u };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx.pSoftcap];
        [enc setBuffer:bL offset:0 atIndex:0];
        [enc setBytes:&scp length:sizeof(scp) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(logits, bL.contents, (size_t)n * sizeof(float));
        return 0;
    }
}
