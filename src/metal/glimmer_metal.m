#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <mach/mach.h>
#include <time.h>
#include <unistd.h>

#include "../glimmer.h"
#include "../hf_tokenizer.h"
#include "../ngram_sam.h"
#include "../safetensors.h"
#include "nc_radix_cache.h"
#import "glimmer_ane.h"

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
    uint32_t             n_layer_types;
    float               *layer_rope_theta;
    uint32_t             n_layer_rope_theta;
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
                pc->n_layer_types = idx;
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
                pc->n_layer_rope_theta = idx;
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

    snprintf(cfg_path, sizeof(cfg_path), "%s/generation_config.json", model_dir);
    buf = gl_read_file(cfg_path, &sz);
    if (buf) {
        parse_text_cfg_block(pc, buf, buf + sz, 1);
        free(buf);
    }

    snprintf(cfg_path, sizeof(cfg_path), "%s/packed_quant_config.json", model_dir);
    buf = gl_read_file(cfg_path, &sz);
    if (buf) {
        if (strstr(buf, "fractional_q4") != NULL) {
            pc->desc.quant_bits = 4;
            pc->desc.quant_group_size = 256;
            snprintf(pc->desc.quant_mode, sizeof(pc->desc.quant_mode), "fractional_q4");
        }
        free(buf);
    }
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
    if (st_find(st, "model.language_model.embed_tokens.weight_packed") ||
        st_find(st, "model.language_model.embed_tokens.weight") ||
        st_find(st, "model.language_model.layers.0.input_layernorm.weight")) {
        snprintf(d->prefix, sizeof(d->prefix), "model.language_model.");
    } else if (st_find(st, "language_model.model.embed_tokens.weight") ||
               st_find(st, "language_model.model.layers.0.input_layernorm.weight")) {
        snprintf(d->prefix, sizeof(d->prefix), "language_model.model.");
    } else if (st_find(st, "model.embed_tokens.weight_packed") ||
               st_find(st, "model.embed_tokens.weight") ||
               st_find(st, "model.layers.0.input_layernorm.weight")) {
        snprintf(d->prefix, sizeof(d->prefix), "model.");
    } else {
        d->prefix[0] = '\0';
    }

    if (st_find(st, "lm_head.weight_packed") || st_find(st, "lm_head.weight")) {
        snprintf(d->head_prefix, sizeof(d->head_prefix), "lm_head");
    } else if (st_find(st, "language_model.lm_head.weight_packed") ||
               st_find(st, "language_model.lm_head.weight")) {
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
typedef struct { uint32_t N, K, T, group_size, bits, scale_dtype, add_res, w_shift, K_stride, pad[3]; } gl_affine_p_t;
typedef struct { uint32_t N_slice, K_slice, K_full, row_off, col_off, scale_dtype, w_shift, pad; } gl_af4_i8_p_t;
typedef struct { uint32_t N, K, T, group_size, scale_dtype, w_shift_g, w_shift_u, pad; } gl_fused_swiglu_p_t;
typedef struct { uint32_t N, K, T, dtype, add_res, pad[3]; } gl_dense_p_t;
typedef struct { uint32_t N, K, T, group_size, add_res, w_shift, pad[2]; } gl_fq4_p_t;
typedef struct { uint32_t T, vocab, hidden, group_size, bits, scale_dtype, w_shift, pad; } gl_embed_p_t;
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
typedef struct { uint32_t T, hidden, mode1, w1_dtype, mode2, w2_dtype, has_norm2; int32_t capture_slot; uint32_t n_target_layers; float eps1, eps2; uint32_t pad; } gl_nan_p_t;
typedef struct { uint32_t T, start_pos, n_heads, n_kv_heads, head_dim, max_ctx; float eps, qk_scale, rope_theta; uint32_t pad[3]; } gl_qknrk_p_t;
typedef struct { uint32_t T, start_pos, n_heads, n_kv_heads, head_dim, sliding_window, n_splits, part_stride; } gl_attn_sk_p_t;
typedef struct { uint32_t vocab, n_blk, pad[2]; } gl_argmax_s_p_t;
typedef struct { uint32_t K, q_dim, kv_dim, T, scale_dtype, w_sh_q, w_sh_k, w_sh_v, w_sh_g, pad[3]; } gl_qkvg_p_t;
typedef struct { int32_t anchor; uint32_t n_draft, pad[2]; } gl_prep_verify_p_t;
typedef struct { uint32_t rows, n_heads, n_kv_heads, head_dim, start_pos, max_ctx, layer_idx, n_layers, w_dtype, store_kv; float eps, rope_theta; } gl_draft_qknrk_p_t;

#define GL_MAX_SLOTS 8

typedef struct {
    uint32_t u[16];
} mg_params_t;

typedef struct {
    uint64_t wp;
    uint64_t wso;
    uint64_t flags;
    uint32_t N;
    uint32_t K;
} mg_linear_desc_t;

typedef struct {
    uint64_t kc;
    uint64_t vc;
    uint32_t is_sliding;
    uint32_t pad;
} mg_kv_desc_t;

static inline uint32_t mg_f2u(float f)
{
    uint32_t u = 0u;
    memcpy(&u, &f, 4);
    return u;
}

static inline uint64_t mg_align256(uint64_t x)
{
    return (x + 255ULL) & ~255ULL;
}

typedef struct {
    double w, x, y, xx, xy;
} gl_cost_fit_t;

static double gl_cost_fit_spread(const gl_cost_fit_t *f)
{
    if (f->w < 1.0) return 0.0;
    double mx = f->x / f->w;
    return f->xx / f->w - mx * mx;
}

static int gl_cost_fit_line(const gl_cost_fit_t *f, double *out_a, double *out_b)
{
    if (f->w < 1.0) return 0;
    double mx = f->x / f->w, my = f->y / f->w;
    double var = gl_cost_fit_spread(f);
    double shape_b = my * 0.10 / (1.0 + 0.10 * (mx - 1.0));
    double a = my - shape_b * mx, b = shape_b;
    int measured = 0;
    if (f->w >= 4.0 && var >= 1.0) {
        double fb = (f->xy / f->w - mx * my) / var;
        double fa = my - fb * mx;
        if (fb >= 0.0 && fa + fb >= 0.15 * my) { a = fa; b = fb; measured = 1; }
    }
    *out_a = a; *out_b = b;
    return measured ? 2 : 1;
}

static void gl_cost_fit_observe(gl_cost_fit_t *f, double rows, double ms)
{
    double a = 0.0, b = 0.0;
    if (gl_cost_fit_line(f, &a, &b) == 2) {
        double cap = 1.5 * (a + b * rows);
        if (ms > cap) ms = cap;
    }
    const double keep = 0.97;
    f->w = f->w * keep + 1.0;
    f->x = f->x * keep + rows;
    f->y = f->y * keep + ms;
    f->xx = f->xx * keep + rows * rows;
    f->xy = f->xy * keep + rows * ms;
}

static int gl_cost_fit_table(const gl_cost_fit_t *f, double *ms_by_draft, int n)
{
    double a = 0.0, b = 0.0;
    int state = gl_cost_fit_line(f, &a, &b);
    if (state == 0) return 0;
    for (int i = 0; i < n; i++) ms_by_draft[i] = a + b * (double)(i + 1);
    return state;
}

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
    int kvInt8;
    uint32_t kvStrideBytes;
    uint32_t maxCtx;
    int nDraft;
    NSUInteger pageSize;
    char devName[128];
    char quantName[64];
    int profile;
    double profPfTarget;
    double profPfDraft;
    double profDecTarget;
    double profDecDraftProp;
    double profDecDraftComm;
    uint32_t profVerifySteps;
    uint32_t profTotalDrafted;
    uint32_t profTotalAccepted;
    int hasMetal4;
    int m4Decode;
    int m4PrefillInt8;
    uint32_t m4PrefillInt8Min;
    uint32_t draftCommonVocab;
    uint32_t lastLogitRow;
    int useCostFit;
    int dcutAuto;
    gl_cost_fit_t costFit;
    double emaPosAcc[16];
    int useTiledFq4;
    int mgEmbIsQ4;
    int mgDraftIsGs64;
    int mgUseTree;
    uint32_t mgMaxChunk;
    uint32_t mgSlotKvCap[64];
    uint64_t mgKvKOff[64];
    uint64_t mgKvVOff[64];
    uint64_t mgSlotKvBytes;
    uint64_t mgDraftKvKOff[8];
    uint64_t mgDraftKvVOff[8];
    uint64_t mgSlotDraftKvBytes;
    uint32_t mgDraftCtxLen[GL_MAX_SLOTS];
    uint8_t mgSlotAlloc[GL_MAX_SLOTS];
    id<MTLResource> __unsafe_unretained *mgWeightRes;
    NSUInteger mgWeightResCount;
    int hasMgMetal4;
    int hasMgMetal4Dec8;
    int hasMgMetal4Dec16;
    int hasMgMetal4M1;
    int hasMgMetal4Attn;
    int hasMgMetal4NoSal;
    int mgLargeGpu;
    int mgUse8RowMma;
    int mgUseBatchAttn;
    int mgUseFusedArgmax;
    int mgUseCandCN32;
    int mgUseCandCC16;
    int mgDraftAdaptive;
    uint32_t mgDraftKOv;
    int mgKvQ4Global;
    int mgRoofline;
    double profMgDraftMs;
    double profMgTargetMs;
}
@property (nonatomic, strong) id<MTLDevice> dev;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) id<MTLLibrary> lib;
@property (nonatomic, strong) id<MTLLibrary> lib4;
@property (nonatomic, strong) id residencySet;
@property (nonatomic, strong) NSMutableArray<id<MTLBuffer>> *ownedBufs;
@property (nonatomic, strong) NSMutableArray *targetShardBufs;
@property (nonatomic, strong) NSMutableArray *draftShardBufs;

/* Pipelines */
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MvU4;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Mv4r;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMma;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaSwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaSwiGluAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaPair;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaPairAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaT16;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaT16Al;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaT16SwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4RegMmaT16SwiGluAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Mv;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Mm;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8Mv;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8Mm;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseMv;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseMm;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4RegMma;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4RegMmaSwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4RegMmaT16;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Mv;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Mm;
@property (nonatomic, strong) id<MTLComputePipelineState> pEmbed;
@property (nonatomic, strong) id<MTLComputePipelineState> pRmsNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pNormAddNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pQkNormRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> pQkNormRopeKvI8;
@property (nonatomic, strong) id<MTLComputePipelineState> pQkNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pRope;
@property (nonatomic, strong) id<MTLComputePipelineState> pKvStore;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnGate;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnSplitK;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnCombine;
@property (nonatomic, strong) id<MTLComputePipelineState> pSwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pVecAdd;
@property (nonatomic, strong) id<MTLComputePipelineState> pSoftcap;
@property (nonatomic, strong) id<MTLComputePipelineState> pArgmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pArgmax1;
@property (nonatomic, strong) id<MTLComputePipelineState> pArgmax2;
@property (nonatomic, strong) id<MTLComputePipelineState> pCaptureH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftConv;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftKvStore;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftAttn;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftTopk16;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftTopk16S1;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftTopk16S2;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftSelChain;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MvU4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MvU4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Ks4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Ks4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Ks4SwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Ks4SwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Ks4PairH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4Ks4PairHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16Ks4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16Ks4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16Ks4SwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16Ks4SwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmK64H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmK64HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmM32N64H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmM32N64HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MvH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MmH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8MvH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8MmH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseRegMmaKs4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseMvH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseMmH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Ks4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Ks4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Ks4SwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4Ks4SwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4T16Ks4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4T16Ks4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4GemmK64H;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4MvH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4MmH;
@property (nonatomic, strong) id<MTLComputePipelineState> pRmsNormH;
@property (nonatomic, strong) id<MTLComputePipelineState> pNormAddNormH;
@property (nonatomic, strong) id<MTLComputePipelineState> pSwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFaGqa16D128H;
@property (nonatomic, strong) id<MTLComputePipelineState> pFaGqa16D128HI8;
@property (nonatomic, strong) id<MTLComputePipelineState> pFaGqa16D128Sk;
@property (nonatomic, strong) id<MTLComputePipelineState> pFaGqa16D128SkI8;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnCombineH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnGateH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftConvPrepH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftAttnH;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftFaSk;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftAttnCombineH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAf4ToI8;
@property (nonatomic, strong) id<MTLComputePipelineState> pAf4ToI8Al;
@property (nonatomic, strong) id<MTLComputePipelineState> pPrepVerifyToks;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftSelChainConf;
@property (nonatomic, strong) id<MTLComputePipelineState> pDraftQknrk;
@property (nonatomic, strong) id<MTLComputePipelineState> pAttnSplitKI8;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8MvU4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8MvU4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8T16N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8T16N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8GemmSwz32H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine8GemmSwz32HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MvU4SwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4MvU4SwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgMvU4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgMvU4HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4N16SbSwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4N16SbSwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16N16SbSwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4T16N16SbSwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgN16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgN16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgT16N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgT16N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4N16SbSwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4N16SbSwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4T16N16SbH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4T16N16SbHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4T16N16SbSwiGluH;
@property (nonatomic, strong) id<MTLComputePipelineState> pFq4T16N16SbSwiGluHAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pDenseRegMmaT16Ks4H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmSwz64H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmSwz64HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmSwz32H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmSwz32HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmSwz16H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4GemmSwz16HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgSwz64H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgSwz64HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgSwz32H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgSwz32HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgSwz16H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4QkvgSwz16HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4SwiGluSwz64H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4SwiGluSwz64HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4SwiGluSwz32H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4SwiGluSwz32HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4SwiGluSwz16H;
@property (nonatomic, strong) id<MTLComputePipelineState> pAffine4SwiGluSwz16HAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4GemmAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4Qkvg;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4QkvgAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4SwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4SwiGluAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af8Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af8GemmAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Fq4Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Fq4GemmAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Fq4SwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Fq4SwiGluAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Bf16Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Bf16GemmAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4I8Quantize;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4I8Gemm;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4I8GemmAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4I8Qkvg;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4I8QkvgAl;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4I8SwiGlu;
@property (nonatomic, strong) id<MTLComputePipelineState> pM4Af4I8SwiGluAl;
@property (nonatomic, strong) GlimmerAneCtx *ane;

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
@property (nonatomic, strong) id<MTLBuffer> bSub;
@property (nonatomic, strong) id<MTLBuffer> bQ;
@property (nonatomic, strong) id<MTLBuffer> bK;
@property (nonatomic, strong) id<MTLBuffer> bV;
@property (nonatomic, strong) id<MTLBuffer> bGate;
@property (nonatomic, strong) id<MTLBuffer> bFfGate;
@property (nonatomic, strong) id<MTLBuffer> bFfUp;
@property (nonatomic, strong) id<MTLBuffer> bLogits;
@property (nonatomic, strong) id<MTLBuffer> bArgmax;
@property (nonatomic, strong) id<MTLBuffer> bArgmaxPartV;
@property (nonatomic, strong) id<MTLBuffer> bArgmaxPartI;
@property (nonatomic, strong) id<MTLBuffer> bAttnPart;
@property (nonatomic, strong) id<MTLBuffer> bNormH;
@property (nonatomic, strong) id<MTLBuffer> bAttnH;
@property (nonatomic, strong) id<MTLBuffer> bFfGateH;
@property (nonatomic, strong) id<MTLBuffer> bCapturedHH;
@property (nonatomic, strong) id<MTLBuffer> bM4I8Codes;
@property (nonatomic, strong) id<MTLBuffer> bM4I8Scales;

@property (nonatomic, strong) id<MTLBuffer> bDraftToks;
@property (nonatomic, strong) id<MTLBuffer> bDraftX;
@property (nonatomic, strong) id<MTLBuffer> bDraftDyn;
@property (nonatomic, strong) id<MTLBuffer> bDraftQ;
@property (nonatomic, strong) id<MTLBuffer> bDraftK;
@property (nonatomic, strong) id<MTLBuffer> bDraftV;
@property (nonatomic, strong) id<MTLBuffer> bDraftProj;
@property (nonatomic, strong) id<MTLBuffer> bDraftFfGate;
@property (nonatomic, strong) id<MTLBuffer> bDraftFfUp;
@property (nonatomic, strong) id<MTLBuffer> bDraftLogits;
@property (nonatomic, strong) id<MTLBuffer> bDraftSelH;
@property (nonatomic, strong) id<MTLBuffer> bDraftCandIds;
@property (nonatomic, strong) id<MTLBuffer> bDraftCandVals;
@property (nonatomic, strong) id<MTLBuffer> bDraftTopkPartI;
@property (nonatomic, strong) id<MTLBuffer> bDraftTopkPartV;
@property (nonatomic, strong) id<MTLBuffer> bDraftOutIds;
@property (nonatomic, strong) id<MTLBuffer> bDraftConf;
@property (nonatomic, strong) id<MTLBuffer> bDraftNormH;
@property (nonatomic, strong) id<MTLBuffer> bDraftConvH;
@property (nonatomic, strong) id<MTLBuffer> bDraftAttnH;
@property (nonatomic, strong) id<MTLBuffer> bDraftFfGateH;

@property (nonatomic, strong) id<MTLComputePipelineState> pMgRepackQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQuantGs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgEmbedQ4;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgEmbedBf16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgRmsNormBf16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgPostResPreNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgPostResPreNormV4;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4GemvM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4GemvM1NoSal;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4GemvM1Argmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4MultiM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4MultiM1NoSal;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4GuM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQ4GuM1NoSal;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgBf16Gemv;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQkRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgQkRopeKvBatch;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgAttnDirect;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgAttnPrefill;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgAttnSplit;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgAttnSplitM8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgAttnMergeGate;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttnM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttnM1NoSal;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttnM1Batch;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttnM8_2p;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttnM8Sal;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttnDecNoSal;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgReduceXSum16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCandAttn8RowMma;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgArgmaxP1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgArgmaxP2;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgTop16P1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgTop16P2;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftConvDyn;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftConv1ResNorm;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftQnormRope;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftKnormRopeKv;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftAttnGqa4;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftSelChain;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgDraftSelTree;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgBf16GroupSum;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCompactKvAll;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgCompactTrace;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgGatherTraceRows;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgGatherRowsF32;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandC;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCArgmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCGs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCN32;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCGs64N32;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCMulti;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCMultiGs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCMultiN32;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCMultiGs64N32;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCGu;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCGuGs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16Argmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16Gs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16Multi;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16MultiGs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16Gu;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16GuGs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCSingleC16Ks4;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16SingleC16Ks4;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCMultiC16Ks4;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16MultiC16Ks4;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCGuC16Ks4;
@property (nonatomic, strong) id<MTLComputePipelineState> pCandCM16GuC16Ks4;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgPfM32;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgPfM32Gs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgMultiPfM32;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgMultiPfM32Gs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgGuPfM32;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgGuPfM32Gs64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GemmM32;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GemmM64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedGemmM64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedGemmM64N64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedGemmM128N64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiM32;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiM64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedMultiM64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedMultiM64N64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedMultiM128N64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GuM32;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GuM64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedGuM64;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4StagedGuM128;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiDecM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GuDecM1;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecM8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecN64M8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecN64M8Argmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecM16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecN64M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecN64M16Argmax;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecGs64M8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecGs64M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiDecM8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiDecM16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GuDecM8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GuDecM16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecNoSalN32Ks8M8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecNoSalN64Ks4M8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecNoSalN32Ks8M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4DecNoSalN64Ks4M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiDecNoSalKs4M8;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiDecNoSalKs4M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4MultiDecNoSalKs8M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4GuDecNoSalKs4M16;
@property (nonatomic, strong) id<MTLComputePipelineState> pMgM4AttnPrefill;

@property (nonatomic, strong) NSMutableArray<id<MTLBuffer>> *mgWeightBufs;
@property (nonatomic, strong) NSMutableArray *mgSlotKvBufs;
@property (nonatomic, strong) NSMutableArray *mgSlotDraftKvBufs;
@property (nonatomic, strong) id<MTLBuffer> bMgTargetDescs;
@property (nonatomic, strong) id<MTLBuffer> bMgDraftDescs;
@property (nonatomic, strong) id<MTLBuffer> bMgKvDescs;
@property (nonatomic, strong) id<MTLBuffer> bMgEmbWp;
@property (nonatomic, strong) id<MTLBuffer> bMgEmbWs;
@property (nonatomic, strong) id<MTLBuffer> bMgEmbWo;
@property (nonatomic, strong) id<MTLBuffer> bMgH;
@property (nonatomic, strong) id<MTLBuffer> bMgSub;
@property (nonatomic, strong) id<MTLBuffer> bMgXnBf;
@property (nonatomic, strong) id<MTLBuffer> bMgQ;
@property (nonatomic, strong) id<MTLBuffer> bMgK;
@property (nonatomic, strong) id<MTLBuffer> bMgV;
@property (nonatomic, strong) id<MTLBuffer> bMgGate;
@property (nonatomic, strong) id<MTLBuffer> bMgAttnBf;
@property (nonatomic, strong) id<MTLBuffer> bMgFfnBf;
@property (nonatomic, strong) id<MTLBuffer> bMgXt16A;
@property (nonatomic, strong) id<MTLBuffer> bMgXt16B;
@property (nonatomic, strong) id<MTLBuffer> bMgXSum;
@property (nonatomic, strong) id<MTLBuffer> bMgXSumFfn;
@property (nonatomic, strong) id<MTLBuffer> bMgPartSal;
@property (nonatomic, strong) id<MTLBuffer> bMgSalLocks;
@property (nonatomic, strong) id<MTLBuffer> bMgPartO;
@property (nonatomic, strong) id<MTLBuffer> bMgPartML;
@property (nonatomic, strong) id<MTLBuffer> bMgLogits;
@property (nonatomic, strong) id<MTLBuffer> bMgArgPartV;
@property (nonatomic, strong) id<MTLBuffer> bMgArgPartI;
@property (nonatomic, strong) id<MTLBuffer> bMgArgOut;
@property (nonatomic, strong) id<MTLBuffer> bMgToks;
@property (nonatomic, strong) id<MTLBuffer> bMgPosBuf;
@property (nonatomic, strong) id<MTLBuffer> bMgTreeMsk;
@property (nonatomic, strong) id<MTLBuffer> bMgParents;
@property (nonatomic, strong) id<MTLBuffer> bMgPathBuf;
@property (nonatomic, strong) id<MTLBuffer> bMgHistToks;
@property (nonatomic, strong) id<MTLBuffer> bMgRowMap;
@property (nonatomic, strong) id<MTLBuffer> bMgTrace;
@property (nonatomic, strong) id<MTLBuffer> bMgTraceGather;
@property (nonatomic, strong) id<MTLBuffer> bMgDK;
@property (nonatomic, strong) id<MTLBuffer> bMgDV;
@property (nonatomic, strong) id<MTLBuffer> bMgDKBlk;
@property (nonatomic, strong) id<MTLBuffer> bMgDVBlk;
@property (nonatomic, strong) id<MTLBuffer> bMgDDyn;
@property (nonatomic, strong) id<MTLBuffer> bMgDXcBf;
@property (nonatomic, strong) id<MTLBuffer> bMgDSelH;
@property (nonatomic, strong) id<MTLBuffer> bMgDTopV;
@property (nonatomic, strong) id<MTLBuffer> bMgDTopI;
@property (nonatomic, strong) id<MTLBuffer> bMgDToks;
@property (nonatomic, strong) id<MTLBuffer> bMgDConvTmp;
@end

@implementation GlimmerCtx
- (void)dealloc
{
    if (@available(macOS 15.0, *)) {
        if (_residencySet) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)_residencySet;
            [_queue removeResidencySet:rset];
            [rset endResidency];
            _residencySet = nil;
        }
    }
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
    _ane = nil;
    [_ownedBufs removeAllObjects];
    _ownedBufs = nil;
    [_targetShardBufs removeAllObjects];
    _targetShardBufs = nil;
    [_draftShardBufs removeAllObjects];
    _draftShardBufs = nil;
    free(mgWeightRes);
    mgWeightRes = NULL;
    mgWeightResCount = 0;
    [_mgWeightBufs removeAllObjects];
    _mgWeightBufs = nil;
    [_mgSlotKvBufs removeAllObjects];
    _mgSlotKvBufs = nil;
    [_mgSlotDraftKvBufs removeAllObjects];
    _mgSlotDraftKvBufs = nil;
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

static id<MTLComputePipelineState> gl_make_pso_fc(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                                  bool aligned_w, bool aligned_bf16_s)
{
    NSError *err = nil;
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&aligned_w type:MTLDataTypeBool atIndex:0];
    [cv setConstantValue:&aligned_bf16_s type:MTLDataTypeBool atIndex:1];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:cv error:&err];
    if (!fn) {
        fprintf(stderr, "glimmer: shader function %s (fc) not found: %s\n", name.UTF8String,
                err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "glimmer: PSO %s (fc) failed: %s\n", name.UTF8String,
                err.localizedDescription.UTF8String);
    }
    return pso;
}

static id<MTLComputePipelineState> gl_make_pso_kv(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                                  bool kv_int8)
{
    NSError *err = nil;
    MTLFunctionConstantValues *cv = [MTLFunctionConstantValues new];
    [cv setConstantValue:&kv_int8 type:MTLDataTypeBool atIndex:2];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:cv error:&err];
    if (!fn) {
        fprintf(stderr, "glimmer: shader function %s (kv) not found: %s\n", name.UTF8String,
                err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "glimmer: PSO %s (kv) failed: %s\n", name.UTF8String,
                err.localizedDescription.UTF8String);
    }
    return pso;
}

static int gl_run_m4_probe(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib, NSString *name)
{
    id<MTLComputePipelineState> pso = gl_make_pso(dev, lib, name);
    if (!pso) return 0;
    id<MTLBuffer> out = [dev newBufferWithLength:32u * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!out) return 0;
    memset(out.contents, 0xff, out.length);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return 0;
    const uint32_t *res = (const uint32_t *)out.contents;
    for (int i = 0; i < 32; i++) {
        if (res[i] != 0u) return 0;
    }
    return 1;
}

static void gl_init_metal4(GlimmerCtx *ctx, const char *shader_path)
{
    ctx->hasMetal4 = 0;
    ctx->hasMgMetal4 = 0;
    ctx->hasMgMetal4Dec8 = 0;
    ctx->hasMgMetal4Dec16 = 0;
    ctx->hasMgMetal4M1 = 0;
    ctx->hasMgMetal4Attn = 0;
    ctx->hasMgMetal4NoSal = 0;
    ctx->m4Decode = 17;
    ctx->m4PrefillInt8 = 0;
    ctx->m4PrefillInt8Min = 192u;

    const char *toggle = getenv("MLXASM_METAL4");
    int forced = (toggle != NULL && atoi(toggle) != 0);
    if (toggle != NULL && !forced) return;

    const MTLGPUFamily apple10_family = (MTLGPUFamily)1010;
    const MTLLanguageVersion metal4_ver = (MTLLanguageVersion)(4 << 16);

    if (@available(macOS 26.0, *)) {
        if (!forced && ![ctx.dev supportsFamily:apple10_family]) return;

        char m4path[1024];
        const char *slash = shader_path ? strrchr(shader_path, '/') : NULL;
        if (slash) {
            size_t dir_len = (size_t)(slash - shader_path);
            if (dir_len + 24u < sizeof(m4path)) {
                memcpy(m4path, shader_path, dir_len);
                snprintf(m4path + dir_len, sizeof(m4path) - dir_len, "/glimmer_metal4.metal");
            } else {
                snprintf(m4path, sizeof(m4path), "src/metal/glimmer_metal4.metal");
            }
        } else {
            snprintf(m4path, sizeof(m4path), "src/metal/glimmer_metal4.metal");
        }

        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:m4path]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src && strcmp(m4path, "src/metal/glimmer_metal4.metal") != 0) {
            src = [NSString stringWithContentsOfFile:@"src/metal/glimmer_metal4.metal"
                                            encoding:NSUTF8StringEncoding
                                               error:&err];
        }
        if (!src) return;

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = metal4_ver;
        id<MTLLibrary> lib4 = [ctx.dev newLibraryWithSource:src options:opts error:&err];
        if (!lib4) {
            if (forced) {
                fprintf(stderr, "glimmer: Metal 4 compile unavailable, using Metal 3: %s\n",
                        err ? err.localizedDescription.UTF8String : "unknown");
            }
            return;
        }
        if (!gl_run_m4_probe(ctx.dev, ctx.queue, lib4, @"gl4_layout_probe")) {
            if (forced) {
                fprintf(stderr, "glimmer: Metal 4 cooperative tensor layout mismatch, using Metal 3\n");
            }
            return;
        }

        ctx.lib4 = lib4;
        ctx.pM4Af4Gemm     = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_gemm", false, false);
        ctx.pM4Af4GemmAl   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_gemm", true, true);
        ctx.pM4Af4Qkvg     = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_qkvg", false, false);
        ctx.pM4Af4QkvgAl   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_qkvg", true, true);
        ctx.pM4Af4SwiGlu   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_swiglu", false, false);
        ctx.pM4Af4SwiGluAl = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_swiglu", true, true);
        ctx.pM4Af8Gemm     = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af8_gemm", false, false);
        ctx.pM4Af8GemmAl   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af8_gemm", true, true);
        ctx.pM4Fq4Gemm     = gl_make_pso_fc(ctx.dev, lib4, @"gl4_fq4_gemm", false, false);
        ctx.pM4Fq4GemmAl   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_fq4_gemm", true, true);
        ctx.pM4Fq4SwiGlu   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_fq4_swiglu", false, false);
        ctx.pM4Fq4SwiGluAl = gl_make_pso_fc(ctx.dev, lib4, @"gl4_fq4_swiglu", true, true);
        ctx.pM4Bf16Gemm    = gl_make_pso_fc(ctx.dev, lib4, @"gl4_bf16_gemm", false, false);
        ctx.pM4Bf16GemmAl  = gl_make_pso_fc(ctx.dev, lib4, @"gl4_bf16_gemm", true, true);

        if (!ctx.pM4Af4Gemm || !ctx.pM4Af4GemmAl || !ctx.pM4Af4Qkvg || !ctx.pM4Af4QkvgAl ||
            !ctx.pM4Af4SwiGlu || !ctx.pM4Af4SwiGluAl || !ctx.pM4Af8Gemm || !ctx.pM4Af8GemmAl ||
            !ctx.pM4Fq4Gemm || !ctx.pM4Fq4GemmAl || !ctx.pM4Fq4SwiGlu || !ctx.pM4Fq4SwiGluAl ||
            !ctx.pM4Bf16Gemm || !ctx.pM4Bf16GemmAl) {
            ctx.lib4 = nil;
            return;
        }

        ctx->hasMetal4 = 1;
        const char *m4d = getenv("MLXASM_METAL4_DECODE");
        if (!m4d) ctx->m4Decode = 8;
        else if (atoi(m4d) <= 0) ctx->m4Decode = 17;
        else if (atoi(m4d) == 1) ctx->m4Decode = 2;
        else ctx->m4Decode = atoi(m4d);

        ctx.pMgM4GemmM32             = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gemm_m32");
        ctx.pMgM4GemmM64             = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gemm_m64");
        ctx.pMgM4StagedGemmM64       = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_gemm_m64");
        ctx.pMgM4StagedGemmM64N64    = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_gemm_m64_n64");
        ctx.pMgM4StagedGemmM128N64   = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_gemm_m128_n64");
        ctx.pMgM4MultiM32            = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_m32");
        ctx.pMgM4MultiM64            = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_m64");
        ctx.pMgM4StagedMultiM64      = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_multi_m64");
        ctx.pMgM4StagedMultiM64N64   = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_multi_m64_n64");
        ctx.pMgM4StagedMultiM128N64  = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_multi_m128_n64");
        ctx.pMgM4GuM32               = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gate_up_swiglu_m32");
        ctx.pMgM4GuM64               = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gate_up_swiglu_m64");
        ctx.pMgM4StagedGuM64         = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_gu_m64");
        ctx.pMgM4StagedGuM128        = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_staged_gu_m128");
        ctx.pMgM4DecM1               = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_m1");
        ctx.pMgM4MultiDecM1          = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_dec_m1");
        ctx.pMgM4GuDecM1             = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gu_dec_m1");
        ctx.pMgM4DecM8               = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_m8");
        ctx.pMgM4DecN64M8            = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_n64_m8");
        ctx.pMgM4DecN64M8Argmax      = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_n64_m8_argmax");
        ctx.pMgM4DecM16              = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_m16");
        ctx.pMgM4DecN64M16           = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_n64_m16");
        ctx.pMgM4DecN64M16Argmax     = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_n64_m16_argmax");
        ctx.pMgM4DecGs64M8           = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_gs64_m8");
        ctx.pMgM4DecGs64M16          = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_gs64_m16");
        ctx.pMgM4MultiDecM8          = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_dec_m8");
        ctx.pMgM4MultiDecM16         = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_dec_m16");
        ctx.pMgM4GuDecM8             = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gu_dec_m8");
        ctx.pMgM4GuDecM16            = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gu_dec_m16");
        ctx.pMgM4DecNoSalN32Ks8M8    = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_nosal_n32_ks8_m8");
        ctx.pMgM4DecNoSalN64Ks4M8    = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_nosal_n64_ks4_m8");
        ctx.pMgM4DecNoSalN32Ks8M16   = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_nosal_n32_ks8_m16");
        ctx.pMgM4DecNoSalN64Ks4M16   = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_dec_nosal_n64_ks4_m16");
        ctx.pMgM4MultiDecNoSalKs4M8  = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_dec_nosal_ks4_m8");
        ctx.pMgM4MultiDecNoSalKs4M16 = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_dec_nosal_ks4_m16");
        ctx.pMgM4MultiDecNoSalKs8M16 = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_multi_dec_nosal_ks8_m16");
        ctx.pMgM4GuDecNoSalKs4M16    = gl_make_pso(ctx.dev, lib4, @"mg_m4_q4_gu_dec_m16_nosal_ks4");
        ctx.pMgM4AttnPrefill         = gl_make_pso(ctx.dev, lib4, @"mg_m4_attn_gqa16_prefill");

        if (ctx.pMgM4GemmM32 && ctx.pMgM4GemmM64 && ctx.pMgM4StagedGemmM64 &&
            ctx.pMgM4StagedGemmM64N64 && ctx.pMgM4StagedGemmM128N64 &&
            ctx.pMgM4MultiM32 && ctx.pMgM4MultiM64 && ctx.pMgM4StagedMultiM64 &&
            ctx.pMgM4StagedMultiM64N64 && ctx.pMgM4StagedMultiM128N64 &&
            ctx.pMgM4GuM32 && ctx.pMgM4GuM64 && ctx.pMgM4StagedGuM64 && ctx.pMgM4StagedGuM128) {
            ctx->hasMgMetal4 = 1;
        }
        const char *mg_dec_env = getenv("MLXASM_MG_M4_DECODE");
        const char *mg_dec8_env = getenv("MLXASM_MG_M4_DEC8");
        int mg_dec16_on = (!mg_dec_env || atoi(mg_dec_env) != 0);
        int mg_dec8_on = mg_dec8_env ? (atoi(mg_dec8_env) != 0) : (mg_dec_env && atoi(mg_dec_env) != 0);
        int dec_psos_ok = (ctx.pMgM4DecM8 && ctx.pMgM4DecN64M8 &&
                           ctx.pMgM4DecM16 && ctx.pMgM4DecN64M16 &&
                           ctx.pMgM4DecGs64M8 && ctx.pMgM4DecGs64M16 &&
                           ctx.pMgM4MultiDecM8 && ctx.pMgM4MultiDecM16 &&
                           ctx.pMgM4GuDecM8 && ctx.pMgM4GuDecM16);
        if (dec_psos_ok) {
            if (mg_dec8_on) ctx->hasMgMetal4Dec8 = 1;
            if (mg_dec16_on) ctx->hasMgMetal4Dec16 = 1;
        }
        const char *mg_nosal_env = getenv("MLXASM_MG_M4_NOSAL");
        int mg_nosal_on = (!mg_nosal_env || atoi(mg_nosal_env) != 0);
        if (mg_nosal_on && ctx.pMgM4DecNoSalN32Ks8M8 && ctx.pMgM4DecNoSalN64Ks4M8 &&
            ctx.pMgM4DecNoSalN32Ks8M16 && ctx.pMgM4DecNoSalN64Ks4M16 &&
            ctx.pMgM4MultiDecNoSalKs4M8 && ctx.pMgM4MultiDecNoSalKs4M16 &&
            ctx.pMgM4MultiDecNoSalKs8M16 && ctx.pMgM4GuDecNoSalKs4M16) {
            ctx->hasMgMetal4NoSal = 1;
        }
        const char *mg_m1_env = getenv("MLXASM_MG_M4_M1");
        int mg_m1_on = (mg_m1_env && atoi(mg_m1_env) != 0);
        if (mg_m1_on && ctx.pMgM4DecM1 && ctx.pMgM4MultiDecM1 && ctx.pMgM4GuDecM1) {
            ctx->hasMgMetal4M1 = 1;
        }
        const char *mg_attn_env = getenv("MLXASM_MG_M4_ATTN");
        int mg_attn_on = (!mg_attn_env || atoi(mg_attn_env) != 0);
        if (mg_attn_on && ctx.pMgM4AttnPrefill &&
            ctx.pMgM4AttnPrefill.staticThreadgroupMemoryLength <= 32768u) {
            ctx->hasMgMetal4Attn = 1;
        }

        const char *i8_env = getenv("MLXASM_PF_INT8");
        const char *i8_min = getenv("MLXASM_PF_INT8_MIN");
        if (i8_min && atoi(i8_min) >= 32) ctx->m4PrefillInt8Min = (uint32_t)atoi(i8_min);
        if (i8_env && atoi(i8_env) != 0 && gl_run_m4_probe(ctx.dev, ctx.queue, lib4, @"gl4_layout_probe_i8")) {
            ctx.pM4I8Quantize    = gl_make_pso(ctx.dev, lib4, @"gl4_i8_quantize");
            ctx.pM4Af4I8Gemm     = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_i8_gemm", false, false);
            ctx.pM4Af4I8GemmAl   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_i8_gemm", true, true);
            ctx.pM4Af4I8Qkvg     = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_i8_qkvg", false, false);
            ctx.pM4Af4I8QkvgAl   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_i8_qkvg", true, true);
            ctx.pM4Af4I8SwiGlu   = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_i8_swiglu", false, false);
            ctx.pM4Af4I8SwiGluAl = gl_make_pso_fc(ctx.dev, lib4, @"gl4_af4_i8_swiglu", true, true);
            if (ctx.pM4I8Quantize && ctx.pM4Af4I8Gemm && ctx.pM4Af4I8GemmAl &&
                ctx.pM4Af4I8Qkvg && ctx.pM4Af4I8QkvgAl && ctx.pM4Af4I8SwiGlu && ctx.pM4Af4I8SwiGluAl) {
                ctx->m4PrefillInt8 = 1;
            }
        }
    } else if (forced) {
        fprintf(stderr, "glimmer: Metal 4 requires macOS 26, using Metal 3\n");
    }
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
        opts.languageVersion = MTLLanguageVersion3_2;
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
    ctx.pAffine4MvU4  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_g64_u4_f32");
    ctx.pAffine4Mv4r  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_g64_4r_f32");
    ctx.pAffine4RegMma = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_f32", false, false);
    ctx.pAffine4RegMmaAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_f32", true, true);
    ctx.pAffine4RegMmaSwiGlu = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_swiglu_f32", false, false);
    ctx.pAffine4RegMmaSwiGluAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_swiglu_f32", true, true);
    ctx.pAffine4RegMmaPair = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_pair_f32", false, false);
    ctx.pAffine4RegMmaPairAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_pair_f32", true, true);
    ctx.pAffine4RegMmaT16 = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_f32", false, false);
    ctx.pAffine4RegMmaT16Al = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_f32", true, true);
    ctx.pAffine4RegMmaT16SwiGlu = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_swiglu_f32", false, false);
    ctx.pAffine4RegMmaT16SwiGluAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_swiglu_f32", true, true);
    ctx.pAffine4Gemm  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_g64_f32");
    ctx.pAffine4Mv    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_f32");
    ctx.pAffine4Mm    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matmul_f32");
    ctx.pAffine8Mv    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine8_matvec_f32");
    ctx.pAffine8Mm    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine8_matmul_f32");
    ctx.pDenseMv      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_matvec_f32");
    ctx.pDenseMm      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_matmul_f32");
    ctx.pFq4RegMma    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_f32");
    ctx.pFq4RegMmaSwiGlu = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_swiglu_f32");
    ctx.pFq4RegMmaT16 = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_t16_f32");
    ctx.pFq4Gemm      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_gemm_f32");
    ctx.pFq4Mv        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_matvec_f32");
    ctx.pFq4Mm        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_matmul_f32");
    ctx.pEmbed        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_embed_f32");
    ctx.pRmsNorm      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_rmsnorm_f32");
    ctx.pNormAddNorm  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_norm_add_norm_f32");
    ctx.pQkNormRopeKv = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_qk_norm_rope_kv_f32", false);
    ctx.pQkNormRopeKvI8 = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_qk_norm_rope_kv_f32", true);
    ctx.pQkNorm       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_qk_norm_f32");
    ctx.pRope         = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_rope_half_split_f32");
    ctx.pKvStore      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_kv_store_bf16");
    ctx.pAttnGate     = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_attn_gate_f32");
    ctx.pAttnSplitK   = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_attn_splitk_f32", false);
    ctx.pAttnSplitKI8 = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_attn_splitk_f32", true);
    ctx.pAttnCombine  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_attn_combine_f32");
    ctx.pSwiGlu       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_swiglu_f32");
    ctx.pVecAdd       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_vec_add_f32");
    ctx.pSoftcap      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_softcap_f32");
    ctx.pArgmax       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_argmax_f32");
    ctx.pArgmax1      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_argmax_stage1_f32");
    ctx.pArgmax2      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_argmax_stage2_f32");
    ctx.pCaptureH     = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_capture_h_f32");
    ctx.pDraftConv    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_conv_f32");
    ctx.pDraftKvStore = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_context_kv_store_f32");
    ctx.pDraftAttn    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_attn_f32");
    ctx.pDraftTopk16  = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_topk16_f32");
    ctx.pDraftTopk16S1 = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_topk16_stage1_f32");
    ctx.pDraftTopk16S2 = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_topk16_stage2_f32");
    ctx.pDraftSelChain = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_select_chain_f32");
    ctx.pAffine4MvU4H      = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_g64_u4_h", false, false);
    ctx.pAffine4MvU4HAl    = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_g64_u4_h", true, true);
    ctx.pAffine4Ks4H       = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_ks4_h", false, false);
    ctx.pAffine4Ks4HAl     = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_ks4_h", true, true);
    ctx.pAffine4N16SbH     = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_n16_2sg_sb_h", false, false);
    ctx.pAffine4N16SbHAl   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_n16_2sg_sb_h", true, true);
    ctx.pAffine4Ks4SwiGluH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_ks4_swiglu_h", false, false);
    ctx.pAffine4Ks4SwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_ks4_swiglu_h", true, true);
    ctx.pAffine4Ks4PairH   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_ks4_pair_h", false, false);
    ctx.pAffine4Ks4PairHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_ks4_pair_h", true, true);
    ctx.pAffine4T16Ks4H    = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_ks4_h", false, false);
    ctx.pAffine4T16Ks4HAl  = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_ks4_h", true, true);
    ctx.pAffine4T16Ks4SwiGluH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_ks4_swiglu_h", false, false);
    ctx.pAffine4T16Ks4SwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_regmma_g64_t16_ks4_swiglu_h", true, true);
    ctx.pAffine4GemmK64H   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_g64_k64_h", false, false);
    ctx.pAffine4GemmK64HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_g64_k64_h", true, true);
    ctx.pAffine4GemmM32N64H   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_g64_m32n64_h", false, false);
    ctx.pAffine4GemmM32N64HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_g64_m32n64_h", true, true);
    ctx.pAffine4MvH        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matvec_h");
    ctx.pAffine4MmH        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine4_matmul_h");
    ctx.pAffine8MvH        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine8_matvec_h");
    ctx.pAffine8MmH        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_affine8_matmul_h");
    ctx.pDenseRegMmaKs4H   = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_regmma_ks4_h");
    ctx.pDenseMvH          = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_matvec_h");
    ctx.pDenseMmH          = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_matmul_h");
    ctx.pFq4Ks4H           = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_ks4_h", false, false);
    ctx.pFq4Ks4HAl         = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_ks4_h", true, true);
    ctx.pFq4Ks4SwiGluH     = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_ks4_swiglu_h", false, false);
    ctx.pFq4Ks4SwiGluHAl   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_ks4_swiglu_h", true, true);
    ctx.pFq4T16Ks4H        = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_t16_ks4_h", false, false);
    ctx.pFq4T16Ks4HAl      = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_regmma_t16_ks4_h", true, true);
    ctx.pFq4GemmK64H       = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_gemm_k64_h");
    ctx.pFq4MvH            = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_matvec_h");
    ctx.pFq4MmH            = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fq4_matmul_h");
    ctx.pRmsNormH          = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_rmsnorm_h");
    ctx.pNormAddNormH      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_norm_add_norm_h");
    ctx.pSwiGluH           = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_swiglu_h");
    ctx.pFaGqa16D128H      = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_fa_gqa16_d128_h", false);
    ctx.pFaGqa16D128HI8    = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_fa_gqa16_d128_h", true);
    ctx.pFaGqa16D128Sk     = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_fa_gqa16_d128_splitk", false);
    ctx.pFaGqa16D128SkI8   = gl_make_pso_kv(ctx.dev, ctx.lib, @"glimmer_fa_gqa16_d128_splitk", true);
    ctx.pAttnCombineH      = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_attn_combine_h");
    ctx.pAttnGateH         = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_attn_gate_h");
    ctx.pDraftConvPrepH    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_conv_prep_h");
    ctx.pDraftAttnH        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_attn_h");
    ctx.pDraftFaSk         = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_fa_gqa16_d128_draft_sk");
    ctx.pDraftAttnCombineH = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_attn_combine_h");
    ctx.pAf4ToI8           = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_af4_to_i8_t", false, false);
    ctx.pAf4ToI8Al         = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_af4_to_i8_t", true, true);
    ctx.pPrepVerifyToks    = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_prep_verify_toks");
    ctx.pDraftSelChainConf = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_select_chain_conf_f32");
    ctx.pDraftQknrk        = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_draft_qknrk_f32");
    ctx.pAffine8MvU4H      = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_matvec_g64_u4_h", false, false);
    ctx.pAffine8MvU4HAl    = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_matvec_g64_u4_h", true, true);
    ctx.pAffine8N16SbH     = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_n16_2sg_sb_h", false, false);
    ctx.pAffine8N16SbHAl   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_n16_2sg_sb_h", true, true);
    ctx.pAffine8T16N16SbH  = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_t16_n16_2sg_sb_h", false, false);
    ctx.pAffine8T16N16SbHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_t16_n16_2sg_sb_h", true, true);
    ctx.pAffine8GemmSwz32H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_gemm_swz_64x32_h", false, false);
    ctx.pAffine8GemmSwz32HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine8_gemm_swz_64x32_h", true, true);
    ctx.pAffine4MvU4SwiGluH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_mv_u4_swiglu_h", false, false);
    ctx.pAffine4MvU4SwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_mv_u4_swiglu_h", true, true);
    ctx.pAffine4QkvgMvU4H  = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_mv_u4_h", false, false);
    ctx.pAffine4QkvgMvU4HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_mv_u4_h", true, true);
    ctx.pAffine4N16SbSwiGluH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_n16_2sg_sb_swiglu_h", false, false);
    ctx.pAffine4N16SbSwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_n16_2sg_sb_swiglu_h", true, true);
    ctx.pAffine4T16N16SbH  = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_t16_n16_2sg_sb_h", false, false);
    ctx.pAffine4T16N16SbHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_t16_n16_2sg_sb_h", true, true);
    ctx.pAffine4T16N16SbSwiGluH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_t16_n16_2sg_sb_swiglu_h", false, false);
    ctx.pAffine4T16N16SbSwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_t16_n16_2sg_sb_swiglu_h", true, true);
    ctx.pAffine4QkvgN16SbH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_n16_2sg_sb_h", false, false);
    ctx.pAffine4QkvgN16SbHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_n16_2sg_sb_h", true, true);
    ctx.pAffine4QkvgT16N16SbH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_t16_n16_2sg_sb_h", false, false);
    ctx.pAffine4QkvgT16N16SbHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_t16_n16_2sg_sb_h", true, true);
    ctx.pFq4N16SbH         = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_n16_2sg_sb_h", false, false);
    ctx.pFq4N16SbHAl       = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_n16_2sg_sb_h", true, true);
    ctx.pFq4N16SbSwiGluH   = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_n16_2sg_sb_swiglu_h", false, false);
    ctx.pFq4N16SbSwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_n16_2sg_sb_swiglu_h", true, true);
    ctx.pFq4T16N16SbH      = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_t16_n16_2sg_sb_h", false, false);
    ctx.pFq4T16N16SbHAl    = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_t16_n16_2sg_sb_h", true, true);
    ctx.pFq4T16N16SbSwiGluH = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_t16_n16_2sg_sb_swiglu_h", false, false);
    ctx.pFq4T16N16SbSwiGluHAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_fq4_t16_n16_2sg_sb_swiglu_h", true, true);
    ctx.pDenseRegMmaT16Ks4H = gl_make_pso(ctx.dev, ctx.lib, @"glimmer_dense_regmma_t16_ks4_h");
    ctx.pAffine4GemmSwz64H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_swz_64x64_h", false, false);
    ctx.pAffine4GemmSwz64HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_swz_64x64_h", true, true);
    ctx.pAffine4GemmSwz32H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_swz_64x32_h", false, false);
    ctx.pAffine4GemmSwz32HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_swz_64x32_h", true, true);
    ctx.pAffine4GemmSwz16H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_swz_64x16_h", false, false);
    ctx.pAffine4GemmSwz16HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_gemm_swz_64x16_h", true, true);
    ctx.pAffine4QkvgSwz64H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_swz_64x64_h", false, false);
    ctx.pAffine4QkvgSwz64HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_swz_64x64_h", true, true);
    ctx.pAffine4QkvgSwz32H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_swz_64x32_h", false, false);
    ctx.pAffine4QkvgSwz32HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_swz_64x32_h", true, true);
    ctx.pAffine4QkvgSwz16H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_swz_64x16_h", false, false);
    ctx.pAffine4QkvgSwz16HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_qkvg_swz_64x16_h", true, true);
    ctx.pAffine4SwiGluSwz64H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_swiglu_swz_32x64_h", false, false);
    ctx.pAffine4SwiGluSwz64HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_swiglu_swz_32x64_h", true, true);
    ctx.pAffine4SwiGluSwz32H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_swiglu_swz_32x32_h", false, false);
    ctx.pAffine4SwiGluSwz32HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_swiglu_swz_32x32_h", true, true);
    ctx.pAffine4SwiGluSwz16H = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_swiglu_swz_32x16_h", false, false);
    ctx.pAffine4SwiGluSwz16HAl = gl_make_pso_fc(ctx.dev, ctx.lib, @"glimmer_affine4_swiglu_swz_32x16_h", true, true);

    if (!ctx.pAffine4MvU4 || !ctx.pAffine4Mv4r || !ctx.pAffine4RegMma || !ctx.pAffine4RegMmaAl ||
        !ctx.pAffine4RegMmaSwiGlu || !ctx.pAffine4RegMmaSwiGluAl || !ctx.pAffine4RegMmaPair || !ctx.pAffine4RegMmaPairAl ||
        !ctx.pAffine4RegMmaT16 || !ctx.pAffine4RegMmaT16Al || !ctx.pAffine4RegMmaT16SwiGlu || !ctx.pAffine4RegMmaT16SwiGluAl || !ctx.pAffine4Gemm ||
        !ctx.pAffine4Mv || !ctx.pAffine4Mm || !ctx.pAffine8Mv || !ctx.pAffine8Mm ||
        !ctx.pDenseMv || !ctx.pDenseMm || !ctx.pFq4RegMma || !ctx.pFq4RegMmaSwiGlu || !ctx.pFq4RegMmaT16 || !ctx.pFq4Gemm ||
        !ctx.pFq4Mv || !ctx.pFq4Mm ||
        !ctx.pEmbed || !ctx.pRmsNorm || !ctx.pNormAddNorm || !ctx.pQkNormRopeKv || !ctx.pQkNormRopeKvI8 || !ctx.pQkNorm || !ctx.pRope ||
        !ctx.pKvStore || !ctx.pAttnGate || !ctx.pAttnSplitK || !ctx.pAttnSplitKI8 || !ctx.pAttnCombine || !ctx.pSwiGlu || !ctx.pVecAdd ||
        !ctx.pSoftcap || !ctx.pArgmax || !ctx.pArgmax1 || !ctx.pArgmax2 || !ctx.pCaptureH || !ctx.pDraftConv ||
        !ctx.pDraftKvStore || !ctx.pDraftAttn || !ctx.pDraftTopk16 || !ctx.pDraftTopk16S1 || !ctx.pDraftTopk16S2 || !ctx.pDraftSelChain ||
        !ctx.pAffine4MvU4H || !ctx.pAffine4MvU4HAl || !ctx.pAffine4Ks4H || !ctx.pAffine4Ks4HAl || !ctx.pAffine4N16SbH || !ctx.pAffine4N16SbHAl ||
        !ctx.pAffine4Ks4SwiGluH || !ctx.pAffine4Ks4SwiGluHAl || !ctx.pAffine4Ks4PairH || !ctx.pAffine4Ks4PairHAl ||
        !ctx.pAffine4T16Ks4H || !ctx.pAffine4T16Ks4HAl || !ctx.pAffine4T16Ks4SwiGluH || !ctx.pAffine4T16Ks4SwiGluHAl ||
        !ctx.pAffine4GemmK64H || !ctx.pAffine4GemmK64HAl ||
        !ctx.pAffine4GemmM32N64H || !ctx.pAffine4GemmM32N64HAl || !ctx.pAffine4MvH || !ctx.pAffine4MmH ||
        !ctx.pAffine8MvH || !ctx.pAffine8MmH || !ctx.pDenseRegMmaKs4H || !ctx.pDenseMvH || !ctx.pDenseMmH ||
        !ctx.pFq4Ks4H || !ctx.pFq4Ks4HAl || !ctx.pFq4Ks4SwiGluH || !ctx.pFq4Ks4SwiGluHAl || !ctx.pFq4T16Ks4H || !ctx.pFq4T16Ks4HAl || !ctx.pFq4GemmK64H || !ctx.pFq4MvH || !ctx.pFq4MmH ||
        !ctx.pRmsNormH || !ctx.pNormAddNormH || !ctx.pSwiGluH || !ctx.pFaGqa16D128H || !ctx.pFaGqa16D128HI8 || !ctx.pFaGqa16D128Sk || !ctx.pFaGqa16D128SkI8 ||
        !ctx.pAttnCombineH || !ctx.pAttnGateH || !ctx.pDraftConvPrepH || !ctx.pDraftAttnH || !ctx.pDraftFaSk || !ctx.pDraftAttnCombineH ||
        !ctx.pAf4ToI8 || !ctx.pAf4ToI8Al ||
        !ctx.pPrepVerifyToks || !ctx.pDraftSelChainConf || !ctx.pDraftQknrk ||
        !ctx.pAffine8MvU4H || !ctx.pAffine8MvU4HAl || !ctx.pAffine8N16SbH || !ctx.pAffine8N16SbHAl ||
        !ctx.pAffine8T16N16SbH || !ctx.pAffine8T16N16SbHAl || !ctx.pAffine8GemmSwz32H || !ctx.pAffine8GemmSwz32HAl ||
        !ctx.pAffine4MvU4SwiGluH || !ctx.pAffine4MvU4SwiGluHAl || !ctx.pAffine4QkvgMvU4H || !ctx.pAffine4QkvgMvU4HAl ||
        !ctx.pAffine4N16SbSwiGluH || !ctx.pAffine4N16SbSwiGluHAl || !ctx.pAffine4T16N16SbH || !ctx.pAffine4T16N16SbHAl ||
        !ctx.pAffine4T16N16SbSwiGluH || !ctx.pAffine4T16N16SbSwiGluHAl || !ctx.pAffine4QkvgN16SbH || !ctx.pAffine4QkvgN16SbHAl ||
        !ctx.pAffine4QkvgT16N16SbH || !ctx.pAffine4QkvgT16N16SbHAl ||
        !ctx.pFq4N16SbH || !ctx.pFq4N16SbHAl || !ctx.pFq4N16SbSwiGluH || !ctx.pFq4N16SbSwiGluHAl ||
        !ctx.pFq4T16N16SbH || !ctx.pFq4T16N16SbHAl || !ctx.pFq4T16N16SbSwiGluH || !ctx.pFq4T16N16SbSwiGluHAl ||
        !ctx.pDenseRegMmaT16Ks4H ||
        !ctx.pAffine4GemmSwz64H || !ctx.pAffine4GemmSwz64HAl || !ctx.pAffine4GemmSwz32H || !ctx.pAffine4GemmSwz32HAl ||
        !ctx.pAffine4GemmSwz16H || !ctx.pAffine4GemmSwz16HAl ||
        !ctx.pAffine4QkvgSwz64H || !ctx.pAffine4QkvgSwz64HAl || !ctx.pAffine4QkvgSwz32H || !ctx.pAffine4QkvgSwz32HAl ||
        !ctx.pAffine4QkvgSwz16H || !ctx.pAffine4QkvgSwz16HAl ||
        !ctx.pAffine4SwiGluSwz64H || !ctx.pAffine4SwiGluSwz64HAl || !ctx.pAffine4SwiGluSwz32H || !ctx.pAffine4SwiGluSwz32HAl ||
        !ctx.pAffine4SwiGluSwz16H || !ctx.pAffine4SwiGluSwz16HAl) {
        return -1;
    }

    if (@available(macOS 15.0, *)) {
        ctx.pMgRepackQ4          = gl_make_pso(ctx.dev, ctx.lib, @"mg_repack_q4_tiles");
        ctx.pMgQuantGs64         = gl_make_pso(ctx.dev, ctx.lib, @"mg_quant_bf16_q4_gs64_tiles");
        ctx.pMgEmbedQ4           = gl_make_pso(ctx.dev, ctx.lib, @"mg_embed_q4");
        ctx.pMgEmbedBf16         = gl_make_pso(ctx.dev, ctx.lib, @"mg_embed_bf16");
        ctx.pMgRmsNormBf16       = gl_make_pso(ctx.dev, ctx.lib, @"mg_rmsnorm_bf16");
        ctx.pMgPostResPreNorm    = gl_make_pso(ctx.dev, ctx.lib, @"mg_post_res_prenorm_f32");
        ctx.pMgPostResPreNormV4  = gl_make_pso(ctx.dev, ctx.lib, @"mg_post_res_prenorm_dec_v4");
        ctx.pMgQ4GemvM1          = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gemv_m1");
        ctx.pMgQ4GemvM1NoSal     = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gemv_m1_nosal");
        ctx.pMgQ4GemvM1Argmax    = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gemv_m1_argmax");
        ctx.pMgQ4MultiM1         = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_multi_m1");
        ctx.pMgQ4MultiM1NoSal    = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_multi_m1_nosal");
        ctx.pMgQ4GuM1            = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gate_up_swiglu_m1");
        ctx.pMgQ4GuM1NoSal       = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gu_m1_nosal");
        ctx.pMgBf16Gemv          = gl_make_pso(ctx.dev, ctx.lib, @"mg_bf16_gemv");
        ctx.pMgQkRopeKv          = gl_make_pso(ctx.dev, ctx.lib, @"mg_qk_norm_rope_kv");
        ctx.pMgQkRopeKvBatch     = gl_make_pso(ctx.dev, ctx.lib, @"mg_qk_norm_rope_kv_batch");
        ctx.pMgAttnDirect        = gl_make_pso(ctx.dev, ctx.lib, @"mg_attn_gqa16_direct");
        ctx.pMgAttnPrefill       = gl_make_pso(ctx.dev, ctx.lib, @"mg_attn_gqa16_prefill");
        ctx.pMgAttnSplit         = gl_make_pso(ctx.dev, ctx.lib, @"mg_attn_gqa16_split");
        ctx.pMgAttnSplitM8       = gl_make_pso(ctx.dev, ctx.lib, @"mg_attn_gqa16_split_m8");
        ctx.pMgAttnMergeGate     = gl_make_pso(ctx.dev, ctx.lib, @"mg_attn_gqa16_merge_gate");
        ctx.pMgCandAttnM1        = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_m1_16q_4sg_sal");
        ctx.pMgCandAttnM1NoSal   = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_m1_32tg_nosal");
        ctx.pMgCandAttnM1Batch   = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_m1_batch_sal");
        ctx.pMgCandAttnM8_2p     = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_m8_16q_4sg_2p");
        ctx.pMgCandAttnM8Sal     = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_m8_16q_4sg_sal");
        ctx.pMgCandAttnDecNoSal  = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_dec_nosal");
        ctx.pMgReduceXSum16      = gl_make_pso(ctx.dev, ctx.lib, @"mg_reduce_xsum16_to_256");
        ctx.pMgCandAttn8RowMma   = gl_make_pso(ctx.dev, ctx.lib, @"cand_attn_8row_mma_1pass");
        ctx.pMgArgmaxP1          = gl_make_pso(ctx.dev, ctx.lib, @"mg_argmax_p1");
        ctx.pMgArgmaxP2          = gl_make_pso(ctx.dev, ctx.lib, @"mg_argmax_p2");
        ctx.pMgTop16P1           = gl_make_pso(ctx.dev, ctx.lib, @"mg_top16_p1");
        ctx.pMgTop16P2           = gl_make_pso(ctx.dev, ctx.lib, @"mg_top16_p2");
        ctx.pMgDraftConvDyn      = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_conv_dyn");
        ctx.pMgDraftConv1ResNorm = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_conv1_res_rmsnorm");
        ctx.pMgDraftQnormRope    = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_qnorm_rope");
        ctx.pMgDraftKnormRopeKv  = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_knorm_rope_kv");
        ctx.pMgDraftAttnGqa4     = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_attn_gqa4");
        ctx.pMgDraftSelChain     = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_select_chain");
        ctx.pMgDraftSelTree      = gl_make_pso(ctx.dev, ctx.lib, @"mg_draft_select_tree");
        ctx.pMgBf16GroupSum      = gl_make_pso(ctx.dev, ctx.lib, @"mg_bf16_group_sum");
        ctx.pMgCompactKvAll      = gl_make_pso(ctx.dev, ctx.lib, @"mg_compact_kv_all");
        ctx.pMgCompactTrace      = gl_make_pso(ctx.dev, ctx.lib, @"mg_compact_trace");
        ctx.pMgGatherTraceRows   = gl_make_pso(ctx.dev, ctx.lib, @"mg_gather_trace_rows");
        ctx.pMgGatherRowsF32     = gl_make_pso(ctx.dev, ctx.lib, @"mg_gather_rows_f32");
        ctx.pCandC               = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_u2_n64");
        ctx.pCandCArgmax         = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_u2_n64_argmax");
        ctx.pCandCGs64           = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_u2_n64");
        ctx.pCandCN32            = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_u2_n32");
        ctx.pCandCGs64N32        = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_u2_n32");
        ctx.pCandCMulti          = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_multi_u2_n64");
        ctx.pCandCMultiGs64      = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_multi_u2_n64");
        ctx.pCandCMultiN32       = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_multi_u2_n32");
        ctx.pCandCMultiGs64N32   = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_multi_u2_n32");
        ctx.pCandCGu             = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gu_fused_n32");
        ctx.pCandCGuGs64         = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_gu_fused_n32");
        ctx.pCandCM16            = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_u2_n64");
        ctx.pCandCM16Argmax      = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_u2_n32_argmax");
        ctx.pCandCM16Gs64        = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_m16_u2_n64");
        ctx.pCandCM16Multi       = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_multi_u2_n64");
        ctx.pCandCM16MultiGs64   = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_m16_multi_u2_n64");
        ctx.pCandCM16Gu          = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_gu_fused_n32");
        ctx.pCandCM16GuGs64      = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gs64_m16_gu_fused_n32");
        ctx.pCandCSingleC16Ks4   = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_single_c16_ks4");
        ctx.pCandCM16SingleC16Ks4 = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_single_c16_ks4");
        ctx.pCandCMultiC16Ks4    = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_multi_c16_ks4");
        ctx.pCandCM16MultiC16Ks4 = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_multi_c16_ks4");
        ctx.pCandCGuC16Ks4       = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_gu_fused_c16_ks4");
        ctx.pCandCM16GuC16Ks4    = gl_make_pso(ctx.dev, ctx.lib, @"candC_bf_m16_gu_fused_c16_ks4");
        ctx.pMgPfM32             = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_pf_m32");
        ctx.pMgPfM32Gs64         = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gs64_pf_m32");
        ctx.pMgMultiPfM32        = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_multi_pf_m32");
        ctx.pMgMultiPfM32Gs64    = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gs64_multi_pf_m32");
        ctx.pMgGuPfM32           = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gu_pf_m32");
        ctx.pMgGuPfM32Gs64       = gl_make_pso(ctx.dev, ctx.lib, @"mg_q4_gs64_gu_pf_m32");
    }

    gl_init_metal4(ctx, path);
    return 0;
}

static id<MTLBuffer> gl_shard_buffer(GlimmerCtx *ctx, const st_model_t *st, uint32_t shard_idx)
{
    NSMutableArray *cache = (st == &ctx->stDraft) ? ctx.draftShardBufs : ctx.targetShardBufs;
    if (!cache || shard_idx >= st->n_shards) return nil;
    while (cache.count <= shard_idx) [cache addObject:[NSNull null]];
    id cur = cache[shard_idx];
    if (cur != [NSNull null]) return (id<MTLBuffer>)cur;

    const st_shard_t *sh = &st->shards[shard_idx];
    uint64_t pg = (uint64_t)ctx->pageSize;
    uint64_t file_al = ((uint64_t)sh->file_size + pg - 1ULL) & ~(pg - 1ULL);
    if (file_al <= (uint64_t)[ctx.dev maxBufferLength]) {
        id<MTLBuffer> mb = [ctx.dev newBufferWithBytesNoCopy:(uint8_t *)sh->base
                                                      length:(NSUInteger)file_al
                                                     options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                 deallocator:nil];
        if (mb) {
            cache[shard_idx] = mb;
            return mb;
        }
    }
    return nil;
}

static GlimmerBufRef *gl_wrap_tensor(GlimmerCtx *ctx, const st_model_t *st, const st_tensor_t *t)
{
    if (!t) return nil;
    const st_shard_t *sh = &st->shards[t->shard];
    if (t->offset + t->nbytes > sh->file_size) return nil;

    id<MTLBuffer> shBuf = gl_shard_buffer(ctx, st, t->shard);
    if (shBuf && t->offset + t->nbytes + 32ULL <= (uint64_t)shBuf.length) {
        GlimmerBufRef *r = [GlimmerBufRef new];
        r.buf = shBuf;
        r.off = t->offset;
        r.dtype = st_to_scalar_dtype(t->dtype);
        return r;
    }

    uint64_t pg = (uint64_t)ctx->pageSize;
    uint64_t st_off = t->offset & ~(pg - 1ULL);
    uint64_t en_off = (t->offset + t->nbytes + pg - 1ULL) & ~(pg - 1ULL);
    uint64_t file_al = ((uint64_t)sh->file_size + pg - 1ULL) & ~(pg - 1ULL);
    if (en_off > file_al) en_off = file_al;
    uint64_t len = en_off - st_off;
    id<MTLBuffer> mb = nil;
    if (t->offset + t->nbytes + 32ULL <= en_off) {
        mb = [ctx.dev newBufferWithBytesNoCopy:(uint8_t *)sh->base + st_off
                                        length:(NSUInteger)len
                                       options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                   deallocator:nil];
    }
    if (!mb) {
        uint64_t alloc_len = ((uint64_t)t->nbytes + 31ULL) & ~31ULL;
        alloc_len += 32ULL;
        mb = [ctx.dev newBufferWithLength:(NSUInteger)alloc_len options:MTLResourceStorageModeShared];
        if (!mb) return nil;
        memset(mb.contents, 0, (size_t)alloc_len);
        memcpy(mb.contents, (const uint8_t *)sh->base + t->offset, (size_t)t->nbytes);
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

static GlimmerBufRef *gl_wrap_tensor_aligned(GlimmerCtx *ctx, const st_model_t *st, const st_tensor_t *t,
                                             uint64_t align_mask, uint64_t max_copy_bytes)
{
    GlimmerBufRef *r = gl_wrap_tensor(ctx, st, t);
    if (!r) return nil;
    if (align_mask != 0ULL && (r.off & align_mask) != 0ULL && t->nbytes <= max_copy_bytes) {
        const st_shard_t *sh = &st->shards[t->shard];
        uint64_t alloc_len = ((uint64_t)t->nbytes + 31ULL) & ~31ULL;
        alloc_len += 32ULL;
        id<MTLBuffer> mb = [ctx.dev newBufferWithLength:(NSUInteger)alloc_len options:MTLResourceStorageModeShared];
        if (mb) {
            memset(mb.contents, 0, (size_t)alloc_len);
            memcpy(mb.contents, (const uint8_t *)sh->base + t->offset, (size_t)t->nbytes);
            [ctx.ownedBufs addObject:mb];
            r.buf = mb;
            r.off = 0;
        }
    }
    return r;
}

static GlimmerBufRef *gl_load_buf(GlimmerCtx *ctx, const st_model_t *st, const char *name)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "glimmer: missing tensor %s\n", name);
        return nil;
    }
    GlimmerBufRef *r = gl_wrap_tensor_aligned(ctx, st, t, 3ULL, 16ULL * 1024ULL * 1024ULL);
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
            twp->dtype != ST_U8 || tws->dtype != ST_F16 || two->dtype != ST_F16 ||
            twp->shape[0] > UINT32_MAX || twp->shape[1] > (UINT32_MAX / 2U) ||
            tws->shape[0] != twp->shape[0] || two->shape[0] != twp->shape[0] ||
            tws->shape[1] != two->shape[1] || tws->shape[1] > UINT32_MAX) {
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
        if (twp->nbytes < (uint64_t)N * (uint64_t)(K / 2U) ||
            tws->nbytes < (uint64_t)N * (uint64_t)n_groups * 2ULL ||
            two->nbytes < (uint64_t)N * (uint64_t)n_groups * 2ULL) {
            fprintf(stderr, "glimmer: truncated fractional_q4 tensor for %s\n", base_name);
            return nil;
        }
        GlimmerBufRef *rw = gl_wrap_tensor_aligned(ctx, st, twp, 15ULL, 4ULL * 1024ULL * 1024ULL);
        GlimmerBufRef *rs = gl_wrap_tensor_aligned(ctx, st, tws, 1ULL, 16ULL * 1024ULL * 1024ULL);
        GlimmerBufRef *ro = gl_wrap_tensor_aligned(ctx, st, two, 1ULL, 16ULL * 1024ULL * 1024ULL);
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
    if (!tw || tw->ndim != 2 || tw->shape[0] > UINT32_MAX || tw->shape[1] > UINT32_MAX) {
        fprintf(stderr, "glimmer: missing/invalid weight %s\n", n_w);
        return nil;
    }

    if (ts && tb && tw->dtype == ST_U32) {
        const gl_quant_override_t *ov = find_override(pc, base_name);
        int bits = ov ? ov->bits : (default_bits > 0 ? default_bits : 4);
        int gs = ov ? ov->group_size : (default_gs > 0 ? default_gs : 64);
        if (bits != 4 && bits != 8) bits = 4;
        uint32_t N = (uint32_t)tw->shape[0];
        uint64_t K_from_w = tw->shape[1] * (uint64_t)(32 / bits);
        if (ts->ndim != 2 || tb->ndim != 2 || ts->shape[0] != N || tb->shape[0] != N ||
            ts->shape[1] != tb->shape[1] || ts->shape[1] == 0 || ts->shape[1] > UINT32_MAX) {
            fprintf(stderr, "glimmer: invalid scales/biases for %s\n", base_name);
            return nil;
        }
        uint32_t n_groups = (uint32_t)ts->shape[1];
        if (K_from_w != (uint64_t)exp_K) {
            if (tw->shape[1] * 8ULL == (uint64_t)exp_K) bits = 4;
            else if (tw->shape[1] * 4ULL == (uint64_t)exp_K) bits = 8;
            else {
                fprintf(stderr, "glimmer: affine shape mismatch for %s (N=%u K=%llu vs %u x %u)\n",
                        base_name, N, (unsigned long long)K_from_w, exp_N, exp_K);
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
        uint64_t elem_bytes = (sdt == 2u) ? 4ULL : 2ULL;
        if (tw->nbytes < (uint64_t)N * tw->shape[1] * 4ULL ||
            ts->nbytes < (uint64_t)N * (uint64_t)n_groups * elem_bytes ||
            tb->nbytes < (uint64_t)N * (uint64_t)n_groups * elem_bytes) {
            fprintf(stderr, "glimmer: truncated affine tensor for %s\n", base_name);
            return nil;
        }
        GlimmerBufRef *rw = gl_wrap_tensor_aligned(ctx, st, tw, 15ULL, 4ULL * 1024ULL * 1024ULL);
        GlimmerBufRef *rs = gl_wrap_tensor_aligned(ctx, st, ts, elem_bytes - 1ULL, 16ULL * 1024ULL * 1024ULL);
        GlimmerBufRef *rb = gl_wrap_tensor_aligned(ctx, st, tb, elem_bytes - 1ULL, 16ULL * 1024ULL * 1024ULL);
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

    uint32_t dt = st_to_scalar_dtype(tw->dtype);
    if (dt == 0xFFFFFFFFu || (uint32_t)tw->shape[0] != exp_N || (uint32_t)tw->shape[1] != exp_K) {
        fprintf(stderr, "glimmer: dense weight mismatch for %s\n", n_w);
        return nil;
    }
    uint64_t d_elem = (dt == 2u) ? 4ULL : 2ULL;
    if (tw->nbytes < (uint64_t)exp_N * (uint64_t)exp_K * d_elem) {
        fprintf(stderr, "glimmer: truncated dense tensor for %s\n", n_w);
        return nil;
    }
    GlimmerBufRef *rw = gl_wrap_tensor_aligned(ctx, st, tw, 7ULL, 64ULL * 1024ULL * 1024ULL);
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
        uint64_t w_al_off;
        uint32_t w_shift;
        gl_affine_p_t p;
        id<MTLComputePipelineState> pso;
        MTLSize grid;
        if (lin.kind == GL_LIN_AFFINE4 && lin.groupSize == 64u && (lin.K & 63u) == 0u) {
            if (T == 1u && xOff == 0ULL) {
                w_al_off = lin.wOff & ~15ULL;
                w_shift = (uint32_t)(lin.wOff & 15ULL);
                pso = ctx.pAffine4MvU4;
                grid = MTLSizeMake((lin.N + 7u) >> 3, 1u, 1u);
            } else if (T == 1u) {
                w_al_off = lin.wOff & ~3ULL;
                w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
                pso = ctx.pAffine4Mv4r;
                grid = MTLSizeMake((lin.N + 15u) >> 4, 1u, 1u);
            } else if (T <= 8u) {
                w_al_off = lin.wOff & ~3ULL;
                w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
                int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
                pso = is_al ? ctx.pAffine4RegMmaAl : ctx.pAffine4RegMma;
                grid = MTLSizeMake((lin.N + 31u) >> 5, 1u, 1u);
            } else if (T <= 16u) {
                w_al_off = lin.wOff & ~3ULL;
                w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
                int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
                pso = is_al ? ctx.pAffine4RegMmaT16Al : ctx.pAffine4RegMmaT16;
                grid = MTLSizeMake((lin.N + 31u) >> 5, 1u, 1u);
            } else {
                w_al_off = lin.wOff & ~3ULL;
                w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
                if (T > 64u && (T & 63u) > 0u && (T & 63u) <= 16u) {
                    uint32_t t_main = T & ~63u;
                    uint32_t t_rem = T - t_main;
                    gl_affine_p_t pm = { lin.N, lin.K, t_main, lin.groupSize, 4u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                    [enc setComputePipelineState:ctx.pAffine4Gemm];
                    [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                    [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                    [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                    [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                    [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:4];
                    [enc setBytes:&pm length:sizeof(pm) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((lin.N + 63u) >> 6, t_main >> 6, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    gl_affine_p_t pr = { lin.N, lin.K, t_rem, lin.groupSize, 4u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                    id<MTLComputePipelineState> rpso = (t_rem <= 8u) ? ctx.pAffine4RegMma : ctx.pAffine4RegMmaT16;
                    MTLSize rgrid = MTLSizeMake((lin.N + 31u) >> 5, 1u, 1u);
                    [enc setComputePipelineState:rpso];
                    [enc setBuffer:yBuf offset:(NSUInteger)(yOff + (uint64_t)t_main * lin.N * sizeof(float)) atIndex:0];
                    [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                    [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                    [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                    [enc setBuffer:xBuf offset:(NSUInteger)(xOff + (uint64_t)t_main * lin.K * sizeof(float)) atIndex:4];
                    [enc setBytes:&pr length:sizeof(pr) atIndex:5];
                    [enc dispatchThreadgroups:rgrid
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                pso = ctx.pAffine4Gemm;
                grid = MTLSizeMake((lin.N + 63u) >> 6, (T + 63u) >> 6, 1u);
            }
        } else {
            w_al_off = lin.wOff & ~3ULL;
            w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
            pso = (T == 1u)
                ? ((lin.kind == GL_LIN_AFFINE8) ? ctx.pAffine8Mv : ctx.pAffine4Mv)
                : ((lin.kind == GL_LIN_AFFINE8) ? ctx.pAffine8Mm : ctx.pAffine4Mm);
            grid = MTLSizeMake((lin.N + 3u) >> 2, (T == 1u) ? 1u : ((T + 7u) >> 3), 1u);
        }
        p = (gl_affine_p_t){ lin.N, lin.K, T, lin.groupSize, (lin.kind == GL_LIN_AFFINE8) ? 8u : 4u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
        [enc setComputePipelineState:pso];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
        [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
        [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
        [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
        [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (lin.kind == GL_LIN_FQ4) {
        if (T >= 2u && lin.groupSize >= 64u && (lin.groupSize & 63u) == 0u && (lin.K & 63u) == 0u) {
            uint64_t w_al_off = lin.wOff & ~3ULL;
            uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
            gl_fq4_p_t p = { lin.N, lin.K, T, lin.groupSize, addRes, w_shift, {0, 0} };
            id<MTLComputePipelineState> pso;
            MTLSize grid;
            if (T <= 8u) {
                pso = ctx.pFq4RegMma;
                grid = MTLSizeMake((lin.N + 31u) >> 5, 1u, 1u);
            } else if (T <= 16u) {
                pso = ctx.pFq4RegMmaT16;
                grid = MTLSizeMake((lin.N + 31u) >> 5, 1u, 1u);
            } else {
                pso = ctx.pFq4Gemm;
                grid = MTLSizeMake((lin.N + 63u) >> 6, (T + 63u) >> 6, 1u);
            }
            [enc setComputePipelineState:pso];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            gl_fq4_p_t p = { lin.N, lin.K, T, lin.groupSize, addRes, 0u, {0, 0} };
            [enc setComputePipelineState:(T == 1u) ? ctx.pFq4Mv : ctx.pFq4Mm];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            NSUInteger ntgx = (lin.N + 3u) >> 2;
            NSUInteger ntgy = (T == 1u) ? 1u : ((T + 7u) >> 3);
            [enc dispatchThreadgroups:MTLSizeMake(ntgx, ntgy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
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

static void gl_enc_barrier(id<MTLComputeCommandEncoder> enc);

static int gl_enc_m4_i8_quantize(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                 id<MTLBuffer> xhBuf, uint64_t xhOff, uint32_t T, uint32_t K)
{
    if (!ctx->hasMetal4 || !ctx->m4PrefillInt8 || !ctx.pM4I8Quantize ||
        !ctx.bM4I8Codes || !ctx.bM4I8Scales || (K & 63u) != 0u) {
        return 0;
    }
    size_t need_codes = (size_t)T * (size_t)K;
    size_t need_scales = (size_t)T * (size_t)(K >> 6u) * 8u;
    if (need_codes > ctx.bM4I8Codes.length || need_scales > ctx.bM4I8Scales.length) {
        return 0;
    }
    uint32_t n_groups = T * (K >> 6u);
    uint32_t cfg[4] = { n_groups, 0u, 0u, 0u };
    [enc setComputePipelineState:ctx.pM4I8Quantize];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
    [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:1];
    [enc setBuffer:ctx.bM4I8Codes offset:0 atIndex:2];
    [enc setBuffer:ctx.bM4I8Scales offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_groups, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    gl_enc_barrier(enc);
    return 1;
}

static void gl_enc_af4_swz_one(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, GlimmerLin *lin,
                               id<MTLBuffer> yBuf, uint64_t yOff,
                               id<MTLBuffer> xhBuf, uint64_t xhOff,
                               uint32_t M, uint32_t addRes, uint32_t N, uint32_t K, uint32_t K_stride,
                               uint32_t tile_m)
{
    uint64_t w_al_off = lin.wOff & ~3ULL;
    uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
    int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
    gl_affine_p_t p = { N, K, M, lin.groupSize, 4u, lin.dtype, addRes, w_shift, K_stride, {0u, 0u, 0u} };
    id<MTLComputePipelineState> pso;
    uint32_t gy;
    if (tile_m == 64u) {
        pso = is_al ? ctx.pAffine4GemmSwz64HAl : ctx.pAffine4GemmSwz64H;
        gy = (M + 63u) >> 6u;
    } else if (tile_m == 32u) {
        pso = is_al ? ctx.pAffine4GemmSwz32HAl : ctx.pAffine4GemmSwz32H;
        gy = (M + 31u) >> 5u;
    } else {
        pso = is_al ? ctx.pAffine4GemmSwz16HAl : ctx.pAffine4GemmSwz16H;
        gy = (M + 15u) >> 4u;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
    [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
    [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
    [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
    [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, gy, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gl_enc_lin_h_ex(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, GlimmerLin *lin,
                            id<MTLBuffer> yBuf, uint64_t yOff,
                            id<MTLBuffer> xhBuf, uint64_t xhOff,
                            uint32_t T, uint32_t addRes,
                            uint32_t N_ov, uint32_t K_ov)
{
    uint32_t N = N_ov ? N_ov : lin.N;
    uint32_t K = K_ov ? K_ov : lin.K;
    uint32_t K_stride = (K != lin.K) ? lin.K : 0u;

    if (ctx->hasMetal4 && K_stride == 0u && T >= (uint32_t)ctx->m4Decode) {
        if (lin.kind == GL_LIN_AFFINE4 && lin.groupSize == 64u && (K & 63u) == 0u && K >= 64u) {
            int is_al = ((lin.wOff & 1ULL) == 0ULL && lin.dtype != 2u &&
                         (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
            uint32_t cfg[5] = { K, N, T, lin.dtype, addRes };
            if (ctx->m4PrefillInt8 && T >= ctx->m4PrefillInt8Min &&
                gl_enc_m4_i8_quantize(ctx, enc, xhBuf, xhOff, T, K)) {
                [enc setComputePipelineState:(is_al ? ctx.pM4Af4I8GemmAl : ctx.pM4Af4I8Gemm)];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:ctx.bM4I8Codes offset:0 atIndex:4];
                [enc setBuffer:ctx.bM4I8Scales offset:0 atIndex:5];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((N + 127u) >> 7u, (T + 31u) >> 5u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:(is_al ? ctx.pM4Af4GemmAl : ctx.pM4Af4Gemm)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (lin.kind == GL_LIN_AFFINE8 && lin.groupSize == 64u && (K & 63u) == 0u && K >= 64u) {
            int is_al = (lin.dtype != 2u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
            uint32_t cfg[5] = { K, N, T, lin.dtype, addRes };
            [enc setComputePipelineState:(is_al ? ctx.pM4Af8GemmAl : ctx.pM4Af8Gemm)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (lin.kind == GL_LIN_FQ4 && lin.groupSize >= 64u && (lin.groupSize & 63u) == 0u &&
            (K & 63u) == 0u && K >= 64u) {
            int is_al = ((lin.wOff & 1ULL) == 0ULL && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
            uint32_t cfg[5] = { K, N, T, lin.groupSize, addRes };
            [enc setComputePipelineState:(is_al ? ctx.pM4Fq4GemmAl : ctx.pM4Fq4Gemm)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        if (lin.kind == GL_LIN_DENSE && lin.dtype == 0u && (K & 15u) == 0u && K >= 16u) {
            int is_al = ((lin.wOff & 7ULL) == 0ULL && (K & 3u) == 0u);
            uint32_t cfg[4] = { K, N, T, addRes };
            [enc setComputePipelineState:(is_al ? ctx.pM4Bf16GemmAl : ctx.pM4Bf16Gemm)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:2];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
    }

    if (lin.kind == GL_LIN_AFFINE4 || lin.kind == GL_LIN_AFFINE8) {
        if (lin.kind == GL_LIN_AFFINE4 && lin.groupSize == 64u && (K & 63u) == 0u) {
            if (K_stride == 0u && T == 1u && (xhOff & 7ULL) == 0ULL) {
                uint64_t w_al_off = lin.wOff & ~15ULL;
                uint32_t w_shift = (uint32_t)(lin.wOff & 15ULL);
                int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
                gl_affine_p_t p = { N, K, T, lin.groupSize, 4u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                [enc setComputePipelineState:(is_al ? ctx.pAffine4MvU4HAl : ctx.pAffine4MvU4H)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            uint64_t w_al_off = lin.wOff & ~3ULL;
            uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
            int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
            if (K_stride == 0u && T >= 2u && T <= 8u && (K & 127u) == 0u && K >= 256u && lin.dtype == 0u) {
                gl_affine_p_t p = { N, K, T, lin.groupSize, 4u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                if (N >= 1024u) {
                    [enc setComputePipelineState:(is_al ? ctx.pAffine4N16SbHAl : ctx.pAffine4N16SbH)];
                    [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                    [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                    [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                    [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                    [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 15u) >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    return;
                }
                [enc setComputePipelineState:(is_al ? ctx.pAffine4Ks4HAl : ctx.pAffine4Ks4H)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (K_stride == 0u && T >= 2u && T <= 16u) {
                gl_affine_p_t p = { N, K, T, lin.groupSize, 4u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                if (T >= 9u && N < 1024u && (K & 127u) == 0u && K >= 256u && lin.dtype == 0u) {
                    [enc setComputePipelineState:(is_al ? ctx.pAffine4T16Ks4HAl : ctx.pAffine4T16Ks4H)];
                    [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                    [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                    [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                    [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                    [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                [enc setComputePipelineState:(is_al ? ctx.pAffine4T16N16SbHAl : ctx.pAffine4T16N16SbH)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
            if (T > 16u) {
                uint32_t t_done = 0u;
                uint32_t rem = T;
                if (N <= 512u) {
                    if (rem >= 32u) {
                        uint32_t t32 = ((rem & 31u) == 0u || (rem & 31u) > 16u) ? rem : (rem & ~31u);
                        gl_enc_af4_swz_one(ctx, enc, lin, yBuf, yOff, xhBuf, xhOff, t32, addRes, N, K, K_stride, 32u);
                        t_done += t32;
                        rem -= t32;
                    } else {
                        gl_enc_af4_swz_one(ctx, enc, lin, yBuf, yOff, xhBuf, xhOff, rem, addRes, N, K, K_stride, 32u);
                        return;
                    }
                } else {
                    if (rem >= 64u) {
                        uint32_t tail = rem & 63u;
                        uint32_t t64 = (tail == 0u || tail > 48u) ? rem : (rem & ~63u);
                        gl_enc_af4_swz_one(ctx, enc, lin, yBuf, yOff, xhBuf, xhOff, t64, addRes, N, K, K_stride, 64u);
                        t_done += t64;
                        rem -= t64;
                    } else if (rem > 48u) {
                        gl_enc_af4_swz_one(ctx, enc, lin, yBuf, yOff, xhBuf, xhOff, rem, addRes, N, K, K_stride, 64u);
                        return;
                    }
                    if (rem > 16u) {
                        uint32_t t32 = (rem >= 32u) ? 32u : rem;
                        gl_enc_af4_swz_one(ctx, enc, lin,
                                           yBuf, yOff + (uint64_t)t_done * N * sizeof(float),
                                           xhBuf, xhOff + (uint64_t)t_done * K * sizeof(uint16_t),
                                           t32, addRes, N, K, K_stride, 32u);
                        t_done += t32;
                        rem -= t32;
                    }
                }
                if (rem > 0u) {
                    if (K_stride == 0u && rem <= 8u) {
                        gl_enc_lin_h_ex(ctx, enc, lin,
                                        yBuf, yOff + (uint64_t)t_done * N * sizeof(float),
                                        xhBuf, xhOff + (uint64_t)t_done * K * sizeof(uint16_t),
                                        rem, addRes, N_ov, K_ov);
                    } else {
                        gl_enc_af4_swz_one(ctx, enc, lin,
                                           yBuf, yOff + (uint64_t)t_done * N * sizeof(float),
                                           xhBuf, xhOff + (uint64_t)t_done * K * sizeof(uint16_t),
                                           rem, addRes, N, K, K_stride, 16u);
                    }
                }
                return;
            }
        }
        if (lin.kind == GL_LIN_AFFINE8 && lin.groupSize == 64u && (K & 63u) == 0u) {
            if (K_stride == 0u && T == 1u && (xhOff & 7ULL) == 0ULL) {
                uint64_t w_al_off = lin.wOff & ~15ULL;
                uint32_t w_shift = (uint32_t)(lin.wOff & 15ULL);
                int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
                gl_affine_p_t p = { N, K, T, lin.groupSize, 8u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                [enc setComputePipelineState:(is_al ? ctx.pAffine8MvU4HAl : ctx.pAffine8MvU4H)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            uint64_t w_al_off = lin.wOff & ~3ULL;
            uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
            int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
            if (K_stride == 0u && T >= 2u && T <= 8u) {
                gl_affine_p_t p = { N, K, T, lin.groupSize, 8u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                [enc setComputePipelineState:(is_al ? ctx.pAffine8N16SbHAl : ctx.pAffine8N16SbH)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
            if (K_stride == 0u && T >= 9u && T <= 16u) {
                gl_affine_p_t p = { N, K, T, lin.groupSize, 8u, lin.dtype, addRes, w_shift, 0u, {0u, 0u, 0u} };
                [enc setComputePipelineState:(is_al ? ctx.pAffine8T16N16SbHAl : ctx.pAffine8T16N16SbH)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                return;
            }
            if (T > 16u) {
                gl_affine_p_t p = { N, K, T, lin.groupSize, 8u, lin.dtype, addRes, w_shift, K_stride, {0u, 0u, 0u} };
                [enc setComputePipelineState:(is_al ? ctx.pAffine8GemmSwz32HAl : ctx.pAffine8GemmSwz32H)];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
                [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
                [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (T + 31u) >> 5u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }
        uint64_t w_al_off = lin.wOff & ~3ULL;
        uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
        id<MTLComputePipelineState> pso = (T == 1u)
            ? ((lin.kind == GL_LIN_AFFINE8) ? ctx.pAffine8MvH : ctx.pAffine4MvH)
            : ((lin.kind == GL_LIN_AFFINE8) ? ctx.pAffine8MmH : ctx.pAffine4MmH);
        gl_affine_p_t p = { N, K, T, lin.groupSize, (lin.kind == GL_LIN_AFFINE8) ? 8u : 4u, lin.dtype, addRes, w_shift, K_stride, {0u, 0u, 0u} };
        [enc setComputePipelineState:pso];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
        [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
        [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
        [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
        [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 3u) >> 2u, (T == 1u) ? 1u : ((T + 7u) >> 3u), 1u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (lin.kind == GL_LIN_FQ4) {
        if (lin.groupSize >= 64u && (lin.groupSize & 63u) == 0u && (lin.K & 63u) == 0u && lin.K >= 64u) {
            uint64_t w_al_off = lin.wOff & ~3ULL;
            uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
            int is_al = (w_shift == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
            gl_fq4_p_t p = { N, lin.K, T, lin.groupSize, addRes, w_shift, {0, 0} };
            id<MTLComputePipelineState> pso;
            MTLSize grid;
            MTLSize tg = MTLSizeMake(128, 1, 1);
            if (T <= 8u) {
                if (N >= 1024u || lin.K < 256u) {
                    pso = is_al ? ctx.pFq4N16SbHAl : ctx.pFq4N16SbH;
                    grid = MTLSizeMake((N + 15u) >> 4u, 1u, 1u);
                    tg = MTLSizeMake(64, 1, 1);
                } else {
                    pso = is_al ? ctx.pFq4Ks4HAl : ctx.pFq4Ks4H;
                    grid = MTLSizeMake((N + 7u) >> 3u, 1u, 1u);
                }
            } else if (T <= 16u) {
                if (N >= 1024u || lin.K < 256u) {
                    pso = is_al ? ctx.pFq4T16N16SbHAl : ctx.pFq4T16N16SbH;
                    grid = MTLSizeMake((N + 15u) >> 4u, 1u, 1u);
                    tg = MTLSizeMake(64, 1, 1);
                } else {
                    pso = is_al ? ctx.pFq4T16Ks4HAl : ctx.pFq4T16Ks4H;
                    grid = MTLSizeMake((N + 7u) >> 3u, 1u, 1u);
                }
            } else {
                pso = ctx.pFq4GemmK64H;
                grid = MTLSizeMake((N + 63u) >> 6u, (T + 63u) >> 6u, 1u);
            }
            [enc setComputePipelineState:pso];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        } else {
            gl_fq4_p_t p = { N, lin.K, T, lin.groupSize, addRes, 0u, {0, 0} };
            [enc setComputePipelineState:(T == 1u) ? ctx.pFq4MvH : ctx.pFq4MmH];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:2];
            [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:3];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) >> 2u, (T == 1u) ? 1u : ((T + 7u) >> 3u), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    } else {
        if (lin.dtype == 0u && T <= 16u && (lin.K & 63u) == 0u && lin.K >= 256u && (lin.wOff & 3ULL) == 0ULL) {
            gl_dense_p_t p = { N, lin.K, T, lin.dtype, addRes, {0, 0, 0} };
            if (T <= 8u) {
                [enc setComputePipelineState:ctx.pDenseRegMmaKs4H];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
                [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
                [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((N + 15u) >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:ctx.pDenseRegMmaT16Ks4H];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
            [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
            [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        gl_dense_p_t p = { N, lin.K, T, lin.dtype, addRes, {0, 0, 0} };
        [enc setComputePipelineState:(T == 1) ? ctx.pDenseMvH : ctx.pDenseMmH];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:0];
        [enc setBuffer:lin.wBuf offset:(NSUInteger)lin.wOff atIndex:1];
        [enc setBuffer:xhBuf offset:(NSUInteger)xhOff atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        NSUInteger ntgx = (N + 3u) >> 2u;
        NSUInteger ntgy = (T == 1) ? 1u : ((T + 7u) >> 3u);
        [enc dispatchThreadgroups:MTLSizeMake(ntgx, ntgy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

static void gl_enc_lin_h(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, GlimmerLin *lin,
                         id<MTLBuffer> yBuf, uint64_t yOff,
                         id<MTLBuffer> xhBuf, uint64_t xhOff,
                         uint32_t T, uint32_t addRes)
{
    gl_enc_lin_h_ex(ctx, enc, lin, yBuf, yOff, xhBuf, xhOff, T, addRes, 0u, 0u);
}

static void gl_enc_qkvg_swz_one(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, GlimmerLayer *ly,
                                id<MTLBuffer> yq, id<MTLBuffer> yk, id<MTLBuffer> yv, id<MTLBuffer> yg,
                                id<MTLBuffer> xhBuf, uint32_t t_done, uint32_t M, uint32_t tile_m)
{
    GlimmerLin *wq = ly.qProj, *wk = ly.kProj, *wv = ly.vProj, *wg = ly.gateProj;
    uint32_t K = wq.K, q_dim = wq.N, kv_dim = wk.N, tot_n = (q_dim + kv_dim) * 2u;
    uint64_t wq_al = wq.wOff & ~3ULL, wk_al = wk.wOff & ~3ULL, wv_al = wv.wOff & ~3ULL, wg_al = wg.wOff & ~3ULL;
    uint32_t shq = (uint32_t)((wq.wOff & 3ULL) * 8ULL);
    uint32_t shk = (uint32_t)((wk.wOff & 3ULL) * 8ULL);
    uint32_t shv = (uint32_t)((wv.wOff & 3ULL) * 8ULL);
    uint32_t shg = (uint32_t)((wg.wOff & 3ULL) * 8ULL);
    int is_al = (shq == 0u && shk == 0u && shv == 0u && shg == 0u && wq.dtype == 0u &&
                 (wq.sOff & 1ULL) == 0ULL && (wq.bOff & 1ULL) == 0ULL &&
                 (wk.sOff & 1ULL) == 0ULL && (wk.bOff & 1ULL) == 0ULL &&
                 (wv.sOff & 1ULL) == 0ULL && (wv.bOff & 1ULL) == 0ULL &&
                 (wg.sOff & 1ULL) == 0ULL && (wg.bOff & 1ULL) == 0ULL);
    gl_qkvg_p_t p = { K, q_dim, kv_dim, M, wq.dtype, shq, shk, shv, shg, {0u, 0u, 0u} };
    id<MTLComputePipelineState> pso;
    uint32_t gy;
    if (tile_m == 64u) {
        pso = is_al ? ctx.pAffine4QkvgSwz64HAl : ctx.pAffine4QkvgSwz64H;
        gy = (M + 63u) >> 6u;
    } else if (tile_m == 32u) {
        pso = is_al ? ctx.pAffine4QkvgSwz32HAl : ctx.pAffine4QkvgSwz32H;
        gy = (M + 31u) >> 5u;
    } else {
        pso = is_al ? ctx.pAffine4QkvgSwz16HAl : ctx.pAffine4QkvgSwz16H;
        gy = (M + 15u) >> 4u;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:yq offset:(NSUInteger)((uint64_t)t_done * q_dim * sizeof(float)) atIndex:0];
    [enc setBuffer:yk offset:(NSUInteger)((uint64_t)t_done * kv_dim * sizeof(float)) atIndex:1];
    [enc setBuffer:yv offset:(NSUInteger)((uint64_t)t_done * kv_dim * sizeof(float)) atIndex:2];
    [enc setBuffer:yg offset:(NSUInteger)((uint64_t)t_done * q_dim * sizeof(float)) atIndex:3];
    [enc setBuffer:wq.wBuf offset:(NSUInteger)wq_al atIndex:4];
    [enc setBuffer:wq.sBuf offset:(NSUInteger)wq.sOff atIndex:5];
    [enc setBuffer:wq.bBuf offset:(NSUInteger)wq.bOff atIndex:6];
    [enc setBuffer:wk.wBuf offset:(NSUInteger)wk_al atIndex:7];
    [enc setBuffer:wk.sBuf offset:(NSUInteger)wk.sOff atIndex:8];
    [enc setBuffer:wk.bBuf offset:(NSUInteger)wk.bOff atIndex:9];
    [enc setBuffer:wv.wBuf offset:(NSUInteger)wv_al atIndex:10];
    [enc setBuffer:wv.sBuf offset:(NSUInteger)wv.sOff atIndex:11];
    [enc setBuffer:wv.bBuf offset:(NSUInteger)wv.bOff atIndex:12];
    [enc setBuffer:wg.wBuf offset:(NSUInteger)wg_al atIndex:13];
    [enc setBuffer:wg.sBuf offset:(NSUInteger)wg.sOff atIndex:14];
    [enc setBuffer:wg.bBuf offset:(NSUInteger)wg.bOff atIndex:15];
    [enc setBuffer:xhBuf offset:(NSUInteger)((uint64_t)t_done * K * sizeof(uint16_t)) atIndex:16];
    [enc setBytes:&p length:sizeof(p) atIndex:17];
    [enc dispatchThreadgroups:MTLSizeMake((tot_n + 63u) >> 6u, gy, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gl_enc_qkvg_h(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, GlimmerLayer *ly,
                          id<MTLBuffer> yq, id<MTLBuffer> yk, id<MTLBuffer> yv, id<MTLBuffer> yg,
                          id<MTLBuffer> xhBuf, uint32_t T)
{
    GlimmerLin *wq = ly.qProj, *wk = ly.kProj, *wv = ly.vProj, *wg = ly.gateProj;
    if (wq.kind == GL_LIN_AFFINE4 && wk.kind == GL_LIN_AFFINE4 &&
        wv.kind == GL_LIN_AFFINE4 && wg.kind == GL_LIN_AFFINE4 &&
        wq.groupSize == 64u && wk.groupSize == 64u && wv.groupSize == 64u && wg.groupSize == 64u &&
        wq.K == wk.K && wq.K == wv.K && wq.K == wg.K && (wq.K & 63u) == 0u &&
        wq.N == wg.N && wk.N == wv.N &&
        wq.dtype == wk.dtype && wq.dtype == wv.dtype && wq.dtype == wg.dtype) {
        uint32_t K = wq.K, q_dim = wq.N, kv_dim = wk.N, tot_n = (q_dim + kv_dim) * 2u;

        if (ctx->hasMetal4 && T >= (uint32_t)ctx->m4Decode &&
            (q_dim & 31u) == 0u && (kv_dim & 31u) == 0u) {
            int is_al = ((wq.wOff & 1ULL) == 0ULL && (wk.wOff & 1ULL) == 0ULL &&
                         (wv.wOff & 1ULL) == 0ULL && (wg.wOff & 1ULL) == 0ULL &&
                         wq.dtype != 2u &&
                         (wq.sOff & 1ULL) == 0ULL && (wq.bOff & 1ULL) == 0ULL &&
                         (wk.sOff & 1ULL) == 0ULL && (wk.bOff & 1ULL) == 0ULL &&
                         (wv.sOff & 1ULL) == 0ULL && (wv.bOff & 1ULL) == 0ULL &&
                         (wg.sOff & 1ULL) == 0ULL && (wg.bOff & 1ULL) == 0ULL);
            uint32_t cfg[5] = { K, q_dim, kv_dim, T, wq.dtype };
            if (ctx->m4PrefillInt8 && T >= ctx->m4PrefillInt8Min &&
                gl_enc_m4_i8_quantize(ctx, enc, xhBuf, 0, T, K)) {
                [enc setComputePipelineState:(is_al ? ctx.pM4Af4I8QkvgAl : ctx.pM4Af4I8Qkvg)];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:wq.wBuf offset:(NSUInteger)wq.wOff atIndex:1];
                [enc setBuffer:wq.sBuf offset:(NSUInteger)wq.sOff atIndex:2];
                [enc setBuffer:wq.bBuf offset:(NSUInteger)wq.bOff atIndex:3];
                [enc setBuffer:wk.wBuf offset:(NSUInteger)wk.wOff atIndex:4];
                [enc setBuffer:wk.sBuf offset:(NSUInteger)wk.sOff atIndex:5];
                [enc setBuffer:wk.bBuf offset:(NSUInteger)wk.bOff atIndex:6];
                [enc setBuffer:wv.wBuf offset:(NSUInteger)wv.wOff atIndex:7];
                [enc setBuffer:wv.sBuf offset:(NSUInteger)wv.sOff atIndex:8];
                [enc setBuffer:wv.bBuf offset:(NSUInteger)wv.bOff atIndex:9];
                [enc setBuffer:wg.wBuf offset:(NSUInteger)wg.wOff atIndex:10];
                [enc setBuffer:wg.sBuf offset:(NSUInteger)wg.sOff atIndex:11];
                [enc setBuffer:wg.bBuf offset:(NSUInteger)wg.bOff atIndex:12];
                [enc setBuffer:ctx.bM4I8Codes offset:0 atIndex:13];
                [enc setBuffer:ctx.bM4I8Scales offset:0 atIndex:14];
                [enc setBuffer:yq offset:0 atIndex:15];
                [enc setBuffer:yk offset:0 atIndex:16];
                [enc setBuffer:yv offset:0 atIndex:17];
                [enc setBuffer:yg offset:0 atIndex:18];
                [enc dispatchThreadgroups:MTLSizeMake((tot_n + 127u) >> 7u, (T + 31u) >> 5u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            [enc setComputePipelineState:(is_al ? ctx.pM4Af4QkvgAl : ctx.pM4Af4Qkvg)];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
            [enc setBuffer:wq.wBuf offset:(NSUInteger)wq.wOff atIndex:1];
            [enc setBuffer:wq.sBuf offset:(NSUInteger)wq.sOff atIndex:2];
            [enc setBuffer:wq.bBuf offset:(NSUInteger)wq.bOff atIndex:3];
            [enc setBuffer:wk.wBuf offset:(NSUInteger)wk.wOff atIndex:4];
            [enc setBuffer:wk.sBuf offset:(NSUInteger)wk.sOff atIndex:5];
            [enc setBuffer:wk.bBuf offset:(NSUInteger)wk.bOff atIndex:6];
            [enc setBuffer:wv.wBuf offset:(NSUInteger)wv.wOff atIndex:7];
            [enc setBuffer:wv.sBuf offset:(NSUInteger)wv.sOff atIndex:8];
            [enc setBuffer:wv.bBuf offset:(NSUInteger)wv.bOff atIndex:9];
            [enc setBuffer:wg.wBuf offset:(NSUInteger)wg.wOff atIndex:10];
            [enc setBuffer:wg.sBuf offset:(NSUInteger)wg.sOff atIndex:11];
            [enc setBuffer:wg.bBuf offset:(NSUInteger)wg.bOff atIndex:12];
            [enc setBuffer:xhBuf offset:0 atIndex:13];
            [enc setBuffer:yq offset:0 atIndex:14];
            [enc setBuffer:yk offset:0 atIndex:15];
            [enc setBuffer:yv offset:0 atIndex:16];
            [enc setBuffer:yg offset:0 atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake((tot_n + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        if (T == 1u && (q_dim & 1u) == 0u && (kv_dim & 1u) == 0u) {
            uint64_t wq_al = wq.wOff & ~15ULL, wk_al = wk.wOff & ~15ULL, wv_al = wv.wOff & ~15ULL, wg_al = wg.wOff & ~15ULL;
            uint32_t shq = (uint32_t)(wq.wOff & 15ULL), shk = (uint32_t)(wk.wOff & 15ULL);
            uint32_t shv = (uint32_t)(wv.wOff & 15ULL), shg = (uint32_t)(wg.wOff & 15ULL);
            int is_al = (shq == 0u && shk == 0u && shv == 0u && shg == 0u && wq.dtype == 0u &&
                         (wq.sOff & 1ULL) == 0ULL && (wq.bOff & 1ULL) == 0ULL &&
                         (wk.sOff & 1ULL) == 0ULL && (wk.bOff & 1ULL) == 0ULL &&
                         (wv.sOff & 1ULL) == 0ULL && (wv.bOff & 1ULL) == 0ULL &&
                         (wg.sOff & 1ULL) == 0ULL && (wg.bOff & 1ULL) == 0ULL);
            gl_qkvg_p_t p = { K, q_dim, kv_dim, 1u, wq.dtype, shq, shk, shv, shg, {0u, 0u, 0u} };
            [enc setComputePipelineState:(is_al ? ctx.pAffine4QkvgMvU4HAl : ctx.pAffine4QkvgMvU4H)];
            [enc setBuffer:yq offset:0 atIndex:0];
            [enc setBuffer:yk offset:0 atIndex:1];
            [enc setBuffer:yv offset:0 atIndex:2];
            [enc setBuffer:yg offset:0 atIndex:3];
            [enc setBuffer:wq.wBuf offset:(NSUInteger)wq_al atIndex:4];
            [enc setBuffer:wq.sBuf offset:(NSUInteger)wq.sOff atIndex:5];
            [enc setBuffer:wq.bBuf offset:(NSUInteger)wq.bOff atIndex:6];
            [enc setBuffer:wk.wBuf offset:(NSUInteger)wk_al atIndex:7];
            [enc setBuffer:wk.sBuf offset:(NSUInteger)wk.sOff atIndex:8];
            [enc setBuffer:wk.bBuf offset:(NSUInteger)wk.bOff atIndex:9];
            [enc setBuffer:wv.wBuf offset:(NSUInteger)wv_al atIndex:10];
            [enc setBuffer:wv.sBuf offset:(NSUInteger)wv.sOff atIndex:11];
            [enc setBuffer:wv.bBuf offset:(NSUInteger)wv.bOff atIndex:12];
            [enc setBuffer:wg.wBuf offset:(NSUInteger)wg_al atIndex:13];
            [enc setBuffer:wg.sBuf offset:(NSUInteger)wg.sOff atIndex:14];
            [enc setBuffer:wg.bBuf offset:(NSUInteger)wg.bOff atIndex:15];
            [enc setBuffer:xhBuf offset:0 atIndex:16];
            [enc setBytes:&p length:sizeof(p) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake((tot_n + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }

        if (T >= 2u && T <= 16u && (q_dim & 15u) == 0u && (kv_dim & 15u) == 0u) {
            uint64_t wq_al = wq.wOff & ~3ULL, wk_al = wk.wOff & ~3ULL, wv_al = wv.wOff & ~3ULL, wg_al = wg.wOff & ~3ULL;
            uint32_t shq = (uint32_t)((wq.wOff & 3ULL) * 8ULL);
            uint32_t shk = (uint32_t)((wk.wOff & 3ULL) * 8ULL);
            uint32_t shv = (uint32_t)((wv.wOff & 3ULL) * 8ULL);
            uint32_t shg = (uint32_t)((wg.wOff & 3ULL) * 8ULL);
            int is_al = (shq == 0u && shk == 0u && shv == 0u && shg == 0u && wq.dtype == 0u &&
                         (wq.sOff & 1ULL) == 0ULL && (wq.bOff & 1ULL) == 0ULL &&
                         (wk.sOff & 1ULL) == 0ULL && (wk.bOff & 1ULL) == 0ULL &&
                         (wv.sOff & 1ULL) == 0ULL && (wv.bOff & 1ULL) == 0ULL &&
                         (wg.sOff & 1ULL) == 0ULL && (wg.bOff & 1ULL) == 0ULL);
            gl_qkvg_p_t p = { K, q_dim, kv_dim, T, wq.dtype, shq, shk, shv, shg, {0u, 0u, 0u} };
            id<MTLComputePipelineState> pso = (T <= 8u && (K & 127u) == 0u && wq.dtype == 0u)
                ? (is_al ? ctx.pAffine4QkvgN16SbHAl : ctx.pAffine4QkvgN16SbH)
                : (is_al ? ctx.pAffine4QkvgT16N16SbHAl : ctx.pAffine4QkvgT16N16SbH);
            [enc setComputePipelineState:pso];
            [enc setBuffer:yq offset:0 atIndex:0];
            [enc setBuffer:yk offset:0 atIndex:1];
            [enc setBuffer:yv offset:0 atIndex:2];
            [enc setBuffer:yg offset:0 atIndex:3];
            [enc setBuffer:wq.wBuf offset:(NSUInteger)wq_al atIndex:4];
            [enc setBuffer:wq.sBuf offset:(NSUInteger)wq.sOff atIndex:5];
            [enc setBuffer:wq.bBuf offset:(NSUInteger)wq.bOff atIndex:6];
            [enc setBuffer:wk.wBuf offset:(NSUInteger)wk_al atIndex:7];
            [enc setBuffer:wk.sBuf offset:(NSUInteger)wk.sOff atIndex:8];
            [enc setBuffer:wk.bBuf offset:(NSUInteger)wk.bOff atIndex:9];
            [enc setBuffer:wv.wBuf offset:(NSUInteger)wv_al atIndex:10];
            [enc setBuffer:wv.sBuf offset:(NSUInteger)wv.sOff atIndex:11];
            [enc setBuffer:wv.bBuf offset:(NSUInteger)wv.bOff atIndex:12];
            [enc setBuffer:wg.wBuf offset:(NSUInteger)wg_al atIndex:13];
            [enc setBuffer:wg.sBuf offset:(NSUInteger)wg.sOff atIndex:14];
            [enc setBuffer:wg.bBuf offset:(NSUInteger)wg.bOff atIndex:15];
            [enc setBuffer:xhBuf offset:0 atIndex:16];
            [enc setBytes:&p length:sizeof(p) atIndex:17];
            [enc dispatchThreadgroups:MTLSizeMake((tot_n + 15u) >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            return;
        }

        if (T > 16u && (q_dim & 63u) == 0u && (kv_dim & 63u) == 0u) {
            uint32_t t_done = 0u, rem = T;
            if (rem >= 64u) {
                uint32_t tail = rem & 63u;
                uint32_t t64 = (tail == 0u || tail > 48u) ? rem : (rem & ~63u);
                gl_enc_qkvg_swz_one(ctx, enc, ly, yq, yk, yv, yg, xhBuf, t_done, t64, 64u);
                t_done += t64;
                rem -= t64;
            } else if (rem > 48u) {
                gl_enc_qkvg_swz_one(ctx, enc, ly, yq, yk, yv, yg, xhBuf, 0u, rem, 64u);
                return;
            }
            if (rem > 16u) {
                uint32_t t32 = (rem >= 32u) ? 32u : rem;
                gl_enc_qkvg_swz_one(ctx, enc, ly, yq, yk, yv, yg, xhBuf, t_done, t32, 32u);
                t_done += t32;
                rem -= t32;
            }
            if (rem > 0u) {
                gl_enc_qkvg_swz_one(ctx, enc, ly, yq, yk, yv, yg, xhBuf, t_done, rem, 16u);
            }
            return;
        }
    }
    gl_enc_lin_h(ctx, enc, wq, yq, 0, xhBuf, 0, T, 0u);
    gl_enc_lin_h(ctx, enc, wg, yg, 0, xhBuf, 0, T, 0u);
    gl_enc_lin_h(ctx, enc, wk, yk, 0, xhBuf, 0, T, 0u);
    gl_enc_lin_h(ctx, enc, wv, yv, 0, xhBuf, 0, T, 0u);
}

static void gl_enc_swiglu_swz_one(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                  GlimmerLin *wGate, GlimmerLin *wUp,
                                  id<MTLBuffer> outHBuf, id<MTLBuffer> xhBuf,
                                  uint32_t t_done, uint32_t M, uint32_t tile_m)
{
    uint64_t wg_al = wGate.wOff & ~3ULL, wu_al = wUp.wOff & ~3ULL;
    uint32_t shg = (uint32_t)((wGate.wOff & 3ULL) * 8ULL);
    uint32_t shu = (uint32_t)((wUp.wOff & 3ULL) * 8ULL);
    int is_al = (shg == 0u && shu == 0u && wGate.dtype == 0u &&
                 (wGate.sOff & 1ULL) == 0ULL && (wGate.bOff & 1ULL) == 0ULL &&
                 (wUp.sOff & 1ULL) == 0ULL && (wUp.bOff & 1ULL) == 0ULL);
    gl_fused_swiglu_p_t p = { wGate.N, wGate.K, M, 64u, wGate.dtype, shg, shu, 0u };
    id<MTLComputePipelineState> pso;
    uint32_t gy;
    if (tile_m == 64u) {
        pso = is_al ? ctx.pAffine4SwiGluSwz64HAl : ctx.pAffine4SwiGluSwz64H;
        gy = (M + 63u) >> 6u;
    } else if (tile_m == 32u) {
        pso = is_al ? ctx.pAffine4SwiGluSwz32HAl : ctx.pAffine4SwiGluSwz32H;
        gy = (M + 31u) >> 5u;
    } else {
        pso = is_al ? ctx.pAffine4SwiGluSwz16HAl : ctx.pAffine4SwiGluSwz16H;
        gy = (M + 15u) >> 4u;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:outHBuf offset:(NSUInteger)((uint64_t)t_done * wGate.N * sizeof(uint16_t)) atIndex:0];
    [enc setBuffer:wGate.wBuf offset:(NSUInteger)wg_al atIndex:1];
    [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
    [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
    [enc setBuffer:wUp.wBuf offset:(NSUInteger)wu_al atIndex:4];
    [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
    [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
    [enc setBuffer:xhBuf offset:(NSUInteger)((uint64_t)t_done * wGate.K * sizeof(uint16_t)) atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake((wGate.N + 31u) >> 5u, gy, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gl_enc_swiglu_fused_h(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                  GlimmerLin *wGate, GlimmerLin *wUp,
                                  id<MTLBuffer> outHBuf, id<MTLBuffer> tmpG, id<MTLBuffer> tmpU,
                                  id<MTLBuffer> xhBuf, uint32_t T)
{
    if (wGate.N == wUp.N && wGate.K == wUp.K && wGate.kind == wUp.kind &&
        wGate.groupSize == wUp.groupSize && wGate.dtype == wUp.dtype) {
        if (ctx->hasMetal4 && T >= (uint32_t)ctx->m4Decode) {
            if (wGate.kind == GL_LIN_AFFINE4 && wGate.groupSize == 64u && (wGate.K & 63u) == 0u && wGate.K >= 64u) {
                int is_al = ((wGate.wOff & 1ULL) == 0ULL && (wUp.wOff & 1ULL) == 0ULL &&
                             wGate.dtype != 2u &&
                             (wGate.sOff & 1ULL) == 0ULL && (wGate.bOff & 1ULL) == 0ULL &&
                             (wUp.sOff & 1ULL) == 0ULL && (wUp.bOff & 1ULL) == 0ULL);
                uint32_t cfg[4] = { wGate.K, wGate.N, T, wGate.dtype };
                if (ctx->m4PrefillInt8 && T >= ctx->m4PrefillInt8Min &&
                    gl_enc_m4_i8_quantize(ctx, enc, xhBuf, 0, T, wGate.K)) {
                    [enc setComputePipelineState:(is_al ? ctx.pM4Af4I8SwiGluAl : ctx.pM4Af4I8SwiGlu)];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                    [enc setBuffer:wGate.wBuf offset:(NSUInteger)wGate.wOff atIndex:1];
                    [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
                    [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
                    [enc setBuffer:wUp.wBuf offset:(NSUInteger)wUp.wOff atIndex:4];
                    [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
                    [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
                    [enc setBuffer:ctx.bM4I8Codes offset:0 atIndex:7];
                    [enc setBuffer:ctx.bM4I8Scales offset:0 atIndex:8];
                    [enc setBuffer:outHBuf offset:0 atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake((wGate.N + 127u) >> 7u, (T + 31u) >> 5u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    return;
                }
                [enc setComputePipelineState:(is_al ? ctx.pM4Af4SwiGluAl : ctx.pM4Af4SwiGlu)];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:wGate.wBuf offset:(NSUInteger)wGate.wOff atIndex:1];
                [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
                [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
                [enc setBuffer:wUp.wBuf offset:(NSUInteger)wUp.wOff atIndex:4];
                [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
                [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
                [enc setBuffer:xhBuf offset:0 atIndex:7];
                [enc setBuffer:outHBuf offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((wGate.N + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (wGate.kind == GL_LIN_FQ4 && wGate.groupSize >= 64u && (wGate.groupSize & 63u) == 0u &&
                (wGate.K & 63u) == 0u && wGate.K >= 64u) {
                int is_al = ((wGate.wOff & 1ULL) == 0ULL && (wUp.wOff & 1ULL) == 0ULL &&
                             (wGate.sOff & 1ULL) == 0ULL && (wGate.bOff & 1ULL) == 0ULL &&
                             (wUp.sOff & 1ULL) == 0ULL && (wUp.bOff & 1ULL) == 0ULL);
                uint32_t cfg[4] = { wGate.K, wGate.N, T, wGate.groupSize };
                [enc setComputePipelineState:(is_al ? ctx.pM4Fq4SwiGluAl : ctx.pM4Fq4SwiGlu)];
                [enc setBytes:cfg length:sizeof(cfg) atIndex:0];
                [enc setBuffer:wGate.wBuf offset:(NSUInteger)wGate.wOff atIndex:1];
                [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
                [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
                [enc setBuffer:wUp.wBuf offset:(NSUInteger)wUp.wOff atIndex:4];
                [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
                [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
                [enc setBuffer:xhBuf offset:0 atIndex:7];
                [enc setBuffer:outHBuf offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((wGate.N + 31u) >> 5u, (T + 15u) >> 4u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
        }

        if (wGate.kind == GL_LIN_AFFINE4 && wGate.groupSize == 64u && (wGate.K & 63u) == 0u) {
            if (T == 1u) {
                uint64_t wg_al = wGate.wOff & ~15ULL, wu_al = wUp.wOff & ~15ULL;
                uint32_t shg = (uint32_t)(wGate.wOff & 15ULL), shu = (uint32_t)(wUp.wOff & 15ULL);
                int is_al = (shg == 0u && shu == 0u && wGate.dtype == 0u &&
                             (wGate.sOff & 1ULL) == 0ULL && (wGate.bOff & 1ULL) == 0ULL &&
                             (wUp.sOff & 1ULL) == 0ULL && (wUp.bOff & 1ULL) == 0ULL);
                gl_fused_swiglu_p_t p = { wGate.N, wGate.K, 1u, 64u, wGate.dtype, shg, shu, 0u };
                [enc setComputePipelineState:(is_al ? ctx.pAffine4MvU4SwiGluHAl : ctx.pAffine4MvU4SwiGluH)];
                [enc setBuffer:outHBuf offset:0 atIndex:0];
                [enc setBuffer:wGate.wBuf offset:(NSUInteger)wg_al atIndex:1];
                [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
                [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
                [enc setBuffer:wUp.wBuf offset:(NSUInteger)wu_al atIndex:4];
                [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
                [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
                [enc setBuffer:xhBuf offset:0 atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake((wGate.N + 7u) >> 3u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                return;
            }
            if (T <= 16u) {
                uint64_t wg_al = wGate.wOff & ~3ULL, wu_al = wUp.wOff & ~3ULL;
                uint32_t shg = (uint32_t)((wGate.wOff & 3ULL) * 8ULL);
                uint32_t shu = (uint32_t)((wUp.wOff & 3ULL) * 8ULL);
                int is_al = (shg == 0u && shu == 0u && wGate.dtype == 0u &&
                             (wGate.sOff & 1ULL) == 0ULL && (wGate.bOff & 1ULL) == 0ULL &&
                             (wUp.sOff & 1ULL) == 0ULL && (wUp.bOff & 1ULL) == 0ULL);
                gl_fused_swiglu_p_t p = { wGate.N, wGate.K, T, 64u, wGate.dtype, shg, shu, 0u };
                id<MTLComputePipelineState> pso;
                MTLSize grid;
                MTLSize tg;
                if (T <= 8u && (wGate.K & 127u) == 0u && wGate.dtype == 0u) {
                    if (wGate.N >= 1024u || wGate.K < 256u) {
                        pso = is_al ? ctx.pAffine4N16SbSwiGluHAl : ctx.pAffine4N16SbSwiGluH;
                        grid = MTLSizeMake((wGate.N + 15u) >> 4u, 1u, 1u);
                        tg = MTLSizeMake(64, 1, 1);
                    } else {
                        pso = is_al ? ctx.pAffine4Ks4SwiGluHAl : ctx.pAffine4Ks4SwiGluH;
                        grid = MTLSizeMake((wGate.N + 7u) >> 3u, 1u, 1u);
                        tg = MTLSizeMake(128, 1, 1);
                    }
                } else if (T >= 9u && wGate.N < 1024u && (wGate.K & 127u) == 0u && wGate.K >= 256u && wGate.dtype == 0u) {
                    pso = is_al ? ctx.pAffine4T16Ks4SwiGluHAl : ctx.pAffine4T16Ks4SwiGluH;
                    grid = MTLSizeMake((wGate.N + 7u) >> 3u, 1u, 1u);
                    tg = MTLSizeMake(128, 1, 1);
                } else {
                    pso = is_al ? ctx.pAffine4T16N16SbSwiGluHAl : ctx.pAffine4T16N16SbSwiGluH;
                    grid = MTLSizeMake((wGate.N + 15u) >> 4u, 1u, 1u);
                    tg = MTLSizeMake(64, 1, 1);
                }
                [enc setComputePipelineState:pso];
                [enc setBuffer:outHBuf offset:0 atIndex:0];
                [enc setBuffer:wGate.wBuf offset:(NSUInteger)wg_al atIndex:1];
                [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
                [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
                [enc setBuffer:wUp.wBuf offset:(NSUInteger)wu_al atIndex:4];
                [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
                [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
                [enc setBuffer:xhBuf offset:0 atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:8];
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                return;
            }
            uint32_t t_done = 0u, rem = T;
            if (rem >= 64u) {
                uint32_t tail = rem & 63u;
                uint32_t t64 = (tail == 0u || tail > 48u) ? rem : (rem & ~63u);
                gl_enc_swiglu_swz_one(ctx, enc, wGate, wUp, outHBuf, xhBuf, t_done, t64, 64u);
                t_done += t64;
                rem -= t64;
            } else if (rem > 48u) {
                gl_enc_swiglu_swz_one(ctx, enc, wGate, wUp, outHBuf, xhBuf, 0u, rem, 64u);
                return;
            }
            if (rem > 16u) {
                uint32_t t32 = (rem >= 32u) ? 32u : rem;
                gl_enc_swiglu_swz_one(ctx, enc, wGate, wUp, outHBuf, xhBuf, t_done, t32, 32u);
                t_done += t32;
                rem -= t32;
            }
            if (rem > 0u) {
                gl_enc_swiglu_swz_one(ctx, enc, wGate, wUp, outHBuf, xhBuf, t_done, rem, 16u);
            }
            return;
        }

        if (wGate.kind == GL_LIN_FQ4 && wGate.groupSize >= 64u && (wGate.groupSize & 63u) == 0u &&
            (wGate.K & 63u) == 0u && wGate.K >= 64u && T <= 16u) {
            uint64_t wg_al = wGate.wOff & ~3ULL, wu_al = wUp.wOff & ~3ULL;
            uint32_t shg = (uint32_t)((wGate.wOff & 3ULL) * 8ULL);
            uint32_t shu = (uint32_t)((wUp.wOff & 3ULL) * 8ULL);
            int is_al = (shg == 0u && shu == 0u &&
                         (wGate.sOff & 1ULL) == 0ULL && (wGate.bOff & 1ULL) == 0ULL &&
                         (wUp.sOff & 1ULL) == 0ULL && (wUp.bOff & 1ULL) == 0ULL);
            gl_fused_swiglu_p_t p = { wGate.N, wGate.K, T, wGate.groupSize, 1u, shg, shu, 0u };
            id<MTLComputePipelineState> pso;
            MTLSize grid;
            MTLSize tg;
            if (T <= 8u) {
                if (wGate.N >= 1024u || wGate.K < 256u) {
                    pso = is_al ? ctx.pFq4N16SbSwiGluHAl : ctx.pFq4N16SbSwiGluH;
                    grid = MTLSizeMake((wGate.N + 15u) >> 4u, 1u, 1u);
                    tg = MTLSizeMake(64, 1, 1);
                } else {
                    pso = is_al ? ctx.pFq4Ks4SwiGluHAl : ctx.pFq4Ks4SwiGluH;
                    grid = MTLSizeMake((wGate.N + 7u) >> 3u, 1u, 1u);
                    tg = MTLSizeMake(128, 1, 1);
                }
            } else {
                pso = is_al ? ctx.pFq4T16N16SbSwiGluHAl : ctx.pFq4T16N16SbSwiGluH;
                grid = MTLSizeMake((wGate.N + 15u) >> 4u, 1u, 1u);
                tg = MTLSizeMake(64, 1, 1);
            }
            [enc setComputePipelineState:pso];
            [enc setBuffer:outHBuf offset:0 atIndex:0];
            [enc setBuffer:wGate.wBuf offset:(NSUInteger)wg_al atIndex:1];
            [enc setBuffer:wGate.sBuf offset:(NSUInteger)wGate.sOff atIndex:2];
            [enc setBuffer:wGate.bBuf offset:(NSUInteger)wGate.bOff atIndex:3];
            [enc setBuffer:wUp.wBuf offset:(NSUInteger)wu_al atIndex:4];
            [enc setBuffer:wUp.sBuf offset:(NSUInteger)wUp.sOff atIndex:5];
            [enc setBuffer:wUp.bBuf offset:(NSUInteger)wUp.bOff atIndex:6];
            [enc setBuffer:xhBuf offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:8];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            return;
        }
    }
    gl_enc_lin_h(ctx, enc, wGate, tmpG, 0, xhBuf, 0, T, 0u);
    gl_enc_lin_h(ctx, enc, wUp, tmpU, 0, xhBuf, 0, T, 0u);
    gl_enc_barrier(enc);
    uint32_t n_ff = T * wGate.N;
    [enc setComputePipelineState:ctx.pSwiGluH];
    [enc setBuffer:outHBuf offset:0 atIndex:0];
    [enc setBuffer:tmpG offset:0 atIndex:1];
    [enc setBuffer:tmpU offset:0 atIndex:2];
    [enc setBytes:&n_ff length:sizeof(n_ff) atIndex:3];
    [enc dispatchThreads:MTLSizeMake(n_ff, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

static void gl_enc_rmsnorm_h(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> outHBuf, uint64_t outHOff,
                             id<MTLBuffer> xBuf, uint64_t xOff,
                             GlimmerBufRef *wRef, uint32_t T, uint32_t hidden,
                             uint32_t mode, float eps)
{
    gl_norm_p_t p = { T, hidden, mode, wRef ? wRef.dtype : 0u, 0u, eps, {0, 0} };
    [enc setComputePipelineState:ctx.pRmsNormH];
    [enc setBuffer:outHBuf offset:(NSUInteger)outHOff atIndex:0];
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
    gl_embed_p_t p = { T, emb.N, emb.K, emb.groupSize ? emb.groupSize : 64u, bits, emb.dtype, 0u, 0u };
    [enc setComputePipelineState:ctx.pEmbed];
    [enc setBuffer:outBuf offset:0 atIndex:0];
    [enc setBuffer:tokBuf offset:0 atIndex:1];
    [enc setBuffer:emb.wBuf offset:(NSUInteger)emb.wOff atIndex:2];
    [enc setBuffer:(emb.sBuf ? emb.sBuf : emb.wBuf) offset:(NSUInteger)(emb.sBuf ? emb.sOff : 0) atIndex:3];
    [enc setBuffer:(emb.bBuf ? emb.bBuf : emb.wBuf) offset:(NSUInteger)(emb.bBuf ? emb.bOff : 0) atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreads:MTLSizeMake(emb.K, T, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gl_residency_init(GlimmerCtx *ctx)
{
    if (@available(macOS 15.0, *)) {
        if (ctx.residencySet) return;
        const char *res_env = getenv("MLXASM_RESIDENCY");
        if (res_env && atoi(res_env) == 0) return;
        int force_res = (res_env && atoi(res_env) > 0);
        uint64_t total_bytes = 0ULL;
        for (id b in ctx.targetShardBufs) if (b != [NSNull null]) total_bytes += (uint64_t)((id<MTLBuffer>)b).length;
        for (id b in ctx.draftShardBufs) if (b != [NSNull null]) total_bytes += (uint64_t)((id<MTLBuffer>)b).length;
        for (id<MTLBuffer> b in ctx.ownedBufs) total_bytes += (uint64_t)b.length;
        for (GlimmerLayer *ly in ctx.layers) if (ly.kvCache) total_bytes += (uint64_t)ly.kvCache.length;
        if (ctx.draftKv) total_bytes += (uint64_t)ctx.draftKv.length;
        uint64_t rec_ws = (uint64_t)[ctx.dev recommendedMaxWorkingSetSize];
        if (!force_res && rec_ws > 0ULL && total_bytes > (rec_ws * 3ULL) / 4ULL) return;

        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = 256;
        NSError *rerr = nil;
        id<MTLResidencySet> rset = [ctx.dev newResidencySetWithDescriptor:desc error:&rerr];
        if (!rset) return;
        for (id b in ctx.targetShardBufs) if (b != [NSNull null]) [rset addAllocation:(id<MTLBuffer>)b];
        for (id b in ctx.draftShardBufs) if (b != [NSNull null]) [rset addAllocation:(id<MTLBuffer>)b];
        for (id<MTLBuffer> b in ctx.ownedBufs) [rset addAllocation:b];
        for (GlimmerLayer *ly in ctx.layers) if (ly.kvCache) [rset addAllocation:ly.kvCache];
        if (ctx.draftKv) [rset addAllocation:ctx.draftKv];
        if (ctx.bToks) [rset addAllocation:ctx.bToks];
        if (ctx.bX) [rset addAllocation:ctx.bX];
        if (ctx.bSub) [rset addAllocation:ctx.bSub];
        if (ctx.bQ) [rset addAllocation:ctx.bQ];
        if (ctx.bK) [rset addAllocation:ctx.bK];
        if (ctx.bV) [rset addAllocation:ctx.bV];
        if (ctx.bGate) [rset addAllocation:ctx.bGate];
        if (ctx.bFfGate) [rset addAllocation:ctx.bFfGate];
        if (ctx.bFfUp) [rset addAllocation:ctx.bFfUp];
        if (ctx.bLogits) [rset addAllocation:ctx.bLogits];
        if (ctx.bArgmax) [rset addAllocation:ctx.bArgmax];
        if (ctx.bArgmaxPartV) [rset addAllocation:ctx.bArgmaxPartV];
        if (ctx.bArgmaxPartI) [rset addAllocation:ctx.bArgmaxPartI];
        if (ctx.bAttnPart) [rset addAllocation:ctx.bAttnPart];
        if (ctx.bNormH) [rset addAllocation:ctx.bNormH];
        if (ctx.bAttnH) [rset addAllocation:ctx.bAttnH];
        if (ctx.bFfGateH) [rset addAllocation:ctx.bFfGateH];
        if (ctx.bCapturedHH) [rset addAllocation:ctx.bCapturedHH];
        if (ctx.bM4I8Codes) [rset addAllocation:ctx.bM4I8Codes];
        if (ctx.bM4I8Scales) [rset addAllocation:ctx.bM4I8Scales];
        if (ctx.bDraftToks) [rset addAllocation:ctx.bDraftToks];
        if (ctx.bDraftX) [rset addAllocation:ctx.bDraftX];
        if (ctx.bDraftDyn) [rset addAllocation:ctx.bDraftDyn];
        if (ctx.bDraftQ) [rset addAllocation:ctx.bDraftQ];
        if (ctx.bDraftK) [rset addAllocation:ctx.bDraftK];
        if (ctx.bDraftV) [rset addAllocation:ctx.bDraftV];
        if (ctx.bDraftProj) [rset addAllocation:ctx.bDraftProj];
        if (ctx.bDraftFfGate) [rset addAllocation:ctx.bDraftFfGate];
        if (ctx.bDraftFfUp) [rset addAllocation:ctx.bDraftFfUp];
        if (ctx.bDraftLogits) [rset addAllocation:ctx.bDraftLogits];
        if (ctx.bDraftSelH) [rset addAllocation:ctx.bDraftSelH];
        if (ctx.bDraftCandIds) [rset addAllocation:ctx.bDraftCandIds];
        if (ctx.bDraftCandVals) [rset addAllocation:ctx.bDraftCandVals];
        if (ctx.bDraftTopkPartI) [rset addAllocation:ctx.bDraftTopkPartI];
        if (ctx.bDraftTopkPartV) [rset addAllocation:ctx.bDraftTopkPartV];
        if (ctx.bDraftOutIds) [rset addAllocation:ctx.bDraftOutIds];
        if (ctx.bDraftConf) [rset addAllocation:ctx.bDraftConf];
        if (ctx.bDraftNormH) [rset addAllocation:ctx.bDraftNormH];
        if (ctx.bDraftConvH) [rset addAllocation:ctx.bDraftConvH];
        if (ctx.bDraftAttnH) [rset addAllocation:ctx.bDraftAttnH];
        if (ctx.bDraftFfGateH) [rset addAllocation:ctx.bDraftFfGateH];
        [rset commit];
        [rset requestResidency];
        [ctx.queue addResidencySet:rset];
        ctx.residencySet = rset;
    }
}

static void gl_residency_remove_scratch(GlimmerCtx *ctx)
{
    if (@available(macOS 15.0, *)) {
        if (!ctx.residencySet) return;
        id<MTLResidencySet> rset = (id<MTLResidencySet>)ctx.residencySet;
        if (ctx.bToks) [rset removeAllocation:ctx.bToks];
        if (ctx.bX) [rset removeAllocation:ctx.bX];
        if (ctx.bSub) [rset removeAllocation:ctx.bSub];
        if (ctx.bQ) [rset removeAllocation:ctx.bQ];
        if (ctx.bK) [rset removeAllocation:ctx.bK];
        if (ctx.bV) [rset removeAllocation:ctx.bV];
        if (ctx.bGate) [rset removeAllocation:ctx.bGate];
        if (ctx.bFfGate) [rset removeAllocation:ctx.bFfGate];
        if (ctx.bFfUp) [rset removeAllocation:ctx.bFfUp];
        if (ctx.bLogits) [rset removeAllocation:ctx.bLogits];
        if (ctx.bArgmax) [rset removeAllocation:ctx.bArgmax];
        if (ctx.bArgmaxPartV) [rset removeAllocation:ctx.bArgmaxPartV];
        if (ctx.bArgmaxPartI) [rset removeAllocation:ctx.bArgmaxPartI];
        if (ctx.bAttnPart) [rset removeAllocation:ctx.bAttnPart];
        if (ctx.bNormH) [rset removeAllocation:ctx.bNormH];
        if (ctx.bAttnH) [rset removeAllocation:ctx.bAttnH];
        if (ctx.bFfGateH) [rset removeAllocation:ctx.bFfGateH];
        if (ctx.bCapturedHH) [rset removeAllocation:ctx.bCapturedHH];
        if (ctx.bM4I8Codes) [rset removeAllocation:ctx.bM4I8Codes];
        if (ctx.bM4I8Scales) [rset removeAllocation:ctx.bM4I8Scales];
        [rset commit];
    }
}

static void gl_residency_update_scratch(GlimmerCtx *ctx)
{
    if (@available(macOS 15.0, *)) {
        if (!ctx.residencySet) return;
        id<MTLResidencySet> rset = (id<MTLResidencySet>)ctx.residencySet;
        if (ctx.bToks) [rset addAllocation:ctx.bToks];
        if (ctx.bX) [rset addAllocation:ctx.bX];
        if (ctx.bSub) [rset addAllocation:ctx.bSub];
        if (ctx.bQ) [rset addAllocation:ctx.bQ];
        if (ctx.bK) [rset addAllocation:ctx.bK];
        if (ctx.bV) [rset addAllocation:ctx.bV];
        if (ctx.bGate) [rset addAllocation:ctx.bGate];
        if (ctx.bFfGate) [rset addAllocation:ctx.bFfGate];
        if (ctx.bFfUp) [rset addAllocation:ctx.bFfUp];
        if (ctx.bLogits) [rset addAllocation:ctx.bLogits];
        if (ctx.bArgmax) [rset addAllocation:ctx.bArgmax];
        if (ctx.bArgmaxPartV) [rset addAllocation:ctx.bArgmaxPartV];
        if (ctx.bArgmaxPartI) [rset addAllocation:ctx.bArgmaxPartI];
        if (ctx.bAttnPart) [rset addAllocation:ctx.bAttnPart];
        if (ctx.bNormH) [rset addAllocation:ctx.bNormH];
        if (ctx.bAttnH) [rset addAllocation:ctx.bAttnH];
        if (ctx.bFfGateH) [rset addAllocation:ctx.bFfGateH];
        if (ctx.bCapturedHH) [rset addAllocation:ctx.bCapturedHH];
        if (ctx.bM4I8Codes) [rset addAllocation:ctx.bM4I8Codes];
        if (ctx.bM4I8Scales) [rset addAllocation:ctx.bM4I8Scales];
        [rset commit];
    }
}

static void gl_enc_barrier(id<MTLComputeCommandEncoder> enc)
{
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void gl_enc_argmax(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> outIds, id<MTLBuffer> logits,
                          uint32_t rows, uint32_t vocab)
{
    uint32_t n_blk = (vocab + 1023u) >> 10u;
    if (n_blk >= 2u && n_blk <= 256u && ctx.bArgmaxPartV && ctx.bArgmaxPartI) {
        gl_argmax_s_p_t ap = { vocab, n_blk, {0, 0} };
        [enc setComputePipelineState:ctx.pArgmax1];
        [enc setBuffer:ctx.bArgmaxPartV offset:0 atIndex:0];
        [enc setBuffer:ctx.bArgmaxPartI offset:0 atIndex:1];
        [enc setBuffer:logits offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_blk, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gl_enc_barrier(enc);
        [enc setComputePipelineState:ctx.pArgmax2];
        [enc setBuffer:outIds offset:0 atIndex:0];
        [enc setBuffer:ctx.bArgmaxPartV offset:0 atIndex:1];
        [enc setBuffer:ctx.bArgmaxPartI offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        gl_topk_p_t akp = { rows, vocab, {0, 0} };
        [enc setComputePipelineState:ctx.pArgmax];
        [enc setBuffer:outIds offset:0 atIndex:0];
        [enc setBuffer:logits offset:0 atIndex:1];
        [enc setBytes:&akp length:sizeof(akp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

static void gl_enc_norm_add_norm_h(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                   id<MTLBuffer> xRes, id<MTLBuffer> ySub, id<MTLBuffer> normOutH,
                                   GlimmerBufRef *w1, uint32_t mode1, float eps1,
                                   GlimmerBufRef *w2, uint32_t mode2, float eps2,
                                   uint32_t hasNorm2, int32_t captureSlot,
                                   uint32_t T, uint32_t hidden,
                                   id<MTLBuffer> aneYBuf)
{
    uint32_t ntap = ctx->hasDraft ? ctx->ddesc.n_target_layers : 0u;
    gl_nan_p_t np = {
        T, hidden,
        mode1, w1 ? w1.dtype : 0u,
        mode2, w2 ? w2.dtype : 0u,
        hasNorm2, captureSlot,
        ntap, eps1, eps2, (aneYBuf != nil) ? 1u : 0u
    };
    id<MTLBuffer> capBuf = (captureSlot >= 0 && ctx.bCapturedHH) ? ctx.bCapturedHH : xRes;
    [enc setComputePipelineState:ctx.pNormAddNormH];
    [enc setBuffer:xRes offset:0 atIndex:0];
    [enc setBuffer:ySub offset:0 atIndex:1];
    [enc setBuffer:(normOutH ? normOutH : xRes) offset:0 atIndex:2];
    [enc setBuffer:(w1 ? w1.buf : xRes) offset:(NSUInteger)(w1 ? w1.off : 0) atIndex:3];
    [enc setBuffer:(w2 ? w2.buf : xRes) offset:(NSUInteger)(w2 ? w2.off : 0) atIndex:4];
    [enc setBuffer:capBuf offset:0 atIndex:5];
    [enc setBytes:&np length:sizeof(np) atIndex:6];
    [enc setBuffer:(aneYBuf ? aneYBuf : ySub) offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void gl_enc_af4_to_i8(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                             GlimmerLin *lin, id<MTLBuffer> i8Buf, id<MTLBuffer> scBuf,
                             uint32_t row_off, uint32_t col_off,
                             uint32_t N_slice, uint32_t K_slice)
{
    uint64_t w_al_off = lin.wOff & ~3ULL;
    uint32_t w_shift = (uint32_t)((lin.wOff & 3ULL) * 8ULL);
    int is_al = (w_shift == 0u && lin.dtype == 0u && (lin.sOff & 1ULL) == 0ULL && (lin.bOff & 1ULL) == 0ULL);
    gl_af4_i8_p_t p = { N_slice, K_slice, lin.K, row_off, col_off, lin.dtype, w_shift, 0u };
    [enc setComputePipelineState:(is_al ? ctx.pAf4ToI8Al : ctx.pAf4ToI8)];
    [enc setBuffer:i8Buf offset:0 atIndex:0];
    [enc setBuffer:scBuf offset:0 atIndex:1];
    [enc setBuffer:lin.wBuf offset:(NSUInteger)w_al_off atIndex:2];
    [enc setBuffer:lin.sBuf offset:(NSUInteger)lin.sOff atIndex:3];
    [enc setBuffer:lin.bBuf offset:(NSUInteger)lin.bOff atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((N_slice + 31u) >> 5, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gl_enc_prep_ane_layer(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                  GlimmerLayer *ly, uint32_t slot)
{
    GlimmerAneCtx *ac = ctx.ane;
    for (uint32_t t = 0u; t < ac->n_tiles; t++) {
        uint32_t off_ff = ac->FF_gpu + t * ac->FF_tile;
        gl_enc_af4_to_i8(ctx, enc, ly.mlpGate,
                         [ac wgBufForSlot:slot tile:t], [ac sgBufForSlot:slot tile:t],
                         off_ff, 0u, ac->FF_tile, ac->H);
        gl_enc_af4_to_i8(ctx, enc, ly.mlpUp,
                         [ac wuBufForSlot:slot tile:t], [ac suBufForSlot:slot tile:t],
                         off_ff, 0u, ac->FF_tile, ac->H);
        gl_enc_af4_to_i8(ctx, enc, ly.mlpDown,
                         [ac wdBufForSlot:slot tile:t], [ac sdBufForSlot:slot tile:t],
                         0u, off_ff, ac->H, ac->FF_tile);
    }
}

static int gl_ensure_scratch(GlimmerCtx *ctx, uint32_t needT)
{
    if (needT <= ctx.scratchCapT) return 0;
    uint32_t cap = ctx.scratchCapT ? ctx.scratchCapT : 16u;
    while (cap < needT) cap *= 2u;
    MTLResourceOptions opts = MTLResourceStorageModeShared;

    gl_residency_remove_scratch(ctx);

    uint32_t H = ctx->desc.hidden_size;
    uint32_t Qw = ctx->desc.n_heads * ctx->desc.head_dim;
    uint32_t KVw = ctx->desc.n_kv_heads * ctx->desc.head_dim;
    uint32_t FF = ctx->desc.intermediate_size;
    uint32_t V = ctx->desc.vocab_size;

    ctx.bToks    = [ctx.dev newBufferWithLength:(size_t)cap * sizeof(int32_t) options:opts];
    ctx.bX       = [ctx.dev newBufferWithLength:(size_t)cap * H * sizeof(float) options:opts];
    ctx.bNormH   = [ctx.dev newBufferWithLength:(size_t)cap * H * sizeof(uint16_t) options:opts];
    ctx.bSub     = [ctx.dev newBufferWithLength:(size_t)cap * H * sizeof(float) options:opts];
    ctx.bQ       = [ctx.dev newBufferWithLength:(size_t)cap * Qw * sizeof(float) options:opts];
    ctx.bK       = [ctx.dev newBufferWithLength:(size_t)cap * KVw * sizeof(float) options:opts];
    ctx.bV       = [ctx.dev newBufferWithLength:(size_t)cap * KVw * sizeof(float) options:opts];
    ctx.bGate    = [ctx.dev newBufferWithLength:(size_t)cap * Qw * sizeof(float) options:opts];
    ctx.bAttnH   = [ctx.dev newBufferWithLength:(size_t)cap * Qw * sizeof(uint16_t) options:opts];
    ctx.bFfGate  = [ctx.dev newBufferWithLength:(size_t)cap * FF * sizeof(float) options:opts];
    ctx.bFfUp    = [ctx.dev newBufferWithLength:(size_t)cap * FF * sizeof(float) options:opts];
    ctx.bFfGateH = [ctx.dev newBufferWithLength:(size_t)cap * FF * sizeof(uint16_t) options:opts];
    uint32_t logit_rows = cap < 32u ? cap : 32u;
    ctx.bLogits = [ctx.dev newBufferWithLength:(size_t)logit_rows * V * sizeof(float) options:opts];
    ctx.bArgmax = [ctx.dev newBufferWithLength:(size_t)logit_rows * sizeof(int32_t) options:opts];
    ctx.bArgmaxPartV = [ctx.dev newBufferWithLength:(size_t)logit_rows * 256u * sizeof(float) options:opts];
    ctx.bArgmaxPartI = [ctx.dev newBufferWithLength:(size_t)logit_rows * 256u * sizeof(int32_t) options:opts];
    uint32_t max_hd = ctx->desc.head_dim;
    uint32_t max_nh = ctx->desc.n_heads;
    if (ctx->hasDraft) {
        if (ctx->ddesc.head_dim > max_hd) max_hd = ctx->ddesc.head_dim;
        if (ctx->ddesc.n_heads > max_nh) max_nh = ctx->ddesc.n_heads;
    }
    uint32_t p_stride = (2u + max_hd + 3u) & ~3u;
    uint32_t sk_rows = cap < 16u ? cap : 16u;
    ctx.bAttnPart = [ctx.dev newBufferWithLength:(size_t)sk_rows * max_nh * 16u * p_stride * sizeof(float) options:opts];
    if (!ctx.bToks || !ctx.bX || !ctx.bNormH || !ctx.bSub || !ctx.bQ || !ctx.bK ||
        !ctx.bV || !ctx.bGate || !ctx.bAttnH || !ctx.bFfGate || !ctx.bFfUp || !ctx.bFfGateH ||
        !ctx.bLogits || !ctx.bArgmax || !ctx.bArgmaxPartV || !ctx.bArgmaxPartI || !ctx.bAttnPart) {
        return -1;
    }
    if (ctx->hasDraft) {
        uint32_t ntap = ctx->ddesc.n_target_layers;
        ctx.bCapturedHH = [ctx.dev newBufferWithLength:(size_t)cap * ntap * H * sizeof(uint16_t) options:opts];
        if (!ctx.bCapturedHH) return -1;
    }
    if (ctx->m4PrefillInt8) {
        uint32_t max_k = H;
        if (Qw > max_k) max_k = Qw;
        if (FF > max_k) max_k = FF;
        if (ctx->hasDraft) {
            uint32_t fc_k = ctx->ddesc.hidden_size * ctx->ddesc.n_target_layers;
            if (fc_k > max_k) max_k = fc_k;
            if (ctx->ddesc.intermediate_size > max_k) max_k = ctx->ddesc.intermediate_size;
        }
        uint32_t max_k_al = (max_k + 63u) & ~63u;
        ctx.bM4I8Codes = [ctx.dev newBufferWithLength:(size_t)cap * max_k_al options:opts];
        ctx.bM4I8Scales = [ctx.dev newBufferWithLength:(size_t)cap * (max_k_al >> 6u) * 8u options:opts];
        if (!ctx.bM4I8Codes || !ctx.bM4I8Scales) {
            ctx->m4PrefillInt8 = 0;
            ctx.bM4I8Codes = nil;
            ctx.bM4I8Scales = nil;
        }
    }
    ctx.scratchCapT = cap;
    gl_residency_update_scratch(ctx);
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

    uint32_t max_rows = 512u;
    if (B > max_rows) max_rows = B;

    ctx.bDraftToks     = [ctx.dev newBufferWithLength:(size_t)B * sizeof(int32_t) options:opts];
    ctx.bDraftX        = [ctx.dev newBufferWithLength:(size_t)max_rows * H * sizeof(float) options:opts];
    ctx.bDraftNormH    = [ctx.dev newBufferWithLength:(size_t)max_rows * H * sizeof(uint16_t) options:opts];
    ctx.bDraftDyn      = [ctx.dev newBufferWithLength:(size_t)B * DynW * sizeof(float) options:opts];
    ctx.bDraftConvH    = [ctx.dev newBufferWithLength:(size_t)B * H * sizeof(uint16_t) options:opts];
    ctx.bDraftQ        = [ctx.dev newBufferWithLength:(size_t)B * Qw * sizeof(float) options:opts];
    ctx.bDraftK        = [ctx.dev newBufferWithLength:(size_t)max_rows * KVw * sizeof(float) options:opts];
    ctx.bDraftV        = [ctx.dev newBufferWithLength:(size_t)max_rows * KVw * sizeof(float) options:opts];
    ctx.bDraftAttnH    = [ctx.dev newBufferWithLength:(size_t)B * Qw * sizeof(uint16_t) options:opts];
    ctx.bDraftProj     = [ctx.dev newBufferWithLength:(size_t)B * H * sizeof(float) options:opts];
    ctx.bDraftFfGate   = [ctx.dev newBufferWithLength:(size_t)B * FF * sizeof(float) options:opts];
    ctx.bDraftFfUp     = [ctx.dev newBufferWithLength:(size_t)B * FF * sizeof(float) options:opts];
    ctx.bDraftFfGateH  = [ctx.dev newBufferWithLength:(size_t)B * FF * sizeof(uint16_t) options:opts];
    ctx.bDraftLogits   = [ctx.dev newBufferWithLength:(size_t)B * V * sizeof(float) options:opts];
    ctx.bDraftSelH     = [ctx.dev newBufferWithLength:(size_t)B * R * sizeof(float) options:opts];
    ctx.bDraftCandIds  = [ctx.dev newBufferWithLength:(size_t)B * 16u * sizeof(int32_t) options:opts];
    ctx.bDraftCandVals = [ctx.dev newBufferWithLength:(size_t)B * 16u * sizeof(float) options:opts];
    ctx.bDraftTopkPartI = [ctx.dev newBufferWithLength:(size_t)B * 32u * 16u * sizeof(int32_t) options:opts];
    ctx.bDraftTopkPartV = [ctx.dev newBufferWithLength:(size_t)B * 32u * 16u * sizeof(float) options:opts];
    ctx.bDraftOutIds   = [ctx.dev newBufferWithLength:(size_t)B * sizeof(int32_t) options:opts];
    ctx.bDraftConf     = [ctx.dev newBufferWithLength:(size_t)B * sizeof(float) options:opts];

    size_t dkv_bytes = (size_t)ctx->maxCtx * ctx->ddesc.n_layers * 2u * KVw * sizeof(uint16_t);
    ctx.draftKv = [ctx.dev newBufferWithLength:dkv_bytes options:opts];
    if (!ctx.bDraftToks || !ctx.bDraftX || !ctx.bDraftNormH || !ctx.bDraftDyn ||
        !ctx.bDraftConvH || !ctx.bDraftQ || !ctx.bDraftK || !ctx.bDraftV ||
        !ctx.bDraftAttnH || !ctx.bDraftProj || !ctx.bDraftFfGate || !ctx.bDraftFfUp || !ctx.bDraftFfGateH ||
        !ctx.bDraftLogits || !ctx.bDraftSelH || !ctx.bDraftCandIds ||
        !ctx.bDraftCandVals || !ctx.bDraftTopkPartI || !ctx.bDraftTopkPartV ||
        !ctx.bDraftOutIds || !ctx.bDraftConf || !ctx.draftKv) {
        return -1;
    }
    return 0;
}

/* ============================================================================
 * Target & Draft Forward Passes
 * ============================================================================ */

static int gl_enc_forward_tokens(GlimmerCtx *ctx,
                                 id<MTLCommandBuffer> __strong *cb_io,
                                 id<MTLComputeCommandEncoder> __strong *enc_io,
                                 id<MTLCommandBuffer> __strong *early_cbs,
                                 int *n_early_io,
                                 uint32_t T, uint32_t start_pos,
                                 int need_logits, int skip_softcap,
                                 int capture_draft_h, int allow_ane,
                                 int allow_fence_split,
                                 double *gpu_sec,
                                 int *out_do_prof_ane,
                                 double *out_ane_stats)
{
    if (T == 0u || start_pos + T > ctx->maxCtx) return -1;
    if (need_logits == 2 && T > 32u) return -1;

    uint32_t H = ctx->desc.hidden_size;
    uint32_t FF = ctx->desc.intermediate_size;
    uint32_t p_stride = (2u + ctx->desc.head_dim + 3u) & ~3u;
    uint32_t gqa = ctx->desc.n_heads / ctx->desc.n_kv_heads;

    static int s_prof2_ane = 0, s_prof2_dec = 0;
    int do_prof_ane = 0, do_prof_dec = 0;
    double t_cbA = 0, t_cbB = 0, t_ane_w = 0, t_cbB_w = 0;
    double t_qkv = 0, t_qkn = 0, t_att = 0, t_op = 0, t_n1 = 0, t_sw = 0, t_dn = 0, t_n2 = 0;

    int use_ane = 0;
    if (allow_ane && ctx.ane && [ctx.ane supportsT:T] && ctx->desc.n_layers > 0u) {
        use_ane = 1;
        for (uint32_t li = 0; li < ctx->desc.n_layers; li++) {
            GlimmerLayer *ly = ctx.layers[li];
            if (ly.mlpGate.kind != GL_LIN_AFFINE4 || ly.mlpGate.groupSize != 64u || ly.mlpGate.dtype != 0u ||
                ly.mlpUp.kind   != GL_LIN_AFFINE4 || ly.mlpUp.groupSize   != 64u || ly.mlpUp.dtype   != 0u ||
                ly.mlpDown.kind != GL_LIN_AFFINE4 || ly.mlpDown.groupSize != 64u || ly.mlpDown.dtype != 0u) {
                use_ane = 0;
                break;
            }
        }
    }
    if (ctx->profile >= 2) {
        if (use_ane && !s_prof2_ane) { do_prof_ane = 1; s_prof2_ane = 1; }
        if (!use_ane && T >= 2u && T <= 8u && need_logits == 2 && !s_prof2_dec && allow_ane) { do_prof_dec = 1; s_prof2_dec = 1; }
    }

    id<MTLCommandBuffer> cb = *cb_io;
    id<MTLComputeCommandEncoder> enc = *enc_io;

    gl_enc_embed(ctx, enc, ctx.bX, ctx.bToks, T);
    gl_enc_barrier(enc);
    gl_enc_rmsnorm(ctx, enc, ctx.bX, 0, ctx.bX, 0, nil, T, H, 0u, 0u, ctx->desc.rms_norm_eps);
    gl_enc_barrier(enc);
    if (ctx->desc.n_layers > 0u) {
        GlimmerLayer *ly0 = ctx.layers[0];
        gl_enc_rmsnorm_h(ctx, enc, ctx.bNormH, 0, ctx.bX, 0, ly0.inputNorm, T, H, 2u, ctx->desc.rms_norm_eps);
        if (use_ane) gl_enc_prep_ane_layer(ctx, enc, ly0, 0u);
        gl_enc_barrier(enc);
    }

    for (uint32_t li = 0; li < ctx->desc.n_layers; li++) {
        GlimmerLayer *ly = ctx.layers[li];

        gl_enc_qkvg_h(ctx, enc, ly, ctx.bQ, ctx.bK, ctx.bV, ctx.bGate, ctx.bNormH, T);
        gl_enc_barrier(enc);
        if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_qkv += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

        gl_qknrk_p_t qnp = {
            T, start_pos, ctx->desc.n_heads, ctx->desc.n_kv_heads,
            ctx->desc.head_dim, ctx->maxCtx,
            ctx->desc.rms_norm_eps, ctx->desc.qk_scale_factor, ly.ropeTheta,
            {0, 0, 0}
        };
        [enc setComputePipelineState:(ctx->kvInt8 ? ctx.pQkNormRopeKvI8 : ctx.pQkNormRopeKv)];
        [enc setBuffer:ctx.bQ offset:0 atIndex:0];
        [enc setBuffer:ctx.bK offset:0 atIndex:1];
        [enc setBuffer:ctx.bV offset:0 atIndex:2];
        [enc setBuffer:ly.kvCache offset:0 atIndex:3];
        [enc setBytes:&qnp length:sizeof(qnp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(T * (ctx->desc.n_heads + ctx->desc.n_kv_heads), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gl_enc_barrier(enc);
        if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_qkn += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

        uint32_t sw = ly.isSliding ? ctx->desc.sliding_window : 0u;
        uint32_t max_kv_len = start_pos + T;
        if (sw > 0u && max_kv_len > sw) max_kv_len = sw;
        if (T > 16u && ctx->desc.head_dim == 128u && gqa <= 16u) {
            gl_attn_p_t ap = { T, start_pos, ctx->desc.n_heads, ctx->desc.n_kv_heads, ctx->desc.head_dim, sw, ctx->kvInt8 ? 2u : 1u, 1u };
            [enc setComputePipelineState:(ctx->kvInt8 ? ctx.pFaGqa16D128HI8 : ctx.pFaGqa16D128H)];
            [enc setBuffer:ctx.bAttnH offset:0 atIndex:0];
            [enc setBuffer:ctx.bQ offset:0 atIndex:1];
            [enc setBuffer:ly.kvCache offset:0 atIndex:2];
            [enc setBuffer:ctx.bGate offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->desc.n_kv_heads, (T + 1u) >> 1, 1u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (T <= 16u && max_kv_len > 256u && ctx.bAttnPart) {
            uint32_t n_splits = (max_kv_len >= 1024u) ? 16u : 8u;
            gl_attn_sk_p_t skp = { T, start_pos, ctx->desc.n_heads, ctx->desc.n_kv_heads,
                                   ctx->desc.head_dim, sw, n_splits, p_stride };
            if (T >= 2u && ctx->desc.head_dim == 128u && gqa <= 16u) {
                [enc setComputePipelineState:(ctx->kvInt8 ? ctx.pFaGqa16D128SkI8 : ctx.pFaGqa16D128Sk)];
                [enc setBuffer:ctx.bAttnPart offset:0 atIndex:0];
                [enc setBuffer:ctx.bQ offset:0 atIndex:1];
                [enc setBuffer:ly.kvCache offset:0 atIndex:2];
                [enc setBytes:&skp length:sizeof(skp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->desc.n_kv_heads, (T + 1u) >> 1, n_splits)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:(ctx->kvInt8 ? ctx.pAttnSplitKI8 : ctx.pAttnSplitK)];
                [enc setBuffer:ctx.bAttnPart offset:0 atIndex:0];
                [enc setBuffer:ctx.bQ offset:0 atIndex:1];
                [enc setBuffer:ly.kvCache offset:0 atIndex:2];
                [enc setBytes:&skp length:sizeof(skp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(ctx->desc.n_heads, T, n_splits)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            gl_enc_barrier(enc);

            [enc setComputePipelineState:ctx.pAttnCombineH];
            [enc setBuffer:ctx.bAttnH offset:0 atIndex:0];
            [enc setBuffer:ctx.bAttnPart offset:0 atIndex:1];
            [enc setBuffer:ctx.bGate offset:0 atIndex:2];
            [enc setBytes:&skp length:sizeof(skp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->desc.n_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            gl_attn_p_t ap = { T, start_pos, ctx->desc.n_heads, ctx->desc.n_kv_heads, ctx->desc.head_dim, sw, ctx->kvInt8 ? 2u : 1u, 1u };
            [enc setComputePipelineState:ctx.pAttnGateH];
            [enc setBuffer:ctx.bAttnH offset:0 atIndex:0];
            [enc setBuffer:ctx.bQ offset:0 atIndex:1];
            [enc setBuffer:ly.kvCache offset:0 atIndex:2];
            [enc setBuffer:ctx.bGate offset:0 atIndex:3];
            [enc setBytes:&ap length:sizeof(ap) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(ctx->desc.n_heads, T, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        gl_enc_barrier(enc);
        if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_att += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

        gl_enc_lin_h(ctx, enc, ly.oProj, ctx.bSub, 0, ctx.bAttnH, 0, T, 0u);
        gl_enc_barrier(enc);
        if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_op += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

        gl_enc_norm_add_norm_h(ctx, enc, ctx.bX, ctx.bSub, ctx.bNormH,
                               ly.postAttnNorm, 2u, ctx->desc.post_norm_eps,
                               ly.preFfnNorm, 2u, ctx->desc.rms_norm_eps,
                               1u, -1, T, H, nil);
        if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_n1 += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

        id<MTLBuffer> aneYBuf = nil;
        if (use_ane) {
            [enc endEncoding];
            id<MTLBuffer> aneXBuf = [ctx.ane xBufForT:T];
            aneYBuf = [ctx.ane yBufForT:T];
            uint32_t modelT = [ctx.ane modelTForT:T];
            NSUInteger copyBytes = (NSUInteger)T * H * sizeof(uint16_t);
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromBuffer:ctx.bNormH sourceOffset:0 toBuffer:aneXBuf destinationOffset:0 size:copyBytes];
            if (T < modelT) {
                NSUInteger tailBytes = (NSUInteger)(modelT - T) * H * sizeof(uint16_t);
                [blit fillBuffer:aneXBuf range:NSMakeRange(copyBytes, tailBytes) value:0];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            {
                double dt = cb.GPUEndTime - cb.GPUStartTime;
                if (dt > 0.0) { if (gpu_sec) *gpu_sec += dt; t_cbA += dt; }
            }

            double t_st = gl_now_sec();
            int ane_ok = 1;
            dispatch_group_t grp = dispatch_group_create();
            [ctx.ane evalAsyncForT:T slot:(li & 1u) group:grp ok:&ane_ok];

            id<MTLCommandBuffer> cbB = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> encB = [cbB computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            uint32_t ff_gpu = ctx.ane->FF_gpu;
            gl_enc_lin_h_ex(ctx, encB, ly.mlpGate, ctx.bFfGate, 0, ctx.bNormH, 0, T, 0u, ff_gpu, 0u);
            gl_enc_lin_h_ex(ctx, encB, ly.mlpUp,   ctx.bFfUp,   0, ctx.bNormH, 0, T, 0u, ff_gpu, 0u);
            gl_enc_barrier(encB);
            uint32_t n_ff_gpu = T * ff_gpu;
            [encB setComputePipelineState:ctx.pSwiGluH];
            [encB setBuffer:ctx.bFfGateH offset:0 atIndex:0];
            [encB setBuffer:ctx.bFfGate offset:0 atIndex:1];
            [encB setBuffer:ctx.bFfUp offset:0 atIndex:2];
            [encB setBytes:&n_ff_gpu length:sizeof(n_ff_gpu) atIndex:3];
            [encB dispatchThreads:MTLSizeMake(n_ff_gpu, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gl_enc_barrier(encB);
            gl_enc_lin_h_ex(ctx, encB, ly.mlpDown, ctx.bSub, 0, ctx.bFfGateH, 0, T, 0u, 0u, ff_gpu);
            if (li + 1u < ctx->desc.n_layers) {
                gl_enc_prep_ane_layer(ctx, encB, ctx.layers[li + 1u], (li + 1u) & 1u);
            }
            [encB endEncoding];
            [cbB commit];
            [cbB waitUntilCompleted];
            double t_mid = gl_now_sec();
            dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
            double t_end = gl_now_sec();
            t_cbB_w += (t_mid - t_st);
            t_ane_w += (t_end - t_st);
            if (cbB.status != MTLCommandBufferStatusCompleted || !ane_ok) {
                if (!ane_ok) fprintf(stderr, "glimmer_ane: eval failed at layer %u T=%u\n", li, T);
                return -1;
            }
            {
                double dt = cbB.GPUEndTime - cbB.GPUStartTime;
                if (dt > 0.0) { if (gpu_sec) *gpu_sec += dt; t_cbB += dt; }
            }

            cb = [ctx.queue commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        } else {
            gl_enc_barrier(enc);
            (void)FF;
            gl_enc_swiglu_fused_h(ctx, enc, ly.mlpGate, ly.mlpUp,
                                  ctx.bFfGateH, ctx.bFfGate, ctx.bFfUp, ctx.bNormH, T);
            gl_enc_barrier(enc);
            if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_sw += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

            gl_enc_lin_h(ctx, enc, ly.mlpDown, ctx.bSub, 0, ctx.bFfGateH, 0, T, 0u);
            gl_enc_barrier(enc);
            if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_dn += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }
        }

        int32_t cap_slot = (capture_draft_h && ctx->hasDraft && ly.draftTapSlot >= 0) ? ly.draftTapSlot : -1;
        if (li + 1u < ctx->desc.n_layers) {
            GlimmerLayer *nextLy = ctx.layers[li + 1u];
            gl_enc_norm_add_norm_h(ctx, enc, ctx.bX, ctx.bSub, ctx.bNormH,
                                   ly.postFfnNorm, 2u, ctx->desc.post_norm_eps,
                                   nextLy.inputNorm, 2u, ctx->desc.rms_norm_eps,
                                   1u, cap_slot, T, H, aneYBuf);
        } else if (need_logits == 2) {
            gl_enc_norm_add_norm_h(ctx, enc, ctx.bX, ctx.bSub, ctx.bNormH,
                                   ly.postFfnNorm, 2u, ctx->desc.post_norm_eps,
                                   ctx.finalNorm, 1u, ctx->desc.rms_norm_eps,
                                   1u, cap_slot, T, H, aneYBuf);
        } else {
            gl_enc_norm_add_norm_h(ctx, enc, ctx.bX, ctx.bSub, nil,
                                   ly.postFfnNorm, 2u, ctx->desc.post_norm_eps,
                                   nil, 0u, ctx->desc.rms_norm_eps,
                                   0u, cap_slot, T, H, aneYBuf);
        }
        gl_enc_barrier(enc);
        if (do_prof_dec) { [enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; t_n2 += (cb.GPUEndTime - cb.GPUStartTime); cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }

        if (allow_fence_split && T >= 64u && !use_ane && !do_prof_dec &&
            (li == 1u || li == 8u || li == 20u) && li + 1u < ctx->desc.n_layers &&
            early_cbs && n_early_io && *n_early_io < 4) {
            id<MTLFence> fence = [ctx.dev newFence];
            [enc updateFence:fence];
            [enc endEncoding];
            [cb commit];
            early_cbs[(*n_early_io)++] = cb;
            cb = [ctx.queue commandBuffer];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [enc waitForFence:fence];
        }
    }

    if (need_logits > 0) {
        uint32_t l_rows = (need_logits == 2) ? T : 1u;
        if (need_logits == 1) {
            uint64_t x_off = (uint64_t)(T - 1u) * H * sizeof(float);
            gl_enc_rmsnorm_h(ctx, enc, ctx.bNormH, 0, ctx.bX, x_off, ctx.finalNorm, 1u, H, 1u, ctx->desc.rms_norm_eps);
            gl_enc_barrier(enc);
        }
        gl_enc_lin_h(ctx, enc, ctx.lmHead, ctx.bLogits, 0, ctx.bNormH, 0, l_rows, 0u);
        gl_enc_barrier(enc);

        if (!(skip_softcap && ctx->desc.output_multiplier > 0.0)) {
            gl_softcap_p_t scp = { l_rows * ctx->desc.vocab_size, (float)ctx->desc.output_multiplier, ctx->desc.logit_softcap, 0u };
            [enc setComputePipelineState:ctx.pSoftcap];
            [enc setBuffer:ctx.bLogits offset:0 atIndex:0];
            [enc setBytes:&scp length:sizeof(scp) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(scp.n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gl_enc_barrier(enc);
        }

        gl_enc_argmax(ctx, enc, ctx.bArgmax, ctx.bLogits, l_rows, ctx->desc.vocab_size);
    }

    if (out_do_prof_ane) *out_do_prof_ane = do_prof_ane;
    if (out_ane_stats) {
        out_ane_stats[0] = t_cbA;
        out_ane_stats[1] = t_cbB;
        out_ane_stats[2] = t_cbB_w;
        out_ane_stats[3] = t_ane_w;
    }
    if (do_prof_dec) {
        double tot = t_qkv + t_qkn + t_att + t_op + t_n1 + t_sw + t_dn + t_n2;
        fprintf(stderr, "[prof2-dec T=%u pos=%u] layers=%.1fms | qkv=%.1f qkn=%.1f att=%.1f o=%.1f n1=%.1f sw=%.1f dn=%.1f n2=%.1f\n",
                T, start_pos, tot*1e3, t_qkv*1e3, t_qkn*1e3, t_att*1e3, t_op*1e3, t_n1*1e3, t_sw*1e3, t_dn*1e3, t_n2*1e3);
    }

    *cb_io = cb;
    *enc_io = enc;
    return 0;
}

static int gl_forward_tokens(GlimmerCtx *ctx, const int32_t *tokens, uint32_t T,
                             uint32_t start_pos, int need_logits, int capture_draft_h,
                             double *gpu_sec)
{
    if (T == 0 || start_pos + T > ctx->maxCtx) return -1;
    if (need_logits == 2 && T > 32u) return -1;
    if (gl_ensure_scratch(ctx, T) != 0) return -1;

    @autoreleasepool {
        memcpy(ctx.bToks.contents, tokens, (size_t)T * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        id<MTLCommandBuffer> early_cbs[4];
        int n_early = 0;
        int do_prof_ane = 0;
        double ane_stats[4] = {0, 0, 0, 0};
        int skip_sc = (need_logits == 2);

        if (gl_enc_forward_tokens(ctx, &cb, &enc, early_cbs, &n_early,
                                  T, start_pos, need_logits, skip_sc, capture_draft_h,
                                  1, 1, gpu_sec, &do_prof_ane, ane_stats) != 0) {
            return -1;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_forward_tokens: cb failed T=%u pos=%u err=%s\n", T, start_pos, cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        double t_head = 0.0;
        for (int i = 0; i < n_early; i++) {
            double dt = early_cbs[i].GPUEndTime - early_cbs[i].GPUStartTime;
            if (dt > 0.0 && gpu_sec) *gpu_sec += dt;
        }
        {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) { if (gpu_sec) *gpu_sec += dt; t_head = dt; }
        }
        if (do_prof_ane) {
            fprintf(stderr, "[prof2-ane T=%u FF_gpu=%u FF_ane=%u] cbA=%.1fms (%.2f/L) cbB_gpu=%.1fms (%.2f/L) cbB_wall=%.1fms (%.2f/L) ane_wall=%.1fms (%.2f/L) head=%.1fms\n",
                    T, ctx.ane->FF_gpu, ctx.ane->FF_ane, ane_stats[0]*1e3, ane_stats[0]*1e3/ctx->desc.n_layers,
                    ane_stats[1]*1e3, ane_stats[1]*1e3/ctx->desc.n_layers, ane_stats[2]*1e3, ane_stats[2]*1e3/ctx->desc.n_layers,
                    ane_stats[3]*1e3, ane_stats[3]*1e3/ctx->desc.n_layers, t_head*1e3);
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

        gl_enc_rmsnorm_h(ctx, enc, ctx.bNormH, 0, ctx.bX, 0, ctx.finalNorm, 1u, H, 1u, ctx->desc.rms_norm_eps);
        gl_enc_lin_h(ctx, enc, ctx.lmHead, ctx.bLogits, 0, ctx.bNormH, 0, 1u, 0u);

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
        ctx->lastLogitRow = 0u;
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        return 0;
    }
}

static void gl_enc_draft_commit(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                uint32_t T_commit, uint32_t start_pos)
{
    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t KVw = ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim;

    gl_enc_lin_h(ctx, enc, ctx.draftFc, ctx.bDraftX, 0, ctx.bCapturedHH, 0, T_commit, 0u);
    gl_enc_barrier(enc);
    gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, 0, ctx.draftHiddenNorm,
                     T_commit, H, 1u, ctx->ddesc.rms_norm_eps);
    gl_enc_barrier(enc);

    for (uint32_t dl = 0; dl < ctx->ddesc.n_layers; dl++) {
        GlimmerDraftLayer *dly = ctx.draftLayers[dl];
        gl_enc_lin_h(ctx, enc, dly.kProj, ctx.bDraftK, 0, ctx.bDraftNormH, 0, T_commit, 0u);
        gl_enc_lin_h(ctx, enc, dly.vProj, ctx.bDraftV, 0, ctx.bDraftNormH, 0, T_commit, 0u);
        gl_enc_barrier(enc);

        if (ctx->ddesc.head_dim <= 256u) {
            gl_draft_qknrk_p_t dp = {
                T_commit, 0u, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                start_pos, ctx->maxCtx, dl, ctx->ddesc.n_layers,
                dly.kNorm.dtype, 1u, ctx->ddesc.rms_norm_eps, ctx->ddesc.rope_theta
            };
            [enc setComputePipelineState:ctx.pDraftQknrk];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftV offset:0 atIndex:2];
            [enc setBuffer:ctx.draftKv offset:0 atIndex:3];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:4];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(T_commit * ctx->ddesc.n_kv_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gl_enc_barrier(enc);
        } else {
            gl_qk_norm_p_t qkp = { T_commit, 0u, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                   ctx->ddesc.rms_norm_eps, 1.0f, 1u, dly.kNorm.dtype };
            [enc setComputePipelineState:ctx.pQkNorm];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:2];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:3];
            [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T_commit * ctx->ddesc.n_kv_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gl_enc_barrier(enc);

            gl_rope_p_t rpk = { T_commit, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim, start_pos, ctx->ddesc.rope_theta, {0, 0, 0} };
            [enc setComputePipelineState:ctx.pRope];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:0];
            [enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(ctx->ddesc.head_dim >> 1, ctx->ddesc.n_kv_heads, T_commit)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            gl_enc_barrier(enc);

            gl_kv_store_p_t ksp = { T_commit, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                    start_pos, ctx->maxCtx, dl, ctx->ddesc.n_layers, 0 };
            [enc setComputePipelineState:ctx.pDraftKvStore];
            [enc setBuffer:ctx.draftKv offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftV offset:0 atIndex:2];
            [enc setBytes:&ksp length:sizeof(ksp) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(KVw, T_commit, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            gl_enc_barrier(enc);
        }
    }
}

static void gl_enc_draft_attn(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                              uint32_t dl, uint32_t rows, uint32_t ctx_len)
{
    uint32_t d_gqa = ctx->ddesc.n_kv_heads ? (ctx->ddesc.n_heads / ctx->ddesc.n_kv_heads) : 0u;
    if (ctx_len >= 64u && ctx->ddesc.head_dim == 128u && d_gqa >= 1u && d_gqa <= 16u &&
        ctx.bAttnPart && rows <= 16u) {
        uint32_t eff_len = (ctx->ddesc.sliding_window > 0u && ctx_len > ctx->ddesc.sliding_window)
                               ? ctx->ddesc.sliding_window : ctx_len;
        uint32_t n_splits = (eff_len >= 1024u) ? 16u : 8u;
        uint32_t p_stride = (2u + ctx->ddesc.head_dim + 3u) & ~3u;
        gl_dattn_p_t dap = { rows, ctx_len, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                             ctx->ddesc.sliding_window, (uint32_t)ctx->ddesc.is_causal, dl, ctx->ddesc.n_layers,
                             { n_splits, p_stride, 0u } };
        [enc setComputePipelineState:ctx.pDraftFaSk];
        [enc setBuffer:ctx.bAttnPart offset:0 atIndex:0];
        [enc setBuffer:ctx.bDraftQ offset:0 atIndex:1];
        [enc setBuffer:ctx.draftKv offset:0 atIndex:2];
        [enc setBuffer:ctx.bDraftK offset:0 atIndex:3];
        [enc setBuffer:ctx.bDraftV offset:0 atIndex:4];
        [enc setBytes:&dap length:sizeof(dap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ctx->ddesc.n_kv_heads, (rows + 1u) >> 1, n_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gl_enc_barrier(enc);

        gl_attn_sk_p_t skp = { rows, ctx_len, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                               ctx->ddesc.sliding_window, n_splits, p_stride };
        [enc setComputePipelineState:ctx.pDraftAttnCombineH];
        [enc setBuffer:ctx.bDraftAttnH offset:0 atIndex:0];
        [enc setBuffer:ctx.bAttnPart offset:0 atIndex:1];
        [enc setBytes:&skp length:sizeof(skp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(ctx->ddesc.n_heads, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    gl_dattn_p_t dap = { rows, ctx_len, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                         ctx->ddesc.sliding_window, (uint32_t)ctx->ddesc.is_causal, dl, ctx->ddesc.n_layers, {0, 0, 0} };
    [enc setComputePipelineState:ctx.pDraftAttnH];
    [enc setBuffer:ctx.bDraftAttnH offset:0 atIndex:0];
    [enc setBuffer:ctx.bDraftQ offset:0 atIndex:1];
    [enc setBuffer:ctx.draftKv offset:0 atIndex:2];
    [enc setBuffer:ctx.bDraftK offset:0 atIndex:3];
    [enc setBuffer:ctx.bDraftV offset:0 atIndex:4];
    [enc setBytes:&dap length:sizeof(dap) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(ctx->ddesc.n_heads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void gl_enc_draft_propose(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                 int32_t anchor_tok, uint32_t ctx_len, int n_draft,
                                 uint32_t vocab_limit)
{
    uint32_t rows = (uint32_t)(1 + n_draft);
    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t FF = ctx->ddesc.intermediate_size;
    uint32_t cgs = ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u;

    int32_t *dt = (int32_t *)ctx.bDraftToks.contents;
    dt[0] = anchor_tok;
    for (int i = 1; i <= n_draft; i++) dt[i] = ctx->ddesc.mask_token_id;

    gl_enc_embed(ctx, enc, ctx.bDraftX, ctx.bDraftToks, rows);
    gl_enc_barrier(enc);

    for (uint32_t dl = 0; dl < ctx->ddesc.n_layers; dl++) {
        GlimmerDraftLayer *dly = ctx.draftLayers[dl];

        gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, 0, dly.inputNorm,
                         rows, H, 1u, ctx->ddesc.rms_norm_eps);
        gl_enc_barrier(enc);
        gl_enc_lin_h(ctx, enc, dly.attnConvKp, ctx.bDraftDyn, 0, ctx.bDraftNormH, 0, rows, 0u);
        gl_enc_barrier(enc);

        gl_dconv_p_t cp0 = { rows, H, cgs, 0u, dly.attnConvBase.dtype, {0, 0, 0} };
        [enc setComputePipelineState:ctx.pDraftConvPrepH];
        [enc setBuffer:ctx.bDraftConvH offset:0 atIndex:0];
        [enc setBuffer:ctx.bDraftNormH offset:0 atIndex:1];
        [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
        [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:3];
        [enc setBytes:&cp0 length:sizeof(cp0) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gl_enc_barrier(enc);

        gl_enc_lin_h(ctx, enc, dly.qProj, ctx.bDraftQ, 0, ctx.bDraftConvH, 0, rows, 0u);
        gl_enc_lin_h(ctx, enc, dly.kProj, ctx.bDraftK, 0, ctx.bDraftConvH, 0, rows, 0u);
        gl_enc_lin_h(ctx, enc, dly.vProj, ctx.bDraftV, 0, ctx.bDraftConvH, 0, rows, 0u);
        gl_enc_barrier(enc);

        if (ctx->ddesc.head_dim <= 256u && dly.qNorm.dtype == dly.kNorm.dtype) {
            gl_draft_qknrk_p_t dp = {
                rows, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                ctx_len, ctx->maxCtx, dl, ctx->ddesc.n_layers,
                dly.qNorm.dtype, 0u, ctx->ddesc.rms_norm_eps, ctx->ddesc.rope_theta
            };
            [enc setComputePipelineState:ctx.pDraftQknrk];
            [enc setBuffer:ctx.bDraftQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftV offset:0 atIndex:2];
            [enc setBuffer:ctx.draftKv offset:0 atIndex:3];
            [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:4];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:5];
            [enc setBytes:&dp length:sizeof(dp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(rows * (ctx->ddesc.n_heads + ctx->ddesc.n_kv_heads), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gl_enc_barrier(enc);
        } else {
            gl_qk_norm_p_t qkp_q = { rows, ctx->ddesc.n_heads, 0u, ctx->ddesc.head_dim,
                                     ctx->ddesc.rms_norm_eps, 1.0f, 1u, dly.qNorm.dtype };
            [enc setComputePipelineState:ctx.pQkNorm];
            [enc setBuffer:ctx.bDraftQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:2];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:3];
            [enc setBytes:&qkp_q length:sizeof(qkp_q) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows * ctx->ddesc.n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            gl_qk_norm_p_t qkp_k = { rows, 0u, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                                     ctx->ddesc.rms_norm_eps, 1.0f, 1u, dly.kNorm.dtype };
            [enc setComputePipelineState:ctx.pQkNorm];
            [enc setBuffer:ctx.bDraftQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
            [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:2];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:3];
            [enc setBytes:&qkp_k length:sizeof(qkp_k) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows * ctx->ddesc.n_kv_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            gl_enc_barrier(enc);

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
            gl_enc_barrier(enc);
        }

        gl_enc_draft_attn(ctx, enc, dl, rows, ctx_len);
        gl_enc_barrier(enc);

        gl_enc_lin_h(ctx, enc, dly.oProj, ctx.bDraftProj, 0, ctx.bDraftAttnH, 0, rows, 0u);
        gl_enc_barrier(enc);

        gl_dconv_p_t cp1 = { rows, H, cgs, 1u, dly.attnConvBase.dtype, {0, 0, 0} };
        [enc setComputePipelineState:ctx.pDraftConv];
        [enc setBuffer:ctx.bDraftX offset:0 atIndex:0];
        [enc setBuffer:ctx.bDraftProj offset:0 atIndex:1];
        [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
        [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:3];
        [enc setBuffer:ctx.bDraftX offset:0 atIndex:4];
        [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gl_enc_barrier(enc);

        gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, 0, dly.postAttnNorm,
                         rows, H, 1u, ctx->ddesc.rms_norm_eps);
        gl_enc_barrier(enc);
        gl_enc_lin_h(ctx, enc, dly.mlpConvKp, ctx.bDraftDyn, 0, ctx.bDraftNormH, 0, rows, 0u);
        gl_enc_barrier(enc);

        gl_dconv_p_t mp0 = { rows, H, cgs, 0u, dly.mlpConvBase.dtype, {0, 0, 0} };
        [enc setComputePipelineState:ctx.pDraftConvPrepH];
        [enc setBuffer:ctx.bDraftConvH offset:0 atIndex:0];
        [enc setBuffer:ctx.bDraftNormH offset:0 atIndex:1];
        [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
        [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:3];
        [enc setBytes:&mp0 length:sizeof(mp0) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gl_enc_barrier(enc);

        (void)FF;
        gl_enc_swiglu_fused_h(ctx, enc, dly.mlpGate, dly.mlpUp,
                              ctx.bDraftFfGateH, ctx.bDraftFfGate, ctx.bDraftFfUp, ctx.bDraftConvH, rows);
        gl_enc_barrier(enc);

        gl_enc_lin_h(ctx, enc, dly.mlpDown, ctx.bDraftProj, 0, ctx.bDraftFfGateH, 0, rows, 0u);
        gl_enc_barrier(enc);

        gl_dconv_p_t mp1 = { rows, H, cgs, 1u, dly.mlpConvBase.dtype, {0, 0, 0} };
        [enc setComputePipelineState:ctx.pDraftConv];
        [enc setBuffer:ctx.bDraftX offset:0 atIndex:0];
        [enc setBuffer:ctx.bDraftProj offset:0 atIndex:1];
        [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2];
        [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:3];
        [enc setBuffer:ctx.bDraftX offset:0 atIndex:4];
        [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
        [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        gl_enc_barrier(enc);
    }

    uint32_t prop_rows = (uint32_t)n_draft;
    uint64_t prop_off = (uint64_t)H * sizeof(float);
    uint32_t v_rows = (vocab_limit > 0u && vocab_limit < ctx->ddesc.vocab_size) ? vocab_limit : ctx->ddesc.vocab_size;
    gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, prop_off, ctx.draftFinalNorm,
                     prop_rows, H, 1u, ctx->ddesc.rms_norm_eps);
    gl_enc_barrier(enc);
    gl_enc_lin_h_ex(ctx, enc, ctx.lmHead, ctx.bDraftLogits, 0, ctx.bDraftNormH, 0, prop_rows, 0u,
                    (v_rows < ctx->ddesc.vocab_size) ? v_rows : 0u, 0u);

    if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb &&
        ctx.draftPredCb.dtype == 0u && ctx.draftSuccCb.dtype == 0u) {
        gl_enc_lin_h(ctx, enc, ctx.draftSelProj, ctx.bDraftSelH, 0, ctx.bDraftNormH, 0, prop_rows, 0u);
        gl_enc_barrier(enc);

        gl_topk_p_t tkp = { prop_rows, v_rows, {0, 0} };
        if (v_rows >= 4096u && ctx.bDraftTopkPartI && ctx.bDraftTopkPartV) {
            [enc setComputePipelineState:ctx.pDraftTopk16S1];
            [enc setBuffer:ctx.bDraftTopkPartI offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftTopkPartV offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftLogits offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32u, prop_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gl_enc_barrier(enc);

            [enc setComputePipelineState:ctx.pDraftTopk16S2];
            [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftTopkPartI offset:0 atIndex:2];
            [enc setBuffer:ctx.bDraftTopkPartV offset:0 atIndex:3];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(prop_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gl_enc_barrier(enc);
        } else {
            [enc setComputePipelineState:ctx.pDraftTopk16];
            [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftLogits offset:0 atIndex:2];
            [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(prop_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            gl_enc_barrier(enc);
        }

        gl_sel_p_t sp = { prop_rows, ctx->ddesc.vocab_size, ctx->ddesc.selector_rank, anchor_tok };
        if (ctx.bDraftConf && ctx->ddesc.selector_rank <= 256u) {
            [enc setComputePipelineState:ctx.pDraftSelChainConf];
            [enc setBuffer:ctx.bDraftOutIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:2];
            [enc setBuffer:ctx.bDraftSelH offset:0 atIndex:3];
            [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:4];
            [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc setBuffer:ctx.bDraftConf offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:ctx.pDraftSelChain];
            [enc setBuffer:ctx.bDraftOutIds offset:0 atIndex:0];
            [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:1];
            [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:2];
            [enc setBuffer:ctx.bDraftSelH offset:0 atIndex:3];
            [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:4];
            [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    } else {
        gl_enc_barrier(enc);
        gl_enc_argmax(ctx, enc, ctx.bDraftOutIds, ctx.bDraftLogits, prop_rows, v_rows);
    }
}

static int gl_draft_commit_ctx(GlimmerCtx *ctx, uint32_t T_commit, uint32_t start_pos, double *gpu_sec)
{
    if (!ctx->hasDraft || T_commit == 0) return 0;
    if (start_pos + T_commit > ctx->maxCtx) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        gl_enc_draft_commit(ctx, enc, T_commit, start_pos);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_draft_commit_ctx: cb failed T=%u pos=%u err=%s\n", T_commit, start_pos, cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        return 0;
    }
}

static int gl_prefill_and_draft_commit(GlimmerCtx *ctx, const int32_t *tokens, uint32_t T,
                                       uint32_t start_pos, int need_logits, double *gpu_sec)
{
    if (T == 0u || start_pos + T > ctx->maxCtx) return -1;
    if (need_logits == 2 && T > 32u) return -1;
    if (gl_ensure_scratch(ctx, T) != 0) return -1;

    @autoreleasepool {
        memcpy(ctx.bToks.contents, tokens, (size_t)T * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        id<MTLCommandBuffer> early_cbs[4];
        int n_early = 0;
        int do_prof_ane = 0;
        double ane_stats[4] = {0, 0, 0, 0};

        if (gl_enc_forward_tokens(ctx, &cb, &enc, early_cbs, &n_early,
                                  T, start_pos, need_logits, 0, ctx->hasDraft,
                                  1, 1, gpu_sec, &do_prof_ane, ane_stats) != 0) {
            return -1;
        }
        if (ctx->hasDraft) {
            gl_enc_barrier(enc);
            gl_enc_draft_commit(ctx, enc, T, start_pos);
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_prefill_and_draft_commit: cb failed T=%u pos=%u err=%s\n", T, start_pos, cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        for (int i = 0; i < n_early; i++) {
            double dt = early_cbs[i].GPUEndTime - early_cbs[i].GPUStartTime;
            if (dt > 0.0 && gpu_sec) *gpu_sec += dt;
        }
        {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0 && gpu_sec) *gpu_sec += dt;
        }
        if (do_prof_ane) {
            double t_head = cb.GPUEndTime - cb.GPUStartTime;
            fprintf(stderr, "[prof2-ane T=%u FF_gpu=%u FF_ane=%u] cbA=%.1fms (%.2f/L) cbB_gpu=%.1fms (%.2f/L) cbB_wall=%.1fms (%.2f/L) ane_wall=%.1fms (%.2f/L) head=%.1fms\n",
                    T, ctx.ane->FF_gpu, ctx.ane->FF_ane, ane_stats[0]*1e3, ane_stats[0]*1e3/ctx->desc.n_layers,
                    ane_stats[1]*1e3, ane_stats[1]*1e3/ctx->desc.n_layers, ane_stats[2]*1e3, ane_stats[2]*1e3/ctx->desc.n_layers,
                    ane_stats[3]*1e3, ane_stats[3]*1e3/ctx->desc.n_layers, t_head*1e3);
        }
        return 0;
    }
}

static int gl_verify_with_pending_commit(GlimmerCtx *ctx, uint32_t T_commit, uint32_t commit_pos,
                                         const int32_t *tokens, uint32_t T, uint32_t start_pos,
                                         int need_logits, int skip_softcap, int capture_draft_h,
                                         double *gpu_sec)
{
    if (T == 0u || start_pos + T > ctx->maxCtx) return -1;
    if (need_logits == 2 && T > 32u) return -1;
    if (T_commit > 0u && commit_pos + T_commit > ctx->maxCtx) return -1;
    if (gl_ensure_scratch(ctx, T) != 0) return -1;

    @autoreleasepool {
        memcpy(ctx.bToks.contents, tokens, (size_t)T * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (ctx->hasDraft && T_commit > 0u) {
            gl_enc_draft_commit(ctx, enc, T_commit, commit_pos);
            gl_enc_barrier(enc);
        }
        if (gl_enc_forward_tokens(ctx, &cb, &enc, NULL, NULL,
                                  T, start_pos, need_logits, skip_softcap, capture_draft_h,
                                  0, 0, NULL, NULL, NULL) != 0) {
            return -1;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_verify_with_pending_commit: cb failed T=%u pos=%u err=%s\n", T, start_pos, cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        return 0;
    }
}

static int gl_draft_and_verify(GlimmerCtx *ctx, uint32_t T_commit, uint32_t commit_pos,
                               int32_t anchor_tok, uint32_t pos, int n_draft,
                               uint32_t vocab_limit, int32_t *out_draft_toks, double *gpu_sec)
{
    if (!ctx->hasDraft || n_draft <= 0 || n_draft > 15) return -1;
    uint32_t v_len = (uint32_t)(1 + n_draft);
    if (pos + v_len > ctx->maxCtx) return -1;
    if (T_commit > 0u && commit_pos + T_commit > ctx->maxCtx) return -1;
    if (gl_ensure_scratch(ctx, v_len) != 0) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (T_commit > 0u) {
            gl_enc_draft_commit(ctx, enc, T_commit, commit_pos);
            gl_enc_barrier(enc);
        }
        gl_enc_draft_propose(ctx, enc, anchor_tok, pos, n_draft, vocab_limit);
        gl_enc_barrier(enc);

        gl_prep_verify_p_t pvp = { anchor_tok, (uint32_t)n_draft, {0u, 0u} };
        [enc setComputePipelineState:ctx.pPrepVerifyToks];
        [enc setBuffer:ctx.bToks offset:0 atIndex:0];
        [enc setBuffer:ctx.bDraftOutIds offset:0 atIndex:1];
        [enc setBytes:&pvp length:sizeof(pvp) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(v_len, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        gl_enc_barrier(enc);

        if (gl_enc_forward_tokens(ctx, &cb, &enc, NULL, NULL,
                                  v_len, pos, 2, 1, 1, 0, 0, NULL, NULL, NULL) != 0) {
            return -1;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_draft_and_verify: cb failed d=%d pos=%u err=%s\n", n_draft, pos, cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        if (gpu_sec) {
            double dt = cb.GPUEndTime - cb.GPUStartTime;
            if (dt > 0.0) *gpu_sec += dt;
        }
        memcpy(out_draft_toks, ctx.bDraftOutIds.contents, (size_t)n_draft * sizeof(int32_t));
        return 0;
    }
}

static int gl_draft_propose(GlimmerCtx *ctx, int32_t anchor_tok, uint32_t ctx_len,
                            int n_draft, uint32_t vocab_limit, int32_t *out_draft_toks, double *gpu_sec)
{
    if (!ctx->hasDraft || n_draft <= 0) return -1;
    @autoreleasepool {
        static int s_prof2_dp = 0;
        if (ctx->profile >= 2 && !s_prof2_dp) {
            s_prof2_dp = 1;
            uint32_t rows = (uint32_t)(1 + n_draft), H = ctx->ddesc.hidden_size;
            uint32_t cgs = ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u;
            uint32_t prop_rows = (uint32_t)n_draft;
            uint32_t v_rows = (vocab_limit > 0u && vocab_limit < ctx->ddesc.vocab_size) ? vocab_limit : ctx->ddesc.vocab_size;
            int32_t *dt = (int32_t *)ctx.bDraftToks.contents;
            dt[0] = anchor_tok;
            for (int i = 1; i <= n_draft; i++) dt[i] = ctx->ddesc.mask_token_id;
            double dt_emb = 0, dt_att = 0, dt_mlp = 0, dt_lm = 0, dt_sel = 0;
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            gl_enc_embed(ctx, enc, ctx.bDraftX, ctx.bDraftToks, rows);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            dt_emb = cb.GPUEndTime - cb.GPUStartTime;
            for (uint32_t dl = 0; dl < ctx->ddesc.n_layers; dl++) {
                GlimmerDraftLayer *dly = ctx.draftLayers[dl];
                cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, 0, dly.inputNorm, rows, H, 1u, ctx->ddesc.rms_norm_eps);
                gl_enc_barrier(enc);
                gl_enc_lin_h(ctx, enc, dly.attnConvKp, ctx.bDraftDyn, 0, ctx.bDraftNormH, 0, rows, 0u);
                gl_enc_barrier(enc);
                gl_dconv_p_t cp0 = { rows, H, cgs, 0u, dly.attnConvBase.dtype, {0, 0, 0} };
                [enc setComputePipelineState:ctx.pDraftConvPrepH];
                [enc setBuffer:ctx.bDraftConvH offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftNormH offset:0 atIndex:1];
                [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2]; [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:3];
                [enc setBytes:&cp0 length:sizeof(cp0) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                gl_enc_barrier(enc);
                gl_enc_lin_h(ctx, enc, dly.qProj, ctx.bDraftQ, 0, ctx.bDraftConvH, 0, rows, 0u);
                gl_enc_lin_h(ctx, enc, dly.kProj, ctx.bDraftK, 0, ctx.bDraftConvH, 0, rows, 0u);
                gl_enc_lin_h(ctx, enc, dly.vProj, ctx.bDraftV, 0, ctx.bDraftConvH, 0, rows, 0u);
                gl_enc_barrier(enc);
                gl_draft_qknrk_p_t dp = {
                    rows, ctx->ddesc.n_heads, ctx->ddesc.n_kv_heads, ctx->ddesc.head_dim,
                    ctx_len, ctx->maxCtx, dl, ctx->ddesc.n_layers,
                    dly.qNorm.dtype, 0u, ctx->ddesc.rms_norm_eps, ctx->ddesc.rope_theta
                };
                [enc setComputePipelineState:ctx.pDraftQknrk];
                [enc setBuffer:ctx.bDraftQ offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftK offset:0 atIndex:1];
                [enc setBuffer:ctx.bDraftV offset:0 atIndex:2]; [enc setBuffer:ctx.draftKv offset:0 atIndex:3];
                [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:4];
                [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:5];
                [enc setBytes:&dp length:sizeof(dp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(rows * (ctx->ddesc.n_heads + ctx->ddesc.n_kv_heads), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                gl_enc_barrier(enc);
                gl_enc_draft_attn(ctx, enc, dl, rows, ctx_len);
                gl_enc_barrier(enc);
                gl_enc_lin_h(ctx, enc, dly.oProj, ctx.bDraftProj, 0, ctx.bDraftAttnH, 0, rows, 0u);
                gl_enc_barrier(enc);
                gl_dconv_p_t cp1 = { rows, H, cgs, 1u, dly.attnConvBase.dtype, {0, 0, 0} };
                [enc setComputePipelineState:ctx.pDraftConv];
                [enc setBuffer:ctx.bDraftX offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftProj offset:0 atIndex:1];
                [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2]; [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:3];
                [enc setBuffer:ctx.bDraftX offset:0 atIndex:4]; [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                dt_att += cb.GPUEndTime - cb.GPUStartTime;

                cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, 0, dly.postAttnNorm, rows, H, 1u, ctx->ddesc.rms_norm_eps);
                gl_enc_barrier(enc);
                gl_enc_lin_h(ctx, enc, dly.mlpConvKp, ctx.bDraftDyn, 0, ctx.bDraftNormH, 0, rows, 0u);
                gl_enc_barrier(enc);
                gl_dconv_p_t mp0 = { rows, H, cgs, 0u, dly.mlpConvBase.dtype, {0, 0, 0} };
                [enc setComputePipelineState:ctx.pDraftConvPrepH];
                [enc setBuffer:ctx.bDraftConvH offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftNormH offset:0 atIndex:1];
                [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2]; [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:3];
                [enc setBytes:&mp0 length:sizeof(mp0) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                gl_enc_barrier(enc);
                gl_enc_swiglu_fused_h(ctx, enc, dly.mlpGate, dly.mlpUp, ctx.bDraftFfGateH, ctx.bDraftFfGate, ctx.bDraftFfUp, ctx.bDraftConvH, rows);
                gl_enc_barrier(enc);
                gl_enc_lin_h(ctx, enc, dly.mlpDown, ctx.bDraftProj, 0, ctx.bDraftFfGateH, 0, rows, 0u);
                gl_enc_barrier(enc);
                gl_dconv_p_t mp1 = { rows, H, cgs, 1u, dly.mlpConvBase.dtype, {0, 0, 0} };
                [enc setComputePipelineState:ctx.pDraftConv];
                [enc setBuffer:ctx.bDraftX offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftProj offset:0 atIndex:1];
                [enc setBuffer:ctx.bDraftDyn offset:0 atIndex:2]; [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:3];
                [enc setBuffer:ctx.bDraftX offset:0 atIndex:4]; [enc setBytes:&mp1 length:sizeof(mp1) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(rows * H, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                dt_mlp += cb.GPUEndTime - cb.GPUStartTime;
            }
            cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            gl_enc_rmsnorm_h(ctx, enc, ctx.bDraftNormH, 0, ctx.bDraftX, (uint64_t)H * sizeof(float), ctx.draftFinalNorm, prop_rows, H, 1u, ctx->ddesc.rms_norm_eps);
            gl_enc_barrier(enc);
            gl_enc_lin_h_ex(ctx, enc, ctx.lmHead, ctx.bDraftLogits, 0, ctx.bDraftNormH, 0, prop_rows, 0u,
                            (v_rows < ctx->ddesc.vocab_size) ? v_rows : 0u, 0u);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            dt_lm = cb.GPUEndTime - cb.GPUStartTime;

            cb = [ctx.queue commandBuffer]; enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb && ctx.draftPredCb.dtype == 0u && ctx.draftSuccCb.dtype == 0u) {
                gl_enc_lin_h(ctx, enc, ctx.draftSelProj, ctx.bDraftSelH, 0, ctx.bDraftNormH, 0, prop_rows, 0u);
                gl_enc_barrier(enc);
                gl_topk_p_t tkp = { prop_rows, v_rows, {0, 0} };
                if (v_rows >= 4096u && ctx.bDraftTopkPartI && ctx.bDraftTopkPartV) {
                    [enc setComputePipelineState:ctx.pDraftTopk16S1];
                    [enc setBuffer:ctx.bDraftTopkPartI offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftTopkPartV offset:0 atIndex:1];
                    [enc setBuffer:ctx.bDraftLogits offset:0 atIndex:2]; [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32u, prop_rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    gl_enc_barrier(enc);
                    [enc setComputePipelineState:ctx.pDraftTopk16S2];
                    [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:1];
                    [enc setBuffer:ctx.bDraftTopkPartI offset:0 atIndex:2]; [enc setBuffer:ctx.bDraftTopkPartV offset:0 atIndex:3];
                    [enc setBytes:&tkp length:sizeof(tkp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(prop_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    [enc setComputePipelineState:ctx.pDraftTopk16];
                    [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:1];
                    [enc setBuffer:ctx.bDraftLogits offset:0 atIndex:2]; [enc setBytes:&tkp length:sizeof(tkp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(prop_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                gl_enc_barrier(enc);
                gl_sel_p_t sp = { prop_rows, ctx->ddesc.vocab_size, ctx->ddesc.selector_rank, anchor_tok };
                [enc setComputePipelineState:ctx.pDraftSelChain];
                [enc setBuffer:ctx.bDraftOutIds offset:0 atIndex:0]; [enc setBuffer:ctx.bDraftCandIds offset:0 atIndex:1];
                [enc setBuffer:ctx.bDraftCandVals offset:0 atIndex:2]; [enc setBuffer:ctx.bDraftSelH offset:0 atIndex:3];
                [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:4];
                [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                gl_enc_argmax(ctx, enc, ctx.bDraftOutIds, ctx.bDraftLogits, prop_rows, v_rows);
            }
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            dt_sel = cb.GPUEndTime - cb.GPUStartTime;
            double dt_tot = dt_emb + dt_att + dt_mlp + dt_lm + dt_sel;
            fprintf(stderr, "[prof2-draft rows=%u pos=%u v=%u] total=%.2fms | emb=%.2f att=%.2f mlp=%.2f lm=%.2f sel=%.2f\n",
                    rows, ctx_len, v_rows, dt_tot*1e3, dt_emb*1e3, dt_att*1e3, dt_mlp*1e3, dt_lm*1e3, dt_sel*1e3);
            if (gpu_sec) *gpu_sec += dt_tot;
            memcpy(out_draft_toks, ctx.bDraftOutIds.contents, (size_t)n_draft * sizeof(int32_t));
            return 0;
        }
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        gl_enc_draft_propose(ctx, enc, anchor_tok, ctx_len, n_draft, vocab_limit);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_draft_propose: cb failed err=%s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        if (gpu_sec) {
            double dt_s = cb.GPUEndTime - cb.GPUStartTime;
            if (dt_s > 0.0) *gpu_sec += dt_s;
        }
        memcpy(out_draft_toks, ctx.bDraftOutIds.contents, (size_t)n_draft * sizeof(int32_t));
        return 0;
    }
}

static int gl_draft_commit_and_propose(GlimmerCtx *ctx, uint32_t T_commit, uint32_t commit_pos,
                                       int32_t anchor_tok, uint32_t ctx_len, int n_draft,
                                       uint32_t vocab_limit, int32_t *out_draft_toks, double *gpu_sec)
{
    if (!ctx->hasDraft || n_draft <= 0) return -1;
    if (T_commit > 0u && commit_pos + T_commit > ctx->maxCtx) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (T_commit > 0u) {
            gl_enc_draft_commit(ctx, enc, T_commit, commit_pos);
        }
        gl_enc_draft_propose(ctx, enc, anchor_tok, ctx_len, n_draft, vocab_limit);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "gl_draft_commit_and_propose: cb failed err=%s\n", cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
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
    if (!logits || vocab == 0u) return 0;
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

    uint64_t x = *rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *rng = x;
    double u = (double)((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);

    if (top_k <= 0 && (top_p <= 0.0f || top_p >= 1.0f)) {
        double sum = 0.0;
        for (uint32_t i = 0; i < vocab; i++) {
            sum += (double)expf((logits[i] - max_l) * inv_t);
        }
        if (sum <= 0.0) return 0;
        double target = u * sum;
        double acc = 0.0;
        for (uint32_t i = 0; i < vocab; i++) {
            acc += (double)expf((logits[i] - max_l) * inv_t);
            if (acc >= target) return (int32_t)i;
        }
        return (int32_t)(vocab - 1u);
    }

    uint32_t k_cap = (top_k > 0 && (uint32_t)top_k < vocab) ? (uint32_t)top_k
                                                            : (vocab < 2048u ? vocab : 2048u);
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

typedef struct gl_req {
    const int32_t       *prompt_ids;
    size_t               n_prompt;
    glimmer_gen_params_t params;
    int                  max_new;
    float                temp;
    float                top_p;
    int                  top_k;
    int                  do_sample;
    uint64_t             rng;
    int                  slot;
    uint32_t             pos;
    int32_t              next_tok;
    int                  n_gen;
    int                  total_drafted;
    int                  total_accepted;
    uint32_t             verify_steps;
    int                  stop_reason;
    double               t_pf;
    double               t_dec0;
    double               gpu_dec;
    double               ema_depth;
    uint32_t             cur_block_r;
    int                  tree_mode;
    int                  draft_synced;
    uint32_t             pending_compact_depth;
    uint32_t             pending_compact_pos;
    uint32_t             pending_draft_commit;
    uint32_t             pending_draft_pos;
    uint32_t             prev_row_off;
    nc_sam_t             sam;
    int                  sam_ok;
    int32_t             *tok_ids;
    double              *tok_dt;
    size_t               tok_head;
    size_t               tok_tail;
    size_t               tok_cap;
    int                  done;
    int                  cancelled;
    int                  rc;
    glimmer_gen_stats_t  stats;
    pthread_mutex_t      mu;
    pthread_cond_t       cv;
} gl_req_t;

struct glimmer_engine {
    void             *box;
    nc_radix_cache_t *radix;
    nc_sam_t          sam;
    int               sam_ok;
    int32_t          *live_ids;
    size_t            live_cap;
    pthread_mutex_t   mu;
    pthread_cond_t    cv;
    pthread_t         worker;
    int               worker_started;
    int               shutdown;
    gl_req_t         *pending[64];
    int               n_pending;
};

static void mg_enc_use_resources(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, uint32_t slot_mask)
{
    if (ctx->mgWeightRes && ctx->mgWeightResCount > 0) {
        [enc useResources:ctx->mgWeightRes count:ctx->mgWeightResCount usage:MTLResourceUsageRead];
    }
    for (uint32_t s = 0u; s < GL_MAX_SLOTS; s++) {
        if ((slot_mask & (1u << s)) == 0u || !ctx->mgSlotAlloc[s]) continue;
        id kv = ctx.mgSlotKvBufs[s];
        if (kv && kv != [NSNull null]) {
            [enc useResource:(id<MTLBuffer>)kv usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
        }
        if (ctx->hasDraft) {
            id dkv = ctx.mgSlotDraftKvBufs[s];
            if (dkv && dkv != [NSNull null]) {
                [enc useResource:(id<MTLBuffer>)dkv usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
            }
        }
    }
}

static id<MTLBuffer> mg_copy_tensor_private(GlimmerCtx *ctx, const st_model_t *st, const char *name,
                                            id<MTLBlitCommandEncoder> blit, NSMutableArray *staging,
                                            uint32_t *out_dtype)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "glimmer: missing tensor %s\n", name);
        return nil;
    }
    if (out_dtype) *out_dtype = st_to_scalar_dtype(t->dtype);
    uint64_t alloc_len = mg_align256(t->nbytes);
    if (alloc_len < 256ULL) alloc_len = 256ULL;
    id<MTLBuffer> dst = [ctx.dev newBufferWithLength:(NSUInteger)alloc_len options:MTLResourceStorageModePrivate];
    if (!dst) return nil;
    id<MTLBuffer> shBuf = gl_shard_buffer(ctx, st, t->shard);
    if (shBuf && t->offset + t->nbytes <= (uint64_t)shBuf.length) {
        [blit copyFromBuffer:shBuf sourceOffset:(NSUInteger)t->offset toBuffer:dst destinationOffset:0 size:(NSUInteger)t->nbytes];
    } else {
        const st_shard_t *sh = &st->shards[t->shard];
        id<MTLBuffer> tmp = [ctx.dev newBufferWithBytes:(const uint8_t *)sh->base + t->offset
                                                 length:(NSUInteger)t->nbytes
                                                options:MTLResourceStorageModeShared];
        if (!tmp) return nil;
        [staging addObject:tmp];
        [blit copyFromBuffer:tmp sourceOffset:0 toBuffer:dst destinationOffset:0 size:(NSUInteger)t->nbytes];
    }
    [ctx.ownedBufs addObject:dst];
    return dst;
}

static GlimmerBufRef *mg_copy_bufref_private(GlimmerCtx *ctx, const st_model_t *st, const char *name,
                                             id<MTLBlitCommandEncoder> blit, NSMutableArray *staging)
{
    uint32_t dt = 0u;
    id<MTLBuffer> b = mg_copy_tensor_private(ctx, st, name, blit, staging, &dt);
    if (!b || dt == 0xFFFFFFFFu) return nil;
    GlimmerBufRef *r = [GlimmerBufRef new];
    r.buf = b;
    r.off = 0;
    r.dtype = dt;
    return r;
}

static id<MTLBuffer> mg_wrap_for_repack(GlimmerCtx *ctx, const st_model_t *st, const st_tensor_t *t,
                                        uint64_t align_mask, uint64_t *out_off, NSMutableArray *staging)
{
    id<MTLBuffer> shBuf = gl_shard_buffer(ctx, st, t->shard);
    if (shBuf && (t->offset & align_mask) == 0ULL && t->offset + t->nbytes <= (uint64_t)shBuf.length) {
        *out_off = t->offset;
        return shBuf;
    }
    const st_shard_t *sh = &st->shards[t->shard];
    id<MTLBuffer> tmp = [ctx.dev newBufferWithBytes:(const uint8_t *)sh->base + t->offset
                                             length:(NSUInteger)t->nbytes
                                            options:MTLResourceStorageModeShared];
    if (!tmp) return nil;
    [staging addObject:tmp];
    *out_off = 0ULL;
    return tmp;
}

static int mg_enc_repack_fq4(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, const st_model_t *st,
                             const char *base_name, uint32_t exp_N, uint32_t exp_K,
                             id<MTLBuffer> slabBuf, uint64_t *slab_off_io,
                             mg_linear_desc_t *descs, uint32_t desc_idx, NSMutableArray *staging)
{
    char n_wp[512], n_ws[512], n_wo[512];
    snprintf(n_wp, sizeof(n_wp), "%s.weight_packed", base_name);
    snprintf(n_ws, sizeof(n_ws), "%s.weight_scale", base_name);
    snprintf(n_wo, sizeof(n_wo), "%s.weight_offset", base_name);
    const st_tensor_t *twp = st_find(st, n_wp);
    const st_tensor_t *tws = st_find(st, n_ws);
    const st_tensor_t *two = st_find(st, n_wo);
    if (!twp || !tws || !two || twp->ndim != 2 || twp->dtype != ST_U8 ||
        tws->dtype != ST_F16 || two->dtype != ST_F16) {
        fprintf(stderr, "glimmer: missing/invalid fractional_q4 tensor %s\n", base_name);
        return -1;
    }
    uint32_t N = (uint32_t)twp->shape[0];
    uint32_t K = (uint32_t)twp->shape[1] * 2u;
    if (N != exp_N || K != exp_K || (N & 31u) != 0u || (K & 255u) != 0u ||
        (uint32_t)tws->shape[1] != (K >> 8u)) {
        fprintf(stderr, "glimmer: shape mismatch for tiled %s (%u x %u vs %u x %u)\n",
                base_name, N, K, exp_N, exp_K);
        return -1;
    }
    uint64_t wp_off_src = 0ULL, ws_off_src = 0ULL, wo_off_src = 0ULL;
    id<MTLBuffer> bWp = mg_wrap_for_repack(ctx, st, twp, 3ULL, &wp_off_src, staging);
    id<MTLBuffer> bWs = mg_wrap_for_repack(ctx, st, tws, 1ULL, &ws_off_src, staging);
    id<MTLBuffer> bWo = mg_wrap_for_repack(ctx, st, two, 1ULL, &wo_off_src, staging);
    if (!bWp || !bWs || !bWo) return -1;

    uint64_t wp_off = mg_align256(*slab_off_io);
    uint64_t wp_bytes = (uint64_t)N * (uint64_t)(K >> 1u);
    uint64_t wso_off = mg_align256(wp_off + wp_bytes);
    uint64_t wso_bytes = (uint64_t)N * (uint64_t)(K >> 8u) * 4ULL;
    *slab_off_io = mg_align256(wso_off + wso_bytes);

    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = N;
    p.u[1] = K;
    [enc setComputePipelineState:ctx.pMgRepackQ4];
    [enc setBuffer:bWp offset:(NSUInteger)wp_off_src atIndex:0];
    [enc setBuffer:bWs offset:(NSUInteger)ws_off_src atIndex:1];
    [enc setBuffer:bWo offset:(NSUInteger)wo_off_src atIndex:2];
    [enc setBuffer:slabBuf offset:(NSUInteger)wp_off atIndex:3];
    [enc setBuffer:slabBuf offset:(NSUInteger)wso_off atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(K >> 8u, N >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint64_t base_addr = [slabBuf gpuAddress];
    descs[desc_idx].wp = base_addr + wp_off;
    descs[desc_idx].wso = base_addr + wso_off;
    descs[desc_idx].flags = 0ULL;
    descs[desc_idx].N = N;
    descs[desc_idx].K = K;
    return 0;
}

static int mg_enc_quant_bf16_gs64(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, const st_model_t *st,
                                  const char *base_name, uint32_t exp_N, uint32_t exp_K,
                                  id<MTLBuffer> slabBuf, uint64_t *slab_off_io,
                                  mg_linear_desc_t *descs, uint32_t desc_idx, NSMutableArray *staging)
{
    char n_w[512];
    snprintf(n_w, sizeof(n_w), "%s.weight", base_name);
    const st_tensor_t *tw = st_find(st, n_w);
    if (!tw || tw->ndim != 2 || tw->dtype != ST_BF16 ||
        (uint32_t)tw->shape[0] != exp_N || (uint32_t)tw->shape[1] != exp_K ||
        (exp_N & 31u) != 0u || (exp_K & 255u) != 0u) {
        fprintf(stderr, "glimmer: invalid BF16 weight for gs64 quant %s\n", n_w);
        return -1;
    }
    uint64_t w_off_src = 0ULL;
    id<MTLBuffer> bW = mg_wrap_for_repack(ctx, st, tw, 7ULL, &w_off_src, staging);
    if (!bW) return -1;

    uint64_t wp_off = mg_align256(*slab_off_io);
    uint64_t wp_bytes = (uint64_t)exp_N * (uint64_t)(exp_K >> 1u);
    uint64_t wso_off = mg_align256(wp_off + wp_bytes);
    uint64_t wso_bytes = (uint64_t)exp_N * (uint64_t)(exp_K >> 6u) * 4ULL;
    *slab_off_io = mg_align256(wso_off + wso_bytes);

    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = exp_N;
    p.u[1] = exp_K;
    [enc setComputePipelineState:ctx.pMgQuantGs64];
    [enc setBuffer:bW offset:(NSUInteger)w_off_src atIndex:0];
    [enc setBuffer:slabBuf offset:(NSUInteger)wp_off atIndex:1];
    [enc setBuffer:slabBuf offset:(NSUInteger)wso_off atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(exp_K >> 8u, exp_N >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint64_t base_addr = [slabBuf gpuAddress];
    descs[desc_idx].wp = base_addr + wp_off;
    descs[desc_idx].wso = base_addr + wso_off;
    descs[desc_idx].flags = 1ULL;
    descs[desc_idx].N = exp_N;
    descs[desc_idx].K = exp_K;
    return 0;
}

static uint64_t mg_q4_tiled_bytes(uint32_t N, uint32_t K, int is_gs64)
{
    uint64_t wp = mg_align256((uint64_t)N * (uint64_t)(K >> 1u));
    uint64_t wso = mg_align256((uint64_t)N * (uint64_t)(is_gs64 ? (K >> 6u) : (K >> 8u)) * 4ULL);
    return wp + wso + 512ULL;
}

static int gl_mg_ensure_slot(GlimmerCtx *ctx, uint32_t slot)
{
    if (slot >= GL_MAX_SLOTS) return -1;
    if (ctx->mgSlotAlloc[slot]) return 0;

    id<MTLBuffer> kvBuf = [ctx.dev newBufferWithLength:(NSUInteger)ctx->mgSlotKvBytes options:MTLResourceStorageModePrivate];
    if (!kvBuf) return -1;
    id<MTLBuffer> dkvBuf = nil;
    if (ctx->hasDraft) {
        dkvBuf = [ctx.dev newBufferWithLength:(NSUInteger)ctx->mgSlotDraftKvBytes options:MTLResourceStorageModePrivate];
        if (!dkvBuf) return -1;
    }

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:kvBuf range:NSMakeRange(0, (NSUInteger)ctx->mgSlotKvBytes) value:0];
    if (dkvBuf) {
        [blit fillBuffer:dkvBuf range:NSMakeRange(0, (NSUInteger)ctx->mgSlotDraftKvBytes) value:0];
    }
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;

    ctx.mgSlotKvBufs[slot] = kvBuf;
    if (dkvBuf) ctx.mgSlotDraftKvBufs[slot] = dkvBuf;

    uint64_t kv_base = [kvBuf gpuAddress];
    mg_kv_desc_t *kds = (mg_kv_desc_t *)ctx.bMgKvDescs.contents;
    uint32_t nL = ctx->desc.n_layers;
    for (uint32_t li = 0u; li < nL; li++) {
        GlimmerLayer *ly = ctx.layers[li];
        mg_kv_desc_t *kd = &kds[(size_t)slot * nL + li];
        kd->kc = kv_base + ctx->mgKvKOff[li];
        kd->vc = kv_base + ctx->mgKvVOff[li];
        kd->is_sliding = ly.isSliding ? 1u : 0u;
        kd->pad = (!ly.isSliding && ctx->mgKvQ4Global) ? 1u : 0u;
    }

    if (@available(macOS 15.0, *)) {
        if (ctx.residencySet) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)ctx.residencySet;
            [rset addAllocation:kvBuf];
            if (dkvBuf) [rset addAllocation:dkvBuf];
            [rset commit];
        }
    }

    ctx->mgSlotAlloc[slot] = 1u;
    ctx->mgDraftCtxLen[slot] = 0u;
    return 0;
}

static void gl_mg_residency_init(GlimmerCtx *ctx)
{
    if (@available(macOS 15.0, *)) {
        if (ctx.residencySet) return;
        const char *res_env = getenv("MLXASM_RESIDENCY");
        if (res_env && atoi(res_env) == 0) return;

        MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
        desc.initialCapacity = 256;
        NSError *rerr = nil;
        id<MTLResidencySet> rset = [ctx.dev newResidencySetWithDescriptor:desc error:&rerr];
        if (!rset) return;

        for (id<MTLBuffer> b in ctx.mgWeightBufs) [rset addAllocation:b];
        for (id<MTLBuffer> b in ctx.ownedBufs) [rset addAllocation:b];
        for (id b in ctx.mgSlotKvBufs) if (b != [NSNull null]) [rset addAllocation:(id<MTLBuffer>)b];
        for (id b in ctx.mgSlotDraftKvBufs) if (b != [NSNull null]) [rset addAllocation:(id<MTLBuffer>)b];
        if (ctx.bMgTargetDescs) [rset addAllocation:ctx.bMgTargetDescs];
        if (ctx.bMgDraftDescs) [rset addAllocation:ctx.bMgDraftDescs];
        if (ctx.bMgKvDescs) [rset addAllocation:ctx.bMgKvDescs];
        if (ctx.bMgH) [rset addAllocation:ctx.bMgH];
        if (ctx.bMgSub) [rset addAllocation:ctx.bMgSub];
        if (ctx.bMgXnBf) [rset addAllocation:ctx.bMgXnBf];
        if (ctx.bMgQ) [rset addAllocation:ctx.bMgQ];
        if (ctx.bMgK) [rset addAllocation:ctx.bMgK];
        if (ctx.bMgV) [rset addAllocation:ctx.bMgV];
        if (ctx.bMgGate) [rset addAllocation:ctx.bMgGate];
        if (ctx.bMgAttnBf) [rset addAllocation:ctx.bMgAttnBf];
        if (ctx.bMgFfnBf) [rset addAllocation:ctx.bMgFfnBf];
        if (ctx.bMgXt16A) [rset addAllocation:ctx.bMgXt16A];
        if (ctx.bMgXt16B) [rset addAllocation:ctx.bMgXt16B];
        if (ctx.bMgXSum) [rset addAllocation:ctx.bMgXSum];
        if (ctx.bMgXSumFfn) [rset addAllocation:ctx.bMgXSumFfn];
        if (ctx.bMgPartSal) [rset addAllocation:ctx.bMgPartSal];
        if (ctx.bMgSalLocks) [rset addAllocation:ctx.bMgSalLocks];
        if (ctx.bMgPartO) [rset addAllocation:ctx.bMgPartO];
        if (ctx.bMgPartML) [rset addAllocation:ctx.bMgPartML];
        if (ctx.bMgLogits) [rset addAllocation:ctx.bMgLogits];
        if (ctx.bMgArgPartV) [rset addAllocation:ctx.bMgArgPartV];
        if (ctx.bMgArgPartI) [rset addAllocation:ctx.bMgArgPartI];
        if (ctx.bMgArgOut) [rset addAllocation:ctx.bMgArgOut];
        if (ctx.bMgToks) [rset addAllocation:ctx.bMgToks];
        if (ctx.bMgPosBuf) [rset addAllocation:ctx.bMgPosBuf];
        if (ctx.bMgTreeMsk) [rset addAllocation:ctx.bMgTreeMsk];
        if (ctx.bMgParents) [rset addAllocation:ctx.bMgParents];
        if (ctx.bMgPathBuf) [rset addAllocation:ctx.bMgPathBuf];
        if (ctx.bMgHistToks) [rset addAllocation:ctx.bMgHistToks];
        if (ctx.bMgRowMap) [rset addAllocation:ctx.bMgRowMap];
        if (ctx.bMgTrace) [rset addAllocation:ctx.bMgTrace];
        if (ctx.bMgTraceGather) [rset addAllocation:ctx.bMgTraceGather];
        if (ctx.bMgDK) [rset addAllocation:ctx.bMgDK];
        if (ctx.bMgDV) [rset addAllocation:ctx.bMgDV];
        if (ctx.bMgDKBlk) [rset addAllocation:ctx.bMgDKBlk];
        if (ctx.bMgDVBlk) [rset addAllocation:ctx.bMgDVBlk];
        if (ctx.bMgDDyn) [rset addAllocation:ctx.bMgDDyn];
        if (ctx.bMgDXcBf) [rset addAllocation:ctx.bMgDXcBf];
        if (ctx.bMgDSelH) [rset addAllocation:ctx.bMgDSelH];
        if (ctx.bMgDTopV) [rset addAllocation:ctx.bMgDTopV];
        if (ctx.bMgDTopI) [rset addAllocation:ctx.bMgDTopI];
        if (ctx.bMgDToks) [rset addAllocation:ctx.bMgDToks];
        if (ctx.bMgDConvTmp) [rset addAllocation:ctx.bMgDConvTmp];

        [rset commit];
        [rset requestResidency];
        [ctx.queue addResidencySet:rset];
        ctx.residencySet = rset;
    }
}

static int gl_mg_can_use_tiled(GlimmerCtx *ctx)
{
    const char *no_tiled = getenv("MLXASM_NO_TILED_FQ4");
    if (no_tiled && atoi(no_tiled) != 0) return 0;
    if (!ctx.pMgRepackQ4 || !ctx.pCandC || !ctx.pCandCMulti || !ctx.pCandCGu ||
        !ctx.pCandCM16 || !ctx.pCandCM16Multi || !ctx.pCandCM16Gu ||
        !ctx.pMgQ4GemvM1 || !ctx.pMgQ4MultiM1 || !ctx.pMgQ4GuM1 ||
        !ctx.pMgPfM32 || !ctx.pMgMultiPfM32 || !ctx.pMgGuPfM32 ||
        !ctx.pMgCandAttnM1 || !ctx.pMgCandAttnM8Sal) {
        return 0;
    }
    if (ctx->desc.hidden_size != 6656u || ctx->desc.intermediate_size != 19968u ||
        ctx->desc.n_heads != 32u || ctx->desc.n_kv_heads != 2u || ctx->desc.head_dim != 128u ||
        ctx->desc.n_layers == 0u || ctx->desc.n_layers > 64u || (ctx->desc.vocab_size & 31u) != 0u) {
        return 0;
    }
    char qname[512];
    snprintf(qname, sizeof(qname), "%slayers.0.self_attn.q_proj.weight_packed", ctx->desc.prefix);
    const st_tensor_t *tq = st_find(&ctx->stTarget, qname);
    if (!tq || tq->dtype != ST_U8) return 0;
    if (ctx->hasDraft) {
        if (ctx->ddesc.n_layers != 5u || ctx->ddesc.hidden_size != 6656u ||
            ctx->ddesc.intermediate_size != 19968u || ctx->ddesc.n_heads != 32u ||
            ctx->ddesc.n_kv_heads != 8u || ctx->ddesc.head_dim != 128u ||
            ctx->ddesc.n_target_layers != 5u) {
            return 0;
        }
        if (!st_find(&ctx->stDraft, "fc.weight_packed")) return 0;
    }
    return 1;
}

static int gl_mg_load_tiled(GlimmerCtx *ctx, const gl_parsed_cfg_t *pc)
{
    uint32_t H = ctx->desc.hidden_size;
    uint32_t FF = ctx->desc.intermediate_size;
    uint32_t Qw = ctx->desc.n_heads * ctx->desc.head_dim;
    uint32_t KVw = ctx->desc.n_kv_heads * ctx->desc.head_dim;
    uint32_t V = ctx->desc.vocab_size;
    uint32_t nL = ctx->desc.n_layers;
    const char *pfx = ctx->desc.prefix;
    char tname[512];

    ctx.mgWeightBufs = [NSMutableArray arrayWithCapacity:(NSUInteger)(nL + 16u)];
    ctx.mgSlotKvBufs = [NSMutableArray arrayWithCapacity:GL_MAX_SLOTS];
    ctx.mgSlotDraftKvBufs = [NSMutableArray arrayWithCapacity:GL_MAX_SLOTS];
    for (int s = 0; s < GL_MAX_SLOTS; s++) {
        [ctx.mgSlotKvBufs addObject:[NSNull null]];
        [ctx.mgSlotDraftKvBufs addObject:[NSNull null]];
        ctx->mgSlotAlloc[s] = 0u;
        ctx->mgDraftCtxLen[s] = 0u;
    }

    ctx.bMgTargetDescs = [ctx.dev newBufferWithLength:(size_t)(nL * 8u + 4u) * sizeof(mg_linear_desc_t)
                                              options:MTLResourceStorageModeShared];
    ctx.bMgKvDescs = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * nL * sizeof(mg_kv_desc_t)
                                          options:MTLResourceStorageModeShared];
    if (!ctx.bMgTargetDescs || !ctx.bMgKvDescs) return -1;
    memset(ctx.bMgTargetDescs.contents, 0, ctx.bMgTargetDescs.length);
    memset(ctx.bMgKvDescs.contents, 0, ctx.bMgKvDescs.length);
    mg_linear_desc_t *tDescs = (mg_linear_desc_t *)ctx.bMgTargetDescs.contents;

    NSMutableArray *staging = [NSMutableArray array];
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];

    snprintf(tname, sizeof(tname), "%sembed_tokens.weight_packed", pfx);
    if (st_find(&ctx->stTarget, tname)) {
        ctx->mgEmbIsQ4 = 1;
        ctx.bMgEmbWp = mg_copy_tensor_private(ctx, &ctx->stTarget, tname, blit, staging, NULL);
        snprintf(tname, sizeof(tname), "%sembed_tokens.weight_scale", pfx);
        ctx.bMgEmbWs = mg_copy_tensor_private(ctx, &ctx->stTarget, tname, blit, staging, NULL);
        snprintf(tname, sizeof(tname), "%sembed_tokens.weight_offset", pfx);
        ctx.bMgEmbWo = mg_copy_tensor_private(ctx, &ctx->stTarget, tname, blit, staging, NULL);
        if (!ctx.bMgEmbWp || !ctx.bMgEmbWs || !ctx.bMgEmbWo) return -1;
    } else {
        ctx->mgEmbIsQ4 = 0;
        snprintf(tname, sizeof(tname), "%sembed_tokens.weight", pfx);
        ctx.bMgEmbWp = mg_copy_tensor_private(ctx, &ctx->stTarget, tname, blit, staging, NULL);
        if (!ctx.bMgEmbWp) return -1;
    }

    snprintf(tname, sizeof(tname), "%snorm.weight", pfx);
    ctx.finalNorm = mg_copy_bufref_private(ctx, &ctx->stTarget, tname, blit, staging);
    if (!ctx.finalNorm) return -1;

    const char *kv_q4_env = getenv("MLXASM_KV_Q4");
    ctx->mgKvQ4Global = (kv_q4_env && atoi(kv_q4_env) != 0) ? 1 : 0;

    ctx.layers = [NSMutableArray arrayWithCapacity:nL];
    uint64_t kv_off = 0ULL;
    for (uint32_t li = 0u; li < nL; li++) {
        GlimmerLayer *ly = [GlimmerLayer new];
        ly.isSliding = (pc->layer_is_sliding && li < pc->n_layer_types)
            ? pc->layer_is_sliding[li] : ((li % 4u != 3u) ? 1 : 0);
        if (pc->layer_rope_theta && li < pc->n_layer_rope_theta) ly.ropeTheta = pc->layer_rope_theta[li];
        else ly.ropeTheta = ly.isSliding ? ctx->desc.rope_theta : 0.0f;

        ly.draftTapSlot = -1;
        if (ctx->hasDraft) {
            for (uint32_t ti = 0u; ti < ctx->ddesc.n_target_layers; ti++) {
                if (ctx->ddesc.target_layer_ids[ti] == li) { ly.draftTapSlot = (int32_t)ti; break; }
            }
        }

        snprintf(tname, sizeof(tname), "%slayers.%u.input_layernorm.weight", pfx, li);
        ly.inputNorm = mg_copy_bufref_private(ctx, &ctx->stTarget, tname, blit, staging);
        snprintf(tname, sizeof(tname), "%slayers.%u.post_attention_layernorm.weight", pfx, li);
        ly.postAttnNorm = mg_copy_bufref_private(ctx, &ctx->stTarget, tname, blit, staging);
        snprintf(tname, sizeof(tname), "%slayers.%u.pre_feedforward_layernorm.weight", pfx, li);
        ly.preFfnNorm = mg_copy_bufref_private(ctx, &ctx->stTarget, tname, blit, staging);
        snprintf(tname, sizeof(tname), "%slayers.%u.post_feedforward_layernorm.weight", pfx, li);
        ly.postFfnNorm = mg_copy_bufref_private(ctx, &ctx->stTarget, tname, blit, staging);
        if (!ly.inputNorm || !ly.postAttnNorm || !ly.preFfnNorm || !ly.postFfnNorm) return -1;

        uint32_t cap = ly.isSliding ? 4096u : (ctx->maxCtx + 256u);
        uint64_t row_bytes = (!ly.isSliding && ctx->mgKvQ4Global) ? 160ULL : ((uint64_t)KVw * 2ULL);
        uint64_t plane_bytes = (uint64_t)cap * row_bytes;
        ctx->mgSlotKvCap[li] = cap;
        ctx->mgKvKOff[li] = mg_align256(kv_off);
        kv_off = ctx->mgKvKOff[li] + plane_bytes;
        ctx->mgKvVOff[li] = mg_align256(kv_off);
        kv_off = ctx->mgKvVOff[li] + plane_bytes;
        [ctx.layers addObject:ly];
    }
    ctx->mgSlotKvBytes = mg_align256(kv_off);
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    [staging removeAllObjects];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;

    uint64_t layer_slab_bytes =
        mg_q4_tiled_bytes(Qw, H, 0) + mg_q4_tiled_bytes(KVw, H, 0) + mg_q4_tiled_bytes(KVw, H, 0) +
        mg_q4_tiled_bytes(Qw, H, 0) + mg_q4_tiled_bytes(H, Qw, 0) +
        mg_q4_tiled_bytes(FF, H, 0) + mg_q4_tiled_bytes(FF, H, 0) + mg_q4_tiled_bytes(H, FF, 0);

    cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (uint32_t li = 0u; li < nL; li++) {
        id<MTLBuffer> slab = [ctx.dev newBufferWithLength:(NSUInteger)layer_slab_bytes options:MTLResourceStorageModePrivate];
        if (!slab) return -1;
        [ctx.mgWeightBufs addObject:slab];
        uint64_t off = 0ULL;
        uint32_t db = li * 8u;

        snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.q_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, Qw, H, slab, &off, tDescs, db + 0u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.k_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, KVw, H, slab, &off, tDescs, db + 1u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.v_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, KVw, H, slab, &off, tDescs, db + 2u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.gate_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, Qw, H, slab, &off, tDescs, db + 3u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.self_attn.o_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, H, Qw, slab, &off, tDescs, db + 4u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.mlp.gate_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, FF, H, slab, &off, tDescs, db + 5u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.mlp.up_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, FF, H, slab, &off, tDescs, db + 6u, staging) != 0) return -1;
        snprintf(tname, sizeof(tname), "%slayers.%u.mlp.down_proj", pfx, li);
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, tname, H, FF, slab, &off, tDescs, db + 7u, staging) != 0) return -1;

        if (((li + 1u) & 7u) == 0u) {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            [staging removeAllObjects];
            if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            cb = [ctx.queue commandBuffer];
            enc = [cb computeCommandEncoder];
        }
    }

    uint64_t lm_slab_bytes = mg_q4_tiled_bytes(V, H, 0);
    id<MTLBuffer> lmSlab = [ctx.dev newBufferWithLength:(NSUInteger)lm_slab_bytes options:MTLResourceStorageModePrivate];
    if (!lmSlab) return -1;
    [ctx.mgWeightBufs addObject:lmSlab];
    uint64_t lm_off = 0ULL;
    if (mg_enc_repack_fq4(ctx, enc, &ctx->stTarget, ctx->desc.head_prefix, V, H, lmSlab, &lm_off,
                          tDescs, nL * 8u, staging) != 0) return -1;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    [staging removeAllObjects];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;

    [ctx.targetShardBufs removeAllObjects];
    if (ctx->stTargetOpen) {
        st_model_close(&ctx->stTarget);
        ctx->stTargetOpen = 0;
    }

    if (ctx->hasDraft) {
        uint32_t dH = ctx->ddesc.hidden_size;
        uint32_t dQw = ctx->ddesc.n_heads * ctx->ddesc.head_dim;
        uint32_t dKVw = ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim;
        uint32_t dFF = ctx->ddesc.intermediate_size;
        uint32_t cgs = ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u;
        uint32_t dynW = 4u * (dH / cgs);
        uint32_t fcK = dH * ctx->ddesc.n_target_layers;

        ctx->mgDraftIsGs64 = 0;
        ctx.bMgDraftDescs = [ctx.dev newBufferWithLength:64u * sizeof(mg_linear_desc_t)
                                                 options:MTLResourceStorageModeShared];
        if (!ctx.bMgDraftDescs) return -1;
        memset(ctx.bMgDraftDescs.contents, 0, ctx.bMgDraftDescs.length);
        mg_linear_desc_t *dDescs = (mg_linear_desc_t *)ctx.bMgDraftDescs.contents;

        cb = [ctx.queue commandBuffer];
        blit = [cb blitCommandEncoder];
        ctx.draftHiddenNorm = mg_copy_bufref_private(ctx, &ctx->stDraft, "hidden_norm.weight", blit, staging);
        ctx.draftFinalNorm = mg_copy_bufref_private(ctx, &ctx->stDraft, "norm.weight", blit, staging);
        if (!ctx.draftHiddenNorm || !ctx.draftFinalNorm) return -1;

        if (st_find(&ctx->stDraft, "candidate_selector.hidden_projection.weight") &&
            st_find(&ctx->stDraft, "candidate_selector.predecessor_codebook") &&
            st_find(&ctx->stDraft, "candidate_selector.successor_codebook")) {
            GlimmerBufRef *hp = mg_copy_bufref_private(ctx, &ctx->stDraft, "candidate_selector.hidden_projection.weight", blit, staging);
            ctx.draftPredCb = mg_copy_bufref_private(ctx, &ctx->stDraft, "candidate_selector.predecessor_codebook", blit, staging);
            ctx.draftSuccCb = mg_copy_bufref_private(ctx, &ctx->stDraft, "candidate_selector.successor_codebook", blit, staging);
            if (!hp || !ctx.draftPredCb || !ctx.draftSuccCb) return -1;
            GlimmerLin *selLin = [GlimmerLin new];
            selLin.kind = GL_LIN_DENSE;
            selLin.wBuf = hp.buf;
            selLin.wOff = 0;
            selLin.N = ctx->ddesc.selector_rank;
            selLin.K = dH;
            selLin.dtype = hp.dtype;
            ctx.draftSelProj = selLin;
        }

        ctx.draftLayers = [NSMutableArray arrayWithCapacity:ctx->ddesc.n_layers];
        uint64_t dkv_off = 0ULL;
        for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
            GlimmerDraftLayer *dly = [GlimmerDraftLayer new];
            snprintf(tname, sizeof(tname), "layers.%u.input_layernorm.weight", dl);
            dly.inputNorm = mg_copy_bufref_private(ctx, &ctx->stDraft, tname, blit, staging);
            snprintf(tname, sizeof(tname), "layers.%u.post_attention_layernorm.weight", dl);
            dly.postAttnNorm = mg_copy_bufref_private(ctx, &ctx->stDraft, tname, blit, staging);
            snprintf(tname, sizeof(tname), "layers.%u.self_attn.q_norm.weight", dl);
            dly.qNorm = mg_copy_bufref_private(ctx, &ctx->stDraft, tname, blit, staging);
            snprintf(tname, sizeof(tname), "layers.%u.self_attn.k_norm.weight", dl);
            dly.kNorm = mg_copy_bufref_private(ctx, &ctx->stDraft, tname, blit, staging);
            snprintf(tname, sizeof(tname), "layers.%u.attention_conv.base_kernel", dl);
            dly.attnConvBase = mg_copy_bufref_private(ctx, &ctx->stDraft, tname, blit, staging);
            snprintf(tname, sizeof(tname), "layers.%u.mlp_conv.base_kernel", dl);
            dly.mlpConvBase = mg_copy_bufref_private(ctx, &ctx->stDraft, tname, blit, staging);
            if (!dly.inputNorm || !dly.postAttnNorm || !dly.qNorm || !dly.kNorm ||
                !dly.attnConvBase || !dly.mlpConvBase) return -1;
            [ctx.draftLayers addObject:dly];

            uint64_t ring_bytes = 2048ULL * (uint64_t)dKVw * 2ULL;
            ctx->mgDraftKvKOff[dl] = mg_align256(dkv_off);
            dkv_off = ctx->mgDraftKvKOff[dl] + ring_bytes;
            ctx->mgDraftKvVOff[dl] = mg_align256(dkv_off);
            dkv_off = ctx->mgDraftKvVOff[dl] + ring_bytes;
        }
        ctx->mgSlotDraftKvBytes = mg_align256(dkv_off);
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        [staging removeAllObjects];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;

        uint64_t fc_bytes = mg_q4_tiled_bytes(dH, fcK, 0);
        uint64_t dl_bytes =
            mg_q4_tiled_bytes(dQw, dH, 0) + mg_q4_tiled_bytes(dKVw, dH, 0) + mg_q4_tiled_bytes(dKVw, dH, 0) +
            mg_q4_tiled_bytes(dH, dQw, 0) + mg_q4_tiled_bytes(dFF, dH, 0) + mg_q4_tiled_bytes(dFF, dH, 0) +
            mg_q4_tiled_bytes(dH, dFF, 0) + mg_q4_tiled_bytes(dynW, dH, 1) * 2ULL;

        cb = [ctx.queue commandBuffer];
        enc = [cb computeCommandEncoder];

        id<MTLBuffer> fcSlab = [ctx.dev newBufferWithLength:(NSUInteger)fc_bytes options:MTLResourceStorageModePrivate];
        if (!fcSlab) return -1;
        [ctx.mgWeightBufs addObject:fcSlab];
        uint64_t fc_off = 0ULL;
        if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, "fc", dH, fcK, fcSlab, &fc_off,
                              dDescs, 40u, staging) != 0) return -1;

        for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
            id<MTLBuffer> dSlab = [ctx.dev newBufferWithLength:(NSUInteger)dl_bytes options:MTLResourceStorageModePrivate];
            if (!dSlab) return -1;
            [ctx.mgWeightBufs addObject:dSlab];
            uint64_t off = 0ULL;
            uint32_t db = dl * 8u;

            snprintf(tname, sizeof(tname), "layers.%u.self_attn.q_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dQw, dH, dSlab, &off, dDescs, db + 0u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.self_attn.k_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dKVw, dH, dSlab, &off, dDescs, db + 1u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.self_attn.v_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dKVw, dH, dSlab, &off, dDescs, db + 2u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.self_attn.o_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dH, dQw, dSlab, &off, dDescs, db + 3u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.mlp.gate_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dFF, dH, dSlab, &off, dDescs, db + 4u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.mlp.up_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dFF, dH, dSlab, &off, dDescs, db + 5u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.mlp.down_proj", dl);
            if (mg_enc_repack_fq4(ctx, enc, &ctx->stDraft, tname, dH, dFF, dSlab, &off, dDescs, db + 6u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.attention_conv.kernel_projection", dl);
            if (mg_enc_quant_bf16_gs64(ctx, enc, &ctx->stDraft, tname, dynW, dH, dSlab, &off, dDescs, 41u + dl * 2u, staging) != 0) return -1;
            snprintf(tname, sizeof(tname), "layers.%u.mlp_conv.kernel_projection", dl);
            if (mg_enc_quant_bf16_gs64(ctx, enc, &ctx->stDraft, tname, dynW, dH, dSlab, &off, dDescs, 42u + dl * 2u, staging) != 0) return -1;
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        [staging removeAllObjects];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;

        [ctx.draftShardBufs removeAllObjects];
        if (ctx->stDraftOpen) {
            st_model_close(&ctx->stDraft);
            ctx->stDraftOpen = 0;
        }
    }

    uint64_t rec_ws = (uint64_t)[ctx.dev recommendedMaxWorkingSetSize];
    ctx->mgLargeGpu = (rec_ws >= (48ULL << 30)) ? 1 : 0;
    {
        const char *e8r = getenv("MLXASM_ATTN_8ROW");
        const char *eba = getenv("MLXASM_BATCH_ATTN");
        const char *efa = getenv("MLXASM_FUSED_ARGMAX");
        const char *en3 = getenv("MLXASM_CANDC_N32");
        const char *ec16 = getenv("MLXASM_CANDC_C16");
        const char *ead = getenv("MLXASM_DRAFT_ADAPTIVE");
        const char *edk = getenv("MLXASM_DRAFT_K");
        const char *erf = getenv("MLXASM_ROOFLINE");
        ctx->mgUse8RowMma     = (ctx.pMgCandAttn8RowMma && e8r && atoi(e8r) != 0) ? 1 : 0;
        ctx->mgUseBatchAttn   = (ctx.pMgQkRopeKvBatch && ctx.pMgCandAttnM1Batch && (!eba || atoi(eba) != 0)) ? 1 : 0;
        ctx->mgUseFusedArgmax = (!efa || atoi(efa) != 0) ? 1 : 0;
        ctx->mgUseCandCN32    = (ctx.pCandCN32 && ctx.pCandCMultiN32 && (en3 ? (atoi(en3) != 0) : ctx->mgLargeGpu)) ? 1 : 0;
        ctx->mgUseCandCC16    = (ctx.pCandCSingleC16Ks4 && ctx.pCandCM16SingleC16Ks4 &&
                                 ctx.pCandCMultiC16Ks4 && ctx.pCandCM16MultiC16Ks4 &&
                                 ctx.pCandCGuC16Ks4 && ctx.pCandCM16GuC16Ks4 &&
                                 (ec16 ? (atoi(ec16) != 0) : ctx->mgLargeGpu)) ? 1 : 0;
        ctx->mgDraftAdaptive  = (!ead || atoi(ead) != 0) ? 1 : 0;
        ctx->mgDraftKOv       = (edk && atoi(edk) >= 2) ? (uint32_t)atoi(edk) : 0u;
        ctx->mgRoofline       = (erf && atoi(erf) != 0) ? atoi(erf) : 0;
    }
    ctx->mgMaxChunk = ctx->mgLargeGpu ? 1024u : 512u;
    uint32_t mc = ctx->mgMaxChunk;
    uint32_t decCap = 16u;
    MTLResourceOptions priv = MTLResourceStorageModePrivate;
    MTLResourceOptions shrd = MTLResourceStorageModeShared;

    ctx.bMgH        = [ctx.dev newBufferWithLength:(size_t)mc * H * 4u options:priv];
    ctx.bMgSub      = [ctx.dev newBufferWithLength:(size_t)mc * H * 4u options:priv];
    ctx.bMgXnBf     = [ctx.dev newBufferWithLength:(size_t)mc * H * 2u options:priv];
    ctx.bMgQ        = [ctx.dev newBufferWithLength:(size_t)mc * Qw * 4u options:priv];
    ctx.bMgK        = [ctx.dev newBufferWithLength:(size_t)mc * KVw * 4u options:priv];
    ctx.bMgV        = [ctx.dev newBufferWithLength:(size_t)mc * KVw * 4u options:priv];
    ctx.bMgGate     = [ctx.dev newBufferWithLength:(size_t)mc * Qw * 4u options:priv];
    ctx.bMgAttnBf   = [ctx.dev newBufferWithLength:(size_t)mc * Qw * 2u options:priv];
    ctx.bMgFfnBf    = [ctx.dev newBufferWithLength:(size_t)mc * FF * 2u options:priv];
    ctx.bMgXt16A    = [ctx.dev newBufferWithLength:1064960u options:priv];
    ctx.bMgXt16B    = [ctx.dev newBufferWithLength:638976u options:priv];
    ctx.bMgXSum     = [ctx.dev newBufferWithLength:(size_t)mc * 520u * 4u options:priv];
    size_t xsum_ffn_elems = ((size_t)mc * 640u > (size_t)16u * 1280u) ? ((size_t)mc * 640u) : ((size_t)16u * 1280u);
    ctx.bMgXSumFfn  = [ctx.dev newBufferWithLength:xsum_ffn_elems * 4u options:priv];
    ctx.bMgPartSal  = [ctx.dev newBufferWithLength:33554432u options:priv];
    ctx.bMgSalLocks = [ctx.dev newBufferWithLength:32768u options:priv];
    ctx.bMgPartO    = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 8388608u options:priv];
    ctx.bMgPartML   = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 262144u options:priv];
    ctx.bMgLogits   = [ctx.dev newBufferWithLength:(size_t)decCap * V * 4u options:shrd];
    ctx.bMgArgPartV = [ctx.dev newBufferWithLength:(size_t)decCap * 8192u * 4u options:priv];
    ctx.bMgArgPartI = [ctx.dev newBufferWithLength:(size_t)decCap * 8192u * 4u options:priv];
    ctx.bMgArgOut   = [ctx.dev newBufferWithLength:(size_t)decCap * 4u options:shrd];
    size_t tok_cap = (ctx->maxCtx > mc) ? (size_t)ctx->maxCtx : (size_t)mc;
    ctx.bMgToks     = [ctx.dev newBufferWithLength:tok_cap * 4u options:shrd];
    ctx.bMgPosBuf   = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 64u options:shrd];
    ctx.bMgTreeMsk  = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 64u options:shrd];
    ctx.bMgParents  = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 64u options:shrd];
    ctx.bMgPathBuf  = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 64u options:shrd];
    ctx.bMgHistToks = [ctx.dev newBufferWithLength:(size_t)GL_MAX_SLOTS * 64u options:shrd];
    ctx.bMgRowMap   = [ctx.dev newBufferWithLength:(size_t)mc * 4u options:shrd];

    if (!ctx.bMgH || !ctx.bMgSub || !ctx.bMgXnBf || !ctx.bMgQ || !ctx.bMgK || !ctx.bMgV ||
        !ctx.bMgGate || !ctx.bMgAttnBf || !ctx.bMgFfnBf || !ctx.bMgXt16A || !ctx.bMgXt16B ||
        !ctx.bMgXSum || !ctx.bMgXSumFfn || !ctx.bMgPartSal || !ctx.bMgSalLocks ||
        !ctx.bMgPartO || !ctx.bMgPartML || !ctx.bMgLogits || !ctx.bMgArgPartV || !ctx.bMgArgPartI ||
        !ctx.bMgArgOut || !ctx.bMgToks || !ctx.bMgPosBuf || !ctx.bMgTreeMsk || !ctx.bMgParents ||
        !ctx.bMgPathBuf || !ctx.bMgHistToks || !ctx.bMgRowMap) {
        return -1;
    }

    if (ctx->hasDraft) {
        size_t tr_bytes = (size_t)(mc + 64u) * 5u * H * 2u;
        ctx.bMgTrace       = [ctx.dev newBufferWithLength:tr_bytes options:priv];
        ctx.bMgTraceGather = [ctx.dev newBufferWithLength:tr_bytes options:priv];
        ctx.bMgDK          = [ctx.dev newBufferWithLength:(size_t)mc * 1024u * 4u options:priv];
        ctx.bMgDV          = [ctx.dev newBufferWithLength:(size_t)mc * 1024u * 4u options:priv];
        ctx.bMgDKBlk       = [ctx.dev newBufferWithLength:(size_t)decCap * 1024u * 2u options:priv];
        ctx.bMgDVBlk       = [ctx.dev newBufferWithLength:(size_t)decCap * 1024u * 2u options:priv];
        ctx.bMgDDyn        = [ctx.dev newBufferWithLength:(size_t)decCap * 1664u * 4u options:priv];
        ctx.bMgDXcBf       = [ctx.dev newBufferWithLength:(size_t)decCap * H * 2u options:priv];
        ctx.bMgDSelH       = [ctx.dev newBufferWithLength:(size_t)decCap * 256u * 4u options:priv];
        ctx.bMgDTopV       = [ctx.dev newBufferWithLength:(size_t)decCap * 16u * 4u options:priv];
        ctx.bMgDTopI       = [ctx.dev newBufferWithLength:(size_t)decCap * 16u * 4u options:priv];
        ctx.bMgDToks       = [ctx.dev newBufferWithLength:(size_t)decCap * 4u options:shrd];
        ctx.bMgDConvTmp    = [ctx.dev newBufferWithLength:(size_t)decCap * H * 4u options:priv];
        if (!ctx.bMgTrace || !ctx.bMgTraceGather || !ctx.bMgDK || !ctx.bMgDV || !ctx.bMgDKBlk ||
            !ctx.bMgDVBlk || !ctx.bMgDDyn || !ctx.bMgDXcBf || !ctx.bMgDSelH || !ctx.bMgDTopV ||
            !ctx.bMgDTopI || !ctx.bMgDToks || !ctx.bMgDConvTmp) {
            return -1;
        }
    }

    memset(ctx.bMgPosBuf.contents, 0, ctx.bMgPosBuf.length);
    memset(ctx.bMgTreeMsk.contents, 0, ctx.bMgTreeMsk.length);
    memset(ctx.bMgParents.contents, 0, ctx.bMgParents.length);
    memset(ctx.bMgPathBuf.contents, 0, ctx.bMgPathBuf.length);
    memset(ctx.bMgHistToks.contents, 0, ctx.bMgHistToks.length);

    cb = [ctx.queue commandBuffer];
    blit = [cb blitCommandEncoder];
    [blit fillBuffer:ctx.bMgSalLocks range:NSMakeRange(0, ctx.bMgSalLocks.length) value:0];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -1;

    NSUInteger wcnt = ctx.mgWeightBufs.count;
    ctx->mgWeightRes = (id<MTLResource> __unsafe_unretained *)calloc(wcnt > 0 ? wcnt : 1, sizeof(id<MTLResource>));
    if (!ctx->mgWeightRes) return -1;
    for (NSUInteger i = 0; i < wcnt; i++) {
        ctx->mgWeightRes[i] = ctx.mgWeightBufs[i];
    }
    ctx->mgWeightResCount = wcnt;

    if (gl_mg_ensure_slot(ctx, 0u) != 0) return -1;

    ctx->useTiledFq4 = 1;
    const char *no_tree = getenv("MLXASM_NO_TREE");
    ctx->mgUseTree = (ctx->hasDraft && (!no_tree || atoi(no_tree) == 0)) ? 1 : 0;
    snprintf(ctx->quantName, sizeof(ctx->quantName), "Meta-FQ4-g256");
    ctx->draftCommonVocab = 0u;
    gl_mg_residency_init(ctx);
    return 0;
}

static void mg_enc_embed(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> tokBuf, uint64_t tokOff, uint32_t M, uint32_t normFlag)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = ctx->desc.hidden_size;
    p.u[2] = normFlag;
    p.u[3] = mg_f2u(ctx->desc.rms_norm_eps);
    if (ctx->mgEmbIsQ4) {
        [enc setComputePipelineState:ctx.pMgEmbedQ4];
        [enc setBuffer:tokBuf offset:(NSUInteger)tokOff atIndex:0];
        [enc setBuffer:ctx.bMgEmbWp offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgEmbWs offset:0 atIndex:2];
        [enc setBuffer:ctx.bMgEmbWo offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:ctx.pMgEmbedBf16];
        [enc setBuffer:tokBuf offset:(NSUInteger)tokOff atIndex:0];
        [enc setBuffer:ctx.bMgEmbWp offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
}

static inline int mg_use_m4_dec(GlimmerCtx *ctx, uint32_t M)
{
    if (M >= 2u && M <= 8u) return ctx->hasMgMetal4Dec8;
    if (M >= 9u && M <= 16u) return ctx->hasMgMetal4Dec16;
    return 0;
}

static inline int mg_use_c16_ks4(GlimmerCtx *ctx, uint32_t M, int isGs64)
{
    return (ctx->mgUseCandCC16 && !isGs64 && !mg_use_m4_dec(ctx, M) && M >= 2u && M <= 16u);
}

static void mg_enc_rmsnorm(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                           id<MTLBuffer> srcBuf, uint64_t srcOff, GlimmerBufRef *wRef,
                           uint32_t M, float eps, uint32_t centered, uint32_t writeF32, uint32_t gs64Mode)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = ctx->desc.hidden_size;
    p.u[2] = mg_f2u(eps);
    p.u[3] = centered;
    p.u[4] = writeF32;
    p.u[6] = gs64Mode;
    p.u[7] = mg_use_m4_dec(ctx, M) ? 1u : 0u;
    [enc setComputePipelineState:ctx.pMgRmsNormBf16];
    [enc setBuffer:srcBuf offset:(NSUInteger)srcOff atIndex:0];
    [enc setBuffer:wRef.buf offset:(NSUInteger)wRef.off atIndex:1];
    [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:2];
    [enc setBuffer:ctx.bMgSub offset:0 atIndex:3];
    [enc setBuffer:ctx.bMgXSum offset:0 atIndex:4];
    [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(1024u, 1u, 1u)];
}

static void mg_enc_post_res_prenorm(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                    GlimmerBufRef *wPost, GlimmerBufRef *wNext,
                                    uint32_t M, uint32_t centered2, uint32_t doNext, uint32_t traceSlot)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = ctx->desc.hidden_size;
    p.u[2] = mg_f2u(ctx->desc.post_norm_eps);
    p.u[3] = mg_f2u(ctx->desc.rms_norm_eps);
    p.u[4] = 1u;
    p.u[5] = centered2;
    p.u[6] = doNext;
    p.u[7] = traceSlot;
    p.u[8] = 0u;
    p.u[9] = 1u;
    int use_v4 = (M >= 2u && M <= 16u && ctx->desc.hidden_size == 6656u);
    int m4_dec = mg_use_m4_dec(ctx, M);
    p.u[10] = (use_v4 && !m4_dec) ? 1u : 0u;
    p.u[11] = 0u;
    p.u[12] = m4_dec ? 1u : 0u;

    id<MTLBuffer> trBuf = ctx.bMgTrace ? ctx.bMgTrace : ctx.bMgXnBf;
    [enc setComputePipelineState:(use_v4 ? ctx.pMgPostResPreNormV4 : ctx.pMgPostResPreNorm)];
    [enc setBuffer:ctx.bMgH offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgSub offset:0 atIndex:1];
    [enc setBuffer:wPost.buf offset:(NSUInteger)wPost.off atIndex:2];
    [enc setBuffer:wNext.buf offset:(NSUInteger)wNext.off atIndex:3];
    [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:4];
    [enc setBuffer:trBuf offset:0 atIndex:5];
    [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
    [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:7];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(use_v4 ? 256u : 1024u, 1u, 1u)];
}

static void mg_enc_bf16_group_sum(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                  id<MTLBuffer> xBuf, uint64_t xOff, id<MTLBuffer> xsBuf,
                                  uint32_t M, uint32_t K, uint32_t gs64Mode)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = K;
    p.u[2] = gs64Mode;
    [enc setComputePipelineState:ctx.pMgBf16GroupSum];
    [enc setBuffer:xBuf offset:(NSUInteger)xOff atIndex:0];
    [enc setBuffer:xsBuf offset:0 atIndex:1];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(K >> 8u, M, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void mg_enc_q4_single(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> descBuf, uint32_t descIdx, int isGs64,
                             id<MTLBuffer> xBfBuf, uint64_t xBfOff,
                             id<MTLBuffer> xT16Buf, id<MTLBuffer> xSumBuf, uint32_t xsumS64,
                             id<MTLBuffer> yBuf, uint64_t yOff,
                             uint32_t M, uint32_t N, uint32_t K, uint32_t applySoftcap, uint32_t skOv)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = N;
    p.u[2] = K;
    p.u[3] = descIdx;
    p.u[4] = applySoftcap;
    p.u[5] = mg_f2u((float)ctx->desc.output_multiplier);
    p.u[6] = mg_f2u(ctx->desc.logit_softcap);
    p.u[7] = xsumS64;

    if (M == 1u) {
        uint32_t sk = skOv ? skOv : ((K >= 16384u) ? 4u : 2u);
        p.u[8] = sk;
        if (ctx->hasMgMetal4M1 && !isGs64) {
            [enc setComputePipelineState:ctx.pMgM4DecM1];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBuffer:ctx.bMgPartSal offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, 1u, sk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (ctx->mgLargeGpu && ctx.pMgQ4GemvM1NoSal && (N & 3u) == 0u) {
            [enc setComputePipelineState:ctx.pMgQ4GemvM1NoSal];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:ctx.pMgQ4GemvM1];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBuffer:ctx.bMgPartSal offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, sk, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else if (M <= 16u) {
        if (mg_use_m4_dec(ctx, M)) {
            if (ctx->hasMgMetal4NoSal && !isGs64 && !applySoftcap && skOv != 1u && N <= 32768u) {
                int use_n64_ks4 = (K >= 16384u || K < 2048u);
                id<MTLComputePipelineState> pso;
                if (M <= 8u) {
                    pso = use_n64_ks4 ? ctx.pMgM4DecNoSalN64Ks4M8 : ctx.pMgM4DecNoSalN32Ks8M8;
                } else {
                    pso = use_n64_ks4 ? ctx.pMgM4DecNoSalN64Ks4M16 : ctx.pMgM4DecNoSalN32Ks8M16;
                }
                uint32_t gx = use_n64_ks4 ? ((N + 63u) >> 6u) : (N >> 5u);
                uint32_t tpg = use_n64_ks4 ? 128u : 256u;
                [enc setComputePipelineState:pso];
                [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
                [enc setBuffer:descBuf offset:0 atIndex:1];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
                [enc setBuffer:xSumBuf offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
            } else {
                int use_n64 = (!isGs64 && (K >= 16384u || applySoftcap != 0u));
                uint32_t sk = skOv ? skOv : ((M <= 8u) ? (K >= 16384u ? 8u : 4u) : (K >= 16384u ? 4u : 2u));
                p.u[8] = sk;
                id<MTLComputePipelineState> pso;
                if (M <= 8u) {
                    pso = isGs64 ? ctx.pMgM4DecGs64M8 : (use_n64 ? ctx.pMgM4DecN64M8 : ctx.pMgM4DecM8);
                } else {
                    pso = isGs64 ? ctx.pMgM4DecGs64M16 : (use_n64 ? ctx.pMgM4DecN64M16 : ctx.pMgM4DecM16);
                }
                uint32_t gx = use_n64 ? ((N + 63u) >> 6u) : (N >> 5u);
                [enc setComputePipelineState:pso];
                [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
                [enc setBuffer:descBuf offset:0 atIndex:1];
                [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
                [enc setBuffer:xSumBuf offset:0 atIndex:3];
                [enc setBuffer:ctx.bMgPartSal offset:0 atIndex:4];
                [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, sk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (mg_use_c16_ks4(ctx, M, isGs64) && !applySoftcap && skOv != 1u &&
                   N <= 32768u && (N & 15u) == 0u && K >= 1024u && K < 16384u) {
            [enc setComputePipelineState:(M <= 8u ? ctx.pCandCSingleC16Ks4 : ctx.pCandCM16SingleC16Ks4)];
            [enc setBuffer:xT16Buf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBuffer:xSumBuf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            int use_n32 = (M <= 8u && ctx->mgUseCandCN32 && !applySoftcap && N <= 16384u);
            uint32_t sk = skOv ? skOv : ((K == 19968u && ctx->mgLargeGpu && (use_n32 || M >= 9u)) ? 13u
                        : ((K >= 16384u || N <= 2048u) ? 8u : 4u));
            p.u[8] = sk;
            id<MTLComputePipelineState> pso;
            if (M <= 8u) {
                pso = use_n32
                    ? (isGs64 ? ctx.pCandCGs64N32 : ctx.pCandCN32)
                    : (isGs64 ? ctx.pCandCGs64 : ctx.pCandC);
            } else {
                pso = isGs64 ? ctx.pCandCM16Gs64 : ctx.pCandCM16;
            }
            uint32_t gx = (M <= 8u && !use_n32) ? ((N + 63u) >> 6u) : ((N + 31u) >> 5u);
            [enc setComputePipelineState:pso];
            [enc setBuffer:xT16Buf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBuffer:xSumBuf offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgPartSal offset:0 atIndex:4];
            [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, sk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else if (ctx->hasMgMetal4 && !isGs64) {
        if (M >= 96u && !applySoftcap && (N & 63u) == 0u) {
            p.u[7] = 0u;
            p.u[8] = 0u;
            [enc setComputePipelineState:ctx.pMgM4StagedGemmM128N64];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 6u, (M + 127u) >> 7u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (M >= 33u && !applySoftcap && (N & 63u) == 0u) {
            p.u[7] = 0u;
            p.u[8] = 0u;
            [enc setComputePipelineState:ctx.pMgM4StagedGemmM64N64];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 6u, (M + 63u) >> 6u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (M >= 64u && !applySoftcap) {
            p.u[7] = 0u;
            p.u[8] = 0u;
            [enc setComputePipelineState:ctx.pMgM4StagedGemmM64];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, (M + 63u) >> 6u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            p.u[7] = 0u;
            int use64 = (M >= 48u);
            [enc setComputePipelineState:(use64 ? ctx.pMgM4GemmM64 : ctx.pMgM4GemmM32)];
            [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
            [enc setBuffer:xSumBuf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, use64 ? ((M + 63u) >> 6u) : ((M + 31u) >> 5u), 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else {
        id<MTLComputePipelineState> pso = isGs64 ? ctx.pMgPfM32Gs64 : ctx.pMgPfM32;
        [enc setComputePipelineState:pso];
        [enc setBuffer:xBfBuf offset:(NSUInteger)xBfOff atIndex:0];
        [enc setBuffer:descBuf offset:0 atIndex:1];
        [enc setBuffer:yBuf offset:(NSUInteger)yOff atIndex:2];
        [enc setBuffer:xSumBuf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

static void mg_enc_q4_multi(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> descBuf, uint32_t descBase, int isGs64,
                            uint32_t nProjs, uint32_t totN,
                            id<MTLBuffer> xBfBuf, id<MTLBuffer> xT16Buf,
                            id<MTLBuffer> y0, uint64_t y0Off, id<MTLBuffer> y1, uint64_t y1Off,
                            id<MTLBuffer> y2, uint64_t y2Off, id<MTLBuffer> y3, uint64_t y3Off,
                            uint64_t salOff, uint64_t lockOff, uint32_t M, uint32_t K, uint32_t sk)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = K;
    p.u[2] = nProjs;
    p.u[3] = descBase;
    p.u[4] = sk;

    if (M == 1u) {
        if (ctx->hasMgMetal4M1 && !isGs64) {
            [enc setComputePipelineState:ctx.pMgM4MultiDecM1];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBuffer:ctx.bMgPartSal offset:(NSUInteger)salOff atIndex:6];
            [enc setBuffer:ctx.bMgSalLocks offset:(NSUInteger)lockOff atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 5u, 1u, sk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (ctx->mgLargeGpu && ctx.pMgQ4MultiM1NoSal && (totN & 3u) == 0u) {
            [enc setComputePipelineState:ctx.pMgQ4MultiM1NoSal];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:ctx.pMgQ4MultiM1];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBuffer:ctx.bMgPartSal offset:(NSUInteger)salOff atIndex:6];
            [enc setBuffer:ctx.bMgSalLocks offset:(NSUInteger)lockOff atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 5u, sk, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else if (M <= 16u) {
        if (mg_use_m4_dec(ctx, M) && !isGs64) {
            if (ctx->hasMgMetal4NoSal && K >= 1024u) {
                int use_ks8 = (M > 8u && K >= 2048u);
                id<MTLComputePipelineState> pso = (M <= 8u)
                    ? ctx.pMgM4MultiDecNoSalKs4M8
                    : (use_ks8 ? ctx.pMgM4MultiDecNoSalKs8M16 : ctx.pMgM4MultiDecNoSalKs4M16);
                uint32_t tpg = use_ks8 ? 256u : 128u;
                [enc setComputePipelineState:pso];
                [enc setBuffer:xBfBuf offset:0 atIndex:0];
                [enc setBuffer:descBuf offset:0 atIndex:1];
                [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
                [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
                [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
                [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
                [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(totN >> 5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
            } else {
                [enc setComputePipelineState:(M <= 8u ? ctx.pMgM4MultiDecM8 : ctx.pMgM4MultiDecM16)];
                [enc setBuffer:xBfBuf offset:0 atIndex:0];
                [enc setBuffer:descBuf offset:0 atIndex:1];
                [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
                [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
                [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
                [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
                [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
                [enc setBuffer:ctx.bMgPartSal offset:(NSUInteger)salOff atIndex:7];
                [enc setBuffer:ctx.bMgSalLocks offset:(NSUInteger)lockOff atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(totN >> 5u, 1u, sk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (mg_use_c16_ks4(ctx, M, isGs64) && (totN & 15u) == 0u && K >= 1024u) {
            [enc setComputePipelineState:(M <= 8u ? ctx.pCandCMultiC16Ks4 : ctx.pCandCM16MultiC16Ks4)];
            [enc setBuffer:xT16Buf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            int use_n32 = (M <= 8u && ctx->mgUseCandCN32 && !isGs64 && totN >= 4096u);
            uint32_t sk_use = (use_n32 && ctx->mgLargeGpu && K == 6656u && sk == 4u) ? 8u : sk;
            p.u[4] = sk_use;
            id<MTLComputePipelineState> pso;
            if (M <= 8u) {
                pso = use_n32
                    ? (isGs64 ? ctx.pCandCMultiGs64N32 : ctx.pCandCMultiN32)
                    : (isGs64 ? ctx.pCandCMultiGs64 : ctx.pCandCMulti);
            } else {
                pso = isGs64 ? ctx.pCandCM16MultiGs64 : ctx.pCandCM16Multi;
            }
            uint32_t gx = (M <= 8u && !use_n32) ? (totN >> 6u) : (totN >> 5u);
            [enc setComputePipelineState:pso];
            [enc setBuffer:xT16Buf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
            [enc setBuffer:ctx.bMgPartSal offset:(NSUInteger)salOff atIndex:7];
            [enc setBuffer:ctx.bMgSalLocks offset:(NSUInteger)lockOff atIndex:8];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, sk_use) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else if (ctx->hasMgMetal4 && !isGs64) {
        int all_n64 = (descBuf.contents != NULL);
        if (all_n64) {
            const mg_linear_desc_t *ds = (const mg_linear_desc_t *)descBuf.contents;
            for (uint32_t pi = 0u; pi < nProjs; pi++) {
                if ((ds[descBase + pi].N & 63u) != 0u) { all_n64 = 0; break; }
            }
        }
        if (M >= 96u && all_n64) {
            [enc setComputePipelineState:ctx.pMgM4StagedMultiM128N64];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 6u, (M + 127u) >> 7u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (M >= 33u && all_n64) {
            [enc setComputePipelineState:ctx.pMgM4StagedMultiM64N64];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 6u, (M + 63u) >> 6u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (M >= 64u) {
            [enc setComputePipelineState:ctx.pMgM4StagedMultiM64];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 5u, (M + 63u) >> 6u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            int use64 = (M >= 48u);
            [enc setComputePipelineState:(use64 ? ctx.pMgM4MultiM64 : ctx.pMgM4MultiM32)];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
            [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
            [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
            [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 5u, use64 ? ((M + 63u) >> 6u) : ((M + 31u) >> 5u), 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else {
        id<MTLComputePipelineState> pso = isGs64 ? ctx.pMgMultiPfM32Gs64 : ctx.pMgMultiPfM32;
        [enc setComputePipelineState:pso];
        [enc setBuffer:xBfBuf offset:0 atIndex:0];
        [enc setBuffer:descBuf offset:0 atIndex:1];
        [enc setBuffer:y0 offset:(NSUInteger)y0Off atIndex:2];
        [enc setBuffer:y1 offset:(NSUInteger)y1Off atIndex:3];
        [enc setBuffer:y2 offset:(NSUInteger)y2Off atIndex:4];
        [enc setBuffer:y3 offset:(NSUInteger)y3Off atIndex:5];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((totN + 63u) >> 6u, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
}

static void mg_enc_q4_gu(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> descBuf, uint32_t descBase, int isGs64,
                         id<MTLBuffer> xBfBuf, uint32_t M, uint32_t N, uint32_t K)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = N;
    p.u[2] = K;
    p.u[3] = descBase;

    if (M == 1u) {
        if (ctx->hasMgMetal4M1 && !isGs64) {
            [enc setComputePipelineState:ctx.pMgM4GuDecM1];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (ctx->mgLargeGpu && ctx.pMgQ4GuM1NoSal && (N & 3u) == 0u) {
            [enc setComputePipelineState:ctx.pMgQ4GuM1NoSal];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            p.u[4] = 1u;
            [enc setComputePipelineState:ctx.pMgQ4GuM1];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgPartSal offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else if (M <= 16u) {
        if (mg_use_m4_dec(ctx, M) && !isGs64) {
            id<MTLComputePipelineState> pso = (M <= 8u)
                ? ctx.pMgM4GuDecM8
                : (ctx->hasMgMetal4NoSal && K >= 1024u ? ctx.pMgM4GuDecNoSalKs4M16 : ctx.pMgM4GuDecM16);
            [enc setComputePipelineState:pso];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgXSumFfn offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (mg_use_c16_ks4(ctx, M, isGs64) && (N & 15u) == 0u && K >= 1024u) {
            [enc setComputePipelineState:(M <= 8u ? ctx.pCandCGuC16Ks4 : ctx.pCandCM16GuC16Ks4)];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgXSumFfn offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgXt16B offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (ctx.pMgReduceXSum16) {
                gl_enc_barrier(enc);
                mg_params_t rp;
                memset(&rp, 0, sizeof(rp));
                rp.u[0] = M;
                rp.u[1] = N >> 8u;
                [enc setComputePipelineState:ctx.pMgReduceXSum16];
                [enc setBuffer:ctx.bMgXSumFfn offset:0 atIndex:0];
                [enc setBuffer:ctx.bMgXSum offset:0 atIndex:1];
                [enc setBytes:&rp length:sizeof(rp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(((N >> 8u) + 7u) >> 3u, M, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else {
            id<MTLComputePipelineState> pso = (M <= 8u)
                ? (isGs64 ? ctx.pCandCGuGs64 : ctx.pCandCGu)
                : (isGs64 ? ctx.pCandCM16GuGs64 : ctx.pCandCM16Gu);
            uint32_t tpg = isGs64 ? 256u : 512u;
            [enc setComputePipelineState:pso];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgXSumFfn offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgXt16B offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
        }
    } else if (ctx->hasMgMetal4 && !isGs64) {
        if (M >= 96u) {
            [enc setComputePipelineState:ctx.pMgM4StagedGuM128];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, (M + 127u) >> 7u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (M >= 33u) {
            [enc setComputePipelineState:ctx.pMgM4StagedGuM64];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, (M + 63u) >> 6u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:ctx.pMgM4GuM32];
            [enc setBuffer:xBfBuf offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            gl_enc_barrier(enc);
            mg_enc_bf16_group_sum(ctx, enc, ctx.bMgFfnBf, 0ULL, ctx.bMgXSumFfn, M, N, 0u);
        }
    } else {
        id<MTLComputePipelineState> pso = isGs64 ? ctx.pMgGuPfM32Gs64 : ctx.pMgGuPfM32;
        [enc setComputePipelineState:pso];
        [enc setBuffer:xBfBuf offset:0 atIndex:0];
        [enc setBuffer:descBuf offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgFfnBf offset:0 atIndex:2];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(N >> 5u, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        gl_enc_barrier(enc);
        mg_enc_bf16_group_sum(ctx, enc, ctx.bMgFfnBf, 0ULL, ctx.bMgXSumFfn, M, N, isGs64 ? 1u : 0u);
    }
}

static void mg_enc_qk_rope_kv_lane(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                   uint32_t slot, uint32_t li, uint32_t mB, uint32_t basePos,
                                   uint32_t rowOff, uint32_t usePosBuf)
{
    GlimmerLayer *ly = ctx.layers[li];
    id<MTLBuffer> kvBuf = (id<MTLBuffer>)ctx.mgSlotKvBufs[slot];
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = mB;
    p.u[1] = basePos;
    p.u[2] = ly.isSliding ? 1u : 0u;
    p.u[3] = ctx->mgSlotKvCap[li];
    p.u[4] = mg_f2u(ctx->desc.rms_norm_eps);
    p.u[5] = mg_f2u(ctx->desc.qk_scale_factor);
    p.u[6] = mg_f2u(ly.ropeTheta);
    p.u[7] = usePosBuf;
    p.u[8] = 0u;
    p.u[9] = (!ly.isSliding && ctx->mgKvQ4Global) ? 1u : 0u;

    [enc setComputePipelineState:ctx.pMgQkRopeKv];
    [enc setBuffer:ctx.bMgQ offset:(NSUInteger)((uint64_t)rowOff * 16384ULL) atIndex:0];
    [enc setBuffer:ctx.bMgK offset:(NSUInteger)((uint64_t)rowOff * 1024ULL) atIndex:1];
    [enc setBuffer:ctx.bMgV offset:(NSUInteger)((uint64_t)rowOff * 1024ULL) atIndex:2];
    [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:3];
    [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:4];
    [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:5];
    [enc setBuffer:ctx.bMgQ offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(17u, mB, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static uint32_t mg_enc_target_attn_lane(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                        uint32_t slot, uint32_t li, uint32_t mB, uint32_t basePos,
                                        uint32_t rowOff, uint32_t totalM, uint32_t useTreeMask, uint32_t usePosBuf)
{
    GlimmerLayer *ly = ctx.layers[li];
    id<MTLBuffer> kvBuf = (id<MTLBuffer>)ctx.mgSlotKvBufs[slot];
    uint32_t isSl = ly.isSliding ? 1u : 0u;
    uint32_t isQ4 = (!isSl && ctx->mgKvQ4Global) ? 1u : 0u;
    uint32_t kvLen = (isSl && basePos >= 2048u) ? 2048u : (basePos + mB);
    uint64_t qOff = (uint64_t)rowOff * 16384ULL;
    uint64_t outOff = (uint64_t)rowOff * 8192ULL;
    uint64_t xsOff = (uint64_t)rowOff * 64ULL;
    uint64_t poOff = (uint64_t)slot * 8388608ULL;
    uint64_t mlOff = (uint64_t)slot * 262144ULL;
    uint64_t lckOff = (uint64_t)slot * 64ULL;
    uint64_t metaOff = (uint64_t)slot * 64ULL;

    mg_params_t p;
    memset(&p, 0, sizeof(p));

    int m4_dec = mg_use_m4_dec(ctx, totalM);
    if (mB >= 32u && !useTreeMask) {
        p.u[0] = mB;
        p.u[1] = basePos;
        p.u[2] = isSl;
        p.u[3] = isQ4;
        int use_m4_attn = (ctx->hasMgMetal4Attn != 0);
        [enc setComputePipelineState:(use_m4_attn ? ctx.pMgM4AttnPrefill : ctx.pMgAttnPrefill)];
        [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
        [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:3];
        [enc setBuffer:ctx.bMgAttnBf offset:(NSUInteger)outOff atIndex:4];
        [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)xsOff atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(2u, use_m4_attn ? ((mB + 3u) >> 2u) : ((mB + 1u) >> 1u), 1u)
            threadsPerThreadgroup:MTLSizeMake(use_m4_attn ? 128u : 256u, 1u, 1u)];
        return 0u;
    }

    if (mB == 1u && !useTreeMask && kvLen >= 64u) {
        if (totalM == 1u && kvLen <= 192u && ctx->mgLargeGpu && ctx.pMgCandAttnM1NoSal) {
            p.u[1] = basePos;
            p.u[2] = isSl;
            p.u[8] = isQ4;
            [enc setComputePipelineState:ctx.pMgCandAttnM1NoSal];
            [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
            [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
            [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
            [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:3];
            [enc setBuffer:ctx.bMgAttnBf offset:(NSUInteger)outOff atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            return 0u;
        }
        uint32_t nSp = (!isSl && kvLen >= 16384u) ? 128u
                     : (!isSl && kvLen >= 4096u)  ? 64u
                     : (kvLen >= 2048u)           ? 32u
                     : (kvLen >= 512u)            ? 16u : 8u;
        uint32_t emitT16 = (!m4_dec && totalM >= 2u && totalM <= 16u) ? totalM : 0u;
        uint32_t skipOb = (emitT16 != 0u) ? 1u : 0u;
        p.u[1] = basePos;
        p.u[2] = isSl;
        p.u[4] = nSp;
        p.u[5] = emitT16;
        p.u[6] = rowOff;
        p.u[7] = skipOb;
        p.u[8] = isQ4;
        [enc setComputePipelineState:ctx.pMgCandAttnM1];
        [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
        [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:3];
        [enc setBuffer:ctx.bMgAttnBf offset:(NSUInteger)outOff atIndex:4];
        [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)xsOff atIndex:5];
        [enc setBuffer:ctx.bMgPartO offset:(NSUInteger)poOff atIndex:6];
        [enc setBuffer:ctx.bMgPartML offset:(NSUInteger)mlOff atIndex:7];
        [enc setBuffer:ctx.bMgSalLocks offset:(NSUInteger)lckOff atIndex:8];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(2u, 1u, nSp) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        return 0u;
    }

    if (mB >= 2u && mB <= 16u && totalM >= 2u && totalM <= 16u) {
        if (ctx->mgLargeGpu && ctx.pMgCandAttnDecNoSal && !ctx->mgUse8RowMma && kvLen <= 256u) {
            p.u[0] = mB;
            p.u[1] = basePos;
            p.u[2] = isSl;
            p.u[3] = ctx->mgSlotKvCap[li];
            p.u[5] = useTreeMask;
            p.u[6] = usePosBuf;
            p.u[7] = totalM;
            p.u[8] = rowOff;
            p.u[9] = m4_dec ? 1u : 0u;
            p.u[10] = isQ4;
            [enc setComputePipelineState:ctx.pMgCandAttnDecNoSal];
            [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
            [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
            [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
            [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)metaOff atIndex:3];
            [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)metaOff atIndex:4];
            [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:5];
            [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)xsOff atIndex:6];
            [enc setBuffer:(m4_dec ? ctx.bMgAttnBf : ctx.bMgXt16A) offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16u, mB, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            return 0u;
        }
        if (ctx->mgUse8RowMma && kvLen <= 256u) {
            p.u[0] = mB;
            p.u[1] = basePos;
            p.u[2] = isSl;
            p.u[3] = ctx->mgSlotKvCap[li];
            p.u[5] = useTreeMask;
            p.u[6] = usePosBuf;
            p.u[7] = totalM;
            p.u[8] = rowOff;
            p.u[9] = m4_dec ? 1u : 0u;
            p.u[10] = isQ4;
            [enc setComputePipelineState:ctx.pMgCandAttn8RowMma];
            [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
            [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
            [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
            [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)metaOff atIndex:3];
            [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)metaOff atIndex:4];
            [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:5];
            [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)xsOff atIndex:6];
            [enc setBuffer:(m4_dec ? ctx.bMgAttnBf : ctx.bMgXt16A) offset:0 atIndex:7];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16u, (mB + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            return 0u;
        }
        uint32_t nSp = (!isSl && kvLen >= 16384u) ? 64u
                     : (!isSl && kvLen >= 4096u)  ? 32u
                     : (kvLen >= 256u)            ? 16u
                     : (kvLen >= 64u)             ? 8u : 1u;
        if (mB > 8u && nSp > 32u) nSp = 32u;
        p.u[0] = mB;
        p.u[1] = basePos;
        p.u[2] = isSl;
        p.u[3] = ctx->mgSlotKvCap[li];
        p.u[4] = nSp;
        p.u[5] = useTreeMask;
        p.u[6] = usePosBuf;
        p.u[7] = totalM;
        p.u[8] = rowOff;
        p.u[9] = m4_dec ? 1u : 0u;
        p.u[10] = isQ4;
        [enc setComputePipelineState:ctx.pMgCandAttnM8Sal];
        [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
        [enc setBuffer:ctx.bMgPartO offset:(NSUInteger)poOff atIndex:3];
        [enc setBuffer:ctx.bMgPartML offset:(NSUInteger)mlOff atIndex:4];
        [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)metaOff atIndex:5];
        [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)metaOff atIndex:6];
        [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:7];
        [enc setBuffer:ctx.bMgSalLocks offset:(NSUInteger)lckOff atIndex:8];
        [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)xsOff atIndex:9];
        [enc setBuffer:(m4_dec ? ctx.bMgAttnBf : ctx.bMgXt16A) offset:0 atIndex:10];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(2u, (mB + 1u) >> 1u, nSp) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        return 0u;
    }

    if (kvLen >= 64u && mB <= 31u) {
        uint32_t nSp = (kvLen >= 4096u && mB <= 16u) ? 32u : 16u;
        if (mB > 16u && nSp > 16u) nSp = 16u;
        p.u[0] = mB;
        p.u[1] = basePos;
        p.u[2] = isSl;
        p.u[3] = ctx->mgSlotKvCap[li];
        p.u[4] = nSp;
        p.u[5] = useTreeMask;
        p.u[6] = usePosBuf;
        p.u[7] = isQ4;
        [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
        [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
        [enc setBuffer:ctx.bMgPartO offset:(NSUInteger)poOff atIndex:3];
        [enc setBuffer:ctx.bMgPartML offset:(NSUInteger)mlOff atIndex:4];
        [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)metaOff atIndex:5];
        [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)metaOff atIndex:6];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        if (mB <= 8u) {
            [enc setComputePipelineState:ctx.pMgCandAttnM8_2p];
            [enc dispatchThreadgroups:MTLSizeMake(2u, (mB + 1u) >> 1u, nSp) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:ctx.pMgAttnSplitM8];
            [enc dispatchThreadgroups:MTLSizeMake(4u, (mB + 3u) >> 2u, nSp) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        return nSp;
    }

    uint32_t t16Mode = (!m4_dec && totalM >= 2u && totalM <= 16u) ? totalM : 1u;
    uint32_t skipOb = (t16Mode >= 2u) ? 1u : 0u;
    p.u[0] = mB;
    p.u[1] = basePos;
    p.u[2] = isSl;
    p.u[3] = ctx->mgSlotKvCap[li];
    p.u[4] = useTreeMask;
    p.u[5] = usePosBuf;
    p.u[6] = skipOb;
    p.u[7] = t16Mode;
    p.u[8] = rowOff;
    p.u[9] = isQ4;
    [enc setComputePipelineState:ctx.pMgAttnDirect];
    [enc setBuffer:ctx.bMgQ offset:(NSUInteger)qOff atIndex:0];
    [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvKOff[li] atIndex:1];
    [enc setBuffer:kvBuf offset:(NSUInteger)ctx->mgKvVOff[li] atIndex:2];
    [enc setBuffer:ctx.bMgGate offset:(NSUInteger)qOff atIndex:3];
    [enc setBuffer:ctx.bMgAttnBf offset:(NSUInteger)outOff atIndex:4];
    [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)metaOff atIndex:5];
    [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)metaOff atIndex:6];
    [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)xsOff atIndex:7];
    [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:8];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(8u, mB, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    return 0u;
}

static void mg_enc_target_attn_merge_lane(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                          uint32_t slot, uint32_t mB, uint32_t nSp,
                                          uint32_t rowOff, uint32_t totalM)
{
    int m4_dec = mg_use_m4_dec(ctx, totalM);
    uint32_t t16Mode = (!m4_dec && totalM >= 2u && totalM <= 16u) ? totalM : 1u;
    uint32_t skipOb = (t16Mode >= 2u) ? 1u : 0u;
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = mB;
    p.u[1] = nSp;
    p.u[2] = skipOb;
    p.u[3] = t16Mode;
    p.u[4] = rowOff;
    [enc setComputePipelineState:ctx.pMgAttnMergeGate];
    [enc setBuffer:ctx.bMgPartO offset:(NSUInteger)((uint64_t)slot * 8388608ULL) atIndex:0];
    [enc setBuffer:ctx.bMgPartML offset:(NSUInteger)((uint64_t)slot * 262144ULL) atIndex:1];
    [enc setBuffer:ctx.bMgGate offset:(NSUInteger)((uint64_t)rowOff * 16384ULL) atIndex:2];
    [enc setBuffer:ctx.bMgAttnBf offset:(NSUInteger)((uint64_t)rowOff * 8192ULL) atIndex:3];
    [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)((uint64_t)rowOff * 64ULL) atIndex:4];
    [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:5];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(16u, mB, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

static void mg_enc_argmax(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, uint32_t M)
{
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = ctx->desc.vocab_size;
    [enc setComputePipelineState:ctx.pMgArgmaxP1];
    [enc setBuffer:ctx.bMgLogits offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(256u, M, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    gl_enc_barrier(enc);

    [enc setComputePipelineState:ctx.pMgArgmaxP2];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgArgOut offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void mg_enc_lm_head_argmax(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                  uint32_t M, uint32_t V, uint32_t H)
{
    uint32_t descIdx = ctx->desc.n_layers * 8u;
    mg_params_t p;
    memset(&p, 0, sizeof(p));
    p.u[0] = M;
    p.u[1] = V;
    p.u[2] = H;
    p.u[3] = descIdx;
    p.u[4] = 2u;
    p.u[5] = mg_f2u((float)ctx->desc.output_multiplier);
    p.u[6] = mg_f2u(ctx->desc.logit_softcap);
    p.u[7] = 0u;
    p.u[8] = 1u;

    uint32_t nTG = 0u;
    if (M == 1u) {
        nTG = (V + 31u) >> 5u;
        if (ctx->hasMgMetal4M1) {
            [enc setComputePipelineState:ctx.pMgM4DecM1];
            [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgTargetDescs offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:ctx.pMgQ4GemvM1Argmax];
            [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgTargetDescs offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
    } else if (mg_use_m4_dec(ctx, M)) {
        nTG = (V + 63u) >> 6u;
        [enc setComputePipelineState:(M <= 8u ? ctx.pMgM4DecN64M8Argmax : ctx.pMgM4DecN64M16Argmax)];
        [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgTargetDescs offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:2];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:4];
        [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else if (M <= 8u) {
        nTG = (V + 63u) >> 6u;
        [enc setComputePipelineState:ctx.pCandCArgmax];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgTargetDescs offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:2];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        nTG = (V + 31u) >> 5u;
        [enc setComputePipelineState:ctx.pCandCM16Argmax];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgTargetDescs offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:2];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    gl_enc_barrier(enc);

    mg_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.u[0] = M;
    ap.u[1] = V;
    ap.u[2] = nTG;
    [enc setComputePipelineState:ctx.pMgArgmaxP2];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgArgOut offset:0 atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

enum {
    RF_T_EMBED = 0,
    RF_T_QKVG = 1,
    RF_T_QKROPE = 2,
    RF_T_ATTN_SWA = 3,
    RF_T_ATTN_GLB = 4,
    RF_T_OPROJ = 5,
    RF_T_NORM1 = 6,
    RF_T_FFN_GU = 7,
    RF_T_FFN_DN = 8,
    RF_T_NORM2 = 9,
    RF_T_LMHEAD = 10,
    RF_D_COMMIT = 11,
    RF_D_EMBED = 12,
    RF_D_DYNCONV = 13,
    RF_D_QKVO = 14,
    RF_D_ATTN = 15,
    RF_D_FFN = 16,
    RF_D_LMHEAD = 17,
    RF_D_TOPK = 18,
    RF_N_PHASES = 19
};

typedef struct {
    int active;
    uint32_t slotMask;
    id<MTLCommandBuffer> __strong *cbPtr;
    id<MTLComputeCommandEncoder> __strong *encPtr;
    double sec[RF_N_PHASES];
    uint32_t calls[RF_N_PHASES];
    uint32_t doneMask;
    double lastUnsplitGpu[4];
    double lastUnsplitWall[4];
    uint32_t lastUnsplitSig[4];
    uint32_t lastUnsplitCnt[4];
} mg_roof_state_t;

static mg_roof_state_t s_mg_roof;

static void mg_roof_mark(GlimmerCtx *ctx, int idx)
{
    if (!s_mg_roof.active || idx < 0 || idx >= RF_N_PHASES) return;
    id<MTLComputeCommandEncoder> enc = *s_mg_roof.encPtr;
    id<MTLCommandBuffer> cb = *s_mg_roof.cbPtr;
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) {
        double dt = cb.GPUEndTime - cb.GPUStartTime;
        if (dt > 0.0) s_mg_roof.sec[idx] += dt;
        s_mg_roof.calls[idx]++;
    }
    id<MTLCommandBuffer> ncb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> nenc = [ncb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    mg_enc_use_resources(ctx, nenc, s_mg_roof.slotMask);
    *s_mg_roof.cbPtr = ncb;
    *s_mg_roof.encPtr = nenc;
}

#define MG_ROOF(ctx, enc_var, idx) do { if (__builtin_expect(s_mg_roof.active, 0)) { mg_roof_mark((ctx), (idx)); (enc_var) = *s_mg_roof.encPtr; } } while (0)

static void mg_roof_print(GlimmerCtx *ctx, const char *tag, uint32_t nAct, uint32_t totalM,
                          uint32_t propM, uint32_t avgPos, int hasDraft,
                          double unsplitGpuMs, double unsplitWallMs)
{
    double H = (double)ctx->desc.hidden_size;
    double FF = (double)ctx->desc.intermediate_size;
    double Qw = (double)(ctx->desc.n_heads * ctx->desc.head_dim);
    double KVw = (double)(ctx->desc.n_kv_heads * ctx->desc.head_dim);
    double V = (double)ctx->desc.vocab_size;
    double nL = (double)ctx->desc.n_layers;
    double nSwa = 0.0, nGlb = 0.0;
    for (uint32_t li = 0u; li < ctx->desc.n_layers; li++) {
        if (ctx.layers[li].isSliding) nSwa += 1.0; else nGlb += 1.0;
    }
    double b256 = 0.5 + 4.0 / 256.0;
    double b64 = 0.5 + 4.0 / 64.0;
    double swaKv = (avgPos + 1u > 2048u) ? 2048.0 : (double)(avgPos + 1u);
    double glbKv = (double)(avgPos + 1u);
    double glbB = ctx->mgKvQ4Global ? 160.0 : 512.0;

    double gb[RF_N_PHASES];
    double gf[RF_N_PHASES];
    memset(gb, 0, sizeof(gb));
    memset(gf, 0, sizeof(gf));

    gb[RF_T_QKVG]     = nL * (2.0 * Qw + 2.0 * KVw) * H * b256 / 1e9;
    gf[RF_T_QKVG]     = 2.0 * totalM * nL * (2.0 * Qw + 2.0 * KVw) * H / 1e9;
    gb[RF_T_ATTN_SWA] = (double)nAct * nSwa * swaKv * 2.0 * 512.0 / 1e9;
    gf[RF_T_ATTN_SWA] = 4.0 * totalM * nSwa * swaKv * Qw / 1e9;
    gb[RF_T_ATTN_GLB] = (double)nAct * nGlb * glbKv * 2.0 * glbB / 1e9;
    gf[RF_T_ATTN_GLB] = 4.0 * totalM * nGlb * glbKv * Qw / 1e9;
    gb[RF_T_OPROJ]    = nL * H * Qw * b256 / 1e9;
    gf[RF_T_OPROJ]    = 2.0 * totalM * nL * H * Qw / 1e9;
    gb[RF_T_FFN_GU]   = nL * 2.0 * FF * H * b256 / 1e9;
    gf[RF_T_FFN_GU]   = 2.0 * totalM * nL * 2.0 * FF * H / 1e9;
    gb[RF_T_FFN_DN]   = nL * H * FF * b256 / 1e9;
    gf[RF_T_FFN_DN]   = 2.0 * totalM * nL * H * FF / 1e9;
    uint32_t lmRows   = (totalM > 16u) ? 1u : totalM;
    gb[RF_T_LMHEAD]   = V * H * b256 / 1e9;
    gf[RF_T_LMHEAD]   = 2.0 * lmRows * V * H / 1e9;

    if (hasDraft) {
        double dL = (double)ctx->ddesc.n_layers;
        double dH = (double)ctx->ddesc.hidden_size;
        double dFF = (double)ctx->ddesc.intermediate_size;
        double dQw = (double)(ctx->ddesc.n_heads * ctx->ddesc.head_dim);
        double dKVw = (double)(ctx->ddesc.n_kv_heads * ctx->ddesc.head_dim);
        double dynW = (double)(4u * (ctx->ddesc.hidden_size / (ctx->ddesc.conv_group_size ? ctx->ddesc.conv_group_size : 16u)));
        double dB = ctx->mgDraftIsGs64 ? b64 : b256;
        gb[RF_D_COMMIT]  = (dH * 5.0 * dH * b256 + dL * 2.0 * dKVw * dH * dB) / 1e9;
        gb[RF_D_DYNCONV] = dL * 2.0 * dynW * dH * b64 / 1e9;
        gf[RF_D_DYNCONV] = 2.0 * totalM * dL * 2.0 * dynW * dH / 1e9;
        gb[RF_D_QKVO]    = dL * ((dQw + 2.0 * dKVw) * dH + dH * dQw) * dB / 1e9;
        gf[RF_D_QKVO]    = 2.0 * totalM * dL * ((dQw + 2.0 * dKVw) * dH + dH * dQw) / 1e9;
        gb[RF_D_FFN]     = dL * 3.0 * dFF * dH * dB / 1e9;
        gf[RF_D_FFN]     = 2.0 * totalM * dL * 3.0 * dFF * dH / 1e9;
        gb[RF_D_LMHEAD]  = V * dH * b256 / 1e9;
        gf[RF_D_LMHEAD]  = 2.0 * propM * V * dH / 1e9;
    }

    static const char *const names[RF_N_PHASES] = {
        "T:embed+norm0", "T:QKV+Gate(52L)", "T:QKRope+KVw(52L)",
        "T:Attn_SWA(39L)", "T:Attn_Glb(13L)", "T:O_proj(52L)",
        "T:PostAttnNorm", "T:FFN_GU(52L)", "T:FFN_Down(52L)",
        "T:PostFfnNorm", "T:lm_head+argm",
        "D:compact+commit", "D:embed+norm0", "D:dyn+conv(10x)",
        "D:QKV+O(5L)", "D:Attn(5L)", "D:FFN(5L)",
        "D:lm_head", "D:top16+sel"
    };

    double sumMs = 0.0, sumGB = 0.0, sumGF = 0.0;
    for (int i = 0; i < RF_N_PHASES; i++) {
        sumMs += s_mg_roof.sec[i] * 1e3;
        if (s_mg_roof.calls[i] > 0u) {
            sumGB += gb[i];
            sumGF += gf[i];
        }
    }
    fprintf(stderr,
            "\n[ROOFLINE %s nAct=%u M=%u prop=%u pos=%u m4=%d kvq4=%d]\n"
            "  %-18s %8s %6s %7s %8s %8s %8s %5s\n",
            tag, nAct, totalM, propM, avgPos, ctx->hasMgMetal4 ? 1 : 0, ctx->mgKvQ4Global,
            "Phase", "ms", "share", "GB", "GB/s", "GFLOP", "TFLOP/s", "calls");
    for (int i = 0; i < RF_N_PHASES; i++) {
        if (s_mg_roof.calls[i] == 0u) continue;
        double ms = s_mg_roof.sec[i] * 1e3;
        double gbs = (ms > 0.0 && gb[i] > 0.0) ? (gb[i] / (ms * 1e-3)) : 0.0;
        double tfs = (ms > 0.0 && gf[i] > 0.0) ? (gf[i] / (ms * 1e-3) * 1e-3) : 0.0;
        fprintf(stderr, "  %-18s %8.3f %5.1f%% %7.3f %8.1f %8.1f %8.2f %5u\n",
                names[i], ms, sumMs > 0.0 ? ms / sumMs * 100.0 : 0.0,
                gb[i], gbs, gf[i], tfs, s_mg_roof.calls[i]);
    }
    double sumGbs = sumMs > 0.0 ? sumGB / (sumMs * 1e-3) : 0.0;
    double sumTfs = sumMs > 0.0 ? sumGF / (sumMs * 1e-3) * 1e-3 : 0.0;
    fprintf(stderr, "  %-18s %8.3f 100.0%% %7.3f %8.1f %8.1f %8.2f\n",
            "SUM_PHASES", sumMs, sumGB, sumGbs, sumGF, sumTfs);
    if (unsplitGpuMs > 0.0) {
        double uGbs = sumGB / (unsplitGpuMs * 1e-3);
        double uTfs = sumGF / (unsplitGpuMs * 1e-3) * 1e-3;
        fprintf(stderr,
                "  UNSPLIT_GPU=%.3fms (%.1f GB/s, %.2f TF/s) | BUBBLE(unsplit-sum)=%+.3fms | WALL=%.3fms (host=%+.3fms)\n",
                unsplitGpuMs, uGbs, uTfs, unsplitGpuMs - sumMs, unsplitWallMs, unsplitWallMs - unsplitGpuMs);
    }
    fflush(stderr);
}

static void mg_enc_target_forward_batch(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                        uint32_t nAct, const uint32_t *slots, const uint32_t *mBs,
                                        const uint32_t *basePos, const uint32_t *rowOffs,
                                        const uint32_t *useTreeMask, const uint32_t *usePosBuf,
                                        uint32_t totalM, uint32_t logitsMode,
                                        uint32_t nFin, const uint32_t *finRowIdx,
                                        uint32_t recordTrace, uint64_t tokByteOff)
{
    uint32_t H = ctx->desc.hidden_size;
    uint32_t FF = ctx->desc.intermediate_size;
    uint32_t Qw = ctx->desc.n_heads * ctx->desc.head_dim;
    uint32_t KVw = ctx->desc.n_kv_heads * ctx->desc.head_dim;
    uint32_t totQkvg = (Qw + KVw) * 2u;
    uint32_t nL = ctx->desc.n_layers;
    uint32_t V = ctx->desc.vocab_size;

    mg_enc_embed(ctx, enc, ctx.bMgToks, tokByteOff, totalM, 1u);
    gl_enc_barrier(enc);
    GlimmerLayer *ly0 = ctx.layers[0];
    mg_enc_rmsnorm(ctx, enc, ctx.bMgH, 0ULL, ly0.inputNorm, totalM, ctx->desc.rms_norm_eps, 1u, 0u, 0u);
    gl_enc_barrier(enc);
    MG_ROOF(ctx, enc, RF_T_EMBED);

    int fuse_final_norm = ((logitsMode == 1u || logitsMode == 3u) && totalM >= 1u && totalM <= 16u);
    uint32_t mergeSp[GL_MAX_SLOTS];
    int all_m1_batch = (nAct >= 2u && nAct <= GL_MAX_SLOTS && ctx->mgUseBatchAttn);
    uint32_t batch_sp[GL_MAX_SLOTS * 2u];
    uint32_t max_bpos = 0u;
    if (all_m1_batch) {
        for (uint32_t k = 0u; k < nAct; k++) {
            if (mBs[k] != 1u || useTreeMask[k] || usePosBuf[k] || rowOffs[k] != k) {
                all_m1_batch = 0;
                break;
            }
            batch_sp[k * 2u] = slots[k];
            batch_sp[k * 2u + 1u] = basePos[k];
            if (basePos[k] > max_bpos) max_bpos = basePos[k];
        }
    }

    for (uint32_t li = 0u; li < nL; li++) {
        GlimmerLayer *ly = ctx.layers[li];
        uint32_t db = li * 8u;

        mg_enc_q4_multi(ctx, enc, ctx.bMgTargetDescs, db, 0, 4u, totQkvg,
                        ctx.bMgXnBf, ctx.bMgXt16A,
                        ctx.bMgQ, 0ULL, ctx.bMgK, 0ULL, ctx.bMgV, 0ULL, ctx.bMgGate, 0ULL,
                        0ULL, 0ULL, totalM, H, 4u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_T_QKVG);

        if (all_m1_batch) {
            uint32_t isSl = ly.isSliding ? 1u : 0u;
            mg_params_t rp;
            memset(&rp, 0, sizeof(rp));
            rp.u[0] = nAct;
            rp.u[1] = nL;
            rp.u[2] = li;
            rp.u[3] = isSl;
            rp.u[4] = mg_f2u(ctx->desc.rms_norm_eps);
            rp.u[5] = mg_f2u(ctx->desc.qk_scale_factor);
            rp.u[6] = mg_f2u(ly.ropeTheta);
            [enc setComputePipelineState:ctx.pMgQkRopeKvBatch];
            [enc setBuffer:ctx.bMgQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgK offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgV offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgKvDescs offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:11];
            [enc setBytes:batch_sp length:(nAct * 2u * sizeof(uint32_t)) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(17u, nAct, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            gl_enc_barrier(enc);
            MG_ROOF(ctx, enc, RF_T_QKROPE);

            uint32_t maxKv = (isSl && max_bpos >= 2048u) ? 2048u : (max_bpos + 1u);
            uint32_t nSp = (!isSl && maxKv >= 4096u) ? 32u
                         : (maxKv >= 1024u)          ? 16u
                         : (maxKv >= 256u)           ? 8u
                         : (maxKv >= 64u)            ? 4u : 1u;
            int m4_dec = mg_use_m4_dec(ctx, totalM);
            uint32_t emitT16 = (!m4_dec && totalM >= 2u && totalM <= 16u) ? totalM : 0u;
            mg_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.u[0] = nAct;
            ap.u[1] = nL;
            ap.u[2] = li;
            ap.u[3] = isSl;
            ap.u[4] = nSp;
            ap.u[5] = emitT16;
            ap.u[6] = (emitT16 != 0u) ? 1u : 0u;
            [enc setComputePipelineState:ctx.pMgCandAttnM1Batch];
            [enc setBuffer:ctx.bMgQ offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgKvDescs offset:0 atIndex:1];
            [enc setBuffer:ctx.bMgGate offset:0 atIndex:2];
            [enc setBuffer:ctx.bMgAttnBf offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:4];
            [enc setBuffer:ctx.bMgPartO offset:0 atIndex:5];
            [enc setBuffer:ctx.bMgPartML offset:0 atIndex:6];
            [enc setBuffer:ctx.bMgSalLocks offset:0 atIndex:7];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc setBytes:batch_sp length:(nAct * 2u * sizeof(uint32_t)) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(2u, nAct, nSp) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            gl_enc_barrier(enc);
            MG_ROOF(ctx, enc, isSl ? RF_T_ATTN_SWA : RF_T_ATTN_GLB);
        } else {
            for (uint32_t k = 0u; k < nAct; k++) {
                mg_enc_qk_rope_kv_lane(ctx, enc, slots[k], li, mBs[k], basePos[k], rowOffs[k], usePosBuf[k]);
            }
            gl_enc_barrier(enc);
            MG_ROOF(ctx, enc, RF_T_QKROPE);

            int any_merge = 0;
            for (uint32_t k = 0u; k < nAct; k++) {
                mergeSp[k] = mg_enc_target_attn_lane(ctx, enc, slots[k], li, mBs[k], basePos[k],
                                                     rowOffs[k], totalM, useTreeMask[k], usePosBuf[k]);
                if (mergeSp[k] > 0u) any_merge = 1;
            }
            gl_enc_barrier(enc);
            if (any_merge) {
                for (uint32_t k = 0u; k < nAct; k++) {
                    if (mergeSp[k] > 0u) {
                        mg_enc_target_attn_merge_lane(ctx, enc, slots[k], mBs[k], mergeSp[k], rowOffs[k], totalM);
                    }
                }
                gl_enc_barrier(enc);
            }
            MG_ROOF(ctx, enc, ly.isSliding ? RF_T_ATTN_SWA : RF_T_ATTN_GLB);
        }

        mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, db + 4u, 0,
                         ctx.bMgAttnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgSub, 0ULL, totalM, H, Qw, 0u, 0u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_T_OPROJ);

        mg_enc_post_res_prenorm(ctx, enc, ly.postAttnNorm, ly.preFfnNorm, totalM, 1u, 1u, 99u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_T_NORM1);

        mg_enc_q4_gu(ctx, enc, ctx.bMgTargetDescs, db + 5u, 0, ctx.bMgXnBf, totalM, FF, H);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_T_FFN_GU);

        int gu_c16 = mg_use_c16_ks4(ctx, totalM, 0);
        mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, db + 7u, 0,
                         ctx.bMgFfnBf, 0ULL, ctx.bMgXt16B,
                         (gu_c16 && ctx.pMgReduceXSum16) ? ctx.bMgXSum : ctx.bMgXSumFfn,
                         (totalM >= 2u && totalM <= 16u) ? (gu_c16 ? (ctx.pMgReduceXSum16 ? 0u : 3u) : 2u) : 0u,
                         ctx.bMgSub, 0ULL, totalM, H, FF, 0u, 0u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_T_FFN_DN);

        uint32_t tSlot = (recordTrace && ly.draftTapSlot >= 0) ? (uint32_t)ly.draftTapSlot : 99u;
        if (li + 1u < nL) {
            GlimmerLayer *nextLy = ctx.layers[li + 1u];
            mg_enc_post_res_prenorm(ctx, enc, ly.postFfnNorm, nextLy.inputNorm, totalM, 1u, 1u, tSlot);
        } else if (fuse_final_norm) {
            mg_enc_post_res_prenorm(ctx, enc, ly.postFfnNorm, ctx.finalNorm, totalM, 0u, 1u, tSlot);
        } else {
            mg_enc_post_res_prenorm(ctx, enc, ly.postFfnNorm, ly.postFfnNorm, totalM, 1u, 0u, tSlot);
        }
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_T_NORM2);
    }

    if (logitsMode == 2u) return;

    if (logitsMode == 1u || logitsMode == 3u) {
        if (!fuse_final_norm) {
            mg_enc_rmsnorm(ctx, enc, ctx.bMgH, 0ULL, ctx.finalNorm, totalM, ctx->desc.rms_norm_eps, 0u, 0u, 0u);
            gl_enc_barrier(enc);
        }
        if (logitsMode == 3u && ctx->mgUseFusedArgmax && totalM >= 1u && totalM <= 16u) {
            mg_enc_lm_head_argmax(ctx, enc, totalM, V, H);
        } else {
            mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, nL * 8u, 0,
                             ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                             ctx.bMgLogits, 0ULL, totalM, V, H, 1u, 1u);
            gl_enc_barrier(enc);
            mg_enc_argmax(ctx, enc, totalM);
        }
        MG_ROOF(ctx, enc, RF_T_LMHEAD);
    } else if (nFin == 1u) {
        uint64_t rowOff = (uint64_t)finRowIdx[0] * (uint64_t)H * 4ULL;
        mg_enc_rmsnorm(ctx, enc, ctx.bMgH, rowOff, ctx.finalNorm, 1u, ctx->desc.rms_norm_eps, 0u, 0u, 0u);
        gl_enc_barrier(enc);
        mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, nL * 8u, 0,
                         ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgLogits, 0ULL, 1u, V, H, 1u, 1u);
        gl_enc_barrier(enc);
        mg_enc_argmax(ctx, enc, 1u);
        MG_ROOF(ctx, enc, RF_T_LMHEAD);
    } else if (nFin >= 2u) {
        mg_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.u[0] = H;
        gp.u[1] = nFin;
        [enc setComputePipelineState:ctx.pMgGatherRowsF32];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgRowMap offset:0 atIndex:2];
        [enc setBytes:&gp length:sizeof(gp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(((H >> 2u) + 255u) >> 8u, nFin, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        gl_enc_barrier(enc);

        mg_enc_rmsnorm(ctx, enc, ctx.bMgSub, 0ULL, ctx.finalNorm, nFin, ctx->desc.rms_norm_eps, 0u, 0u, 0u);
        gl_enc_barrier(enc);
        mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, nL * 8u, 0,
                         ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgLogits, 0ULL, nFin, V, H, 1u, 1u);
        gl_enc_barrier(enc);
        mg_enc_argmax(ctx, enc, nFin);
    }
}

static void mg_enc_target_forward(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                  uint32_t slot, uint32_t M, uint32_t basePos,
                                  uint32_t logitsMode, uint32_t logitRowIdx,
                                  uint32_t recordTrace, uint32_t useTreeMask, uint64_t tokByteOff)
{
    uint32_t rowOff = 0u;
    uint32_t nFin = (logitsMode == 0u) ? 1u : 0u;
    mg_enc_target_forward_batch(ctx, enc, 1u, &slot, &M, &basePos, &rowOff,
                                &useTreeMask, &useTreeMask, M, logitsMode,
                                nFin, &logitRowIdx, recordTrace, tokByteOff);
}

static void mg_enc_compact_kv_lane(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                   uint32_t slot, uint32_t basePos, uint32_t depth)
{
    if (depth == 0u) return;
    uint32_t nL = ctx->desc.n_layers;
    mg_params_t kp;
    memset(&kp, 0, sizeof(kp));
    kp.u[0] = nL;
    kp.u[1] = basePos;
    kp.u[2] = depth;
    [enc setComputePipelineState:ctx.pMgCompactKvAll];
    [enc setBuffer:ctx.bMgKvDescs offset:(NSUInteger)((uint64_t)slot * nL * sizeof(mg_kv_desc_t)) atIndex:0];
    [enc setBuffer:ctx.bMgPathBuf offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:1];
    [enc setBytes:&kp length:sizeof(kp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(nL, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void mg_enc_gather_trace(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc, uint32_t totalT)
{
    if (!ctx.bMgTrace || !ctx.bMgTraceGather || totalT == 0u) return;
    uint32_t rowElems = 5u * ctx->desc.hidden_size;
    mg_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.u[0] = rowElems;
    gp.u[1] = totalT;
    [enc setComputePipelineState:ctx.pMgGatherTraceRows];
    [enc setBuffer:ctx.bMgTrace offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgTraceGather offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgRowMap offset:0 atIndex:2];
    [enc setBytes:&gp length:sizeof(gp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(((rowElems >> 2u) + 255u) >> 8u, totalT, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void mg_enc_draft_commit_batch(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                      id<MTLBuffer> traceBuf, uint64_t traceOff,
                                      uint32_t nAct, const uint32_t *slots, const uint32_t *cLens,
                                      const uint32_t *cOffs, const uint32_t *cBasePos, uint32_t totalT)
{
    if (!ctx->hasDraft || totalT == 0u) return;
    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t inK = 5u * H;

    if (totalT == 1u) {
        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 40u, ctx->mgDraftIsGs64,
                         traceBuf, traceOff, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgH, 0ULL, 1u, H, inK, 0u, 4u);
    } else if (totalT <= 16u) {
        mg_params_t pp;
        memset(&pp, 0, sizeof(pp));
        pp.u[0] = totalT;
        pp.u[1] = inK;
        pp.u[2] = 2u;
        pp.u[3] = (uint32_t)ctx->mgDraftIsGs64;
        pp.u[5] = mg_use_m4_dec(ctx, totalT) ? 1u : 0u;
        [enc setComputePipelineState:ctx.pMgDraftConvDyn];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:2];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
        [enc setBuffer:traceBuf offset:(NSUInteger)traceOff atIndex:4];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:5];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:6];
        [enc setBytes:&pp length:sizeof(pp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(inK >> 8u, totalT, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        gl_enc_barrier(enc);

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 40u, ctx->mgDraftIsGs64,
                         traceBuf, traceOff, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgH, 0ULL, totalT, H, inK, 0u, 8u);
    } else {
        if (!(ctx->hasMgMetal4 && !ctx->mgDraftIsGs64 && totalT >= 33u && (H & 63u) == 0u)) {
            mg_enc_bf16_group_sum(ctx, enc, traceBuf, traceOff, ctx.bMgXSum, totalT, inK, (uint32_t)ctx->mgDraftIsGs64);
            gl_enc_barrier(enc);
        }
        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 40u, ctx->mgDraftIsGs64,
                         traceBuf, traceOff, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgH, 0ULL, totalT, H, inK, 0u, 0u);
    }
    gl_enc_barrier(enc);

    mg_enc_rmsnorm(ctx, enc, ctx.bMgH, 0ULL, ctx.draftHiddenNorm, totalT,
                   ctx->ddesc.rms_norm_eps, 0u, 0u, (uint32_t)ctx->mgDraftIsGs64);
    gl_enc_barrier(enc);

    if (totalT >= 2u && totalT <= 8u) {
        for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
            uint64_t kvOff = (uint64_t)dl * 32768ULL;
            uint64_t salOff = (uint64_t)dl * 262144ULL;
            uint64_t lckOff = (uint64_t)dl * 256ULL;
            mg_enc_q4_multi(ctx, enc, ctx.bMgDraftDescs, dl * 8u + 1u, ctx->mgDraftIsGs64,
                            2u, 2048u, ctx.bMgXnBf, ctx.bMgXt16A,
                            ctx.bMgDK, kvOff, ctx.bMgDV, kvOff, ctx.bMgDV, kvOff, ctx.bMgDV, kvOff,
                            salOff, lckOff, totalT, H, 4u);
        }
        gl_enc_barrier(enc);
        for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
            GlimmerDraftLayer *dly = ctx.draftLayers[dl];
            uint64_t kvOff = (uint64_t)dl * 32768ULL;
            for (uint32_t k = 0u; k < nAct; k++) {
                if (cLens[k] == 0u) continue;
                id<MTLBuffer> dkvBuf = (id<MTLBuffer>)ctx.mgSlotDraftKvBufs[slots[k]];
                uint64_t laneOff = kvOff + (uint64_t)cOffs[k] * 4096ULL;
                mg_params_t kp;
                memset(&kp, 0, sizeof(kp));
                kp.u[0] = cLens[k];
                kp.u[1] = cBasePos[k];
                kp.u[2] = 1u;
                kp.u[3] = mg_f2u(ctx->ddesc.rms_norm_eps);
                kp.u[4] = mg_f2u(ctx->ddesc.rope_theta);
                [enc setComputePipelineState:ctx.pMgDraftKnormRopeKv];
                [enc setBuffer:ctx.bMgDK offset:(NSUInteger)laneOff atIndex:0];
                [enc setBuffer:ctx.bMgDV offset:(NSUInteger)laneOff atIndex:1];
                [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:2];
                [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvKOff[dl] atIndex:3];
                [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvVOff[dl] atIndex:4];
                [enc setBytes:&kp length:sizeof(kp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(8u, cLens[k], 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
        }
        gl_enc_barrier(enc);
    } else {
        for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
            GlimmerDraftLayer *dly = ctx.draftLayers[dl];
            mg_enc_q4_multi(ctx, enc, ctx.bMgDraftDescs, dl * 8u + 1u, ctx->mgDraftIsGs64,
                            2u, 2048u, ctx.bMgXnBf, ctx.bMgXt16A,
                            ctx.bMgDK, 0ULL, ctx.bMgDV, 0ULL, ctx.bMgDV, 0ULL, ctx.bMgDV, 0ULL,
                            0ULL, 0ULL, totalT, H, 4u);
            gl_enc_barrier(enc);
            for (uint32_t k = 0u; k < nAct; k++) {
                if (cLens[k] == 0u) continue;
                id<MTLBuffer> dkvBuf = (id<MTLBuffer>)ctx.mgSlotDraftKvBufs[slots[k]];
                uint64_t laneOff = (uint64_t)cOffs[k] * 4096ULL;
                mg_params_t kp;
                memset(&kp, 0, sizeof(kp));
                kp.u[0] = cLens[k];
                kp.u[1] = cBasePos[k];
                kp.u[2] = 1u;
                kp.u[3] = mg_f2u(ctx->ddesc.rms_norm_eps);
                kp.u[4] = mg_f2u(ctx->ddesc.rope_theta);
                [enc setComputePipelineState:ctx.pMgDraftKnormRopeKv];
                [enc setBuffer:ctx.bMgDK offset:(NSUInteger)laneOff atIndex:0];
                [enc setBuffer:ctx.bMgDV offset:(NSUInteger)laneOff atIndex:1];
                [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:2];
                [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvKOff[dl] atIndex:3];
                [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvVOff[dl] atIndex:4];
                [enc setBytes:&kp length:sizeof(kp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(8u, cLens[k], 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
            gl_enc_barrier(enc);
        }
    }
    for (uint32_t k = 0u; k < nAct; k++) {
        if (cLens[k] > 0u) ctx->mgDraftCtxLen[slots[k]] = cBasePos[k] + cLens[k];
    }
}

static void mg_enc_compact_kv_trace(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                    uint32_t slot, uint32_t basePos, uint32_t depth)
{
    if (depth == 0u) return;
    mg_enc_compact_kv_lane(ctx, enc, slot, basePos, depth);

    if (ctx.bMgTrace) {
        uint32_t rowElems = 5u * ctx->desc.hidden_size;
        mg_params_t tp;
        memset(&tp, 0, sizeof(tp));
        tp.u[0] = rowElems;
        tp.u[1] = depth;
        [enc setComputePipelineState:ctx.pMgCompactTrace];
        [enc setBuffer:ctx.bMgTrace offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgPathBuf offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((rowElems + 255u) >> 8u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
}

static void mg_enc_draft_commit(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                uint32_t slot, uint32_t tNew, uint32_t basePos, uint32_t skipRows)
{
    uint32_t cOff = 0u;
    uint64_t trOff = (uint64_t)skipRows * (uint64_t)(5u * ctx->ddesc.hidden_size) * 2ULL;
    mg_enc_draft_commit_batch(ctx, enc, ctx.bMgTrace, trOff, 1u, &slot, &tNew, &cOff, &basePos, tNew);
}

static void mg_enc_draft_propose(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                 uint32_t slot, uint32_t anchorTok, uint32_t anchorPos,
                                 uint32_t blockR, uint32_t treeBudget, uint32_t histPack,
                                 uint32_t useTree)
{
    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t FF = ctx->ddesc.intermediate_size;
    uint32_t V = ctx->ddesc.vocab_size;
    uint32_t propP = blockR - 1u;
    id<MTLBuffer> dkvBuf = (id<MTLBuffer>)ctx.mgSlotDraftKvBufs[slot];
    int m4d = mg_use_m4_dec(ctx, blockR);

    mg_enc_embed(ctx, enc, ctx.bMgDToks, 0ULL, blockR, 0u);
    gl_enc_barrier(enc);

    for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
        GlimmerDraftLayer *dly = ctx.draftLayers[dl];
        uint32_t db = dl * 8u;
        int isLast = (dl + 1u == ctx->ddesc.n_layers);
        GlimmerBufRef *nextNorm = isLast ? ctx.draftFinalNorm : ctx.draftLayers[dl + 1u].inputNorm;

        if (dl == 0u) {
            mg_enc_rmsnorm(ctx, enc, ctx.bMgH, 0ULL, dly.inputNorm, blockR,
                           ctx->ddesc.rms_norm_eps, 0u, 1u, 1u);
            gl_enc_barrier(enc);
            MG_ROOF(ctx, enc, RF_D_EMBED);
        }

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 41u + dl * 2u, 1,
                         ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgDDyn, 0ULL, blockR, 1664u, H, 0u, 0u);
        gl_enc_barrier(enc);

        mg_params_t c0p;
        memset(&c0p, 0, sizeof(c0p));
        c0p.u[0] = blockR;
        c0p.u[1] = H;
        c0p.u[2] = 0u;
        c0p.u[3] = (uint32_t)ctx->mgDraftIsGs64;
        c0p.u[4] = (!m4d && blockR >= 2u && blockR <= 16u) ? 1u : 0u;
        c0p.u[5] = m4d ? 1u : 0u;
        [enc setComputePipelineState:ctx.pMgDraftConvDyn];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
        [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:2];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgDXcBf offset:0 atIndex:4];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:5];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:6];
        [enc setBytes:&c0p length:sizeof(c0p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(H >> 8u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_DYNCONV);

        mg_enc_q4_multi(ctx, enc, ctx.bMgDraftDescs, db, ctx->mgDraftIsGs64,
                        3u, 6144u, ctx.bMgDXcBf, ctx.bMgXt16A,
                        ctx.bMgQ, 0ULL, ctx.bMgDK, 0ULL, ctx.bMgDV, 0ULL, ctx.bMgDV, 0ULL,
                        0ULL, 0ULL, blockR, H, 4u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_QKVO);

        mg_params_t qp;
        memset(&qp, 0, sizeof(qp));
        qp.u[0] = blockR;
        qp.u[1] = anchorPos;
        qp.u[2] = mg_f2u(ctx->ddesc.rms_norm_eps);
        qp.u[3] = mg_f2u(ctx->ddesc.rope_theta);
        [enc setComputePipelineState:ctx.pMgDraftQnormRope];
        [enc setBuffer:ctx.bMgQ offset:0 atIndex:0];
        [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:1];
        [enc setBytes:&qp length:sizeof(qp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(32u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

        mg_params_t kp;
        memset(&kp, 0, sizeof(kp));
        kp.u[0] = blockR;
        kp.u[1] = anchorPos;
        kp.u[2] = 0u;
        kp.u[3] = mg_f2u(ctx->ddesc.rms_norm_eps);
        kp.u[4] = mg_f2u(ctx->ddesc.rope_theta);
        [enc setComputePipelineState:ctx.pMgDraftKnormRopeKv];
        [enc setBuffer:ctx.bMgDK offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDV offset:0 atIndex:1];
        [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:2];
        [enc setBuffer:ctx.bMgDKBlk offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgDVBlk offset:0 atIndex:4];
        [enc setBytes:&kp length:sizeof(kp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(8u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        gl_enc_barrier(enc);

        mg_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.u[0] = blockR;
        ap.u[1] = anchorPos;
        ap.u[2] = ctx->mgDraftCtxLen[slot];
        ap.u[3] = (uint32_t)ctx->mgDraftIsGs64;
        ap.u[4] = m4d ? 0u : blockR;
        ap.u[5] = 0u;
        ap.u[6] = (!m4d && blockR >= 2u && blockR <= 16u) ? 1u : 0u;
        [enc setComputePipelineState:ctx.pMgDraftAttnGqa4];
        [enc setBuffer:ctx.bMgQ offset:0 atIndex:0];
        [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvKOff[dl] atIndex:1];
        [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvVOff[dl] atIndex:2];
        [enc setBuffer:ctx.bMgDKBlk offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgDVBlk offset:0 atIndex:4];
        [enc setBuffer:ctx.bMgAttnBf offset:0 atIndex:5];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:6];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:7];
        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(8u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_ATTN);

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, db + 3u, ctx->mgDraftIsGs64,
                         ctx.bMgAttnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgDConvTmp, 0ULL, blockR, H, 4096u, 0u, 0u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_QKVO);

        mg_params_t c1p;
        memset(&c1p, 0, sizeof(c1p));
        c1p.u[0] = blockR;
        c1p.u[1] = blockR;
        c1p.u[2] = mg_f2u(ctx->ddesc.rms_norm_eps);
        c1p.u[3] = 1u;
        c1p.u[4] = 1u;
        c1p.u[5] = (!m4d && blockR >= 2u && blockR <= 16u) ? 1u : 0u;
        c1p.u[6] = 0u;
        c1p.u[7] = m4d ? 1u : 0u;
        [enc setComputePipelineState:ctx.pMgDraftConv1ResNorm];
        [enc setBuffer:ctx.bMgDConvTmp offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
        [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:2];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
        [enc setBuffer:dly.postAttnNorm.buf offset:(NSUInteger)dly.postAttnNorm.off atIndex:4];
        [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:5];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:6];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:7];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:8];
        [enc setBytes:&c1p length:sizeof(c1p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(blockR, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        gl_enc_barrier(enc);

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 42u + dl * 2u, 1,
                         ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgDDyn, 0ULL, blockR, 1664u, H, 0u, 0u);
        gl_enc_barrier(enc);

        [enc setComputePipelineState:ctx.pMgDraftConvDyn];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
        [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:2];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
        [enc setBuffer:ctx.bMgDXcBf offset:0 atIndex:4];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:5];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:6];
        [enc setBytes:&c0p length:sizeof(c0p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(H >> 8u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_DYNCONV);

        mg_enc_q4_gu(ctx, enc, ctx.bMgDraftDescs, db + 4u, ctx->mgDraftIsGs64, ctx.bMgDXcBf, blockR, FF, H);
        gl_enc_barrier(enc);

        int dgu_c16 = mg_use_c16_ks4(ctx, blockR, ctx->mgDraftIsGs64);
        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, db + 6u, ctx->mgDraftIsGs64,
                         ctx.bMgFfnBf, 0ULL, ctx.bMgXt16B,
                         (dgu_c16 && ctx.pMgReduceXSum16) ? ctx.bMgXSum : ctx.bMgXSumFfn,
                         (blockR >= 2u && blockR <= 16u) ? (dgu_c16 ? (ctx.pMgReduceXSum16 ? 0u : 3u) : 2u) : 0u,
                         ctx.bMgDConvTmp, 0ULL, blockR, H, FF, 0u, 0u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_FFN);

        mg_params_t m1p;
        memset(&m1p, 0, sizeof(m1p));
        m1p.u[0] = blockR;
        m1p.u[1] = blockR;
        m1p.u[2] = mg_f2u(ctx->ddesc.rms_norm_eps);
        m1p.u[3] = isLast ? 0u : 1u;
        m1p.u[4] = isLast ? 0u : 1u;
        m1p.u[5] = (!m4d && !isLast && blockR >= 2u && blockR <= 16u) ? 1u : 0u;
        m1p.u[6] = isLast ? 1u : 0u;
        m1p.u[7] = (isLast ? mg_use_m4_dec(ctx, propP) : m4d) ? 1u : 0u;
        [enc setComputePipelineState:ctx.pMgDraftConv1ResNorm];
        [enc setBuffer:ctx.bMgDConvTmp offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
        [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:2];
        [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
        [enc setBuffer:nextNorm.buf offset:(NSUInteger)nextNorm.off atIndex:4];
        [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:5];
        [enc setBuffer:ctx.bMgSub offset:0 atIndex:6];
        [enc setBuffer:ctx.bMgXSum offset:0 atIndex:7];
        [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:8];
        [enc setBytes:&m1p length:sizeof(m1p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(blockR, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_DYNCONV);
    }

    mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, ctx->desc.n_layers * 8u, 0,
                     ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                     ctx.bMgLogits, 0ULL, propP, V, H, 0u, 1u);
    MG_ROOF(ctx, enc, RF_D_LMHEAD);

    if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb) {
        mg_params_t hp;
        memset(&hp, 0, sizeof(hp));
        hp.u[0] = propP;
        hp.u[1] = ctx->ddesc.selector_rank;
        hp.u[2] = H;
        [enc setComputePipelineState:ctx.pMgBf16Gemv];
        [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:0];
        [enc setBuffer:ctx.draftSelProj.wBuf offset:(NSUInteger)ctx.draftSelProj.wOff atIndex:1];
        [enc setBuffer:ctx.bMgDSelH offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((ctx->ddesc.selector_rank + 3u) >> 2u, (propP + 7u) >> 3u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    gl_enc_barrier(enc);

    mg_params_t tp1;
    memset(&tp1, 0, sizeof(tp1));
    tp1.u[0] = propP;
    tp1.u[1] = V;
    [enc setComputePipelineState:ctx.pMgTop16P1];
    [enc setBuffer:ctx.bMgLogits offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:2];
    [enc setBytes:&tp1 length:sizeof(tp1) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(256u, propP, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    gl_enc_barrier(enc);

    [enc setComputePipelineState:ctx.pMgTop16P2];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgDTopV offset:0 atIndex:2];
    [enc setBuffer:ctx.bMgDTopI offset:0 atIndex:3];
    [enc setBytes:&tp1 length:sizeof(tp1) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(propP, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    gl_enc_barrier(enc);

    if (useTree && ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb) {
        uint32_t eos1 = (ctx->desc.n_eos > 0u) ? (uint32_t)ctx->desc.eos_ids[0] : 0xFFFFFFFFu;
        uint32_t eos2 = (ctx->desc.n_eos > 1u) ? (uint32_t)ctx->desc.eos_ids[1] : 0xFFFFFFFFu;
        mg_params_t sp;
        memset(&sp, 0, sizeof(sp));
        sp.u[0] = propP;
        sp.u[1] = anchorTok;
        sp.u[2] = anchorPos;
        sp.u[3] = treeBudget;
        sp.u[4] = histPack;
        sp.u[5] = ctx->ddesc.selector_rank;
        sp.u[6] = 70u;
        sp.u[7] = eos1;
        sp.u[8] = eos2;
        sp.u[9] = 92u | (20u << 8u);
        sp.u[10] = slot;
        sp.u[11] = 0u;
        sp.u[12] = V;
        [enc setComputePipelineState:ctx.pMgDraftSelTree];
        [enc setBuffer:ctx.bMgDTopV offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDTopI offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgDSelH offset:0 atIndex:2];
        [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:3];
        [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:4];
        [enc setBuffer:ctx.bMgHistToks offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:5];
        [enc setBuffer:ctx.bMgToks offset:0 atIndex:6];
        [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:7];
        [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:8];
        [enc setBuffer:ctx.bMgParents offset:(NSUInteger)((uint64_t)slot * 64ULL) atIndex:9];
        [enc setBytes:&sp length:sizeof(sp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
    } else if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb) {
        mg_params_t sp;
        memset(&sp, 0, sizeof(sp));
        sp.u[0] = propP;
        sp.u[1] = anchorTok;
        sp.u[2] = 16u;
        sp.u[3] = ctx->ddesc.selector_rank;
        sp.u[4] = 0u;
        sp.u[5] = V;
        [enc setComputePipelineState:ctx.pMgDraftSelChain];
        [enc setBuffer:ctx.bMgDTopV offset:0 atIndex:0];
        [enc setBuffer:ctx.bMgDTopI offset:0 atIndex:1];
        [enc setBuffer:ctx.bMgDSelH offset:0 atIndex:2];
        [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:3];
        [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:4];
        [enc setBuffer:ctx.bMgToks offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof(sp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
    }
    MG_ROOF(ctx, enc, RF_D_TOPK);
}

static void mg_enc_draft_propose_batch(GlimmerCtx *ctx, id<MTLComputeCommandEncoder> enc,
                                       uint32_t nAct, const uint32_t *slots,
                                       const uint32_t *anchorToks, const uint32_t *anchorPos,
                                       uint32_t blockR, uint32_t treeBudget,
                                       const uint32_t *histPacks, const uint32_t *useTrees)
{
    if (nAct == 1u) {
        mg_enc_draft_propose(ctx, enc, slots[0], anchorToks[0], anchorPos[0],
                             blockR, treeBudget, histPacks[0], useTrees[0]);
        return;
    }

    uint32_t H = ctx->ddesc.hidden_size;
    uint32_t FF = ctx->ddesc.intermediate_size;
    uint32_t V = ctx->ddesc.vocab_size;
    uint32_t propP = blockR - 1u;
    uint32_t totalRows = nAct * blockR;
    uint32_t totalProp = nAct * propP;
    int m4d = mg_use_m4_dec(ctx, totalRows);

    mg_enc_embed(ctx, enc, ctx.bMgDToks, 0ULL, totalRows, 0u);
    gl_enc_barrier(enc);

    for (uint32_t dl = 0u; dl < ctx->ddesc.n_layers; dl++) {
        GlimmerDraftLayer *dly = ctx.draftLayers[dl];
        uint32_t db = dl * 8u;
        int isLast = (dl + 1u == ctx->ddesc.n_layers);

        if (dl == 0u) {
            mg_enc_rmsnorm(ctx, enc, ctx.bMgH, 0ULL, dly.inputNorm, totalRows,
                           ctx->ddesc.rms_norm_eps, 0u, 1u, 1u);
            gl_enc_barrier(enc);
            MG_ROOF(ctx, enc, RF_D_EMBED);
        }

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 41u + dl * 2u, 1,
                         ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgDDyn, 0ULL, totalRows, 1664u, H, 0u, 0u);
        gl_enc_barrier(enc);

        {
            mg_params_t c0p;
            memset(&c0p, 0, sizeof(c0p));
            c0p.u[0] = totalRows;
            c0p.u[1] = H;
            c0p.u[2] = 0u;
            c0p.u[3] = (uint32_t)ctx->mgDraftIsGs64;
            c0p.u[4] = (!m4d && totalRows >= 2u && totalRows <= 16u) ? 1u : 0u;
            c0p.u[5] = m4d ? 1u : 0u;
            c0p.u[6] = blockR;
            [enc setComputePipelineState:ctx.pMgDraftConvDyn];
            [enc setBuffer:ctx.bMgSub offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
            [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:2];
            [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgDXcBf offset:0 atIndex:4];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:5];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:6];
            [enc setBytes:&c0p length:sizeof(c0p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(H >> 8u, totalRows, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_DYNCONV);

        mg_enc_q4_multi(ctx, enc, ctx.bMgDraftDescs, db, ctx->mgDraftIsGs64,
                        3u, 6144u, ctx.bMgDXcBf, ctx.bMgXt16A,
                        ctx.bMgQ, 0ULL, ctx.bMgDK, 0ULL, ctx.bMgDV, 0ULL, ctx.bMgDV, 0ULL,
                        0ULL, 0ULL, totalRows, H, 4u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_QKVO);

        for (uint32_t k = 0u; k < nAct; k++) {
            uint32_t rowOff = k * blockR;
            mg_params_t qp;
            memset(&qp, 0, sizeof(qp));
            qp.u[0] = blockR;
            qp.u[1] = anchorPos[k];
            qp.u[2] = mg_f2u(ctx->ddesc.rms_norm_eps);
            qp.u[3] = mg_f2u(ctx->ddesc.rope_theta);
            [enc setComputePipelineState:ctx.pMgDraftQnormRope];
            [enc setBuffer:ctx.bMgQ offset:(NSUInteger)((uint64_t)rowOff * 16384ULL) atIndex:0];
            [enc setBuffer:dly.qNorm.buf offset:(NSUInteger)dly.qNorm.off atIndex:1];
            [enc setBytes:&qp length:sizeof(qp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(32u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            mg_params_t kp;
            memset(&kp, 0, sizeof(kp));
            kp.u[0] = blockR;
            kp.u[1] = anchorPos[k];
            kp.u[2] = 0u;
            kp.u[3] = mg_f2u(ctx->ddesc.rms_norm_eps);
            kp.u[4] = mg_f2u(ctx->ddesc.rope_theta);
            [enc setComputePipelineState:ctx.pMgDraftKnormRopeKv];
            [enc setBuffer:ctx.bMgDK offset:(NSUInteger)((uint64_t)rowOff * 4096ULL) atIndex:0];
            [enc setBuffer:ctx.bMgDV offset:(NSUInteger)((uint64_t)rowOff * 4096ULL) atIndex:1];
            [enc setBuffer:dly.kNorm.buf offset:(NSUInteger)dly.kNorm.off atIndex:2];
            [enc setBuffer:ctx.bMgDKBlk offset:(NSUInteger)((uint64_t)rowOff * 2048ULL) atIndex:3];
            [enc setBuffer:ctx.bMgDVBlk offset:(NSUInteger)((uint64_t)rowOff * 2048ULL) atIndex:4];
            [enc setBytes:&kp length:sizeof(kp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(8u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }
        gl_enc_barrier(enc);

        for (uint32_t k = 0u; k < nAct; k++) {
            uint32_t rowOff = k * blockR;
            uint32_t s = slots[k];
            id<MTLBuffer> dkvBuf = (id<MTLBuffer>)ctx.mgSlotDraftKvBufs[s];
            uint32_t xsA = ctx->mgDraftIsGs64 ? 256u : 64u;
            mg_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.u[0] = blockR;
            ap.u[1] = anchorPos[k];
            ap.u[2] = ctx->mgDraftCtxLen[s];
            ap.u[3] = (uint32_t)ctx->mgDraftIsGs64;
            ap.u[4] = m4d ? 0u : totalRows;
            ap.u[5] = rowOff;
            ap.u[6] = m4d ? 0u : 1u;
            [enc setComputePipelineState:ctx.pMgDraftAttnGqa4];
            [enc setBuffer:ctx.bMgQ offset:(NSUInteger)((uint64_t)rowOff * 16384ULL) atIndex:0];
            [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvKOff[dl] atIndex:1];
            [enc setBuffer:dkvBuf offset:(NSUInteger)ctx->mgDraftKvVOff[dl] atIndex:2];
            [enc setBuffer:ctx.bMgDKBlk offset:(NSUInteger)((uint64_t)rowOff * 2048ULL) atIndex:3];
            [enc setBuffer:ctx.bMgDVBlk offset:(NSUInteger)((uint64_t)rowOff * 2048ULL) atIndex:4];
            [enc setBuffer:ctx.bMgAttnBf offset:(NSUInteger)((uint64_t)rowOff * 8192ULL) atIndex:5];
            [enc setBuffer:ctx.bMgXSum offset:(NSUInteger)((uint64_t)rowOff * xsA) atIndex:6];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(8u, blockR, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_ATTN);

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, db + 3u, ctx->mgDraftIsGs64,
                         ctx.bMgAttnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgDConvTmp, 0ULL, totalRows, H, 4096u, 0u, 0u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_QKVO);

        {
            mg_params_t c1p;
            memset(&c1p, 0, sizeof(c1p));
            c1p.u[0] = totalRows;
            c1p.u[1] = blockR;
            c1p.u[2] = mg_f2u(ctx->ddesc.rms_norm_eps);
            c1p.u[3] = 1u;
            c1p.u[4] = 1u;
            c1p.u[5] = m4d ? 0u : 1u;
            c1p.u[6] = 0u;
            c1p.u[7] = m4d ? 1u : 0u;
            [enc setComputePipelineState:ctx.pMgDraftConv1ResNorm];
            [enc setBuffer:ctx.bMgDConvTmp offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
            [enc setBuffer:dly.attnConvBase.buf offset:(NSUInteger)dly.attnConvBase.off atIndex:2];
            [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
            [enc setBuffer:dly.postAttnNorm.buf offset:(NSUInteger)dly.postAttnNorm.off atIndex:4];
            [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:5];
            [enc setBuffer:ctx.bMgSub offset:0 atIndex:6];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:7];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:8];
            [enc setBytes:&c1p length:sizeof(c1p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totalRows, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        gl_enc_barrier(enc);

        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, 42u + dl * 2u, 1,
                         ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                         ctx.bMgDDyn, 0ULL, totalRows, 1664u, H, 0u, 0u);
        gl_enc_barrier(enc);

        {
            mg_params_t c0p;
            memset(&c0p, 0, sizeof(c0p));
            c0p.u[0] = totalRows;
            c0p.u[1] = H;
            c0p.u[2] = 0u;
            c0p.u[3] = (uint32_t)ctx->mgDraftIsGs64;
            c0p.u[4] = (!m4d && totalRows >= 2u && totalRows <= 16u) ? 1u : 0u;
            c0p.u[5] = m4d ? 1u : 0u;
            c0p.u[6] = blockR;
            [enc setComputePipelineState:ctx.pMgDraftConvDyn];
            [enc setBuffer:ctx.bMgSub offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
            [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:2];
            [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
            [enc setBuffer:ctx.bMgDXcBf offset:0 atIndex:4];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:5];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:6];
            [enc setBytes:&c0p length:sizeof(c0p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(H >> 8u, totalRows, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_DYNCONV);

        mg_enc_q4_gu(ctx, enc, ctx.bMgDraftDescs, db + 4u, ctx->mgDraftIsGs64, ctx.bMgDXcBf, totalRows, FF, H);
        gl_enc_barrier(enc);

        int dgu_c16 = mg_use_c16_ks4(ctx, totalRows, ctx->mgDraftIsGs64);
        mg_enc_q4_single(ctx, enc, ctx.bMgDraftDescs, db + 6u, ctx->mgDraftIsGs64,
                         ctx.bMgFfnBf, 0ULL, ctx.bMgXt16B,
                         (dgu_c16 && ctx.pMgReduceXSum16) ? ctx.bMgXSum : ctx.bMgXSumFfn,
                         dgu_c16 ? (ctx.pMgReduceXSum16 ? 0u : 3u) : 2u,
                         ctx.bMgDConvTmp, 0ULL, totalRows, H, FF, 0u, 0u);
        gl_enc_barrier(enc);
        MG_ROOF(ctx, enc, RF_D_FFN);

        {
            GlimmerBufRef *nextNorm = isLast ? ctx.draftFinalNorm : ctx.draftLayers[dl + 1u].inputNorm;
            mg_params_t m1p;
            memset(&m1p, 0, sizeof(m1p));
            m1p.u[0] = totalRows;
            m1p.u[1] = blockR;
            m1p.u[2] = mg_f2u(ctx->ddesc.rms_norm_eps);
            m1p.u[3] = isLast ? 0u : 1u;
            m1p.u[4] = isLast ? 0u : 1u;
            m1p.u[5] = (!m4d && !isLast && totalRows >= 2u && totalRows <= 16u) ? 1u : 0u;
            m1p.u[6] = isLast ? 1u : 0u;
            m1p.u[7] = (isLast ? mg_use_m4_dec(ctx, totalProp) : m4d) ? 1u : 0u;
            [enc setComputePipelineState:ctx.pMgDraftConv1ResNorm];
            [enc setBuffer:ctx.bMgDConvTmp offset:0 atIndex:0];
            [enc setBuffer:ctx.bMgDDyn offset:0 atIndex:1];
            [enc setBuffer:dly.mlpConvBase.buf offset:(NSUInteger)dly.mlpConvBase.off atIndex:2];
            [enc setBuffer:ctx.bMgH offset:0 atIndex:3];
            [enc setBuffer:nextNorm.buf offset:(NSUInteger)nextNorm.off atIndex:4];
            [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:5];
            [enc setBuffer:ctx.bMgSub offset:0 atIndex:6];
            [enc setBuffer:ctx.bMgXSum offset:0 atIndex:7];
            [enc setBuffer:ctx.bMgXt16A offset:0 atIndex:8];
            [enc setBytes:&m1p length:sizeof(m1p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totalRows, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            gl_enc_barrier(enc);
            MG_ROOF(ctx, enc, RF_D_DYNCONV);
        }
    }

    mg_enc_q4_single(ctx, enc, ctx.bMgTargetDescs, ctx->desc.n_layers * 8u, 0,
                     ctx.bMgXnBf, 0ULL, ctx.bMgXt16A, ctx.bMgXSum, 0u,
                     ctx.bMgLogits, 0ULL, totalProp, V, H, 0u, 1u);
    MG_ROOF(ctx, enc, RF_D_LMHEAD);

    if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb) {
        mg_params_t hp;
        memset(&hp, 0, sizeof(hp));
        hp.u[0] = totalProp;
        hp.u[1] = ctx->ddesc.selector_rank;
        hp.u[2] = H;
        [enc setComputePipelineState:ctx.pMgBf16Gemv];
        [enc setBuffer:ctx.bMgXnBf offset:0 atIndex:0];
        [enc setBuffer:ctx.draftSelProj.wBuf offset:(NSUInteger)ctx.draftSelProj.wOff atIndex:1];
        [enc setBuffer:ctx.bMgDSelH offset:0 atIndex:2];
        [enc setBytes:&hp length:sizeof(hp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake((ctx->ddesc.selector_rank + 3u) >> 2u, (totalProp + 7u) >> 3u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    gl_enc_barrier(enc);

    mg_params_t tp1;
    memset(&tp1, 0, sizeof(tp1));
    tp1.u[0] = totalProp;
    tp1.u[1] = V;
    [enc setComputePipelineState:ctx.pMgTop16P1];
    [enc setBuffer:ctx.bMgLogits offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:2];
    [enc setBytes:&tp1 length:sizeof(tp1) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(256u, totalProp, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    gl_enc_barrier(enc);

    [enc setComputePipelineState:ctx.pMgTop16P2];
    [enc setBuffer:ctx.bMgArgPartV offset:0 atIndex:0];
    [enc setBuffer:ctx.bMgArgPartI offset:0 atIndex:1];
    [enc setBuffer:ctx.bMgDTopV offset:0 atIndex:2];
    [enc setBuffer:ctx.bMgDTopI offset:0 atIndex:3];
    [enc setBytes:&tp1 length:sizeof(tp1) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(totalProp, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    gl_enc_barrier(enc);

    if (ctx.draftSelProj && ctx.draftPredCb && ctx.draftSuccCb) {
        uint32_t eos1 = (ctx->desc.n_eos > 0u) ? (uint32_t)ctx->desc.eos_ids[0] : 0xFFFFFFFFu;
        uint32_t eos2 = (ctx->desc.n_eos > 1u) ? (uint32_t)ctx->desc.eos_ids[1] : 0xFFFFFFFFu;
        uint32_t rank = ctx->ddesc.selector_rank;
        for (uint32_t k = 0u; k < nAct; k++) {
            uint32_t s = slots[k];
            uint64_t topOff = (uint64_t)k * propP * 64ULL;
            uint64_t selOff = (uint64_t)k * propP * rank * 4ULL;
            uint64_t tokOff = (uint64_t)k * treeBudget * 4ULL;
            uint64_t metaOff = (uint64_t)s * 64ULL;
            if (useTrees[k]) {
                mg_params_t sp;
                memset(&sp, 0, sizeof(sp));
                sp.u[0] = propP;
                sp.u[1] = anchorToks[k];
                sp.u[2] = anchorPos[k];
                sp.u[3] = treeBudget;
                sp.u[4] = histPacks[k];
                sp.u[5] = rank;
                sp.u[6] = 70u;
                sp.u[7] = eos1;
                sp.u[8] = eos2;
                sp.u[9] = 92u | (20u << 8u);
                sp.u[10] = s;
                sp.u[11] = 0u;
                sp.u[12] = V;
                [enc setComputePipelineState:ctx.pMgDraftSelTree];
                [enc setBuffer:ctx.bMgDTopV offset:(NSUInteger)topOff atIndex:0];
                [enc setBuffer:ctx.bMgDTopI offset:(NSUInteger)topOff atIndex:1];
                [enc setBuffer:ctx.bMgDSelH offset:(NSUInteger)selOff atIndex:2];
                [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:3];
                [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:4];
                [enc setBuffer:ctx.bMgHistToks offset:(NSUInteger)metaOff atIndex:5];
                [enc setBuffer:ctx.bMgToks offset:(NSUInteger)tokOff atIndex:6];
                [enc setBuffer:ctx.bMgPosBuf offset:(NSUInteger)metaOff atIndex:7];
                [enc setBuffer:ctx.bMgTreeMsk offset:(NSUInteger)metaOff atIndex:8];
                [enc setBuffer:ctx.bMgParents offset:(NSUInteger)metaOff atIndex:9];
                [enc setBytes:&sp length:sizeof(sp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
            } else {
                mg_params_t sp;
                memset(&sp, 0, sizeof(sp));
                sp.u[0] = propP;
                sp.u[1] = anchorToks[k];
                sp.u[2] = 16u;
                sp.u[3] = rank;
                sp.u[4] = 0u;
                sp.u[5] = V;
                [enc setComputePipelineState:ctx.pMgDraftSelChain];
                [enc setBuffer:ctx.bMgDTopV offset:(NSUInteger)topOff atIndex:0];
                [enc setBuffer:ctx.bMgDTopI offset:(NSUInteger)topOff atIndex:1];
                [enc setBuffer:ctx.bMgDSelH offset:(NSUInteger)selOff atIndex:2];
                [enc setBuffer:ctx.draftPredCb.buf offset:(NSUInteger)ctx.draftPredCb.off atIndex:3];
                [enc setBuffer:ctx.draftSuccCb.buf offset:(NSUInteger)ctx.draftSuccCb.off atIndex:4];
                [enc setBuffer:ctx.bMgToks offset:(NSUInteger)tokOff atIndex:5];
                [enc setBytes:&sp length:sizeof(sp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
            }
        }
    }
    MG_ROOF(ctx, enc, RF_D_TOPK);
}

static int gl_req_push_token(gl_req_t *r, int32_t tid, double dt)
{
    pthread_mutex_lock(&r->mu);
    if (r->cancelled) {
        pthread_mutex_unlock(&r->mu);
        return 1;
    }
    if (r->tok_tail == r->tok_cap) {
        size_t ncap = r->tok_cap ? (r->tok_cap * 2u) : 64u;
        int32_t *ni = realloc(r->tok_ids, ncap * sizeof(int32_t));
        double *nd = realloc(r->tok_dt, ncap * sizeof(double));
        if (!ni || !nd) {
            if (ni) r->tok_ids = ni;
            if (nd) r->tok_dt = nd;
            pthread_mutex_unlock(&r->mu);
            return 1;
        }
        r->tok_ids = ni;
        r->tok_dt = nd;
        r->tok_cap = ncap;
    }
    r->tok_ids[r->tok_tail] = tid;
    r->tok_dt[r->tok_tail] = dt;
    r->tok_tail++;
    pthread_cond_signal(&r->cv);
    pthread_mutex_unlock(&r->mu);
    return 0;
}

static void gl_req_finish(gl_req_t *r, GlimmerCtx *ctx, int rc)
{
    double t_dec = gl_now_sec() - r->t_dec0;
    if (t_dec < 0.0) t_dec = 0.0;
    int dec_toks = (r->n_gen > 1) ? (r->n_gen - 1) : 1;
    if (r->sam_ok) {
        nc_sam_free(&r->sam);
        r->sam_ok = 0;
    }
    if (ctx && ctx->profile) {
        double nvs = r->verify_steps ? (double)r->verify_steps : 1.0;
        double mean_cyc = r->verify_steps ? ((double)dec_toks / nvs) : 1.0;
        double acc_pct = (r->total_drafted > 0)
            ? (100.0 * (double)r->total_accepted / (double)r->total_drafted) : 0.0;
        fprintf(stderr,
                "[prof-mg slot=%d] prompt=%zu gen=%d | pf_wall=%.1fms | "
                "dec_wall=%.1fms (gpu=%.1fms) | steps=%u accept=%.1f%% (%.2f tok/step, %.2fms/step gpu / %.2fms/step wall)\n",
                r->slot, r->n_prompt, r->n_gen, r->t_pf * 1e3,
                t_dec * 1e3, r->gpu_dec * 1e3, r->verify_steps, acc_pct, mean_cyc,
                r->gpu_dec * 1e3 / nvs, t_dec * 1e3 / nvs);
        fflush(stderr);
    }
    pthread_mutex_lock(&r->mu);
    r->stats.prompt_tokens = r->n_prompt;
    r->stats.cached_tokens = 0u;
    r->stats.gen_tokens = r->n_gen;
    r->stats.prefill_sec = r->t_pf;
    r->stats.decode_sec = t_dec;
    r->stats.prefill_tps = (double)(r->n_prompt > 0 ? r->n_prompt : 1) / (r->t_pf > 0.0 ? r->t_pf : 1e-9);
    r->stats.decode_tps = (double)dec_toks / (t_dec > 0.0 ? t_dec : 1e-9);
    r->stats.gpu_decode_tps = (r->gpu_dec > 0.0) ? ((double)dec_toks / r->gpu_dec) : 0.0;
    r->stats.accept_rate = (r->total_drafted > 0)
        ? (100.0 * (double)r->total_accepted / (double)r->total_drafted) : 0.0;
    r->stats.mean_accept = (r->verify_steps > 0u) ? ((double)dec_toks / (double)r->verify_steps) : 1.0;
    r->stats.stop_reason = r->stop_reason;
    r->rc = rc;
    r->done = 1;
    pthread_cond_signal(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

static void gl_init_req_state(gl_req_t *r, GlimmerCtx *ctx)
{
    r->max_new = (r->params.max_tokens > 0) ? r->params.max_tokens : 256;
    r->temp = r->params.temperature;
    r->top_p = (r->params.top_p > 0.0f) ? r->params.top_p : 1.0f;
    r->top_k = r->params.top_k;
    r->do_sample = (r->temp > 1e-5f);
    r->rng = r->params.seed;
    if (r->rng == 0) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        r->rng = ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec ^ (uint64_t)(uintptr_t)r;
        if (r->rng == 0) r->rng = 0x9e3779b97f4a7c15ULL;
    }
    r->ema_depth = 3.0;
    r->cur_block_r = (ctx->hasMgMetal4Dec16 && !ctx->mgLargeGpu && ctx->mgDraftAdaptive && ctx->nDraft >= 7) ? 16u : 8u;
    r->tree_mode = ctx->mgUseTree;
    r->draft_synced = 0;
    r->pending_compact_depth = 0u;
    r->pending_compact_pos = 0u;
    r->pending_draft_commit = 0u;
    r->pending_draft_pos = 0u;
    r->prev_row_off = 0u;
    const char *no_sam = getenv("MLXASM_NO_SAM");
    if (ctx->hasDraft && ctx->nDraft > 0 && !r->do_sample && (!no_sam || atoi(no_sam) == 0)) {
        size_t cap = r->n_prompt + (size_t)r->max_new + 64u;
        if (cap > ctx->maxCtx) cap = ctx->maxCtx;
        if (nc_sam_init(&r->sam, cap) == 0) {
            r->sam_ok = 1;
            nc_sam_sync_prompt(&r->sam, r->prompt_ids, r->n_prompt);
        }
    }
}

static int gl_worker_flush_pending(GlimmerCtx *ctx, gl_req_t **active, int commit_draft)
{
    uint32_t c_slots[GL_MAX_SLOTS];
    uint32_t c_lens[GL_MAX_SLOTS];
    uint32_t c_offs[GL_MAX_SLOTS];
    uint32_t c_pos[GL_MAX_SLOTS];
    uint32_t n_c = 0u;
    uint32_t total_t = 0u;
    uint32_t any_cmp = 0u;
    uint32_t slot_mask = 0u;
    uint32_t *rmap = (uint32_t *)ctx.bMgRowMap.contents;

    for (int s = 0; s < GL_MAX_SLOTS; s++) {
        gl_req_t *r = active[s];
        if (!r) continue;
        if (r->pending_compact_depth > 0u) {
            any_cmp = 1u;
            slot_mask |= (1u << s);
        }
        if (commit_draft && ctx->hasDraft && r->draft_synced && r->pending_draft_commit > 0u) {
            const uint32_t *path = (const uint32_t *)ctx.bMgPathBuf.contents + (size_t)s * 16u;
            c_slots[n_c] = (uint32_t)s;
            c_lens[n_c] = r->pending_draft_commit;
            c_offs[n_c] = total_t;
            c_pos[n_c] = r->pending_draft_pos;
            for (uint32_t d = 0u; d < r->pending_draft_commit; d++) {
                rmap[total_t + d] = r->prev_row_off + ((d == 0u) ? 0u : path[d]);
            }
            total_t += r->pending_draft_commit;
            n_c++;
            slot_mask |= (1u << s);
        } else if (!commit_draft && r->pending_draft_commit > 0u) {
            r->pending_draft_commit = 0u;
            r->draft_synced = 0;
        }
    }

    if (!any_cmp && total_t == 0u) return 0;

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    mg_enc_use_resources(ctx, enc, slot_mask);
    for (int s = 0; s < GL_MAX_SLOTS; s++) {
        gl_req_t *r = active[s];
        if (r && r->pending_compact_depth > 0u) {
            mg_enc_compact_kv_lane(ctx, enc, (uint32_t)s, r->pending_compact_pos, r->pending_compact_depth);
            r->pending_compact_depth = 0u;
        }
    }
    if (total_t > 0u) {
        mg_enc_gather_trace(ctx, enc, total_t);
        gl_enc_barrier(enc);
        mg_enc_draft_commit_batch(ctx, enc, ctx.bMgTraceGather, 0ULL, n_c, c_slots, c_lens, c_offs, c_pos, total_t);
        for (uint32_t k = 0u; k < n_c; k++) {
            active[c_slots[k]]->pending_draft_commit = 0u;
        }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return (cb.status == MTLCommandBufferStatusCompleted) ? 0 : -1;
}

static void *gl_worker_main(void *arg)
{
    glimmer_engine_t *eng = (glimmer_engine_t *)arg;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)eng->box;
    gl_req_t *active[GL_MAX_SLOTS];
    memset(active, 0, sizeof(active));
    int n_active = 0;
    uint32_t pf_chunk = ctx->mgMaxChunk;
    const char *ck_env = getenv("MLXASM_PF_CHUNK");
    if (ck_env && atoi(ck_env) >= 1 && (uint32_t)atoi(ck_env) <= ctx->mgMaxChunk) {
        pf_chunk = (uint32_t)atoi(ck_env);
    }
    int max_draft_batch = 4;
    const char *mdb_env = getenv("MLXASM_MAX_DRAFT_BATCH");
    if (mdb_env) max_draft_batch = atoi(mdb_env);
    long batch_wait_us = 1000L;
    const char *bw_env = getenv("MLXASM_BATCH_WAIT_US");
    if (bw_env) batch_wait_us = atol(bw_env);
    const char *no_tree_env = getenv("MLXASM_NO_TREE");
    const char *force_tree_env = getenv("MLXASM_FORCE_TREE");
    int tree_policy = 0;
    if (no_tree_env && atoi(no_tree_env) != 0) tree_policy = -1;
    else if (force_tree_env && atoi(force_tree_env) != 0) tree_policy = 1;
    static int s_mg_prof2 = 0;

    for (;;) {
        @autoreleasepool {
            pthread_mutex_lock(&eng->mu);
            while (!eng->shutdown && n_active == 0 && eng->n_pending == 0) {
                pthread_cond_wait(&eng->cv, &eng->mu);
            }
            if (eng->shutdown && n_active == 0) {
                pthread_mutex_unlock(&eng->mu);
                break;
            }

            if (n_active == 0 && eng->n_pending > 0 && eng->n_pending < GL_MAX_SLOTS && batch_wait_us > 0L) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += batch_wait_us * 1000L;
                while (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1000000000L;
                }
                while (!eng->shutdown && eng->n_pending < GL_MAX_SLOTS) {
                    if (pthread_cond_timedwait(&eng->cv, &eng->mu, &ts) != 0) break;
                }
            }

            gl_req_t *admitted[GL_MAX_SLOTS];
            int n_admitted = 0;
            while (eng->n_pending > 0 && n_active < GL_MAX_SLOTS) {
                int free_s = -1;
                for (int s = 0; s < GL_MAX_SLOTS; s++) {
                    if (!active[s]) { free_s = s; break; }
                }
                if (free_s < 0) break;
                gl_req_t *r = eng->pending[0];
                for (int i = 1; i < eng->n_pending; i++) eng->pending[i - 1] = eng->pending[i];
                eng->n_pending--;
                r->slot = free_s;
                active[free_s] = r;
                n_active++;
                admitted[n_admitted++] = r;
            }
            pthread_mutex_unlock(&eng->mu);

            if (n_admitted > 0) {
                int keep_draft_state = (ctx->hasDraft && ctx->nDraft > 0 && n_active <= max_draft_batch);
                if (gl_worker_flush_pending(ctx, active, keep_draft_state) != 0) {
                    for (int s = 0; s < GL_MAX_SLOTS; s++) {
                        if (active[s]) {
                            gl_req_t *r = active[s];
                            active[s] = NULL;
                            n_active--;
                            gl_req_finish(r, ctx, -1);
                        }
                    }
                    continue;
                }

                int a_idx = 0;
                while (a_idx < n_admitted) {
                    int b_end = a_idx;
                    size_t sum_t = 0u;
                    while (b_end < n_admitted) {
                        size_t np = admitted[b_end]->n_prompt;
                        if (np == 0u || np >= ctx->maxCtx || np > pf_chunk) break;
                        if (sum_t + np > pf_chunk) break;
                        sum_t += np;
                        b_end++;
                    }
                    int n_grp = b_end - a_idx;
                    if (n_grp >= 2) {
                        uint32_t pf_slots[GL_MAX_SLOTS];
                        uint32_t pf_mbs[GL_MAX_SLOTS];
                        uint32_t pf_bpos[GL_MAX_SLOTS];
                        uint32_t pf_roffs[GL_MAX_SLOTS];
                        uint32_t pf_z[GL_MAX_SLOTS];
                        uint32_t fin_rows[GL_MAX_SLOTS];
                        uint32_t slot_mask = 0u;
                        uint32_t cur_off = 0u;
                        uint32_t *tok_dst = (uint32_t *)ctx.bMgToks.contents;
                        uint32_t *rmap = (uint32_t *)ctx.bMgRowMap.contents;
                        int slot_ok = 1;
                        for (int gi = 0; gi < n_grp; gi++) {
                            gl_req_t *r = admitted[a_idx + gi];
                            if (gl_mg_ensure_slot(ctx, (uint32_t)r->slot) != 0) { slot_ok = 0; break; }
                            ctx->mgDraftCtxLen[r->slot] = 0u;
                            gl_init_req_state(r, ctx);
                            pf_slots[gi] = (uint32_t)r->slot;
                            pf_mbs[gi] = (uint32_t)r->n_prompt;
                            pf_bpos[gi] = 0u;
                            pf_roffs[gi] = cur_off;
                            pf_z[gi] = 0u;
                            fin_rows[gi] = cur_off + (uint32_t)r->n_prompt - 1u;
                            rmap[gi] = fin_rows[gi];
                            slot_mask |= (1u << r->slot);
                            for (uint32_t i = 0u; i < (uint32_t)r->n_prompt; i++) {
                                int32_t tid = r->prompt_ids[i];
                                tok_dst[cur_off + i] = (tid >= 0 && (uint32_t)tid < ctx->desc.vocab_size) ? (uint32_t)tid : 0u;
                            }
                            cur_off += (uint32_t)r->n_prompt;
                        }
                        if (!slot_ok) {
                            for (int gi = 0; gi < n_grp; gi++) {
                                gl_req_t *r = admitted[a_idx + gi];
                                active[r->slot] = NULL;
                                n_active--;
                                gl_req_finish(r, ctx, -1);
                            }
                        } else {
                            int do_pf_draft = (ctx->hasDraft && ctx->nDraft > 0 && n_active <= max_draft_batch);
                            double t_pf0 = gl_now_sec();
                            id<MTLCommandBuffer> cb_pf = [ctx.queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb_pf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            mg_enc_use_resources(ctx, enc, slot_mask);
                            mg_enc_target_forward_batch(ctx, enc, (uint32_t)n_grp, pf_slots, pf_mbs, pf_bpos,
                                                        pf_roffs, pf_z, pf_z, cur_off, 0u,
                                                        (uint32_t)n_grp, fin_rows, do_pf_draft ? 1u : 0u, 0ULL);
                            if (do_pf_draft) {
                                gl_enc_barrier(enc);
                                mg_enc_draft_commit_batch(ctx, enc, ctx.bMgTrace, 0ULL, (uint32_t)n_grp,
                                                          pf_slots, pf_mbs, pf_roffs, pf_bpos, cur_off);
                            }
                            [enc endEncoding];
                            [cb_pf commit];
                            [cb_pf waitUntilCompleted];
                            double t_pf = gl_now_sec() - t_pf0;
                            double t_dec0 = gl_now_sec();
                            int pf_ok = (cb_pf.status == MTLCommandBufferStatusCompleted);
                            const uint32_t *preds = (const uint32_t *)ctx.bMgArgOut.contents;
                            for (int gi = 0; gi < n_grp; gi++) {
                                gl_req_t *r = admitted[a_idx + gi];
                                if (!pf_ok) {
                                    active[r->slot] = NULL;
                                    n_active--;
                                    gl_req_finish(r, ctx, -1);
                                    continue;
                                }
                                r->t_pf = t_pf;
                                r->t_dec0 = t_dec0;
                                r->pos = (uint32_t)r->n_prompt;
                                r->draft_synced = do_pf_draft ? 1 : 0;
                                int32_t next = r->do_sample
                                    ? sample_logits_cpu((const float *)ctx.bMgLogits.contents + (size_t)gi * ctx->desc.vocab_size,
                                                        ctx->desc.vocab_size, r->temp, r->top_p, r->top_k, &r->rng)
                                    : (int32_t)preds[gi];
                                ctx->lastLogitRow = (uint32_t)gi;
                                if (next < 0 || hf_tokenizer_is_eos(&ctx->tok, next)) {
                                    r->stop_reason = 1;
                                    active[r->slot] = NULL;
                                    n_active--;
                                    gl_req_finish(r, ctx, 0);
                                } else {
                                    r->n_gen = 1;
                                    if (gl_req_push_token(r, next, 0.0) != 0) {
                                        r->stop_reason = 2;
                                        active[r->slot] = NULL;
                                        n_active--;
                                        gl_req_finish(r, ctx, 0);
                                    } else if (r->n_gen >= r->max_new || r->pos >= ctx->maxCtx) {
                                        r->stop_reason = 0;
                                        active[r->slot] = NULL;
                                        n_active--;
                                        gl_req_finish(r, ctx, 0);
                                    } else {
                                        r->next_tok = next;
                                    }
                                }
                            }
                        }
                        a_idx = b_end;
                    } else {
                        gl_req_t *r = admitted[a_idx];
                        a_idx++;
                        if (r->n_prompt == 0u || r->n_prompt >= ctx->maxCtx ||
                            gl_mg_ensure_slot(ctx, (uint32_t)r->slot) != 0) {
                            active[r->slot] = NULL;
                            n_active--;
                            gl_req_finish(r, ctx, -1);
                            continue;
                        }
                        ctx->mgDraftCtxLen[r->slot] = 0u;
                        gl_init_req_state(r, ctx);
                        int do_pf_draft = (ctx->hasDraft && ctx->nDraft > 0 && n_active <= max_draft_batch);
                        double t_pf0 = gl_now_sec();
                        uint32_t pos = 0u;
                        int pf_ok = 1;
                        int32_t next = -1;
                        while (pos < (uint32_t)r->n_prompt) {
                            uint32_t end = pos + pf_chunk;
                            if (end > (uint32_t)r->n_prompt) end = (uint32_t)r->n_prompt;
                            uint32_t chunk = end - pos;
                            int is_last = (end == (uint32_t)r->n_prompt);
                            uint32_t *tok_dst = (uint32_t *)ctx.bMgToks.contents;
                            for (uint32_t i = 0u; i < chunk; i++) {
                                int32_t tid = r->prompt_ids[pos + i];
                                tok_dst[i] = (tid >= 0 && (uint32_t)tid < ctx->desc.vocab_size) ? (uint32_t)tid : 0u;
                            }
                            double t_cb0 = gl_now_sec();
                            id<MTLCommandBuffer> cb_pf = [ctx.queue commandBuffer];
                            id<MTLComputeCommandEncoder> enc = [cb_pf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            mg_enc_use_resources(ctx, enc, 1u << r->slot);
                            int do_pf_roof = (ctx->mgRoofline && chunk >= 64u &&
                                              s_mg_roof.lastUnsplitCnt[0] >= 1u && !(s_mg_roof.doneMask & 1u));
                            if (do_pf_roof) {
                                memset(s_mg_roof.sec, 0, sizeof(s_mg_roof.sec));
                                memset(s_mg_roof.calls, 0, sizeof(s_mg_roof.calls));
                                s_mg_roof.active = 1;
                                s_mg_roof.slotMask = 1u << r->slot;
                                s_mg_roof.cbPtr = &cb_pf;
                                s_mg_roof.encPtr = &enc;
                            }
                            mg_enc_target_forward(ctx, enc, (uint32_t)r->slot, chunk, pos,
                                                  is_last ? 0u : 2u, chunk - 1u,
                                                  do_pf_draft ? 1u : 0u, 0u, 0ULL);
                            if (do_pf_draft) {
                                gl_enc_barrier(enc);
                                mg_enc_draft_commit(ctx, enc, (uint32_t)r->slot, chunk, pos, 0u);
                                MG_ROOF(ctx, enc, RF_D_COMMIT);
                            }
                            if (do_pf_roof) s_mg_roof.active = 0;
                            [enc endEncoding];
                            [cb_pf commit];
                            [cb_pf waitUntilCompleted];
                            double t_cbw = (gl_now_sec() - t_cb0) * 1e3;
                            if (cb_pf.status != MTLCommandBufferStatusCompleted) { pf_ok = 0; break; }
                            double dt = cb_pf.GPUEndTime - cb_pf.GPUStartTime;
                            if (dt > 0.0) ctx->profPfTarget += dt;
                            if (ctx->mgRoofline && chunk >= 64u) {
                                if (do_pf_roof) {
                                    s_mg_roof.doneMask |= 1u;
                                    mg_roof_print(ctx, "PREFILL", 1u, chunk, 0u, pos, 0,
                                                  s_mg_roof.lastUnsplitGpu[0], s_mg_roof.lastUnsplitWall[0]);
                                } else {
                                    s_mg_roof.lastUnsplitGpu[0] = dt * 1e3;
                                    s_mg_roof.lastUnsplitWall[0] = t_cbw;
                                    s_mg_roof.lastUnsplitCnt[0]++;
                                }
                            }
                            pos += chunk;
                            if (is_last) {
                                ctx->lastLogitRow = 0u;
                                next = r->do_sample
                                    ? sample_logits_cpu((const float *)ctx.bMgLogits.contents, ctx->desc.vocab_size,
                                                        r->temp, r->top_p, r->top_k, &r->rng)
                                    : (int32_t)((const uint32_t *)ctx.bMgArgOut.contents)[0];
                            }
                        }
                        if (!pf_ok) {
                            active[r->slot] = NULL;
                            n_active--;
                            gl_req_finish(r, ctx, -1);
                            continue;
                        }
                        r->t_pf = gl_now_sec() - t_pf0;
                        r->t_dec0 = gl_now_sec();
                        r->pos = pos;
                        r->draft_synced = do_pf_draft ? 1 : 0;
                        if (next < 0 || hf_tokenizer_is_eos(&ctx->tok, next)) {
                            r->stop_reason = 1;
                            active[r->slot] = NULL;
                            n_active--;
                            gl_req_finish(r, ctx, 0);
                        } else {
                            r->n_gen = 1;
                            if (gl_req_push_token(r, next, 0.0) != 0) {
                                r->stop_reason = 2;
                                active[r->slot] = NULL;
                                n_active--;
                                gl_req_finish(r, ctx, 0);
                            } else if (r->n_gen >= r->max_new || r->pos >= ctx->maxCtx) {
                                r->stop_reason = 0;
                                active[r->slot] = NULL;
                                n_active--;
                                gl_req_finish(r, ctx, 0);
                            } else {
                                r->next_tok = next;
                            }
                        }
                    }
                }
            }

            if (n_active == 0) continue;

            gl_req_t *b_reqs[GL_MAX_SLOTS];
            uint32_t b_slots[GL_MAX_SLOTS];
            uint32_t nAct = 0u;
            for (int s = 0; s < GL_MAX_SLOTS; s++) {
                if (!active[s]) continue;
                gl_req_t *r = active[s];
                pthread_mutex_lock(&r->mu);
                int cxl = r->cancelled;
                pthread_mutex_unlock(&r->mu);
                if (cxl) {
                    r->stop_reason = 2;
                    active[s] = NULL;
                    n_active--;
                    gl_req_finish(r, ctx, 0);
                    continue;
                }
                b_reqs[nAct] = r;
                b_slots[nAct] = (uint32_t)s;
                nAct++;
            }
            if (nAct == 0u) continue;

            uint32_t blockR = 1u;
            if (ctx->hasDraft && ctx->nDraft > 0 && (int)nAct <= max_draft_batch) {
                uint32_t max_blk = (ctx->ddesc.block_size > 1u && ctx->ddesc.block_size <= 16u)
                    ? ctx->ddesc.block_size : 16u;
                uint32_t target_r = 4u;
                if (nAct == 1u) {
                    if (ctx->mgDraftKOv >= 2u) {
                        target_r = ctx->mgDraftKOv;
                    } else if (ctx->mgDraftAdaptive && ctx->nDraft >= 7 && max_blk >= 16u) {
                        gl_req_t *r0 = b_reqs[0];
                        if (ctx->hasMgMetal4Dec16) {
                            if (r0->cur_block_r < 16u && r0->ema_depth >= 2.6) r0->cur_block_r = 16u;
                            else if (r0->cur_block_r == 16u && r0->ema_depth < 2.2) r0->cur_block_r = 8u;
                        } else {
                            if (r0->cur_block_r == 8u && r0->ema_depth >= 6.4) r0->cur_block_r = 16u;
                            else if (r0->cur_block_r > 8u && r0->ema_depth < 9.5) r0->cur_block_r = 8u;
                        }
                        target_r = r0->cur_block_r;
                    } else {
                        target_r = (uint32_t)(1 + ctx->nDraft);
                    }
                    if (target_r > max_blk) target_r = max_blk;
                } else {
                    target_r = (nAct == 2u && ctx->hasMgMetal4Dec16 && ctx->mgDraftAdaptive) ? 8u : 4u;
                    if (target_r > (uint32_t)(1 + ctx->nDraft)) target_r = (uint32_t)(1 + ctx->nDraft);
                    if (nAct * target_r > 16u) target_r = 16u / nAct;
                }
                if (target_r > 16u) target_r = 16u;
                int all_ok = (target_r >= 2u);
                for (uint32_t k = 0u; k < nAct && all_ok; k++) {
                    gl_req_t *r = b_reqs[k];
                    if (r->do_sample || !r->draft_synced ||
                        r->n_gen + 1 >= r->max_new || r->pos + target_r > ctx->maxCtx) {
                        all_ok = 0;
                    }
                }
                if (all_ok) blockR = target_r;
            }

            if (blockR >= 2u) {
                uint32_t treeBudget = blockR;
                uint32_t totalM = nAct * treeBudget;
                uint32_t anchorToks[GL_MAX_SLOTS];
                uint32_t anchorPos[GL_MAX_SLOTS];
                uint32_t rowOffs[GL_MAX_SLOTS];
                uint32_t mBs[GL_MAX_SLOTS];
                uint32_t histPacks[GL_MAX_SLOTS];
                uint32_t useTrees[GL_MAX_SLOTS];
                uint32_t c_slots[GL_MAX_SLOTS];
                uint32_t c_lens[GL_MAX_SLOTS];
                uint32_t c_offs[GL_MAX_SLOTS];
                uint32_t c_pos[GL_MAX_SLOTS];
                uint32_t n_c = 0u;
                uint32_t total_c = 0u;
                uint32_t any_cmp = 0u;
                uint32_t slot_mask = 0u;
                uint32_t *rmap = (uint32_t *)ctx.bMgRowMap.contents;
                uint32_t *dtoks = (uint32_t *)ctx.bMgDToks.contents;
                int32_t sam_toks[16];

                for (uint32_t k = 0u; k < nAct; k++) {
                    gl_req_t *r = b_reqs[k];
                    uint32_t s = b_slots[k];
                    slot_mask |= (1u << s);
                    anchorToks[k] = (uint32_t)r->next_tok;
                    anchorPos[k] = r->pos;
                    rowOffs[k] = k * treeBudget;
                    mBs[k] = treeBudget;

                    int uTree = 1;
                    if (tree_policy < 0) uTree = 0;
                    else if (tree_policy > 0) uTree = 1;
                    else if (treeBudget >= 8u) {
                        if (r->tree_mode && r->ema_depth >= 3.4) r->tree_mode = 0;
                        else if (!r->tree_mode && r->ema_depth < 2.9) r->tree_mode = 1;
                        uTree = r->tree_mode;
                    } else {
                        uTree = 1;
                    }
                    useTrees[k] = (uint32_t)uTree;

                    uint32_t hp = 0u;
                    if (uTree && r->sam_ok) {
                        int max_d = (int)(treeBudget - 1u);
                        nc_sam_match_t sm = nc_sam_draft_after(&r->sam, &r->next_tok, 1, 3, max_d, sam_toks);
                        if (sm.n_draft > 0) {
                            uint32_t hcnt = (uint32_t)sm.n_draft;
                            if (hcnt > 7u) hcnt = 7u;
                            uint32_t mlen = (sm.match_len > 127) ? 127u : (uint32_t)sm.match_len;
                            uint32_t *hdst = (uint32_t *)ctx.bMgHistToks.contents + (size_t)s * 16u;
                            for (uint32_t i = 0u; i < hcnt; i++) hdst[i] = (uint32_t)sam_toks[i];
                            hp = hcnt | (mlen << 4u);
                        }
                    }
                    histPacks[k] = hp;

                    dtoks[k * blockR] = (uint32_t)r->next_tok;
                    for (uint32_t i = 1u; i < blockR; i++) {
                        dtoks[k * blockR + i] = (uint32_t)ctx->ddesc.mask_token_id;
                    }

                    if (r->pending_compact_depth > 0u) any_cmp = 1u;
                    if (r->pending_draft_commit > 0u) {
                        const uint32_t *path = (const uint32_t *)ctx.bMgPathBuf.contents + (size_t)s * 16u;
                        c_slots[n_c] = s;
                        c_lens[n_c] = r->pending_draft_commit;
                        c_offs[n_c] = total_c;
                        c_pos[n_c] = r->pending_draft_pos;
                        for (uint32_t d = 0u; d < r->pending_draft_commit; d++) {
                            rmap[total_c + d] = r->prev_row_off + ((d == 0u) ? 0u : path[d]);
                        }
                        total_c += r->pending_draft_commit;
                        n_c++;
                    }
                }

                if (nAct >= 2u) {
                    uint32_t *pmap = rmap + 256u;
                    uint32_t p_idx = 0u;
                    for (uint32_t k = 0u; k < nAct; k++) {
                        for (uint32_t i = 1u; i < blockR; i++) {
                            pmap[p_idx++] = k * blockR + i;
                        }
                    }
                }

                double step_gpu = 0.0;
                int step_ok = 1;
                int do_split_prof = (nAct == 1u && ctx->profile >= 2 && !s_mg_prof2);
                if (do_split_prof) {
                    s_mg_prof2 = 1;
                    id<MTLCommandBuffer> cb1 = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    mg_enc_use_resources(ctx, enc1, slot_mask);
                    if (b_reqs[0]->pending_compact_depth > 0u) {
                        mg_enc_compact_kv_trace(ctx, enc1, b_slots[0], b_reqs[0]->pending_compact_pos,
                                                b_reqs[0]->pending_compact_depth);
                        gl_enc_barrier(enc1);
                        b_reqs[0]->pending_compact_depth = 0u;
                    }
                    if (b_reqs[0]->pending_draft_commit > 0u) {
                        mg_enc_draft_commit(ctx, enc1, b_slots[0], b_reqs[0]->pending_draft_commit,
                                            b_reqs[0]->pending_draft_pos, 0u);
                        gl_enc_barrier(enc1);
                        b_reqs[0]->pending_draft_commit = 0u;
                    }
                    mg_enc_draft_propose_batch(ctx, enc1, nAct, b_slots, anchorToks, anchorPos,
                                               blockR, treeBudget, histPacks, useTrees);
                    [enc1 endEncoding];
                    [cb1 commit];
                    [cb1 waitUntilCompleted];
                    if (cb1.status != MTLCommandBufferStatusCompleted) step_ok = 0;
                    double dt1 = cb1.GPUEndTime - cb1.GPUStartTime;

                    double dt2 = 0.0;
                    if (step_ok) {
                        id<MTLCommandBuffer> cb2 = [ctx.queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        mg_enc_use_resources(ctx, enc2, slot_mask);
                        mg_enc_target_forward_batch(ctx, enc2, nAct, b_slots, mBs, anchorPos, rowOffs,
                                                    useTrees, useTrees, totalM, 3u, 0u, NULL, 1u, 0ULL);
                        [enc2 endEncoding];
                        [cb2 commit];
                        [cb2 waitUntilCompleted];
                        if (cb2.status != MTLCommandBufferStatusCompleted) step_ok = 0;
                        dt2 = cb2.GPUEndTime - cb2.GPUStartTime;
                    }
                    if (step_ok) {
                        fprintf(stderr, "[prof2-mg M=%u pos=%u] draft=%.2fms target=%.2fms total=%.2fms\n",
                                totalM, anchorPos[0], dt1 * 1e3, dt2 * 1e3, (dt1 + dt2) * 1e3);
                        step_gpu = dt1 + dt2;
                        ctx->profDecDraftProp += dt1;
                        ctx->profDecTarget += dt2;
                    }
                } else {
                    uint32_t rf_sig = (nAct << 16u) | totalM;
                    int rf_slot = (nAct == 1u && totalM <= 8u) ? 2 : 3;
                    int do_df_roof = (ctx->mgRoofline && s_mg_roof.lastUnsplitSig[rf_slot] == rf_sig &&
                                      s_mg_roof.lastUnsplitCnt[rf_slot] == 2u);
                    double t_cb0 = gl_now_sec();
                    id<MTLCommandBuffer> cb_v = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb_v computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    mg_enc_use_resources(ctx, enc, slot_mask);
                    if (do_df_roof) {
                        memset(s_mg_roof.sec, 0, sizeof(s_mg_roof.sec));
                        memset(s_mg_roof.calls, 0, sizeof(s_mg_roof.calls));
                        s_mg_roof.active = 1;
                        s_mg_roof.slotMask = slot_mask;
                        s_mg_roof.cbPtr = &cb_v;
                        s_mg_roof.encPtr = &enc;
                    }
                    if (nAct == 1u) {
                        if (b_reqs[0]->pending_compact_depth > 0u) {
                            mg_enc_compact_kv_trace(ctx, enc, b_slots[0], b_reqs[0]->pending_compact_pos,
                                                    b_reqs[0]->pending_compact_depth);
                            gl_enc_barrier(enc);
                            b_reqs[0]->pending_compact_depth = 0u;
                        }
                        if (b_reqs[0]->pending_draft_commit > 0u) {
                            mg_enc_draft_commit(ctx, enc, b_slots[0], b_reqs[0]->pending_draft_commit,
                                                b_reqs[0]->pending_draft_pos, 0u);
                            gl_enc_barrier(enc);
                            b_reqs[0]->pending_draft_commit = 0u;
                            MG_ROOF(ctx, enc, RF_D_COMMIT);
                        }
                    } else if (any_cmp || total_c > 0u) {
                        for (uint32_t k = 0u; k < nAct; k++) {
                            if (b_reqs[k]->pending_compact_depth > 0u) {
                                mg_enc_compact_kv_lane(ctx, enc, b_slots[k], b_reqs[k]->pending_compact_pos,
                                                       b_reqs[k]->pending_compact_depth);
                                b_reqs[k]->pending_compact_depth = 0u;
                            }
                        }
                        if (total_c > 0u) {
                            mg_enc_gather_trace(ctx, enc, total_c);
                        }
                        gl_enc_barrier(enc);
                        if (total_c > 0u) {
                            mg_enc_draft_commit_batch(ctx, enc, ctx.bMgTraceGather, 0ULL,
                                                      n_c, c_slots, c_lens, c_offs, c_pos, total_c);
                            for (uint32_t k = 0u; k < n_c; k++) {
                                active[c_slots[k]]->pending_draft_commit = 0u;
                            }
                            gl_enc_barrier(enc);
                        }
                        MG_ROOF(ctx, enc, RF_D_COMMIT);
                    }
                    mg_enc_draft_propose_batch(ctx, enc, nAct, b_slots, anchorToks, anchorPos,
                                               blockR, treeBudget, histPacks, useTrees);
                    gl_enc_barrier(enc);
                    mg_enc_target_forward_batch(ctx, enc, nAct, b_slots, mBs, anchorPos, rowOffs,
                                                useTrees, useTrees, totalM, 3u, 0u, NULL, 1u, 0ULL);
                    if (do_df_roof) s_mg_roof.active = 0;
                    [enc endEncoding];
                    [cb_v commit];
                    [cb_v waitUntilCompleted];
                    double t_cbw = (gl_now_sec() - t_cb0) * 1e3;
                    if (cb_v.status != MTLCommandBufferStatusCompleted) {
                        fprintf(stderr, "glimmer: tiled verify failed nAct=%u totalM=%u err=%s\n",
                                nAct, totalM, cb_v.error ? cb_v.error.localizedDescription.UTF8String : "unknown");
                        step_ok = 0;
                    } else {
                        step_gpu = cb_v.GPUEndTime - cb_v.GPUStartTime;
                        if (step_gpu > 0.0) ctx->profDecTarget += step_gpu;
                        if (ctx->mgRoofline) {
                            if (do_df_roof) {
                                s_mg_roof.lastUnsplitCnt[rf_slot]++;
                                mg_roof_print(ctx, "DFLASH2", nAct, totalM, nAct * (blockR - 1u), anchorPos[0], 1,
                                              s_mg_roof.lastUnsplitGpu[rf_slot], s_mg_roof.lastUnsplitWall[rf_slot]);
                            } else {
                                if (s_mg_roof.lastUnsplitSig[rf_slot] != rf_sig) {
                                    s_mg_roof.lastUnsplitSig[rf_slot] = rf_sig;
                                    s_mg_roof.lastUnsplitCnt[rf_slot] = 0u;
                                }
                                s_mg_roof.lastUnsplitGpu[rf_slot] = step_gpu * 1e3;
                                s_mg_roof.lastUnsplitWall[rf_slot] = t_cbw;
                                s_mg_roof.lastUnsplitCnt[rf_slot]++;
                            }
                        }
                    }
                }

                if (!step_ok) {
                    for (uint32_t k = 0u; k < nAct; k++) {
                        gl_req_t *r = b_reqs[k];
                        active[r->slot] = NULL;
                        n_active--;
                        gl_req_finish(r, ctx, -1);
                    }
                    continue;
                }

                ctx->profVerifySteps++;
                const uint32_t *all_toks = (const uint32_t *)ctx.bMgToks.contents;
                const uint32_t *all_preds = (const uint32_t *)ctx.bMgArgOut.contents;

                for (uint32_t k = 0u; k < nAct; k++) {
                    gl_req_t *r = b_reqs[k];
                    uint32_t s = b_slots[k];
                    const uint32_t *toks = all_toks + rowOffs[k];
                    const uint32_t *preds = all_preds + rowOffs[k];
                    const uint32_t *parents = (const uint32_t *)ctx.bMgParents.contents + (size_t)s * 16u;
                    uint32_t *path = (uint32_t *)ctx.bMgPathBuf.contents + (size_t)s * 16u;

                    if (step_gpu > 0.0) r->gpu_dec += step_gpu / (double)nAct;
                    r->verify_steps++;
                    if (r->sam_ok) nc_sam_append(&r->sam, r->next_tok);

                    uint32_t cur = 0u;
                    uint32_t depth = 0u;
                    uint32_t need_cmp = 0u;
                    int finished = 0;
                    path[0] = 0u;
                    int32_t bonus = (int32_t)preds[0];
                    int emitted_bonus = 0;

                    while (r->n_gen < r->max_new) {
                        int32_t pred = (int32_t)preds[cur];
                        if (pred < 0 || hf_tokenizer_is_eos(&ctx->tok, pred)) {
                            r->stop_reason = 1;
                            finished = 1;
                            break;
                        }
                        uint32_t child = treeBudget;
                        if (depth + 1u < treeBudget) {
                            if (useTrees[k]) {
                                for (uint32_t v = cur + 1u; v < treeBudget; v++) {
                                    if (parents[v] == cur && (int32_t)toks[v] == pred) {
                                        child = v;
                                        break;
                                    }
                                }
                            } else if (cur + 1u < treeBudget && (int32_t)toks[cur + 1u] == pred) {
                                child = cur + 1u;
                            }
                        }
                        if (child < treeBudget) {
                            depth++;
                            path[depth] = child;
                            if (child != depth) need_cmp = 1u;
                            cur = child;
                            if (r->sam_ok) nc_sam_append(&r->sam, pred);
                            r->n_gen++;
                            if (gl_req_push_token(r, pred, gl_now_sec() - r->t_dec0) != 0) {
                                r->stop_reason = 2;
                                finished = 1;
                                break;
                            }
                            bonus = (int32_t)preds[cur];
                        } else {
                            r->n_gen++;
                            if (gl_req_push_token(r, pred, gl_now_sec() - r->t_dec0) != 0) {
                                r->stop_reason = 2;
                                finished = 1;
                                break;
                            }
                            bonus = pred;
                            emitted_bonus = 1;
                            break;
                        }
                    }

                    if (!finished && !emitted_bonus && r->n_gen < r->max_new) {
                        if (bonus < 0 || hf_tokenizer_is_eos(&ctx->tok, bonus)) {
                            r->stop_reason = 1;
                            finished = 1;
                        } else {
                            r->n_gen++;
                            if (gl_req_push_token(r, bonus, gl_now_sec() - r->t_dec0) != 0) {
                                r->stop_reason = 2;
                                finished = 1;
                            }
                        }
                    }

                    r->total_drafted += (int)(treeBudget - 1u);
                    r->total_accepted += (int)depth;
                    ctx->profTotalDrafted += (treeBudget - 1u);
                    ctx->profTotalAccepted += depth;
                    r->ema_depth = r->ema_depth * 0.70 + (double)depth * 0.30;

                    uint32_t kept = 1u + depth;
                    if (need_cmp && depth > 0u) {
                        r->pending_compact_depth = depth;
                        r->pending_compact_pos = r->pos;
                    }
                    r->pending_draft_commit = kept;
                    r->pending_draft_pos = r->pos;
                    r->prev_row_off = rowOffs[k];
                    r->pos += kept;
                    ctx->lastLogitRow = rowOffs[k] + cur;

                    if (finished || r->n_gen >= r->max_new || r->pos >= ctx->maxCtx) {
                        active[s] = NULL;
                        n_active--;
                        gl_req_finish(r, ctx, 0);
                    } else {
                        r->next_tok = bonus;
                    }
                }
            } else {
                uint32_t mBs[GL_MAX_SLOTS];
                uint32_t bPos[GL_MAX_SLOTS];
                uint32_t rowOffs[GL_MAX_SLOTS];
                uint32_t zArr[GL_MAX_SLOTS];
                uint32_t slot_mask = 0u;
                uint32_t any_cmp = 0u;
                uint32_t *tok_dst = (uint32_t *)ctx.bMgToks.contents;

                for (uint32_t k = 0u; k < nAct; k++) {
                    gl_req_t *r = b_reqs[k];
                    uint32_t s = b_slots[k];
                    slot_mask |= (1u << s);
                    mBs[k] = 1u;
                    bPos[k] = r->pos;
                    rowOffs[k] = k;
                    zArr[k] = 0u;
                    tok_dst[k] = (uint32_t)r->next_tok;
                    if (r->pending_compact_depth > 0u) any_cmp = 1u;
                    if (r->pending_draft_commit > 0u) {
                        r->pending_draft_commit = 0u;
                        r->draft_synced = 0;
                    }
                    r->draft_synced = 0;
                }

                uint32_t ar_sig = (nAct << 16u) | nAct;
                int do_ar_roof = (ctx->mgRoofline && s_mg_roof.lastUnsplitSig[1] == ar_sig &&
                                  s_mg_roof.lastUnsplitCnt[1] == 3u);
                double t_cb0 = gl_now_sec();
                id<MTLCommandBuffer> cb_s = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb_s computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                mg_enc_use_resources(ctx, enc, slot_mask);
                if (do_ar_roof) {
                    memset(s_mg_roof.sec, 0, sizeof(s_mg_roof.sec));
                    memset(s_mg_roof.calls, 0, sizeof(s_mg_roof.calls));
                    s_mg_roof.active = 1;
                    s_mg_roof.slotMask = slot_mask;
                    s_mg_roof.cbPtr = &cb_s;
                    s_mg_roof.encPtr = &enc;
                }
                if (any_cmp) {
                    for (uint32_t k = 0u; k < nAct; k++) {
                        if (b_reqs[k]->pending_compact_depth > 0u) {
                            mg_enc_compact_kv_lane(ctx, enc, b_slots[k], b_reqs[k]->pending_compact_pos,
                                                   b_reqs[k]->pending_compact_depth);
                            b_reqs[k]->pending_compact_depth = 0u;
                        }
                    }
                    gl_enc_barrier(enc);
                }
                int any_sample = 0;
                for (uint32_t k = 0u; k < nAct; k++) {
                    if (b_reqs[k]->do_sample) { any_sample = 1; break; }
                }
                mg_enc_target_forward_batch(ctx, enc, nAct, b_slots, mBs, bPos, rowOffs,
                                            zArr, zArr, nAct, any_sample ? 1u : 3u, 0u, NULL, 0u, 0ULL);
                if (do_ar_roof) s_mg_roof.active = 0;
                [enc endEncoding];
                [cb_s commit];
                [cb_s waitUntilCompleted];
                double t_cbw = (gl_now_sec() - t_cb0) * 1e3;
                if (cb_s.status != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "glimmer: tiled AR batch failed nAct=%u err=%s\n",
                            nAct, cb_s.error ? cb_s.error.localizedDescription.UTF8String : "unknown");
                    for (uint32_t k = 0u; k < nAct; k++) {
                        gl_req_t *r = b_reqs[k];
                        active[r->slot] = NULL;
                        n_active--;
                        gl_req_finish(r, ctx, -1);
                    }
                    continue;
                }

                double dt = cb_s.GPUEndTime - cb_s.GPUStartTime;
                if (dt > 0.0) ctx->profDecTarget += dt;
                if (ctx->mgRoofline) {
                    if (do_ar_roof) {
                        s_mg_roof.lastUnsplitCnt[1]++;
                        mg_roof_print(ctx, "AR", nAct, nAct, 0u, bPos[0], 0,
                                      s_mg_roof.lastUnsplitGpu[1], s_mg_roof.lastUnsplitWall[1]);
                    } else {
                        if (s_mg_roof.lastUnsplitSig[1] != ar_sig) {
                            s_mg_roof.lastUnsplitSig[1] = ar_sig;
                            s_mg_roof.lastUnsplitCnt[1] = 0u;
                        }
                        s_mg_roof.lastUnsplitGpu[1] = dt * 1e3;
                        s_mg_roof.lastUnsplitWall[1] = t_cbw;
                        s_mg_roof.lastUnsplitCnt[1]++;
                    }
                }
                ctx->profVerifySteps++;
                const uint32_t *preds = (const uint32_t *)ctx.bMgArgOut.contents;

                for (uint32_t k = 0u; k < nAct; k++) {
                    gl_req_t *r = b_reqs[k];
                    uint32_t s = b_slots[k];
                    r->pos += 1u;
                    if (dt > 0.0) r->gpu_dec += dt / (double)nAct;
                    r->verify_steps++;
                    int32_t nt = r->do_sample
                        ? sample_logits_cpu((const float *)ctx.bMgLogits.contents + (size_t)k * ctx->desc.vocab_size,
                                            ctx->desc.vocab_size, r->temp, r->top_p, r->top_k, &r->rng)
                        : (int32_t)preds[k];
                    ctx->lastLogitRow = k;
                    if (nt < 0 || hf_tokenizer_is_eos(&ctx->tok, nt)) {
                        r->stop_reason = 1;
                        active[s] = NULL;
                        n_active--;
                        gl_req_finish(r, ctx, 0);
                    } else {
                        r->n_gen++;
                        if (gl_req_push_token(r, nt, gl_now_sec() - r->t_dec0) != 0) {
                            r->stop_reason = 2;
                            active[s] = NULL;
                            n_active--;
                            gl_req_finish(r, ctx, 0);
                        } else if (r->n_gen >= r->max_new || r->pos >= ctx->maxCtx) {
                            r->stop_reason = 0;
                            active[s] = NULL;
                            n_active--;
                            gl_req_finish(r, ctx, 0);
                        } else {
                            r->next_tok = nt;
                        }
                    }
                }
            }
        }
    }
    return NULL;
}

static int gl_mg_submit_generate(glimmer_engine_t *eng, GlimmerCtx *ctx,
                                 const int32_t *prompt_ids, size_t n_prompt,
                                 const glimmer_gen_params_t *params, glimmer_token_cb cb, void *user_ctx,
                                 glimmer_gen_stats_t *out_stats)
{
    if (n_prompt >= ctx->maxCtx) return -1;
    gl_req_t req;
    memset(&req, 0, sizeof(req));
    req.prompt_ids = prompt_ids;
    req.n_prompt = n_prompt;
    if (params) req.params = *params;
    pthread_mutex_init(&req.mu, NULL);
    pthread_cond_init(&req.cv, NULL);

    pthread_mutex_lock(&eng->mu);
    while (eng->n_pending >= 64 && !eng->shutdown) {
        pthread_cond_wait(&eng->cv, &eng->mu);
    }
    if (eng->shutdown) {
        pthread_mutex_unlock(&eng->mu);
        pthread_cond_destroy(&req.cv);
        pthread_mutex_destroy(&req.mu);
        return -1;
    }
    eng->pending[eng->n_pending++] = &req;
    pthread_cond_broadcast(&eng->cv);
    pthread_mutex_unlock(&eng->mu);

    char piece[256];
    int emitted = 0;
    for (;;) {
        pthread_mutex_lock(&req.mu);
        while (req.tok_head == req.tok_tail && !req.done) {
            pthread_cond_wait(&req.cv, &req.mu);
        }
        if (req.tok_head < req.tok_tail) {
            int32_t tid = req.tok_ids[req.tok_head];
            double dt = req.tok_dt[req.tok_head];
            req.tok_head++;
            pthread_mutex_unlock(&req.mu);
            emitted++;
            size_t bl = hf_tokenizer_decode_piece(&ctx->tok, tid, piece, sizeof(piece));
            if (cb && cb(tid, piece, bl, emitted, dt, user_ctx) != 0) {
                pthread_mutex_lock(&req.mu);
                req.cancelled = 1;
                pthread_mutex_unlock(&req.mu);
            }
        } else if (req.done) {
            pthread_mutex_unlock(&req.mu);
            break;
        } else {
            pthread_mutex_unlock(&req.mu);
        }
    }

    if (out_stats) *out_stats = req.stats;
    int rc = req.rc;
    free(req.tok_ids);
    free(req.tok_dt);
    pthread_cond_destroy(&req.cv);
    pthread_mutex_destroy(&req.mu);
    return rc;
}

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
        ctx.targetShardBufs = [NSMutableArray array];
        ctx.draftShardBufs = [NSMutableArray array];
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
        if (pc.desc.n_layers == 0u || pc.desc.n_layers > 256u ||
            pc.desc.n_kv_heads == 0u || pc.desc.n_heads == 0u ||
            (pc.desc.n_heads % pc.desc.n_kv_heads) != 0u ||
            pc.desc.head_dim < 2u || pc.desc.head_dim > 256u || (pc.desc.head_dim & 1u) != 0u ||
            pc.desc.hidden_size == 0u || pc.desc.intermediate_size == 0u || pc.desc.vocab_size == 0u) {
            fprintf(stderr, "glimmer: invalid model dimensions in %s/config.json\n", model_dir);
            gl_parsed_cfg_free(&pc);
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
            if (n_draft < 0) ctx->nDraft = 7;
            if ((uint32_t)ctx->nDraft >= ctx->ddesc.block_size && ctx->ddesc.block_size > 1u) {
                ctx->nDraft = (int)(ctx->ddesc.block_size - 1u);
            }
        }

        if (gl_mg_can_use_tiled(ctx)) {
            if (gl_mg_load_tiled(ctx, &pc) != 0) {
                gl_parsed_cfg_free(&pc);
                return NULL;
            }
            gl_parsed_cfg_free(&pc);
            const char *prof_env = getenv("MLXASM_PROFILE");
            ctx->profile = (prof_env && atoi(prof_env) > 0) ? atoi(prof_env) : 0;

            glimmer_engine_t *eng = calloc(1, sizeof(glimmer_engine_t));
            if (!eng) return NULL;
            eng->box = (void *)CFBridgingRetain(ctx);
            pthread_mutex_init(&eng->mu, NULL);
            pthread_cond_init(&eng->cv, NULL);
            eng->live_cap = ctx->maxCtx;
            eng->live_ids = malloc(eng->live_cap * sizeof(int32_t));
            if (!eng->live_ids) {
                glimmer_engine_destroy(eng);
                return NULL;
            }
            if (pthread_create(&eng->worker, NULL, gl_worker_main, eng) != 0) {
                glimmer_engine_destroy(eng);
                return NULL;
            }
            eng->worker_started = 1;
            return eng;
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
        const char *kv_bf16_env = getenv("MLXASM_KV_BF16");
        uint32_t gqa_ratio = ctx->desc.n_kv_heads ? (ctx->desc.n_heads / ctx->desc.n_kv_heads) : 0u;
        ctx->kvInt8 = ((!kv_bf16_env || atoi(kv_bf16_env) == 0) &&
                       ctx->desc.head_dim == 128u && gqa_ratio >= 1u && gqa_ratio <= 16u) ? 1 : 0;
        ctx->kvStrideBytes = ctx->kvInt8
            ? ((2u * KVw + 4u * ctx->desc.n_kv_heads + 15u) & ~15u)
            : (2u * KVw * (uint32_t)sizeof(uint16_t));
        size_t kv_bytes = (size_t)ctx->maxCtx * ctx->kvStrideBytes;

        for (uint32_t li = 0; li < ctx->desc.n_layers; li++) {
            GlimmerLayer *ly = [GlimmerLayer new];
            ly.isSliding = (pc.layer_is_sliding && li < pc.n_layer_types)
                ? pc.layer_is_sliding[li] : ((li % 4u != 3u) ? 1 : 0);
            if (pc.layer_rope_theta && li < pc.n_layer_rope_theta) ly.ropeTheta = pc.layer_rope_theta[li];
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
        const char *prof_env = getenv("MLXASM_PROFILE");
        ctx->profile = (prof_env && atoi(prof_env) > 0) ? atoi(prof_env) : 0;
        if (ctx->desc.n_layers >= 16u) {
            ctx.ane = [GlimmerAneCtx createWithDevice:ctx.dev
                                                   H:ctx->desc.hidden_size
                                                  FF:ctx->desc.intermediate_size];
        }

        ctx->draftCommonVocab = 0u;
        if (ctx->hasDraft && ctx->ddesc.vocab_size > 65536u) {
            const char *dfv = getenv("MLXASM_DF_VOCAB");
            if (!dfv) {
                ctx->draftCommonVocab = 65536u;
            } else {
                int v = atoi(dfv);
                if (v >= 1024 && (uint32_t)v < ctx->ddesc.vocab_size) {
                    ctx->draftCommonVocab = ((uint32_t)v) & ~63u;
                }
            }
        }
        const char *adapt_env = getenv("MLXASM_ADAPT");
        ctx->useCostFit = (ctx->desc.n_layers > 8u && (!adapt_env || atoi(adapt_env) != 0)) ? 1 : 0;
        ctx->dcutAuto = 1;
        static const double init_pos_acc[16] = {
            0.85, 0.72, 0.62, 0.54, 0.47, 0.41, 0.36, 0.32,
            0.28, 0.25, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12
        };
        memcpy(ctx->emaPosAcc, init_pos_acc, sizeof(ctx->emaPosAcc));

        {
            const char *wire_env = getenv("MLXASM_WIRE_WEIGHTS");
            const char *no_wire = getenv("MLXASM_NO_WIRE");
            uint64_t shard_bytes = 0ULL;
            for (uint32_t si = 0; si < ctx->stTarget.n_shards; si++) shard_bytes += ctx->stTarget.shards[si].file_size;
            if (ctx->stDraftOpen) {
                for (uint32_t si = 0; si < ctx->stDraft.n_shards; si++) shard_bytes += ctx->stDraft.shards[si].file_size;
            }
            uint64_t rec_ws = (uint64_t)[ctx.dev recommendedMaxWorkingSetSize];
            if (wire_env && atoi(wire_env) > 0) {
                for (uint32_t si = 0; si < ctx->stTarget.n_shards; si++) {
                    if (ctx->stTarget.shards[si].base && ctx->stTarget.shards[si].file_size > 0) {
                        (void)mlock(ctx->stTarget.shards[si].base, (size_t)ctx->stTarget.shards[si].file_size);
                    }
                }
                if (ctx->stDraftOpen) {
                    for (uint32_t si = 0; si < ctx->stDraft.n_shards; si++) {
                        if (ctx->stDraft.shards[si].base && ctx->stDraft.shards[si].file_size > 0) {
                            (void)mlock(ctx->stDraft.shards[si].base, (size_t)ctx->stDraft.shards[si].file_size);
                        }
                    }
                }
            } else if ((!no_wire || atoi(no_wire) == 0) && (rec_ws == 0ULL || shard_bytes <= (rec_ws * 3ULL) / 5ULL)) {
                for (uint32_t si = 0; si < ctx->stTarget.n_shards; si++) {
                    if (ctx->stTarget.shards[si].base && ctx->stTarget.shards[si].file_size > 0) {
                        (void)madvise(ctx->stTarget.shards[si].base, (size_t)ctx->stTarget.shards[si].file_size, MADV_WILLNEED);
                    }
                }
                if (ctx->stDraftOpen) {
                    for (uint32_t si = 0; si < ctx->stDraft.n_shards; si++) {
                        if (ctx->stDraft.shards[si].base && ctx->stDraft.shards[si].file_size > 0) {
                            (void)madvise(ctx->stDraft.shards[si].base, (size_t)ctx->stDraft.shards[si].file_size, MADV_WILLNEED);
                        }
                    }
                }
            }
        }

        gl_residency_init(ctx);

        glimmer_engine_t *eng = calloc(1, sizeof(glimmer_engine_t));
        if (!eng) return NULL;
        eng->box = (void *)CFBridgingRetain(ctx);
        pthread_mutex_init(&eng->mu, NULL);
        eng->live_cap = ctx->maxCtx;
        eng->live_ids = malloc(eng->live_cap * sizeof(int32_t));
        if (!eng->live_ids) {
            glimmer_engine_destroy(eng);
            return NULL;
        }
        const char *no_sam = getenv("MLXASM_NO_SAM");
        if (ctx->nDraft > 0 && (!no_sam || atoi(no_sam) == 0)) {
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
            rhw.kv_bufs[rhw.n_kv_bufs].stride = ctx->kvStrideBytes;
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
    if (eng->worker_started) {
        pthread_mutex_lock(&eng->mu);
        eng->shutdown = 1;
        pthread_cond_broadcast(&eng->cv);
        pthread_mutex_unlock(&eng->mu);
        pthread_join(eng->worker, NULL);
        pthread_cond_destroy(&eng->cv);
        eng->worker_started = 0;
    }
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
    id<MTLBuffer> lb = ctx->useTiledFq4 ? ctx.bMgLogits : ctx.bLogits;
    if (!lb) return NULL;
    uint32_t max_rows = (uint32_t)(lb.length / ((size_t)ctx->desc.vocab_size * sizeof(float)));
    uint32_t row = (ctx->lastLogitRow < max_rows) ? ctx->lastLogitRow : 0u;
    return (const float *)lb.contents + (size_t)row * ctx->desc.vocab_size;
}

static uint32_t gl_pick_draft_vocab_limit(GlimmerCtx *ctx, const int32_t *live_ids, uint32_t live_len, int32_t cur_tok)
{
    uint32_t dv = ctx->draftCommonVocab;
    if (dv == 0u || dv >= ctx->ddesc.vocab_size) return 0u;
    if (cur_tok >= (int32_t)dv && (uint32_t)cur_tok < ctx->tok.vocab_size && !ctx->tok.tok_special[cur_tok]) {
        return 0u;
    }
    uint32_t start = (live_len > 64u) ? (live_len - 64u) : 0u;
    for (uint32_t i = start; i < live_len; i++) {
        int32_t id = live_ids[i];
        if (id >= (int32_t)dv && (uint32_t)id < ctx->tok.vocab_size && !ctx->tok.tok_special[id]) {
            return 0u;
        }
    }
    return dv;
}

static int gl_choose_draft_len(GlimmerCtx *ctx, int max_d, uint32_t rounds, int *skip_rounds_out)
{
    if (!ctx->useCostFit || max_d <= 1) return max_d;
    if ((rounds == 2u || rounds == 4u) && max_d >= 3 && gl_cost_fit_spread(&ctx->costFit) < 1.0) {
        return 1;
    }
    double ms_tbl[16];
    int state = gl_cost_fit_table(&ctx->costFit, ms_tbl, max_d + 1);
    if (state < 2) return max_d;

    double single_ms = ms_tbl[0];
    if (single_ms <= 1e-6) return max_d;
    double single_tps = 1.0 / single_ms;

    double best_tps = 0.0;
    int best_d = max_d;
    double surv = 1.0;
    double exp_tok = 1.0;
    for (int cd = 1; cd <= max_d; cd++) {
        surv *= ctx->emaPosAcc[cd - 1];
        exp_tok += surv;
        double ms = ms_tbl[cd];
        if (ms <= 1e-6) continue;
        double tps = exp_tok / ms;
        if (tps > best_tps) {
            best_tps = tps;
            best_d = cd;
        }
    }
    if (skip_rounds_out && best_tps < single_tps * 0.95) {
        *skip_rounds_out = 2;
    }
    return best_d;
}

int glimmer_engine_generate(glimmer_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                            const glimmer_gen_params_t *params, glimmer_token_cb cb, void *user_ctx,
                            glimmer_gen_stats_t *out_stats)
{
    if (!eng || !eng->box || !prompt_ids || n_prompt == 0) return -1;
    GlimmerCtx *tctx = (__bridge GlimmerCtx *)eng->box;
    if (tctx->useTiledFq4) {
        return gl_mg_submit_generate(eng, tctx, prompt_ids, n_prompt, params, cb, user_ctx, out_stats);
    }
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

        struct rusage ru0 = {0}, ru1 = {0};
        if (ctx->profile) getrusage(RUSAGE_SELF, &ru0);
        double t_pf0 = gl_now_sec();
        double gpu_pf = 0.0;
        ctx->profPfTarget = 0.0;
        ctx->profPfDraft = 0.0;
        ctx->profDecTarget = 0.0;
        ctx->profDecDraftProp = 0.0;
        ctx->profDecDraftComm = 0.0;
        ctx->profVerifySteps = 0u;
        ctx->profTotalDrafted = 0u;
        ctx->profTotalAccepted = 0u;
        int32_t next = -1;
        uint32_t H = ctx->desc.hidden_size;

        if (rmatch.best_node && cached_prefix > 0) {
            if (gl_ensure_scratch(ctx, 1u) != 0 ||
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
                double dt_pt = 0.0;
                if (gl_prefill_and_draft_commit(ctx, prompt_ids + pos, chunk, pos, is_last ? 1 : 0, &dt_pt) != 0) {
                    if (rmatch.best_node) nc_radix_unpin_path(rmatch.best_node);
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                gpu_pf += dt_pt;
                ctx->profPfTarget += dt_pt;
                pos += chunk;
                if (eng->radix) {
                    const float *h_last = (const float *)ctx.bX.contents + (size_t)(chunk - 1u) * H;
                    nc_radix_insert(eng->radix, prompt_ids, pos, h_last,
                                    is_last ? NC_RADIX_PRIO_PROMPT : NC_RADIX_PRIO_STRIDE);
                }
                if (is_last) {
                    ctx->lastLogitRow = 0u;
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
        uint32_t pending_draft_commit = 0u;
        uint32_t pending_draft_pos = 0u;
        uint32_t dflash_rounds = 0u;
        int skip_rounds = 0;
        int sam_cool = 0;
        static int s_prof2_split_done = 0;

        while (n_gen < max_new && pos < ctx->maxCtx) {
            if (hf_tokenizer_is_eos(&ctx->tok, next)) {
                stop_reason = 1;
                break;
            }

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

            if (eng->sam_ok && d > 0 && sam_cool == 0) {
                int min_m = ctx->hasDraft ? 4 : 2;
                int min_d = ctx->hasDraft ? 4 : 1;
                nc_sam_match_t sm = nc_sam_draft_after(&eng->sam, &next, 1, min_m, d, draft_toks);
                if (sm.n_draft >= min_d) {
                    int ds = sm.n_draft;
                    verify_toks[0] = next;
                    for (int i = 0; i < ds; i++) verify_toks[1 + i] = draft_toks[i];
                    uint32_t v_len = (uint32_t)(1 + ds);
                    if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, v_len);
                    double dt_st = 0.0;
                    if (gl_verify_with_pending_commit(ctx, pending_draft_commit, pending_draft_pos,
                                                      verify_toks, v_len, pos, 2, 1, ctx->hasDraft, &dt_st) != 0) {
                        pthread_mutex_unlock(&eng->mu);
                        return -1;
                    }
                    pending_draft_commit = 0u;
                    gpu_dec += dt_st;
                    ctx->profDecTarget += dt_st;
                    ctx->profVerifySteps++;
                    const int32_t *preds = (const int32_t *)ctx.bArgmax.contents;

                    nc_sam_append(&eng->sam, next);
                    if (eng->live_ids && pos < eng->live_cap) eng->live_ids[pos] = next;
                    n_gen++;
                    if (cb) {
                        size_t pl = hf_tokenizer_decode_piece(&ctx->tok, next, piece, sizeof(piece));
                        if (cb(next, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                            stop_reason = 2;
                            if (ctx->hasDraft) { pending_draft_commit = 1u; pending_draft_pos = pos; }
                            pos += 1u;
                            last_h_row = 0;
                            ctx->lastLogitRow = 0u;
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
                    ctx->profTotalDrafted += (uint32_t)ds;
                    ctx->profTotalAccepted += (uint32_t)n_acc;
                    if (ctx->hasDraft && n_acc < 2) sam_cool = 3;

                    uint32_t kept = (uint32_t)(1 + n_acc);
                    if (ctx->hasDraft) {
                        pending_draft_commit = kept;
                        pending_draft_pos = pos;
                    }
                    pos += kept;
                    last_h_row = n_acc;
                    ctx->lastLogitRow = (uint32_t)n_acc;
                    if (abort_cb || stop_reason != 0 || n_gen >= max_new) break;
                    next = preds[n_acc];
                    continue;
                }
            }
            if (sam_cool > 0) sam_cool--;

            if (ctx->hasDraft && d > 0 && skip_rounds == 0) {
                int chosen_d = gl_choose_draft_len(ctx, d, dflash_rounds, &skip_rounds);
                if (skip_rounds > 0) {
                    skip_rounds--;
                    goto single_step;
                }
                d = chosen_d;
                uint32_t v_lim = gl_pick_draft_vocab_limit(ctx, eng->live_ids, pos, next);
                uint32_t v_len = (uint32_t)(1 + d);
                if (eng->radix) nc_radix_mark_dirty_main(eng->radix, pos, v_len);

                double t_r0 = gl_now_sec();
                if (ctx->profile >= 2 && !s_prof2_split_done) {
                    s_prof2_split_done = 1;
                    double dt_dp = 0.0;
                    if (pending_draft_commit > 0u) {
                        if (gl_draft_commit_and_propose(ctx, pending_draft_commit, pending_draft_pos,
                                                        next, pos, d, v_lim, draft_toks, &dt_dp) != 0) {
                            pthread_mutex_unlock(&eng->mu);
                            return -1;
                        }
                        pending_draft_commit = 0u;
                    } else {
                        if (gl_draft_propose(ctx, next, pos, d, v_lim, draft_toks, &dt_dp) != 0) {
                            pthread_mutex_unlock(&eng->mu);
                            return -1;
                        }
                    }
                    gpu_dec += dt_dp;
                    ctx->profDecDraftProp += dt_dp;
                    verify_toks[0] = next;
                    for (int i = 0; i < d; i++) verify_toks[1 + i] = draft_toks[i];
                    double dt_vt = 0.0;
                    if (gl_forward_tokens(ctx, verify_toks, v_len, pos, 2, 1, &dt_vt) != 0) {
                        pthread_mutex_unlock(&eng->mu);
                        return -1;
                    }
                    gpu_dec += dt_vt;
                    ctx->profDecTarget += dt_vt;
                } else {
                    double dt_dv = 0.0;
                    if (gl_draft_and_verify(ctx, pending_draft_commit, pending_draft_pos,
                                            next, pos, d, v_lim, draft_toks, &dt_dv) != 0) {
                        pthread_mutex_unlock(&eng->mu);
                        return -1;
                    }
                    pending_draft_commit = 0u;
                    gpu_dec += dt_dv;
                    ctx->profDecTarget += dt_dv;
                }
                double round_ms = (gl_now_sec() - t_r0) * 1e3;
                if (ctx->useCostFit) gl_cost_fit_observe(&ctx->costFit, (double)v_len, round_ms);
                dflash_rounds++;
                ctx->profVerifySteps++;
                const int32_t *preds = (const int32_t *)ctx.bArgmax.contents;

                if (eng->sam_ok) nc_sam_append(&eng->sam, next);
                if (eng->live_ids && pos < eng->live_cap) eng->live_ids[pos] = next;
                n_gen++;
                if (cb) {
                    size_t pl = hf_tokenizer_decode_piece(&ctx->tok, next, piece, sizeof(piece));
                    if (cb(next, piece, pl, n_gen, gl_now_sec() - t_dec0, user_ctx) != 0) {
                        stop_reason = 2;
                        pending_draft_commit = 1u;
                        pending_draft_pos = pos;
                        pos += 1u;
                        last_h_row = 0;
                        ctx->lastLogitRow = 0u;
                        break;
                    }
                }

                int n_acc = 0;
                int abort_cb = 0;
                for (int k = 0; k < d; k++) {
                    int hit = (preds[k] == draft_toks[k]);
                    if (ctx->useCostFit) {
                        ctx->emaPosAcc[k] = ctx->emaPosAcc[k] * 0.85 + (hit ? 0.15 : 0.0);
                    }
                    if (hit) {
                        n_acc++;
                        int32_t tok_k = draft_toks[k];
                        if (eng->sam_ok) nc_sam_append(&eng->sam, tok_k);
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
                ctx->profTotalDrafted += (uint32_t)d;
                ctx->profTotalAccepted += (uint32_t)n_acc;

                uint32_t kept = (uint32_t)(1 + n_acc);
                pending_draft_commit = kept;
                pending_draft_pos = pos;
                pos += kept;
                last_h_row = n_acc;
                ctx->lastLogitRow = (uint32_t)n_acc;
                if (abort_cb || stop_reason != 0 || n_gen >= max_new) break;
                next = preds[n_acc];
            } else {
                if (skip_rounds > 0) skip_rounds--;
single_step:
                if (eng->sam_ok) nc_sam_append(&eng->sam, next);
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
                double t_s0 = gl_now_sec();
                double dt_st = 0.0;
                if (gl_verify_with_pending_commit(ctx, pending_draft_commit, pending_draft_pos,
                                                  &next, 1u, pos, 1, 0, ctx->hasDraft, &dt_st) != 0) {
                    pthread_mutex_unlock(&eng->mu);
                    return -1;
                }
                pending_draft_commit = ctx->hasDraft ? 1u : 0u;
                pending_draft_pos = pos;
                gpu_dec += dt_st;
                ctx->profDecTarget += dt_st;
                if (ctx->useCostFit && ctx->hasDraft) {
                    gl_cost_fit_observe(&ctx->costFit, 1.0, (gl_now_sec() - t_s0) * 1e3);
                }
                pos += 1u;
                last_h_row = 0;
                ctx->lastLogitRow = 0u;
                next = do_sample
                    ? sample_logits_cpu((const float *)ctx.bLogits.contents, ctx->desc.vocab_size, temp, top_p, top_k, &rng)
                    : ((const int32_t *)ctx.bArgmax.contents)[0];
            }
        }

        if (pending_draft_commit > 0u) {
            double dt_dc = 0.0;
            if (gl_draft_commit_ctx(ctx, pending_draft_commit, pending_draft_pos, &dt_dc) != 0) {
                pthread_mutex_unlock(&eng->mu);
                return -1;
            }
            gpu_dec += dt_dc;
            ctx->profDecDraftComm += dt_dc;
            pending_draft_commit = 0u;
        }

        double t_ins0 = gl_now_sec();
        if (eng->radix && pos > n_prompt && pos <= eng->live_cap && last_h_row >= 0) {
            nc_radix_insert(eng->radix, eng->live_ids, pos,
                            (const float *)ctx.bX.contents + (size_t)last_h_row * H, NC_RADIX_PRIO_DECODE);
        }
        double t_ins = gl_now_sec() - t_ins0;

        double t_dec = gl_now_sec() - t_dec0;
        if (ctx->profile) {
            getrusage(RUSAGE_SELF, &ru1);
            struct mach_task_basic_info mbi;
            mach_msg_type_number_t mcnt = MACH_TASK_BASIC_INFO_COUNT;
            double rss_gb = 0.0;
            if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&mbi, &mcnt) == KERN_SUCCESS) {
                rss_gb = (double)mbi.resident_size / (1024.0 * 1024.0 * 1024.0);
            }
            double nvs = ctx->profVerifySteps ? (double)ctx->profVerifySteps : 1.0;
            double mean_cyc = ctx->profVerifySteps ? ((double)n_gen / nvs) : 1.0;
            double gpu_tot_dec = ctx->profDecTarget + ctx->profDecDraftProp + ctx->profDecDraftComm;
            double acc_pct = (total_drafted > 0) ? (100.0 * (double)total_accepted / (double)total_drafted) : 0.0;
            fprintf(stderr,
                    "[prof-req] prompt=%zu cached=%zu (rest=%.1fms cp=%zu skip=%zu) gen=%d | "
                    "pf_wall=%.1fms (pf_t=%.1fms pf_d=%.1fms) | "
                    "dec_wall=%.1fms (dec_gpu=%.1fms: tgt=%.1fms prop=%.1fms comm=%.1fms ins=%.1fms) | "
                    "steps=%u accept=%.1f%% (%.2f tok/cyc, %.1fms/step gpu / %.1fms/step wall) | "
                    "majflt=%+ld minflt=%+ld rss=%.2fGB\n",
                    n_prompt, cached_prefix, rstats.restore_sec * 1e3, rstats.copied_kv_tokens, rstats.skipped_kv_tokens, n_gen,
                    t_pf * 1e3, ctx->profPfTarget * 1e3, ctx->profPfDraft * 1e3,
                    t_dec * 1e3, gpu_tot_dec * 1e3,
                    ctx->profDecTarget * 1e3, ctx->profDecDraftProp * 1e3, ctx->profDecDraftComm * 1e3, t_ins * 1e3,
                    ctx->profVerifySteps, acc_pct, mean_cyc,
                    gpu_tot_dec * 1e3 / nvs, t_dec * 1e3 / nvs,
                    ru1.ru_majflt - ru0.ru_majflt, ru1.ru_minflt - ru0.ru_minflt, rss_gb);
            fflush(stderr);
        }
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
    const char *m_tag = ctx->hasMetal4 ? (ctx->m4PrefillInt8 ? "Metal4+I8" : "Metal4") : "Metal3";
    fprintf(stderr,
            "Loaded %s: arch=%s layers=%u dim=%u ff=%u heads=%u/%u vocab=%u quant=%s draft=%s backend=%s (%.3fs, %s)\n",
            model_dir,
            ctx->desc.text_model_type[0] ? ctx->desc.text_model_type : ctx->desc.model_type,
            ctx->desc.n_layers, ctx->desc.hidden_size, ctx->desc.intermediate_size,
            ctx->desc.n_heads, ctx->desc.n_kv_heads, ctx->desc.vocab_size,
            ctx->quantName, ctx->hasDraft ? "DFlash2" : "ngram-sam",
            m_tag, gl_now_sec() - t0, ctx->devName);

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
    if (!pids) {
        glimmer_engine_destroy(eng);
        return -1;
    }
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
    if (ctx->profile) {
        double nvs = ctx->profVerifySteps ? (double)ctx->profVerifySteps : 1.0;
        double mean_cyc = ctx->profVerifySteps ? ((double)gs.gen_tokens / nvs) : 1.0;
        fprintf(stderr,
                "[prof] pf_target=%.1fms pf_draft=%.1fms | dec_target=%.1fms dec_draft_prop=%.1fms dec_draft_comm=%.1fms | steps=%u (%.2f tok/cyc, %.1fms/step)\n",
                ctx->profPfTarget * 1e3, ctx->profPfDraft * 1e3,
                ctx->profDecTarget * 1e3, ctx->profDecDraftProp * 1e3, ctx->profDecDraftComm * 1e3,
                ctx->profVerifySteps, mean_cyc,
                (ctx->profDecTarget + ctx->profDecDraftProp + ctx->profDecDraftComm) * 1e3 / nvs);
    }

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
        ctx.targetShardBufs = [NSMutableArray array];
        ctx.draftShardBufs = [NSMutableArray array];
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
    return glimmer_test_affine_op_off(tc, bits, group_size, scale_dtype, w_packed, scales, biases,
                                      x, y, N, K, 1u, 0u, 0u);
}

int glimmer_test_affine_op_off(glimmer_test_ctx_t *tc, int bits, int group_size, int scale_dtype,
                               const uint32_t *w_packed, const void *scales, const void *biases,
                               const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                               uint32_t w_byte_off, uint32_t s_byte_off)
{
    if (!tc || !tc->box || T == 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t pcols = K / (uint32_t)(32 / bits);
        size_t ngrp = K / (uint32_t)group_size;
        size_t ssz = gl_dtype_sz(scale_dtype);
        size_t w_bytes = (size_t)N * pcols * sizeof(uint32_t);
        size_t s_bytes = (size_t)N * ngrp * ssz;

        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:(size_t)T * N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithLength:w_bytes + w_byte_off + 32u options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithLength:s_bytes + s_byte_off + 8u options:opts];
        id<MTLBuffer> bB = [ctx.dev newBufferWithLength:s_bytes + s_byte_off + 8u options:opts];
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x length:(size_t)T * K * sizeof(float) options:opts];
        memset(bW.contents, 0xAA, bW.length);
        memset(bS.contents, 0x55, bS.length);
        memset(bB.contents, 0x55, bB.length);
        memcpy((uint8_t *)bW.contents + w_byte_off, w_packed, w_bytes);
        memcpy((uint8_t *)bS.contents + s_byte_off, scales, s_bytes);
        memcpy((uint8_t *)bB.contents + s_byte_off, biases, s_bytes);

        GlimmerLin *lin = [GlimmerLin new];
        lin.kind = (bits == 8) ? GL_LIN_AFFINE8 : GL_LIN_AFFINE4;
        lin.wBuf = bW; lin.wOff = w_byte_off;
        lin.sBuf = bS; lin.sOff = s_byte_off;
        lin.bBuf = bB; lin.bOff = s_byte_off;
        lin.N = N; lin.K = K;
        lin.groupSize = (uint32_t)group_size;
        lin.dtype = (uint32_t)scale_dtype;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gl_enc_lin(ctx, enc, lin, bY, 0, bX, 0, T, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, (size_t)T * N * sizeof(float));
        return 0;
    }
}

int glimmer_test_affine_h_op_off(glimmer_test_ctx_t *tc, int bits, int group_size, int scale_dtype,
                                 const uint32_t *w_packed, const void *scales, const void *biases,
                                 const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                                 uint32_t w_byte_off, uint32_t s_byte_off)
{
    if (!tc || !tc->box || T == 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t pcols = K / (uint32_t)(32 / bits);
        size_t ngrp = K / (uint32_t)group_size;
        size_t ssz = gl_dtype_sz(scale_dtype);
        size_t w_bytes = (size_t)N * pcols * sizeof(uint32_t);
        size_t s_bytes = (size_t)N * ngrp * ssz;

        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:(size_t)T * N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithLength:w_bytes + w_byte_off + 32u options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithLength:s_bytes + s_byte_off + 8u options:opts];
        id<MTLBuffer> bB = [ctx.dev newBufferWithLength:s_bytes + s_byte_off + 8u options:opts];
        id<MTLBuffer> bXh = [ctx.dev newBufferWithLength:(size_t)T * K * sizeof(uint16_t) options:opts];
        memset(bW.contents, 0xAA, bW.length);
        memset(bS.contents, 0x55, bS.length);
        memset(bB.contents, 0x55, bB.length);
        memcpy((uint8_t *)bW.contents + w_byte_off, w_packed, w_bytes);
        memcpy((uint8_t *)bS.contents + s_byte_off, scales, s_bytes);
        memcpy((uint8_t *)bB.contents + s_byte_off, biases, s_bytes);
        __fp16 *xh = (__fp16 *)bXh.contents;
        for (size_t i = 0; i < (size_t)T * K; i++) xh[i] = (__fp16)x[i];

        GlimmerLin *lin = [GlimmerLin new];
        lin.kind = (bits == 8) ? GL_LIN_AFFINE8 : GL_LIN_AFFINE4;
        lin.wBuf = bW; lin.wOff = w_byte_off;
        lin.sBuf = bS; lin.sOff = s_byte_off;
        lin.bBuf = bB; lin.bOff = s_byte_off;
        lin.N = N; lin.K = K;
        lin.groupSize = (uint32_t)group_size;
        lin.dtype = (uint32_t)scale_dtype;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gl_enc_lin_h(ctx, enc, lin, bY, 0, bXh, 0, T, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, (size_t)T * N * sizeof(float));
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

        gl_embed_p_t p = { T, vocab, hidden, (uint32_t)group_size, (uint32_t)bits, (uint32_t)scale_dtype, 0u, 0u };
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

        gl_fq4_p_t p = { N, K, 1u, (uint32_t)group_size, 0u, 0u, {0, 0} };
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

int glimmer_test_fq4_op_off(glimmer_test_ctx_t *tc, int group_size,
                            const uint8_t *w_packed, const uint16_t *scales_f16, const uint16_t *offsets_f16,
                            const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                            uint32_t w_byte_off)
{
    if (!tc || !tc->box || T == 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t ngrp = K / (uint32_t)group_size;
        size_t w_bytes = (size_t)N * (K / 2u);
        size_t s_bytes = (size_t)N * ngrp * sizeof(uint16_t);

        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:(size_t)T * N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithLength:w_bytes + w_byte_off + 32u options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithLength:s_bytes + w_byte_off + 8u options:opts];
        id<MTLBuffer> bO = [ctx.dev newBufferWithLength:s_bytes + w_byte_off + 8u options:opts];
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x length:(size_t)T * K * sizeof(float) options:opts];
        memset(bW.contents, 0xAA, bW.length);
        memset(bS.contents, 0x55, bS.length);
        memset(bO.contents, 0x55, bO.length);
        memcpy((uint8_t *)bW.contents + w_byte_off, w_packed, w_bytes);
        memcpy((uint8_t *)bS.contents + w_byte_off, scales_f16, s_bytes);
        memcpy((uint8_t *)bO.contents + w_byte_off, offsets_f16, s_bytes);

        GlimmerLin *lin = [GlimmerLin new];
        lin.kind = GL_LIN_FQ4;
        lin.wBuf = bW; lin.wOff = w_byte_off;
        lin.sBuf = bS; lin.sOff = w_byte_off;
        lin.bBuf = bO; lin.bOff = w_byte_off;
        lin.N = N; lin.K = K;
        lin.groupSize = (uint32_t)group_size;
        lin.dtype = 1u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gl_enc_lin(ctx, enc, lin, bY, 0, bX, 0, T, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, (size_t)T * N * sizeof(float));
        return 0;
    }
}

static uint16_t gl_f32_to_bf16_local(float f)
{
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

int glimmer_test_gated_attn_sk(glimmer_test_ctx_t *tc,
                               const float *q, const float *k_cache, const float *v_cache, const float *gate,
                               float *out, uint32_t q_pos, uint32_t n_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t sliding_window, uint32_t n_splits)
{
    if (!tc || !tc->box || n_splits == 0u || n_splits > 16u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t n_ctx = q_pos + 1u;
        uint32_t kv_dim = n_kv_heads * head_dim;
        id<MTLBuffer> bKV = [ctx.dev newBufferWithLength:(size_t)n_ctx * 2u * kv_dim * sizeof(uint16_t) options:opts];
        uint16_t *kvp = (uint16_t *)bKV.contents;
        for (uint32_t p = 0; p < n_ctx; p++) {
            uint16_t *dst = kvp + (size_t)p * 2u * kv_dim;
            for (uint32_t i = 0; i < kv_dim; i++) {
                dst[i] = gl_f32_to_bf16_local(k_cache[(size_t)p * kv_dim + i]);
                dst[kv_dim + i] = gl_f32_to_bf16_local(v_cache[(size_t)p * kv_dim + i]);
            }
        }
        size_t qsz = (size_t)n_heads * head_dim * sizeof(float);
        uint32_t p_stride = (2u + head_dim + 3u) & ~3u;
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:qsz options:opts];
        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q length:qsz options:opts];
        id<MTLBuffer> bG = [ctx.dev newBufferWithBytes:gate length:qsz options:opts];
        id<MTLBuffer> bParts = [ctx.dev newBufferWithLength:(size_t)n_heads * n_splits * p_stride * sizeof(float) options:opts];

        gl_attn_sk_p_t skp = { 1u, q_pos, n_heads, n_kv_heads, head_dim, sliding_window, n_splits, p_stride };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:ctx.pAttnSplitK];
        [enc setBuffer:bParts offset:0 atIndex:0];
        [enc setBuffer:bQ offset:0 atIndex:1];
        [enc setBuffer:bKV offset:0 atIndex:2];
        [enc setBytes:&skp length:sizeof(skp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gl_enc_barrier(enc);
        [enc setComputePipelineState:ctx.pAttnCombine];
        [enc setBuffer:bOut offset:0 atIndex:0];
        [enc setBuffer:bParts offset:0 atIndex:1];
        [enc setBuffer:bG offset:0 atIndex:2];
        [enc setBytes:&skp length:sizeof(skp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out, bOut.contents, qsz);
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

int glimmer_test_affine4_n16_sb_h(glimmer_test_ctx_t *tc,
                                  const uint32_t *w_packed, const uint16_t *scales_bf16, const uint16_t *biases_bf16,
                                  const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                                  uint32_t w_byte_off, uint32_t s_byte_off)
{
    if (!tc || !tc->box || T < 2u || T > 8u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t w_bytes = (size_t)N * (K / 8u) * sizeof(uint32_t);
        size_t s_bytes = (size_t)N * (K / 64u) * sizeof(uint16_t);
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:(size_t)T * N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithLength:w_bytes + w_byte_off + 32u options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithLength:s_bytes + s_byte_off + 8u options:opts];
        id<MTLBuffer> bB = [ctx.dev newBufferWithLength:s_bytes + s_byte_off + 8u options:opts];
        id<MTLBuffer> bXh = [ctx.dev newBufferWithLength:(size_t)T * K * sizeof(uint16_t) options:opts];
        memcpy((uint8_t *)bW.contents + w_byte_off, w_packed, w_bytes);
        memcpy((uint8_t *)bS.contents + s_byte_off, scales_bf16, s_bytes);
        memcpy((uint8_t *)bB.contents + s_byte_off, biases_bf16, s_bytes);
        __fp16 *xh = (__fp16 *)bXh.contents;
        for (size_t i = 0; i < (size_t)T * K; i++) xh[i] = (__fp16)x[i];

        uint32_t w_al_off = w_byte_off & ~3u;
        uint32_t w_shift = (w_byte_off & 3u) * 8u;
        int is_al = (w_shift == 0u && (s_byte_off & 1u) == 0u);
        gl_affine_p_t p = { N, K, T, 64u, 4u, 0u, 0u, w_shift, 0u, {0u, 0u, 0u} };

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(is_al ? ctx.pAffine4N16SbHAl : ctx.pAffine4N16SbH)];
        [enc setBuffer:bY offset:0 atIndex:0];
        [enc setBuffer:bW offset:w_al_off atIndex:1];
        [enc setBuffer:bS offset:s_byte_off atIndex:2];
        [enc setBuffer:bB offset:s_byte_off atIndex:3];
        [enc setBuffer:bXh offset:0 atIndex:4];
        [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((N + 15u) >> 4, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, (size_t)T * N * sizeof(float));
        return 0;
    }
}

int glimmer_test_fq4_ks4_h(glimmer_test_ctx_t *tc, int group_size,
                           const uint8_t *w_packed, const uint16_t *scales_f16, const uint16_t *offsets_f16,
                           const float *x, float *y, uint32_t N, uint32_t K, uint32_t T,
                           uint32_t w_byte_off)
{
    if (!tc || !tc->box || T == 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        size_t ngrp = K / (uint32_t)group_size;
        size_t w_bytes = (size_t)N * (K / 2u);
        size_t s_bytes = (size_t)N * ngrp * sizeof(uint16_t);
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:(size_t)T * N * sizeof(float) options:opts];
        id<MTLBuffer> bW = [ctx.dev newBufferWithLength:w_bytes + w_byte_off + 32u options:opts];
        id<MTLBuffer> bS = [ctx.dev newBufferWithLength:s_bytes + w_byte_off + 8u options:opts];
        id<MTLBuffer> bO = [ctx.dev newBufferWithLength:s_bytes + w_byte_off + 8u options:opts];
        id<MTLBuffer> bXh = [ctx.dev newBufferWithLength:(size_t)T * K * sizeof(uint16_t) options:opts];
        memcpy((uint8_t *)bW.contents + w_byte_off, w_packed, w_bytes);
        memcpy((uint8_t *)bS.contents + w_byte_off, scales_f16, s_bytes);
        memcpy((uint8_t *)bO.contents + w_byte_off, offsets_f16, s_bytes);
        __fp16 *xh = (__fp16 *)bXh.contents;
        for (size_t i = 0; i < (size_t)T * K; i++) xh[i] = (__fp16)x[i];

        GlimmerLin *lin = [GlimmerLin new];
        lin.kind = GL_LIN_FQ4;
        lin.wBuf = bW; lin.wOff = w_byte_off;
        lin.sBuf = bS; lin.sOff = w_byte_off;
        lin.bBuf = bO; lin.bOff = w_byte_off;
        lin.N = N; lin.K = K;
        lin.groupSize = (uint32_t)group_size;
        lin.dtype = 1u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        gl_enc_lin_h(ctx, enc, lin, bY, 0, bXh, 0, T, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y, bY.contents, (size_t)T * N * sizeof(float));
        return 0;
    }
}

int glimmer_test_draft_attn_sk(glimmer_test_ctx_t *tc,
                               const float *q, const uint16_t *kv_bf16, const float *blk_k, const float *blk_v,
                               float *out, uint32_t rows, uint32_t ctx_len, uint32_t n_heads, uint32_t n_kv_heads,
                               uint32_t head_dim, uint32_t sliding_window, int is_causal, uint32_t n_splits)
{
    if (!tc || !tc->box || rows == 0u || rows > 16u || n_splits == 0u || n_splits > 16u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t kv_dim = n_kv_heads * head_dim;
        uint32_t p_stride = (2u + head_dim + 3u) & ~3u;
        size_t qsz = (size_t)rows * n_heads * head_dim * sizeof(float);
        size_t bsz = (size_t)rows * kv_dim * sizeof(float);
        size_t kvsz = (size_t)ctx_len * 2u * kv_dim * sizeof(uint16_t);
        if (kvsz == 0) kvsz = 64u;
        id<MTLBuffer> bOutH  = [ctx.dev newBufferWithLength:(size_t)rows * n_heads * head_dim * sizeof(uint16_t) options:opts];
        id<MTLBuffer> bQ     = [ctx.dev newBufferWithBytes:q length:qsz options:opts];
        id<MTLBuffer> bKV    = [ctx.dev newBufferWithBytes:(kv_bf16 ? kv_bf16 : (const uint16_t *)&p_stride) length:kvsz options:opts];
        id<MTLBuffer> bBlkK  = [ctx.dev newBufferWithBytes:blk_k length:bsz options:opts];
        id<MTLBuffer> bBlkV  = [ctx.dev newBufferWithBytes:blk_v length:bsz options:opts];
        id<MTLBuffer> bParts = [ctx.dev newBufferWithLength:(size_t)rows * n_heads * n_splits * p_stride * sizeof(float) options:opts];

        gl_dattn_p_t dap = { rows, ctx_len, n_heads, n_kv_heads, head_dim, sliding_window, (uint32_t)is_causal, 0u, 1u, { n_splits, p_stride, 0u } };
        gl_attn_sk_p_t skp = { rows, ctx_len, n_heads, n_kv_heads, head_dim, sliding_window, n_splits, p_stride };
        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc setComputePipelineState:ctx.pDraftFaSk];
        [enc setBuffer:bParts offset:0 atIndex:0];
        [enc setBuffer:bQ offset:0 atIndex:1];
        [enc setBuffer:bKV offset:0 atIndex:2];
        [enc setBuffer:bBlkK offset:0 atIndex:3];
        [enc setBuffer:bBlkV offset:0 atIndex:4];
        [enc setBytes:&dap length:sizeof(dap) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(n_kv_heads, (rows + 1u) >> 1, n_splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        gl_enc_barrier(enc);
        [enc setComputePipelineState:ctx.pDraftAttnCombineH];
        [enc setBuffer:bOutH offset:0 atIndex:0];
        [enc setBuffer:bParts offset:0 atIndex:1];
        [enc setBytes:&skp length:sizeof(skp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        const __fp16 *oh = (const __fp16 *)bOutH.contents;
        for (size_t i = 0; i < (size_t)rows * n_heads * head_dim; i++) out[i] = (float)oh[i];
        return 0;
    }
}

static void gl_pack_x_t16(const uint16_t *x_bf16, uint16_t *xt16, uint32_t M, uint32_t K)
{
    uint32_t padM = (M <= 8u) ? 8u : 16u;
    memset(xt16, 0, (size_t)padM * K * sizeof(uint16_t));
    for (uint32_t r = 0u; r < M; r++) {
        size_t base = (r >= 8u) ? ((size_t)K << 3) : 0u;
        uint32_t rr = r & 7u;
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t vec_idx = (k & ~63u) | (((k >> 3) & 1u) << 5) | (((k >> 4) & 3u) << 3) | (((k >> 2) & 1u) << 2) | (rr >> 1);
            uint32_t lane = ((k & 3u) << 1) | (rr & 1u);
            xt16[base + (((size_t)vec_idx << 3) | (size_t)lane)] = x_bf16[(size_t)r * K + k];
        }
    }
}

uint32_t glimmer_test_mg_metal4_caps(glimmer_test_ctx_t *tc)
{
    if (!tc || !tc->box) return 0u;
    GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
    uint32_t caps = 0u;
    if (ctx->hasMgMetal4) caps |= 1u;
    if (ctx.pMgM4DecM8 && ctx.pMgM4DecN64M8 && ctx.pMgM4DecM16 && ctx.pMgM4DecN64M16 &&
        ctx.pMgM4DecGs64M8 && ctx.pMgM4DecGs64M16 && ctx.pMgM4MultiDecM8 && ctx.pMgM4MultiDecM16 &&
        ctx.pMgM4GuDecM8 && ctx.pMgM4GuDecM16) caps |= 2u;
    if (ctx.pMgM4DecM1 && ctx.pMgM4MultiDecM1 && ctx.pMgM4GuDecM1) caps |= 4u;
    if (ctx.pMgM4AttnPrefill && ctx.pMgM4AttnPrefill.staticThreadgroupMemoryLength <= 32768u) caps |= 8u;
    if (ctx.pMgM4DecNoSalN32Ks8M8 && ctx.pMgM4DecNoSalN64Ks4M8 &&
        ctx.pMgM4DecNoSalN32Ks8M16 && ctx.pMgM4DecNoSalN64Ks4M16 &&
        ctx.pMgM4MultiDecNoSalKs4M8 && ctx.pMgM4MultiDecNoSalKs4M16 &&
        ctx.pMgM4MultiDecNoSalKs8M16 && ctx.pMgM4GuDecNoSalKs4M16) caps |= 16u;
    return caps;
}

int glimmer_test_mg_q4_single(glimmer_test_ctx_t *tc, int impl_kind, int is_gs64,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t xsum_s64, uint32_t sk,
                              uint32_t apply_softcap, float mult, float softcap,
                              const uint8_t *wp, const uint16_t *wso_f16,
                              const uint16_t *x_bf16, const float *x_sum, float *y_out)
{
    if (!tc || !tc->box || M == 0u || (N & 31u) != 0u || (K & 255u) != 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t G = K >> 8u;
        size_t nt = N >> 5u;
        size_t wp_bytes = nt * G * 4096u;
        size_t wso_bytes = nt * G * (is_gs64 ? 128u : 32u) * 4u;
        uint32_t g_sum = (xsum_s64 == 3u) ? (K >> 4u) : ((xsum_s64 == 2u) ? (K >> 5u) : ((is_gs64 || xsum_s64 != 0u) ? (K >> 6u) : G));
        size_t xs_rows = (M <= 16u) ? 16u : (size_t)M;
        size_t xs_bytes = xs_rows * g_sum * sizeof(float);
        if (xs_bytes < 64u) xs_bytes = 64u;

        id<MTLBuffer> bWp = [ctx.dev newBufferWithBytes:wp length:wp_bytes options:opts];
        id<MTLBuffer> bWso = [ctx.dev newBufferWithBytes:wso_f16 length:wso_bytes options:opts];
        id<MTLBuffer> bDesc = [ctx.dev newBufferWithLength:sizeof(mg_linear_desc_t) options:opts];
        mg_linear_desc_t *d = (mg_linear_desc_t *)bDesc.contents;
        d->wp = [bWp gpuAddress];
        d->wso = [bWso gpuAddress];
        d->flags = is_gs64 ? 1ULL : 0ULL;
        d->N = N;
        d->K = K;

        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x_bf16 length:(size_t)M * K * 2u options:opts];
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:xs_bytes options:opts];
        memset(bXs.contents, 0, xs_bytes);
        if (x_sum) memcpy(bXs.contents, x_sum, (size_t)M * g_sum * sizeof(float));
        id<MTLBuffer> bY = [ctx.dev newBufferWithLength:(size_t)M * N * sizeof(float) options:opts];
        memset(bY.contents, 0, bY.length);
        size_t sal_bytes = (size_t)((nt + 1u) >> 1u) * (sk > 1u ? sk : 1u) * 16u * 64u * sizeof(float);
        if (sal_bytes < (size_t)nt * (sk > 1u ? sk : 1u) * 16u * 32u * sizeof(float))
            sal_bytes = (size_t)nt * (sk > 1u ? sk : 1u) * 16u * 32u * sizeof(float);
        if (sal_bytes < 4096u) sal_bytes = 4096u;
        id<MTLBuffer> bPart = [ctx.dev newBufferWithLength:sal_bytes options:opts];
        id<MTLBuffer> bLck = [ctx.dev newBufferWithLength:(nt + 16u) * sizeof(uint32_t) options:opts];
        memset(bLck.contents, 0, bLck.length);

        mg_params_t p;
        memset(&p, 0, sizeof(p));
        p.u[0] = M;
        p.u[1] = N;
        p.u[2] = K;
        p.u[3] = 0u;
        p.u[4] = apply_softcap;
        p.u[5] = mg_f2u(mult);
        p.u[6] = mg_f2u(softcap);
        p.u[7] = xsum_s64;
        p.u[8] = (sk > 1u) ? sk : 1u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:bWp usage:MTLResourceUsageRead];
        [enc useResource:bWso usage:MTLResourceUsageRead];

        if (impl_kind == 0) {
            if (M == 1u) {
                [enc setComputePipelineState:ctx.pMgQ4GemvM1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBuffer:bPart offset:0 atIndex:3];
                [enc setBuffer:bLck offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, p.u[8], 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else if (M <= 16u) {
                uint32_t padM = (M <= 8u) ? 8u : 16u;
                id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)padM * K * 2u options:opts];
                gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
                id<MTLComputePipelineState> pso = (M <= 8u)
                    ? (is_gs64 ? ctx.pCandCGs64 : ctx.pCandC)
                    : (is_gs64 ? ctx.pCandCM16Gs64 : ctx.pCandCM16);
                uint32_t gx = (M <= 8u) ? ((N + 63u) >> 6u) : ((N + 31u) >> 5u);
                [enc setComputePipelineState:pso];
                [enc setBuffer:bXt offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBuffer:bXs offset:0 atIndex:3];
                [enc setBuffer:bPart offset:0 atIndex:4];
                [enc setBuffer:bLck offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, p.u[8]) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                id<MTLComputePipelineState> pso = is_gs64 ? ctx.pMgPfM32Gs64 : ctx.pMgPfM32;
                [enc setComputePipelineState:pso];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBuffer:bXs offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (impl_kind == 1) {
            if (M == 1u) {
                if (!ctx.pMgM4DecM1) { [enc endEncoding]; return -2; }
                [enc setComputePipelineState:ctx.pMgM4DecM1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBuffer:bPart offset:0 atIndex:3];
                [enc setBuffer:bLck offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, p.u[8]) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                id<MTLComputePipelineState> pso = (M <= 8u)
                    ? (is_gs64 ? ctx.pMgM4DecGs64M8 : ctx.pMgM4DecM8)
                    : (is_gs64 ? ctx.pMgM4DecGs64M16 : ctx.pMgM4DecM16);
                if (!pso) { [enc endEncoding]; return -2; }
                [enc setComputePipelineState:pso];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bY offset:0 atIndex:2];
                [enc setBuffer:bXs offset:0 atIndex:3];
                [enc setBuffer:bPart offset:0 atIndex:4];
                [enc setBuffer:bLck offset:0 atIndex:5];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, p.u[8]) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (impl_kind == 2) {
            id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pMgM4DecN64M8 : ctx.pMgM4DecN64M16;
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bPart offset:0 atIndex:4];
            [enc setBuffer:bLck offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) >> 6u, 1u, p.u[8]) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (impl_kind == 3) {
            int use64 = (sk != 0u);
            id<MTLComputePipelineState> pso = use64 ? ctx.pMgM4GemmM64 : ctx.pMgM4GemmM32;
            if (!pso) { [enc endEncoding]; return -2; }
            p.u[7] = 0u;
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nt, use64 ? ((M + 63u) >> 6u) : ((M + 31u) >> 5u), 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (impl_kind == 4) {
            p.u[7] = 0u;
            p.u[8] = 0u;
            id<MTLComputePipelineState> pso;
            MTLSize grid, tg;
            if (sk == 2u) {
                pso = ctx.pMgM4StagedGemmM128N64;
                grid = MTLSizeMake((N + 63u) >> 6u, (M + 127u) >> 7u, 1u);
                tg = MTLSizeMake(128u, 1u, 1u);
            } else if (sk == 1u) {
                pso = ctx.pMgM4StagedGemmM64N64;
                grid = MTLSizeMake((N + 63u) >> 6u, (M + 63u) >> 6u, 1u);
                tg = MTLSizeMake(128u, 1u, 1u);
            } else {
                pso = ctx.pMgM4StagedGemmM64;
                grid = MTLSizeMake(nt, (M + 63u) >> 6u, 1u);
                tg = MTLSizeMake(64u, 1u, 1u);
            }
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        } else if (impl_kind == 5) {
            if (M < 2u || M > 8u) { [enc endEncoding]; return -1; }
            id<MTLComputePipelineState> pso = is_gs64 ? ctx.pCandCGs64N32 : ctx.pCandCN32;
            if (!pso) { [enc endEncoding]; return -2; }
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)8u * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            [enc setComputePipelineState:pso];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bPart offset:0 atIndex:4];
            [enc setBuffer:bLck offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, p.u[8]) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (impl_kind == 6) {
            if (M != 1u || !ctx.pMgQ4GemvM1NoSal) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:ctx.pMgQ4GemvM1NoSal];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (impl_kind == 7) {
            if (M < 2u || M > 16u || is_gs64) { [enc endEncoding]; return -1; }
            id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pCandCSingleC16Ks4 : ctx.pCandCM16SingleC16Ks4;
            if (!pso) { [enc endEncoding]; return -2; }
            uint32_t padM = (M <= 8u) ? 8u : 16u;
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)padM * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            [enc setComputePipelineState:pso];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (impl_kind == 8 || impl_kind == 9) {
            if (M < 2u || M > 16u || is_gs64) { [enc endEncoding]; return -1; }
            int is_n64 = (impl_kind == 9);
            id<MTLComputePipelineState> pso = (M <= 8u)
                ? (is_n64 ? ctx.pMgM4DecNoSalN64Ks4M8 : ctx.pMgM4DecNoSalN32Ks8M8)
                : (is_n64 ? ctx.pMgM4DecNoSalN64Ks4M16 : ctx.pMgM4DecNoSalN32Ks8M16);
            if (!pso) { [enc endEncoding]; return -2; }
            uint32_t gx = is_n64 ? ((N + 63u) >> 6u) : (N >> 5u);
            uint32_t tpg = is_n64 ? 128u : 256u;
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bY offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];
        } else {
            [enc endEncoding];
            return -1;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(y_out, bY.contents, (size_t)M * N * sizeof(float));
        return 0;
    }
}

int glimmer_test_mg_q4_multi(glimmer_test_ctx_t *tc, int impl_kind,
                             uint32_t M, uint32_t K, uint32_t n_projs, const uint32_t *Ns, uint32_t sk,
                             const uint8_t *const *wps, const uint16_t *const *wsos_f16,
                             const uint16_t *x_bf16, const float *x_sum, float *const *ys_out)
{
    if (!tc || !tc->box || M == 0u || n_projs == 0u || n_projs > 4u || (K & 255u) != 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t G = K >> 8u;
        uint32_t totN = 0u;
        id<MTLBuffer> bWps[4], bWsos[4], bYs[4];
        id<MTLBuffer> bDesc = [ctx.dev newBufferWithLength:4u * sizeof(mg_linear_desc_t) options:opts];
        mg_linear_desc_t *ds = (mg_linear_desc_t *)bDesc.contents;
        memset(ds, 0, 4u * sizeof(mg_linear_desc_t));
        for (uint32_t i = 0u; i < n_projs; i++) {
            uint32_t N = Ns[i];
            totN += N;
            size_t nt = N >> 5u;
            bWps[i] = [ctx.dev newBufferWithBytes:wps[i] length:nt * G * 4096u options:opts];
            bWsos[i] = [ctx.dev newBufferWithBytes:wsos_f16[i] length:nt * G * 32u * 4u options:opts];
            bYs[i] = [ctx.dev newBufferWithLength:(size_t)M * N * sizeof(float) options:opts];
            memset(bYs[i].contents, 0, bYs[i].length);
            ds[i].wp = [bWps[i] gpuAddress];
            ds[i].wso = [bWsos[i] gpuAddress];
            ds[i].flags = 0ULL;
            ds[i].N = N;
            ds[i].K = K;
        }
        for (uint32_t i = n_projs; i < 4u; i++) {
            bWps[i] = bWps[0]; bWsos[i] = bWsos[0]; bYs[i] = bYs[0];
        }
        size_t xs_rows = (M <= 16u) ? 16u : (size_t)M;
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x_bf16 length:(size_t)M * K * 2u options:opts];
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:xs_rows * G * sizeof(float) options:opts];
        memset(bXs.contents, 0, bXs.length);
        if (x_sum) memcpy(bXs.contents, x_sum, (size_t)M * G * sizeof(float));
        uint32_t effSk = (sk > 1u) ? sk : 1u;
        size_t totTiles = totN >> 5u;
        id<MTLBuffer> bPart = [ctx.dev newBufferWithLength:totTiles * effSk * 16u * 32u * sizeof(float) + 4096u options:opts];
        id<MTLBuffer> bLck = [ctx.dev newBufferWithLength:(totTiles + 16u) * sizeof(uint32_t) options:opts];
        memset(bLck.contents, 0, bLck.length);

        mg_params_t p;
        memset(&p, 0, sizeof(p));
        p.u[0] = M;
        p.u[1] = K;
        p.u[2] = n_projs;
        p.u[3] = 0u;
        p.u[4] = effSk;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (uint32_t i = 0u; i < n_projs; i++) {
            [enc useResource:bWps[i] usage:MTLResourceUsageRead];
            [enc useResource:bWsos[i] usage:MTLResourceUsageRead];
        }

        if (impl_kind == 0) {
            if (M == 1u) {
                [enc setComputePipelineState:ctx.pMgQ4MultiM1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bYs[0] offset:0 atIndex:2];
                [enc setBuffer:bYs[1] offset:0 atIndex:3];
                [enc setBuffer:bYs[2] offset:0 atIndex:4];
                [enc setBuffer:bYs[3] offset:0 atIndex:5];
                [enc setBuffer:bPart offset:0 atIndex:6];
                [enc setBuffer:bLck offset:0 atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(totTiles, effSk, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else if (M <= 16u) {
                uint32_t padM = (M <= 8u) ? 8u : 16u;
                id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)padM * K * 2u options:opts];
                gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
                id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pCandCMulti : ctx.pCandCM16Multi;
                uint32_t gx = (M <= 8u) ? (totN >> 6u) : (totN >> 5u);
                [enc setComputePipelineState:pso];
                [enc setBuffer:bXt offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bYs[0] offset:0 atIndex:2];
                [enc setBuffer:bYs[1] offset:0 atIndex:3];
                [enc setBuffer:bYs[2] offset:0 atIndex:4];
                [enc setBuffer:bYs[3] offset:0 atIndex:5];
                [enc setBuffer:bXs offset:0 atIndex:6];
                [enc setBuffer:bPart offset:0 atIndex:7];
                [enc setBuffer:bLck offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(gx, 1u, effSk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:ctx.pMgMultiPfM32];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bYs[0] offset:0 atIndex:2];
                [enc setBuffer:bYs[1] offset:0 atIndex:3];
                [enc setBuffer:bYs[2] offset:0 atIndex:4];
                [enc setBuffer:bYs[3] offset:0 atIndex:5];
                [enc setBuffer:bXs offset:0 atIndex:6];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake((totN + 63u) >> 6u, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (impl_kind == 1) {
            if (M == 1u) {
                if (!ctx.pMgM4MultiDecM1) { [enc endEncoding]; return -2; }
                [enc setComputePipelineState:ctx.pMgM4MultiDecM1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bYs[0] offset:0 atIndex:2];
                [enc setBuffer:bYs[1] offset:0 atIndex:3];
                [enc setBuffer:bYs[2] offset:0 atIndex:4];
                [enc setBuffer:bYs[3] offset:0 atIndex:5];
                [enc setBuffer:bPart offset:0 atIndex:6];
                [enc setBuffer:bLck offset:0 atIndex:7];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(totTiles, 1u, effSk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pMgM4MultiDecM8 : ctx.pMgM4MultiDecM16;
                if (!pso) { [enc endEncoding]; return -2; }
                [enc setComputePipelineState:pso];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bYs[0] offset:0 atIndex:2];
                [enc setBuffer:bYs[1] offset:0 atIndex:3];
                [enc setBuffer:bYs[2] offset:0 atIndex:4];
                [enc setBuffer:bYs[3] offset:0 atIndex:5];
                [enc setBuffer:bXs offset:0 atIndex:6];
                [enc setBuffer:bPart offset:0 atIndex:7];
                [enc setBuffer:bLck offset:0 atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(totTiles, 1u, effSk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (impl_kind == 2) {
            id<MTLComputePipelineState> pso;
            MTLSize grid, tg;
            if (sk == 3u) {
                pso = ctx.pMgM4StagedMultiM128N64;
                grid = MTLSizeMake(totN >> 6u, (M + 127u) >> 7u, 1u);
                tg = MTLSizeMake(128u, 1u, 1u);
            } else if (sk == 2u) {
                pso = ctx.pMgM4StagedMultiM64N64;
                grid = MTLSizeMake(totN >> 6u, (M + 63u) >> 6u, 1u);
                tg = MTLSizeMake(128u, 1u, 1u);
            } else if (sk == 1u) {
                pso = ctx.pMgM4StagedMultiM64;
                grid = MTLSizeMake(totTiles, (M + 63u) >> 6u, 1u);
                tg = MTLSizeMake(64u, 1u, 1u);
            } else {
                pso = (M >= 48u) ? ctx.pMgM4MultiM64 : ctx.pMgM4MultiM32;
                grid = MTLSizeMake(totTiles, (M >= 48u) ? ((M + 63u) >> 6u) : ((M + 31u) >> 5u), 1u);
                tg = MTLSizeMake(128u, 1u, 1u);
            }
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bYs[0] offset:0 atIndex:2];
            [enc setBuffer:bYs[1] offset:0 atIndex:3];
            [enc setBuffer:bYs[2] offset:0 atIndex:4];
            [enc setBuffer:bYs[3] offset:0 atIndex:5];
            if (sk == 0u) [enc setBuffer:bXs offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        } else if (impl_kind == 3) {
            if (M < 2u || M > 8u || !ctx.pCandCMultiN32) { [enc endEncoding]; return -2; }
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)8u * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            [enc setComputePipelineState:ctx.pCandCMultiN32];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bYs[0] offset:0 atIndex:2];
            [enc setBuffer:bYs[1] offset:0 atIndex:3];
            [enc setBuffer:bYs[2] offset:0 atIndex:4];
            [enc setBuffer:bYs[3] offset:0 atIndex:5];
            [enc setBuffer:bXs offset:0 atIndex:6];
            [enc setBuffer:bPart offset:0 atIndex:7];
            [enc setBuffer:bLck offset:0 atIndex:8];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totTiles, 1u, effSk) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (impl_kind == 4) {
            if (M != 1u || !ctx.pMgQ4MultiM1NoSal) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:ctx.pMgQ4MultiM1NoSal];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bYs[0] offset:0 atIndex:2];
            [enc setBuffer:bYs[1] offset:0 atIndex:3];
            [enc setBuffer:bYs[2] offset:0 atIndex:4];
            [enc setBuffer:bYs[3] offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (impl_kind == 5) {
            if (M < 2u || M > 16u) { [enc endEncoding]; return -1; }
            id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pCandCMultiC16Ks4 : ctx.pCandCM16MultiC16Ks4;
            if (!pso) { [enc endEncoding]; return -2; }
            uint32_t padM = (M <= 8u) ? 8u : 16u;
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)padM * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            [enc setComputePipelineState:pso];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bYs[0] offset:0 atIndex:2];
            [enc setBuffer:bYs[1] offset:0 atIndex:3];
            [enc setBuffer:bYs[2] offset:0 atIndex:4];
            [enc setBuffer:bYs[3] offset:0 atIndex:5];
            [enc setBuffer:bXs offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totN >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (impl_kind == 6) {
            if (M < 2u || M > 16u) { [enc endEncoding]; return -1; }
            int use_ks8 = (M > 8u && sk >= 8u);
            id<MTLComputePipelineState> pso = (M <= 8u)
                ? ctx.pMgM4MultiDecNoSalKs4M8
                : (use_ks8 ? ctx.pMgM4MultiDecNoSalKs8M16 : ctx.pMgM4MultiDecNoSalKs4M16);
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bYs[0] offset:0 atIndex:2];
            [enc setBuffer:bYs[1] offset:0 atIndex:3];
            [enc setBuffer:bYs[2] offset:0 atIndex:4];
            [enc setBuffer:bYs[3] offset:0 atIndex:5];
            [enc setBuffer:bXs offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(totTiles, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(use_ks8 ? 256u : 128u, 1u, 1u)];
        } else {
            [enc endEncoding];
            return -1;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        for (uint32_t i = 0u; i < n_projs; i++) {
            memcpy(ys_out[i], bYs[i].contents, (size_t)M * Ns[i] * sizeof(float));
        }
        return 0;
    }
}

int glimmer_test_mg_q4_gu(glimmer_test_ctx_t *tc, int impl_kind,
                          uint32_t M, uint32_t N, uint32_t K,
                          const uint8_t *wpg, const uint16_t *wsog_f16,
                          const uint8_t *wpu, const uint16_t *wsou_f16,
                          const uint16_t *x_bf16, const float *x_sum,
                          uint16_t *out_bf16, float *x_sum_out)
{
    if (!tc || !tc->box || M == 0u || (N & 31u) != 0u || (K & 255u) != 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t G = K >> 8u;
        size_t nt = N >> 5u;
        id<MTLBuffer> bWpg = [ctx.dev newBufferWithBytes:wpg length:nt * G * 4096u options:opts];
        id<MTLBuffer> bWsog = [ctx.dev newBufferWithBytes:wsog_f16 length:nt * G * 32u * 4u options:opts];
        id<MTLBuffer> bWpu = [ctx.dev newBufferWithBytes:wpu length:nt * G * 4096u options:opts];
        id<MTLBuffer> bWsou = [ctx.dev newBufferWithBytes:wsou_f16 length:nt * G * 32u * 4u options:opts];
        id<MTLBuffer> bDesc = [ctx.dev newBufferWithLength:2u * sizeof(mg_linear_desc_t) options:opts];
        mg_linear_desc_t *ds = (mg_linear_desc_t *)bDesc.contents;
        ds[0].wp = [bWpg gpuAddress]; ds[0].wso = [bWsog gpuAddress]; ds[0].flags = 0ULL; ds[0].N = N; ds[0].K = K;
        ds[1].wp = [bWpu gpuAddress]; ds[1].wso = [bWsou gpuAddress]; ds[1].flags = 0ULL; ds[1].N = N; ds[1].K = K;

        size_t xs_rows = (M <= 16u) ? 16u : (size_t)M;
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x_bf16 length:(size_t)M * K * 2u options:opts];
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:xs_rows * G * sizeof(float) options:opts];
        memset(bXs.contents, 0, bXs.length);
        if (x_sum) memcpy(bXs.contents, x_sum, (size_t)M * G * sizeof(float));
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:(size_t)M * N * 2u options:opts];
        memset(bOut.contents, 0, bOut.length);
        id<MTLBuffer> bXso = [ctx.dev newBufferWithLength:xs_rows * ((impl_kind == 7) ? (N >> 4u) : nt) * sizeof(float) options:opts];
        memset(bXso.contents, 0, bXso.length);
        id<MTLBuffer> bPart = [ctx.dev newBufferWithLength:4096u options:opts];
        id<MTLBuffer> bLck = [ctx.dev newBufferWithLength:(nt + 16u) * sizeof(uint32_t) options:opts];
        memset(bLck.contents, 0, bLck.length);

        mg_params_t p;
        memset(&p, 0, sizeof(p));
        p.u[0] = M;
        p.u[1] = N;
        p.u[2] = K;
        p.u[3] = 0u;
        p.u[4] = 1u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:bWpg usage:MTLResourceUsageRead];
        [enc useResource:bWsog usage:MTLResourceUsageRead];
        [enc useResource:bWpu usage:MTLResourceUsageRead];
        [enc useResource:bWsou usage:MTLResourceUsageRead];

        if (impl_kind == 0) {
            if (M == 1u) {
                [enc setComputePipelineState:ctx.pMgQ4GuM1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bPart offset:0 atIndex:3];
                [enc setBuffer:bLck offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:ctx.pMgGuPfM32];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bXs offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, (M + 31u) >> 5u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (impl_kind == 1) {
            if (M == 1u) {
                if (!ctx.pMgM4GuDecM1) { [enc endEncoding]; return -2; }
                [enc setComputePipelineState:ctx.pMgM4GuDecM1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pMgM4GuDecM8 : ctx.pMgM4GuDecM16;
                if (!pso) { [enc endEncoding]; return -2; }
                [enc setComputePipelineState:pso];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bDesc offset:0 atIndex:1];
                [enc setBuffer:bOut offset:0 atIndex:2];
                [enc setBuffer:bXs offset:0 atIndex:3];
                [enc setBuffer:bXso offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        } else if (impl_kind == 2) {
            int use64 = (M >= 48u);
            id<MTLComputePipelineState> pso = use64 ? ctx.pMgM4GuM64 : ctx.pMgM4GuM32;
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nt, use64 ? ((M + 63u) >> 6u) : ((M + 31u) >> 5u), 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (impl_kind == 3 || impl_kind == 4) {
            int use128 = (impl_kind == 4);
            id<MTLComputePipelineState> pso = use128 ? ctx.pMgM4StagedGuM128 : ctx.pMgM4StagedGuM64;
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nt, use128 ? ((M + 127u) >> 7u) : ((M + 63u) >> 6u), 1u)
                threadsPerThreadgroup:MTLSizeMake(use128 ? 128u : 64u, 1u, 1u)];
        } else if (impl_kind == 5) {
            if (M < 9u || M > 16u || !ctx.pCandCM16Gu) { [enc endEncoding]; return -2; }
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)16u * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            id<MTLBuffer> bXtOut = [ctx.dev newBufferWithLength:(size_t)16u * N * 2u options:opts];
            memset(bXtOut.contents, 0, bXtOut.length);
            [enc setComputePipelineState:ctx.pCandCM16Gu];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bXso offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bXtOut offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(512u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            const uint16_t *t16 = (const uint16_t *)bXtOut.contents;
            for (uint32_t m = 0u; m < M; m++) {
                size_t base = (m >= 8u) ? ((size_t)N << 3) : 0u;
                uint32_t rr = m & 7u;
                for (uint32_t c = 0u; c < N; c++) {
                    uint32_t vec_idx = (c & ~63u) | (((c >> 3) & 1u) << 5) | (((c >> 4) & 3u) << 3) | (((c >> 2) & 1u) << 2) | (rr >> 1);
                    uint32_t lane = ((c & 3u) << 1) | (rr & 1u);
                    out_bf16[(size_t)m * N + c] = t16[base + (((size_t)vec_idx << 3) | (size_t)lane)];
                }
            }
            if (x_sum_out) memcpy(x_sum_out, bXso.contents, (size_t)M * nt * sizeof(float));
            return 0;
        } else if (impl_kind == 6) {
            if (M != 1u || !ctx.pMgQ4GuM1NoSal) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:ctx.pMgQ4GuM1NoSal];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 2u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else if (impl_kind == 7) {
            if (M < 2u || M > 16u) { [enc endEncoding]; return -1; }
            id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pCandCGuC16Ks4 : ctx.pCandCM16GuC16Ks4;
            if (!pso) { [enc endEncoding]; return -2; }
            uint32_t padM = (M <= 8u) ? 8u : 16u;
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)padM * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            id<MTLBuffer> bXtOut = [ctx.dev newBufferWithLength:(size_t)padM * N * 2u options:opts];
            memset(bXtOut.contents, 0, bXtOut.length);
            [enc setComputePipelineState:pso];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bXso offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bXtOut offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(N >> 4u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return -1;
            const uint16_t *t16 = (const uint16_t *)bXtOut.contents;
            for (uint32_t m = 0u; m < M; m++) {
                size_t base = (m >= 8u) ? ((size_t)N << 3) : 0u;
                uint32_t rr = m & 7u;
                for (uint32_t c = 0u; c < N; c++) {
                    uint32_t vec_idx = (c & ~63u) | (((c >> 3) & 1u) << 5) | (((c >> 4) & 3u) << 3) | (((c >> 2) & 1u) << 2) | (rr >> 1);
                    uint32_t lane = ((c & 3u) << 1) | (rr & 1u);
                    out_bf16[(size_t)m * N + c] = t16[base + (((size_t)vec_idx << 3) | (size_t)lane)];
                }
            }
            if (x_sum_out) memcpy(x_sum_out, bXso.contents, (size_t)M * (N >> 4u) * sizeof(float));
            return 0;
        } else if (impl_kind == 8) {
            if (M < 2u || M > 16u || !ctx.pMgM4GuDecNoSalKs4M16) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:ctx.pMgM4GuDecNoSalKs4M16];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bXso offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc endEncoding];
            return -1;
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out_bf16, bOut.contents, (size_t)M * N * 2u);
        if (x_sum_out) memcpy(x_sum_out, bXso.contents, (size_t)M * nt * sizeof(float));
        return 0;
    }
}

int glimmer_test_mg_attn_prefill(glimmer_test_ctx_t *tc, int use_m4,
                                 uint32_t M, uint32_t base_pos, uint32_t is_sliding,
                                 const float *q, const uint16_t *k_cache, const uint16_t *v_cache,
                                 const float *gate, uint16_t *out_bf16, float *x_sum_out)
{
    if (!tc || !tc->box || M == 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        if (use_m4 && !ctx.pMgM4AttnPrefill) return -2;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t kv_slots = is_sliding ? 4096u : (base_pos + M);
        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q length:(size_t)M * 4096u * sizeof(float) options:opts];
        id<MTLBuffer> bK = [ctx.dev newBufferWithBytes:k_cache length:(size_t)kv_slots * 256u * 2u options:opts];
        id<MTLBuffer> bV = [ctx.dev newBufferWithBytes:v_cache length:(size_t)kv_slots * 256u * 2u options:opts];
        id<MTLBuffer> bG = [ctx.dev newBufferWithBytes:gate length:(size_t)M * 4096u * sizeof(float) options:opts];
        id<MTLBuffer> bO = [ctx.dev newBufferWithLength:(size_t)M * 4096u * 2u options:opts];
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:(size_t)M * 16u * sizeof(float) options:opts];
        mg_params_t p;
        memset(&p, 0, sizeof(p));
        p.u[0] = M;
        p.u[1] = base_pos;
        p.u[2] = is_sliding;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:(use_m4 ? ctx.pMgM4AttnPrefill : ctx.pMgAttnPrefill)];
        [enc setBuffer:bQ offset:0 atIndex:0];
        [enc setBuffer:bK offset:0 atIndex:1];
        [enc setBuffer:bV offset:0 atIndex:2];
        [enc setBuffer:bG offset:0 atIndex:3];
        [enc setBuffer:bO offset:0 atIndex:4];
        [enc setBuffer:bXs offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(2u, use_m4 ? ((M + 3u) >> 2u) : ((M + 1u) >> 1u), 1u)
            threadsPerThreadgroup:MTLSizeMake(use_m4 ? 128u : 256u, 1u, 1u)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out_bf16, bO.contents, (size_t)M * 4096u * 2u);
        if (x_sum_out) memcpy(x_sum_out, bXs.contents, (size_t)M * 16u * sizeof(float));
        return 0;
    }
}

int glimmer_test_mg_lm_argmax(glimmer_test_ctx_t *tc, int use_m4,
                              uint32_t M, uint32_t V, uint32_t K,
                              float mult, float softcap,
                              const uint8_t *wp, const uint16_t *wso_f16,
                              const uint16_t *x_bf16, const float *x_sum, uint32_t *arg_out)
{
    if (!tc || !tc->box || M == 0u || M > 16u || (V & 63u) != 0u || (K & 255u) != 0u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t G = K >> 8u;
        size_t nt = V >> 5u;
        id<MTLBuffer> bWp = [ctx.dev newBufferWithBytes:wp length:nt * G * 4096u options:opts];
        id<MTLBuffer> bWso = [ctx.dev newBufferWithBytes:wso_f16 length:nt * G * 32u * 4u options:opts];
        id<MTLBuffer> bDesc = [ctx.dev newBufferWithLength:sizeof(mg_linear_desc_t) options:opts];
        mg_linear_desc_t *d = (mg_linear_desc_t *)bDesc.contents;
        d->wp = [bWp gpuAddress]; d->wso = [bWso gpuAddress]; d->flags = 0ULL; d->N = V; d->K = K;
        id<MTLBuffer> bX = [ctx.dev newBufferWithBytes:x_bf16 length:(size_t)M * K * 2u options:opts];
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:16u * G * sizeof(float) options:opts];
        memset(bXs.contents, 0, bXs.length);
        if (x_sum) memcpy(bXs.contents, x_sum, (size_t)M * G * sizeof(float));
        id<MTLBuffer> bPV = [ctx.dev newBufferWithLength:(size_t)M * 8192u * sizeof(float) options:opts];
        id<MTLBuffer> bPI = [ctx.dev newBufferWithLength:(size_t)M * 8192u * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bOut = [ctx.dev newBufferWithLength:(size_t)M * sizeof(uint32_t) options:opts];
        id<MTLBuffer> bLck = [ctx.dev newBufferWithLength:(nt + 16u) * sizeof(uint32_t) options:opts];
        memset(bLck.contents, 0, bLck.length);

        mg_params_t p;
        memset(&p, 0, sizeof(p));
        p.u[0] = M; p.u[1] = V; p.u[2] = K; p.u[3] = 0u;
        p.u[4] = 2u; p.u[5] = mg_f2u(mult); p.u[6] = mg_f2u(softcap);
        p.u[7] = 0u; p.u[8] = 1u;

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc useResource:bWp usage:MTLResourceUsageRead];
        [enc useResource:bWso usage:MTLResourceUsageRead];
        uint32_t nTG = 0u;
        if (M == 1u) {
            nTG = (V + 31u) >> 5u;
            id<MTLComputePipelineState> pso = use_m4 ? ctx.pMgM4DecM1 : ctx.pMgQ4GemvM1Argmax;
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bPV offset:0 atIndex:2];
            [enc setBuffer:bPI offset:0 atIndex:3];
            if (use_m4) [enc setBuffer:bLck offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (use_m4) {
            nTG = (V + 63u) >> 6u;
            id<MTLComputePipelineState> pso = (M <= 8u) ? ctx.pMgM4DecN64M8Argmax : ctx.pMgM4DecN64M16Argmax;
            if (!pso) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:pso];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bPV offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bPI offset:0 atIndex:4];
            [enc setBuffer:bLck offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            uint32_t padM = (M <= 8u) ? 8u : 16u;
            nTG = (M <= 8u) ? ((V + 63u) >> 6u) : ((V + 31u) >> 5u);
            id<MTLBuffer> bXt = [ctx.dev newBufferWithLength:(size_t)padM * K * 2u options:opts];
            gl_pack_x_t16(x_bf16, (uint16_t *)bXt.contents, M, K);
            [enc setComputePipelineState:(M <= 8u ? ctx.pCandCArgmax : ctx.pCandCM16Argmax)];
            [enc setBuffer:bXt offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bPV offset:0 atIndex:2];
            [enc setBuffer:bXs offset:0 atIndex:3];
            [enc setBuffer:bPI offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(nTG, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        gl_enc_barrier(enc);
        mg_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.u[0] = M; ap.u[1] = V; ap.u[2] = nTG;
        [enc setComputePipelineState:ctx.pMgArgmaxP2];
        [enc setBuffer:bPV offset:0 atIndex:0];
        [enc setBuffer:bPI offset:0 atIndex:1];
        [enc setBuffer:bOut offset:0 atIndex:2];
        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(arg_out, bOut.contents, (size_t)M * sizeof(uint32_t));
        return 0;
    }
}

int glimmer_test_mg_attn_8row(glimmer_test_ctx_t *tc, int use_8row, uint32_t is_q4,
                              uint32_t M, uint32_t base_pos, uint32_t is_sliding,
                              uint32_t use_tree_mask, const uint32_t *pos_buf, const uint32_t *tree_msk,
                              const float *q, const float *k_in, const float *v_in,
                              const float *gate, uint16_t *out_bf16, float *x_sum_out)
{
    if (!tc || !tc->box || M < 2u || M > 16u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        if (use_8row && !ctx.pMgCandAttn8RowMma) return -2;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t tot_kv = base_pos + M;
        uint32_t cap = is_sliding ? 4096u : (tot_kv + 64u);
        size_t kv_bytes = (size_t)cap * (is_q4 ? 160u : 512u);
        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q length:(size_t)M * 4096u * sizeof(float) options:opts];
        id<MTLBuffer> bQtmp = [ctx.dev newBufferWithLength:(size_t)tot_kv * 4096u * sizeof(float) options:opts];
        memset(bQtmp.contents, 0, bQtmp.length);
        id<MTLBuffer> bKin = [ctx.dev newBufferWithBytes:k_in length:(size_t)tot_kv * 256u * sizeof(float) options:opts];
        id<MTLBuffer> bVin = [ctx.dev newBufferWithBytes:v_in length:(size_t)tot_kv * 256u * sizeof(float) options:opts];
        id<MTLBuffer> bK = [ctx.dev newBufferWithLength:kv_bytes options:opts];
        id<MTLBuffer> bV = [ctx.dev newBufferWithLength:kv_bytes options:opts];
        memset(bK.contents, 0, kv_bytes);
        memset(bV.contents, 0, kv_bytes);
        id<MTLBuffer> bPos = [ctx.dev newBufferWithLength:64u options:opts];
        id<MTLBuffer> bMsk = [ctx.dev newBufferWithLength:64u options:opts];
        memset(bPos.contents, 0, 64u);
        memset(bMsk.contents, 0, 64u);
        if (pos_buf) memcpy(bPos.contents, pos_buf, (size_t)M * sizeof(uint32_t));
        if (tree_msk) memcpy(bMsk.contents, tree_msk, (size_t)M * sizeof(uint32_t));
        id<MTLBuffer> bG = [ctx.dev newBufferWithBytes:gate length:(size_t)M * 4096u * sizeof(float) options:opts];
        id<MTLBuffer> bO = [ctx.dev newBufferWithLength:16u * 4096u * 2u options:opts];
        memset(bO.contents, 0, bO.length);
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:16u * 16u * sizeof(float) options:opts];
        memset(bXs.contents, 0, bXs.length);
        id<MTLBuffer> bPO = [ctx.dev newBufferWithLength:8388608u options:opts];
        id<MTLBuffer> bPML = [ctx.dev newBufferWithLength:262144u options:opts];
        id<MTLBuffer> bLck = [ctx.dev newBufferWithLength:1024u options:opts];
        memset(bLck.contents, 0, 1024u);

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        mg_params_t rp;
        memset(&rp, 0, sizeof(rp));
        rp.u[0] = tot_kv; rp.u[1] = 0u; rp.u[2] = is_sliding; rp.u[3] = cap;
        rp.u[4] = mg_f2u(1e-5f); rp.u[5] = mg_f2u(1.0f); rp.u[6] = mg_f2u(is_sliding ? 500000.0f : 0.0f);
        rp.u[7] = 0u; rp.u[8] = 0u; rp.u[9] = is_q4;
        [enc setComputePipelineState:ctx.pMgQkRopeKv];
        [enc setBuffer:bQtmp offset:0 atIndex:0];
        [enc setBuffer:bKin offset:0 atIndex:1];
        [enc setBuffer:bVin offset:0 atIndex:2];
        [enc setBuffer:bK offset:0 atIndex:3];
        [enc setBuffer:bV offset:0 atIndex:4];
        [enc setBuffer:bPos offset:0 atIndex:5];
        [enc setBuffer:bQtmp offset:0 atIndex:6];
        [enc setBytes:&rp length:sizeof(rp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(17u, tot_kv, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        gl_enc_barrier(enc);

        mg_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.u[0] = M; ap.u[1] = base_pos; ap.u[2] = is_sliding; ap.u[3] = cap;
        ap.u[5] = use_tree_mask; ap.u[6] = (pos_buf != NULL) ? 1u : 0u;
        ap.u[7] = M; ap.u[8] = 0u; ap.u[9] = 1u; ap.u[10] = is_q4;
        if (use_8row == 2) {
            if (!ctx.pMgCandAttnDecNoSal) { [enc endEncoding]; return -2; }
            [enc setComputePipelineState:ctx.pMgCandAttnDecNoSal];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bPos offset:0 atIndex:3];
            [enc setBuffer:bMsk offset:0 atIndex:4];
            [enc setBuffer:bG offset:0 atIndex:5];
            [enc setBuffer:bXs offset:0 atIndex:6];
            [enc setBuffer:bO offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16u, M, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (use_8row) {
            [enc setComputePipelineState:ctx.pMgCandAttn8RowMma];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bPos offset:0 atIndex:3];
            [enc setBuffer:bMsk offset:0 atIndex:4];
            [enc setBuffer:bG offset:0 atIndex:5];
            [enc setBuffer:bXs offset:0 atIndex:6];
            [enc setBuffer:bO offset:0 atIndex:7];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16u, (M + 7u) >> 3u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            uint32_t nSp = (tot_kv >= 64u) ? 8u : 1u;
            ap.u[4] = nSp;
            [enc setComputePipelineState:ctx.pMgCandAttnM8Sal];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bPO offset:0 atIndex:3];
            [enc setBuffer:bPML offset:0 atIndex:4];
            [enc setBuffer:bPos offset:0 atIndex:5];
            [enc setBuffer:bMsk offset:0 atIndex:6];
            [enc setBuffer:bG offset:0 atIndex:7];
            [enc setBuffer:bLck offset:0 atIndex:8];
            [enc setBuffer:bXs offset:0 atIndex:9];
            [enc setBuffer:bO offset:0 atIndex:10];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(2u, (M + 1u) >> 1u, nSp) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out_bf16, bO.contents, (size_t)M * 4096u * 2u);
        if (x_sum_out) memcpy(x_sum_out, bXs.contents, (size_t)M * 16u * sizeof(float));
        return 0;
    }
}

int glimmer_test_mg_attn_batch_m1(glimmer_test_ctx_t *tc, int use_batch, uint32_t is_q4,
                                  uint32_t nAct, const uint32_t *positions, uint32_t is_sliding,
                                  const float *q, const float *k_hist, const float *v_hist,
                                  const float *gate, uint16_t *out_bf16, float *x_sum_out)
{
    if (!tc || !tc->box || nAct == 0u || nAct > 8u) return -1;
    @autoreleasepool {
        GlimmerCtx *ctx = (__bridge GlimmerCtx *)tc->box;
        if (use_batch && (!ctx.pMgQkRopeKvBatch || !ctx.pMgCandAttnM1Batch)) return -2;
        MTLResourceOptions opts = MTLResourceStorageModeShared;
        uint32_t max_pos = 0u;
        for (uint32_t k = 0u; k < nAct; k++) if (positions[k] > max_pos) max_pos = positions[k];
        uint32_t cap = is_sliding ? 4096u : (max_pos + 64u);
        size_t kv_bytes = (size_t)cap * (is_q4 ? 160u : 512u);

        id<MTLBuffer> bQ = [ctx.dev newBufferWithBytes:q length:(size_t)nAct * 4096u * sizeof(float) options:opts];
        id<MTLBuffer> bKcur = [ctx.dev newBufferWithLength:(size_t)nAct * 256u * sizeof(float) options:opts];
        id<MTLBuffer> bVcur = [ctx.dev newBufferWithLength:(size_t)nAct * 256u * sizeof(float) options:opts];
        id<MTLBuffer> bG = [ctx.dev newBufferWithBytes:gate length:(size_t)nAct * 4096u * sizeof(float) options:opts];
        id<MTLBuffer> bO = [ctx.dev newBufferWithLength:(size_t)nAct * 4096u * 2u options:opts];
        id<MTLBuffer> bXs = [ctx.dev newBufferWithLength:16u * 16u * sizeof(float) options:opts];
        id<MTLBuffer> bPO = [ctx.dev newBufferWithLength:(size_t)nAct * 8388608u options:opts];
        id<MTLBuffer> bPML = [ctx.dev newBufferWithLength:(size_t)nAct * 262144u options:opts];
        id<MTLBuffer> bLck = [ctx.dev newBufferWithLength:4096u options:opts];
        id<MTLBuffer> bPos = [ctx.dev newBufferWithLength:64u options:opts];
        memset(bO.contents, 0, bO.length);
        memset(bXs.contents, 0, bXs.length);
        memset(bLck.contents, 0, 4096u);
        memset(bPos.contents, 0, 64u);

        id<MTLBuffer> bDesc = [ctx.dev newBufferWithLength:(size_t)nAct * sizeof(mg_kv_desc_t) options:opts];
        mg_kv_desc_t *kds = (mg_kv_desc_t *)bDesc.contents;
        NSMutableArray *kvBufs = [NSMutableArray arrayWithCapacity:nAct * 2u];
        id<MTLBuffer> bQtmp = [ctx.dev newBufferWithLength:(size_t)(max_pos + 1u) * 4096u * sizeof(float) options:opts];
        memset(bQtmp.contents, 0, bQtmp.length);
        id<MTLBuffer> bKh = [ctx.dev newBufferWithBytes:k_hist length:(size_t)(max_pos + 1u) * 256u * sizeof(float) options:opts];
        id<MTLBuffer> bVh = [ctx.dev newBufferWithBytes:v_hist length:(size_t)(max_pos + 1u) * 256u * sizeof(float) options:opts];

        id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t batch_sp[16];
        for (uint32_t k = 0u; k < nAct; k++) {
            id<MTLBuffer> bK = [ctx.dev newBufferWithLength:kv_bytes options:opts];
            id<MTLBuffer> bV = [ctx.dev newBufferWithLength:kv_bytes options:opts];
            memset(bK.contents, 0, kv_bytes);
            memset(bV.contents, 0, kv_bytes);
            [kvBufs addObject:bK]; [kvBufs addObject:bV];
            [enc useResource:bK usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
            [enc useResource:bV usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
            kds[k].kc = [bK gpuAddress];
            kds[k].vc = [bV gpuAddress];
            kds[k].is_sliding = is_sliding;
            kds[k].pad = is_q4;
            batch_sp[k * 2u] = k;
            batch_sp[k * 2u + 1u] = positions[k];
            memcpy((float *)bKcur.contents + (size_t)k * 256u, k_hist + (size_t)positions[k] * 256u, 256u * sizeof(float));
            memcpy((float *)bVcur.contents + (size_t)k * 256u, v_hist + (size_t)positions[k] * 256u, 256u * sizeof(float));

            if (positions[k] > 0u) {
                mg_params_t hp;
                memset(&hp, 0, sizeof(hp));
                hp.u[0] = positions[k]; hp.u[1] = 0u; hp.u[2] = is_sliding; hp.u[3] = cap;
                hp.u[4] = mg_f2u(1e-5f); hp.u[5] = mg_f2u(1.0f); hp.u[6] = mg_f2u(is_sliding ? 500000.0f : 0.0f);
                hp.u[9] = is_q4;
                [enc setComputePipelineState:ctx.pMgQkRopeKv];
                [enc setBuffer:bQtmp offset:0 atIndex:0];
                [enc setBuffer:bKh offset:0 atIndex:1];
                [enc setBuffer:bVh offset:0 atIndex:2];
                [enc setBuffer:bK offset:0 atIndex:3];
                [enc setBuffer:bV offset:0 atIndex:4];
                [enc setBuffer:bPos offset:0 atIndex:5];
                [enc setBuffer:bQtmp offset:0 atIndex:6];
                [enc setBytes:&hp length:sizeof(hp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(17u, positions[k], 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
        }
        gl_enc_barrier(enc);

        if (use_batch == 2) {
            if (nAct != 1u || !ctx.pMgCandAttnM1NoSal) { [enc endEncoding]; return -2; }
            id<MTLBuffer> bK = kvBufs[0];
            id<MTLBuffer> bV = kvBufs[1];
            mg_params_t rp;
            memset(&rp, 0, sizeof(rp));
            rp.u[0] = 1u; rp.u[1] = positions[0]; rp.u[2] = is_sliding; rp.u[3] = cap;
            rp.u[4] = mg_f2u(1e-5f); rp.u[5] = mg_f2u(1.0f); rp.u[6] = mg_f2u(is_sliding ? 500000.0f : 0.0f);
            rp.u[9] = is_q4;
            [enc setComputePipelineState:ctx.pMgQkRopeKv];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bKcur offset:0 atIndex:1];
            [enc setBuffer:bVcur offset:0 atIndex:2];
            [enc setBuffer:bK offset:0 atIndex:3];
            [enc setBuffer:bV offset:0 atIndex:4];
            [enc setBuffer:bPos offset:0 atIndex:5];
            [enc setBuffer:bQ offset:0 atIndex:6];
            [enc setBytes:&rp length:sizeof(rp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(17u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            gl_enc_barrier(enc);
            mg_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.u[1] = positions[0]; ap.u[2] = is_sliding; ap.u[8] = is_q4;
            [enc setComputePipelineState:ctx.pMgCandAttnM1NoSal];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bK offset:0 atIndex:1];
            [enc setBuffer:bV offset:0 atIndex:2];
            [enc setBuffer:bG offset:0 atIndex:3];
            [enc setBuffer:bO offset:0 atIndex:4];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(32u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else if (use_batch) {
            mg_params_t rp;
            memset(&rp, 0, sizeof(rp));
            rp.u[0] = nAct; rp.u[1] = 1u; rp.u[2] = 0u; rp.u[3] = is_sliding;
            rp.u[4] = mg_f2u(1e-5f); rp.u[5] = mg_f2u(1.0f); rp.u[6] = mg_f2u(is_sliding ? 500000.0f : 0.0f);
            [enc setComputePipelineState:ctx.pMgQkRopeKvBatch];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bKcur offset:0 atIndex:1];
            [enc setBuffer:bVcur offset:0 atIndex:2];
            [enc setBuffer:bDesc offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:11];
            [enc setBytes:batch_sp length:(nAct * 2u * sizeof(uint32_t)) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(17u, nAct, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            gl_enc_barrier(enc);

            uint32_t nSp = 4u;
            mg_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.u[0] = nAct; ap.u[1] = 1u; ap.u[2] = 0u; ap.u[3] = is_sliding;
            ap.u[4] = nSp; ap.u[5] = 0u; ap.u[6] = 0u;
            [enc setComputePipelineState:ctx.pMgCandAttnM1Batch];
            [enc setBuffer:bQ offset:0 atIndex:0];
            [enc setBuffer:bDesc offset:0 atIndex:1];
            [enc setBuffer:bG offset:0 atIndex:2];
            [enc setBuffer:bO offset:0 atIndex:3];
            [enc setBuffer:bXs offset:0 atIndex:4];
            [enc setBuffer:bPO offset:0 atIndex:5];
            [enc setBuffer:bPML offset:0 atIndex:6];
            [enc setBuffer:bLck offset:0 atIndex:7];
            [enc setBuffer:bO offset:0 atIndex:8];
            [enc setBytes:&ap length:sizeof(ap) atIndex:11];
            [enc setBytes:batch_sp length:(nAct * 2u * sizeof(uint32_t)) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(2u, nAct, nSp) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            for (uint32_t k = 0u; k < nAct; k++) {
                id<MTLBuffer> bK = kvBufs[k * 2u];
                id<MTLBuffer> bV = kvBufs[k * 2u + 1u];
                mg_params_t rp;
                memset(&rp, 0, sizeof(rp));
                rp.u[0] = 1u; rp.u[1] = positions[k]; rp.u[2] = is_sliding; rp.u[3] = cap;
                rp.u[4] = mg_f2u(1e-5f); rp.u[5] = mg_f2u(1.0f); rp.u[6] = mg_f2u(is_sliding ? 500000.0f : 0.0f);
                rp.u[9] = is_q4;
                [enc setComputePipelineState:ctx.pMgQkRopeKv];
                [enc setBuffer:bQ offset:(NSUInteger)((uint64_t)k * 16384ULL) atIndex:0];
                [enc setBuffer:bKcur offset:(NSUInteger)((uint64_t)k * 1024ULL) atIndex:1];
                [enc setBuffer:bVcur offset:(NSUInteger)((uint64_t)k * 1024ULL) atIndex:2];
                [enc setBuffer:bK offset:0 atIndex:3];
                [enc setBuffer:bV offset:0 atIndex:4];
                [enc setBuffer:bPos offset:0 atIndex:5];
                [enc setBuffer:bQ offset:0 atIndex:6];
                [enc setBytes:&rp length:sizeof(rp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(17u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            }
            gl_enc_barrier(enc);
            for (uint32_t k = 0u; k < nAct; k++) {
                id<MTLBuffer> bK = kvBufs[k * 2u];
                id<MTLBuffer> bV = kvBufs[k * 2u + 1u];
                mg_params_t ap;
                memset(&ap, 0, sizeof(ap));
                ap.u[1] = positions[k]; ap.u[2] = is_sliding; ap.u[4] = 8u; ap.u[8] = is_q4;
                [enc setComputePipelineState:ctx.pMgCandAttnM1];
                [enc setBuffer:bQ offset:(NSUInteger)((uint64_t)k * 16384ULL) atIndex:0];
                [enc setBuffer:bK offset:0 atIndex:1];
                [enc setBuffer:bV offset:0 atIndex:2];
                [enc setBuffer:bG offset:(NSUInteger)((uint64_t)k * 16384ULL) atIndex:3];
                [enc setBuffer:bO offset:(NSUInteger)((uint64_t)k * 8192ULL) atIndex:4];
                [enc setBuffer:bXs offset:(NSUInteger)((uint64_t)k * 64ULL) atIndex:5];
                [enc setBuffer:bPO offset:(NSUInteger)((uint64_t)k * 8388608ULL) atIndex:6];
                [enc setBuffer:bPML offset:(NSUInteger)((uint64_t)k * 262144ULL) atIndex:7];
                [enc setBuffer:bLck offset:(NSUInteger)((uint64_t)k * 64ULL) atIndex:8];
                [enc setBuffer:bO offset:0 atIndex:9];
                [enc setBytes:&ap length:sizeof(ap) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(2u, 1u, 8u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
        memcpy(out_bf16, bO.contents, (size_t)nAct * 4096u * 2u);
        if (x_sum_out) memcpy(x_sum_out, bXs.contents, (size_t)nAct * 16u * sizeof(float));
        return 0;
    }
}
