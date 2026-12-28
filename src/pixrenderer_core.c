#define _POSIX_C_SOURCE 200809L
#include "pixrenderer.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef PIXR_HAVE_ZLIB
#include <zlib.h>
#endif

static inline float bf16_bits_to_f32(uint16_t u)
{
    uint32_t x = (uint32_t)u << 16;
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

static uint32_t gcd_u32(uint32_t a, uint32_t b)
{
    while (b != 0u) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1u;
}

void pixr_config_defaults(pixr_config_t *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = 3072u;
    cfg->ffn_dim = 14336u;
    cfg->num_heads = 24u;
    cfg->num_layers = 30u;
    cfg->latent_dim = 48u;
    cfg->text_dim = 4096u;
    cfg->text_tokens = 512u;
    cfg->time_dim = 256u;
    cfg->latent_h = 44u;
    cfg->latent_w = 80u;
    cfg->grid_h = 22u;
    cfg->grid_w = 40u;
    cfg->frame_tokens = 880u;
    cfg->head_dim = 128u;
    cfg->space_rope_dim = 2u * (128u / 6u);
    cfg->time_rope_dim = 128u - 2u * cfg->space_rope_dim;
    cfg->num_basis = 128u;
    cfg->shift = 5.0f;
    cfg->eps = 1e-6f;
    cfg->last_step = 0.1f;
    cfg->window_latents = 41u;
    cfg->block_frames = 3u;
    cfg->recent_frames = 9u;
    cfg->max_distance = 38u;
    cfg->num_steps[0] = 4u;
    cfg->num_steps[1] = 4u;
    cfg->fast_num_steps[0] = 4u;
    cfg->fast_num_steps[1] = 3u;
    cfg->fast_recent_frames = 4u;
    cfg->is_converted = 0;
    cfg->converted_bits = 0;
}

void pixr_engine_opts_defaults(pixr_engine_opts_t *opt)
{
    memset(opt, 0, sizeof(*opt));
    opt->weight_mode = PIXR_W_FP16;
    opt->kv_mode = PIXR_KV_FP16;
    opt->metal4_mode = PIXR_M4_AUTO;
    opt->gemm_variant = 0;
    opt->fa_variant = 0;
    opt->use_residency = 1;
    opt->profile_passes = 0;
}

static const char *find_json_key_in_range(const char *s, const char *end, const char *key)
{
    size_t klen = strlen(key);
    const char *p = s;
    int depth = 0;
    while (p < end) {
        if (*p == '"') {
            const char *ks = p + 1;
            p++;
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) p += 2;
                else p++;
            }
            if (p >= end) return NULL;
            size_t len = (size_t)(p - ks);
            p++;
            if (depth == 1 && len == klen && memcmp(ks, key, klen) == 0) {
                while (p < end && isspace((unsigned char)*p)) p++;
                if (p < end && *p == ':') {
                    p++;
                    while (p < end && isspace((unsigned char)*p)) p++;
                    return p;
                }
            }
        } else if (*p == '{') {
            depth++;
            p++;
        } else if (*p == '}') {
            depth--;
            p++;
        } else {
            p++;
        }
    }
    return NULL;
}

static const char *find_object_end(const char *obj_start, const char *end)
{
    if (!obj_start || obj_start >= end || *obj_start != '{') return NULL;
    int depth = 0;
    const char *p = obj_start;
    while (p < end) {
        if (*p == '"') {
            p++;
            while (p < end && *p != '"') {
                if (*p == '\\' && p + 1 < end) p += 2;
                else p++;
            }
            if (p < end) p++;
        } else if (*p == '{') {
            depth++;
            p++;
        } else if (*p == '}') {
            depth--;
            p++;
            if (depth == 0) return p;
        } else {
            p++;
        }
    }
    return NULL;
}

static int parse_json_u32(const char *s, const char *end, const char *key, uint32_t *out)
{
    const char *v = find_json_key_in_range(s, end, key);
    if (!v || (!isdigit((unsigned char)*v))) return 0;
    *out = (uint32_t)strtoul(v, NULL, 10);
    return 1;
}

static int parse_json_f32(const char *s, const char *end, const char *key, float *out)
{
    const char *v = find_json_key_in_range(s, end, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-' && *v != '.')) return 0;
    *out = strtof(v, NULL);
    return 1;
}

static int parse_json_u32_pair(const char *s, const char *end, const char *key, uint32_t out[2])
{
    const char *v = find_json_key_in_range(s, end, key);
    if (!v || *v != '[') return 0;
    v++;
    char *ep = NULL;
    out[0] = (uint32_t)strtoul(v, &ep, 10);
    if (!ep) return 0;
    while (ep < end && (*ep == ',' || isspace((unsigned char)*ep))) ep++;
    out[1] = (uint32_t)strtoul(ep, NULL, 10);
    return 1;
}

int pixr_read_config(const char *weights_dir, pixr_config_t *cfg)
{
    pixr_config_defaults(cfg);
    char path[1024];
    snprintf(path, sizeof(path), "%s/config.json", weights_dir);
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || sz > 4 * 1024 * 1024) {
        fclose(fp);
        return -1;
    }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(fp);
        return -1;
    }
    size_t got = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    buf[got] = '\0';
    const char *end = buf + got;

    const char *common = find_json_key_in_range(buf, end, "common");
    const char *common_end = find_object_end(common, end);
    if (common && common_end) {
        parse_json_f32(common, common_end, "shift", &cfg->shift);
        parse_json_u32(common, common_end, "window_latents", &cfg->window_latents);
        const char *tr = find_json_key_in_range(common, common_end, "transformer");
        const char *tr_end = find_object_end(tr, common_end);
        if (tr && tr_end) {
            parse_json_u32(tr, tr_end, "dim", &cfg->dim);
            parse_json_u32(tr, tr_end, "ffn_dim", &cfg->ffn_dim);
            parse_json_u32(tr, tr_end, "num_heads", &cfg->num_heads);
            parse_json_u32(tr, tr_end, "num_layers", &cfg->num_layers);
            parse_json_u32(tr, tr_end, "latent_dim", &cfg->latent_dim);
            parse_json_u32(tr, tr_end, "text_dim", &cfg->text_dim);
            parse_json_u32(tr, tr_end, "text_tokens", &cfg->text_tokens);
            parse_json_u32(tr, tr_end, "time_dim", &cfg->time_dim);
            parse_json_u32(tr, tr_end, "num_basis", &cfg->num_basis);
            parse_json_f32(tr, tr_end, "eps", &cfg->eps);
            parse_json_f32(tr, tr_end, "shift", &cfg->shift);
            uint32_t ls[2];
            if (parse_json_u32_pair(tr, tr_end, "latent_size", ls)) {
                cfg->latent_h = ls[0];
                cfg->latent_w = ls[1];
            }
        }
    }

    const char *streaming = find_json_key_in_range(buf, end, "streaming");
    const char *streaming_end = find_object_end(streaming, end);
    if (streaming && streaming_end) {
        parse_json_f32(streaming, streaming_end, "last_step", &cfg->last_step);
        parse_json_u32(streaming, streaming_end, "block_frames", &cfg->block_frames);
        parse_json_u32(streaming, streaming_end, "recent_frames", &cfg->recent_frames);
        parse_json_u32(streaming, streaming_end, "max_distance", &cfg->max_distance);
        parse_json_u32_pair(streaming, streaming_end, "num_steps", cfg->num_steps);
        const char *fast = find_json_key_in_range(streaming, streaming_end, "fast");
        const char *fast_end = find_object_end(fast, streaming_end);
        if (fast && fast_end) {
            parse_json_u32_pair(fast, fast_end, "num_steps", cfg->fast_num_steps);
            parse_json_u32(fast, fast_end, "recent_frames", &cfg->fast_recent_frames);
        }
    }

    const char *conv = find_json_key_in_range(buf, end, "conversion");
    const char *conv_end = find_object_end(conv, end);
    if (conv && conv_end) {
        cfg->is_converted = 1;
        uint32_t bits = 0;
        if (parse_json_u32(conv, conv_end, "bits", &bits)) {
            cfg->converted_bits = (int)bits;
        }
    }

    free(buf);
    cfg->grid_h = cfg->latent_h / 2u;
    cfg->grid_w = cfg->latent_w / 2u;
    cfg->frame_tokens = cfg->grid_h * cfg->grid_w;
    cfg->head_dim = cfg->dim / cfg->num_heads;
    cfg->space_rope_dim = 2u * (cfg->head_dim / 6u);
    cfg->time_rope_dim = cfg->head_dim - 2u * cfg->space_rope_dim;
    return 0;
}

uint32_t pixr_interval_times(uint32_t num_steps, float shift, float last_step, float *out_times)
{
    double denom = (double)(num_steps - 1u) + (double)last_step;
    for (uint32_t i = 0; i <= num_steps; i++) {
        float raw = (i < num_steps) ? (float)(1.0 - (double)i / denom) : 0.0f;
        out_times[i] = (shift * raw) / (1.0f + (shift - 1.0f) * raw);
    }
    return num_steps + 1u;
}

float pixr_model_time(float value)
{
    return (float)((double)value * 1000.0);
}

float pixr_structure_relaxation(float strength)
{
    if (strength <= 0.0f) return 0.0f;
    float r = 1.0f - strength;
    if (r < 0.0f) r = 0.0f;
    if (r > 0.85f) r = 0.85f;
    return r;
}

void pixr_sinusoidal_embedding(uint32_t dim, float position, float *out)
{
    uint32_t half = dim / 2u;
    double pos = (double)position;
    for (uint32_t i = 0; i < half; i++) {
        double freq = pow(10000.0, -(double)i / (double)half);
        double ang = pos * freq;
        out[i] = (float)cos(ang);
        out[half + i] = (float)sin(ang);
    }
}

static double pixr_progress(double time_val, double shift)
{
    double sigma = time_val / 1000.0;
    double p = 1.0 - sigma / (shift - (shift - 1.0) * sigma);
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    return p;
}

static double pixr_segment_mass(double left, double right, double slope, double at_left, double shift)
{
    double k = shift - 1.0;
    double length = right - left;
    if (length <= 0.0) return 0.0;
    double z = 1.0 + k * (1.0 - left);
    double mass = shift * length / (z * (z - k * length));
    double beta = k * length / z;
    double mean;
    if (fabs(beta) < 1e-3) {
        mean = 0.5 + beta / 6.0 + (beta * beta) / 12.0 + (beta * beta * beta) / 20.0;
    } else {
        mean = (beta + (1.0 - beta) * log1p(-beta)) / (beta * beta);
    }
    return mass * (at_left + slope * length * mean);
}

void pixr_interval_coefficients(float start, float end, uint32_t num_basis, float shift, float *out)
{
    double s = (double)shift;
    double k = s - 1.0;
    double a = pixr_progress((double)start, s);
    double b = pixr_progress((double)end, s);
    double gap = 1.0 / (double)(num_basis - 1u);
    double total = s * (b - a) / ((1.0 + k * (1.0 - a)) * (1.0 + k * (1.0 - b)));
    int is_point = ((b - a) < 1e-6);
    float af = (float)a;
    for (uint32_t i = 0; i < num_basis; i++) {
        double center = (double)i * gap;
        if (is_point) {
            float nearest = fabsf(af - (float)center);
            float v = 1.0f - nearest * (float)(num_basis - 1u);
            out[i] = v > 0.0f ? v : 0.0f;
        } else {
            double l1 = fmax(a, center - gap);
            double r1 = fmin(b, center);
            double rising = pixr_segment_mass(l1, r1, 1.0 / gap, 1.0 + (l1 - center) / gap, s);
            double l2 = fmax(a, center);
            double r2 = fmin(b, center + gap);
            double falling = pixr_segment_mass(l2, r2, -1.0 / gap, 1.0 - (l2 - center) / gap, s);
            out[i] = (float)((rising + falling) / (total == 0.0 ? 1.0 : total));
        }
    }
}

static int cmp_pair(const void *pa, const void *pb)
{
    const float *a = (const float *)pa;
    const float *b = (const float *)pb;
    if (a[0] < b[0]) return -1;
    if (a[0] > b[0]) return 1;
    if (a[1] < b[1]) return -1;
    if (a[1] > b[1]) return 1;
    return 0;
}

uint32_t pixr_head_intervals(const pixr_config_t *cfg, float out_pairs[][2], uint32_t max_pairs)
{
    float raw[32][2];
    uint32_t nr = 0;
    uint32_t counts[4] = {
        cfg->num_steps[0], cfg->num_steps[1],
        cfg->fast_num_steps[0], cfg->fast_num_steps[1]
    };
    for (uint32_t ci = 0; ci < 4u; ci++) {
        float ts[PIXR_MAX_STEPS + 1u];
        uint32_t n = pixr_interval_times(counts[ci], cfg->shift, cfg->last_step, ts);
        for (uint32_t i = 0; i + 1u < n; i++) {
            float a = pixr_model_time(ts[i]);
            float b = pixr_model_time(ts[i + 1u]);
            int dup = 0;
            for (uint32_t j = 0; j < nr; j++) {
                if (raw[j][0] == a && raw[j][1] == b) { dup = 1; break; }
            }
            if (!dup && nr < 32u) {
                raw[nr][0] = a;
                raw[nr][1] = b;
                nr++;
            }
        }
    }
    qsort(raw, nr, sizeof(raw[0]), cmp_pair);
    uint32_t out_n = 0;
    if (out_n < max_pairs) {
        out_pairs[out_n][0] = 0.0f;
        out_pairs[out_n][1] = 0.0f;
        out_n++;
    }
    for (uint32_t i = 0; i < nr && out_n < max_pairs; i++) {
        out_pairs[out_n][0] = raw[i][0];
        out_pairs[out_n][1] = raw[i][1];
        out_n++;
    }
    return out_n;
}

void pixr_contract_interval_head(const uint16_t *basis_w_bf16, const uint16_t *basis_b_bf16,
                                 uint32_t dim, uint32_t out_dim, uint32_t num_basis, float shift,
                                 const float pairs[][2], uint32_t n_pairs,
                                 float *out_map_w, float *out_map_b)
{
    float *coeffs = malloc((size_t)num_basis * sizeof(float));
    for (uint32_t pi = 0; pi < n_pairs; pi++) {
        pixr_interval_coefficients(pairs[pi][0], pairs[pi][1], num_basis, shift, coeffs);
        float *mw = out_map_w + (size_t)pi * dim * out_dim;
        float *mb = out_map_b + (size_t)pi * out_dim;
        memset(mw, 0, (size_t)dim * out_dim * sizeof(float));
        memset(mb, 0, (size_t)out_dim * sizeof(float));
        for (uint32_t b = 0; b < num_basis; b++) {
            float c = coeffs[b];
            if (c == 0.0f) continue;
            const uint16_t *wb = basis_w_bf16 + (size_t)b * out_dim * dim;
            const uint16_t *bb = basis_b_bf16 + (size_t)b * out_dim;
            for (uint32_t o = 0; o < out_dim; o++) {
                mb[o] += c * bf16_bits_to_f32(bb[o]);
                const uint16_t *row = wb + (size_t)o * dim;
                for (uint32_t k = 0; k < dim; k++) {
                    mw[(size_t)k * out_dim + o] += c * bf16_bits_to_f32(row[k]);
                }
            }
        }
    }
    free(coeffs);
}

void pixr_rotary_frames(uint32_t head_dim, uint32_t grid_h, uint32_t grid_w,
                        const uint32_t *positions, uint32_t n_pos,
                        float *out_cos, float *out_sin)
{
    uint32_t space_dim = 2u * (head_dim / 6u);
    uint32_t time_dim = head_dim - 2u * space_dim;
    uint32_t t_half = time_dim / 2u;
    uint32_t s_half = space_dim / 2u;
    uint32_t total_half = head_dim / 2u;

    double t_step[64], s_step[64];
    for (uint32_t i = 0; i < t_half; i++) {
        t_step[i] = 1.0 / pow(10000.0, (double)(2u * i) / (double)time_dim);
    }
    for (uint32_t i = 0; i < s_half; i++) {
        s_step[i] = 1.0 / pow(10000.0, (double)(2u * i) / (double)space_dim);
    }

    size_t tok = 0;
    for (uint32_t p = 0; p < n_pos; p++) {
        double pos = (double)positions[p];
        float tc[64], ts[64];
        for (uint32_t i = 0; i < t_half; i++) {
            double ang = pos * t_step[i];
            tc[i] = (float)cos(ang);
            ts[i] = (float)sin(ang);
        }
        for (uint32_t y = 0; y < grid_h; y++) {
            float yc[64], ys[64];
            for (uint32_t i = 0; i < s_half; i++) {
                double ang = (double)y * s_step[i];
                yc[i] = (float)cos(ang);
                ys[i] = (float)sin(ang);
            }
            for (uint32_t x = 0; x < grid_w; x++) {
                float *cp = out_cos + tok * total_half;
                float *sp = out_sin + tok * total_half;
                memcpy(cp, tc, t_half * sizeof(float));
                memcpy(sp, ts, t_half * sizeof(float));
                memcpy(cp + t_half, yc, s_half * sizeof(float));
                memcpy(sp + t_half, ys, s_half * sizeof(float));
                for (uint32_t i = 0; i < s_half; i++) {
                    double ang = (double)x * s_step[i];
                    cp[t_half + s_half + i] = (float)cos(ang);
                    sp[t_half + s_half + i] = (float)sin(ang);
                }
                tok++;
            }
        }
    }
}

void pixr_rotary_time_turn(uint32_t head_dim, uint32_t offset, float *out_cos, float *out_sin)
{
    uint32_t space_dim = 2u * (head_dim / 6u);
    uint32_t time_dim = head_dim - 2u * space_dim;
    uint32_t t_half = time_dim / 2u;
    for (uint32_t i = 0; i < t_half; i++) {
        double step = 1.0 / pow(10000.0, (double)(2u * i) / (double)time_dim);
        double ang = (double)offset * step;
        out_cos[i] = (float)cos(ang);
        out_sin[i] = (float)sin(ang);
    }
}

void pixr_mem_plan_init(pixr_mem_plan_t *p, uint32_t frame_tokens, uint32_t block_frames,
                        uint32_t recent_frames, int has_max_distance, uint32_t max_distance,
                        int32_t total_latent_frames)
{
    memset(p, 0, sizeof(*p));
    p->frame_tokens = frame_tokens;
    p->block_frames = block_frames;
    p->recent_frames = recent_frames;
    p->slot_frames = gcd_u32(block_frames, recent_frames);
    p->ring_frames = recent_frames + block_frames;
    p->has_max_distance = has_max_distance;
    p->max_distance = max_distance;
    uint32_t slots = p->ring_frames;
    if (total_latent_frames > 0) {
        uint32_t later = ((uint32_t)total_latent_frames > block_frames)
            ? ((uint32_t)total_latent_frames - block_frames) : 0u;
        uint32_t needed = ((later + p->slot_frames - 1u) / p->slot_frames) * p->slot_frames;
        if (needed < slots) slots = needed;
    }
    p->allocated_slots = slots;
    p->total_kv_frames = 1u + 2u * block_frames + 2u * slots;
    p->total_kv_tokens = p->total_kv_frames * frame_tokens;
    p->offset = 0u;
}

typedef struct {
    uint32_t a;
    uint32_t b;
} span_ab_t;

static int cmp_span(const void *p1, const void *p2)
{
    const span_ab_t *x = (const span_ab_t *)p1;
    const span_ab_t *y = (const span_ab_t *)p2;
    if (x->a < y->a) return -1;
    if (x->a > y->a) return 1;
    if (x->b < y->b) return -1;
    if (x->b > y->b) return 1;
    return 0;
}

static uint32_t add_places(const pixr_mem_plan_t *p, uint32_t start, uint32_t end,
                           uint32_t video, span_ab_t *out, uint32_t n_out, uint32_t cap)
{
    uint32_t n = p->slot_frames;
    for (uint32_t frame = start; frame < end; frame += n) {
        uint32_t kept = (frame < p->block_frames)
            ? frame
            : (p->block_frames + (frame - p->block_frames) % p->ring_frames);
        uint32_t at = 1u + 2u * kept + n * video;
        uint32_t len = (end - frame < n) ? (end - frame) : n;
        if (n_out < cap) {
            out[n_out].a = at;
            out[n_out].b = at + len;
            n_out++;
        }
    }
    return n_out;
}

static void open_plan(pixr_mem_plan_t *p, const span_ab_t *writes, uint32_t nw,
                      span_ab_t *reads, uint32_t nr)
{
    uint32_t s = p->frame_tokens;
    p->n_writes = nw < PIXR_MAX_WRITES ? nw : PIXR_MAX_WRITES;
    uint32_t src_off = 0u;
    for (uint32_t i = 0; i < p->n_writes; i++) {
        uint32_t cnt = (writes[i].b - writes[i].a) * s;
        p->writes[i].dst_start = writes[i].a * s;
        p->writes[i].src_start = src_off;
        p->writes[i].count = cnt;
        src_off += cnt;
    }
    qsort(reads, nr, sizeof(span_ab_t), cmp_span);
    p->n_reads = 0u;
    for (uint32_t i = 0; i < nr; i++) {
        if (p->n_reads > 0u && p->reads[p->n_reads - 1u].start + p->reads[p->n_reads - 1u].count == reads[i].a * s) {
            p->reads[p->n_reads - 1u].count += (reads[i].b - reads[i].a) * s;
        } else if (p->n_reads < PIXR_MAX_RANGES) {
            p->reads[p->n_reads].start = reads[i].a * s;
            p->reads[p->n_reads].count = (reads[i].b - reads[i].a) * s;
            p->n_reads++;
        }
    }
}

void pixr_mem_plan_reference(pixr_mem_plan_t *p)
{
    span_ab_t w[1] = {{0u, 1u}};
    span_ab_t r[1] = {{0u, 1u}};
    open_plan(p, w, 1u, r, 1u);
}

int pixr_mem_plan_structure(pixr_mem_plan_t *p, uint32_t block, uint32_t frames, uint32_t *out_new_offset)
{
    int need_follow = 0;
    uint32_t new_off = 0u;
    if (p->has_max_distance && block * p->block_frames > p->max_distance) {
        new_off = block * p->block_frames - p->max_distance;
    }
    if (new_off != p->offset) {
        p->offset = new_off;
        need_follow = 1;
    }
    if (out_new_offset) *out_new_offset = p->offset;
    uint32_t first = block * p->block_frames;
    span_ab_t w[8], r[16];
    uint32_t nw = add_places(p, first, first + frames, 0u, w, 0u, 8u);
    uint32_t nr = 0u;
    r[nr++] = (span_ab_t){0u, 1u};
    for (uint32_t i = 0; i < nw; i++) r[nr++] = w[i];
    open_plan(p, w, nw, r, nr);
    return need_follow;
}

void pixr_mem_plan_video(pixr_mem_plan_t *p, uint32_t block, uint32_t frames)
{
    uint32_t n = p->block_frames;
    uint32_t first = block * n;
    span_ab_t w[8], r[64];
    uint32_t nw = add_places(p, first, first + frames, 1u, w, 0u, 8u);
    uint32_t nr = 0u;
    r[nr++] = (span_ab_t){0u, 1u};
    nr = add_places(p, first, first + frames, 0u, r, nr, 64u);
    for (uint32_t i = 0; i < nw && nr < 64u; i++) r[nr++] = w[i];
    uint32_t s0 = 0u, e0 = first < n ? first : n;
    if (e0 > s0) {
        nr = add_places(p, s0, e0, 0u, r, nr, 64u);
        nr = add_places(p, s0, e0, 1u, r, nr, 64u);
    }
    uint32_t s1 = (first > p->recent_frames && first - p->recent_frames > n) ? (first - p->recent_frames) : n;
    if (first > s1) {
        nr = add_places(p, s1, first, 0u, r, nr, 64u);
        nr = add_places(p, s1, first, 1u, r, nr, 64u);
    }
    open_plan(p, w, nw, r, nr);
}

static uint64_t splitmix64_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void pixr_randn_fill(uint64_t *rng_state, float *out, size_t n)
{
    size_t i = 0;
    while (i < n) {
        double u1 = ((double)(splitmix64_next(rng_state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(splitmix64_next(rng_state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1));
        double th = 6.2831853071795864769 * u2;
        out[i++] = (float)(r * cos(th));
        if (i < n) out[i++] = (float)(r * sin(th));
    }
}

static uint16_t rd_u16le(const uint8_t *p)
{
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_u32le(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rd_u64le(const uint8_t *p)
{
    return (uint64_t)rd_u32le(p) | ((uint64_t)rd_u32le(p + 4) << 32);
}

static int parse_npy_buffer(const uint8_t *buf, size_t len, pixr_array_t *out)
{
    memset(out, 0, sizeof(*out));
    if (len < 10 || memcmp(buf, "\x93NUMPY", 6) != 0) return -1;
    uint8_t maj = buf[6];
    size_t hlen, hoff;
    if (maj == 1) {
        hlen = rd_u16le(buf + 8);
        hoff = 10;
    } else if (maj == 2 || maj == 3) {
        if (len < 12) return -1;
        hlen = rd_u32le(buf + 8);
        hoff = 12;
    } else {
        return -1;
    }
    if (hoff + hlen > len) return -1;
    char *hdr = malloc(hlen + 1);
    if (!hdr) return -1;
    memcpy(hdr, buf + hoff, hlen);
    hdr[hlen] = '\0';

    const char *dp = strstr(hdr, "'descr'");
    if (!dp) dp = strstr(hdr, "\"descr\"");
    if (dp) {
        const char *q = strchr(dp + 7, '\'');
        if (!q) q = strchr(dp + 7, '"');
        if (q) {
            q++;
            size_t k = 0;
            while (q[k] && q[k] != '\'' && q[k] != '"' && k + 1 < sizeof(out->dtype)) {
                out->dtype[k] = q[k];
                k++;
            }
            out->dtype[k] = '\0';
        }
    }
    const char *sp = strstr(hdr, "'shape'");
    if (!sp) sp = strstr(hdr, "\"shape\"");
    if (sp) {
        const char *lp = strchr(sp, '(');
        if (lp) {
            lp++;
            while (*lp && *lp != ')') {
                while (*lp == ' ' || *lp == ',') lp++;
                if (*lp == ')' || !*lp) break;
                char *ep = NULL;
                uint64_t d = strtoull(lp, &ep, 10);
                if (ep == lp) break;
                if (out->ndim < 8u) out->shape[out->ndim++] = d;
                lp = ep;
            }
        }
    }
    free(hdr);

    size_t data_bytes = len - (hoff + hlen);
    out->data = malloc(data_bytes ? data_bytes : 1);
    if (!out->data) return -1;
    if (data_bytes) memcpy(out->data, buf + hoff + hlen, data_bytes);
    out->nbytes = data_bytes;
    return 0;
}

int pixr_npz_load(const char *npz_path, const char *member_name, pixr_array_t *out)
{
    FILE *fp = fopen(npz_path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    if (fsz < 22) { fclose(fp); return -1; }

    size_t search = (size_t)(fsz < 65557 ? fsz : 65557);
    uint8_t *tail = malloc(search);
    if (!tail) { fclose(fp); return -1; }
    fseek(fp, fsz - (long)search, SEEK_SET);
    if (fread(tail, 1, search, fp) != search) { free(tail); fclose(fp); return -1; }

    long eocd_rel = -1;
    for (long i = (long)search - 22; i >= 0; i--) {
        if (rd_u32le(tail + i) == 0x06054b50u) {
            eocd_rel = i;
            break;
        }
    }
    if (eocd_rel < 0) { free(tail); fclose(fp); return -1; }
    uint64_t cd_size = rd_u32le(tail + eocd_rel + 12);
    uint64_t cd_off = rd_u32le(tail + eocd_rel + 16);
    uint64_t n_entries = rd_u16le(tail + eocd_rel + 10);
    if (cd_off == 0xFFFFFFFFu || cd_size == 0xFFFFFFFFu || n_entries == 0xFFFFu) {
        if (eocd_rel >= 20 && rd_u32le(tail + eocd_rel - 20) == 0x07064b50u) {
            uint64_t z64_off = rd_u64le(tail + eocd_rel - 12);
            uint8_t z64[56];
            fseek(fp, (long)z64_off, SEEK_SET);
            if (fread(z64, 1, 56, fp) == 56 && rd_u32le(z64) == 0x06064b50u) {
                n_entries = rd_u64le(z64 + 32);
                cd_size = rd_u64le(z64 + 40);
                cd_off = rd_u64le(z64 + 48);
            }
        }
    }
    free(tail);

    uint8_t *cd = malloc((size_t)cd_size);
    if (!cd) { fclose(fp); return -1; }
    fseek(fp, (long)cd_off, SEEK_SET);
    if (fread(cd, 1, (size_t)cd_size, fp) != (size_t)cd_size) { free(cd); fclose(fp); return -1; }

    char want[256];
    snprintf(want, sizeof(want), "%s.npy", member_name);
    size_t want_len = strlen(want);

    uint64_t pos = 0;
    int rc = -1;
    for (uint64_t ei = 0; ei < n_entries && pos + 46 <= cd_size; ei++) {
        if (rd_u32le(cd + pos) != 0x02014b50u) break;
        uint16_t method = rd_u16le(cd + pos + 10);
        uint64_t comp_sz = rd_u32le(cd + pos + 20);
        uint64_t uncomp_sz = rd_u32le(cd + pos + 24);
        uint16_t fn_len = rd_u16le(cd + pos + 28);
        uint16_t ex_len = rd_u16le(cd + pos + 30);
        uint16_t cm_len = rd_u16le(cd + pos + 32);
        uint64_t loc_off = rd_u32le(cd + pos + 42);
        const char *fn = (const char *)(cd + pos + 46);
        const uint8_t *ex = cd + pos + 46 + fn_len;

        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu || loc_off == 0xFFFFFFFFu) {
            size_t ep = 0;
            while (ep + 4 <= ex_len) {
                uint16_t eid = rd_u16le(ex + ep);
                uint16_t esz = rd_u16le(ex + ep + 2);
                ep += 4;
                if (eid == 0x0001u) {
                    size_t q = ep;
                    if (uncomp_sz == 0xFFFFFFFFu && q + 8 <= ep + esz) { uncomp_sz = rd_u64le(ex + q); q += 8; }
                    if (comp_sz == 0xFFFFFFFFu && q + 8 <= ep + esz) { comp_sz = rd_u64le(ex + q); q += 8; }
                    if (loc_off == 0xFFFFFFFFu && q + 8 <= ep + esz) { loc_off = rd_u64le(ex + q); q += 8; }
                }
                ep += esz;
            }
        }

        if ((fn_len == want_len && memcmp(fn, want, want_len) == 0) ||
            (fn_len == strlen(member_name) && memcmp(fn, member_name, fn_len) == 0)) {
            uint8_t lh[30];
            fseek(fp, (long)loc_off, SEEK_SET);
            if (fread(lh, 1, 30, fp) == 30 && rd_u32le(lh) == 0x04034b50u) {
                uint16_t lfn = rd_u16le(lh + 26);
                uint16_t lex = rd_u16le(lh + 28);
                fseek(fp, (long)(loc_off + 30 + lfn + lex), SEEK_SET);
                uint8_t *raw = malloc((size_t)comp_sz);
                if (raw && fread(raw, 1, (size_t)comp_sz, fp) == (size_t)comp_sz) {
                    if (method == 0u) {
                        rc = parse_npy_buffer(raw, (size_t)uncomp_sz, out);
                    }
#ifdef PIXR_HAVE_ZLIB
                    else if (method == 8u) {
                        uint8_t *unc = malloc((size_t)uncomp_sz);
                        if (unc) {
                            z_stream zs;
                            memset(&zs, 0, sizeof(zs));
                            zs.next_in = raw;
                            zs.avail_in = (uInt)comp_sz;
                            zs.next_out = unc;
                            zs.avail_out = (uInt)uncomp_sz;
                            if (inflateInit2(&zs, -MAX_WBITS) == Z_OK) {
                                int zrc = inflate(&zs, Z_FINISH);
                                inflateEnd(&zs);
                                if (zrc == Z_STREAM_END) {
                                    rc = parse_npy_buffer(unc, (size_t)uncomp_sz, out);
                                }
                            }
                            free(unc);
                        }
                    }
#endif
                }
                free(raw);
            }
            break;
        }
        pos += 46 + fn_len + ex_len + cm_len;
    }
    free(cd);
    fclose(fp);
    return rc;
}

void pixr_array_free(pixr_array_t *arr)
{
    free(arr->data);
    memset(arr, 0, sizeof(*arr));
}

double pixr_psnr_f32(const float *got, const float *want, size_t n)
{
    double mse = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = got[i] < -1.0f ? -1.0 : (got[i] > 1.0f ? 1.0 : (double)got[i]);
        double b = want[i] < -1.0f ? -1.0 : (want[i] > 1.0f ? 1.0 : (double)want[i]);
        double d = a - b;
        mse += d * d;
    }
    mse /= (double)(n ? n : 1);
    if (mse < 1e-12) mse = 1e-12;
    return 10.0 * log10(4.0 / mse);
}

double pixr_psnr_u8(const uint8_t *got, const uint8_t *want, size_t n)
{
    double mse = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - (double)want[i];
        mse += d * d;
    }
    mse /= (double)(n ? n : 1);
    if (mse == 0.0) return 99.0;
    return 10.0 * log10((255.0 * 255.0) / mse);
}

double pixr_cosine_f32(const float *got, const float *want, size_t n)
{
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double a = (double)got[i], b = (double)want[i];
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    double denom = sqrt(aa * bb);
    return denom > 0.0 ? ab / denom : 0.0;
}

float pixr_max_abs_f32(const float *got, const float *want, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(got[i] - want[i]);
        if (d > m) m = d;
    }
    return m;
}

void pixr_cpu_adaln(const float *x, const float *shift, const float *scale,
                    uint32_t rows, uint32_t dim, uint32_t frame_tokens, float eps, float *out)
{
    for (uint32_t r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float *orow = out + (size_t)r * dim;
        double s1 = 0.0, s2 = 0.0;
        for (uint32_t c = 0; c < dim; c++) {
            s1 += xr[c];
            s2 += (double)xr[c] * (double)xr[c];
        }
        double mean = s1 / (double)dim;
        double var = s2 / (double)dim - mean * mean;
        if (var < 0.0) var = 0.0;
        double inv = 1.0 / sqrt(var + (double)eps);
        uint32_t f = r / frame_tokens;
        const float *sh = shift + (size_t)f * dim;
        const float *sc = scale + (size_t)f * dim;
        for (uint32_t c = 0; c < dim; c++) {
            orow[c] = (float)(((double)xr[c] - mean) * inv * (1.0 + (double)sc[c]) + (double)sh[c]);
        }
    }
}

void pixr_cpu_rms_rope_heads(const float *x, const float *weight, const float *cos_tab,
                             const float *sin_tab, uint32_t rows, uint32_t dim,
                             uint32_t heads, float eps, float *out)
{
    uint32_t hd = dim / heads;
    uint32_t half = hd / 2u;
    for (uint32_t r = 0; r < rows; r++) {
        const float *xr = x + (size_t)r * dim;
        double s2 = 0.0;
        for (uint32_t c = 0; c < dim; c++) s2 += (double)xr[c] * (double)xr[c];
        double inv = 1.0 / sqrt(s2 / (double)dim + (double)eps);
        for (uint32_t h = 0; h < heads; h++) {
            float *dst = out + ((size_t)h * rows + r) * hd;
            for (uint32_t k = 0; k < half; k++) {
                double a = (double)xr[h * hd + 2u * k] * inv * (double)weight[h * hd + 2u * k];
                double b = (double)xr[h * hd + 2u * k + 1u] * inv * (double)weight[h * hd + 2u * k + 1u];
                if (cos_tab && sin_tab) {
                    double cv = cos_tab[(size_t)r * half + k];
                    double sv = sin_tab[(size_t)r * half + k];
                    dst[2u * k] = (float)(a * cv - b * sv);
                    dst[2u * k + 1u] = (float)(a * sv + b * cv);
                } else {
                    dst[2u * k] = (float)a;
                    dst[2u * k + 1u] = (float)b;
                }
            }
        }
    }
}

void pixr_cpu_quantize_kv_row(const float *x, uint32_t head_dim, uint32_t paired_channels,
                              int8_t *out_q, float *out_scale)
{
    float peak = 0.0f;
    for (uint32_t c = 0; c < head_dim; c++) {
        float a = fabsf(x[c]);
        if (a > peak) peak = a;
    }
    for (uint32_t c = 0; c + 1u < paired_channels; c += 2u) {
        float n = sqrtf(x[c] * x[c] + x[c + 1u] * x[c + 1u]);
        if (n > peak) peak = n;
    }
    float sc = peak / 127.0f;
    if (sc < 1e-6f) sc = 1e-6f;
    *out_scale = sc;
    float inv = 1.0f / sc;
    for (uint32_t c = 0; c < head_dim; c++) {
        int q = (int)lrintf(x[c] * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        out_q[c] = (int8_t)q;
    }
}

void pixr_cpu_attention(const float *Q, const float *K, const float *V,
                        const pixr_range_t *ranges, uint32_t n_ranges,
                        uint32_t S, uint32_t KT, uint32_t H, uint32_t D, float *out)
{
    double scale = 1.0 / sqrt((double)D);
    uint32_t total_k = 0;
    for (uint32_t r = 0; r < n_ranges; r++) total_k += ranges[r].count;
    double *scores = malloc((size_t)total_k * sizeof(double));
    for (uint32_t h = 0; h < H; h++) {
        for (uint32_t q = 0; q < S; q++) {
            const float *qp = Q + ((size_t)h * S + q) * D;
            double m = -1e30;
            uint32_t idx = 0;
            for (uint32_t r = 0; r < n_ranges; r++) {
                for (uint32_t k = 0; k < ranges[r].count; k++) {
                    const float *kp = K + ((size_t)h * KT + ranges[r].start + k) * D;
                    double dot = 0.0;
                    for (uint32_t d = 0; d < D; d++) dot += (double)qp[d] * (double)kp[d];
                    double s = dot * scale;
                    scores[idx++] = s;
                    if (s > m) m = s;
                }
            }
            double sum = 0.0;
            for (uint32_t i = 0; i < total_k; i++) {
                scores[i] = exp(scores[i] - m);
                sum += scores[i];
            }
            float *op = out + ((size_t)q * H + h) * D;
            for (uint32_t d = 0; d < D; d++) op[d] = 0.0f;
            idx = 0;
            for (uint32_t r = 0; r < n_ranges; r++) {
                for (uint32_t k = 0; k < ranges[r].count; k++) {
                    double p = scores[idx++] / sum;
                    const float *vp = V + ((size_t)h * KT + ranges[r].start + k) * D;
                    for (uint32_t d = 0; d < D; d++) op[d] += (float)(p * (double)vp[d]);
                }
            }
        }
    }
    free(scores);
}
