#define _POSIX_C_SOURCE 200809L
#include "tinyasr.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double cpu_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float cpu_softplus(float x)
{
    return (x > 0.0f ? x : 0.0f) + logf(1.0f + expf(-fabsf(x)));
}

static inline float cpu_swoosh_l(float v) { return cpu_softplus(v - 4.0f) - 0.08f * v - 0.035f; }
static inline float cpu_swoosh_r(float v) { return cpu_softplus(v - 1.0f) - 0.08f * v - 0.3132617f; }
static inline float cpu_swash(float v) { return 0.25f * cpu_softplus(4.0f * v - 1.0f) - 0.08f * v - 0.07831542f; }
static inline float cpu_silu(float v) { return v / (1.0f + expf(-v)); }
static inline float cpu_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

typedef struct {
    float *w;
    float *b;
    uint32_t N;
    uint32_t K;
} cpu_lin_t;

static int cpu_load_lin(const tasr_tzf_t *tzf, const char *prefix, int has_bias,
                        uint32_t exp_n, uint32_t exp_k, cpu_lin_t *out)
{
    memset(out, 0, sizeof(*out));
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    const tasr_tensor_meta_t *tw = tasr_tzf_find(tzf, wn);
    if (!tw || tw->ndim < 1u) return -1;
    uint32_t rows = tw->dims[0];
    size_t nelem = 1u;
    for (uint8_t d = 0; d < tw->ndim; d++) nelem *= tw->dims[d];
    uint32_t cols = (uint32_t)(nelem / rows);
    if ((exp_n != 0u && rows != exp_n) || (exp_k != 0u && cols != exp_k)) return -1;
    out->N = rows;
    out->K = cols;
    out->w = malloc((size_t)rows * cols * sizeof(float));
    if (!out->w || tasr_tzf_read_f32(tzf, wn, out->w, (size_t)rows * cols) != 0) {
        free(out->w); out->w = NULL; return -1;
    }
    if (has_bias) {
        snprintf(bn, sizeof(bn), "%s.bias", prefix);
        out->b = malloc(rows * sizeof(float));
        if (!out->b || tasr_tzf_read_f32(tzf, bn, out->b, rows) != 0) {
            free(out->w); free(out->b); memset(out, 0, sizeof(*out)); return -1;
        }
    }
    return 0;
}

static int cpu_load_conv_ohwi(const tasr_tzf_t *tzf, const char *prefix,
                              uint32_t cout, uint32_t cin, cpu_lin_t *out)
{
    memset(out, 0, sizeof(*out));
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.bias", prefix);
    uint32_t kk = 9u * cin;
    float *raw = malloc((size_t)cout * kk * sizeof(float));
    if (!raw || tasr_tzf_read_f32(tzf, wn, raw, (size_t)cout * kk) != 0) { free(raw); return -1; }
    out->N = cout;
    out->K = kk;
    out->w = malloc((size_t)cout * kk * sizeof(float));
    out->b = malloc(cout * sizeof(float));
    if (!out->w || !out->b || tasr_tzf_read_f32(tzf, bn, out->b, cout) != 0) {
        free(raw); free(out->w); free(out->b); memset(out, 0, sizeof(*out)); return -1;
    }
    for (uint32_t j = 0; j < cout; j++) {
        for (uint32_t p = 0; p < kk; p++) {
            uint32_t src_p = (p % cin) * 9u + (p / cin);
            out->w[(size_t)j * kk + p] = raw[(size_t)j * kk + src_p];
        }
    }
    free(raw);
    return 0;
}

static void cpu_free_lin(cpu_lin_t *l)
{
    free(l->w);
    free(l->b);
    memset(l, 0, sizeof(*l));
}

static void cpu_gemm_nt(const float *A, uint32_t M, const float *W, uint32_t N, uint32_t K,
                        const float *bias, float *C)
{
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)N, (int)K,
                1.0f, A, (int)K, W, (int)K, 0.0f, C, (int)N);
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

static void cpu_lin_apply(const cpu_lin_t *l, const float *A, uint32_t M, float *C)
{
    cpu_gemm_nt(A, M, l->w, l->N, l->K, l->b, C);
}

static void transpose_2d(const float *src, uint32_t rows, uint32_t cols, float *dst)
{
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
        }
    }
}

static void softmax_vec(float *v, uint32_t n)
{
    float m = v[0];
    for (uint32_t i = 1u; i < n; i++) if (v[i] > m) m = v[i];
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) { v[i] = expf(v[i] - m); s += v[i]; }
    float inv = (float)(1.0 / s);
    for (uint32_t i = 0; i < n; i++) v[i] *= inv;
}

typedef struct {
    cpu_lin_t in_proj;
    cpu_lin_t pos;
    cpu_lin_t ff1_in, ff1_out;
    cpu_lin_t ff2_in, ff2_out;
    cpu_lin_t ff3_in, ff3_out;
    cpu_lin_t nl_in, nl_out;
    cpu_lin_t sa1_in, sa1_out;
    cpu_lin_t sa2_in, sa2_out;
    cpu_lin_t c1_in, c1_out;
    float *c1_cw, *c1_cb, *c1_kw, *c1_kb, *c1_sc;
    cpu_lin_t c2_in, c2_out;
    float *c2_cw, *c2_cb, *c2_kw, *c2_kb, *c2_sc;
    float *bn_bias;
    float bn_scale;
    float *bypass;
    float *bypass_mid;
    uint32_t dim, heads, qd, pd, vd, hid, kernel;
} cpu_zipf_layer_t;

typedef struct {
    cpu_zipf_layer_t *layers;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ds;
    float *down_w;
    float *combine;
} cpu_zipf_stack_t;

typedef struct {
    cpu_lin_t ff1_in, ff1_out;
    float in_norm_scale, in_norm_eps2;
    cpu_lin_t qkp_in;
    float *rel_w;
    cpu_lin_t vg_in;
    float *attn_wm;
    cpu_lin_t attn_out;
    int has_conv;
    cpu_lin_t conv_in, conv_out;
    float *conv_dw, *conv_wm;
    cpu_lin_t ff2_in, ff2_out;
    float sn_scale, sn_offset, sn_bf, sn_bsum;
    uint32_t dim, heads, qd, pd, vd, kernel;
} cpu_zap_layer_t;

typedef struct {
    uint32_t ds, dim, n_layers;
    cpu_lin_t proj;
    cpu_lin_t proj_t;
    float input_scale;
    float *residual_scales;
    cpu_zap_layer_t *layers;
} cpu_zap_stack_t;

struct tasr_cpu_model {
    tasr_config_t cfg;
    tasr_fbank_t fb;
    tasr_decoder_t dec;
    int has_vad;
    tasr_vad_t vad;
    float *lang_vec;

    cpu_lin_t emb_c0, emb_c1, emb_c2, emb_pw1, emb_pw2, emb_out;
    float *emb_dw_w, *emb_dw_b;
    float *emb_bn_bias;
    float emb_bn_scale;

    cpu_zipf_stack_t zipf_stacks[TASR_MAX_STACKS];
    float *zipf_out_down;
    uint32_t zipf_out_ds;

    cpu_zap_stack_t zap_stacks[TASR_MAX_STACKS];
    float zap_out_scale, zap_out_eps2;
};

static int load_zipf_conv_cpu(const tasr_tzf_t *tzf, const char *p, uint32_t dim, uint32_t kernel,
                              cpu_lin_t *in_l, cpu_lin_t *out_l, float **cw, float **cb,
                              float **kw, float **kb, float **sc)
{
    char n[256];
    uint32_t half = kernel / 2u + 1u;
    snprintf(n, sizeof(n), "%s.in_proj", p);
    if (cpu_load_lin(tzf, n, 1, 2u * dim, dim, in_l) != 0) return -1;
    snprintf(n, sizeof(n), "%s.out_proj", p);
    if (cpu_load_lin(tzf, n, 1, dim, dim, out_l) != 0) return -1;

    float *tmp = malloc((size_t)2u * dim * kernel * sizeof(float));
    *cw = malloc((size_t)half * dim * sizeof(float));
    *cb = malloc(dim * sizeof(float));
    *kw = malloc((size_t)kernel * dim * sizeof(float));
    *kb = malloc(dim * sizeof(float));
    *sc = malloc((size_t)2u * kernel * dim * sizeof(float));

    snprintf(n, sizeof(n), "%s.depthwise_conv.causal_conv.weight", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, (size_t)dim * half) != 0) { free(tmp); return -1; }
    transpose_2d(tmp, dim, half, *cw);
    snprintf(n, sizeof(n), "%s.depthwise_conv.causal_conv.bias", p);
    if (tasr_tzf_read_f32(tzf, n, *cb, dim) != 0) { free(tmp); return -1; }

    snprintf(n, sizeof(n), "%s.depthwise_conv.chunkwise_conv.weight", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, (size_t)dim * kernel) != 0) { free(tmp); return -1; }
    transpose_2d(tmp, dim, kernel, *kw);
    snprintf(n, sizeof(n), "%s.depthwise_conv.chunkwise_conv.bias", p);
    if (tasr_tzf_read_f32(tzf, n, *kb, dim) != 0) { free(tmp); return -1; }

    snprintf(n, sizeof(n), "%s.depthwise_conv.chunkwise_conv_scale", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, (size_t)2u * dim * kernel) != 0) { free(tmp); return -1; }
    transpose_2d(tmp, dim, kernel, *sc);
    transpose_2d(tmp + (size_t)dim * kernel, dim, kernel, *sc + (size_t)kernel * dim);
    free(tmp);
    return 0;
}

tasr_cpu_model_t *tasr_cpu_open(const char *model_path, const char *vad_path)
{
    tasr_tzf_t tzf;
    if (tasr_tzf_open(model_path, &tzf) != 0) return NULL;
    tasr_cpu_model_t *m = calloc(1, sizeof(*m));
    if (!m) { tasr_tzf_close(&tzf); return NULL; }
    if (tasr_tzf_parse_config(&tzf, &m->cfg) != 0) { tasr_tzf_close(&tzf); free(m); return NULL; }
    tasr_fbank_init(&m->fb);
    if (tasr_decoder_load(&tzf, &m->cfg, TASR_DEC_AUTO, &m->dec) != 0) {
        tasr_tzf_close(&tzf); tasr_cpu_close(m); return NULL;
    }
    if (vad_path && vad_path[0]) {
        if (tasr_vad_load_file(vad_path, &m->vad) == 0) m->has_vad = 1;
    }

    uint32_t d0 = m->cfg.d0;
    const tasr_tensor_meta_t *tle = tasr_tzf_find(&tzf, "lang_embed.weight");
    if (!tle) { tasr_tzf_close(&tzf); tasr_cpu_close(m); return NULL; }
    size_t nle = (size_t)tle->dims[0] * tle->dims[1];
    float *ltmp = malloc(nle * sizeof(float));
    tasr_tzf_read_f32(&tzf, "lang_embed.weight", ltmp, nle);
    m->lang_vec = malloc((size_t)m->cfg.n_langs * d0 * sizeof(float));
    memcpy(m->lang_vec, ltmp, (size_t)m->cfg.n_langs * d0 * sizeof(float));
    free(ltmp);

    uint32_t ok = TASR_FW * TASR_C3;
    float *ow_raw = malloc((size_t)d0 * ok * sizeof(float));
    tasr_tzf_read_f32(&tzf, "encoder_embed.out.weight", ow_raw, (size_t)d0 * ok);
    m->emb_out.N = d0;
    m->emb_out.K = ok;
    m->emb_out.w = malloc((size_t)d0 * ok * sizeof(float));
    m->emb_out.b = malloc(d0 * sizeof(float));
    tasr_tzf_read_f32(&tzf, "encoder_embed.out.bias", m->emb_out.b, d0);
    for (uint32_t j = 0; j < d0; j++) {
        for (uint32_t p = 0; p < ok; p++) {
            uint32_t sp = (p % TASR_C3) * TASR_FW + (p / TASR_C3);
            m->emb_out.w[(size_t)j * ok + p] = ow_raw[(size_t)j * ok + sp];
        }
    }
    free(ow_raw);

    float *dw_raw = malloc((size_t)TASR_C3 * 49u * sizeof(float));
    tasr_tzf_read_f32(&tzf, "encoder_embed.convnext.depthwise_conv.weight", dw_raw, (size_t)TASR_C3 * 49u);
    m->emb_dw_w = malloc((size_t)49u * TASR_C3 * sizeof(float));
    transpose_2d(dw_raw, TASR_C3, 49u, m->emb_dw_w);
    free(dw_raw);
    m->emb_dw_b = malloc(TASR_C3 * sizeof(float));
    tasr_tzf_read_f32(&tzf, "encoder_embed.convnext.depthwise_conv.bias", m->emb_dw_b, TASR_C3);
    if (cpu_load_lin(&tzf, "encoder_embed.convnext.pointwise_conv1", 1, 0u, TASR_C3, &m->emb_pw1) != 0) goto fail;
    if (cpu_load_lin(&tzf, "encoder_embed.convnext.pointwise_conv2", 1, TASR_C3, m->emb_pw1.N, &m->emb_pw2) != 0) goto fail;

    if (m->cfg.arch == TASR_ARCH_ZIPFORMER2) {
        if (cpu_load_conv_ohwi(&tzf, "encoder_embed.conv.0", 8u, 1u, &m->emb_c0) != 0) goto fail;
        if (cpu_load_conv_ohwi(&tzf, "encoder_embed.conv.4", 32u, 8u, &m->emb_c1) != 0) goto fail;
        if (cpu_load_conv_ohwi(&tzf, "encoder_embed.conv.7", TASR_C3, 32u, &m->emb_c2) != 0) goto fail;
        m->emb_bn_bias = malloc(d0 * sizeof(float));
        float ls = 0.0f;
        tasr_tzf_read_f32(&tzf, "encoder_embed.out_norm.bias", m->emb_bn_bias, d0);
        tasr_tzf_read_f32(&tzf, "encoder_embed.out_norm.log_scale", &ls, 1u);
        m->emb_bn_scale = expf(ls);

        const tasr_tensor_meta_t *tod = tasr_tzf_find(&tzf, "encoder.downsample_output.bias");
        if (!tod) goto fail;
        m->zipf_out_ds = tod->dims[0];
        m->zipf_out_down = malloc(m->zipf_out_ds * sizeof(float));
        tasr_tzf_read_f32(&tzf, "encoder.downsample_output.bias", m->zipf_out_down, m->zipf_out_ds);
        softmax_vec(m->zipf_out_down, m->zipf_out_ds);

        for (uint32_t s = 0; s < m->cfg.n_stacks; s++) {
            cpu_zipf_stack_t *st = &m->zipf_stacks[s];
            st->dim = m->cfg.encoder_dim[s];
            st->ds = m->cfg.ds_factor[s];
            st->n_layers = m->cfg.num_layers[s];
            st->layers = calloc(st->n_layers, sizeof(cpu_zipf_layer_t));
            if (st->ds > 1u) {
                char dn[128], cn[128];
                snprintf(dn, sizeof(dn), "encoder.encoders.%u.downsample.bias", s);
                snprintf(cn, sizeof(cn), "encoder.encoders.%u.out_combiner.bypass_scale", s);
                st->down_w = malloc(st->ds * sizeof(float));
                st->combine = malloc(st->dim * sizeof(float));
                tasr_tzf_read_f32(&tzf, dn, st->down_w, st->ds);
                softmax_vec(st->down_w, st->ds);
                tasr_tzf_read_f32(&tzf, cn, st->combine, st->dim);
            }
            for (uint32_t l = 0; l < st->n_layers; l++) {
                cpu_zipf_layer_t *ly = &st->layers[l];
                ly->dim = st->dim;
                ly->heads = m->cfg.num_heads[s];
                ly->qd = m->cfg.qd[s];
                ly->pd = m->cfg.pd[s];
                ly->hid = 3u * st->dim / 4u;
                ly->kernel = m->cfg.cnn_kernel[s];
                char base[128], k[256];
                snprintf(base, sizeof(base), "encoder.encoders.%u%s.layers.%u", s, st->ds == 1u ? "" : ".encoder", l);
                snprintf(k, sizeof(k), "%s.self_attn_weights.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 2u * ly->heads * ly->qd + ly->heads * ly->pd, ly->dim, &ly->in_proj) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn_weights.linear_pos", base);
                if (cpu_load_lin(&tzf, k, 0, ly->heads * ly->pd, m->cfg.pos_dim, &ly->pos) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward1.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 0u, ly->dim, &ly->ff1_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward1.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->ff1_in.N, &ly->ff1_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward2.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 0u, ly->dim, &ly->ff2_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward2.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->ff2_in.N, &ly->ff2_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward3.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 0u, ly->dim, &ly->ff3_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward3.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->ff3_in.N, &ly->ff3_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.nonlin_attention.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 3u * ly->hid, ly->dim, &ly->nl_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.nonlin_attention.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->hid, &ly->nl_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn1.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 0u, ly->dim, &ly->sa1_in) != 0) goto fail;
                ly->vd = ly->sa1_in.N / ly->heads;
                snprintf(k, sizeof(k), "%s.self_attn1.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->sa1_in.N, &ly->sa1_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn2.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->sa1_in.N, ly->dim, &ly->sa2_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn2.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->sa2_in.N, &ly->sa2_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.conv_module1", base);
                if (load_zipf_conv_cpu(&tzf, k, ly->dim, ly->kernel, &ly->c1_in, &ly->c1_out,
                                       &ly->c1_cw, &ly->c1_cb, &ly->c1_kw, &ly->c1_kb, &ly->c1_sc) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.conv_module2", base);
                if (load_zipf_conv_cpu(&tzf, k, ly->dim, ly->kernel, &ly->c2_in, &ly->c2_out,
                                       &ly->c2_cw, &ly->c2_cb, &ly->c2_kw, &ly->c2_kb, &ly->c2_sc) != 0) goto fail;
                ly->bn_bias = malloc(ly->dim * sizeof(float));
                ly->bypass = malloc(ly->dim * sizeof(float));
                ly->bypass_mid = malloc(ly->dim * sizeof(float));
                float bn_ls = 0.0f;
                snprintf(k, sizeof(k), "%s.norm.bias", base);
                tasr_tzf_read_f32(&tzf, k, ly->bn_bias, ly->dim);
                snprintf(k, sizeof(k), "%s.norm.log_scale", base);
                tasr_tzf_read_f32(&tzf, k, &bn_ls, 1u);
                ly->bn_scale = expf(bn_ls);
                snprintf(k, sizeof(k), "%s.bypass.bypass_scale", base);
                tasr_tzf_read_f32(&tzf, k, ly->bypass, ly->dim);
                snprintf(k, sizeof(k), "%s.bypass_mid.bypass_scale", base);
                tasr_tzf_read_f32(&tzf, k, ly->bypass_mid, ly->dim);
            }
        }
    } else {
        if (cpu_load_conv_ohwi(&tzf, "encoder_embed.conv.0", 16u, 1u, &m->emb_c0) != 0) goto fail;
        if (cpu_load_conv_ohwi(&tzf, "encoder_embed.conv.3", 64u, 16u, &m->emb_c1) != 0) goto fail;
        if (cpu_load_conv_ohwi(&tzf, "encoder_embed.conv.5", TASR_C3, 64u, &m->emb_c2) != 0) goto fail;
        float oeps = 0.0f;
        tasr_tzf_read_f32(&tzf, "encoder.out_norm.scale", &m->zap_out_scale, 1u);
        tasr_tzf_read_f32(&tzf, "encoder.out_norm.eps", &oeps, 1u);
        m->zap_out_eps2 = fmaxf(oeps * oeps, 1e-12f);

        for (uint32_t s = 0; s < m->cfg.n_stacks; s++) {
            cpu_zap_stack_t *st = &m->zap_stacks[s];
            st->ds = m->cfg.ds_factor[s];
            st->dim = m->cfg.encoder_dim[s];
            st->n_layers = m->cfg.num_layers[s];
            uint32_t full_dim = d0 * st->ds;
            char k[256];
            snprintf(k, sizeof(k), "encoder.encoders.%u.proj", s);
            if (cpu_load_lin(&tzf, k, 0, st->dim, full_dim, &st->proj) != 0) goto fail;
            st->proj_t.N = full_dim;
            st->proj_t.K = st->dim;
            st->proj_t.w = malloc((size_t)full_dim * st->dim * sizeof(float));
            transpose_2d(st->proj.w, st->dim, full_dim, st->proj_t.w);
            snprintf(k, sizeof(k), "encoder.encoders.%u.input_scale", s);
            tasr_tzf_read_f32(&tzf, k, &st->input_scale, 1u);
            st->residual_scales = malloc((st->n_layers + 1u) * sizeof(float));
            snprintf(k, sizeof(k), "encoder.encoders.%u.residual_scales", s);
            tasr_tzf_read_f32(&tzf, k, st->residual_scales, st->n_layers + 1u);
            st->layers = calloc(st->n_layers, sizeof(cpu_zap_layer_t));
            for (uint32_t l = 0; l < st->n_layers; l++) {
                cpu_zap_layer_t *ly = &st->layers[l];
                ly->dim = st->dim;
                ly->heads = m->cfg.num_heads[s];
                ly->qd = m->cfg.qd[s];
                ly->pd = m->cfg.pd[s];
                ly->vd = m->cfg.vd[s];
                ly->kernel = m->cfg.cnn_kernel[s];
                char base[128];
                snprintf(base, sizeof(base), "encoder.encoders.%u.layers.%u", s, l);
                snprintf(k, sizeof(k), "%s.feed_forward1.in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 0u, ly->dim, &ly->ff1_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward1.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->ff1_in.N, &ly->ff1_out) != 0) goto fail;
                float eps = 0.0f;
                snprintf(k, sizeof(k), "%s.self_attn.in_norm.scale", base);
                tasr_tzf_read_f32(&tzf, k, &ly->in_norm_scale, 1u);
                snprintf(k, sizeof(k), "%s.self_attn.in_norm.eps", base);
                tasr_tzf_read_f32(&tzf, k, &eps, 1u);
                ly->in_norm_eps2 = fmaxf(eps * eps, 1e-12f);
                snprintf(k, sizeof(k), "%s.self_attn.qkp_in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->heads * (2u * ly->qd + ly->pd), ly->dim, &ly->qkp_in) != 0) goto fail;
                ly->rel_w = malloc((size_t)ly->heads * ly->pd * 2u * TASR_ZAP_NUM_FREQS * sizeof(float));
                snprintf(k, sizeof(k), "%s.self_attn.rel_pos.weight", base);
                tasr_tzf_read_f32(&tzf, k, ly->rel_w, (size_t)ly->heads * ly->pd * 2u * TASR_ZAP_NUM_FREQS);
                snprintf(k, sizeof(k), "%s.self_attn.vg_in_proj", base);
                if (cpu_load_lin(&tzf, k, 1, 3u * ly->heads * ly->vd, ly->dim, &ly->vg_in) != 0) goto fail;
                ly->attn_wm = malloc((size_t)ly->heads * ly->vd * sizeof(float));
                snprintf(k, sizeof(k), "%s.self_attn.weighted_mean.weights", base);
                tasr_tzf_read_f32(&tzf, k, ly->attn_wm, (size_t)ly->heads * ly->vd);
                snprintf(k, sizeof(k), "%s.self_attn.out_proj", base);
                if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->heads * ly->vd, &ly->attn_out) != 0) goto fail;
                if (ly->kernel > 0u) {
                    ly->has_conv = 1;
                    snprintf(k, sizeof(k), "%s.conv_module.in_proj", base);
                    if (cpu_load_lin(&tzf, k, 1, 2u * ly->dim, ly->dim, &ly->conv_in) != 0) goto fail;
                    float *ctmp = malloc((size_t)ly->dim * ly->kernel * sizeof(float));
                    ly->conv_dw = malloc((size_t)ly->kernel * ly->dim * sizeof(float));
                    snprintf(k, sizeof(k), "%s.conv_module.depthwise_conv.weight", base);
                    tasr_tzf_read_f32(&tzf, k, ctmp, (size_t)ly->dim * ly->kernel);
                    transpose_2d(ctmp, ly->dim, ly->kernel, ly->conv_dw);
                    free(ctmp);
                    ly->conv_wm = malloc(ly->dim * sizeof(float));
                    snprintf(k, sizeof(k), "%s.conv_module.weighted_mean.weights", base);
                    tasr_tzf_read_f32(&tzf, k, ly->conv_wm, ly->dim);
                    snprintf(k, sizeof(k), "%s.conv_module.out_proj", base);
                    if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->dim, &ly->conv_out) != 0) goto fail;
                    snprintf(k, sizeof(k), "%s.feed_forward2.in_proj", base);
                    if (cpu_load_lin(&tzf, k, 1, 0u, ly->dim, &ly->ff2_in) != 0) goto fail;
                    snprintf(k, sizeof(k), "%s.feed_forward2.out_proj", base);
                    if (cpu_load_lin(&tzf, k, 1, ly->dim, ly->ff2_in.N, &ly->ff2_out) != 0) goto fail;
                }
                float brms = 0.0f, bfraw = 0.0f;
                snprintf(k, sizeof(k), "%s.norm.scale", base);
                tasr_tzf_read_f32(&tzf, k, &ly->sn_scale, 1u);
                snprintf(k, sizeof(k), "%s.norm.offset", base);
                tasr_tzf_read_f32(&tzf, k, &ly->sn_offset, 1u);
                snprintf(k, sizeof(k), "%s.norm.ballast_rms", base);
                tasr_tzf_read_f32(&tzf, k, &brms, 1u);
                snprintf(k, sizeof(k), "%s.norm.ballast_frames", base);
                tasr_tzf_read_f32(&tzf, k, &bfraw, 1u);
                ly->sn_bf = 100.0f * fabsf(bfraw);
                ly->sn_bsum = ly->sn_bf * brms * brms;
            }
        }
    }
    tasr_tzf_close(&tzf);
    return m;

fail:
    tasr_tzf_close(&tzf);
    tasr_cpu_close(m);
    return NULL;
}

void tasr_cpu_close(tasr_cpu_model_t *m)
{
    if (!m) return;
    tasr_fbank_free(&m->fb);
    tasr_decoder_free(&m->dec);
    if (m->has_vad) tasr_vad_free(&m->vad);
    free(m->lang_vec);
    cpu_free_lin(&m->emb_c0);
    cpu_free_lin(&m->emb_c1);
    cpu_free_lin(&m->emb_c2);
    cpu_free_lin(&m->emb_pw1);
    cpu_free_lin(&m->emb_pw2);
    cpu_free_lin(&m->emb_out);
    free(m->emb_dw_w);
    free(m->emb_dw_b);
    free(m->emb_bn_bias);
    free(m->zipf_out_down);
    for (uint32_t s = 0; s < m->cfg.n_stacks; s++) {
        cpu_zipf_stack_t *zs = &m->zipf_stacks[s];
        if (zs->layers) {
            for (uint32_t l = 0; l < zs->n_layers; l++) {
                cpu_zipf_layer_t *ly = &zs->layers[l];
                cpu_free_lin(&ly->in_proj); cpu_free_lin(&ly->pos);
                cpu_free_lin(&ly->ff1_in); cpu_free_lin(&ly->ff1_out);
                cpu_free_lin(&ly->ff2_in); cpu_free_lin(&ly->ff2_out);
                cpu_free_lin(&ly->ff3_in); cpu_free_lin(&ly->ff3_out);
                cpu_free_lin(&ly->nl_in); cpu_free_lin(&ly->nl_out);
                cpu_free_lin(&ly->sa1_in); cpu_free_lin(&ly->sa1_out);
                cpu_free_lin(&ly->sa2_in); cpu_free_lin(&ly->sa2_out);
                cpu_free_lin(&ly->c1_in); cpu_free_lin(&ly->c1_out);
                free(ly->c1_cw); free(ly->c1_cb); free(ly->c1_kw); free(ly->c1_kb); free(ly->c1_sc);
                cpu_free_lin(&ly->c2_in); cpu_free_lin(&ly->c2_out);
                free(ly->c2_cw); free(ly->c2_cb); free(ly->c2_kw); free(ly->c2_kb); free(ly->c2_sc);
                free(ly->bn_bias); free(ly->bypass); free(ly->bypass_mid);
            }
            free(zs->layers);
        }
        free(zs->down_w);
        free(zs->combine);

        cpu_zap_stack_t *ps = &m->zap_stacks[s];
        if (ps->layers) {
            for (uint32_t l = 0; l < ps->n_layers; l++) {
                cpu_zap_layer_t *ly = &ps->layers[l];
                cpu_free_lin(&ly->ff1_in); cpu_free_lin(&ly->ff1_out);
                cpu_free_lin(&ly->qkp_in); free(ly->rel_w);
                cpu_free_lin(&ly->vg_in); free(ly->attn_wm); cpu_free_lin(&ly->attn_out);
                cpu_free_lin(&ly->conv_in); cpu_free_lin(&ly->conv_out);
                free(ly->conv_dw); free(ly->conv_wm);
                cpu_free_lin(&ly->ff2_in); cpu_free_lin(&ly->ff2_out);
            }
            free(ps->layers);
        }
        cpu_free_lin(&ps->proj);
        cpu_free_lin(&ps->proj_t);
        free(ps->residual_scales);
    }
    tasr_config_free(&m->cfg);
    free(m);
}

const tasr_config_t *tasr_cpu_config(const tasr_cpu_model_t *m)
{
    return m ? &m->cfg : NULL;
}

static float *cpu_conv3(const float *x, uint32_t t, uint32_t f, uint32_t cin,
                        const cpu_lin_t *lin, uint32_t st, uint32_t sf, uint32_t pf,
                        int is_zap, uint32_t *out_t, uint32_t *out_f)
{
    uint32_t to = (t - 3u) / st + 1u;
    uint32_t fo = (f + 2u * pf - 3u) / sf + 1u;
    uint32_t kk = 9u * cin;
    float *col = calloc((size_t)to * fo * kk, sizeof(float));
    for (uint32_t i = 0; i < to; i++) {
        for (uint32_t j = 0; j < fo; j++) {
            float *row = col + ((size_t)i * fo + j) * kk;
            for (uint32_t a = 0; a < 3u; a++) {
                for (uint32_t b = 0; b < 3u; b++) {
                    int32_t ff = (int32_t)(j * sf + b) - (int32_t)pf;
                    if (ff >= 0 && (uint32_t)ff < f) {
                        memcpy(row + (a * 3u + b) * cin,
                               x + ((size_t)(i * st + a) * f + (uint32_t)ff) * cin,
                               cin * sizeof(float));
                    }
                }
            }
        }
    }
    float *y = malloc((size_t)to * fo * lin->N * sizeof(float));
    cpu_lin_apply(lin, col, to * fo, y);
    free(col);
    size_t n = (size_t)to * fo * lin->N;
    if (is_zap) {
        for (size_t i = 0; i < n; i++) y[i] = cpu_swash(y[i]);
    } else {
        for (size_t i = 0; i < n; i++) y[i] = cpu_swoosh_r(y[i]);
    }
    *out_t = to;
    *out_f = fo;
    return y;
}

static void cpu_rel_pe(float v, uint32_t dim, float *out)
{
    float cl = sqrtf((float)dim);
    float sgn = (v > 0.0f) ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
    float xc = cl * sgn * (logf(fabsf(v) + cl) - logf(cl));
    float ls = (float)dim / (2.0f * (float)M_PI);
    float a = atanf(xc / ls);
    for (uint32_t f = 0; f < dim / 2u; f++) {
        out[2u * f] = cosf(a * (float)(f + 1u));
        out[2u * f + 1u] = sinf(a * (float)(f + 1u));
    }
    out[dim - 1u] = 1.0f;
}

static float *cpu_angular_basis(uint32_t t)
{
    double low = 0.001, lo = log(low), hi = log(1.0 + low);
    double freqs[TASR_ZAP_NUM_FREQS], wl[TASR_ZAP_NUM_FREQS], wr[TASR_ZAP_NUM_FREQS], sf[TASR_ZAP_NUM_FREQS];
    freqs[0] = 0.0;
    for (uint32_t k = 1u; k < TASR_ZAP_NUM_FREQS; k++) {
        double a = lo + (hi - lo) * (double)k / (double)(TASR_ZAP_NUM_FREQS - 1u);
        freqs[k] = M_PI * (exp(a) - low);
    }
    for (uint32_t k = 0; k < TASR_ZAP_NUM_FREQS; k++) {
        wl[k] = (k == 0u) ? (freqs[1] - freqs[0]) : (freqs[k] - freqs[k - 1u]);
        wr[k] = (k + 1u == TASR_ZAP_NUM_FREQS) ? (freqs[TASR_ZAP_NUM_FREQS - 1u] - freqs[TASR_ZAP_NUM_FREQS - 2u]) : (freqs[k + 1u] - freqs[k]);
        sf[k] = 0.5 * (wl[k] + wr[k]);
    }
    uint32_t n_lags = 2u * t - 1u;
    uint32_t nf2 = 2u * TASR_ZAP_NUM_FREQS;
    float *basis = calloc((size_t)n_lags * nf2, sizeof(float));
    uint32_t z = t - 1u;
    for (uint32_t k = 0; k < TASR_ZAP_NUM_FREQS; k++) basis[(size_t)z * nf2 + k] = 1.0f;
    for (uint32_t d = 1u; d < t; d++) {
        double dt = (double)d, t2 = dt * dt;
        size_t po = (size_t)(z + d) * nf2, no = (size_t)(z - d) * nf2;
        for (uint32_t k = 0; k < TASR_ZAP_NUM_FREQS; k++) {
            double c = freqs[k], ang = c * dt, ar = (c - wr[k]) * dt, al = (c + wl[k]) * dt;
            double isf = 1.0 / sf[k];
            float re = (float)(((cos(ang) - cos(ar)) / (wr[k] * t2) + (cos(ang) - cos(al)) / (wl[k] * t2)) * isf);
            float im = (float)(((sin(ang) - sin(ar)) / (wr[k] * t2) + (sin(ang) - sin(al)) / (wl[k] * t2)) * isf);
            basis[po + k] = re; basis[po + TASR_ZAP_NUM_FREQS + k] = im;
            basis[no + k] = re; basis[no + TASR_ZAP_NUM_FREQS + k] = -im;
        }
    }
    return basis;
}

static void cpu_zipf_ff(const cpu_lin_t *in_l, const cpu_lin_t *out_l, float *x, uint32_t t)
{
    uint32_t d = out_l->N;
    float *h = malloc((size_t)t * in_l->N * sizeof(float));
    float *y = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(in_l, x, t, h);
    for (size_t i = 0; i < (size_t)t * in_l->N; i++) h[i] = cpu_swoosh_l(h[i]);
    cpu_lin_apply(out_l, h, t, y);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += y[i];
    free(h);
    free(y);
}

static void cpu_zipf_sa(const cpu_lin_t *in_l, const cpu_lin_t *out_l, uint32_t heads,
                        const float *wts, float *x, uint32_t t)
{
    uint32_t vdim = in_l->N, vd = vdim / heads, d = out_l->N;
    float *v = malloc((size_t)t * vdim * sizeof(float));
    float *o = calloc((size_t)t * vdim, sizeof(float));
    float *y = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(in_l, x, t, v);
    for (uint32_t h = 0; h < heads; h++) {
        const float *wh = wts + (size_t)h * t * t;
        for (uint32_t i = 0; i < t; i++) {
            float *oi = o + (size_t)i * vdim + h * vd;
            const float *wi = wh + (size_t)i * t;
            for (uint32_t j = 0; j < t; j++) {
                float w = wi[j];
                const float *vj = v + (size_t)j * vdim + h * vd;
                for (uint32_t c = 0; c < vd; c++) oi[c] += w * vj[c];
            }
        }
    }
    cpu_lin_apply(out_l, o, t, y);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += y[i];
    free(v); free(o); free(y);
}

static void cpu_zipf_conv(const cpu_lin_t *in_l, const cpu_lin_t *out_l,
                          const float *cw, const float *cb, const float *kw, const float *kb,
                          const float *sc, uint32_t d, uint32_t K, float *x, uint32_t t)
{
    uint32_t lp = K / 2u, half = lp + 1u;
    float *z = malloc((size_t)t * 2u * d * sizeof(float));
    float *g = malloc((size_t)t * d * sizeof(float));
    float *yo = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(in_l, x, t, z);
    for (uint32_t i = 0; i < t; i++) {
        for (uint32_t c = 0; c < d; c++) {
            g[(size_t)i * d + c] = z[(size_t)i * 2u * d + c] * cpu_sigmoid(z[(size_t)i * 2u * d + d + c]);
        }
    }
    free(z);
    for (uint32_t i = 0; i < t; i++) {
        float *dst = yo + (size_t)i * d;
        for (uint32_t c = 0; c < d; c++) {
            float a = cb[c];
            for (uint32_t u = 0; u < half; u++) {
                int32_t ti = (int32_t)i + (int32_t)u - (int32_t)lp;
                if (ti >= 0) a += cw[(size_t)u * d + c] * g[(size_t)ti * d + c];
            }
            float b = kb[c];
            uint32_t u0 = i < lp ? (lp - i) : 0u;
            uint32_t u1 = (t + lp - i) < K ? (t + lp - i) : K;
            for (uint32_t u = u0; u < u1; u++) {
                b += kw[(size_t)u * d + c] * g[(size_t)(i + u - lp) * d + c];
            }
            float mult = 1.0f;
            if (i < K) mult += sc[(size_t)i * d + c];
            if (i + K >= t) mult += sc[(size_t)(K + i + K - t) * d + c];
            dst[c] = cpu_swoosh_r(a + b * mult);
        }
    }
    free(g);
    float *y = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(out_l, yo, t, y);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += y[i];
    free(yo);
    free(y);
}

static void cpu_zipf_layer_fwd(const cpu_zipf_layer_t *ly, float *x, uint32_t t,
                               const float *pe, uint32_t pos_dim)
{
    uint32_t d = ly->dim, H = ly->heads, qd = ly->qd, pd = ly->pd;
    uint32_t qdim = H * qd, pdim = H * pd, w_str = 2u * qdim + pdim;
    uint32_t np = 2u * t - 1u;
    float *orig = malloc((size_t)t * d * sizeof(float));
    memcpy(orig, x, (size_t)t * d * sizeof(float));

    float *y = malloc((size_t)t * w_str * sizeof(float));
    float *p = malloc((size_t)np * pdim * sizeof(float));
    cpu_lin_apply(&ly->in_proj, x, t, y);
    cpu_lin_apply(&ly->pos, pe, np, p);
    float *wts = malloc((size_t)H * t * t * sizeof(float));
    for (uint32_t h = 0; h < H; h++) {
        for (uint32_t i = 0; i < t; i++) {
            float *row = wts + ((size_t)h * t + i) * t;
            const float *qi = y + (size_t)i * w_str + h * qd;
            const float *pi = y + (size_t)i * w_str + 2u * qdim + h * pd;
            uint32_t n0 = t - 1u - i;
            for (uint32_t j = 0; j < t; j++) {
                const float *kj = y + (size_t)j * w_str + qdim + h * qd;
                const float *pj = p + (size_t)(n0 + j) * pdim + h * pd;
                float s = 0.0f;
                for (uint32_t c = 0; c < qd; c++) s += qi[c] * kj[c];
                for (uint32_t c = 0; c < pd; c++) s += pi[c] * pj[c];
                row[j] = s;
            }
            softmax_vec(row, t);
        }
    }
    free(y);
    free(p);
    (void)pos_dim;

    cpu_zipf_ff(&ly->ff1_in, &ly->ff1_out, x, t);

    uint32_t hid = ly->hid;
    float *z = malloc((size_t)t * 3u * hid * sizeof(float));
    float *xs = malloc((size_t)t * hid * sizeof(float));
    float *ob = calloc((size_t)t * hid, sizeof(float));
    cpu_lin_apply(&ly->nl_in, x, t, z);
    for (uint32_t i = 0; i < t; i++) {
        for (uint32_t c = 0; c < hid; c++) {
            xs[(size_t)i * hid + c] = z[(size_t)i * 3u * hid + hid + c] * tanhf(z[(size_t)i * 3u * hid + c]);
        }
    }
    for (uint32_t i = 0; i < t; i++) {
        float *oi = ob + (size_t)i * hid;
        const float *wi = wts + (size_t)i * t;
        for (uint32_t j = 0; j < t; j++) {
            float w = wi[j];
            const float *xj = xs + (size_t)j * hid;
            for (uint32_t c = 0; c < hid; c++) oi[c] += w * xj[c];
        }
        const float *zg = z + (size_t)i * 3u * hid + 2u * hid;
        for (uint32_t c = 0; c < hid; c++) oi[c] *= zg[c];
    }
    float *nly = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(&ly->nl_out, ob, t, nly);
    for (size_t i = 0; i < (size_t)t * d; i++) x[i] += nly[i];
    free(z); free(xs); free(ob); free(nly);

    cpu_zipf_sa(&ly->sa1_in, &ly->sa1_out, H, wts, x, t);
    cpu_zipf_conv(&ly->c1_in, &ly->c1_out, ly->c1_cw, ly->c1_cb, ly->c1_kw, ly->c1_kb, ly->c1_sc, d, ly->kernel, x, t);
    cpu_zipf_ff(&ly->ff2_in, &ly->ff2_out, x, t);
    for (uint32_t i = 0; i < t; i++) {
        for (uint32_t c = 0; c < d; c++) {
            float o = orig[(size_t)i * d + c];
            x[(size_t)i * d + c] = o + (x[(size_t)i * d + c] - o) * ly->bypass_mid[c];
        }
    }
    cpu_zipf_sa(&ly->sa2_in, &ly->sa2_out, H, wts, x, t);
    cpu_zipf_conv(&ly->c2_in, &ly->c2_out, ly->c2_cw, ly->c2_cb, ly->c2_kw, ly->c2_kb, ly->c2_sc, d, ly->kernel, x, t);
    cpu_zipf_ff(&ly->ff3_in, &ly->ff3_out, x, t);

    for (uint32_t i = 0; i < t; i++) {
        float *xr = x + (size_t)i * d;
        float ms = 0.0f;
        for (uint32_t c = 0; c < d; c++) { float df = xr[c] - ly->bn_bias[c]; ms += df * df; }
        float s = ly->bn_scale / sqrtf(fmaxf(ms / (float)d, 1e-12f));
        for (uint32_t c = 0; c < d; c++) {
            float o = orig[(size_t)i * d + c];
            xr[c] = o + (xr[c] * s - o) * ly->bypass[c];
        }
    }
    free(orig);
    free(wts);
}

static float *cpu_downsample(const float *x, uint32_t t, uint32_t d, const float *w, uint32_t ds, uint32_t *out_dt)
{
    uint32_t dt = (t + ds - 1u) / ds;
    float *out = calloc((size_t)dt * d, sizeof(float));
    for (uint32_t i = 0; i < dt; i++) {
        for (uint32_t k = 0; k < ds; k++) {
            uint32_t s = i * ds + k;
            if (s >= t) s = t - 1u;
            for (uint32_t c = 0; c < d; c++) out[(size_t)i * d + c] += w[k] * x[(size_t)s * d + c];
        }
    }
    *out_dt = dt;
    return out;
}

static void cpu_zap_ffn(const cpu_lin_t *in_l, const cpu_lin_t *out_l, const float *x, uint32_t t, float *dst_add)
{
    uint32_t d = out_l->N;
    float *h = malloc((size_t)t * in_l->N * sizeof(float));
    float *y = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(in_l, x, t, h);
    for (size_t i = 0; i < (size_t)t * in_l->N; i++) h[i] = cpu_silu(h[i]);
    cpu_lin_apply(out_l, h, t, y);
    for (size_t i = 0; i < (size_t)t * d; i++) dst_add[i] += y[i];
    free(h);
    free(y);
}

static void cpu_zap_layer_fwd(const cpu_zap_layer_t *ly, float *src, uint32_t t, const float *basis)
{
    uint32_t d = ly->dim, H = ly->heads, qd = ly->qd, pd = ly->pd, vd = ly->vd;
    uint32_t qdim = H * qd, vdim = H * vd, qkp_dim = 2u * qdim + H * pd;
    uint32_t n_lags = 2u * t - 1u;
    float *orig = malloc((size_t)t * d * sizeof(float));
    memcpy(orig, src, (size_t)t * d * sizeof(float));

    cpu_zap_ffn(&ly->ff1_in, &ly->ff1_out, src, t, src);

    float *xq = malloc((size_t)t * d * sizeof(float));
    for (uint32_t i = 0; i < t; i++) {
        float s = 0.0f;
        for (uint32_t c = 0; c < d; c++) s += orig[(size_t)i * d + c] * orig[(size_t)i * d + c];
        float mult = ly->in_norm_scale / sqrtf(s / (float)d + ly->in_norm_eps2);
        for (uint32_t c = 0; c < d; c++) xq[(size_t)i * d + c] = orig[(size_t)i * d + c] * mult;
    }
    float *qkp = malloc((size_t)t * qkp_dim * sizeof(float));
    cpu_lin_apply(&ly->qkp_in, xq, t, qkp);
    free(xq);

    float *rwb = malloc((size_t)H * pd * n_lags * sizeof(float));
    cpu_gemm_nt(ly->rel_w, H * pd, basis, n_lags, 2u * TASR_ZAP_NUM_FREQS, NULL, rwb);

    float *vg = malloc((size_t)t * 3u * vdim * sizeof(float));
    cpu_lin_apply(&ly->vg_in, src, t, vg);
    float *v_all = malloc((size_t)t * vdim * sizeof(float));
    float *g_out = malloc((size_t)t * vdim * sizeof(float));
    float *wm = malloc((size_t)t * vdim * sizeof(float));
    float *cumsum = calloc(vdim, sizeof(float));
    for (uint32_t i = 0; i < t; i++) {
        float inv_n = 1.0f / (float)(i + 1u);
        for (uint32_t c = 0; c < vdim; c++) {
            float vv = vg[(size_t)i * 3u * vdim + c] * cpu_sigmoid(vg[(size_t)i * 3u * vdim + vdim + c]);
            v_all[(size_t)i * vdim + c] = vv;
            g_out[(size_t)i * vdim + c] = cpu_sigmoid(vg[(size_t)i * 3u * vdim + 2u * vdim + c]);
            cumsum[c] += vv;
            wm[(size_t)i * vdim + c] = cumsum[c] * inv_n * ly->attn_wm[c];
        }
    }
    free(vg);
    free(cumsum);

    float *out_v = calloc((size_t)t * vdim, sizeof(float));
    float k_scale = 1.0f / sqrtf((float)qd);
    float *srow = malloc(t * sizeof(float));
    for (uint32_t h = 0; h < H; h++) {
        const float *rwb_h = rwb + (size_t)h * pd * n_lags;
        for (uint32_t i = 0; i < t; i++) {
            const float *qi = qkp + (size_t)i * qkp_dim + h * qd;
            const float *pi = qkp + (size_t)i * qkp_dim + 2u * qdim + h * pd;
            uint32_t n0 = t - 1u - i;
            for (uint32_t j = 0; j < t; j++) {
                const float *kj = qkp + (size_t)j * qkp_dim + qdim + h * qd;
                float s = 0.0f;
                for (uint32_t c = 0; c < qd; c++) s += qi[c] * k_scale * kj[c];
                uint32_t lag = n0 + j;
                for (uint32_t c = 0; c < pd; c++) s += pi[c] * rwb_h[(size_t)c * n_lags + lag];
                srow[j] = s;
            }
            softmax_vec(srow, t);
            float *oi = out_v + (size_t)i * vdim + h * vd;
            for (uint32_t j = 0; j < t; j++) {
                float w = srow[j];
                const float *vj = v_all + (size_t)j * vdim + h * vd;
                for (uint32_t c = 0; c < vd; c++) oi[c] += w * vj[c];
            }
        }
    }
    free(srow); free(qkp); free(rwb); free(v_all);
    for (size_t i = 0; i < (size_t)t * vdim; i++) out_v[i] = (out_v[i] + wm[i]) * g_out[i];
    free(wm); free(g_out);

    float *sa = malloc((size_t)t * d * sizeof(float));
    cpu_lin_apply(&ly->attn_out, out_v, t, sa);
    for (size_t i = 0; i < (size_t)t * d; i++) src[i] += sa[i];
    free(out_v); free(sa);

    if (ly->has_conv) {
        uint32_t K = ly->kernel, lp = K - 1u;
        float *xs = malloc((size_t)t * d * sizeof(float));
        for (size_t i = 0; i < (size_t)t * d; i++) xs[i] = src[i] * 3.0f;
        float *xy = malloc((size_t)t * 2u * d * sizeof(float));
        cpu_lin_apply(&ly->conv_in, xs, t, xy);
        free(xs);
        float *ch = malloc((size_t)t * d * sizeof(float));
        float *csum = calloc(d, sizeof(float));
        for (uint32_t i = 0; i < t; i++) {
            float inv_n = 1.0f / (float)(i + 1u);
            uint32_t j0 = i < lp ? (lp - i) : 0u;
            for (uint32_t c = 0; c < d; c++) {
                float xp = xy[(size_t)i * 2u * d + c];
                float yg = cpu_sigmoid(xy[(size_t)i * 2u * d + d + c]);
                csum[c] += xp;
                float cv = 0.0f;
                for (uint32_t j = j0; j < K; j++) {
                    cv += ly->conv_dw[(size_t)j * d + c] * xy[(size_t)(i + j - lp) * 2u * d + c];
                }
                ch[(size_t)i * d + c] = cpu_silu((cv + csum[c] * inv_n * ly->conv_wm[c]) * yg);
            }
        }
        free(xy); free(csum);
        float *co = malloc((size_t)t * d * sizeof(float));
        cpu_lin_apply(&ly->conv_out, ch, t, co);
        for (size_t i = 0; i < (size_t)t * d; i++) src[i] += co[i];
        free(ch); free(co);
        cpu_zap_ffn(&ly->ff2_in, &ly->ff2_out, src, t, src);
    }

    for (size_t i = 0; i < (size_t)t * d; i++) src[i] = orig[i] + 0.25f * (src[i] - orig[i]);
    free(orig);

    float run = ly->sn_bsum;
    for (uint32_t i = 0; i < t; i++) {
        float *sr = src + (size_t)i * d;
        float s = 0.0f;
        for (uint32_t c = 0; c < d; c++) s += sr[c] * sr[c];
        run += s / (float)d;
        float mult = ly->sn_scale * sqrtf((ly->sn_bf + (float)(i + 1u)) / fmaxf(run, 1e-12f)) + ly->sn_offset;
        for (uint32_t c = 0; c < d; c++) {
            float v = sr[c] * mult;
            if (v > 5.0f) v = 5.0f;
            if (v < -5.0f) v = -5.0f;
            sr[c] = v;
        }
    }
}

int tasr_cpu_encode_audio(const tasr_cpu_model_t *m, const float *pcm, size_t n_samples,
                          uint32_t lang, float **out_enc, uint32_t *out_te, tasr_stats_t *stats)
{
    *out_enc = NULL;
    *out_te = 0;
    if (!m || lang >= m->cfg.n_langs) return -1;
    double t0 = cpu_now_sec();
    size_t t_mel = tasr_fbank_num_frames(n_samples);
    if (t_mel < 16u) return 0;

    float *feats = malloc(t_mel * TASR_FBANK_BINS * sizeof(float));
    tasr_fbank_compute(&m->fb, pcm, n_samples, 0u, t_mel, feats);
    double t1 = cpu_now_sec();

    int is_zap = (m->cfg.arch == TASR_ARCH_ZAPFORMER);
    uint32_t t_0, f_0, t_1, f_1, tc, f_2;
    float *x0 = cpu_conv3(feats, (uint32_t)t_mel, 80u, 1u, &m->emb_c0, 1u, 1u, 1u, is_zap, &t_0, &f_0);
    free(feats);
    float *x1 = cpu_conv3(x0, t_0, f_0, m->emb_c0.N, &m->emb_c1, 2u, 2u, 0u, is_zap, &t_1, &f_1);
    free(x0);
    float *x2 = cpu_conv3(x1, t_1, f_1, m->emb_c1.N, &m->emb_c2, 1u, 2u, 0u, is_zap, &tc, &f_2);
    free(x1);

    uint32_t row = TASR_FW * TASR_C3;
    float *dw = calloc((size_t)tc * row, sizeof(float));
    for (uint32_t t = 0; t < tc; t++) {
        for (uint32_t f = 0; f < TASR_FW; f++) {
            float *dst = dw + ((size_t)t * TASR_FW + f) * TASR_C3;
            memcpy(dst, m->emb_dw_b, TASR_C3 * sizeof(float));
            for (int dt = 0; dt < 7; dt++) {
                int tt = (int)t + dt - 3;
                if (tt < 0 || tt >= (int)tc) continue;
                for (int df = 0; df < 7; df++) {
                    int ff = (int)f + df - 3;
                    if (ff < 0 || ff >= (int)TASR_FW) continue;
                    const float *wv = m->emb_dw_w + (size_t)(dt * 7 + df) * TASR_C3;
                    const float *xv = x2 + ((size_t)tt * TASR_FW + (uint32_t)ff) * TASR_C3;
                    for (uint32_t c = 0; c < TASR_C3; c++) dst[c] += wv[c] * xv[c];
                }
            }
        }
    }
    float *h = malloc((size_t)tc * TASR_FW * m->emb_pw1.N * sizeof(float));
    cpu_lin_apply(&m->emb_pw1, dw, tc * TASR_FW, h);
    free(dw);
    size_t hn = (size_t)tc * TASR_FW * m->emb_pw1.N;
    if (is_zap) {
        for (size_t i = 0; i < hn; i++) h[i] = cpu_swash(h[i]);
    } else {
        for (size_t i = 0; i < hn; i++) h[i] = cpu_swoosh_l(h[i]);
    }
    float *z = malloc((size_t)tc * row * sizeof(float));
    cpu_lin_apply(&m->emb_pw2, h, tc * TASR_FW, z);
    free(h);
    for (size_t i = 0; i < (size_t)tc * row; i++) z[i] += x2[i];
    free(x2);

    uint32_t d0 = m->cfg.d0;
    float *e = malloc((size_t)tc * d0 * sizeof(float));
    cpu_lin_apply(&m->emb_out, z, tc, e);
    free(z);

    const float *lv = m->lang_vec + (size_t)lang * d0;
    if (!is_zap) {
        for (uint32_t t = 0; t < tc; t++) {
            float *er = e + (size_t)t * d0;
            float ms = 0.0f;
            for (uint32_t c = 0; c < d0; c++) { float df = er[c] - m->emb_bn_bias[c]; ms += df * df; }
            float s = m->emb_bn_scale / sqrtf(fmaxf(ms / (float)d0, 1e-12f));
            for (uint32_t c = 0; c < d0; c++) er[c] = er[c] * s + lv[c];
        }
    } else {
        for (uint32_t t = 0; t < tc; t++) {
            float *er = e + (size_t)t * d0;
            for (uint32_t c = 0; c < d0; c++) er[c] = er[c] * 0.15f + lv[c];
        }
    }
    double t2 = cpu_now_sec();

    float *enc_out = NULL;
    uint32_t te = 0;
    if (!is_zap) {
        uint32_t ns = m->cfg.n_stacks;
        float *outs[TASR_MAX_STACKS];
        memset(outs, 0, sizeof(outs));
        float *cur = e;
        uint32_t cd = d0;
        for (uint32_t s = 0; s < ns; s++) {
            const cpu_zipf_stack_t *st = &m->zipf_stacks[s];
            if (st->dim != cd) {
                float *y = calloc((size_t)tc * st->dim, sizeof(float));
                uint32_t mc = st->dim < cd ? st->dim : cd;
                for (uint32_t i = 0; i < tc; i++) memcpy(y + (size_t)i * st->dim, cur + (size_t)i * cd, mc * sizeof(float));
                free(cur);
                cur = y;
                cd = st->dim;
            }
            if (st->ds == 1u) {
                uint32_t np = 2u * tc - 1u;
                float *pe = malloc((size_t)np * m->cfg.pos_dim * sizeof(float));
                for (uint32_t i = 0; i < np; i++) cpu_rel_pe((float)i - (float)(tc - 1u), m->cfg.pos_dim, pe + (size_t)i * m->cfg.pos_dim);
                for (uint32_t l = 0; l < st->n_layers; l++) cpu_zipf_layer_fwd(&st->layers[l], cur, tc, pe, m->cfg.pos_dim);
                free(pe);
            } else {
                uint32_t dt = 0;
                float *y = cpu_downsample(cur, tc, cd, st->down_w, st->ds, &dt);
                uint32_t np = 2u * dt - 1u;
                float *pe = malloc((size_t)np * m->cfg.pos_dim * sizeof(float));
                for (uint32_t i = 0; i < np; i++) cpu_rel_pe((float)i - (float)(dt - 1u), m->cfg.pos_dim, pe + (size_t)i * m->cfg.pos_dim);
                for (uint32_t l = 0; l < st->n_layers; l++) cpu_zipf_layer_fwd(&st->layers[l], y, dt, pe, m->cfg.pos_dim);
                free(pe);
                for (uint32_t i = 0; i < tc; i++) {
                    float *cr = cur + (size_t)i * cd;
                    const float *yr = y + (size_t)(i / st->ds) * cd;
                    for (uint32_t c = 0; c < cd; c++) cr[c] = cr[c] + (yr[c] - cr[c]) * st->combine[c];
                }
                free(y);
            }
            outs[s] = malloc((size_t)tc * cd * sizeof(float));
            memcpy(outs[s], cur, (size_t)tc * cd * sizeof(float));
        }
        free(cur);
        uint32_t last = ns - 1u;
        uint32_t p_s[TASR_MAX_STACKS], p_a[TASR_MAX_STACKS], p_b[TASR_MAX_STACKS], np = 0;
        p_s[np] = last; p_a[np] = 0u; p_b[np] = m->zipf_stacks[last].dim;
        uint32_t od = m->zipf_stacks[last].dim;
        np++;
        for (int s = (int)last - 1; s >= 0; s--) {
            uint32_t d = m->zipf_stacks[s].dim;
            if (d > od) { p_s[np] = (uint32_t)s; p_a[np] = od; p_b[np] = d; od = d; np++; }
        }
        float *full = malloc((size_t)tc * od * sizeof(float));
        for (uint32_t i = 0; i < tc; i++) {
            uint32_t o = 0;
            for (uint32_t k = 0; k < np; k++) {
                uint32_t s = p_s[k], a = p_a[k], b = p_b[k];
                uint32_t sd = m->zipf_stacks[s].dim;
                memcpy(full + (size_t)i * od + o, outs[s] + (size_t)i * sd + a, (b - a) * sizeof(float));
                o += b - a;
            }
        }
        for (uint32_t s = 0; s < ns; s++) free(outs[s]);
        enc_out = cpu_downsample(full, tc, od, m->zipf_out_down, m->zipf_out_ds, &te);
        free(full);
    } else {
        uint32_t t_pad = ((tc + m->cfg.ds_max - 1u) / m->cfg.ds_max) * m->cfg.ds_max;
        float *xf = malloc((size_t)t_pad * d0 * sizeof(float));
        memcpy(xf, e, (size_t)tc * d0 * sizeof(float));
        for (uint32_t i = tc; i < t_pad; i++) memcpy(xf + (size_t)i * d0, e + (size_t)(tc - 1u) * d0, d0 * sizeof(float));
        free(e);
        for (uint32_t s = 0; s < m->cfg.n_stacks; s++) {
            const cpu_zap_stack_t *st = &m->zap_stacks[s];
            uint32_t ts = t_pad / st->ds;
            float *src = malloc((size_t)ts * st->dim * sizeof(float));
            float *byp = malloc((size_t)ts * st->dim * sizeof(float));
            cpu_lin_apply(&st->proj, xf, ts, src);
            for (size_t i = 0; i < (size_t)ts * st->dim; i++) {
                byp[i] = st->residual_scales[0] * src[i];
                src[i] *= st->input_scale;
            }
            float *basis = cpu_angular_basis(ts);
            for (uint32_t l = 0; l < st->n_layers; l++) {
                cpu_zap_layer_fwd(&st->layers[l], src, ts, basis);
                float rl = st->residual_scales[l + 1u];
                for (size_t i = 0; i < (size_t)ts * st->dim; i++) byp[i] += rl * src[i];
            }
            free(basis);
            free(src);
            float *delta = malloc((size_t)t_pad * d0 * sizeof(float));
            cpu_lin_apply(&st->proj_t, byp, ts, delta);
            free(byp);
            for (size_t i = 0; i < (size_t)t_pad * d0; i++) xf[i] += delta[i];
            free(delta);
        }
        te = (tc + m->cfg.out_ds - 1u) / m->cfg.out_ds;
        uint32_t ed = m->cfg.enc_dim;
        enc_out = malloc((size_t)te * ed * sizeof(float));
        memcpy(enc_out, xf, (size_t)te * ed * sizeof(float));
        free(xf);
        for (uint32_t i = 0; i < te; i++) {
            float *r = enc_out + (size_t)i * ed;
            float s = 0.0f;
            for (uint32_t c = 0; c < ed; c++) s += r[c] * r[c];
            float mult = m->zap_out_scale / sqrtf(s / (float)ed + m->zap_out_eps2);
            for (uint32_t c = 0; c < ed; c++) r[c] *= mult;
        }
    }
    double t3 = cpu_now_sec();
    if (stats) {
        stats->audio_sec = (double)n_samples / 16000.0;
        stats->fbank_ms = (t1 - t0) * 1e3;
        stats->embed_ms = (t2 - t1) * 1e3;
        stats->encoder_ms = (t3 - t2) * 1e3;
        stats->mel_frames = (uint32_t)t_mel;
        stats->enc_frames = te;
    }
    *out_enc = enc_out;
    *out_te = te;
    return 0;
}

int tasr_cpu_transcribe(const tasr_cpu_model_t *m, const float *pcm, size_t n_samples,
                        const char *lang, uint32_t beam,
                        tasr_word_t **out_words, uint32_t *out_n, tasr_stats_t *stats)
{
    *out_words = NULL;
    *out_n = 0;
    int li = tasr_find_lang(&m->cfg, lang);
    if (li < 0) return -1;
    tasr_stats_t st;
    memset(&st, 0, sizeof(st));
    double t0 = cpu_now_sec();
    float *enc = NULL;
    uint32_t te = 0;
    if (tasr_cpu_encode_audio(m, pcm, n_samples, (uint32_t)li, &enc, &te, &st) != 0) return -1;
    if (te == 0u) { if (stats) *stats = st; return 0; }
    double tj0 = cpu_now_sec();
    float *ep = malloc((size_t)te * m->cfg.joiner_dim * sizeof(float));
    tasr_decoder_project_enc(&m->dec, enc, te, ep);
    double tj1 = cpu_now_sec();
    tasr_token_t *toks = NULL;
    uint32_t steps = 0;
    uint32_t ntok = tasr_decoder_search_ep(&m->dec, ep, te, (uint32_t)li, beam ? beam : 4u, &toks, &steps);
    double td1 = cpu_now_sec();
    tasr_tokens_to_words(&m->cfg, m->dec.pieces, m->dec.n_pieces, (uint32_t)li,
                         toks, ntok, NULL, 0u, 0.0, 0, out_words, out_n);
    free(toks);
    free(ep);
    free(enc);
    st.joiner_enc_ms = (tj1 - tj0) * 1e3;
    st.decode_ms = (td1 - tj1) * 1e3;
    st.total_ms = (td1 - t0) * 1e3;
    st.rtfx = st.total_ms > 0.0 ? (st.audio_sec * 1e3 / st.total_ms) : 0.0;
    st.n_tokens = ntok;
    st.n_decode_steps = steps;
    if (stats) *stats = st;
    return 0;
}
