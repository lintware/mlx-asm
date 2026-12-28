#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../tinyasr.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double m_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t process_rss_bytes(void)
{
    struct mach_task_basic_info info;
    mach_msg_type_number_t cnt = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &cnt) == KERN_SUCCESS) {
        return (uint64_t)info.resident_size;
    }
    return 0;
}

static inline uint16_t m_f32_to_f16(float f)
{
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static inline uint32_t align_up(uint32_t v, uint32_t a)
{
    return (v + a - 1u) & ~(a - 1u);
}

static void softmax_cpu(float *v, uint32_t n)
{
    float mx = v[0];
    for (uint32_t i = 1u; i < n; i++) if (v[i] > mx) mx = v[i];
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++) { v[i] = expf(v[i] - mx); s += v[i]; }
    float inv = (float)(1.0 / s);
    for (uint32_t i = 0; i < n; i++) v[i] *= inv;
}

static void transpose_f32(const float *src, uint32_t rows, uint32_t cols, float *dst)
{
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
        }
    }
}

typedef struct {
    id<MTLBuffer> w;
    id<MTLBuffer> s;
    id<MTLBuffer> bias;
    uint32_t N;
    uint32_t K;
    uint32_t Kp;
    int is_q4;
    int has_bias;
} m_lin_t;

typedef struct {
    m_lin_t in_proj;
    m_lin_t pos;
    m_lin_t ff1_in, ff1_out;
    m_lin_t ff2_in, ff2_out;
    m_lin_t ff3_in, ff3_out;
    m_lin_t nl_in, nl_out;
    m_lin_t sa1_in, sa1_out;
    m_lin_t sa2_in, sa2_out;
    m_lin_t c1_in, c1_out;
    id<MTLBuffer> c1_cw, c1_cb, c1_kw, c1_kb, c1_sc;
    m_lin_t c2_in, c2_out;
    id<MTLBuffer> c2_cw, c2_cb, c2_kw, c2_kb, c2_sc;
    id<MTLBuffer> bn_bias;
    float bn_scale;
    id<MTLBuffer> bypass;
    id<MTLBuffer> bypass_mid;
    uint32_t dim, heads, qd, pd, vd, hid, kernel;
} m_zipf_layer_t;

typedef struct {
    m_zipf_layer_t *layers;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t ds;
    id<MTLBuffer> down_w;
    id<MTLBuffer> combine;
} m_zipf_stack_t;

typedef struct {
    m_lin_t ff1_in, ff1_out;
    float in_norm_scale, in_norm_eps2;
    m_lin_t qkp_in;
    id<MTLBuffer> rel_w_f16;
    m_lin_t vg_in;
    id<MTLBuffer> attn_wm;
    m_lin_t attn_out;
    int has_conv;
    m_lin_t conv_in, conv_out;
    id<MTLBuffer> conv_dw, conv_wm;
    m_lin_t ff2_in, ff2_out;
    float sn_scale, sn_offset, sn_bf, sn_bsum;
    uint32_t dim, heads, qd, pd, vd, kernel;
} m_zap_layer_t;

typedef struct {
    uint32_t ds, dim, n_layers;
    m_lin_t proj;
    m_lin_t proj_t;
    float input_scale;
    float *residual_scales;
    m_zap_layer_t *layers;
} m_zap_stack_t;

typedef struct {
    uint32_t cap_samples;
    uint32_t cap_mel;
    id<MTLBuffer> b_pcm;
    id<MTLBuffer> b_mel;
    id<MTLBuffer> b_c0;
    id<MTLBuffer> b_c1;
    id<MTLBuffer> b_c2_col;
    id<MTLBuffer> b_c2;
    id<MTLBuffer> b_dw;
    id<MTLBuffer> b_pw1;
    id<MTLBuffer> b_pw2;
    id<MTLBuffer> b_x[2];
    id<MTLBuffer> b_orig;
    id<MTLBuffer> b_y;
    id<MTLBuffer> b_y_orig;
    id<MTLBuffer> b_qkp;
    id<MTLBuffer> b_pos;
    id<MTLBuffer> b_wts;
    id<MTLBuffer> b_tmp0;
    id<MTLBuffer> b_tmp1;
    id<MTLBuffer> b_tmp2;
    id<MTLBuffer> b_tmp3;
    id<MTLBuffer> b_tmp4;
    id<MTLBuffer> b_stack_out[TASR_MAX_STACKS];
    id<MTLBuffer> b_full;
    id<MTLBuffer> b_enc_f16;
    id<MTLBuffer> b_enc_f32;
    id<MTLBuffer> b_ep_f32;
    id<MTLBuffer> b_row_ms;
    id<MTLBuffer> b_row_mult;
} m_ws_t;

struct tasr_engine {
    tasr_config_t cfg;
    tasr_engine_opts_t opt;
    tasr_fbank_t fb;
    tasr_decoder_t dec;
    int has_vad;
    tasr_vad_t vad;
    int metal4_active;
    double load_sec;
    uint64_t weights_bytes;
    uint64_t ws_bytes;
    uint64_t peak_rss;
    char dev_name[128];

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLLibrary> m4lib;
    id residency_set;
    id<MTLBuffer> dummy_buf;

    id<MTLComputePipelineState> p_fbank;
    id<MTLComputePipelineState> p_conv3_direct[5];
    id<MTLComputePipelineState> p_im2col_3x3;
    id<MTLComputePipelineState> p_convnext_dw;
    id<MTLComputePipelineState> p_gemm_f16_64[9];
    id<MTLComputePipelineState> p_gemm_f16_32[9];
    id<MTLComputePipelineState> p_gemm_f16_16[9];
    id<MTLComputePipelineState> p_gemm_q4_64[9];
    id<MTLComputePipelineState> p_gemm_q4_32[9];
    id<MTLComputePipelineState> p_gemm_q4_16[9];
    id<MTLComputePipelineState> p_m4_f16_64[9];
    id<MTLComputePipelineState> p_m4_f16_16[9];
    id<MTLComputePipelineState> p_m4_q4_64[9];
    id<MTLComputePipelineState> p_m4_q4_16[9];
    id<MTLComputePipelineState> p_gemm_f32;
    id<MTLComputePipelineState> p_zipf_attn_w;
    id<MTLComputePipelineState> p_zipf_attn_wv;
    id<MTLComputePipelineState> p_zipf_nl_wv;
    id<MTLComputePipelineState> p_zipf_conv_dw;
    id<MTLComputePipelineState> p_zipf_bn_byp;
    id<MTLComputePipelineState> p_zipf_conv_ch;
    id<MTLComputePipelineState> p_zipf_down;
    id<MTLComputePipelineState> p_zipf_up_byp;
    id<MTLComputePipelineState> p_zipf_copy_sl;
    id<MTLComputePipelineState> p_f16_f32;
    id<MTLComputePipelineState> p_zap_pad;
    id<MTLComputePipelineState> p_zap_rms;
    id<MTLComputePipelineState> p_zap_vg_wm;
    id<MTLComputePipelineState> p_zap_attn_sc;
    id<MTLComputePipelineState> p_zap_attn_wv;
    id<MTLComputePipelineState> p_zap_conv_cs;
    id<MTLComputePipelineState> p_zap_conv_dw;
    id<MTLComputePipelineState> p_zap_byp_ms;
    id<MTLComputePipelineState> p_zap_sn_mult;
    id<MTLComputePipelineState> p_zap_sn_app;
    id<MTLComputePipelineState> p_zap_out_rms;

    id<MTLBuffer> fb_win, fb_tw_re, fb_tw_im, fb_mfirst, fb_mlen, fb_moff, fb_mw;
    id<MTLBuffer> lang_vec_buf[TASR_MAX_LANGS];

    id<MTLBuffer> emb_c0_w, emb_c0_b, emb_c1_w, emb_c1_b;
    uint32_t emb_c0_cout, emb_c1_cout;
    m_lin_t emb_c2, emb_pw1, emb_pw2, emb_out;
    id<MTLBuffer> emb_dw_w, emb_dw_b;
    id<MTLBuffer> emb_bn_bias;
    float emb_bn_scale;

    m_zipf_stack_t zipf_stacks[TASR_MAX_STACKS];
    id<MTLBuffer> zipf_out_down;
    uint32_t zipf_out_ds;
    id<MTLBuffer> rel_pe_table;
    uint32_t rel_pe_max_t;

    m_zap_stack_t zap_stacks[TASR_MAX_STACKS];
    float zap_out_scale, zap_out_eps2;
    id<MTLBuffer> ang_basis_table;
    uint32_t ang_basis_max_t;

    m_lin_t jenc_gpu;
    m_ws_t ws;
};

static void m_residency_add(tasr_engine_t *eng, id<MTLBuffer> buf)
{
    if (!buf || !eng->residency_set) return;
    if (@available(macOS 15.0, *)) {
        [(id<MTLResidencySet>)eng->residency_set addAllocation:buf];
    }
}

static void m_residency_remove(tasr_engine_t *eng, id<MTLBuffer> buf)
{
    if (!buf || !eng->residency_set) return;
    if (@available(macOS 15.0, *)) {
        [(id<MTLResidencySet>)eng->residency_set removeAllocation:buf];
    }
}

static void m_residency_commit(tasr_engine_t *eng)
{
    if (!eng->residency_set) return;
    if (@available(macOS 15.0, *)) {
        [(id<MTLResidencySet>)eng->residency_set commit];
    }
}

static id<MTLBuffer> m_alloc(tasr_engine_t *eng, size_t bytes, uint64_t *counter)
{
    if (bytes < 64u) bytes = 64u;
    id<MTLBuffer> b = [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b) {
        if (counter) *counter += (uint64_t)[b length];
        m_residency_add(eng, b);
    }
    return b;
}

static id<MTLBuffer> m_buf_f32(tasr_engine_t *eng, const float *src, size_t n)
{
    id<MTLBuffer> b = m_alloc(eng, n * sizeof(float), &eng->weights_bytes);
    if (b && src && n > 0u) memcpy([b contents], src, n * sizeof(float));
    return b;
}

static id<MTLBuffer> m_buf_u32(tasr_engine_t *eng, const uint32_t *src, size_t n)
{
    id<MTLBuffer> b = m_alloc(eng, n * sizeof(uint32_t), &eng->weights_bytes);
    if (b && src && n > 0u) memcpy([b contents], src, n * sizeof(uint32_t));
    return b;
}

static id<MTLComputePipelineState> m_make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "tinyasr: missing kernel %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "tinyasr: pso %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static id<MTLComputePipelineState> m_make_pso_ep(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, uint32_t ep)
{
    NSError *err = nil;
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    [fc setConstantValue:&ep type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) {
        fprintf(stderr, "tinyasr: missing kernel %s(ep=%u): %s\n",
                [name UTF8String], ep, err ? [[err localizedDescription] UTF8String] : "");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "tinyasr: pso %s(ep=%u) failed: %s\n",
                [name UTF8String], ep, [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static NSString *m_load_shader_source(const char *rel_path)
{
    NSError *err = nil;
    NSString *p1 = [NSString stringWithUTF8String:rel_path];
    NSString *src = [NSString stringWithContentsOfFile:p1 encoding:NSUTF8StringEncoding error:&err];
    if (src) return src;
    const char *dir = getenv("TASR_SHADER_DIR");
    if (dir) {
        const char *base = strrchr(rel_path, '/');
        base = base ? base + 1 : rel_path;
        NSString *p2 = [NSString stringWithFormat:@"%s/%s", dir, base];
        src = [NSString stringWithContentsOfFile:p2 encoding:NSUTF8StringEncoding error:&err];
        if (src) return src;
    }
    return nil;
}

static int m_m4_probe(id<MTLDevice> dev, id<MTLLibrary> lib)
{
    id<MTLComputePipelineState> p = m_make_pso(dev, lib, @"tasr_m4_layout_probe");
    if (!p) return 0;
    id<MTLBuffer> out = [dev newBufferWithLength:32 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    memset([out contents], 0xff, 32 * sizeof(uint32_t));
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] != MTLCommandBufferStatusCompleted) return 0;
    const uint32_t *res = (const uint32_t *)[out contents];
    for (int i = 0; i < 32; i++) if (res[i] != 0u) return 0;
    return 1;
}

static id<MTLLibrary> m_try_load_metal4(id<MTLDevice> dev, tasr_metal4_mode_t mode)
{
    if (mode == TASR_M4_OFF) return nil;
    const MTLGPUFamily na_family = (MTLGPUFamily)1010;
    const MTLLanguageVersion metal4 = (MTLLanguageVersion)(4 << 16);
    if (@available(macOS 26.0, *)) {
        if (mode == TASR_M4_AUTO && ![dev supportsFamily:na_family]) return nil;
        NSString *src = m_load_shader_source("src/metal/tinyasr_metal4.metal");
        if (!src) return nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = metal4;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            if (mode == TASR_M4_ON) {
                fprintf(stderr, "tinyasr: Metal 4 compile failed, falling back to Metal 3: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
            return nil;
        }
        if (!m_m4_probe(dev, lib)) {
            fprintf(stderr, "tinyasr: Metal 4 layout probe failed, falling back to Metal 3\n");
            return nil;
        }
        return lib;
    }
    if (mode == TASR_M4_ON) {
        fprintf(stderr, "tinyasr: Metal 4 requires macOS 26+, falling back to Metal 3\n");
    }
    return nil;
}

static void m_clear_lin(m_lin_t *l)
{
    l->w = nil;
    l->s = nil;
    l->bias = nil;
    l->N = 0;
    l->K = 0;
    l->Kp = 0;
    l->is_q4 = 0;
    l->has_bias = 0;
}

static int m_load_lin_ex(tasr_engine_t *eng, const tasr_tzf_t *tzf, const char *prefix,
                         int has_bias, uint32_t exp_n, uint32_t exp_k, float w_scale,
                         int allow_q4, m_lin_t *out)
{
    m_clear_lin(out);
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    const tasr_tensor_meta_t *tw = tasr_tzf_find(tzf, wn);
    if (!tw || tw->ndim < 1u) { fprintf(stderr, "tinyasr: missing %s\n", wn); return -1; }
    uint32_t N = tw->dims[0];
    size_t nelem = 1u;
    for (uint8_t d = 0; d < tw->ndim; d++) nelem *= tw->dims[d];
    uint32_t K = (uint32_t)(nelem / N);
    if ((exp_n != 0u && N != exp_n) || (exp_k != 0u && K != exp_k)) {
        fprintf(stderr, "tinyasr: shape mismatch for %s (%u x %u vs %u x %u)\n", wn, N, K, exp_n, exp_k);
        return -1;
    }
    out->N = N;
    out->K = K;
    out->has_bias = has_bias;
    if (has_bias) {
        snprintf(bn, sizeof(bn), "%s.bias", prefix);
        float *b = malloc(N * sizeof(float));
        if (!b || tasr_tzf_read_f32(tzf, bn, b, N) != 0) { free(b); return -1; }
        out->bias = m_buf_f32(eng, b, N);
        free(b);
    } else {
        out->bias = eng->dummy_buf;
    }

    int want_q4 = allow_q4 && (eng->opt.weight_mode == TASR_W_Q4) &&
                  tw->is_int && tw->bits == 4u && tw->group == 64u && (tw->row_padded % 64u) == 0u;
    if (want_q4) {
        uint32_t Kp = tw->row_padded;
        out->Kp = Kp;
        out->is_q4 = 1;
        out->w = m_alloc(eng, (size_t)N * (Kp >> 1), &eng->weights_bytes);
        memcpy([out->w contents], tzf->buf + tw->raw_off, (size_t)N * (Kp >> 1));
        uint32_t ng = Kp >> 6;
        out->s = m_alloc(eng, (size_t)N * ng * 2u, &eng->weights_bytes);
        uint16_t *sdst = (uint16_t *)[out->s contents];
        const uint8_t *ssrc = tzf->buf + tw->scale_off;
        for (size_t i = 0; i < (size_t)N * ng; i++) {
            float sv;
            if (tw->scale_f16) {
                uint16_t h;
                memcpy(&h, ssrc + i * 2u, 2u);
                sv = tasr_f16_to_f32(h);
            } else {
                memcpy(&sv, ssrc + i * 4u, 4u);
            }
            sdst[i] = m_f32_to_f16(sv * w_scale);
        }
        return 0;
    }

    uint32_t Kp = align_up(K, 32u);
    out->Kp = Kp;
    out->is_q4 = 0;
    out->w = m_alloc(eng, (size_t)N * Kp * 2u, &eng->weights_bytes);
    uint16_t *dst = (uint16_t *)[out->w contents];
    memset(dst, 0, (size_t)N * Kp * 2u);
    float *wf = malloc((size_t)N * K * sizeof(float));
    if (!wf || tasr_tzf_read_f32(tzf, wn, wf, (size_t)N * K) != 0) { free(wf); return -1; }
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        uint16_t *dr = dst + r * Kp;
        const float *sr = wf + r * K;
        if (w_scale == 1.0f) {
            for (uint32_t c = 0; c < K; c++) dr[c] = m_f32_to_f16(sr[c]);
        } else {
            for (uint32_t c = 0; c < K; c++) dr[c] = m_f32_to_f16(sr[c] * w_scale);
        }
    });
    free(wf);
    return 0;
}

static int m_load_lin(tasr_engine_t *eng, const tasr_tzf_t *tzf, const char *prefix,
                      int has_bias, uint32_t exp_n, uint32_t exp_k, float w_scale, m_lin_t *out)
{
    return m_load_lin_ex(eng, tzf, prefix, has_bias, exp_n, exp_k, w_scale, 1, out);
}

static int m_load_conv_ohwi_f16(tasr_engine_t *eng, const tasr_tzf_t *tzf, const char *prefix,
                                uint32_t cout, uint32_t cin,
                                id<MTLBuffer> __strong *out_w, id<MTLBuffer> __strong *out_b)
{
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.bias", prefix);
    uint32_t kk = 9u * cin;
    float *raw = malloc((size_t)cout * kk * sizeof(float));
    float *bias = malloc(cout * sizeof(float));
    if (!raw || !bias || tasr_tzf_read_f32(tzf, wn, raw, (size_t)cout * kk) != 0 ||
        tasr_tzf_read_f32(tzf, bn, bias, cout) != 0) {
        free(raw); free(bias); return -1;
    }
    *out_w = m_alloc(eng, (size_t)cout * kk * 2u, &eng->weights_bytes);
    uint16_t *dst = (uint16_t *)[*out_w contents];
    for (uint32_t j = 0; j < cout; j++) {
        for (uint32_t p = 0; p < kk; p++) {
            uint32_t sp = (p % cin) * 9u + (p / cin);
            dst[(size_t)j * kk + p] = m_f32_to_f16(raw[(size_t)j * kk + sp]);
        }
    }
    *out_b = m_buf_f32(eng, bias, cout);
    free(raw);
    free(bias);
    return 0;
}

static int m_load_conv_lin(tasr_engine_t *eng, const tasr_tzf_t *tzf, const char *prefix,
                           uint32_t cout, uint32_t cin, m_lin_t *out)
{
    m_clear_lin(out);
    char wn[256], bn[256];
    snprintf(wn, sizeof(wn), "%s.weight", prefix);
    snprintf(bn, sizeof(bn), "%s.bias", prefix);
    uint32_t kk = 9u * cin;
    uint32_t Kp = align_up(kk, 32u);
    float *raw = malloc((size_t)cout * kk * sizeof(float));
    float *bias = malloc(cout * sizeof(float));
    if (!raw || !bias || tasr_tzf_read_f32(tzf, wn, raw, (size_t)cout * kk) != 0 ||
        tasr_tzf_read_f32(tzf, bn, bias, cout) != 0) {
        free(raw); free(bias); return -1;
    }
    out->N = cout;
    out->K = kk;
    out->Kp = Kp;
    out->is_q4 = 0;
    out->has_bias = 1;
    out->w = m_alloc(eng, (size_t)cout * Kp * 2u, &eng->weights_bytes);
    uint16_t *dst = (uint16_t *)[out->w contents];
    memset(dst, 0, (size_t)cout * Kp * 2u);
    for (uint32_t j = 0; j < cout; j++) {
        for (uint32_t p = 0; p < kk; p++) {
            uint32_t sp = (p % cin) * 9u + (p / cin);
            dst[(size_t)j * Kp + p] = m_f32_to_f16(raw[(size_t)j * kk + sp]);
        }
    }
    out->bias = m_buf_f32(eng, bias, cout);
    free(raw);
    free(bias);
    return 0;
}

static void m_build_rel_pe_table(tasr_engine_t *eng, uint32_t max_t)
{
    if (eng->rel_pe_table && eng->rel_pe_max_t >= max_t) return;
    if (eng->rel_pe_table) m_residency_remove(eng, eng->rel_pe_table);
    uint32_t pd = eng->cfg.pos_dim;
    uint32_t n = 2u * max_t + 1u;
    eng->rel_pe_table = m_alloc(eng, (size_t)n * pd * 2u, &eng->weights_bytes);
    eng->rel_pe_max_t = max_t;
    uint16_t *dst = (uint16_t *)[eng->rel_pe_table contents];
    double cl = sqrt((double)pd);
    double ls = (double)pd / (2.0 * M_PI);
    for (uint32_t idx = 0; idx < n; idx++) {
        double v = (double)idx - (double)max_t;
        double sgn = v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
        double xc = cl * sgn * (log(fabs(v) + cl) - log(cl));
        double a = atan(xc / ls);
        uint16_t *row = dst + (size_t)idx * pd;
        for (uint32_t f = 0; f < pd / 2u; f++) {
            row[2u * f] = m_f32_to_f16((float)cos(a * (double)(f + 1u)));
            row[2u * f + 1u] = m_f32_to_f16((float)sin(a * (double)(f + 1u)));
        }
        row[pd - 1u] = m_f32_to_f16(1.0f);
    }
}

static void m_build_ang_basis_table(tasr_engine_t *eng, uint32_t max_t)
{
    if (eng->ang_basis_table && eng->ang_basis_max_t >= max_t) return;
    if (eng->ang_basis_table) m_residency_remove(eng, eng->ang_basis_table);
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
    uint32_t nf2 = 2u * TASR_ZAP_NUM_FREQS;
    uint32_t n = 2u * max_t + 1u;
    eng->ang_basis_table = m_alloc(eng, (size_t)n * nf2 * 2u, &eng->weights_bytes);
    eng->ang_basis_max_t = max_t;
    uint16_t *dst = (uint16_t *)[eng->ang_basis_table contents];
    memset(dst, 0, (size_t)n * nf2 * 2u);
    for (uint32_t k = 0; k < TASR_ZAP_NUM_FREQS; k++) {
        dst[(size_t)max_t * nf2 + k] = m_f32_to_f16(1.0f);
    }
    for (uint32_t d = 1u; d <= max_t; d++) {
        double dt = (double)d, t2 = dt * dt;
        uint16_t *pr = dst + (size_t)(max_t + d) * nf2;
        uint16_t *nr = dst + (size_t)(max_t - d) * nf2;
        for (uint32_t k = 0; k < TASR_ZAP_NUM_FREQS; k++) {
            double c = freqs[k], ang = c * dt, ar = (c - wr[k]) * dt, al = (c + wl[k]) * dt;
            double isf = 1.0 / sf[k];
            float re = (float)(((cos(ang) - cos(ar)) / (wr[k] * t2) + (cos(ang) - cos(al)) / (wl[k] * t2)) * isf);
            float im = (float)(((sin(ang) - sin(ar)) / (wr[k] * t2) + (sin(ang) - sin(al)) / (wl[k] * t2)) * isf);
            pr[k] = m_f32_to_f16(re); pr[TASR_ZAP_NUM_FREQS + k] = m_f32_to_f16(im);
            nr[k] = m_f32_to_f16(re); nr[TASR_ZAP_NUM_FREQS + k] = m_f32_to_f16(-im);
        }
    }
}

static void m_free_workspace(tasr_engine_t *eng)
{
    m_ws_t *w = &eng->ws;
    id<MTLBuffer> bufs[] = {
        w->b_pcm, w->b_mel, w->b_c0, w->b_c1, w->b_c2_col, w->b_c2, w->b_dw, w->b_pw1, w->b_pw2,
        w->b_x[0], w->b_x[1], w->b_orig, w->b_y, w->b_y_orig, w->b_qkp, w->b_pos, w->b_wts,
        w->b_tmp0, w->b_tmp1, w->b_tmp2, w->b_tmp3, w->b_tmp4, w->b_full,
        w->b_enc_f16, w->b_enc_f32, w->b_ep_f32, w->b_row_ms, w->b_row_mult
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) m_residency_remove(eng, bufs[i]);
    for (uint32_t s = 0; s < TASR_MAX_STACKS; s++) {
        m_residency_remove(eng, w->b_stack_out[s]);
        w->b_stack_out[s] = nil;
    }
    w->b_pcm = nil; w->b_mel = nil; w->b_c0 = nil; w->b_c1 = nil; w->b_c2_col = nil;
    w->b_c2 = nil; w->b_dw = nil; w->b_pw1 = nil; w->b_pw2 = nil;
    w->b_x[0] = nil; w->b_x[1] = nil; w->b_orig = nil; w->b_y = nil; w->b_y_orig = nil;
    w->b_qkp = nil; w->b_pos = nil; w->b_wts = nil;
    w->b_tmp0 = nil; w->b_tmp1 = nil; w->b_tmp2 = nil; w->b_tmp3 = nil; w->b_tmp4 = nil;
    w->b_full = nil; w->b_enc_f16 = nil; w->b_enc_f32 = nil; w->b_ep_f32 = nil;
    w->b_row_ms = nil; w->b_row_mult = nil;
    w->cap_samples = 0;
    w->cap_mel = 0;
    eng->ws_bytes = 0;
}

static void m_ensure_workspace(tasr_engine_t *eng, uint32_t n_samples, uint32_t t_mel)
{
    m_ws_t *w = &eng->ws;
    if (w->cap_samples >= n_samples && w->cap_mel >= t_mel) return;
    m_free_workspace(eng);
    uint32_t cs = n_samples > 384000u ? align_up(n_samples, 16384u) : 384000u;
    uint32_t cm = t_mel > 2400u ? align_up(t_mel, 256u) : 2400u;
    w->cap_samples = cs;
    w->cap_mel = cm;

    uint32_t tc = (cm / 2u) + 16u;
    uint32_t max_d = eng->cfg.enc_dim;
    uint32_t max_ff = 2048u;
    uint32_t max_h = 8u;
    for (uint32_t s = 0; s < eng->cfg.n_stacks; s++) {
        if (eng->cfg.encoder_dim[s] > max_d) max_d = eng->cfg.encoder_dim[s];
        if (eng->cfg.num_heads[s] > max_h) max_h = eng->cfg.num_heads[s];
    }
    uint32_t c0_out = (eng->cfg.arch == TASR_ARCH_ZAPFORMER) ? 16u : 8u;
    uint32_t c1_out = (eng->cfg.arch == TASR_ARCH_ZAPFORMER) ? 64u : 32u;

    w->b_pcm = m_alloc(eng, (size_t)cs * sizeof(float), &eng->ws_bytes);
    w->b_mel = m_alloc(eng, (size_t)cm * TASR_FBANK_BINS * 2u, &eng->ws_bytes);
    w->b_c0 = m_alloc(eng, (size_t)cm * 80u * c0_out * 2u, &eng->ws_bytes);
    w->b_c1 = m_alloc(eng, (size_t)tc * 39u * c1_out * 2u, &eng->ws_bytes);
    w->b_c2_col = m_alloc(eng, (size_t)tc * TASR_FW * 9u * c1_out * 2u, &eng->ws_bytes);
    w->b_c2 = m_alloc(eng, (size_t)tc * TASR_FW * TASR_C3 * 2u, &eng->ws_bytes);
    w->b_dw = m_alloc(eng, (size_t)tc * TASR_FW * TASR_C3 * 2u, &eng->ws_bytes);
    w->b_pw1 = m_alloc(eng, (size_t)tc * TASR_FW * eng->emb_pw1.N * 2u, &eng->ws_bytes);
    w->b_pw2 = m_alloc(eng, (size_t)tc * TASR_FW * TASR_C3 * 2u, &eng->ws_bytes);

    w->b_x[0] = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_x[1] = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_orig = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_y = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_y_orig = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_qkp = m_alloc(eng, (size_t)tc * 1024u * 2u, &eng->ws_bytes);
    w->b_pos = m_alloc(eng, (size_t)(2u * tc) * 64u * 2u, &eng->ws_bytes);
    w->b_wts = m_alloc(eng, (size_t)max_h * tc * tc * 2u, &eng->ws_bytes);
    w->b_tmp0 = m_alloc(eng, (size_t)tc * max_ff * 2u, &eng->ws_bytes);
    w->b_tmp1 = m_alloc(eng, (size_t)tc * max_d * 3u * 2u, &eng->ws_bytes);
    w->b_tmp2 = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_tmp3 = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);
    w->b_tmp4 = m_alloc(eng, (size_t)tc * max_d * 2u, &eng->ws_bytes);

    if (eng->cfg.arch == TASR_ARCH_ZIPFORMER2) {
        for (uint32_t s = 0; s < eng->cfg.n_stacks; s++) {
            w->b_stack_out[s] = m_alloc(eng, (size_t)tc * eng->cfg.encoder_dim[s] * 2u, &eng->ws_bytes);
        }
        w->b_full = m_alloc(eng, (size_t)tc * eng->cfg.enc_dim * 2u, &eng->ws_bytes);
    }
    uint32_t te_cap = (tc + 1u) / 2u + 8u;
    w->b_enc_f16 = m_alloc(eng, (size_t)te_cap * eng->cfg.enc_dim * 2u, &eng->ws_bytes);
    w->b_enc_f32 = m_alloc(eng, (size_t)te_cap * eng->cfg.enc_dim * sizeof(float), &eng->ws_bytes);
    w->b_ep_f32 = m_alloc(eng, (size_t)te_cap * eng->cfg.joiner_dim * sizeof(float), &eng->ws_bytes);
    w->b_row_ms = m_alloc(eng, (size_t)tc * sizeof(float), &eng->ws_bytes);
    w->b_row_mult = m_alloc(eng, (size_t)tc * sizeof(float), &eng->ws_bytes);

    if (eng->cfg.arch == TASR_ARCH_ZIPFORMER2 && tc > eng->rel_pe_max_t) m_build_rel_pe_table(eng, tc + 256u);
    if (eng->cfg.arch == TASR_ARCH_ZAPFORMER && tc > eng->ang_basis_max_t) m_build_ang_basis_table(eng, tc + 256u);
    m_residency_commit(eng);
}

static int load_zipf_conv_m(tasr_engine_t *eng, const tasr_tzf_t *tzf, const char *p, uint32_t dim, uint32_t kernel,
                            m_lin_t *in_l, m_lin_t *out_l, id<MTLBuffer> __strong *cw, id<MTLBuffer> __strong *cb,
                            id<MTLBuffer> __strong *kw, id<MTLBuffer> __strong *kb, id<MTLBuffer> __strong *sc)
{
    char n[256];
    uint32_t half = kernel / 2u + 1u;
    snprintf(n, sizeof(n), "%s.in_proj", p);
    if (m_load_lin(eng, tzf, n, 1, 2u * dim, dim, 1.0f, in_l) != 0) return -1;
    snprintf(n, sizeof(n), "%s.out_proj", p);
    if (m_load_lin(eng, tzf, n, 1, dim, dim, 1.0f, out_l) != 0) return -1;

    float *tmp = malloc((size_t)2u * dim * kernel * sizeof(float));
    float *tr = malloc((size_t)2u * dim * kernel * sizeof(float));

    snprintf(n, sizeof(n), "%s.depthwise_conv.causal_conv.weight", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, (size_t)dim * half) != 0) { free(tmp); free(tr); return -1; }
    transpose_f32(tmp, dim, half, tr);
    *cw = m_buf_f32(eng, tr, (size_t)half * dim);
    snprintf(n, sizeof(n), "%s.depthwise_conv.causal_conv.bias", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, dim) != 0) { free(tmp); free(tr); return -1; }
    *cb = m_buf_f32(eng, tmp, dim);

    snprintf(n, sizeof(n), "%s.depthwise_conv.chunkwise_conv.weight", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, (size_t)dim * kernel) != 0) { free(tmp); free(tr); return -1; }
    transpose_f32(tmp, dim, kernel, tr);
    *kw = m_buf_f32(eng, tr, (size_t)kernel * dim);
    snprintf(n, sizeof(n), "%s.depthwise_conv.chunkwise_conv.bias", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, dim) != 0) { free(tmp); free(tr); return -1; }
    *kb = m_buf_f32(eng, tmp, dim);

    snprintf(n, sizeof(n), "%s.depthwise_conv.chunkwise_conv_scale", p);
    if (tasr_tzf_read_f32(tzf, n, tmp, (size_t)2u * dim * kernel) != 0) { free(tmp); free(tr); return -1; }
    transpose_f32(tmp, dim, kernel, tr);
    transpose_f32(tmp + (size_t)dim * kernel, dim, kernel, tr + (size_t)kernel * dim);
    *sc = m_buf_f32(eng, tr, (size_t)2u * kernel * dim);
    free(tmp);
    free(tr);
    return 0;
}

tasr_engine_t *tasr_engine_open(const char *model_path, const char *vad_path,
                                const tasr_engine_opts_t *opt_in)
{
    double t0 = m_now_sec();
    tasr_tzf_t tzf;
    if (tasr_tzf_open(model_path, &tzf) != 0) {
        fprintf(stderr, "tinyasr: cannot open model %s\n", model_path);
        return NULL;
    }
    tasr_engine_t *eng = calloc(1, sizeof(*eng));
    if (!eng) { tasr_tzf_close(&tzf); return NULL; }
    if (opt_in) eng->opt = *opt_in;
    else tasr_engine_opts_defaults(&eng->opt);
    if (eng->opt.weight_mode == TASR_W_AUTO) eng->opt.weight_mode = TASR_W_Q4;

    if (tasr_tzf_parse_config(&tzf, &eng->cfg) != 0) {
        fprintf(stderr, "tinyasr: invalid model config\n");
        tasr_tzf_close(&tzf); free(eng); return NULL;
    }

    tasr_fbank_init(&eng->fb);
    if (tasr_decoder_load(&tzf, &eng->cfg, eng->opt.dec_mode, &eng->dec) != 0) {
        fprintf(stderr, "tinyasr: failed to load decoder\n");
        tasr_tzf_close(&tzf); tasr_engine_close(eng); return NULL;
    }
    if (vad_path && vad_path[0]) {
        if (tasr_vad_load_file(vad_path, &eng->vad) != 0) {
            fprintf(stderr, "tinyasr: failed to load VAD %s\n", vad_path);
            tasr_tzf_close(&tzf); tasr_engine_close(eng); return NULL;
        }
        eng->has_vad = 1;
    }

    eng->dev = MTLCreateSystemDefaultDevice();
    if (!eng->dev) { tasr_tzf_close(&tzf); tasr_engine_close(eng); return NULL; }
    snprintf(eng->dev_name, sizeof(eng->dev_name), "%s", [[eng->dev name] UTF8String]);
    eng->queue = [eng->dev newCommandQueue];

    if (eng->opt.use_residency) {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = 1024;
            NSError *rerr = nil;
            id<MTLResidencySet> rset = [eng->dev newResidencySetWithDescriptor:desc error:&rerr];
            if (rset) {
                [rset requestResidency];
                [eng->queue addResidencySet:rset];
                eng->residency_set = rset;
            }
        }
    }

    eng->dummy_buf = m_alloc(eng, 64u, &eng->weights_bytes);
    memset([eng->dummy_buf contents], 0, 64u);

    NSString *src = m_load_shader_source("src/metal/tinyasr.metal");
    if (!src) {
        fprintf(stderr, "tinyasr: cannot read src/metal/tinyasr.metal\n");
        tasr_tzf_close(&tzf); tasr_engine_close(eng); return NULL;
    }
    MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
    copts.mathMode = MTLMathModeFast;
    NSError *err = nil;
    eng->lib = [eng->dev newLibraryWithSource:src options:copts error:&err];
    if (!eng->lib) {
        fprintf(stderr, "tinyasr: Metal 3 compile error: %s\n", [[err localizedDescription] UTF8String]);
        tasr_tzf_close(&tzf); tasr_engine_close(eng); return NULL;
    }

    eng->p_fbank = m_make_pso(eng->dev, eng->lib, @"tasr_fbank_f32_to_f16");
    for (uint32_t ep = 0; ep < 5u; ep++) {
        eng->p_conv3_direct[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_conv2d_3x3_direct", ep);
    }
    eng->p_im2col_3x3 = m_make_pso(eng->dev, eng->lib, @"tasr_im2col_3x3");
    eng->p_convnext_dw = m_make_pso(eng->dev, eng->lib, @"tasr_convnext_dw7x7");
    for (uint32_t ep = 0; ep < 9u; ep++) {
        eng->p_gemm_f16_64[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_gemm_f16_64x64", ep);
        eng->p_gemm_f16_32[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_gemm_f16_32x32", ep);
        eng->p_gemm_f16_16[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_gemm_f16_16x32", ep);
        eng->p_gemm_q4_64[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_gemm_q4_64x64", ep);
        eng->p_gemm_q4_32[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_gemm_q4_32x32", ep);
        eng->p_gemm_q4_16[ep] = m_make_pso_ep(eng->dev, eng->lib, @"tasr_gemm_q4_16x32", ep);
    }
    eng->p_gemm_f32 = m_make_pso(eng->dev, eng->lib, @"tasr_gemm_f16_to_f32_32x32");
    eng->p_zipf_attn_w = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_attn_weights");
    eng->p_zipf_attn_wv = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_attn_wv");
    eng->p_zipf_nl_wv = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_nonlin_wv_gate");
    eng->p_zipf_conv_dw = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_glu_conv_dw_swooshr");
    eng->p_zipf_bn_byp = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_biasnorm_bypass");
    eng->p_zipf_conv_ch = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_convert_channels");
    eng->p_zipf_down = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_downsample");
    eng->p_zipf_up_byp = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_upsample_bypass");
    eng->p_zipf_copy_sl = m_make_pso(eng->dev, eng->lib, @"tasr_zipf_copy_slice");
    eng->p_f16_f32 = m_make_pso(eng->dev, eng->lib, @"tasr_f16_to_f32");
    eng->p_zap_pad = m_make_pso(eng->dev, eng->lib, @"tasr_zap_pad_lang_scale");
    eng->p_zap_rms = m_make_pso(eng->dev, eng->lib, @"tasr_zap_rmsnorm");
    eng->p_zap_vg_wm = m_make_pso(eng->dev, eng->lib, @"tasr_zap_vg_gate_wm");
    eng->p_zap_attn_sc = m_make_pso(eng->dev, eng->lib, @"tasr_zap_attn_scores");
    eng->p_zap_attn_wv = m_make_pso(eng->dev, eng->lib, @"tasr_zap_attn_wv_gate");
    eng->p_zap_conv_cs = m_make_pso(eng->dev, eng->lib, @"tasr_zap_conv_cumsum");
    eng->p_zap_conv_dw = m_make_pso(eng->dev, eng->lib, @"tasr_zap_conv_dw_silu");
    eng->p_zap_byp_ms = m_make_pso(eng->dev, eng->lib, @"tasr_zap_bypass_ms");
    eng->p_zap_sn_mult = m_make_pso(eng->dev, eng->lib, @"tasr_zap_seqnorm_mults");
    eng->p_zap_sn_app = m_make_pso(eng->dev, eng->lib, @"tasr_zap_apply_seqnorm_bypass");
    eng->p_zap_out_rms = m_make_pso(eng->dev, eng->lib, @"tasr_zap_rmsnorm_to_f32");

    eng->m4lib = m_try_load_metal4(eng->dev, eng->opt.metal4_mode);
    if (eng->m4lib) {
        int ok = 1;
        for (uint32_t ep = 0; ep < 9u; ep++) {
            eng->p_m4_f16_64[ep] = m_make_pso_ep(eng->dev, eng->m4lib, @"tasr_m4_gemm_f16_64x32", ep);
            eng->p_m4_f16_16[ep] = m_make_pso_ep(eng->dev, eng->m4lib, @"tasr_m4_gemm_f16_16x32", ep);
            eng->p_m4_q4_64[ep] = m_make_pso_ep(eng->dev, eng->m4lib, @"tasr_m4_gemm_q4_64x32", ep);
            eng->p_m4_q4_16[ep] = m_make_pso_ep(eng->dev, eng->m4lib, @"tasr_m4_gemm_q4_16x32", ep);
            if (!eng->p_m4_f16_64[ep] || !eng->p_m4_f16_16[ep] || !eng->p_m4_q4_64[ep] || !eng->p_m4_q4_16[ep]) ok = 0;
        }
        eng->metal4_active = ok;
    }

    eng->fb_win = m_buf_f32(eng, eng->fb.window, TASR_FBANK_WIN);
    eng->fb_tw_re = m_buf_f32(eng, eng->fb.tw_re, TASR_FBANK_FFT / 2u);
    eng->fb_tw_im = m_buf_f32(eng, eng->fb.tw_im, TASR_FBANK_FFT / 2u);
    eng->fb_mfirst = m_buf_u32(eng, eng->fb.mel_first, TASR_FBANK_BINS);
    eng->fb_mlen = m_buf_u32(eng, eng->fb.mel_len, TASR_FBANK_BINS);
    eng->fb_moff = m_buf_u32(eng, eng->fb.mel_off, TASR_FBANK_BINS);
    eng->fb_mw = m_buf_f32(eng, eng->fb.mel_w, eng->fb.mel_w_total);

    uint32_t d0 = eng->cfg.d0;
    const tasr_tensor_meta_t *tle = tasr_tzf_find(&tzf, "lang_embed.weight");
    if (!tle) goto fail;
    size_t nle = (size_t)tle->dims[0] * tle->dims[1];
    float *ltmp = malloc(nle * sizeof(float));
    tasr_tzf_read_f32(&tzf, "lang_embed.weight", ltmp, nle);
    for (uint32_t k = 0; k < eng->cfg.n_langs; k++) {
        eng->lang_vec_buf[k] = m_buf_f32(eng, ltmp + (size_t)k * d0, d0);
    }
    free(ltmp);

    uint32_t ok_dim = TASR_FW * TASR_C3;
    uint32_t ok_pad = align_up(ok_dim, 32u);
    float *ow_raw = malloc((size_t)d0 * ok_dim * sizeof(float));
    float *ob = malloc(d0 * sizeof(float));
    if (tasr_tzf_read_f32(&tzf, "encoder_embed.out.weight", ow_raw, (size_t)d0 * ok_dim) != 0 ||
        tasr_tzf_read_f32(&tzf, "encoder_embed.out.bias", ob, d0) != 0) {
        free(ow_raw); free(ob); goto fail;
    }
    eng->emb_out.N = d0;
    eng->emb_out.K = ok_dim;
    eng->emb_out.Kp = ok_pad;
    eng->emb_out.is_q4 = 0;
    eng->emb_out.has_bias = 1;
    eng->emb_out.w = m_alloc(eng, (size_t)d0 * ok_pad * 2u, &eng->weights_bytes);
    uint16_t *odst = (uint16_t *)[eng->emb_out.w contents];
    memset(odst, 0, (size_t)d0 * ok_pad * 2u);
    for (uint32_t j = 0; j < d0; j++) {
        for (uint32_t p = 0; p < ok_dim; p++) {
            uint32_t sp = (p % TASR_C3) * TASR_FW + (p / TASR_C3);
            odst[(size_t)j * ok_pad + p] = m_f32_to_f16(ow_raw[(size_t)j * ok_dim + sp]);
        }
    }
    eng->emb_out.bias = m_buf_f32(eng, ob, d0);
    free(ow_raw);
    free(ob);

    float *dw_raw = malloc((size_t)TASR_C3 * 49u * sizeof(float));
    float *dw_tr = malloc((size_t)49u * TASR_C3 * sizeof(float));
    float *dw_b = malloc(TASR_C3 * sizeof(float));
    tasr_tzf_read_f32(&tzf, "encoder_embed.convnext.depthwise_conv.weight", dw_raw, (size_t)TASR_C3 * 49u);
    transpose_f32(dw_raw, TASR_C3, 49u, dw_tr);
    tasr_tzf_read_f32(&tzf, "encoder_embed.convnext.depthwise_conv.bias", dw_b, TASR_C3);
    eng->emb_dw_w = m_buf_f32(eng, dw_tr, 49u * TASR_C3);
    eng->emb_dw_b = m_buf_f32(eng, dw_b, TASR_C3);
    free(dw_raw); free(dw_tr); free(dw_b);

    if (m_load_lin(eng, &tzf, "encoder_embed.convnext.pointwise_conv1", 1, 0u, TASR_C3, 1.0f, &eng->emb_pw1) != 0) goto fail;
    if (m_load_lin(eng, &tzf, "encoder_embed.convnext.pointwise_conv2", 1, TASR_C3, eng->emb_pw1.N, 1.0f, &eng->emb_pw2) != 0) goto fail;

    if (m_load_lin_ex(eng, &tzf, "joiner.encoder_proj", 1, eng->cfg.joiner_dim, eng->cfg.enc_dim, 1.0f, 0, &eng->jenc_gpu) != 0) goto fail;

    if (eng->cfg.arch == TASR_ARCH_ZIPFORMER2) {
        eng->emb_c0_cout = 8u;
        eng->emb_c1_cout = 32u;
        if (m_load_conv_ohwi_f16(eng, &tzf, "encoder_embed.conv.0", 8u, 1u, &eng->emb_c0_w, &eng->emb_c0_b) != 0) goto fail;
        if (m_load_conv_ohwi_f16(eng, &tzf, "encoder_embed.conv.4", 32u, 8u, &eng->emb_c1_w, &eng->emb_c1_b) != 0) goto fail;
        if (m_load_conv_lin(eng, &tzf, "encoder_embed.conv.7", TASR_C3, 32u, &eng->emb_c2) != 0) goto fail;
        float *bnb = malloc(d0 * sizeof(float));
        float ls = 0.0f;
        tasr_tzf_read_f32(&tzf, "encoder_embed.out_norm.bias", bnb, d0);
        tasr_tzf_read_f32(&tzf, "encoder_embed.out_norm.log_scale", &ls, 1u);
        eng->emb_bn_bias = m_buf_f32(eng, bnb, d0);
        eng->emb_bn_scale = expf(ls);
        free(bnb);

        const tasr_tensor_meta_t *tod = tasr_tzf_find(&tzf, "encoder.downsample_output.bias");
        if (!tod) goto fail;
        eng->zipf_out_ds = tod->dims[0];
        float *odw = malloc(eng->zipf_out_ds * sizeof(float));
        tasr_tzf_read_f32(&tzf, "encoder.downsample_output.bias", odw, eng->zipf_out_ds);
        softmax_cpu(odw, eng->zipf_out_ds);
        eng->zipf_out_down = m_buf_f32(eng, odw, eng->zipf_out_ds);
        free(odw);

        m_build_rel_pe_table(eng, 2048u);

        for (uint32_t s = 0; s < eng->cfg.n_stacks; s++) {
            m_zipf_stack_t *st = &eng->zipf_stacks[s];
            st->dim = eng->cfg.encoder_dim[s];
            st->ds = eng->cfg.ds_factor[s];
            st->n_layers = eng->cfg.num_layers[s];
            st->layers = calloc(st->n_layers, sizeof(m_zipf_layer_t));
            if (st->ds > 1u) {
                char dn[128], cn[128];
                snprintf(dn, sizeof(dn), "encoder.encoders.%u.downsample.bias", s);
                snprintf(cn, sizeof(cn), "encoder.encoders.%u.out_combiner.bypass_scale", s);
                float *dw = malloc(st->ds * sizeof(float));
                float *cb = malloc(st->dim * sizeof(float));
                tasr_tzf_read_f32(&tzf, dn, dw, st->ds);
                softmax_cpu(dw, st->ds);
                tasr_tzf_read_f32(&tzf, cn, cb, st->dim);
                st->down_w = m_buf_f32(eng, dw, st->ds);
                st->combine = m_buf_f32(eng, cb, st->dim);
                free(dw); free(cb);
            }
            for (uint32_t l = 0; l < st->n_layers; l++) {
                m_zipf_layer_t *ly = &st->layers[l];
                ly->dim = st->dim;
                ly->heads = eng->cfg.num_heads[s];
                ly->qd = eng->cfg.qd[s];
                ly->pd = eng->cfg.pd[s];
                ly->hid = 3u * st->dim / 4u;
                ly->kernel = eng->cfg.cnn_kernel[s];
                char base[128], k[256];
                snprintf(base, sizeof(base), "encoder.encoders.%u%s.layers.%u", s, st->ds == 1u ? "" : ".encoder", l);
                snprintf(k, sizeof(k), "%s.self_attn_weights.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 2u * ly->heads * ly->qd + ly->heads * ly->pd, ly->dim, 1.0f, &ly->in_proj) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn_weights.linear_pos", base);
                if (m_load_lin(eng, &tzf, k, 0, ly->heads * ly->pd, eng->cfg.pos_dim, 1.0f, &ly->pos) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward1.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 0u, ly->dim, 1.0f, &ly->ff1_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward1.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->ff1_in.N, 1.0f, &ly->ff1_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward2.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 0u, ly->dim, 1.0f, &ly->ff2_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward2.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->ff2_in.N, 1.0f, &ly->ff2_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward3.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 0u, ly->dim, 1.0f, &ly->ff3_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward3.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->ff3_in.N, 1.0f, &ly->ff3_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.nonlin_attention.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 3u * ly->hid, ly->dim, 1.0f, &ly->nl_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.nonlin_attention.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->hid, 1.0f, &ly->nl_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn1.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 0u, ly->dim, 1.0f, &ly->sa1_in) != 0) goto fail;
                ly->vd = ly->sa1_in.N / ly->heads;
                snprintf(k, sizeof(k), "%s.self_attn1.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->sa1_in.N, 1.0f, &ly->sa1_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn2.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->sa1_in.N, ly->dim, 1.0f, &ly->sa2_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.self_attn2.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->sa2_in.N, 1.0f, &ly->sa2_out) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.conv_module1", base);
                if (load_zipf_conv_m(eng, &tzf, k, ly->dim, ly->kernel, &ly->c1_in, &ly->c1_out,
                                     &ly->c1_cw, &ly->c1_cb, &ly->c1_kw, &ly->c1_kb, &ly->c1_sc) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.conv_module2", base);
                if (load_zipf_conv_m(eng, &tzf, k, ly->dim, ly->kernel, &ly->c2_in, &ly->c2_out,
                                     &ly->c2_cw, &ly->c2_cb, &ly->c2_kw, &ly->c2_kb, &ly->c2_sc) != 0) goto fail;
                float *tmp = malloc(ly->dim * sizeof(float));
                float bn_ls = 0.0f;
                snprintf(k, sizeof(k), "%s.norm.bias", base);
                tasr_tzf_read_f32(&tzf, k, tmp, ly->dim);
                ly->bn_bias = m_buf_f32(eng, tmp, ly->dim);
                snprintf(k, sizeof(k), "%s.norm.log_scale", base);
                tasr_tzf_read_f32(&tzf, k, &bn_ls, 1u);
                ly->bn_scale = expf(bn_ls);
                snprintf(k, sizeof(k), "%s.bypass.bypass_scale", base);
                tasr_tzf_read_f32(&tzf, k, tmp, ly->dim);
                ly->bypass = m_buf_f32(eng, tmp, ly->dim);
                snprintf(k, sizeof(k), "%s.bypass_mid.bypass_scale", base);
                tasr_tzf_read_f32(&tzf, k, tmp, ly->dim);
                ly->bypass_mid = m_buf_f32(eng, tmp, ly->dim);
                free(tmp);
            }
        }
    } else {
        eng->emb_c0_cout = 16u;
        eng->emb_c1_cout = 64u;
        if (m_load_conv_ohwi_f16(eng, &tzf, "encoder_embed.conv.0", 16u, 1u, &eng->emb_c0_w, &eng->emb_c0_b) != 0) goto fail;
        if (m_load_conv_ohwi_f16(eng, &tzf, "encoder_embed.conv.3", 64u, 16u, &eng->emb_c1_w, &eng->emb_c1_b) != 0) goto fail;
        if (m_load_conv_lin(eng, &tzf, "encoder_embed.conv.5", TASR_C3, 64u, &eng->emb_c2) != 0) goto fail;
        float oeps = 0.0f;
        tasr_tzf_read_f32(&tzf, "encoder.out_norm.scale", &eng->zap_out_scale, 1u);
        tasr_tzf_read_f32(&tzf, "encoder.out_norm.eps", &oeps, 1u);
        eng->zap_out_eps2 = fmaxf(oeps * oeps, 1e-12f);

        m_build_ang_basis_table(eng, 2048u);

        for (uint32_t s = 0; s < eng->cfg.n_stacks; s++) {
            m_zap_stack_t *st = &eng->zap_stacks[s];
            st->ds = eng->cfg.ds_factor[s];
            st->dim = eng->cfg.encoder_dim[s];
            st->n_layers = eng->cfg.num_layers[s];
            uint32_t full_dim = d0 * st->ds;
            char k[256];
            snprintf(k, sizeof(k), "encoder.encoders.%u.proj", s);
            if (m_load_lin(eng, &tzf, k, 0, st->dim, full_dim, 1.0f, &st->proj) != 0) goto fail;
            float *pw = malloc((size_t)st->dim * full_dim * sizeof(float));
            float *pwt = malloc((size_t)full_dim * st->dim * sizeof(float));
            snprintf(k, sizeof(k), "encoder.encoders.%u.proj.weight", s);
            tasr_tzf_read_f32(&tzf, k, pw, (size_t)st->dim * full_dim);
            transpose_f32(pw, st->dim, full_dim, pwt);
            free(pw);
            st->proj_t.N = full_dim;
            st->proj_t.K = st->dim;
            st->proj_t.Kp = align_up(st->dim, 32u);
            st->proj_t.is_q4 = 0;
            st->proj_t.has_bias = 0;
            st->proj_t.bias = eng->dummy_buf;
            st->proj_t.w = m_alloc(eng, (size_t)full_dim * st->proj_t.Kp * 2u, &eng->weights_bytes);
            uint16_t *pdst = (uint16_t *)[st->proj_t.w contents];
            memset(pdst, 0, (size_t)full_dim * st->proj_t.Kp * 2u);
            for (uint32_t r = 0; r < full_dim; r++) {
                for (uint32_t c = 0; c < st->dim; c++) pdst[(size_t)r * st->proj_t.Kp + c] = m_f32_to_f16(pwt[(size_t)r * st->dim + c]);
            }
            free(pwt);

            snprintf(k, sizeof(k), "encoder.encoders.%u.input_scale", s);
            tasr_tzf_read_f32(&tzf, k, &st->input_scale, 1u);
            st->residual_scales = malloc((st->n_layers + 1u) * sizeof(float));
            snprintf(k, sizeof(k), "encoder.encoders.%u.residual_scales", s);
            tasr_tzf_read_f32(&tzf, k, st->residual_scales, st->n_layers + 1u);
            st->layers = calloc(st->n_layers, sizeof(m_zap_layer_t));
            for (uint32_t l = 0; l < st->n_layers; l++) {
                m_zap_layer_t *ly = &st->layers[l];
                ly->dim = st->dim;
                ly->heads = eng->cfg.num_heads[s];
                ly->qd = eng->cfg.qd[s];
                ly->pd = eng->cfg.pd[s];
                ly->vd = eng->cfg.vd[s];
                ly->kernel = eng->cfg.cnn_kernel[s];
                char base[128];
                snprintf(base, sizeof(base), "encoder.encoders.%u.layers.%u", s, l);
                snprintf(k, sizeof(k), "%s.feed_forward1.in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 0u, ly->dim, 1.0f, &ly->ff1_in) != 0) goto fail;
                snprintf(k, sizeof(k), "%s.feed_forward1.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->ff1_in.N, 1.0f, &ly->ff1_out) != 0) goto fail;
                float eps = 0.0f;
                snprintf(k, sizeof(k), "%s.self_attn.in_norm.scale", base);
                tasr_tzf_read_f32(&tzf, k, &ly->in_norm_scale, 1u);
                snprintf(k, sizeof(k), "%s.self_attn.in_norm.eps", base);
                tasr_tzf_read_f32(&tzf, k, &eps, 1u);
                ly->in_norm_eps2 = fmaxf(eps * eps, 1e-12f);
                snprintf(k, sizeof(k), "%s.self_attn.qkp_in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->heads * (2u * ly->qd + ly->pd), ly->dim, 1.0f, &ly->qkp_in) != 0) goto fail;
                size_t nrw = (size_t)ly->heads * ly->pd * 2u * TASR_ZAP_NUM_FREQS;
                float *rw = malloc(nrw * sizeof(float));
                snprintf(k, sizeof(k), "%s.self_attn.rel_pos.weight", base);
                tasr_tzf_read_f32(&tzf, k, rw, nrw);
                ly->rel_w_f16 = m_alloc(eng, nrw * 2u, &eng->weights_bytes);
                uint16_t *rwd = (uint16_t *)[ly->rel_w_f16 contents];
                for (size_t i = 0; i < nrw; i++) rwd[i] = m_f32_to_f16(rw[i]);
                free(rw);
                snprintf(k, sizeof(k), "%s.self_attn.vg_in_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, 3u * ly->heads * ly->vd, ly->dim, 1.0f, &ly->vg_in) != 0) goto fail;
                float *awm = malloc((size_t)ly->heads * ly->vd * sizeof(float));
                snprintf(k, sizeof(k), "%s.self_attn.weighted_mean.weights", base);
                tasr_tzf_read_f32(&tzf, k, awm, (size_t)ly->heads * ly->vd);
                ly->attn_wm = m_buf_f32(eng, awm, (size_t)ly->heads * ly->vd);
                free(awm);
                snprintf(k, sizeof(k), "%s.self_attn.out_proj", base);
                if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->heads * ly->vd, 1.0f, &ly->attn_out) != 0) goto fail;
                if (ly->kernel > 0u) {
                    ly->has_conv = 1;
                    snprintf(k, sizeof(k), "%s.conv_module.in_proj", base);
                    if (m_load_lin(eng, &tzf, k, 1, 2u * ly->dim, ly->dim, 3.0f, &ly->conv_in) != 0) goto fail;
                    float *ctmp = malloc((size_t)ly->dim * ly->kernel * sizeof(float));
                    float *ctr = malloc((size_t)ly->kernel * ly->dim * sizeof(float));
                    snprintf(k, sizeof(k), "%s.conv_module.depthwise_conv.weight", base);
                    tasr_tzf_read_f32(&tzf, k, ctmp, (size_t)ly->dim * ly->kernel);
                    transpose_f32(ctmp, ly->dim, ly->kernel, ctr);
                    ly->conv_dw = m_buf_f32(eng, ctr, (size_t)ly->kernel * ly->dim);
                    free(ctmp); free(ctr);
                    float *cwm = malloc(ly->dim * sizeof(float));
                    snprintf(k, sizeof(k), "%s.conv_module.weighted_mean.weights", base);
                    tasr_tzf_read_f32(&tzf, k, cwm, ly->dim);
                    ly->conv_wm = m_buf_f32(eng, cwm, ly->dim);
                    free(cwm);
                    snprintf(k, sizeof(k), "%s.conv_module.out_proj", base);
                    if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->dim, 1.0f, &ly->conv_out) != 0) goto fail;
                    snprintf(k, sizeof(k), "%s.feed_forward2.in_proj", base);
                    if (m_load_lin(eng, &tzf, k, 1, 0u, ly->dim, 1.0f, &ly->ff2_in) != 0) goto fail;
                    snprintf(k, sizeof(k), "%s.feed_forward2.out_proj", base);
                    if (m_load_lin(eng, &tzf, k, 1, ly->dim, ly->ff2_in.N, 1.0f, &ly->ff2_out) != 0) goto fail;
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
    m_ensure_workspace(eng, 320000u, 2000u);
    eng->load_sec = m_now_sec() - t0;
    eng->peak_rss = process_rss_bytes();
    return eng;

fail:
    tasr_tzf_close(&tzf);
    tasr_engine_close(eng);
    return NULL;
}

void tasr_engine_close(tasr_engine_t *eng)
{
    if (!eng) return;
    m_free_workspace(eng);
    for (uint32_t s = 0; s < TASR_MAX_STACKS; s++) {
        if (eng->zipf_stacks[s].layers) {
            for (uint32_t l = 0; l < eng->zipf_stacks[s].n_layers; l++) {
                m_zipf_layer_t *ly = &eng->zipf_stacks[s].layers[l];
                m_clear_lin(&ly->in_proj); m_clear_lin(&ly->pos);
                m_clear_lin(&ly->ff1_in); m_clear_lin(&ly->ff1_out);
                m_clear_lin(&ly->ff2_in); m_clear_lin(&ly->ff2_out);
                m_clear_lin(&ly->ff3_in); m_clear_lin(&ly->ff3_out);
                m_clear_lin(&ly->nl_in); m_clear_lin(&ly->nl_out);
                m_clear_lin(&ly->sa1_in); m_clear_lin(&ly->sa1_out);
                m_clear_lin(&ly->sa2_in); m_clear_lin(&ly->sa2_out);
                m_clear_lin(&ly->c1_in); m_clear_lin(&ly->c1_out);
                m_clear_lin(&ly->c2_in); m_clear_lin(&ly->c2_out);
                ly->c1_cw = nil; ly->c1_cb = nil; ly->c1_kw = nil; ly->c1_kb = nil; ly->c1_sc = nil;
                ly->c2_cw = nil; ly->c2_cb = nil; ly->c2_kw = nil; ly->c2_kb = nil; ly->c2_sc = nil;
                ly->bn_bias = nil; ly->bypass = nil; ly->bypass_mid = nil;
            }
            free(eng->zipf_stacks[s].layers);
            eng->zipf_stacks[s].layers = NULL;
        }
        eng->zipf_stacks[s].down_w = nil;
        eng->zipf_stacks[s].combine = nil;
        if (eng->zap_stacks[s].layers) {
            for (uint32_t l = 0; l < eng->zap_stacks[s].n_layers; l++) {
                m_zap_layer_t *ly = &eng->zap_stacks[s].layers[l];
                m_clear_lin(&ly->ff1_in); m_clear_lin(&ly->ff1_out);
                m_clear_lin(&ly->qkp_in); m_clear_lin(&ly->vg_in); m_clear_lin(&ly->attn_out);
                m_clear_lin(&ly->conv_in); m_clear_lin(&ly->conv_out);
                m_clear_lin(&ly->ff2_in); m_clear_lin(&ly->ff2_out);
                ly->rel_w_f16 = nil; ly->attn_wm = nil; ly->conv_dw = nil; ly->conv_wm = nil;
            }
            free(eng->zap_stacks[s].layers);
            eng->zap_stacks[s].layers = NULL;
        }
        m_clear_lin(&eng->zap_stacks[s].proj);
        m_clear_lin(&eng->zap_stacks[s].proj_t);
        free(eng->zap_stacks[s].residual_scales);
        eng->zap_stacks[s].residual_scales = NULL;
    }
    eng->fb_win = nil; eng->fb_tw_re = nil; eng->fb_tw_im = nil;
    eng->fb_mfirst = nil; eng->fb_mlen = nil; eng->fb_moff = nil; eng->fb_mw = nil;
    for (uint32_t k = 0; k < TASR_MAX_LANGS; k++) eng->lang_vec_buf[k] = nil;
    eng->emb_c0_w = nil; eng->emb_c0_b = nil; eng->emb_c1_w = nil; eng->emb_c1_b = nil;
    m_clear_lin(&eng->emb_c2); m_clear_lin(&eng->emb_pw1); m_clear_lin(&eng->emb_pw2); m_clear_lin(&eng->emb_out);
    eng->emb_dw_w = nil; eng->emb_dw_b = nil; eng->emb_bn_bias = nil;
    eng->zipf_out_down = nil; eng->rel_pe_table = nil; eng->ang_basis_table = nil;
    m_clear_lin(&eng->jenc_gpu);
    eng->p_fbank = nil; eng->p_im2col_3x3 = nil; eng->p_convnext_dw = nil; eng->p_gemm_f32 = nil;
    for (uint32_t ep = 0; ep < 5u; ep++) eng->p_conv3_direct[ep] = nil;
    for (uint32_t ep = 0; ep < 9u; ep++) {
        eng->p_gemm_f16_64[ep] = nil; eng->p_gemm_f16_32[ep] = nil; eng->p_gemm_f16_16[ep] = nil;
        eng->p_gemm_q4_64[ep] = nil; eng->p_gemm_q4_32[ep] = nil; eng->p_gemm_q4_16[ep] = nil;
        eng->p_m4_f16_64[ep] = nil; eng->p_m4_f16_16[ep] = nil;
        eng->p_m4_q4_64[ep] = nil; eng->p_m4_q4_16[ep] = nil;
    }
    eng->p_zipf_attn_w = nil; eng->p_zipf_attn_wv = nil; eng->p_zipf_nl_wv = nil;
    eng->p_zipf_conv_dw = nil; eng->p_zipf_bn_byp = nil; eng->p_zipf_conv_ch = nil;
    eng->p_zipf_down = nil; eng->p_zipf_up_byp = nil; eng->p_zipf_copy_sl = nil; eng->p_f16_f32 = nil;
    eng->p_zap_pad = nil; eng->p_zap_rms = nil; eng->p_zap_vg_wm = nil; eng->p_zap_attn_sc = nil;
    eng->p_zap_attn_wv = nil; eng->p_zap_conv_cs = nil; eng->p_zap_conv_dw = nil; eng->p_zap_byp_ms = nil;
    eng->p_zap_sn_mult = nil; eng->p_zap_sn_app = nil; eng->p_zap_out_rms = nil;
    tasr_fbank_free(&eng->fb);
    tasr_decoder_free(&eng->dec);
    if (eng->has_vad) tasr_vad_free(&eng->vad);
    tasr_config_free(&eng->cfg);
    if (eng->residency_set) {
        if (@available(macOS 15.0, *)) {
            [(id<MTLResidencySet>)eng->residency_set endResidency];
            [eng->queue removeResidencySet:(id<MTLResidencySet>)eng->residency_set];
        }
        eng->residency_set = nil;
    }
    eng->dummy_buf = nil;
    eng->lib = nil;
    eng->m4lib = nil;
    eng->queue = nil;
    eng->dev = nil;
    free(eng);
}

const tasr_config_t *tasr_engine_config(const tasr_engine_t *eng) { return eng ? &eng->cfg : NULL; }
double tasr_engine_load_sec(const tasr_engine_t *eng) { return eng ? eng->load_sec : 0.0; }
double tasr_engine_weights_mb(const tasr_engine_t *eng) { return eng ? (double)eng->weights_bytes / (1024.0 * 1024.0) : 0.0; }
double tasr_engine_workspace_mb(const tasr_engine_t *eng) { return eng ? (double)eng->ws_bytes / (1024.0 * 1024.0) : 0.0; }
double tasr_engine_peak_mb(const tasr_engine_t *eng) { return eng ? (double)eng->peak_rss / (1024.0 * 1024.0) : 0.0; }
int tasr_engine_metal4_active(const tasr_engine_t *eng) { return eng ? eng->metal4_active : 0; }
const char *tasr_engine_device_name(const tasr_engine_t *eng) { return eng ? eng->dev_name : ""; }

static inline void m_barrier(id<MTLComputeCommandEncoder> ce)
{
    [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

static void enc_gemm_ex(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                        id<MTLBuffer> A, NSUInteger a_off,
                        id<MTLBuffer> W, NSUInteger w_off, id<MTLBuffer> Ws, int is_q4,
                        id<MTLBuffer> Bias, int has_bias,
                        id<MTLBuffer> AuxA, id<MTLBuffer> AuxB,
                        id<MTLBuffer> C, id<MTLBuffer> C2,
                        uint32_t M, uint32_t N, uint32_t K, uint32_t Kp,
                        uint32_t ep, float scale0, float scale1)
{
    uint32_t cfg[7];
    cfg[0] = M; cfg[1] = N; cfg[2] = K; cfg[3] = Kp; cfg[4] = (uint32_t)has_bias;
    memcpy(&cfg[5], &scale0, 4u);
    memcpy(&cfg[6], &scale1, 4u);

    id<MTLBuffer> b_bias = Bias ? Bias : eng->dummy_buf;
    id<MTLBuffer> b_auxa = AuxA ? AuxA : eng->dummy_buf;
    id<MTLBuffer> b_auxb = AuxB ? AuxB : eng->dummy_buf;
    id<MTLBuffer> b_c2 = C2 ? C2 : C;

    id<MTLComputePipelineState> pso = nil;
    MTLSize grid, tg;

    if (eng->metal4_active) {
        if (M >= 48u) {
            pso = is_q4 ? eng->p_m4_q4_64[ep] : eng->p_m4_f16_64[ep];
            grid = MTLSizeMake((N + 31u) / 32u, (M + 63u) / 64u, 1u);
            tg = MTLSizeMake(128u, 1u, 1u);
        } else {
            pso = is_q4 ? eng->p_m4_q4_16[ep] : eng->p_m4_f16_16[ep];
            grid = MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1u);
            tg = MTLSizeMake(32u, 1u, 1u);
        }
    } else {
        uint32_t tg64 = ((M + 63u) / 64u) * ((N + 63u) / 64u);
        if (M >= 48u && N >= 64u && tg64 >= 36u) {
            pso = is_q4 ? eng->p_gemm_q4_64[ep] : eng->p_gemm_f16_64[ep];
            grid = MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1u);
            tg = MTLSizeMake(128u, 1u, 1u);
        } else if (M > 16u) {
            pso = is_q4 ? eng->p_gemm_q4_32[ep] : eng->p_gemm_f16_32[ep];
            grid = MTLSizeMake((N + 31u) / 32u, (M + 31u) / 32u, 1u);
            tg = MTLSizeMake(128u, 1u, 1u);
        } else {
            pso = is_q4 ? eng->p_gemm_q4_16[ep] : eng->p_gemm_f16_16[ep];
            grid = MTLSizeMake((N + 31u) / 32u, (M + 15u) / 16u, 1u);
            tg = MTLSizeMake(32u, 1u, 1u);
        }
    }

    [ce setComputePipelineState:pso];
    [ce setBytes:cfg length:sizeof(cfg) atIndex:0];
    [ce setBuffer:A offset:a_off atIndex:1];
    [ce setBuffer:W offset:w_off atIndex:2];
    if (is_q4) {
        [ce setBuffer:Ws offset:0 atIndex:3];
        [ce setBuffer:b_bias offset:0 atIndex:4];
        [ce setBuffer:b_auxa offset:0 atIndex:5];
        [ce setBuffer:b_auxb offset:0 atIndex:6];
        [ce setBuffer:C offset:0 atIndex:7];
        [ce setBuffer:b_c2 offset:0 atIndex:8];
    } else {
        [ce setBuffer:b_bias offset:0 atIndex:3];
        [ce setBuffer:b_auxa offset:0 atIndex:4];
        [ce setBuffer:b_auxb offset:0 atIndex:5];
        [ce setBuffer:C offset:0 atIndex:6];
        [ce setBuffer:b_c2 offset:0 atIndex:7];
    }
    [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

static void enc_lin(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                    id<MTLBuffer> A, NSUInteger a_off, const m_lin_t *lin,
                    id<MTLBuffer> AuxA, id<MTLBuffer> AuxB,
                    id<MTLBuffer> C, id<MTLBuffer> C2,
                    uint32_t M, uint32_t ep, float s0, float s1)
{
    enc_gemm_ex(ce, eng, A, a_off, lin->w, 0u, lin->s, lin->is_q4, lin->bias, lin->has_bias,
                AuxA, AuxB, C, C2, M, lin->N, lin->K, lin->Kp, ep, s0, s1);
}

static void encode_fbank_pass(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                              uint32_t t_mel, uint32_t n_samples)
{
    uint32_t cfg[3] = {t_mel, n_samples, 0u};
    [ce setComputePipelineState:eng->p_fbank];
    [ce setBytes:cfg length:sizeof(cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_pcm offset:0 atIndex:1];
    [ce setBuffer:eng->fb_win offset:0 atIndex:2];
    [ce setBuffer:eng->fb_tw_re offset:0 atIndex:3];
    [ce setBuffer:eng->fb_tw_im offset:0 atIndex:4];
    [ce setBuffer:eng->fb_mfirst offset:0 atIndex:5];
    [ce setBuffer:eng->fb_mlen offset:0 atIndex:6];
    [ce setBuffer:eng->fb_moff offset:0 atIndex:7];
    [ce setBuffer:eng->fb_mw offset:0 atIndex:8];
    [ce setBuffer:eng->ws.b_mel offset:0 atIndex:9];
    [ce dispatchThreadgroups:MTLSizeMake(t_mel, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);
}

static uint32_t encode_embed_pass(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                                  uint32_t t_mel, uint32_t lang)
{
    int is_zap = (eng->cfg.arch == TASR_ARCH_ZAPFORMER);
    uint32_t ep_c = is_zap ? 4u : 2u;
    uint32_t ep_pw1 = is_zap ? 4u : 1u;

    uint32_t t0 = t_mel - 2u, f0 = 80u;
    uint32_t c0_cfg[9] = {t_mel, 80u, 1u, eng->emb_c0_cout, 1u, 1u, 1u, t0, f0};
    [ce setComputePipelineState:eng->p_conv3_direct[ep_c]];
    [ce setBytes:c0_cfg length:sizeof(c0_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_mel offset:0 atIndex:1];
    [ce setBuffer:eng->emb_c0_w offset:0 atIndex:2];
    [ce setBuffer:eng->emb_c0_b offset:0 atIndex:3];
    [ce setBuffer:eng->ws.b_c0 offset:0 atIndex:4];
    [ce dispatchThreads:MTLSizeMake(eng->emb_c0_cout, f0, t0) threadsPerThreadgroup:MTLSizeMake(8u, 8u, 2u)];
    m_barrier(ce);

    uint32_t t1 = (t0 - 3u) / 2u + 1u, f1 = 39u;
    uint32_t c1_cfg[9] = {t0, f0, eng->emb_c0_cout, eng->emb_c1_cout, 2u, 2u, 0u, t1, f1};
    [ce setComputePipelineState:eng->p_conv3_direct[ep_c]];
    [ce setBytes:c1_cfg length:sizeof(c1_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_c0 offset:0 atIndex:1];
    [ce setBuffer:eng->emb_c1_w offset:0 atIndex:2];
    [ce setBuffer:eng->emb_c1_b offset:0 atIndex:3];
    [ce setBuffer:eng->ws.b_c1 offset:0 atIndex:4];
    [ce dispatchThreads:MTLSizeMake(eng->emb_c1_cout, f1, t1) threadsPerThreadgroup:MTLSizeMake(16u, 4u, 2u)];
    m_barrier(ce);

    uint32_t tc = t1 - 2u, f2 = TASR_FW;
    uint32_t c2_cfg[9] = {t1, f1, eng->emb_c1_cout, TASR_C3, 1u, 2u, 0u, tc, f2};
    [ce setComputePipelineState:eng->p_im2col_3x3];
    [ce setBytes:c2_cfg length:sizeof(c2_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_c1 offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_c2_col offset:0 atIndex:2];
    [ce dispatchThreads:MTLSizeMake(eng->emb_c1_cout, f2, tc) threadsPerThreadgroup:MTLSizeMake(16u, 4u, 2u)];
    m_barrier(ce);

    enc_lin(ce, eng, eng->ws.b_c2_col, 0u, &eng->emb_c2, nil, nil, eng->ws.b_c2, nil, tc * f2, ep_c, 0.0f, 0.0f);
    m_barrier(ce);

    uint32_t dw_cfg[3] = {tc, TASR_FW, TASR_C3};
    [ce setComputePipelineState:eng->p_convnext_dw];
    [ce setBytes:dw_cfg length:sizeof(dw_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_c2 offset:0 atIndex:1];
    [ce setBuffer:eng->emb_dw_w offset:0 atIndex:2];
    [ce setBuffer:eng->emb_dw_b offset:0 atIndex:3];
    [ce setBuffer:eng->ws.b_dw offset:0 atIndex:4];
    [ce dispatchThreads:MTLSizeMake(TASR_C3, TASR_FW, tc) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);

    enc_lin(ce, eng, eng->ws.b_dw, 0u, &eng->emb_pw1, nil, nil, eng->ws.b_pw1, nil, tc * TASR_FW, ep_pw1, 0.0f, 0.0f);
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_pw1, 0u, &eng->emb_pw2, eng->ws.b_c2, nil, eng->ws.b_pw2, nil, tc * TASR_FW, 7u, 0.0f, 0.0f);
    m_barrier(ce);

    if (!is_zap) {
        enc_lin(ce, eng, eng->ws.b_pw2, 0u, &eng->emb_out, nil, nil, eng->ws.b_x[0], nil, tc, 0u, 0.0f, 0.0f);
        m_barrier(ce);
        uint32_t bn_cfg[4] = {tc, eng->cfg.d0, 1u, 0u};
        memcpy(&bn_cfg[3], &eng->emb_bn_scale, 4u);
        [ce setComputePipelineState:eng->p_zipf_bn_byp];
        [ce setBytes:bn_cfg length:sizeof(bn_cfg) atIndex:0];
        [ce setBuffer:eng->ws.b_x[0] offset:0 atIndex:1];
        [ce setBuffer:eng->dummy_buf offset:0 atIndex:2];
        [ce setBuffer:eng->emb_bn_bias offset:0 atIndex:3];
        [ce setBuffer:eng->lang_vec_buf[lang] offset:0 atIndex:4];
        [ce dispatchThreadgroups:MTLSizeMake(tc, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        m_barrier(ce);
    } else {
        enc_lin(ce, eng, eng->ws.b_pw2, 0u, &eng->emb_out, nil, nil, eng->ws.b_x[1], nil, tc, 0u, 0.0f, 0.0f);
        m_barrier(ce);
        uint32_t t_pad = ((tc + eng->cfg.ds_max - 1u) / eng->cfg.ds_max) * eng->cfg.ds_max;
        uint32_t p_cfg[3] = {tc, t_pad, eng->cfg.d0};
        [ce setComputePipelineState:eng->p_zap_pad];
        [ce setBytes:p_cfg length:sizeof(p_cfg) atIndex:0];
        [ce setBuffer:eng->ws.b_x[1] offset:0 atIndex:1];
        [ce setBuffer:eng->lang_vec_buf[lang] offset:0 atIndex:2];
        [ce setBuffer:eng->ws.b_x[0] offset:0 atIndex:3];
        [ce dispatchThreads:MTLSizeMake(eng->cfg.d0, t_pad, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
        m_barrier(ce);
    }
    return tc;
}

static void encode_zipf_layer(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                              const m_zipf_layer_t *ly, id<MTLBuffer> x_buf, id<MTLBuffer> orig_buf,
                              uint32_t T)
{
    uint32_t D = ly->dim, H = ly->heads, qd = ly->qd, pd = ly->pd, vd = ly->vd, hid = ly->hid;
    uint32_t np = 2u * T - 1u;

    uint32_t cp_cfg[6] = {T, D, D, 0u, 0u, D};
    [ce setComputePipelineState:eng->p_zipf_copy_sl];
    [ce setBytes:cp_cfg length:sizeof(cp_cfg) atIndex:0];
    [ce setBuffer:x_buf offset:0 atIndex:1];
    [ce setBuffer:orig_buf offset:0 atIndex:2];
    [ce dispatchThreads:MTLSizeMake(D, T, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];

    enc_lin(ce, eng, x_buf, 0u, &ly->in_proj, nil, nil, eng->ws.b_qkp, nil, T, 0u, 0.0f, 0.0f);
    NSUInteger pe_off = (NSUInteger)(eng->rel_pe_max_t - (T - 1u)) * eng->cfg.pos_dim * 2u;
    enc_lin(ce, eng, eng->rel_pe_table, pe_off, &ly->pos, nil, nil, eng->ws.b_pos, nil, np, 0u, 0.0f, 0.0f);
    enc_lin(ce, eng, x_buf, 0u, &ly->ff1_in, nil, nil, eng->ws.b_tmp0, nil, T, 1u, 0.0f, 0.0f);
    m_barrier(ce);

    uint32_t aw_cfg[4] = {T, H, qd, pd};
    [ce setComputePipelineState:eng->p_zipf_attn_w];
    [ce setBytes:aw_cfg length:sizeof(aw_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_qkp offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_pos offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_wts offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(T, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    enc_lin(ce, eng, eng->ws.b_tmp0, 0u, &ly->ff1_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->nl_in, nil, nil, eng->ws.b_tmp1, nil, T, 0u, 0.0f, 0.0f);
    m_barrier(ce);

    uint32_t nlw_cfg[3] = {T, T, hid};
    [ce setComputePipelineState:eng->p_zipf_nl_wv];
    [ce setBytes:nlw_cfg length:sizeof(nlw_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_wts offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_tmp1 offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((hid + 31u) / 32u, (T + 31u) / 32u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp3, 0u, &ly->nl_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->sa1_in, nil, nil, eng->ws.b_tmp2, nil, T, 0u, 0.0f, 0.0f);
    m_barrier(ce);
    uint32_t wv_cfg[4] = {T, T, H, vd};
    [ce setComputePipelineState:eng->p_zipf_attn_wv];
    [ce setBytes:wv_cfg length:sizeof(wv_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_wts offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((T + 7u) / 8u, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp3, 0u, &ly->sa1_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->c1_in, nil, nil, eng->ws.b_tmp1, nil, T, 0u, 0.0f, 0.0f);
    m_barrier(ce);
    uint32_t cdw_cfg[3] = {T, D, ly->kernel};
    [ce setComputePipelineState:eng->p_zipf_conv_dw];
    [ce setBytes:cdw_cfg length:sizeof(cdw_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_tmp1 offset:0 atIndex:1];
    [ce setBuffer:ly->c1_cw offset:0 atIndex:2];
    [ce setBuffer:ly->c1_cb offset:0 atIndex:3];
    [ce setBuffer:ly->c1_kw offset:0 atIndex:4];
    [ce setBuffer:ly->c1_kb offset:0 atIndex:5];
    [ce setBuffer:ly->c1_sc offset:0 atIndex:6];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:7];
    [ce dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, (T + 31u) / 32u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp3, 0u, &ly->c1_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->ff2_in, nil, nil, eng->ws.b_tmp0, nil, T, 1u, 0.0f, 0.0f);
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp0, 0u, &ly->ff2_out, orig_buf, ly->bypass_mid, x_buf, nil, T, 6u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->sa2_in, nil, nil, eng->ws.b_tmp2, nil, T, 0u, 0.0f, 0.0f);
    m_barrier(ce);
    [ce setComputePipelineState:eng->p_zipf_attn_wv];
    [ce setBytes:wv_cfg length:sizeof(wv_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_wts offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake((T + 7u) / 8u, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp3, 0u, &ly->sa2_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->c2_in, nil, nil, eng->ws.b_tmp1, nil, T, 0u, 0.0f, 0.0f);
    m_barrier(ce);
    [ce setComputePipelineState:eng->p_zipf_conv_dw];
    [ce setBytes:cdw_cfg length:sizeof(cdw_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_tmp1 offset:0 atIndex:1];
    [ce setBuffer:ly->c2_cw offset:0 atIndex:2];
    [ce setBuffer:ly->c2_cb offset:0 atIndex:3];
    [ce setBuffer:ly->c2_kw offset:0 atIndex:4];
    [ce setBuffer:ly->c2_kb offset:0 atIndex:5];
    [ce setBuffer:ly->c2_sc offset:0 atIndex:6];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:7];
    [ce dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, (T + 31u) / 32u, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp3, 0u, &ly->c2_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, x_buf, 0u, &ly->ff3_in, nil, nil, eng->ws.b_tmp0, nil, T, 1u, 0.0f, 0.0f);
    m_barrier(ce);
    enc_lin(ce, eng, eng->ws.b_tmp0, 0u, &ly->ff3_out, nil, nil, x_buf, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    uint32_t bn_cfg[4] = {T, D, 0u, 0u};
    memcpy(&bn_cfg[3], &ly->bn_scale, 4u);
    [ce setComputePipelineState:eng->p_zipf_bn_byp];
    [ce setBytes:bn_cfg length:sizeof(bn_cfg) atIndex:0];
    [ce setBuffer:x_buf offset:0 atIndex:1];
    [ce setBuffer:orig_buf offset:0 atIndex:2];
    [ce setBuffer:ly->bn_bias offset:0 atIndex:3];
    [ce setBuffer:ly->bypass offset:0 atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);
}

static uint32_t encode_zipf_stacks(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng, uint32_t tc)
{
    uint32_t ns = eng->cfg.n_stacks;
    int cur_idx = 0;
    uint32_t cd = eng->cfg.d0;

    for (uint32_t s = 0; s < ns; s++) {
        const m_zipf_stack_t *st = &eng->zipf_stacks[s];
        if (st->dim != cd) {
            int nxt = 1 - cur_idx;
            uint32_t ch_cfg[3] = {tc, cd, st->dim};
            [ce setComputePipelineState:eng->p_zipf_conv_ch];
            [ce setBytes:ch_cfg length:sizeof(ch_cfg) atIndex:0];
            [ce setBuffer:eng->ws.b_x[cur_idx] offset:0 atIndex:1];
            [ce setBuffer:eng->ws.b_x[nxt] offset:0 atIndex:2];
            [ce dispatchThreads:MTLSizeMake(st->dim, tc, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
            m_barrier(ce);
            cur_idx = nxt;
            cd = st->dim;
        }
        if (st->ds == 1u) {
            for (uint32_t l = 0; l < st->n_layers; l++) {
                encode_zipf_layer(ce, eng, &st->layers[l], eng->ws.b_x[cur_idx], eng->ws.b_orig, tc);
            }
        } else {
            uint32_t dt = (tc + st->ds - 1u) / st->ds;
            uint32_t d_cfg[4] = {tc, cd, st->ds, dt};
            [ce setComputePipelineState:eng->p_zipf_down];
            [ce setBytes:d_cfg length:sizeof(d_cfg) atIndex:0];
            [ce setBuffer:eng->ws.b_x[cur_idx] offset:0 atIndex:1];
            [ce setBuffer:st->down_w offset:0 atIndex:2];
            [ce setBuffer:eng->ws.b_y offset:0 atIndex:3];
            [ce dispatchThreads:MTLSizeMake(cd, dt, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
            m_barrier(ce);

            for (uint32_t l = 0; l < st->n_layers; l++) {
                encode_zipf_layer(ce, eng, &st->layers[l], eng->ws.b_y, eng->ws.b_y_orig, dt);
            }

            int nxt = 1 - cur_idx;
            uint32_t u_cfg[3] = {tc, cd, st->ds};
            [ce setComputePipelineState:eng->p_zipf_up_byp];
            [ce setBytes:u_cfg length:sizeof(u_cfg) atIndex:0];
            [ce setBuffer:eng->ws.b_x[cur_idx] offset:0 atIndex:1];
            [ce setBuffer:eng->ws.b_y offset:0 atIndex:2];
            [ce setBuffer:st->combine offset:0 atIndex:3];
            [ce setBuffer:eng->ws.b_x[nxt] offset:0 atIndex:4];
            [ce dispatchThreads:MTLSizeMake(cd, tc, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
            m_barrier(ce);
            cur_idx = nxt;
        }

        uint32_t cp_cfg[6] = {tc, cd, cd, 0u, 0u, cd};
        [ce setComputePipelineState:eng->p_zipf_copy_sl];
        [ce setBytes:cp_cfg length:sizeof(cp_cfg) atIndex:0];
        [ce setBuffer:eng->ws.b_x[cur_idx] offset:0 atIndex:1];
        [ce setBuffer:eng->ws.b_stack_out[s] offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(cd, tc, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
        if (s + 1u == ns) m_barrier(ce);
    }

    uint32_t last = ns - 1u;
    uint32_t p_s[TASR_MAX_STACKS], p_a[TASR_MAX_STACKS], p_b[TASR_MAX_STACKS], np = 0;
    p_s[np] = last; p_a[np] = 0u; p_b[np] = eng->zipf_stacks[last].dim;
    uint32_t od = eng->zipf_stacks[last].dim;
    np++;
    for (int s = (int)last - 1; s >= 0; s--) {
        uint32_t d = eng->zipf_stacks[s].dim;
        if (d > od) { p_s[np] = (uint32_t)s; p_a[np] = od; p_b[np] = d; od = d; np++; }
    }
    uint32_t dst_c0 = 0;
    for (uint32_t k = 0; k < np; k++) {
        uint32_t s = p_s[k], a = p_a[k], b = p_b[k], w = b - a;
        uint32_t sl_cfg[6] = {tc, eng->zipf_stacks[s].dim, od, a, dst_c0, w};
        [ce setComputePipelineState:eng->p_zipf_copy_sl];
        [ce setBytes:sl_cfg length:sizeof(sl_cfg) atIndex:0];
        [ce setBuffer:eng->ws.b_stack_out[s] offset:0 atIndex:1];
        [ce setBuffer:eng->ws.b_full offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(w, tc, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
        dst_c0 += w;
    }
    m_barrier(ce);

    uint32_t te = (tc + eng->zipf_out_ds - 1u) / eng->zipf_out_ds;
    uint32_t od_cfg[4] = {tc, od, eng->zipf_out_ds, te};
    [ce setComputePipelineState:eng->p_zipf_down];
    [ce setBytes:od_cfg length:sizeof(od_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_full offset:0 atIndex:1];
    [ce setBuffer:eng->zipf_out_down offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_enc_f16 offset:0 atIndex:3];
    [ce dispatchThreads:MTLSizeMake(od, te, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
    m_barrier(ce);
    return te;
}

static void encode_zap_layer(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                             const m_zap_layer_t *ly, id<MTLBuffer> src, id<MTLBuffer> bypass_acc,
                             uint32_t T, float rl)
{
    uint32_t D = ly->dim, H = ly->heads, qd = ly->qd, pd = ly->pd, vd = ly->vd;
    uint32_t vdim = H * vd;
    uint32_t n_lags = 2u * T - 1u;

    uint32_t cp_cfg[6] = {T, D, D, 0u, 0u, D};
    [ce setComputePipelineState:eng->p_zipf_copy_sl];
    [ce setBytes:cp_cfg length:sizeof(cp_cfg) atIndex:0];
    [ce setBuffer:src offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_orig offset:0 atIndex:2];
    [ce dispatchThreads:MTLSizeMake(D, T, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
    enc_lin(ce, eng, src, 0u, &ly->ff1_in, nil, nil, eng->ws.b_tmp0, nil, T, 3u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, eng->ws.b_tmp0, 0u, &ly->ff1_out, nil, nil, src, nil, T, 5u, 0.0f, 0.0f);
    uint32_t rms_cfg[4] = {T, D, 0u, 0u};
    memcpy(&rms_cfg[2], &ly->in_norm_scale, 4u);
    memcpy(&rms_cfg[3], &ly->in_norm_eps2, 4u);
    [ce setComputePipelineState:eng->p_zap_rms];
    [ce setBytes:rms_cfg length:sizeof(rms_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_orig offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    NSUInteger basis_off = (NSUInteger)(eng->ang_basis_max_t - (T - 1u)) * (2u * TASR_ZAP_NUM_FREQS) * 2u;
    enc_gemm_ex(ce, eng, ly->rel_w_f16, 0u, eng->ang_basis_table, basis_off, nil, 0,
                eng->dummy_buf, 0, nil, nil, eng->ws.b_pos, nil,
                H * pd, n_lags, 2u * TASR_ZAP_NUM_FREQS, 2u * TASR_ZAP_NUM_FREQS, 0u, 0.0f, 0.0f);
    m_barrier(ce);

    enc_lin(ce, eng, eng->ws.b_tmp2, 0u, &ly->qkp_in, nil, nil, eng->ws.b_qkp, nil, T, 0u, 0.0f, 0.0f);
    enc_lin(ce, eng, src, 0u, &ly->vg_in, nil, nil, eng->ws.b_tmp1, nil, T, 0u, 0.0f, 0.0f);
    m_barrier(ce);

    uint32_t vg_cfg[2] = {T, vdim};
    [ce setComputePipelineState:eng->p_zap_vg_wm];
    [ce setBytes:vg_cfg length:sizeof(vg_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_tmp1 offset:0 atIndex:1];
    [ce setBuffer:ly->attn_wm offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:3];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:4];
    [ce setBuffer:eng->ws.b_tmp4 offset:0 atIndex:5];
    [ce dispatchThreads:MTLSizeMake(vdim, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    uint32_t sc_cfg[6] = {T, H, qd, pd, 0u, 0u};
    [ce setComputePipelineState:eng->p_zap_attn_sc];
    [ce setBytes:sc_cfg length:sizeof(sc_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_qkp offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_pos offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_wts offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(T, H, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);

    uint32_t wv_cfg[3] = {T, H, vd};
    [ce setComputePipelineState:eng->p_zap_attn_wv];
    [ce setBytes:wv_cfg length:sizeof(wv_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_wts offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_tmp4 offset:0 atIndex:3];
    [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:4];
    [ce setBuffer:eng->ws.b_tmp0 offset:0 atIndex:5];
    [ce dispatchThreadgroups:MTLSizeMake((vd + 31u) / 32u, (T + 31u) / 32u, H) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);

    enc_lin(ce, eng, eng->ws.b_tmp0, 0u, &ly->attn_out, nil, nil, src, nil, T, 5u, 0.0f, 0.0f);
    m_barrier(ce);

    if (ly->has_conv) {
        enc_lin(ce, eng, src, 0u, &ly->conv_in, nil, nil, eng->ws.b_tmp1, nil, T, 0u, 0.0f, 0.0f);
        m_barrier(ce);
        uint32_t cs_cfg[2] = {T, D};
        [ce setComputePipelineState:eng->p_zap_conv_cs];
        [ce setBytes:cs_cfg length:sizeof(cs_cfg) atIndex:0];
        [ce setBuffer:eng->ws.b_tmp1 offset:0 atIndex:1];
        [ce setBuffer:ly->conv_wm offset:0 atIndex:2];
        [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:3];
        [ce dispatchThreads:MTLSizeMake(D, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        m_barrier(ce);

        uint32_t dw_cfg[3] = {T, D, ly->kernel};
        [ce setComputePipelineState:eng->p_zap_conv_dw];
        [ce setBytes:dw_cfg length:sizeof(dw_cfg) atIndex:0];
        [ce setBuffer:eng->ws.b_tmp1 offset:0 atIndex:1];
        [ce setBuffer:eng->ws.b_tmp2 offset:0 atIndex:2];
        [ce setBuffer:ly->conv_dw offset:0 atIndex:3];
        [ce setBuffer:eng->ws.b_tmp3 offset:0 atIndex:4];
        [ce dispatchThreads:MTLSizeMake(D, T, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
        m_barrier(ce);

        enc_lin(ce, eng, eng->ws.b_tmp3, 0u, &ly->conv_out, nil, nil, src, nil, T, 5u, 0.0f, 0.0f);
        m_barrier(ce);
        enc_lin(ce, eng, src, 0u, &ly->ff2_in, nil, nil, eng->ws.b_tmp0, nil, T, 3u, 0.0f, 0.0f);
        m_barrier(ce);
        enc_lin(ce, eng, eng->ws.b_tmp0, 0u, &ly->ff2_out, nil, nil, src, nil, T, 5u, 0.0f, 0.0f);
        m_barrier(ce);
    }

    uint32_t ms_cfg[2] = {T, D};
    [ce setComputePipelineState:eng->p_zap_byp_ms];
    [ce setBytes:ms_cfg length:sizeof(ms_cfg) atIndex:0];
    [ce setBuffer:src offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_orig offset:0 atIndex:2];
    [ce setBuffer:eng->ws.b_row_ms offset:0 atIndex:3];
    [ce dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);

    uint32_t sn_cfg[5] = {T, 0u, 0u, 0u, 0u};
    memcpy(&sn_cfg[1], &ly->sn_scale, 4u);
    memcpy(&sn_cfg[2], &ly->sn_offset, 4u);
    memcpy(&sn_cfg[3], &ly->sn_bf, 4u);
    memcpy(&sn_cfg[4], &ly->sn_bsum, 4u);
    [ce setComputePipelineState:eng->p_zap_sn_mult];
    [ce setBytes:sn_cfg length:sizeof(sn_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_row_ms offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_row_mult offset:0 atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    m_barrier(ce);

    uint32_t ap_cfg[3] = {T, D, 0u};
    memcpy(&ap_cfg[2], &rl, 4u);
    [ce setComputePipelineState:eng->p_zap_sn_app];
    [ce setBytes:ap_cfg length:sizeof(ap_cfg) atIndex:0];
    [ce setBuffer:src offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_row_mult offset:0 atIndex:2];
    [ce setBuffer:bypass_acc offset:0 atIndex:3];
    [ce dispatchThreads:MTLSizeMake(D, T, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 2u, 1u)];
    m_barrier(ce);
}

static uint32_t encode_zap_stacks(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng, uint32_t tc)
{
    uint32_t t_pad = ((tc + eng->cfg.ds_max - 1u) / eng->cfg.ds_max) * eng->cfg.ds_max;
    for (uint32_t s = 0; s < eng->cfg.n_stacks; s++) {
        const m_zap_stack_t *st = &eng->zap_stacks[s];
        uint32_t ts = t_pad / st->ds;
        enc_lin(ce, eng, eng->ws.b_x[0], 0u, &st->proj, nil, nil, eng->ws.b_y, eng->ws.b_y_orig,
                ts, 8u, st->input_scale, st->residual_scales[0]);
        m_barrier(ce);
        for (uint32_t l = 0; l < st->n_layers; l++) {
            encode_zap_layer(ce, eng, &st->layers[l], eng->ws.b_y, eng->ws.b_y_orig, ts, st->residual_scales[l + 1u]);
        }
        enc_lin(ce, eng, eng->ws.b_y_orig, 0u, &st->proj_t, nil, nil, eng->ws.b_x[0], nil, ts, 5u, 0.0f, 0.0f);
        m_barrier(ce);
    }
    uint32_t te = (tc + eng->cfg.out_ds - 1u) / eng->cfg.out_ds;
    uint32_t ed = eng->cfg.enc_dim;
    uint32_t rms_cfg[4] = {te, ed, 0u, 0u};
    memcpy(&rms_cfg[2], &eng->zap_out_scale, 4u);
    memcpy(&rms_cfg[3], &eng->zap_out_eps2, 4u);
    [ce setComputePipelineState:eng->p_zap_rms];
    [ce setBytes:rms_cfg length:sizeof(rms_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_x[0] offset:0 atIndex:1];
    [ce setBuffer:eng->ws.b_enc_f16 offset:0 atIndex:2];
    [ce dispatchThreadgroups:MTLSizeMake(te, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    m_barrier(ce);
    return te;
}

static void encode_jenc_and_f32(id<MTLComputeCommandEncoder> ce, tasr_engine_t *eng,
                                uint32_t te, int want_enc_f32)
{
    uint32_t j_cfg[5] = {te, eng->jenc_gpu.N, eng->jenc_gpu.K, eng->jenc_gpu.Kp, (uint32_t)eng->jenc_gpu.has_bias};
    [ce setComputePipelineState:eng->p_gemm_f32];
    [ce setBytes:j_cfg length:sizeof(j_cfg) atIndex:0];
    [ce setBuffer:eng->ws.b_enc_f16 offset:0 atIndex:1];
    [ce setBuffer:eng->jenc_gpu.w offset:0 atIndex:2];
    [ce setBuffer:eng->jenc_gpu.bias offset:0 atIndex:3];
    [ce setBuffer:eng->ws.b_ep_f32 offset:0 atIndex:4];
    [ce dispatchThreadgroups:MTLSizeMake((eng->jenc_gpu.N + 31u) / 32u, (te + 31u) / 32u, 1u)
       threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    if (want_enc_f32) {
        uint32_t n = te * eng->cfg.enc_dim;
        [ce setComputePipelineState:eng->p_f16_f32];
        [ce setBytes:&n length:sizeof(n) atIndex:0];
        [ce setBuffer:eng->ws.b_enc_f16 offset:0 atIndex:1];
        [ce setBuffer:eng->ws.b_enc_f32 offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(n, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
}

static int run_gpu_pipeline(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                            uint32_t lang, int want_enc_f32, uint32_t *out_te, tasr_stats_t *st)
{
    *out_te = 0;
    size_t t_mel = tasr_fbank_num_frames(n_samples);
    if (t_mel < 16u) return 0;
    m_ensure_workspace(eng, (uint32_t)n_samples, (uint32_t)t_mel);
    memcpy([eng->ws.b_pcm contents], pcm, n_samples * sizeof(float));

    uint32_t te = 0;
    if (!eng->opt.profile_stages) {
        double t0 = m_now_sec();
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_fbank_pass(ce, eng, (uint32_t)t_mel, (uint32_t)n_samples);
            uint32_t tc = encode_embed_pass(ce, eng, (uint32_t)t_mel, lang);
            te = (eng->cfg.arch == TASR_ARCH_ZAPFORMER)
                ? encode_zap_stacks(ce, eng, tc)
                : encode_zipf_stacks(ce, eng, tc);
            encode_jenc_and_f32(ce, eng, te, want_enc_f32);
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "tinyasr: GPU command buffer failed: %s\n",
                        [[[cb error] localizedDescription] UTF8String]);
                return -1;
            }
        }
        double dt = (m_now_sec() - t0) * 1e3;
        if (st) {
            st->encoder_ms += dt;
            st->mel_frames += (uint32_t)t_mel;
            st->enc_frames += te;
        }
    } else {
        @autoreleasepool {
            double ta = m_now_sec();
            id<MTLCommandBuffer> cb0 = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> ce0 = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_fbank_pass(ce0, eng, (uint32_t)t_mel, (uint32_t)n_samples);
            [ce0 endEncoding];
            [cb0 commit];
            [cb0 waitUntilCompleted];
            double tb = m_now_sec();

            id<MTLCommandBuffer> cb1 = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> ce1 = [cb1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            uint32_t tc = encode_embed_pass(ce1, eng, (uint32_t)t_mel, lang);
            [ce1 endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            double tc_t = m_now_sec();

            id<MTLCommandBuffer> cb2 = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> ce2 = [cb2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            te = (eng->cfg.arch == TASR_ARCH_ZAPFORMER)
                ? encode_zap_stacks(ce2, eng, tc)
                : encode_zipf_stacks(ce2, eng, tc);
            [ce2 endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            double td = m_now_sec();

            id<MTLCommandBuffer> cb3 = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> ce3 = [cb3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_jenc_and_f32(ce3, eng, te, want_enc_f32);
            [ce3 endEncoding];
            [cb3 commit];
            [cb3 waitUntilCompleted];
            double tf = m_now_sec();

            if (st) {
                st->fbank_ms += (tb - ta) * 1e3;
                st->embed_ms += (tc_t - tb) * 1e3;
                st->encoder_ms += (td - tc_t) * 1e3;
                st->joiner_enc_ms += (tf - td) * 1e3;
                st->mel_frames += (uint32_t)t_mel;
                st->enc_frames += te;
            }
        }
    }
    uint64_t rss = process_rss_bytes();
    if (rss > eng->peak_rss) eng->peak_rss = rss;
    *out_te = te;
    return 0;
}

int tasr_engine_encode_audio(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                             uint32_t lang, float **out_enc, uint32_t *out_te, tasr_stats_t *stats)
{
    *out_enc = NULL;
    *out_te = 0;
    if (!eng || lang >= eng->cfg.n_langs) return -1;
    tasr_stats_t st;
    memset(&st, 0, sizeof(st));
    st.audio_sec = (double)n_samples / 16000.0;
    uint32_t te = 0;
    if (run_gpu_pipeline(eng, pcm, n_samples, lang, 1, &te, &st) != 0) return -1;
    if (te > 0u) {
        size_t bytes = (size_t)te * eng->cfg.enc_dim * sizeof(float);
        *out_enc = malloc(bytes);
        memcpy(*out_enc, [eng->ws.b_enc_f32 contents], bytes);
    }
    *out_te = te;
    if (stats) *stats = st;
    return 0;
}

int tasr_engine_transcribe_utterance(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                                     const char *lang, uint32_t beam,
                                     tasr_word_t **out_words, uint32_t *out_n, tasr_stats_t *stats)
{
    *out_words = NULL;
    *out_n = 0;
    if (!eng) return -1;
    int li = tasr_find_lang(&eng->cfg, lang);
    if (li < 0) return -1;
    tasr_stats_t st;
    memset(&st, 0, sizeof(st));
    st.audio_sec = (double)n_samples / 16000.0;
    double t0 = m_now_sec();
    uint32_t te = 0;
    if (run_gpu_pipeline(eng, pcm, n_samples, (uint32_t)li, 0, &te, &st) != 0) return -1;
    if (te == 0u) { if (stats) *stats = st; return 0; }

    double td0 = m_now_sec();
    const float *ep = (const float *)[eng->ws.b_ep_f32 contents];
    tasr_token_t *toks = NULL;
    uint32_t steps = 0;
    uint32_t ntok = tasr_decoder_search_ep(&eng->dec, ep, te, (uint32_t)li, beam ? beam : 4u, &toks, &steps);
    double td1 = m_now_sec();

    tasr_tokens_to_words(&eng->cfg, eng->dec.pieces, eng->dec.n_pieces, (uint32_t)li,
                         toks, ntok, NULL, 0u, 0.0, 0, out_words, out_n);
    free(toks);

    st.decode_ms = (td1 - td0) * 1e3;
    st.total_ms = (td1 - t0) * 1e3;
    st.rtfx = st.total_ms > 0.0 ? (st.audio_sec * 1e3 / st.total_ms) : 0.0;
    st.n_tokens = ntok;
    st.n_decode_steps = steps;
    if (stats) *stats = st;
    return 0;
}

static size_t compress_segment(const float *pcm, const uint8_t *vf, size_t n_frames, size_t base_frame,
                               int add_tail, float **out_pcm, uint32_t **out_map)
{
    uint32_t *keep = malloc((n_frames + 1u) * sizeof(uint32_t));
    size_t nk = 0;
    size_t first = n_frames;
    for (size_t i = 0; i < n_frames; i++) { if (vf[i]) { first = i; break; } }
    size_t i = 0;
    while (i < n_frames) {
        if (vf[i]) { keep[nk++] = (uint32_t)i; i++; continue; }
        size_t j = i;
        while (j < n_frames && !vf[j]) j++;
        int lead = (first == n_frames || i < first);
        for (size_t k = i; k < j; k++) {
            int ok = lead ? ((j - k) <= 25u) : ((j - i) <= 40u || (k - i) < 20u || (j - k) <= 20u);
            if (ok || (j == n_frames && (k - i) < 20u)) keep[nk++] = (uint32_t)k;
        }
        i = j;
    }
    size_t tail = add_tail ? 12800u : 0u;
    float *x = calloc(nk * 640u + tail, sizeof(float));
    uint32_t *map = malloc((nk ? nk : 1u) * sizeof(uint32_t));
    for (size_t k = 0; k < nk; k++) {
        memcpy(x + k * 640u, pcm + (size_t)keep[k] * 640u, 640u * sizeof(float));
        map[k] = (uint32_t)(base_frame + keep[k]);
    }
    free(keep);
    *out_pcm = x;
    *out_map = map;
    return nk;
}

static int word_is_sent_end(const char *w)
{
    if (!w || !w[0]) return 0;
    size_t l = strlen(w);
    char c = w[l - 1u];
    if ((c == '"' || c == '\'') && l > 1u) c = w[l - 2u];
    return (c == '.' || c == '?' || c == '!');
}

int tasr_engine_transcribe_file(tasr_engine_t *eng, const float *pcm, size_t n_samples,
                                const char *lang, uint32_t beam,
                                tasr_word_t **out_words, uint32_t *out_n, tasr_stats_t *stats)
{
    if (!eng->has_vad) {
        return tasr_engine_transcribe_utterance(eng, pcm, n_samples, lang, beam, out_words, out_n, stats);
    }
    *out_words = NULL;
    *out_n = 0;
    int li = tasr_find_lang(&eng->cfg, lang);
    if (li < 0) return -1;

    tasr_stats_t st;
    memset(&st, 0, sizeof(st));
    st.audio_sec = (double)n_samples / 16000.0;
    double t0 = m_now_sec();

    size_t n_frames = (n_samples + 639u) / 640u;
    float *padded = calloc(n_frames * 640u, sizeof(float));
    memcpy(padded, pcm, n_samples * sizeof(float));

    double tv0 = m_now_sec();
    uint8_t *vf = calloc(n_frames ? n_frames : 1u, 1u);
    size_t n_vad_chunks = (n_frames * 640u) / TASR_VAD_CHUNK;
    float *vprobs = calloc(n_vad_chunks ? n_vad_chunks : 1u, sizeof(float));
    tasr_vad_run_batch(&eng->vad, padded, n_vad_chunks, vprobs);
    int vad_in = 0;
    size_t vc = 0;
    for (size_t f = 0; f < n_frames; f++) {
        size_t end_s = (f + 1u) * 640u;
        while ((vc + 1u) * TASR_VAD_CHUNK <= end_s && vc < n_vad_chunks) {
            float p = vprobs[vc++];
            vad_in = (p > eng->cfg.vad_on) || (vad_in && p > eng->cfg.vad_off);
        }
        vf[f] = (uint8_t)vad_in;
    }
    free(vprobs);
    st.vad_ms = (m_now_sec() - tv0) * 1e3;

    tasr_word_t *all_w = NULL;
    uint32_t all_n = 0, all_cap = 0;
    size_t open0 = 0, ctx = 0;
    double last_end = 0.0;
    const size_t cap_frames = 500u;
    const size_t long_quiet = 75u;

    while (open0 < n_frames) {
        size_t first = open0;
        while (first < n_frames && !vf[first]) first++;
        if (first >= n_frames) break;

        size_t cap_end = first + cap_frames;
        if (cap_end > n_frames) cap_end = n_frames;
        size_t b = first, quiet = 0, eou_tried_to = 0;
        int eou = 0;
        int have_pre = 0;
        uint32_t pre_te = 0;
        uint32_t *pre_map = NULL;
        size_t pre_nk = 0;

        while (b < cap_end && quiet < long_quiet) {
            quiet = vf[b] ? 0u : (quiet + 1u);
            b++;
            if (quiet == 6u && eng->dec.has_eou && b > eou_tried_to) {
                int all_q = 1;
                size_t qend = (b + 6u < n_frames) ? (b + 6u) : n_frames;
                for (size_t k = b; k < qend; k++) if (vf[k]) { all_q = 0; break; }
                if (all_q) {
                    eou_tried_to = b;
                    float *cx = NULL;
                    uint32_t *cmap = NULL;
                    size_t nk = 0;
                    uint32_t te = 0;
                    float p_eou = 0.0f;
                    if (ctx == 0u) {
                        nk = compress_segment(padded + open0 * 640u, vf + open0, b - open0, open0, 0, &cx, &cmap);
                        if (nk > 0u && run_gpu_pipeline(eng, cx, nk * 640u, (uint32_t)li, 1, &te, &st) == 0 && te > 0u) {
                            double td0 = m_now_sec();
                            uint32_t gsteps = 0;
                            p_eou = tasr_decoder_greedy_eou(&eng->dec,
                                                            (const float *)[eng->ws.b_enc_f32 contents],
                                                            (const float *)[eng->ws.b_ep_f32 contents],
                                                            te, (uint32_t)li, &gsteps);
                            st.decode_ms += (m_now_sec() - td0) * 1e3;
                            st.n_decode_steps += gsteps;
                        }
                        free(cx);
                        if (p_eou > 0.5f) {
                            b = qend;
                            eou = 1;
                            have_pre = 1;
                            pre_te = te;
                            pre_map = cmap;
                            pre_nk = nk;
                            break;
                        }
                        free(cmap);
                    } else {
                        size_t from = (b > 750u && b - 750u > open0) ? (b - 750u) : open0;
                        if (b > from && run_gpu_pipeline(eng, padded + from * 640u, (b - from) * 640u, (uint32_t)li, 1, &te, &st) == 0 && te > 0u) {
                            double td0 = m_now_sec();
                            uint32_t gsteps = 0;
                            p_eou = tasr_decoder_greedy_eou(&eng->dec,
                                                            (const float *)[eng->ws.b_enc_f32 contents],
                                                            (const float *)[eng->ws.b_ep_f32 contents],
                                                            te, (uint32_t)li, &gsteps);
                            st.decode_ms += (m_now_sec() - td0) * 1e3;
                            st.n_decode_steps += gsteps;
                        }
                        if (p_eou > 0.5f) { b = qend; eou = 1; break; }
                    }
                }
            }
        }

        int ended = (eou || quiet >= long_quiet);
        int full = (!ended && b >= cap_end && b < n_frames);
        size_t a = (open0 > ctx) ? (open0 - ctx) : 0u;
        uint32_t *map = NULL;
        size_t nk = 0;
        uint32_t te = 0;
        if (have_pre) {
            map = pre_map;
            nk = pre_nk;
            te = pre_te;
        } else {
            float *cx = NULL;
            nk = compress_segment(padded + a * 640u, vf + a, b - a, a, 1, &cx, &map);
            if (nk > 0u) run_gpu_pipeline(eng, cx, nk * 640u + 12800u, (uint32_t)li, 0, &te, &st);
            free(cx);
        }

        tasr_token_t *toks = NULL;
        uint32_t ntok = 0, steps = 0;
        if (te > 0u) {
            double td0 = m_now_sec();
            ntok = tasr_decoder_search_ep(&eng->dec, (const float *)[eng->ws.b_ep_f32 contents],
                                          te, (uint32_t)li, beam ? beam : 4u, &toks, &steps);
            st.decode_ms += (m_now_sec() - td0) * 1e3;
            st.n_tokens += ntok;
            st.n_decode_steps += steps;
        }
        if (nk > 0u) {
            for (uint32_t k = 0; k < ntok; k++) {
                uint32_t f = toks[k].frame;
                if (f >= nk) f = (uint32_t)(nk - 1u);
                toks[k].frame = map[f];
            }
        }
        free(map);

        double o0_sec = (double)open0 * 0.04 - 0.02;
        tasr_word_t *pw = NULL;
        uint32_t npw = 0;
        tasr_tokens_to_words(&eng->cfg, eng->dec.pieces, eng->dec.n_pieces, (uint32_t)li,
                             toks, ntok, vf, n_frames, last_end, ended, &pw, &npw);
        free(toks);

        uint32_t start_w = 0;
        while (start_w < npw && (double)pw[start_w].start < o0_sec) start_w++;
        uint32_t keep_n = (npw > start_w) ? (npw - start_w) : 0u;
        size_t next_open0 = b;
        size_t next_ctx = 0u;
        if (full && keep_n >= 2u) {
            int found_end = -1;
            for (int j = (int)keep_n - 2; j >= 0; j--) {
                if (word_is_sent_end(pw[start_w + (uint32_t)j].text)) { found_end = j; break; }
            }
            if (found_end >= 0) {
                uint32_t cj = start_w + (uint32_t)found_end;
                double mid = 0.5 * ((double)pw[cj].end + (double)pw[cj + 1u].start);
                next_open0 = (size_t)llround(mid / 0.04);
                keep_n = (uint32_t)found_end + 1u;
                next_ctx = 25u;
            } else {
                uint32_t best_j = keep_n - 2u;
                double best_gap = -1.0;
                for (uint32_t j = 0; j + 1u < keep_n; j++) {
                    double gap = (double)pw[start_w + j + 1u].start - (double)pw[start_w + j].end;
                    if (gap > best_gap) { best_gap = gap; best_j = j; }
                }
                uint32_t cj = start_w + best_j;
                double mid = 0.5 * ((double)pw[cj].end + (double)pw[cj + 1u].start);
                next_open0 = (size_t)llround(mid / 0.04);
                keep_n = best_j + 1u;
                next_ctx = 100u;
            }
        }
        for (uint32_t k = 0; k < keep_n; k++) {
            uint32_t idx = start_w + k;
            if (all_n == all_cap) {
                all_cap = all_cap ? all_cap * 2u : 64u;
                all_w = realloc(all_w, all_cap * sizeof(tasr_word_t));
            }
            all_w[all_n++] = pw[idx];
            last_end = pw[idx].end;
            pw[idx].text = NULL;
        }
        tasr_words_free(pw, npw);

        open0 = (next_open0 > open0) ? next_open0 : (open0 + 1u);
        ctx = next_ctx;
    }

    free(vf);
    free(padded);
    st.total_ms = (m_now_sec() - t0) * 1e3;
    st.rtfx = st.total_ms > 0.0 ? (st.audio_sec * 1e3 / st.total_ms) : 0.0;
    *out_words = all_w;
    *out_n = all_n;
    if (stats) *stats = st;
    return 0;
}

int tasr_engine_bench_kernels(tasr_engine_t *eng)
{
    printf("TinyASR Metal Kernel Microbenchmarks (%s, metal4=%d)\n", eng->dev_name, eng->metal4_active);
    const uint32_t shapes[][3] = {
        {996u, 512u, 192u},
        {498u, 768u, 256u},
        {249u, 1024u, 384u},
        {125u, 1536u, 512u},
        {32u, 1536u, 512u}
    };
    const int n_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
    const int iters = 100;

    for (int is_q4 = 0; is_q4 <= 1; is_q4++) {
        printf("\nMode: %s\n", is_q4 ? "Q4 (int4 g64)" : "FP16");
        for (int s = 0; s < n_shapes; s++) {
            uint32_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
            uint32_t Kp = align_up(K, 64u);
            id<MTLBuffer> A = [eng->dev newBufferWithLength:(size_t)M * K * 2u options:MTLResourceStorageModeShared];
            id<MTLBuffer> W = [eng->dev newBufferWithLength:(size_t)N * (is_q4 ? (Kp >> 1) : (Kp * 2u)) options:MTLResourceStorageModeShared];
            id<MTLBuffer> Ws = is_q4 ? [eng->dev newBufferWithLength:(size_t)N * (Kp >> 6) * 2u options:MTLResourceStorageModeShared] : nil;
            id<MTLBuffer> C = [eng->dev newBufferWithLength:(size_t)M * N * 2u options:MTLResourceStorageModeShared];
            memset([A contents], 0x3c, [A length]);
            memset([W contents], 0x3c, [W length]);
            if (Ws) memset([Ws contents], 0x3c, [Ws length]);

            @autoreleasepool {
                id<MTLCommandBuffer> wcb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> wce = [wcb computeCommandEncoder];
                for (int r = 0; r < 10; r++) {
                    enc_gemm_ex(wce, eng, A, 0u, W, 0u, Ws, is_q4, eng->dummy_buf, 0, nil, nil, C, nil, M, N, K, Kp, 0u, 0.0f, 0.0f);
                }
                [wce endEncoding];
                [wcb commit];
                [wcb waitUntilCompleted];

                double t0 = m_now_sec();
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                for (int r = 0; r < iters; r++) {
                    enc_gemm_ex(ce, eng, A, 0u, W, 0u, Ws, is_q4, eng->dummy_buf, 0, nil, nil, C, nil, M, N, K, Kp, 0u, 0.0f, 0.0f);
                }
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double dt = (m_now_sec() - t0) / (double)iters;
                double tflops = (2.0 * (double)M * N * K) / (dt * 1e12);
                double bytes = (double)M * K * 2.0 + (double)M * N * 2.0 + (double)N * (is_q4 ? (Kp * 0.5) : (Kp * 2.0));
                double gbps = bytes / (dt * 1e9);
                printf("  GEMM (%4u x %4u x %4u): %7.3f us | %6.2f TFLOPS | %6.1f GB/s\n",
                       M, N, K, dt * 1e6, tflops, gbps);
            }
        }
    }

    m_ensure_workspace(eng, 320000u, 2000u);
    @autoreleasepool {
        id<MTLCommandBuffer> wcb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> wce = [wcb computeCommandEncoder];
        for (int r = 0; r < 5; r++) encode_fbank_pass(wce, eng, 2000u, 320000u);
        [wce endEncoding]; [wcb commit]; [wcb waitUntilCompleted];

        double t0 = m_now_sec();
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        for (int r = 0; r < 50; r++) encode_fbank_pass(ce, eng, 2000u, 320000u);
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double dt_ms = (m_now_sec() - t0) * 1e3 / 50.0;
        printf("\nFbank 20s (2000 frames): %.3f ms (%.0fx realtime)\n", dt_ms, 20000.0 / dt_ms);
    }
    return 0;
}
