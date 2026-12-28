#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../pixrenderer.h"
#include "../safetensors.h"

static double pixr_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float bf16_to_f32(uint16_t u)
{
    uint32_t x = (uint32_t)u << 16;
    float f;
    memcpy(&f, &x, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return (uint16_t)(x >> 16);
}

static inline uint16_t f32_to_f16(float f)
{
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static inline float f16_to_f32(uint16_t u)
{
    __fp16 h;
    memcpy(&h, &u, sizeof(h));
    return (float)h;
}

static float read_elem_f32(const uint8_t *base, st_dtype_t dt, size_t idx)
{
    if (dt == ST_F32) return ((const float *)base)[idx];
    if (dt == ST_BF16) return bf16_to_f32(((const uint16_t *)base)[idx]);
    if (dt == ST_F16) return f16_to_f32(((const uint16_t *)base)[idx]);
    return 0.0f;
}

#define PIXR_MAX_LAYERS 64

typedef struct {
    id<MTLBuffer> w;
    id<MTLBuffer> s;
    id<MTLBuffer> b_q;
    id<MTLBuffer> bias;
    uint32_t N;
    uint32_t K;
    pixr_weight_mode_t mode;
} pixr_lin_t;

typedef struct {
    pixr_lin_t self_kvq;
    pixr_lin_t self_o;
    id<MTLBuffer> self_norm_q;
    id<MTLBuffer> self_norm_k;
    id<MTLBuffer> norm3_w;
    id<MTLBuffer> norm3_b;
    pixr_lin_t cross_q;
    pixr_lin_t cross_k;
    pixr_lin_t cross_v;
    pixr_lin_t cross_o;
    id<MTLBuffer> cross_norm_q;
    id<MTLBuffer> cross_norm_k;
    pixr_lin_t ffn_up;
    pixr_lin_t ffn_dn;
    id<MTLBuffer> modulation;
} pixr_block_t;

typedef struct {
    id<MTLBuffer> w;
    id<MTLBuffer> b;
    uint32_t c_in;
    uint32_t c_out;
    uint32_t dil;
} pixr_conv_t;

typedef struct {
    id<MTLBuffer> dw_w;
    id<MTLBuffer> dw_b;
    id<MTLBuffer> pw_w;
    id<MTLBuffer> pw_b;
    uint32_t dim;
} pixr_tmix_t;

typedef struct {
    id<MTLBuffer> norm1_w;
    pixr_conv_t conv1;
    id<MTLBuffer> norm2_w;
    pixr_conv_t conv2;
} pixr_spatial_blk_t;

typedef struct {
    id<MTLBuffer> norm1_w;
    id<MTLBuffer> film_scale;
    id<MTLBuffer> film_shift;
    pixr_conv_t spatial1;
    id<MTLBuffer> norm2_w;
    pixr_conv_t spatial2;
    pixr_tmix_t tmix;
} pixr_causal_blk_t;

typedef struct {
    pixr_conv_t spatial;
    id<MTLBuffer> tc_w;
    id<MTLBuffer> tc_b;
    uint32_t c_in;
    uint32_t c_out;
    int shortcut;
} pixr_down_t;

typedef struct {
    uint32_t dims[3];
    int shortcut;
    int is_structure;
    pixr_conv_t stem_in;
    pixr_spatial_blk_t stage0[2];
    pixr_down_t down1;
    pixr_causal_blk_t stage1[2];
    pixr_down_t down2;
    pixr_causal_blk_t stage2[3];
    id<MTLBuffer> out_norm_w;
    pixr_tmix_t head_time;
    pixr_conv_t head_conv;
} pixr_encoder_t;

typedef struct {
    pixr_conv_t c0;
    pixr_conv_t c1;
} pixr_res_blk_t;

typedef struct {
    id<MTLBuffer> norm_w;
    id<MTLBuffer> norm_b;
    id<MTLBuffer> proj_w;
    id<MTLBuffer> proj_b;
    pixr_conv_t enc0;
    pixr_res_blk_t enc_res[3];
    pixr_conv_t mot0;
    pixr_conv_t mot2;
    pixr_conv_t mot4;
    pixr_conv_t align;
    pixr_res_blk_t mix[3];
    pixr_conv_t half0;
    pixr_res_blk_t half_res[3];
    pixr_conv_t nat0;
    pixr_res_blk_t nat_res[3];
    pixr_conv_t rgb;
} pixr_readout_t;

typedef struct {
    float val;
    float mod[6 * 3072];
    float emb[3072];
} pixr_time_entry_t;

struct pixr_engine {
    pixr_config_t cfg;
    pixr_engine_opts_t opt;
    int act_is_bf16;
    int metal4_active;
    double load_sec;
    uint64_t weights_bytes;

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLLibrary> m4lib;
    id residency_set;

    id<MTLComputePipelineState> p_gemm_dense[4];
    id<MTLComputePipelineState> p_gemm_dense_k16[4];
    id<MTLComputePipelineState> p_gemm_q8g32[4];
    id<MTLComputePipelineState> p_gemm_q8mlx[4];
    id<MTLComputePipelineState> p_gemm_f16_plain;
    id<MTLComputePipelineState> p_m4_dense[4];
    id<MTLComputePipelineState> p_m4_q8g32[4];
    id<MTLComputePipelineState> p_m4_q8mlx[4];

    id<MTLComputePipelineState> p_add_mod;
    id<MTLComputePipelineState> p_adaln;
    id<MTLComputePipelineState> p_gated_add_norm;
    id<MTLComputePipelineState> p_add_adaln;
    id<MTLComputePipelineState> p_rms_rope_heads;
    id<MTLComputePipelineState> p_rms_rope_k_dense;
    id<MTLComputePipelineState> p_rms_rope_k_int8;
    id<MTLComputePipelineState> p_write_v_dense;
    id<MTLComputePipelineState> p_write_v_int8;
    id<MTLComputePipelineState> p_split_heads;
    id<MTLComputePipelineState> p_copy_prefix_dense;
    id<MTLComputePipelineState> p_copy_prefix_int8;
    id<MTLComputePipelineState> p_rot_prefix_dense;
    id<MTLComputePipelineState> p_rot_prefix_int8;
    id<MTLComputePipelineState> p_fa_dense_bc32;
    id<MTLComputePipelineState> p_fa_int8_bc32;
    id<MTLComputePipelineState> p_fa_dense_bc16;
    id<MTLComputePipelineState> p_fa_int8_bc16;

    id<MTLComputePipelineState> p_patchify;
    id<MTLComputePipelineState> p_head_adaln;
    id<MTLComputePipelineState> p_interval_euler;
    id<MTLComputePipelineState> p_relax;
    id<MTLComputePipelineState> p_pin;

    id<MTLComputePipelineState> p_unshuffle;
    id<MTLComputePipelineState> p_chnorm;
    id<MTLComputePipelineState> p_upsample_2x;
    id<MTLComputePipelineState> p_conv_tc;
    id<MTLComputePipelineState> p_conv_gen_f16;
    id<MTLComputePipelineState> p_conv_gen_f32;
    id<MTLComputePipelineState> p_dw_time;
    id<MTLComputePipelineState> p_pw_res;
    id<MTLComputePipelineState> p_down_tc;
    id<MTLComputePipelineState> p_ro_ln;
    id<MTLComputePipelineState> p_ro_unfold;
    id<MTLComputePipelineState> p_ro_concat;
    id<MTLComputePipelineState> p_ro_warp;
    id<MTLComputePipelineState> p_ro_gate;
    id<MTLComputePipelineState> p_rgb_u8;
    id<MTLComputePipelineState> p_f16_f32;

    pixr_block_t blocks[PIXR_MAX_LAYERS];

    id<MTLBuffer> patch_w;
    id<MTLBuffer> patch_b;
    id<MTLBuffer> role_emb;
    id<MTLBuffer> no_reference;
    id<MTLBuffer> no_structure;
    id<MTLBuffer> head_mod;
    id<MTLBuffer> map_w;
    id<MTLBuffer> map_b;
    float map_times[PIXR_MAX_INTERVAL_MAPS][2];
    uint32_t n_maps;

    float *text_w0;
    float *text_b0;
    float *text_w2;
    float *text_b2;
    float *time_w0;
    float *time_b0;
    float *time_w2;
    float *time_b2;
    float *tproj_w;
    float *tproj_b;
    pixr_time_entry_t time_cache[32];
    uint32_t n_time_cache;

    pixr_encoder_t struct_enc;
    pixr_encoder_t appear_enc;
    pixr_readout_t readout;
};

struct pixr_stream {
    pixr_engine_t *eng;
    pixr_mem_plan_t mem;
    int fast;
    int use_structure;
    float relax;
    int has_anchor;
    uint32_t block;
    uint32_t latents;
    int ended;
    int has_unsaved;
    uint32_t unsaved_block;
    uint32_t unsaved_first;
    uint32_t unsaved_n;
    uint64_t rng_state;

    float *noise_tape;
    uint32_t noise_frames;
    float *struct_noise_tape;
    uint32_t struct_noise_frames;

    uint32_t n_times[2];
    float times[2][PIXR_MAX_STEPS + 1u];

    uint64_t stream_bytes;
    uint64_t peak_bytes;

    id<MTLBuffer> k_ring[PIXR_MAX_LAYERS];
    id<MTLBuffer> v_ring[PIXR_MAX_LAYERS];
    id<MTLBuffer> k_scales[PIXR_MAX_LAYERS];
    id<MTLBuffer> v_scales[PIXR_MAX_LAYERS];
    id<MTLBuffer> prefix_orig[PIXR_MAX_LAYERS];
    int prefix_saved;

    id<MTLBuffer> text_k[PIXR_MAX_LAYERS];
    id<MTLBuffer> text_v[PIXR_MAX_LAYERS];

    id<MTLBuffer> b_anchor;
    id<MTLBuffer> b_unsaved_lat;
    id<MTLBuffer> b_cur_lat;
    id<MTLBuffer> b_struct_lat;
    id<MTLBuffer> b_noise_tmp;

    id<MTLBuffer> b_x[2];
    id<MTLBuffer> b_y;
    id<MTLBuffer> b_kvq;
    id<MTLBuffer> b_q_heads;
    id<MTLBuffer> b_attn_out;
    id<MTLBuffer> b_proj_out;
    id<MTLBuffer> b_ffn_mid;
    id<MTLBuffer> b_mod_buf;
    id<MTLBuffer> b_tmod[8];
    id<MTLBuffer> b_temb[8];
    id<MTLBuffer> b_head_y;
    id<MTLBuffer> b_cos[2];
    id<MTLBuffer> b_sin[2];
    id<MTLBuffer> b_turn_cos;
    id<MTLBuffer> b_turn_sin;

    int enc_has_cache;
    id<MTLBuffer> enc_slots[8];
    id<MTLBuffer> enc_tmp[4];
    id<MTLBuffer> b_rgb_in;

    int ro_has_prev;
    id<MTLBuffer> ro_prev;
    id<MTLBuffer> ro_ln_out;
    id<MTLBuffer> ro_proj_out;
    id<MTLBuffer> ro_unfold;
    id<MTLBuffer> ro_cur;
    id<MTLBuffer> ro_cat;
    id<MTLBuffer> ro_mot_mid;
    id<MTLBuffer> ro_mot_out;
    id<MTLBuffer> ro_warp;
    id<MTLBuffer> ro_tmp_a;
    id<MTLBuffer> ro_tmp_b;
    id<MTLBuffer> ro_half_a;
    id<MTLBuffer> ro_half_b;
    id<MTLBuffer> ro_nat_a;
    id<MTLBuffer> ro_nat_b;
    id<MTLBuffer> ro_up_tmp;
    id<MTLBuffer> ro_rgb_f32;
    id<MTLBuffer> ro_rgb_u8;
    id<MTLBuffer> b_last_hidden;
};

static void pixr_residency_add(pixr_engine_t *eng, id<MTLBuffer> buf)
{
    if (!buf || !eng->residency_set) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)eng->residency_set;
        [rset addAllocation:buf];
    }
}

static void pixr_residency_remove(pixr_engine_t *eng, id<MTLBuffer> buf)
{
    if (!buf || !eng->residency_set) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)eng->residency_set;
        [rset removeAllocation:buf];
    }
}

static void pixr_residency_commit(pixr_engine_t *eng)
{
    if (!eng->residency_set) return;
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> rset = (id<MTLResidencySet>)eng->residency_set;
        [rset commit];
    }
}

static id<MTLBuffer> pixr_alloc(pixr_engine_t *eng, size_t bytes, uint64_t *counter)
{
    if (bytes < 64) bytes = 64;
    id<MTLBuffer> b = [eng->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b) {
        if (counter) *counter += (uint64_t)[b length];
        pixr_residency_add(eng, b);
    }
    return b;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "pixrenderer: missing kernel %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "pixrenderer: pso %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_epilogue(id<MTLDevice> dev, id<MTLLibrary> lib,
                                                     NSString *name, uint32_t ep)
{
    NSError *err = nil;
    MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
    [fc setConstantValue:&ep type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) {
        fprintf(stderr, "pixrenderer: missing kernel %s(ep=%u): %s\n",
                [name UTF8String], ep, err ? [[err localizedDescription] UTF8String] : "");
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "pixrenderer: pso %s(ep=%u) failed: %s\n",
                [name UTF8String], ep, [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static int pixr_m4_probe(id<MTLDevice> dev, id<MTLLibrary> lib)
{
    id<MTLComputePipelineState> p = make_pso(dev, lib, @"pixr_m4_layout_probe");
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

static NSString *load_shader_source(const char *rel_path)
{
    NSError *err = nil;
    NSString *p1 = [NSString stringWithUTF8String:rel_path];
    NSString *src = [NSString stringWithContentsOfFile:p1 encoding:NSUTF8StringEncoding error:&err];
    if (src) return src;
    const char *dir = getenv("PIXR_SHADER_DIR");
    if (dir) {
        const char *base = strrchr(rel_path, '/');
        base = base ? base + 1 : rel_path;
        NSString *p2 = [NSString stringWithFormat:@"%s/%s", dir, base];
        src = [NSString stringWithContentsOfFile:p2 encoding:NSUTF8StringEncoding error:&err];
        if (src) return src;
    }
    return nil;
}

static id<MTLLibrary> try_load_metal4(id<MTLDevice> dev, pixr_metal4_mode_t mode)
{
    if (mode == PIXR_M4_OFF) return nil;
    const MTLGPUFamily na_family = (MTLGPUFamily)1010;
    const MTLLanguageVersion metal4 = (MTLLanguageVersion)(4 << 16);
    if (@available(macOS 26.0, *)) {
        if (mode == PIXR_M4_AUTO && ![dev supportsFamily:na_family]) return nil;
        NSString *src = load_shader_source("src/metal/pixrenderer_metal4.metal");
        if (!src) return nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = metal4;
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            if (mode == PIXR_M4_ON) {
                fprintf(stderr, "pixrenderer: Metal 4 compile failed, falling back to Metal 3: %s\n",
                        [[err localizedDescription] UTF8String]);
            }
            return nil;
        }
        if (!pixr_m4_probe(dev, lib)) {
            fprintf(stderr, "pixrenderer: Metal 4 layout probe failed, falling back to Metal 3\n");
            return nil;
        }
        return lib;
    }
    if (mode == PIXR_M4_ON) {
        fprintf(stderr, "pixrenderer: Metal 4 requires macOS 26+, falling back to Metal 3\n");
    }
    return nil;
}

static id<MTLBuffer> load_tensor_act(pixr_engine_t *eng, const st_model_t *st, const char *name,
                                     size_t expected_elems)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "pixrenderer: missing tensor %s\n", name);
        return nil;
    }
    const uint8_t *src = st_tensor_ptr(st, t);
    id<MTLBuffer> buf = pixr_alloc(eng, expected_elems * 2u, &eng->weights_bytes);
    uint16_t *dst = (uint16_t *)[buf contents];
    if (eng->act_is_bf16) {
        if (t->dtype == ST_BF16) {
            memcpy(dst, src, expected_elems * 2u);
        } else {
            for (size_t i = 0; i < expected_elems; i++) dst[i] = f32_to_bf16(read_elem_f32(src, t->dtype, i));
        }
    } else {
        if (t->dtype == ST_F16) {
            memcpy(dst, src, expected_elems * 2u);
        } else {
            for (size_t i = 0; i < expected_elems; i++) dst[i] = f32_to_f16(read_elem_f32(src, t->dtype, i));
        }
    }
    return buf;
}

static id<MTLBuffer> load_tensor_f32_buf(pixr_engine_t *eng, const st_model_t *st, const char *name,
                                         size_t expected_elems)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "pixrenderer: missing tensor %s\n", name);
        return nil;
    }
    const uint8_t *src = st_tensor_ptr(st, t);
    id<MTLBuffer> buf = pixr_alloc(eng, expected_elems * sizeof(float), &eng->weights_bytes);
    float *dst = (float *)[buf contents];
    if (t->dtype == ST_F32) {
        memcpy(dst, src, expected_elems * sizeof(float));
    } else {
        for (size_t i = 0; i < expected_elems; i++) dst[i] = read_elem_f32(src, t->dtype, i);
    }
    return buf;
}

static float *load_tensor_f32_cpu(const st_model_t *st, const char *name, size_t expected_elems)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "pixrenderer: missing tensor %s\n", name);
        return NULL;
    }
    const uint8_t *src = st_tensor_ptr(st, t);
    float *dst = malloc(expected_elems * sizeof(float));
    if (!dst) return NULL;
    if (t->dtype == ST_F32) {
        memcpy(dst, src, expected_elems * sizeof(float));
    } else {
        for (size_t i = 0; i < expected_elems; i++) dst[i] = read_elem_f32(src, t->dtype, i);
    }
    return dst;
}

static id<MTLBuffer> load_tensor_f16_buf(pixr_engine_t *eng, const st_model_t *st, const char *name,
                                         size_t expected_elems)
{
    const st_tensor_t *t = st_find(st, name);
    if (!t) {
        fprintf(stderr, "pixrenderer: missing tensor %s\n", name);
        return nil;
    }
    const uint8_t *src = st_tensor_ptr(st, t);
    id<MTLBuffer> buf = pixr_alloc(eng, expected_elems * 2u, &eng->weights_bytes);
    uint16_t *dst = (uint16_t *)[buf contents];
    if (t->dtype == ST_F16) {
        memcpy(dst, src, expected_elems * 2u);
    } else if (expected_elems >= 65536u) {
        size_t chunks = 16u;
        size_t step = (expected_elems + chunks - 1u) / chunks;
        st_dtype_t dt = t->dtype;
        dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ch) {
            size_t lo = ch * step;
            size_t hi = lo + step;
            if (hi > expected_elems) hi = expected_elems;
            for (size_t i = lo; i < hi; i++) dst[i] = f32_to_f16(read_elem_f32(src, dt, i));
        });
    } else {
        for (size_t i = 0; i < expected_elems; i++) dst[i] = f32_to_f16(read_elem_f32(src, t->dtype, i));
    }
    return buf;
}

static void convert_rows_to_q8g32(const uint8_t *src, st_dtype_t dt, uint32_t N, uint32_t K,
                                  int8_t *dst_q, uint16_t *dst_s)
{
    uint32_t nb = K >> 5;
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t row) {
        int8_t *qr = dst_q + row * K;
        uint16_t *sr = dst_s + row * nb;
        for (uint32_t b = 0; b < nb; b++) {
            float vals[32];
            float amax = 0.0f;
            size_t off = row * K + (size_t)b * 32u;
            for (uint32_t i = 0; i < 32u; i++) {
                float v = read_elem_f32(src, dt, off + i);
                vals[i] = v;
                float av = fabsf(v);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float inv = d > 0.0f ? (127.0f / amax) : 0.0f;
            sr[b] = f32_to_f16(d);
            for (uint32_t i = 0; i < 32u; i++) {
                int q = (int)lrintf(vals[i] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                qr[(size_t)b * 32u + i] = (int8_t)q;
            }
        }
    });
}

static void convert_rows_to_dense(const uint8_t *src, st_dtype_t dt, uint32_t N, uint32_t K,
                                  int to_bf16, uint16_t *dst)
{
    if (to_bf16 && dt == ST_BF16) {
        memcpy(dst, src, (size_t)N * K * 2u);
        return;
    }
    if (!to_bf16 && dt == ST_F16) {
        memcpy(dst, src, (size_t)N * K * 2u);
        return;
    }
    dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t row) {
        uint16_t *dr = dst + row * K;
        size_t off = row * K;
        if (!to_bf16 && dt == ST_BF16) {
            const uint16_t *sp = ((const uint16_t *)src) + off;
            for (uint32_t k = 0; k < K; k++) dr[k] = f32_to_f16(bf16_to_f32(sp[k]));
        } else {
            for (uint32_t k = 0; k < K; k++) {
                float v = read_elem_f32(src, dt, off + k);
                dr[k] = to_bf16 ? f32_to_bf16(v) : f32_to_f16(v);
            }
        }
    });
}

static int load_linear_single(pixr_engine_t *eng, const st_model_t *st, const char *prefix,
                              uint32_t N, uint32_t K, pixr_lin_t *out)
{
    out->w = nil;
    out->s = nil;
    out->b_q = nil;
    out->bias = nil;
    out->N = N;
    out->K = K;
    out->mode = eng->opt.weight_mode;

    char n_w[256], n_b[256], n_s[256], n_bq[256];
    snprintf(n_w, sizeof(n_w), "%s.weight", prefix);
    snprintf(n_b, sizeof(n_b), "%s.bias", prefix);
    const st_tensor_t *tw = st_find(st, n_w);
    if (!tw) { fprintf(stderr, "pixrenderer: missing %s\n", n_w); return -1; }
    out->bias = load_tensor_f32_buf(eng, st, n_b, N);
    if (!out->bias) return -1;

    if (out->mode == PIXR_W_Q8_MLX) {
        snprintf(n_s, sizeof(n_s), "%s.scales", prefix);
        snprintf(n_bq, sizeof(n_bq), "%s.biases", prefix);
        const st_tensor_t *ts = st_find(st, n_s);
        const st_tensor_t *tbq = st_find(st, n_bq);
        if (!ts || !tbq) { fprintf(stderr, "pixrenderer: missing scales/biases for %s\n", prefix); return -1; }
        size_t ng = (size_t)N * (K >> 6);
        out->w = pixr_alloc(eng, (size_t)N * K, &eng->weights_bytes);
        memcpy([out->w contents], st_tensor_ptr(st, tw), (size_t)N * K);
        out->s = pixr_alloc(eng, ng * 2u, &eng->weights_bytes);
        out->b_q = pixr_alloc(eng, ng * 2u, &eng->weights_bytes);
        uint16_t *sp = (uint16_t *)[out->s contents];
        uint16_t *bp = (uint16_t *)[out->b_q contents];
        const uint8_t *ssrc = st_tensor_ptr(st, ts);
        const uint8_t *bsrc = st_tensor_ptr(st, tbq);
        for (size_t i = 0; i < ng; i++) {
            sp[i] = f32_to_f16(read_elem_f32(ssrc, ts->dtype, i));
            bp[i] = f32_to_f16(read_elem_f32(bsrc, tbq->dtype, i));
        }
    } else if (out->mode == PIXR_W_Q8_G32) {
        out->w = pixr_alloc(eng, (size_t)N * K, &eng->weights_bytes);
        out->s = pixr_alloc(eng, (size_t)N * (K >> 5) * 2u, &eng->weights_bytes);
        convert_rows_to_q8g32(st_tensor_ptr(st, tw), tw->dtype, N, K,
                              (int8_t *)[out->w contents], (uint16_t *)[out->s contents]);
    } else {
        out->w = pixr_alloc(eng, (size_t)N * K * 2u, &eng->weights_bytes);
        convert_rows_to_dense(st_tensor_ptr(st, tw), tw->dtype, N, K,
                              out->mode == PIXR_W_BF16, (uint16_t *)[out->w contents]);
    }
    return 0;
}

static int load_linear_kvq(pixr_engine_t *eng, const st_model_t *st, uint32_t layer,
                           uint32_t D, pixr_lin_t *out)
{
    out->w = nil;
    out->s = nil;
    out->b_q = nil;
    out->bias = nil;
    out->N = 3u * D;
    out->K = D;
    out->mode = eng->opt.weight_mode;

    const char *names[3] = {"k", "v", "q"};
    out->bias = pixr_alloc(eng, (size_t)3u * D * sizeof(float), &eng->weights_bytes);
    if (out->mode == PIXR_W_Q8_MLX) {
        out->w = pixr_alloc(eng, (size_t)3u * D * D, &eng->weights_bytes);
        out->s = pixr_alloc(eng, (size_t)3u * D * (D >> 6) * 2u, &eng->weights_bytes);
        out->b_q = pixr_alloc(eng, (size_t)3u * D * (D >> 6) * 2u, &eng->weights_bytes);
    } else if (out->mode == PIXR_W_Q8_G32) {
        out->w = pixr_alloc(eng, (size_t)3u * D * D, &eng->weights_bytes);
        out->s = pixr_alloc(eng, (size_t)3u * D * (D >> 5) * 2u, &eng->weights_bytes);
    } else {
        out->w = pixr_alloc(eng, (size_t)3u * D * D * 2u, &eng->weights_bytes);
    }

    for (uint32_t p = 0; p < 3u; p++) {
        char nw[256], nb[256], ns[256], nbq[256];
        snprintf(nw, sizeof(nw), "blocks.%u.self_attn.%s.weight", layer, names[p]);
        snprintf(nb, sizeof(nb), "blocks.%u.self_attn.%s.bias", layer, names[p]);
        const st_tensor_t *tw = st_find(st, nw);
        const st_tensor_t *tb = st_find(st, nb);
        if (!tw || !tb) { fprintf(stderr, "pixrenderer: missing %s\n", nw); return -1; }
        float *bdst = ((float *)[out->bias contents]) + (size_t)p * D;
        const uint8_t *bsrc = st_tensor_ptr(st, tb);
        for (uint32_t i = 0; i < D; i++) bdst[i] = read_elem_f32(bsrc, tb->dtype, i);

        if (out->mode == PIXR_W_Q8_MLX) {
            snprintf(ns, sizeof(ns), "blocks.%u.self_attn.%s.scales", layer, names[p]);
            snprintf(nbq, sizeof(nbq), "blocks.%u.self_attn.%s.biases", layer, names[p]);
            const st_tensor_t *ts = st_find(st, ns);
            const st_tensor_t *tbq = st_find(st, nbq);
            if (!ts || !tbq) return -1;
            memcpy(((uint8_t *)[out->w contents]) + (size_t)p * D * D, st_tensor_ptr(st, tw), (size_t)D * D);
            size_t ng = (size_t)D * (D >> 6);
            uint16_t *sp = ((uint16_t *)[out->s contents]) + (size_t)p * ng;
            uint16_t *bp = ((uint16_t *)[out->b_q contents]) + (size_t)p * ng;
            const uint8_t *ssrc = st_tensor_ptr(st, ts);
            const uint8_t *bqsrc = st_tensor_ptr(st, tbq);
            for (size_t i = 0; i < ng; i++) {
                sp[i] = f32_to_f16(read_elem_f32(ssrc, ts->dtype, i));
                bp[i] = f32_to_f16(read_elem_f32(bqsrc, tbq->dtype, i));
            }
        } else if (out->mode == PIXR_W_Q8_G32) {
            convert_rows_to_q8g32(st_tensor_ptr(st, tw), tw->dtype, D, D,
                                  ((int8_t *)[out->w contents]) + (size_t)p * D * D,
                                  ((uint16_t *)[out->s contents]) + (size_t)p * D * (D >> 5));
        } else {
            convert_rows_to_dense(st_tensor_ptr(st, tw), tw->dtype, D, D,
                                  out->mode == PIXR_W_BF16,
                                  ((uint16_t *)[out->w contents]) + (size_t)p * D * D);
        }
    }
    return 0;
}

static int load_conv_ohwi(pixr_engine_t *eng, const st_model_t *st, const char *prefix,
                          uint32_t c_in, uint32_t c_out, uint32_t dil, int is_converted,
                          pixr_conv_t *out)
{
    out->w = nil;
    out->b = nil;
    out->c_in = c_in;
    out->c_out = c_out;
    out->dil = dil;
    char nw[256], nb[256];
    snprintf(nw, sizeof(nw), "%s.weight", prefix);
    snprintf(nb, sizeof(nb), "%s.bias", prefix);
    const st_tensor_t *tw = st_find(st, nw);
    const st_tensor_t *tb = st_find(st, nb);
    if (!tw || !tb) { fprintf(stderr, "pixrenderer: missing conv %s\n", nw); return -1; }
    out->w = pixr_alloc(eng, (size_t)c_out * 9u * c_in * 2u, &eng->weights_bytes);
    out->b = load_tensor_f16_buf(eng, st, nb, c_out);
    uint16_t *dst = (uint16_t *)[out->w contents];
    const uint8_t *src = st_tensor_ptr(st, tw);
    if (is_converted) {
        size_t n = (size_t)c_out * 9u * c_in;
        for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(read_elem_f32(src, tw->dtype, i));
    } else {
        for (uint32_t co = 0; co < c_out; co++) {
            for (uint32_t ci = 0; ci < c_in; ci++) {
                for (uint32_t kh = 0; kh < 3u; kh++) {
                    for (uint32_t kw = 0; kw < 3u; kw++) {
                        size_t sidx = (((size_t)co * c_in + ci) * 3u + kh) * 3u + kw;
                        size_t didx = (((size_t)co * 3u + kh) * 3u + kw) * c_in + ci;
                        dst[didx] = f32_to_f16(read_elem_f32(src, tw->dtype, sidx));
                    }
                }
            }
        }
    }
    return 0;
}

static int load_tmix(pixr_engine_t *eng, const st_model_t *st, const char *prefix,
                     uint32_t dim, int is_converted, pixr_tmix_t *out)
{
    out->dim = dim;
    char nw[256], nb[256], npw[256], npb[256];
    snprintf(nw, sizeof(nw), "%s.dw_time.weight", prefix);
    snprintf(nb, sizeof(nb), "%s.dw_time.bias", prefix);
    snprintf(npw, sizeof(npw), "%s.pw.weight", prefix);
    snprintf(npb, sizeof(npb), "%s.pw.bias", prefix);
    const st_tensor_t *tdw = st_find(st, nw);
    const st_tensor_t *tpw = st_find(st, npw);
    if (!tdw || !tpw) { fprintf(stderr, "pixrenderer: missing tmix %s\n", prefix); return -1; }
    out->dw_w = pixr_alloc(eng, (size_t)3u * dim * 2u, &eng->weights_bytes);
    uint16_t *dw_dst = (uint16_t *)[out->dw_w contents];
    const uint8_t *dw_src = st_tensor_ptr(st, tdw);
    if (is_converted) {
        for (size_t i = 0; i < (size_t)3u * dim; i++) dw_dst[i] = f32_to_f16(read_elem_f32(dw_src, tdw->dtype, i));
    } else {
        for (uint32_t c = 0; c < dim; c++) {
            for (uint32_t k = 0; k < 3u; k++) {
                dw_dst[(size_t)k * dim + c] = f32_to_f16(read_elem_f32(dw_src, tdw->dtype, (size_t)c * 3u + k));
            }
        }
    }
    out->dw_b = load_tensor_f16_buf(eng, st, nb, dim);
    out->pw_w = load_tensor_f16_buf(eng, st, npw, (size_t)dim * dim);
    out->pw_b = load_tensor_f16_buf(eng, st, npb, dim);
    return 0;
}

static int load_down(pixr_engine_t *eng, const st_model_t *st, const char *prefix,
                     uint32_t c_in, uint32_t c_out, int shortcut, int is_converted, pixr_down_t *out)
{
    out->c_in = c_in;
    out->c_out = c_out;
    out->shortcut = shortcut;
    char ns[256], ntw[256], ntb[256];
    snprintf(ns, sizeof(ns), "%s.spatial_conv", prefix);
    snprintf(ntw, sizeof(ntw), "%s.time_conv.weight", prefix);
    snprintf(ntb, sizeof(ntb), "%s.time_conv.bias", prefix);
    if (load_conv_ohwi(eng, st, ns, c_in, c_out, 1u, is_converted, &out->spatial) != 0) return -1;
    const st_tensor_t *ttw = st_find(st, ntw);
    if (!ttw) return -1;
    out->tc_w = pixr_alloc(eng, (size_t)c_out * 3u * c_out * 2u, &eng->weights_bytes);
    uint16_t *dst = (uint16_t *)[out->tc_w contents];
    const uint8_t *src = st_tensor_ptr(st, ttw);
    if (is_converted) {
        size_t n = (size_t)c_out * 3u * c_out;
        for (size_t i = 0; i < n; i++) dst[i] = f32_to_f16(read_elem_f32(src, ttw->dtype, i));
    } else {
        for (uint32_t co = 0; co < c_out; co++) {
            for (uint32_t ci = 0; ci < c_out; ci++) {
                for (uint32_t t = 0; t < 3u; t++) {
                    size_t sidx = ((size_t)co * c_out + ci) * 3u + t;
                    size_t didx = ((size_t)co * 3u + t) * c_out + ci;
                    dst[didx] = f32_to_f16(read_elem_f32(src, ttw->dtype, sidx));
                }
            }
        }
    }
    out->tc_b = load_tensor_f16_buf(eng, st, ntb, c_out);
    return 0;
}

static int load_pixel_encoder(pixr_engine_t *eng, const char *path,
                              const uint32_t dims[3], int shortcut, int is_structure,
                              int is_converted, pixr_encoder_t *enc)
{
    st_model_t st;
    if (st_model_open(&st, path) != 0) { fprintf(stderr, "pixrenderer: cannot open %s\n", path); return -1; }
    memcpy(enc->dims, dims, 3 * sizeof(uint32_t));
    enc->shortcut = shortcut;
    enc->is_structure = is_structure;

    float *mode_emb = load_tensor_f32_cpu(&st, "mode_emb", 64u);
    if (!mode_emb) { st_model_close(&st); return -1; }

    int rc = load_conv_ohwi(eng, &st, "stem_in", 48u, dims[0], 1u, is_converted, &enc->stem_in);
    for (int i = 0; i < 2 && rc == 0; i++) {
        char p1[128], p2[128];
        snprintf(p1, sizeof(p1), "stage0.%d.norm1.weight", i);
        enc->stage0[i].norm1_w = load_tensor_f16_buf(eng, &st, p1, dims[0]);
        snprintf(p1, sizeof(p1), "stage0.%d.conv1", i);
        rc |= load_conv_ohwi(eng, &st, p1, dims[0], dims[0], 1u, is_converted, &enc->stage0[i].conv1);
        snprintf(p2, sizeof(p2), "stage0.%d.norm2.weight", i);
        enc->stage0[i].norm2_w = load_tensor_f16_buf(eng, &st, p2, dims[0]);
        snprintf(p2, sizeof(p2), "stage0.%d.conv2", i);
        rc |= load_conv_ohwi(eng, &st, p2, dims[0], dims[0], 1u, is_converted, &enc->stage0[i].conv2);
    }
    rc |= load_down(eng, &st, "down1", dims[0], dims[1], shortcut, is_converted, &enc->down1);

    for (int stg = 1; stg <= 2 && rc == 0; stg++) {
        int nb = (stg == 1) ? 2 : 3;
        uint32_t d = dims[stg];
        pixr_causal_blk_t *arr = (stg == 1) ? enc->stage1 : enc->stage2;
        for (int i = 0; i < nb && rc == 0; i++) {
            char p[128];
            snprintf(p, sizeof(p), "stage%d.%d.norm1.weight", stg, i);
            arr[i].norm1_w = load_tensor_f16_buf(eng, &st, p, d);
            snprintf(p, sizeof(p), "stage%d.%d.film.weight", stg, i);
            float *fw = load_tensor_f32_cpu(&st, p, (size_t)2u * d * 64u);
            snprintf(p, sizeof(p), "stage%d.%d.film.bias", stg, i);
            float *fb = load_tensor_f32_cpu(&st, p, (size_t)2u * d);
            arr[i].film_scale = pixr_alloc(eng, (size_t)d * 2u, &eng->weights_bytes);
            arr[i].film_shift = pixr_alloc(eng, (size_t)d * 2u, &eng->weights_bytes);
            uint16_t *sc = (uint16_t *)[arr[i].film_scale contents];
            uint16_t *sh = (uint16_t *)[arr[i].film_shift contents];
            for (uint32_t o = 0; o < 2u * d; o++) {
                float v = fb[o];
                for (uint32_t k = 0; k < 64u; k++) v += fw[(size_t)o * 64u + k] * mode_emb[k];
                if (o < d) sc[o] = f32_to_f16(v);
                else sh[o - d] = f32_to_f16(v);
            }
            free(fw);
            free(fb);
            snprintf(p, sizeof(p), "stage%d.%d.spatial1", stg, i);
            rc |= load_conv_ohwi(eng, &st, p, d, d, 1u, is_converted, &arr[i].spatial1);
            snprintf(p, sizeof(p), "stage%d.%d.norm2.weight", stg, i);
            arr[i].norm2_w = load_tensor_f16_buf(eng, &st, p, d);
            snprintf(p, sizeof(p), "stage%d.%d.spatial2", stg, i);
            rc |= load_conv_ohwi(eng, &st, p, d, d, 1u, is_converted, &arr[i].spatial2);
            snprintf(p, sizeof(p), "stage%d.%d.time_mix", stg, i);
            rc |= load_tmix(eng, &st, p, d, is_converted, &arr[i].tmix);
        }
        if (stg == 1) {
            rc |= load_down(eng, &st, "down2", dims[1], dims[2], shortcut, is_converted, &enc->down2);
        }
    }
    enc->out_norm_w = load_tensor_f16_buf(eng, &st, "out_norm.weight", dims[2]);
    if (is_structure) {
        rc |= load_tmix(eng, &st, "head_time", dims[2], is_converted, &enc->head_time);
        rc |= load_conv_ohwi(eng, &st, "head_ctrl", dims[2], 48u, 1u, is_converted, &enc->head_conv);
    } else {
        rc |= load_conv_ohwi(eng, &st, "head_ref", dims[2], 48u, 1u, is_converted, &enc->head_conv);
    }
    free(mode_emb);
    st_model_close(&st);
    return rc;
}

static int load_readout(pixr_engine_t *eng, const char *path, int is_converted, pixr_readout_t *ro)
{
    st_model_t st;
    if (st_model_open(&st, path) != 0) { fprintf(stderr, "pixrenderer: cannot open %s\n", path); return -1; }
    uint32_t D = eng->cfg.dim;
    ro->norm_w = load_tensor_f32_buf(eng, &st, "norm.weight", D);
    ro->norm_b = load_tensor_f32_buf(eng, &st, "norm.bias", D);
    ro->proj_w = load_tensor_f16_buf(eng, &st, "project.weight", (size_t)8192u * D);
    ro->proj_b = load_tensor_f32_buf(eng, &st, "project.bias", 8192u);
    int rc = 0;
    rc |= load_conv_ohwi(eng, &st, "encode.0", 32u, 96u, 1u, is_converted, &ro->enc0);
    for (int i = 0; i < 3; i++) {
        char p0[128], p2[128];
        snprintf(p0, sizeof(p0), "encode.%d.layers.0", i + 1);
        snprintf(p2, sizeof(p2), "encode.%d.layers.2", i + 1);
        rc |= load_conv_ohwi(eng, &st, p0, 96u, 96u, (i == 2) ? 2u : 1u, is_converted, &ro->enc_res[i].c0);
        rc |= load_conv_ohwi(eng, &st, p2, 96u, 96u, 1u, is_converted, &ro->enc_res[i].c1);
    }
    rc |= load_conv_ohwi(eng, &st, "motion.0", 192u, 48u, 1u, is_converted, &ro->mot0);
    rc |= load_conv_ohwi(eng, &st, "motion.2", 48u, 48u, 2u, is_converted, &ro->mot2);
    rc |= load_conv_ohwi(eng, &st, "motion.4", 48u, 3u, 1u, is_converted, &ro->mot4);
    rc |= load_conv_ohwi(eng, &st, "align", 96u, 96u, 1u, is_converted, &ro->align);
    for (int i = 0; i < 3; i++) {
        char p0[128], p2[128];
        snprintf(p0, sizeof(p0), "mix.%d.layers.0", i);
        snprintf(p2, sizeof(p2), "mix.%d.layers.2", i);
        rc |= load_conv_ohwi(eng, &st, p0, 96u, 96u, 1u, is_converted, &ro->mix[i].c0);
        rc |= load_conv_ohwi(eng, &st, p2, 96u, 96u, 1u, is_converted, &ro->mix[i].c1);
    }
    rc |= load_conv_ohwi(eng, &st, "half_grid.0", 96u, 64u, 1u, is_converted, &ro->half0);
    for (int i = 0; i < 3; i++) {
        char p0[128], p2[128];
        snprintf(p0, sizeof(p0), "half_grid.%d.layers.0", i + 1);
        snprintf(p2, sizeof(p2), "half_grid.%d.layers.2", i + 1);
        rc |= load_conv_ohwi(eng, &st, p0, 64u, 64u, 1u, is_converted, &ro->half_res[i].c0);
        rc |= load_conv_ohwi(eng, &st, p2, 64u, 64u, 1u, is_converted, &ro->half_res[i].c1);
    }
    rc |= load_conv_ohwi(eng, &st, "native.0", 64u, 32u, 1u, is_converted, &ro->nat0);
    for (int i = 0; i < 3; i++) {
        char p0[128], p2[128];
        snprintf(p0, sizeof(p0), "native.%d.layers.0", i + 1);
        snprintf(p2, sizeof(p2), "native.%d.layers.2", i + 1);
        rc |= load_conv_ohwi(eng, &st, p0, 32u, 32u, 1u, is_converted, &ro->nat_res[i].c0);
        rc |= load_conv_ohwi(eng, &st, p2, 32u, 32u, 1u, is_converted, &ro->nat_res[i].c1);
    }
    rc |= load_conv_ohwi(eng, &st, "rgb", 32u, 3u, 1u, is_converted, &ro->rgb);
    st_model_close(&st);
    return rc;
}

pixr_engine_t *pixr_engine_open(const char *weights_dir, const pixr_engine_opts_t *opt_in)
{
    double t0 = pixr_now_sec();
    pixr_engine_t *eng = calloc(1, sizeof(*eng));
    if (!eng) return NULL;
    if (opt_in) eng->opt = *opt_in;
    else pixr_engine_opts_defaults(&eng->opt);

    if (pixr_read_config(weights_dir, &eng->cfg) != 0) {
        fprintf(stderr, "pixrenderer: cannot read %s/config.json\n", weights_dir);
        free(eng);
        return NULL;
    }
    if (eng->cfg.is_converted && eng->cfg.converted_bits == 8) {
        eng->opt.weight_mode = PIXR_W_Q8_MLX;
    }
    eng->act_is_bf16 = (eng->opt.weight_mode == PIXR_W_BF16 || eng->opt.kv_mode == PIXR_KV_BF16) ? 1 : 0;

    eng->dev = MTLCreateSystemDefaultDevice();
    if (!eng->dev) { free(eng); return NULL; }
    eng->queue = [eng->dev newCommandQueue];

    if (eng->opt.use_residency) {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor *desc = [MTLResidencySetDescriptor new];
            desc.initialCapacity = 512;
            NSError *rerr = nil;
            id<MTLResidencySet> rset = [eng->dev newResidencySetWithDescriptor:desc error:&rerr];
            if (rset) {
                [rset requestResidency];
                [eng->queue addResidencySet:rset];
                eng->residency_set = rset;
            }
        }
    }

    NSString *src = load_shader_source("src/metal/pixrenderer.metal");
    if (!src) {
        fprintf(stderr, "pixrenderer: cannot read src/metal/pixrenderer.metal\n");
        pixr_engine_close(eng);
        return NULL;
    }
    MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
    copts.mathMode = MTLMathModeFast;
    NSError *err = nil;
    eng->lib = [eng->dev newLibraryWithSource:src options:copts error:&err];
    if (!eng->lib) {
        fprintf(stderr, "pixrenderer: shader compile error: %s\n", [[err localizedDescription] UTF8String]);
        pixr_engine_close(eng);
        return NULL;
    }

    NSString *sfx = eng->act_is_bf16 ? @"bf16" : @"f16";
    NSString *d_name = eng->act_is_bf16 ? @"pixr_gemm_bf16_bf16" : @"pixr_gemm_fp16_f16";
    NSString *dk16_name = eng->act_is_bf16 ? @"pixr_gemm_bf16_k16_bf16" : @"pixr_gemm_fp16_k16_f16";
    NSString *q8g_name = [NSString stringWithFormat:@"pixr_gemm_q8g32_%@", sfx];
    NSString *q8m_name = [NSString stringWithFormat:@"pixr_gemm_q8mlx_%@", sfx];
    for (uint32_t ep = 0; ep < 4u; ep++) {
        eng->p_gemm_dense[ep] = make_pso_epilogue(eng->dev, eng->lib, d_name, ep);
        eng->p_gemm_dense_k16[ep] = make_pso_epilogue(eng->dev, eng->lib, dk16_name, ep);
        eng->p_gemm_q8g32[ep] = make_pso_epilogue(eng->dev, eng->lib, q8g_name, ep);
        eng->p_gemm_q8mlx[ep] = make_pso_epilogue(eng->dev, eng->lib, q8m_name, ep);
    }
    eng->p_gemm_f16_plain = make_pso_epilogue(eng->dev, eng->lib, @"pixr_gemm_fp16_f16", 0u);

    eng->m4lib = try_load_metal4(eng->dev, eng->opt.metal4_mode);
    if (eng->m4lib) {
        NSString *m4_d = eng->act_is_bf16 ? @"pixr_m4_gemm_bf16_bf16" : @"pixr_m4_gemm_fp16_f16";
        NSString *m4_q8g = [NSString stringWithFormat:@"pixr_m4_gemm_q8g32_%@", sfx];
        NSString *m4_q8m = [NSString stringWithFormat:@"pixr_m4_gemm_q8mlx_%@", sfx];
        int ok = 1;
        for (uint32_t ep = 0; ep < 4u; ep++) {
            eng->p_m4_dense[ep] = make_pso_epilogue(eng->dev, eng->m4lib, m4_d, ep);
            eng->p_m4_q8g32[ep] = make_pso_epilogue(eng->dev, eng->m4lib, m4_q8g, ep);
            eng->p_m4_q8mlx[ep] = make_pso_epilogue(eng->dev, eng->m4lib, m4_q8m, ep);
            if (!eng->p_m4_dense[ep] || !eng->p_m4_q8g32[ep] || !eng->p_m4_q8mlx[ep]) ok = 0;
        }
        eng->metal4_active = ok;
    }

    eng->p_add_mod = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_add_mod_%@", sfx]);
    eng->p_adaln = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_adaln_%@", sfx]);
    eng->p_gated_add_norm = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_gated_add_norm_%@", sfx]);
    eng->p_add_adaln = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_add_adaln_%@", sfx]);
    eng->p_rms_rope_heads = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_rms_rope_heads_%@", sfx]);
    eng->p_rms_rope_k_dense = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_rms_rope_write_k_dense_%@", sfx]);
    eng->p_rms_rope_k_int8 = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_rms_rope_write_k_int8_%@", sfx]);
    eng->p_write_v_dense = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_write_v_dense_%@", sfx]);
    eng->p_write_v_int8 = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_write_v_int8_%@", sfx]);
    eng->p_split_heads = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_split_heads_%@", sfx]);
    eng->p_copy_prefix_dense = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_copy_prefix_dense_%@", sfx]);
    eng->p_copy_prefix_int8 = make_pso(eng->dev, eng->lib, @"pixr_copy_prefix_int8");
    eng->p_rot_prefix_dense = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_rotate_prefix_dense_%@", sfx]);
    eng->p_rot_prefix_int8 = make_pso(eng->dev, eng->lib, @"pixr_rotate_prefix_int8");
    eng->p_fa_dense_bc32 = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_fa_dense_bc32_%@", sfx]);
    eng->p_fa_int8_bc32 = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_fa_int8_bc32_%@", sfx]);
    eng->p_fa_dense_bc16 = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_fa_dense_bc16_%@", sfx]);
    eng->p_fa_int8_bc16 = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_fa_int8_bc16_%@", sfx]);
    eng->p_patchify = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_patchify_%@", sfx]);
    eng->p_head_adaln = make_pso(eng->dev, eng->lib, [NSString stringWithFormat:@"pixr_head_adaln_f32_%@", sfx]);
    eng->p_interval_euler = make_pso(eng->dev, eng->lib, @"pixr_interval_head_euler");
    eng->p_relax = make_pso(eng->dev, eng->lib, @"pixr_relax_latent");
    eng->p_pin = make_pso(eng->dev, eng->lib, @"pixr_pin_first_frame");

    eng->p_unshuffle = make_pso(eng->dev, eng->lib, @"pixr_pixel_unshuffle");
    eng->p_chnorm = make_pso(eng->dev, eng->lib, @"pixr_channel_norm_film_silu");
    eng->p_upsample_2x = make_pso(eng->dev, eng->lib, @"pixr_upsample_2x");
    eng->p_conv_tc = make_pso(eng->dev, eng->lib, @"pixr_conv3x3_tc");
    eng->p_conv_gen_f16 = make_pso(eng->dev, eng->lib, @"pixr_conv3x3_general_f16");
    eng->p_conv_gen_f32 = make_pso(eng->dev, eng->lib, @"pixr_conv3x3_general_f32");
    eng->p_dw_time = make_pso(eng->dev, eng->lib, @"pixr_dw_time_silu");
    eng->p_pw_res = make_pso(eng->dev, eng->lib, @"pixr_pw_residual");
    eng->p_down_tc = make_pso(eng->dev, eng->lib, @"pixr_down_time_conv_shortcut");
    eng->p_ro_ln = make_pso(eng->dev, eng->lib, eng->act_is_bf16 ? @"pixr_readout_ln_bf16_to_f16" : @"pixr_readout_ln_f16");
    eng->p_ro_unfold = make_pso(eng->dev, eng->lib, @"pixr_readout_unfold");
    eng->p_ro_concat = make_pso(eng->dev, eng->lib, @"pixr_readout_concat_cur_old");
    eng->p_ro_warp = make_pso(eng->dev, eng->lib, @"pixr_readout_warp_sub");
    eng->p_ro_gate = make_pso(eng->dev, eng->lib, @"pixr_readout_gate_mix");
    eng->p_rgb_u8 = make_pso(eng->dev, eng->lib, @"pixr_rgb_to_uint8");
    eng->p_f16_f32 = make_pso(eng->dev, eng->lib, @"pixr_f16_to_f32");

    char sdir[1024];
    snprintf(sdir, sizeof(sdir), "%s/streaming", weights_dir);
    st_model_t st;
    if (st_model_open_prefix(&st, sdir, "transformer") != 0) {
        fprintf(stderr, "pixrenderer: cannot open transformer safetensors in %s\n", sdir);
        pixr_engine_close(eng);
        return NULL;
    }

    uint32_t D = eng->cfg.dim, FFN = eng->cfg.ffn_dim, L = eng->cfg.num_layers;
    uint32_t lat_elems = eng->cfg.latent_h * eng->cfg.latent_w * eng->cfg.latent_dim;
    eng->patch_w = load_tensor_f32_buf(eng, &st, "patch_embedding.weight", (size_t)D * 4u * eng->cfg.latent_dim);
    if (eng->patch_w) {
        uint32_t C_lat = eng->cfg.latent_dim;
        uint32_t in_dim = 4u * C_lat;
        float *pw = (float *)[eng->patch_w contents];
        float *tmp = malloc((size_t)D * in_dim * sizeof(float));
        if (tmp) {
            for (uint32_t d = 0; d < D; d++) {
                const float *s = pw + (size_t)d * in_dim;
                float *dst = tmp + (size_t)d * in_dim;
                for (uint32_t c = 0; c < C_lat; c++) {
                    dst[0u * C_lat + c] = s[c * 4u + 0u];
                    dst[1u * C_lat + c] = s[c * 4u + 1u];
                    dst[2u * C_lat + c] = s[c * 4u + 2u];
                    dst[3u * C_lat + c] = s[c * 4u + 3u];
                }
            }
            memcpy(pw, tmp, (size_t)D * in_dim * sizeof(float));
            free(tmp);
        }
    }
    eng->patch_b = load_tensor_f32_buf(eng, &st, "patch_embedding.bias", D);
    eng->role_emb = load_tensor_f32_buf(eng, &st, "role_embedding.weight", (size_t)6u * D);
    eng->head_mod = load_tensor_f32_buf(eng, &st, "head.modulation", (size_t)2u * D);

    const st_tensor_t *tnr = st_find(&st, "no_reference");
    const st_tensor_t *tns = st_find(&st, "no_structure");
    eng->no_reference = pixr_alloc(eng, (size_t)lat_elems * sizeof(float), &eng->weights_bytes);
    eng->no_structure = pixr_alloc(eng, (size_t)lat_elems * sizeof(float), &eng->weights_bytes);
    if (tnr && tns) {
        float *dnr = (float *)[eng->no_reference contents];
        float *dns = (float *)[eng->no_structure contents];
        const uint8_t *snr = st_tensor_ptr(&st, tnr);
        const uint8_t *sns = st_tensor_ptr(&st, tns);
        if (eng->cfg.is_converted) {
            for (uint32_t i = 0; i < lat_elems; i++) {
                dnr[i] = read_elem_f32(snr, tnr->dtype, i);
                dns[i] = read_elem_f32(sns, tns->dtype, i);
            }
        } else {
            uint32_t H = eng->cfg.latent_h, W = eng->cfg.latent_w, C = eng->cfg.latent_dim;
            for (uint32_t c = 0; c < C; c++) {
                for (uint32_t y = 0; y < H; y++) {
                    for (uint32_t x = 0; x < W; x++) {
                        size_t sidx = ((size_t)c * H + y) * W + x;
                        size_t didx = ((size_t)y * W + x) * C + c;
                        dnr[didx] = read_elem_f32(snr, tnr->dtype, sidx);
                        dns[didx] = read_elem_f32(sns, tns->dtype, sidx);
                    }
                }
            }
        }
    }

    eng->text_w0 = load_tensor_f32_cpu(&st, "text_embedding.0.weight", (size_t)D * eng->cfg.text_dim);
    eng->text_b0 = load_tensor_f32_cpu(&st, "text_embedding.0.bias", D);
    eng->text_w2 = load_tensor_f32_cpu(&st, "text_embedding.2.weight", (size_t)D * D);
    eng->text_b2 = load_tensor_f32_cpu(&st, "text_embedding.2.bias", D);
    eng->time_w0 = load_tensor_f32_cpu(&st, "time_embedding.0.weight", (size_t)D * eng->cfg.time_dim);
    eng->time_b0 = load_tensor_f32_cpu(&st, "time_embedding.0.bias", D);
    eng->time_w2 = load_tensor_f32_cpu(&st, "time_embedding.2.weight", (size_t)D * D);
    eng->time_b2 = load_tensor_f32_cpu(&st, "time_embedding.2.bias", D);
    eng->tproj_w = load_tensor_f32_cpu(&st, "time_projection.1.weight", (size_t)6u * D * D);
    eng->tproj_b = load_tensor_f32_cpu(&st, "time_projection.1.bias", (size_t)6u * D);

    uint32_t out_dim = 4u * eng->cfg.latent_dim;
    const st_tensor_t *tmw = st_find(&st, "head.head.map_weight");
    if (tmw) {
        const st_tensor_t *tmb = st_find(&st, "head.head.map_bias");
        const st_tensor_t *tmt = st_find(&st, "head.head.map_times");
        eng->n_maps = (uint32_t)tmw->shape[0];
        eng->map_w = load_tensor_f32_buf(eng, &st, "head.head.map_weight", (size_t)eng->n_maps * D * out_dim);
        eng->map_b = load_tensor_f32_buf(eng, &st, "head.head.map_bias", (size_t)eng->n_maps * out_dim);
        const uint8_t *tsrc = st_tensor_ptr(&st, tmt);
        for (uint32_t i = 0; i < eng->n_maps && i < PIXR_MAX_INTERVAL_MAPS; i++) {
            eng->map_times[i][0] = read_elem_f32(tsrc, tmt->dtype, (size_t)i * 2u);
            eng->map_times[i][1] = read_elem_f32(tsrc, tmt->dtype, (size_t)i * 2u + 1u);
        }
    } else {
        const st_tensor_t *tbw = st_find(&st, "head.head.basis_proj.weight");
        const st_tensor_t *tbb = st_find(&st, "head.head.basis_proj.bias");
        if (!tbw || !tbb) {
            fprintf(stderr, "pixrenderer: missing interval head weights\n");
            st_model_close(&st);
            pixr_engine_close(eng);
            return NULL;
        }
        eng->n_maps = pixr_head_intervals(&eng->cfg, eng->map_times, PIXR_MAX_INTERVAL_MAPS);
        eng->map_w = pixr_alloc(eng, (size_t)eng->n_maps * D * out_dim * sizeof(float), &eng->weights_bytes);
        eng->map_b = pixr_alloc(eng, (size_t)eng->n_maps * out_dim * sizeof(float), &eng->weights_bytes);
        pixr_contract_interval_head((const uint16_t *)st_tensor_ptr(&st, tbw),
                                    (const uint16_t *)st_tensor_ptr(&st, tbb),
                                    D, out_dim, eng->cfg.num_basis, eng->cfg.shift,
                                    eng->map_times, eng->n_maps,
                                    (float *)[eng->map_w contents], (float *)[eng->map_b contents]);
    }

    if (L > PIXR_MAX_LAYERS) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
    for (uint32_t l = 0; l < L; l++) {
        pixr_block_t *B = &eng->blocks[l];
        char p[128];
        if (load_linear_kvq(eng, &st, l, D, &B->self_kvq) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.self_attn.o", l);
        if (load_linear_single(eng, &st, p, D, D, &B->self_o) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.self_attn.norm_q.weight", l);
        B->self_norm_q = load_tensor_act(eng, &st, p, D);
        snprintf(p, sizeof(p), "blocks.%u.self_attn.norm_k.weight", l);
        B->self_norm_k = load_tensor_act(eng, &st, p, D);
        snprintf(p, sizeof(p), "blocks.%u.norm3.weight", l);
        B->norm3_w = load_tensor_act(eng, &st, p, D);
        snprintf(p, sizeof(p), "blocks.%u.norm3.bias", l);
        B->norm3_b = load_tensor_act(eng, &st, p, D);
        snprintf(p, sizeof(p), "blocks.%u.cross_attn.q", l);
        if (load_linear_single(eng, &st, p, D, D, &B->cross_q) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.cross_attn.k", l);
        if (load_linear_single(eng, &st, p, D, D, &B->cross_k) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.cross_attn.v", l);
        if (load_linear_single(eng, &st, p, D, D, &B->cross_v) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.cross_attn.o", l);
        if (load_linear_single(eng, &st, p, D, D, &B->cross_o) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.cross_attn.norm_q.weight", l);
        B->cross_norm_q = load_tensor_act(eng, &st, p, D);
        snprintf(p, sizeof(p), "blocks.%u.cross_attn.norm_k.weight", l);
        B->cross_norm_k = load_tensor_act(eng, &st, p, D);
        snprintf(p, sizeof(p), "blocks.%u.ffn.0", l);
        if (load_linear_single(eng, &st, p, FFN, D, &B->ffn_up) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.ffn.2", l);
        if (load_linear_single(eng, &st, p, D, FFN, &B->ffn_dn) != 0) { st_model_close(&st); pixr_engine_close(eng); return NULL; }
        snprintf(p, sizeof(p), "blocks.%u.modulation", l);
        B->modulation = load_tensor_act(eng, &st, p, (size_t)6u * D);
    }
    st_model_close(&st);

    char p_se[1024], p_ae[1024], p_ro[1024];
    snprintf(p_se, sizeof(p_se), "%s/streaming/structure_encoder.safetensors", weights_dir);
    snprintf(p_ae, sizeof(p_ae), "%s/encoders/appearance_encoder.safetensors", weights_dir);
    snprintf(p_ro, sizeof(p_ro), "%s/streaming/readout.safetensors", weights_dir);
    const uint32_t se_dims[3] = {64u, 128u, 256u};
    const uint32_t ae_dims[3] = {96u, 192u, 384u};
    if (load_pixel_encoder(eng, p_se, se_dims, 1, 1, eng->cfg.is_converted, &eng->struct_enc) != 0 ||
        load_pixel_encoder(eng, p_ae, ae_dims, 0, 0, eng->cfg.is_converted, &eng->appear_enc) != 0 ||
        load_readout(eng, p_ro, eng->cfg.is_converted, &eng->readout) != 0) {
        pixr_engine_close(eng);
        return NULL;
    }

    pixr_residency_commit(eng);
    eng->load_sec = pixr_now_sec() - t0;
    return eng;
}

void pixr_engine_close(pixr_engine_t *eng)
{
    if (!eng) return;
    if (eng->residency_set) {
        if (@available(macOS 15.0, *)) {
            id<MTLResidencySet> rset = (id<MTLResidencySet>)eng->residency_set;
            [eng->queue removeResidencySet:rset];
            [rset endResidency];
        }
        eng->residency_set = nil;
    }
    free(eng->text_w0);
    free(eng->text_b0);
    free(eng->text_w2);
    free(eng->text_b2);
    free(eng->time_w0);
    free(eng->time_b0);
    free(eng->time_w2);
    free(eng->time_b2);
    free(eng->tproj_w);
    free(eng->tproj_b);
    eng->dev = nil;
    eng->queue = nil;
    eng->lib = nil;
    eng->m4lib = nil;
    free(eng);
}

const pixr_config_t *pixr_engine_config(const pixr_engine_t *eng) { return &eng->cfg; }
double pixr_engine_weights_gb(const pixr_engine_t *eng) { return (double)eng->weights_bytes / 1e9; }
double pixr_engine_load_sec(const pixr_engine_t *eng) { return eng->load_sec; }
int pixr_engine_metal4_active(const pixr_engine_t *eng) { return eng->metal4_active; }

static void encode_gemm(pixr_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                        const pixr_lin_t *lin, id<MTLBuffer> A, uint32_t M,
                        uint32_t N_override, uint32_t epilogue, uint32_t frame_tokens,
                        uint32_t split_n, id<MTLBuffer> residual, id<MTLBuffer> gate,
                        NSUInteger gate_off, id<MTLBuffer> C)
{
    uint32_t N = N_override ? N_override : lin->N;
    uint32_t K = lin->K;
    uint32_t cfg[8] = {M, N, K, frame_tokens ? frame_tokens : 1u, split_n ? split_n : N, 0u, 0u, 0u};
    id<MTLBuffer> res_b = residual ? residual : A;
    id<MTLBuffer> gate_b = gate ? gate : A;

    if (eng->metal4_active) {
        if (lin->mode == PIXR_W_Q8_MLX) {
            [enc setComputePipelineState:eng->p_m4_q8mlx[epilogue]];
            [enc setBytes:cfg length:32 atIndex:0];
            [enc setBuffer:A offset:0 atIndex:1];
            [enc setBuffer:lin->w offset:0 atIndex:2];
            [enc setBuffer:lin->s offset:0 atIndex:3];
            [enc setBuffer:lin->b_q offset:0 atIndex:4];
            [enc setBuffer:lin->bias offset:0 atIndex:5];
            [enc setBuffer:res_b offset:0 atIndex:6];
            [enc setBuffer:gate_b offset:gate_off atIndex:7];
            [enc setBuffer:C offset:0 atIndex:8];
        } else if (lin->mode == PIXR_W_Q8_G32) {
            [enc setComputePipelineState:eng->p_m4_q8g32[epilogue]];
            [enc setBytes:cfg length:32 atIndex:0];
            [enc setBuffer:A offset:0 atIndex:1];
            [enc setBuffer:lin->w offset:0 atIndex:2];
            [enc setBuffer:lin->s offset:0 atIndex:3];
            [enc setBuffer:lin->bias offset:0 atIndex:4];
            [enc setBuffer:res_b offset:0 atIndex:5];
            [enc setBuffer:gate_b offset:gate_off atIndex:6];
            [enc setBuffer:C offset:0 atIndex:7];
        } else {
            [enc setComputePipelineState:eng->p_m4_dense[epilogue]];
            [enc setBytes:cfg length:32 atIndex:0];
            [enc setBuffer:A offset:0 atIndex:1];
            [enc setBuffer:lin->w offset:0 atIndex:2];
            [enc setBuffer:lin->bias offset:0 atIndex:3];
            [enc setBuffer:res_b offset:0 atIndex:4];
            [enc setBuffer:gate_b offset:gate_off atIndex:5];
            [enc setBuffer:C offset:0 atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(N / 32u, (M + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (lin->mode == PIXR_W_Q8_MLX) {
        [enc setComputePipelineState:eng->p_gemm_q8mlx[epilogue]];
        [enc setBytes:cfg length:32 atIndex:0];
        [enc setBuffer:A offset:0 atIndex:1];
        [enc setBuffer:lin->w offset:0 atIndex:2];
        [enc setBuffer:lin->s offset:0 atIndex:3];
        [enc setBuffer:lin->b_q offset:0 atIndex:4];
        [enc setBuffer:lin->bias offset:0 atIndex:5];
        [enc setBuffer:res_b offset:0 atIndex:6];
        [enc setBuffer:gate_b offset:gate_off atIndex:7];
        [enc setBuffer:C offset:0 atIndex:8];
    } else if (lin->mode == PIXR_W_Q8_G32) {
        [enc setComputePipelineState:eng->p_gemm_q8g32[epilogue]];
        [enc setBytes:cfg length:32 atIndex:0];
        [enc setBuffer:A offset:0 atIndex:1];
        [enc setBuffer:lin->w offset:0 atIndex:2];
        [enc setBuffer:lin->s offset:0 atIndex:3];
        [enc setBuffer:lin->bias offset:0 atIndex:4];
        [enc setBuffer:res_b offset:0 atIndex:5];
        [enc setBuffer:gate_b offset:gate_off atIndex:6];
        [enc setBuffer:C offset:0 atIndex:7];
    } else {
        id<MTLComputePipelineState> pso = (eng->opt.gemm_variant == 1)
            ? eng->p_gemm_dense_k16[epilogue] : eng->p_gemm_dense[epilogue];
        [enc setComputePipelineState:pso];
        [enc setBytes:cfg length:32 atIndex:0];
        [enc setBuffer:A offset:0 atIndex:1];
        [enc setBuffer:lin->w offset:0 atIndex:2];
        [enc setBuffer:lin->bias offset:0 atIndex:3];
        [enc setBuffer:res_b offset:0 atIndex:4];
        [enc setBuffer:gate_b offset:gate_off atIndex:5];
        [enc setBuffer:C offset:0 atIndex:6];
    }
    [enc dispatchThreadgroups:MTLSizeMake(N / 64u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void encode_conv(pixr_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                        const pixr_conv_t *cv, id<MTLBuffer> X, uint32_t N,
                        uint32_t H_in, uint32_t W_in, uint32_t stride, uint32_t pad_mode,
                        uint32_t pre_silu, uint32_t pre_up, id<MTLBuffer> skip,
                        float res_scale, float clip_val, id<MTLBuffer> Y, int out_f32)
{
    uint32_t H_out = pre_up ? (2u * H_in) : (stride == 2u ? (H_in / 2u) : H_in);
    uint32_t W_out = pre_up ? (2u * W_in) : (stride == 2u ? (W_in / 2u) : W_in);
    uint32_t cfg[16] = {
        N, H_in, W_in, cv->c_in,
        H_out, W_out, cv->c_out,
        stride, cv->dil, pad_mode,
        pre_silu, pre_up, skip ? 1u : 0u, clip_val > 0.0f ? 1u : 0u, 0u, 0u
    };
    float fcfg[4] = {res_scale, clip_val, 0.0f, 0.0f};
    if (out_f32) {
        [enc setComputePipelineState:eng->p_conv_gen_f32];
        [enc setBytes:cfg length:64 atIndex:0];
        [enc setBuffer:X offset:0 atIndex:1];
        [enc setBuffer:cv->w offset:0 atIndex:2];
        [enc setBuffer:cv->b offset:0 atIndex:3];
        [enc setBuffer:Y offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(cv->c_out, W_out, N * H_out)
            threadsPerThreadgroup:MTLSizeMake(cv->c_out < 4 ? cv->c_out : 4, 8, 4)];
    } else if ((cv->c_in % 16u == 0u) && (cv->c_out % 16u == 0u)) {
        uint32_t total_m = N * H_out * W_out;
        [enc setComputePipelineState:eng->p_conv_tc];
        [enc setBytes:cfg length:64 atIndex:0];
        [enc setBytes:fcfg length:16 atIndex:1];
        [enc setBuffer:X offset:0 atIndex:2];
        [enc setBuffer:cv->w offset:0 atIndex:3];
        [enc setBuffer:cv->b offset:0 atIndex:4];
        [enc setBuffer:(skip ? skip : X) offset:0 atIndex:5];
        [enc setBuffer:Y offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((cv->c_out + 31u) / 32u, (total_m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        [enc setComputePipelineState:eng->p_conv_gen_f16];
        [enc setBytes:cfg length:64 atIndex:0];
        [enc setBytes:fcfg length:16 atIndex:1];
        [enc setBuffer:X offset:0 atIndex:2];
        [enc setBuffer:cv->w offset:0 atIndex:3];
        [enc setBuffer:cv->b offset:0 atIndex:4];
        [enc setBuffer:(skip ? skip : X) offset:0 atIndex:5];
        [enc setBuffer:Y offset:0 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(cv->c_out, W_out, N * H_out)
            threadsPerThreadgroup:MTLSizeMake(cv->c_out < 8 ? cv->c_out : 8, 8, 4)];
    }
}

static void encode_chnorm(pixr_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                          id<MTLBuffer> X, id<MTLBuffer> w, id<MTLBuffer> scale,
                          id<MTLBuffer> shift, uint32_t rows, uint32_t C,
                          uint32_t do_silu, id<MTLBuffer> Y)
{
    uint32_t cfg[4] = {C, (scale && shift) ? 1u : 0u, do_silu, 0u};
    [enc setComputePipelineState:eng->p_chnorm];
    [enc setBytes:cfg length:16 atIndex:0];
    [enc setBuffer:X offset:0 atIndex:1];
    [enc setBuffer:w offset:0 atIndex:2];
    [enc setBuffer:(scale ? scale : w) offset:0 atIndex:3];
    [enc setBuffer:(shift ? shift : w) offset:0 atIndex:4];
    [enc setBuffer:Y offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static void encode_tmix(pixr_engine_t *eng, id<MTLCommandBuffer> cb,
                        const pixr_tmix_t *tm, id<MTLBuffer> X, id<MTLBuffer> skip,
                        id<MTLBuffer> tmp_dw, id<MTLBuffer> slot, int is_first,
                        uint32_t T, uint32_t H, uint32_t W, id<MTLBuffer> Y)
{
    uint32_t HW = H * W;
    uint32_t C = tm->dim;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    uint32_t cfg[4] = {T, HW, C, is_first ? 1u : 0u};
    [enc setComputePipelineState:eng->p_dw_time];
    [enc setBytes:cfg length:16 atIndex:0];
    [enc setBuffer:slot offset:0 atIndex:1];
    [enc setBuffer:X offset:0 atIndex:2];
    [enc setBuffer:tm->dw_w offset:0 atIndex:3];
    [enc setBuffer:tm->dw_b offset:0 atIndex:4];
    [enc setBuffer:tmp_dw offset:0 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(C, HW, T) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

    uint32_t pcfg[4] = {T * HW, C, C, skip ? 1u : 0u};
    [enc setComputePipelineState:eng->p_pw_res];
    [enc setBytes:pcfg length:16 atIndex:0];
    [enc setBuffer:tmp_dw offset:0 atIndex:1];
    [enc setBuffer:tm->pw_w offset:0 atIndex:2];
    [enc setBuffer:tm->pw_b offset:0 atIndex:3];
    [enc setBuffer:(skip ? skip : tmp_dw) offset:0 atIndex:4];
    [enc setBuffer:Y offset:0 atIndex:5];
    [enc dispatchThreads:MTLSizeMake(C, T * HW, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    size_t frame_bytes = (size_t)HW * C * 2u;
    if (T >= 2u) {
        [blit copyFromBuffer:X sourceOffset:(size_t)(T - 2u) * frame_bytes toBuffer:slot destinationOffset:0 size:2u * frame_bytes];
    } else if (is_first) {
        [blit copyFromBuffer:X sourceOffset:0 toBuffer:slot destinationOffset:0 size:frame_bytes];
        [blit copyFromBuffer:X sourceOffset:0 toBuffer:slot destinationOffset:frame_bytes size:frame_bytes];
    } else {
        [blit copyFromBuffer:slot sourceOffset:frame_bytes toBuffer:slot destinationOffset:0 size:frame_bytes];
        [blit copyFromBuffer:X sourceOffset:0 toBuffer:slot destinationOffset:frame_bytes size:frame_bytes];
    }
    [blit endEncoding];
}

static void run_pixel_encoder(pixr_engine_t *eng, const pixr_encoder_t *pe,
                              id<MTLCommandBuffer> cb, id<MTLBuffer> rgb_u8,
                              uint32_t T_in, uint32_t H_rgb, uint32_t W_rgb,
                              __strong id<MTLBuffer> *slots, int is_first,
                              __strong id<MTLBuffer> *tmp, id<MTLBuffer> out_lat_f32)
{
    uint32_t H0 = H_rgb / 4u, W0 = W_rgb / 4u;
    uint32_t c0 = pe->dims[0], c1 = pe->dims[1], c2 = pe->dims[2];
    uint32_t T1 = is_first ? ((T_in + 1u) / 2u) : (T_in / 2u);
    uint32_t T2 = is_first ? ((T1 + 1u) / 2u) : (T1 / 2u);
    uint32_t H1 = H0 / 2u, W1 = W0 / 2u;
    uint32_t H2 = H1 / 2u, W2 = W1 / 2u;
    int slot_idx = 0;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    uint32_t ucfg[4] = {T_in, H_rgb, W_rgb, 0u};
    [enc setComputePipelineState:eng->p_unshuffle];
    [enc setBytes:ucfg length:16 atIndex:0];
    [enc setBuffer:rgb_u8 offset:0 atIndex:1];
    [enc setBuffer:tmp[0] offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(48, W0, T_in * H0) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];

    encode_conv(eng, enc, &pe->stem_in, tmp[0], T_in, H0, W0, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[1], 0);
    for (int i = 0; i < 2; i++) {
        encode_chnorm(eng, enc, tmp[1], pe->stage0[i].norm1_w, nil, nil, T_in * H0 * W0, c0, 1u, tmp[2]);
        encode_conv(eng, enc, &pe->stage0[i].conv1, tmp[2], T_in, H0, W0, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[0], 0);
        encode_chnorm(eng, enc, tmp[0], pe->stage0[i].norm2_w, nil, nil, T_in * H0 * W0, c0, 1u, tmp[2]);
        encode_conv(eng, enc, &pe->stage0[i].conv2, tmp[2], T_in, H0, W0, 1u, 0u, 0u, 0u, tmp[1], 1.0f, 0.0f, tmp[0], 0);
        id<MTLBuffer> sw = tmp[1]; tmp[1] = tmp[0]; tmp[0] = sw;
    }

    encode_conv(eng, enc, &pe->down1.spatial, tmp[1], T_in, H0, W0, 2u, 2u, 0u, 0u, nil, 0.0f, 0.0f, tmp[2], 0);
    uint32_t d1cfg[12] = {T_in, H0, W0, c0, T1, H1, W1, c1, is_first ? 1u : 0u, pe->down1.shortcut ? 1u : 0u, 0u, 0u};
    [enc setComputePipelineState:eng->p_down_tc];
    [enc setBytes:d1cfg length:48 atIndex:0];
    [enc setBuffer:slots[slot_idx] offset:0 atIndex:1];
    [enc setBuffer:tmp[2] offset:0 atIndex:2];
    [enc setBuffer:pe->down1.tc_w offset:0 atIndex:3];
    [enc setBuffer:pe->down1.tc_b offset:0 atIndex:4];
    [enc setBuffer:tmp[1] offset:0 atIndex:5];
    [enc setBuffer:tmp[0] offset:0 atIndex:6];
    [enc dispatchThreads:MTLSizeMake(c1, W1, T1 * H1) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
    [enc endEncoding];

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    size_t d1_fb = (size_t)H1 * W1 * c1 * 2u;
    [blit copyFromBuffer:tmp[2] sourceOffset:(size_t)(T_in - 1u) * d1_fb toBuffer:slots[slot_idx] destinationOffset:0 size:d1_fb];
    [blit endEncoding];
    slot_idx++;

    for (int i = 0; i < 2; i++) {
        enc = [cb computeCommandEncoder];
        encode_chnorm(eng, enc, tmp[0], pe->stage1[i].norm1_w, pe->stage1[i].film_scale, pe->stage1[i].film_shift, T1 * H1 * W1, c1, 1u, tmp[2]);
        encode_conv(eng, enc, &pe->stage1[i].spatial1, tmp[2], T1, H1, W1, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[1], 0);
        encode_chnorm(eng, enc, tmp[1], pe->stage1[i].norm2_w, nil, nil, T1 * H1 * W1, c1, 1u, tmp[2]);
        encode_conv(eng, enc, &pe->stage1[i].spatial2, tmp[2], T1, H1, W1, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[1], 0);
        [enc endEncoding];
        encode_tmix(eng, cb, &pe->stage1[i].tmix, tmp[1], tmp[0], tmp[2], slots[slot_idx++], is_first, T1, H1, W1, tmp[3]);
        id<MTLBuffer> sw = tmp[0]; tmp[0] = tmp[3]; tmp[3] = sw;
    }

    enc = [cb computeCommandEncoder];
    encode_conv(eng, enc, &pe->down2.spatial, tmp[0], T1, H1, W1, 2u, 2u, 0u, 0u, nil, 0.0f, 0.0f, tmp[2], 0);
    uint32_t d2cfg[12] = {T1, H1, W1, c1, T2, H2, W2, c2, is_first ? 1u : 0u, pe->down2.shortcut ? 1u : 0u, 0u, 0u};
    [enc setComputePipelineState:eng->p_down_tc];
    [enc setBytes:d2cfg length:48 atIndex:0];
    [enc setBuffer:slots[slot_idx] offset:0 atIndex:1];
    [enc setBuffer:tmp[2] offset:0 atIndex:2];
    [enc setBuffer:pe->down2.tc_w offset:0 atIndex:3];
    [enc setBuffer:pe->down2.tc_b offset:0 atIndex:4];
    [enc setBuffer:tmp[0] offset:0 atIndex:5];
    [enc setBuffer:tmp[1] offset:0 atIndex:6];
    [enc dispatchThreads:MTLSizeMake(c2, W2, T2 * H2) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];
    [enc endEncoding];

    blit = [cb blitCommandEncoder];
    size_t d2_fb = (size_t)H2 * W2 * c2 * 2u;
    [blit copyFromBuffer:tmp[2] sourceOffset:(size_t)(T1 - 1u) * d2_fb toBuffer:slots[slot_idx] destinationOffset:0 size:d2_fb];
    [blit endEncoding];
    slot_idx++;

    for (int i = 0; i < 3; i++) {
        enc = [cb computeCommandEncoder];
        encode_chnorm(eng, enc, tmp[1], pe->stage2[i].norm1_w, pe->stage2[i].film_scale, pe->stage2[i].film_shift, T2 * H2 * W2, c2, 1u, tmp[2]);
        encode_conv(eng, enc, &pe->stage2[i].spatial1, tmp[2], T2, H2, W2, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[0], 0);
        encode_chnorm(eng, enc, tmp[0], pe->stage2[i].norm2_w, nil, nil, T2 * H2 * W2, c2, 1u, tmp[2]);
        encode_conv(eng, enc, &pe->stage2[i].spatial2, tmp[2], T2, H2, W2, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[0], 0);
        [enc endEncoding];
        encode_tmix(eng, cb, &pe->stage2[i].tmix, tmp[0], tmp[1], tmp[2], slots[slot_idx++], is_first, T2, H2, W2, tmp[3]);
        id<MTLBuffer> sw = tmp[1]; tmp[1] = tmp[3]; tmp[3] = sw;
    }

    enc = [cb computeCommandEncoder];
    encode_chnorm(eng, enc, tmp[1], pe->out_norm_w, nil, nil, T2 * H2 * W2, c2, 1u, tmp[0]);
    [enc endEncoding];
    if (pe->is_structure) {
        encode_tmix(eng, cb, &pe->head_time, tmp[0], nil, tmp[2], slots[slot_idx++], is_first, T2, H2, W2, tmp[1]);
        enc = [cb computeCommandEncoder];
        encode_conv(eng, enc, &pe->head_conv, tmp[1], T2, H2, W2, 1u, 0u, 0u, 0u, nil, 0.0f, 8.0f, tmp[0], 0);
    } else {
        enc = [cb computeCommandEncoder];
        encode_conv(eng, enc, &pe->head_conv, tmp[0], T2, H2, W2, 1u, 0u, 0u, 0u, nil, 0.0f, 0.0f, tmp[1], 0);
        id<MTLBuffer> sw = tmp[0]; tmp[0] = tmp[1]; tmp[1] = sw;
    }
    uint32_t n_out = T2 * H2 * W2 * 48u;
    [enc setComputePipelineState:eng->p_f16_f32];
    [enc setBytes:&n_out length:4 atIndex:0];
    [enc setBuffer:tmp[0] offset:0 atIndex:1];
    [enc setBuffer:out_lat_f32 offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n_out, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
}

static const pixr_time_entry_t *get_time_embedding(pixr_engine_t *eng, float val)
{
    for (uint32_t i = 0; i < eng->n_time_cache; i++) {
        if (eng->time_cache[i].val == val) return &eng->time_cache[i];
    }
    pixr_time_entry_t *e = &eng->time_cache[eng->n_time_cache < 32u ? eng->n_time_cache++ : 31u];
    e->val = val;
    uint32_t D = eng->cfg.dim, td = eng->cfg.time_dim;
    float sin_e[256];
    pixr_sinusoidal_embedding(td, val, sin_e);
    float h0[3072];
    memcpy(h0, eng->time_b0, D * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)D, (int)td, 1.0f, eng->time_w0, (int)td, sin_e, 1, 1.0f, h0, 1);
    for (uint32_t o = 0; o < D; o++) h0[o] = h0[o] / (1.0f + expf(-h0[o]));
    float h1_silu[3072];
    memcpy(e->emb, eng->time_b2, D * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)D, (int)D, 1.0f, eng->time_w2, (int)D, h0, 1, 1.0f, e->emb, 1);
    for (uint32_t o = 0; o < D; o++) h1_silu[o] = e->emb[o] / (1.0f + expf(-e->emb[o]));
    memcpy(e->mod, eng->tproj_b, (size_t)6u * D * sizeof(float));
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)(6u * D), (int)D, 1.0f, eng->tproj_w, (int)D, h1_silu, 1, 1.0f, e->mod, 1);
    return e;
}

static void fill_time_buffers(pixr_stream_t *st, uint32_t slot, const float *tvals, uint32_t n_frames)
{
    pixr_engine_t *eng = st->eng;
    uint32_t D = eng->cfg.dim;
    uint16_t *tmod = (uint16_t *)[st->b_tmod[slot] contents];
    float *temb = (float *)[st->b_temb[slot] contents];
    for (uint32_t f = 0; f < n_frames; f++) {
        const pixr_time_entry_t *e = get_time_embedding(eng, tvals[f]);
        memcpy(temb + (size_t)f * D, e->emb, D * sizeof(float));
        uint16_t *md = tmod + (size_t)f * 6u * D;
        if (eng->act_is_bf16) {
            for (uint32_t i = 0; i < 6u * D; i++) md[i] = f32_to_bf16(e->mod[i]);
        } else {
            for (uint32_t i = 0; i < 6u * D; i++) md[i] = f32_to_f16(e->mod[i]);
        }
    }
}

static uint32_t find_map_index(const pixr_engine_t *eng, float a, float b)
{
    for (uint32_t i = 0; i < eng->n_maps; i++) {
        if (fabsf(eng->map_times[i][0] - a) < 1e-3f && fabsf(eng->map_times[i][1] - b) < 1e-3f) return i;
    }
    return 0u;
}

static void encode_dit_pass(pixr_stream_t *st, id<MTLCommandBuffer> cb,
                            id<MTLBuffer> lat_f32, uint32_t role, uint32_t n_frames,
                            uint32_t time_slot, uint32_t rope_slot, int keys_only)
{
    pixr_engine_t *eng = st->eng;
    const pixr_config_t *cfg = &eng->cfg;
    uint32_t D = cfg->dim, H = cfg->num_heads, L = cfg->num_layers;
    uint32_t ft = cfg->frame_tokens;
    uint32_t M = n_frames * ft;
    uint32_t KT = st->mem.total_kv_tokens;

    uint32_t wcfg[20];
    memset(wcfg, 0, sizeof(wcfg));
    wcfg[0] = D;
    wcfg[1] = KT;
    wcfg[2] = cfg->time_rope_dim;
    wcfg[3] = st->mem.n_writes;
    for (uint32_t i = 0; i < st->mem.n_writes && i < PIXR_MAX_WRITES; i++) {
        wcfg[4u + i * 3u + 0u] = st->mem.writes[i].dst_start;
        wcfg[4u + i * 3u + 1u] = st->mem.writes[i].src_start;
        wcfg[4u + i * 3u + 2u] = st->mem.writes[i].count;
    }
    uint32_t ranges_flat[16];
    memset(ranges_flat, 0, sizeof(ranges_flat));
    for (uint32_t i = 0; i < st->mem.n_reads && i < PIXR_MAX_RANGES; i++) {
        ranges_flat[2u * i + 0u] = st->mem.reads[i].start;
        ranges_flat[2u * i + 1u] = st->mem.reads[i].count;
    }
    uint32_t cross_ranges[4] = {0u, cfg->text_tokens, 0u, 0u};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    uint32_t pcfg[8] = {n_frames, cfg->latent_h, cfg->latent_w, cfg->latent_dim, D, 0u, 0u, 0u};
    [enc setComputePipelineState:eng->p_patchify];
    [enc setBytes:pcfg length:32 atIndex:0];
    [enc setBuffer:lat_f32 offset:0 atIndex:1];
    [enc setBuffer:eng->patch_w offset:0 atIndex:2];
    [enc setBuffer:eng->patch_b offset:0 atIndex:3];
    [enc setBuffer:eng->role_emb offset:(size_t)role * D * sizeof(float) atIndex:4];
    [enc setBuffer:st->b_x[0] offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, (M + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    int x_cur = 0;
    size_t slab_bytes = (size_t)M * D * 2u;
    size_t mod_slot_bytes = (size_t)n_frames * D * 2u;
    int kv_is_q8 = (eng->opt.kv_mode == PIXR_KV_Q8);
    id<MTLComputePipelineState> p_fa_self = kv_is_q8
        ? (eng->opt.fa_variant == 1 ? eng->p_fa_int8_bc16 : eng->p_fa_int8_bc32)
        : (eng->opt.fa_variant == 1 ? eng->p_fa_dense_bc16 : eng->p_fa_dense_bc32);
    id<MTLComputePipelineState> p_fa_cross = (eng->opt.fa_variant == 1 ? eng->p_fa_dense_bc16 : eng->p_fa_dense_bc32);

    for (uint32_t l = 0; l < L; l++) {
        const pixr_block_t *B = &eng->blocks[l];
        int last_keys = (keys_only && l == L - 1u);

        uint32_t mcfg[2] = {n_frames, D};
        [enc setComputePipelineState:eng->p_add_mod];
        [enc setBytes:mcfg length:8 atIndex:0];
        [enc setBuffer:B->modulation offset:0 atIndex:1];
        [enc setBuffer:st->b_tmod[time_slot] offset:0 atIndex:2];
        [enc setBuffer:st->b_mod_buf offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(6u * n_frames * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t acfg[2] = {ft, D};
        [enc setComputePipelineState:eng->p_adaln];
        [enc setBytes:acfg length:8 atIndex:0];
        [enc setBuffer:st->b_x[x_cur] offset:0 atIndex:1];
        [enc setBuffer:st->b_mod_buf offset:0 * mod_slot_bytes atIndex:2];
        [enc setBuffer:st->b_mod_buf offset:1 * mod_slot_bytes atIndex:3];
        [enc setBuffer:st->b_y offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_gemm(eng, enc, &B->self_kvq, st->b_y, M, last_keys ? (2u * D) : (3u * D),
                    3u, ft, D, nil, nil, 0, st->b_kvq);

        if (kv_is_q8) {
            [enc setComputePipelineState:eng->p_rms_rope_k_int8];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:st->b_kvq offset:0 atIndex:1];
            [enc setBuffer:B->self_norm_k offset:0 atIndex:2];
            [enc setBuffer:st->b_cos[rope_slot] offset:0 atIndex:3];
            [enc setBuffer:st->b_sin[rope_slot] offset:0 atIndex:4];
            [enc setBuffer:st->k_ring[l] offset:0 atIndex:5];
            [enc setBuffer:st->k_scales[l] offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:eng->p_write_v_int8];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:st->b_kvq offset:slab_bytes atIndex:1];
            [enc setBuffer:st->v_ring[l] offset:0 atIndex:2];
            [enc setBuffer:st->v_scales[l] offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:eng->p_rms_rope_k_dense];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:st->b_kvq offset:0 atIndex:1];
            [enc setBuffer:B->self_norm_k offset:0 atIndex:2];
            [enc setBuffer:st->b_cos[rope_slot] offset:0 atIndex:3];
            [enc setBuffer:st->b_sin[rope_slot] offset:0 atIndex:4];
            [enc setBuffer:st->k_ring[l] offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:eng->p_write_v_dense];
            [enc setBytes:wcfg length:sizeof(wcfg) atIndex:0];
            [enc setBuffer:st->b_kvq offset:slab_bytes atIndex:1];
            [enc setBuffer:st->v_ring[l] offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        if (last_keys) break;

        uint32_t rcfg[2] = {D, 1u};
        [enc setComputePipelineState:eng->p_rms_rope_heads];
        [enc setBytes:rcfg length:8 atIndex:0];
        [enc setBuffer:st->b_kvq offset:2u * slab_bytes atIndex:1];
        [enc setBuffer:B->self_norm_q offset:0 atIndex:2];
        [enc setBuffer:st->b_cos[rope_slot] offset:0 atIndex:3];
        [enc setBuffer:st->b_sin[rope_slot] offset:0 atIndex:4];
        [enc setBuffer:st->b_q_heads offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t fa_br = (eng->opt.fa_variant == 1) ? 64u : 32u;
        uint32_t fa_thr = (eng->opt.fa_variant == 1) ? 256u : 128u;
        uint32_t facfg[4] = {M, KT, st->mem.n_reads, H};
        [enc setComputePipelineState:p_fa_self];
        [enc setBytes:facfg length:16 atIndex:0];
        [enc setBuffer:st->b_q_heads offset:0 atIndex:1];
        [enc setBuffer:st->k_ring[l] offset:0 atIndex:2];
        [enc setBuffer:st->v_ring[l] offset:0 atIndex:3];
        if (kv_is_q8) {
            [enc setBuffer:st->k_scales[l] offset:0 atIndex:4];
            [enc setBuffer:st->v_scales[l] offset:0 atIndex:5];
            [enc setBytes:ranges_flat length:sizeof(ranges_flat) atIndex:6];
            [enc setBuffer:st->b_attn_out offset:0 atIndex:7];
        } else {
            [enc setBytes:ranges_flat length:sizeof(ranges_flat) atIndex:4];
            [enc setBuffer:st->b_attn_out offset:0 atIndex:5];
        }
        [enc dispatchThreadgroups:MTLSizeMake((M + fa_br - 1u) / fa_br, H, 1) threadsPerThreadgroup:MTLSizeMake(fa_thr, 1, 1)];

        encode_gemm(eng, enc, &B->self_o, st->b_attn_out, M, D, 0u, ft, D, nil, nil, 0, st->b_proj_out);

        [enc setComputePipelineState:eng->p_gated_add_norm];
        [enc setBytes:acfg length:8 atIndex:0];
        [enc setBuffer:st->b_x[x_cur] offset:0 atIndex:1];
        [enc setBuffer:st->b_proj_out offset:0 atIndex:2];
        [enc setBuffer:st->b_mod_buf offset:2 * mod_slot_bytes atIndex:3];
        [enc setBuffer:B->norm3_w offset:0 atIndex:4];
        [enc setBuffer:B->norm3_b offset:0 atIndex:5];
        [enc setBuffer:st->b_x[1 - x_cur] offset:0 atIndex:6];
        [enc setBuffer:st->b_y offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        x_cur = 1 - x_cur;

        encode_gemm(eng, enc, &B->cross_q, st->b_y, M, D, 0u, ft, D, nil, nil, 0, st->b_kvq);

        uint32_t crcfg[2] = {D, 0u};
        [enc setComputePipelineState:eng->p_rms_rope_heads];
        [enc setBytes:crcfg length:8 atIndex:0];
        [enc setBuffer:st->b_kvq offset:0 atIndex:1];
        [enc setBuffer:B->cross_norm_q offset:0 atIndex:2];
        [enc setBuffer:st->b_cos[rope_slot] offset:0 atIndex:3];
        [enc setBuffer:st->b_sin[rope_slot] offset:0 atIndex:4];
        [enc setBuffer:st->b_q_heads offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t cfacfg[4] = {M, cfg->text_tokens, 1u, H};
        [enc setComputePipelineState:p_fa_cross];
        [enc setBytes:cfacfg length:16 atIndex:0];
        [enc setBuffer:st->b_q_heads offset:0 atIndex:1];
        [enc setBuffer:st->text_k[l] offset:0 atIndex:2];
        [enc setBuffer:st->text_v[l] offset:0 atIndex:3];
        [enc setBytes:cross_ranges length:sizeof(cross_ranges) atIndex:4];
        [enc setBuffer:st->b_attn_out offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((M + fa_br - 1u) / fa_br, H, 1) threadsPerThreadgroup:MTLSizeMake(fa_thr, 1, 1)];

        encode_gemm(eng, enc, &B->cross_o, st->b_attn_out, M, D, 0u, ft, D, nil, nil, 0, st->b_proj_out);

        [enc setComputePipelineState:eng->p_add_adaln];
        [enc setBytes:acfg length:8 atIndex:0];
        [enc setBuffer:st->b_x[x_cur] offset:0 atIndex:1];
        [enc setBuffer:st->b_proj_out offset:0 atIndex:2];
        [enc setBuffer:st->b_mod_buf offset:3 * mod_slot_bytes atIndex:3];
        [enc setBuffer:st->b_mod_buf offset:4 * mod_slot_bytes atIndex:4];
        [enc setBuffer:st->b_x[1 - x_cur] offset:0 atIndex:5];
        [enc setBuffer:st->b_y offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        x_cur = 1 - x_cur;

        encode_gemm(eng, enc, &B->ffn_up, st->b_y, M, cfg->ffn_dim, 1u, ft, cfg->ffn_dim, nil, nil, 0, st->b_ffn_mid);
        encode_gemm(eng, enc, &B->ffn_dn, st->b_ffn_mid, M, D, 2u, ft, D,
                    st->b_x[x_cur], st->b_mod_buf, 5 * mod_slot_bytes, st->b_x[1 - x_cur]);
        x_cur = 1 - x_cur;
    }

    [enc endEncoding];
    if (!keys_only && x_cur != 0) {
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:st->b_x[1] sourceOffset:0 toBuffer:st->b_x[0] destinationOffset:0 size:slab_bytes];
        [blit endEncoding];
    }
}

static void handle_follow_rotation(pixr_stream_t *st, uint32_t offset)
{
    pixr_engine_t *eng = st->eng;
    const pixr_config_t *cfg = &eng->cfg;
    uint32_t end_tok = (1u + 2u * cfg->block_frames) * cfg->frame_tokens;
    uint32_t KT = st->mem.total_kv_tokens;
    uint32_t tdim = cfg->time_rope_dim;
    uint32_t H = cfg->num_heads, L = cfg->num_layers;
    int kv_is_q8 = (eng->opt.kv_mode == PIXR_KV_Q8);

    if (!st->prefix_saved) {
        size_t pbytes = (size_t)H * end_tok * tdim * 2u;
        for (uint32_t l = 0; l < L; l++) {
            st->prefix_orig[l] = pixr_alloc(eng, pbytes, &st->stream_bytes);
        }
        pixr_residency_commit(eng);
    }

    pixr_rotary_time_turn(cfg->head_dim, offset, (float *)[st->b_turn_cos contents], (float *)[st->b_turn_sin contents]);
    uint32_t rcfg[4] = {end_tok, KT, tdim, 0u};

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!st->prefix_saved) {
        for (uint32_t l = 0; l < L; l++) {
            if (kv_is_q8) {
                [enc setComputePipelineState:eng->p_copy_prefix_int8];
                [enc setBytes:rcfg length:16 atIndex:0];
                [enc setBuffer:st->k_ring[l] offset:0 atIndex:1];
                [enc setBuffer:st->k_scales[l] offset:0 atIndex:2];
                [enc setBuffer:st->prefix_orig[l] offset:0 atIndex:3];
            } else {
                [enc setComputePipelineState:eng->p_copy_prefix_dense];
                [enc setBytes:rcfg length:16 atIndex:0];
                [enc setBuffer:st->k_ring[l] offset:0 atIndex:1];
                [enc setBuffer:st->prefix_orig[l] offset:0 atIndex:2];
            }
            [enc dispatchThreads:MTLSizeMake(tdim, end_tok, H) threadsPerThreadgroup:MTLSizeMake(4, 32, 1)];
        }
        st->prefix_saved = 1;
    }
    for (uint32_t l = 0; l < L; l++) {
        if (kv_is_q8) {
            [enc setComputePipelineState:eng->p_rot_prefix_int8];
            [enc setBytes:rcfg length:16 atIndex:0];
            [enc setBuffer:st->prefix_orig[l] offset:0 atIndex:1];
            [enc setBuffer:st->b_turn_cos offset:0 atIndex:2];
            [enc setBuffer:st->b_turn_sin offset:0 atIndex:3];
            [enc setBuffer:st->k_scales[l] offset:0 atIndex:4];
            [enc setBuffer:st->k_ring[l] offset:0 atIndex:5];
        } else {
            [enc setComputePipelineState:eng->p_rot_prefix_dense];
            [enc setBytes:rcfg length:16 atIndex:0];
            [enc setBuffer:st->prefix_orig[l] offset:0 atIndex:1];
            [enc setBuffer:st->b_turn_cos offset:0 atIndex:2];
            [enc setBuffer:st->b_turn_sin offset:0 atIndex:3];
            [enc setBuffer:st->k_ring[l] offset:0 atIndex:4];
        }
        [enc dispatchThreads:MTLSizeMake(tdim / 2u, end_tok, H) threadsPerThreadgroup:MTLSizeMake(2, 64, 1)];
    }
    [enc endEncoding];
    [cb commit];
}

static void encode_readout_res(pixr_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                               const pixr_res_blk_t *rb, id<MTLBuffer> X,
                               id<MTLBuffer> tmp, uint32_t N, uint32_t H, uint32_t W,
                               id<MTLBuffer> Y)
{
    encode_conv(eng, enc, &rb->c0, X, N, H, W, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, tmp, 0);
    encode_conv(eng, enc, &rb->c1, tmp, N, H, W, 1u, 1u, 1u, 0u, X, 0.25f, 0.0f, Y, 0);
}

static void encode_upsample_2x(pixr_engine_t *eng, id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> X, NSUInteger x_off, uint32_t N,
                               uint32_t H_in, uint32_t W_in, uint32_t C_in, id<MTLBuffer> Y)
{
    uint32_t cfg[4] = {N, H_in, W_in, C_in};
    uint32_t c4 = C_in >> 2;
    [enc setComputePipelineState:eng->p_upsample_2x];
    [enc setBytes:cfg length:16 atIndex:0];
    [enc setBuffer:X offset:x_off atIndex:1];
    [enc setBuffer:Y offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(c4, W_in * 2u, N * H_in * 2u)
        threadsPerThreadgroup:MTLSizeMake(c4 < 16u ? c4 : 16u, 8, 2)];
}

static void run_readout_decode(pixr_stream_t *st, id<MTLBuffer> hidden_buf, uint32_t n_lat,
                               float *out_f32, uint8_t *out_u8)
{
    pixr_engine_t *eng = st->eng;
    const pixr_config_t *cfg = &eng->cfg;
    const pixr_readout_t *ro = &eng->readout;
    uint32_t D = cfg->dim, ft = cfg->frame_tokens;
    uint32_t H0 = cfg->grid_h * 8u, W0 = cfg->grid_w * 8u;
    uint32_t H1 = H0 * 2u, W1 = W0 * 2u;
    uint32_t H2 = H1 * 2u, W2 = W1 * 2u;
    size_t frame_f32 = (size_t)H2 * W2 * 3u;
    size_t cur_fb = (size_t)H0 * W0 * 96u * 2u;

    uint32_t out_offset = 0;
    id<MTLCommandBuffer> cb = out_f32 ? nil : [eng->queue commandBuffer];
    for (uint32_t li = 0; li < n_lat; li++) {
        int drop3 = (!st->ro_has_prev);
        uint32_t F = drop3 ? 1u : 4u;
        if (out_f32) cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:eng->p_ro_ln];
        [enc setBytes:&D length:4 atIndex:0];
        [enc setBuffer:hidden_buf offset:(size_t)li * ft * D * 2u atIndex:1];
        [enc setBuffer:ro->norm_w offset:0 atIndex:2];
        [enc setBuffer:ro->norm_b offset:0 atIndex:3];
        [enc setBuffer:st->ro_ln_out offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(ft, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t gcfg[8] = {ft, 8192u, D, 1u, 8192u, 0u, 0u, 0u};
        [enc setComputePipelineState:eng->p_gemm_f16_plain];
        [enc setBytes:gcfg length:32 atIndex:0];
        [enc setBuffer:st->ro_ln_out offset:0 atIndex:1];
        [enc setBuffer:ro->proj_w offset:0 atIndex:2];
        [enc setBuffer:ro->proj_b offset:0 atIndex:3];
        [enc setBuffer:st->ro_ln_out offset:0 atIndex:4];
        [enc setBuffer:st->ro_ln_out offset:0 atIndex:5];
        [enc setBuffer:st->ro_proj_out offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(8192u / 64u, (ft + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t ucfg[8] = {cfg->grid_h, cfg->grid_w, 8u, 32u, drop3 ? 1u : 0u, 0u, 0u, 0u};
        [enc setComputePipelineState:eng->p_ro_unfold];
        [enc setBytes:ucfg length:32 atIndex:0];
        [enc setBuffer:st->ro_proj_out offset:0 atIndex:1];
        [enc setBuffer:st->ro_unfold offset:0 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(32, W0, F * H0) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];

        encode_conv(eng, enc, &ro->enc0, st->ro_unfold, F, H0, W0, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, st->ro_tmp_a, 0);
        encode_readout_res(eng, enc, &ro->enc_res[0], st->ro_tmp_a, st->ro_tmp_b, F, H0, W0, st->ro_cur);
        encode_readout_res(eng, enc, &ro->enc_res[1], st->ro_cur, st->ro_tmp_b, F, H0, W0, st->ro_tmp_a);
        encode_readout_res(eng, enc, &ro->enc_res[2], st->ro_tmp_a, st->ro_tmp_b, F, H0, W0, st->ro_cur);

        uint32_t ccfg[8] = {F, H0, W0, 96u, st->ro_has_prev ? 1u : 0u, 0u, 0u, 0u};
        [enc setComputePipelineState:eng->p_ro_concat];
        [enc setBytes:ccfg length:32 atIndex:0];
        [enc setBuffer:st->ro_cur offset:0 atIndex:1];
        [enc setBuffer:st->ro_prev offset:0 atIndex:2];
        [enc setBuffer:st->ro_cat offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(192, W0, F * H0) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];

        encode_conv(eng, enc, &ro->mot0, st->ro_cat, F, H0, W0, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, st->ro_mot_mid, 0);
        encode_conv(eng, enc, &ro->mot2, st->ro_mot_mid, F, H0, W0, 1u, 1u, 1u, 0u, nil, 0.0f, 0.0f, st->ro_tmp_b, 0);
        encode_conv(eng, enc, &ro->mot4, st->ro_tmp_b, F, H0, W0, 1u, 1u, 1u, 0u, nil, 0.0f, 0.0f, st->ro_mot_out, 1);

        [enc setComputePipelineState:eng->p_ro_warp];
        [enc setBytes:ccfg length:32 atIndex:0];
        [enc setBuffer:st->ro_cur offset:0 atIndex:1];
        [enc setBuffer:st->ro_prev offset:0 atIndex:2];
        [enc setBuffer:st->ro_mot_out offset:0 atIndex:3];
        [enc setBuffer:st->ro_warp offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(96, W0, F * H0) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];

        encode_conv(eng, enc, &ro->align, st->ro_warp, F, H0, W0, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, st->ro_tmp_b, 0);

        [enc setComputePipelineState:eng->p_ro_gate];
        [enc setBytes:ccfg length:32 atIndex:0];
        [enc setBuffer:st->ro_cur offset:0 atIndex:1];
        [enc setBuffer:st->ro_tmp_b offset:0 atIndex:2];
        [enc setBuffer:st->ro_mot_out offset:0 atIndex:3];
        [enc setBuffer:st->ro_tmp_a offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(96, W0, F * H0) threadsPerThreadgroup:MTLSizeMake(16, 8, 2)];

        encode_readout_res(eng, enc, &ro->mix[0], st->ro_tmp_a, st->ro_tmp_b, F, H0, W0, st->ro_warp);
        encode_readout_res(eng, enc, &ro->mix[1], st->ro_warp, st->ro_tmp_b, F, H0, W0, st->ro_tmp_a);
        encode_readout_res(eng, enc, &ro->mix[2], st->ro_tmp_a, st->ro_tmp_b, F, H0, W0, st->ro_warp);
        [enc endEncoding];

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:st->ro_cur sourceOffset:(size_t)(F - 1u) * cur_fb toBuffer:st->ro_prev destinationOffset:0 size:cur_fb];
        [blit endEncoding];
        st->ro_has_prev = 1;

        for (uint32_t fi = 0; fi < F; fi++) {
            id<MTLComputeCommandEncoder> uenc = [cb computeCommandEncoder];
            size_t x_off = (size_t)fi * cur_fb;
            encode_upsample_2x(eng, uenc, st->ro_warp, x_off, 1u, H0, W0, 96u, st->ro_up_tmp);
            encode_conv(eng, uenc, &ro->half0, st->ro_up_tmp, 1u, H1, W1, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, st->ro_half_a, 0);
            encode_readout_res(eng, uenc, &ro->half_res[0], st->ro_half_a, st->ro_half_b, 1u, H1, W1, st->ro_half_a);
            encode_readout_res(eng, uenc, &ro->half_res[1], st->ro_half_a, st->ro_half_b, 1u, H1, W1, st->ro_half_a);
            encode_readout_res(eng, uenc, &ro->half_res[2], st->ro_half_a, st->ro_half_b, 1u, H1, W1, st->ro_half_a);

            encode_upsample_2x(eng, uenc, st->ro_half_a, 0, 1u, H1, W1, 64u, st->ro_up_tmp);
            encode_conv(eng, uenc, &ro->nat0, st->ro_up_tmp, 1u, H2, W2, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, st->ro_nat_a, 0);
            encode_readout_res(eng, uenc, &ro->nat_res[0], st->ro_nat_a, st->ro_nat_b, 1u, H2, W2, st->ro_nat_a);
            encode_readout_res(eng, uenc, &ro->nat_res[1], st->ro_nat_a, st->ro_nat_b, 1u, H2, W2, st->ro_nat_a);
            encode_readout_res(eng, uenc, &ro->nat_res[2], st->ro_nat_a, st->ro_nat_b, 1u, H2, W2, st->ro_nat_a);

            encode_conv(eng, uenc, &ro->rgb, st->ro_nat_a, 1u, H2, W2, 1u, 1u, 0u, 0u, nil, 0.0f, 0.0f, st->ro_rgb_f32, 1);
            if (out_u8) {
                uint32_t ne = (uint32_t)frame_f32;
                [uenc setComputePipelineState:eng->p_rgb_u8];
                [uenc setBytes:&ne length:4 atIndex:0];
                [uenc setBuffer:st->ro_rgb_f32 offset:0 atIndex:1];
                [uenc setBuffer:st->ro_rgb_u8 offset:(size_t)(out_offset + fi) * frame_f32 atIndex:2];
                [uenc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [uenc endEncoding];
            if (out_f32) {
                [cb commit];
                [cb waitUntilCompleted];
                memcpy(out_f32 + (size_t)(out_offset + fi) * frame_f32, [st->ro_rgb_f32 contents], frame_f32 * sizeof(float));
                if (fi + 1u < F) cb = [eng->queue commandBuffer];
            }
        }
        out_offset += F;
    }
    if (!out_f32) {
        [cb commit];
        [cb waitUntilCompleted];
        if (out_u8) {
            memcpy(out_u8, [st->ro_rgb_u8 contents], (size_t)out_offset * frame_f32);
        }
    }
}

pixr_stream_t *pixr_stream_open(pixr_engine_t *eng, const pixr_stream_opts_t *sopt)
{
    pixr_stream_t *st = calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->eng = eng;
    st->fast = sopt->fast;
    st->use_structure = (sopt->strength > 0.0f);
    st->relax = pixr_structure_relaxation(sopt->strength);
    st->rng_state = sopt->seed ? sopt->seed : 13ULL;

    const pixr_config_t *cfg = &eng->cfg;
    uint32_t D = cfg->dim, H = cfg->num_heads, L = cfg->num_layers, ft = cfg->frame_tokens;
    uint32_t bf = cfg->block_frames;
    uint32_t rf = sopt->fast ? cfg->fast_recent_frames : cfg->recent_frames;
    const uint32_t *steps = sopt->fast ? cfg->fast_num_steps : cfg->num_steps;
    st->n_times[0] = pixr_interval_times(steps[0], cfg->shift, cfg->last_step, st->times[0]);
    st->n_times[1] = pixr_interval_times(steps[1], cfg->shift, cfg->last_step, st->times[1]);

    int32_t total_lat = (sopt->num_frames > 0) ? ((sopt->num_frames + 2) / 4 + 1) : -1;
    int has_md = !(total_lat > 0 && (uint32_t)total_lat <= cfg->window_latents);
    pixr_mem_plan_init(&st->mem, ft, bf, rf, has_md, cfg->max_distance, total_lat);

    uint32_t KT = st->mem.total_kv_tokens;
    int kv_is_q8 = (eng->opt.kv_mode == PIXR_KV_Q8);
    size_t kv_bytes = (size_t)H * KT * cfg->head_dim * (kv_is_q8 ? 1u : 2u);
    size_t sc_bytes = (size_t)H * KT * 2u;
    for (uint32_t l = 0; l < L; l++) {
        st->k_ring[l] = pixr_alloc(eng, kv_bytes, &st->stream_bytes);
        st->v_ring[l] = pixr_alloc(eng, kv_bytes, &st->stream_bytes);
        if (kv_is_q8) {
            st->k_scales[l] = pixr_alloc(eng, sc_bytes, &st->stream_bytes);
            st->v_scales[l] = pixr_alloc(eng, sc_bytes, &st->stream_bytes);
        }
    }

    size_t tkv_bytes = (size_t)H * cfg->text_tokens * cfg->head_dim * 2u;
    for (uint32_t l = 0; l < L; l++) {
        st->text_k[l] = pixr_alloc(eng, tkv_bytes, &st->stream_bytes);
        st->text_v[l] = pixr_alloc(eng, tkv_bytes, &st->stream_bytes);
    }

    uint32_t max_M = bf * ft;
    size_t lat_frame_bytes = (size_t)cfg->latent_h * cfg->latent_w * cfg->latent_dim * sizeof(float);
    st->b_anchor = pixr_alloc(eng, lat_frame_bytes, NULL);
    st->b_unsaved_lat = pixr_alloc(eng, (size_t)bf * lat_frame_bytes, NULL);
    st->b_cur_lat = pixr_alloc(eng, (size_t)bf * lat_frame_bytes, NULL);
    st->b_struct_lat = pixr_alloc(eng, (size_t)bf * lat_frame_bytes, NULL);
    st->b_noise_tmp = pixr_alloc(eng, (size_t)bf * lat_frame_bytes, NULL);

    st->b_x[0] = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);
    st->b_x[1] = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);
    st->b_y = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);
    st->b_kvq = pixr_alloc(eng, (size_t)3u * max_M * D * 2u, NULL);
    st->b_q_heads = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);
    st->b_attn_out = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);
    st->b_proj_out = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);
    st->b_ffn_mid = pixr_alloc(eng, (size_t)max_M * cfg->ffn_dim * 2u, NULL);
    st->b_mod_buf = pixr_alloc(eng, (size_t)6u * bf * D * 2u, NULL);
    for (int i = 0; i < 8; i++) {
        st->b_tmod[i] = pixr_alloc(eng, (size_t)6u * bf * D * 2u, NULL);
        st->b_temb[i] = pixr_alloc(eng, (size_t)bf * D * sizeof(float), NULL);
    }
    st->b_head_y = pixr_alloc(eng, (size_t)max_M * D * sizeof(float), NULL);
    for (int i = 0; i < 2; i++) {
        st->b_cos[i] = pixr_alloc(eng, (size_t)max_M * (cfg->head_dim / 2u) * sizeof(float), NULL);
        st->b_sin[i] = pixr_alloc(eng, (size_t)max_M * (cfg->head_dim / 2u) * sizeof(float), NULL);
    }
    st->b_turn_cos = pixr_alloc(eng, (size_t)(cfg->time_rope_dim / 2u) * sizeof(float), NULL);
    st->b_turn_sin = pixr_alloc(eng, (size_t)(cfg->time_rope_dim / 2u) * sizeof(float), NULL);
    st->b_last_hidden = pixr_alloc(eng, (size_t)max_M * D * 2u, NULL);

    uint32_t H_rgb = cfg->latent_h * 16u, W_rgb = cfg->latent_w * 16u;
    uint32_t H0 = H_rgb / 4u, W0 = W_rgb / 4u;
    uint32_t H1 = H0 / 2u, W1 = W0 / 2u;
    uint32_t H2 = H1 / 2u, W2 = W1 / 2u;
    st->b_rgb_in = pixr_alloc(eng, (size_t)12u * H_rgb * W_rgb * 3u, NULL);
    size_t enc_max = (size_t)12u * H0 * W0 * 96u * 2u;
    if ((size_t)12u * H1 * W1 * 192u * 2u > enc_max) enc_max = (size_t)12u * H1 * W1 * 192u * 2u;
    for (int i = 0; i < 4; i++) st->enc_tmp[i] = pixr_alloc(eng, enc_max, NULL);
    size_t slot_sizes[8] = {
        (size_t)H1 * W1 * 192u * 2u,
        (size_t)2u * H1 * W1 * 192u * 2u,
        (size_t)2u * H1 * W1 * 192u * 2u,
        (size_t)H2 * W2 * 384u * 2u,
        (size_t)2u * H2 * W2 * 384u * 2u,
        (size_t)2u * H2 * W2 * 384u * 2u,
        (size_t)2u * H2 * W2 * 384u * 2u,
        (size_t)2u * H2 * W2 * 256u * 2u
    };
    for (int i = 0; i < 8; i++) st->enc_slots[i] = pixr_alloc(eng, slot_sizes[i], NULL);

    uint32_t rH0 = cfg->grid_h * 8u, rW0 = cfg->grid_w * 8u;
    uint32_t rH1 = rH0 * 2u, rW1 = rW0 * 2u;
    uint32_t rH2 = rH1 * 2u, rW2 = rW1 * 2u;
    st->ro_prev = pixr_alloc(eng, (size_t)rH0 * rW0 * 96u * 2u, NULL);
    st->ro_ln_out = pixr_alloc(eng, (size_t)ft * D * 2u, NULL);
    st->ro_proj_out = pixr_alloc(eng, (size_t)ft * 8192u * 2u, NULL);
    st->ro_unfold = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 32u * 2u, NULL);
    st->ro_cur = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 96u * 2u, NULL);
    st->ro_cat = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 192u * 2u, NULL);
    st->ro_mot_mid = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 48u * 2u, NULL);
    st->ro_mot_out = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 3u * sizeof(float), NULL);
    st->ro_warp = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 96u * 2u, NULL);
    st->ro_tmp_a = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 96u * 2u, NULL);
    st->ro_tmp_b = pixr_alloc(eng, (size_t)4u * rH0 * rW0 * 96u * 2u, NULL);
    st->ro_half_a = pixr_alloc(eng, (size_t)rH1 * rW1 * 64u * 2u, NULL);
    st->ro_half_b = pixr_alloc(eng, (size_t)rH1 * rW1 * 64u * 2u, NULL);
    st->ro_nat_a = pixr_alloc(eng, (size_t)rH2 * rW2 * 32u * 2u, NULL);
    st->ro_nat_b = pixr_alloc(eng, (size_t)rH2 * rW2 * 32u * 2u, NULL);
    st->ro_up_tmp = pixr_alloc(eng, (size_t)rH2 * rW2 * 64u * 2u, NULL);
    st->ro_rgb_f32 = pixr_alloc(eng, (size_t)rH2 * rW2 * 3u * sizeof(float), NULL);
    st->ro_rgb_u8 = pixr_alloc(eng, (size_t)4u * bf * rH2 * rW2 * 3u, NULL);

    pixr_residency_commit(eng);

    if (sopt->noise && sopt->noise_frames > 0) {
        size_t n_elems = (size_t)sopt->noise_frames * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
        st->noise_tape = malloc(n_elems * sizeof(float));
        memcpy(st->noise_tape, sopt->noise, n_elems * sizeof(float));
        st->noise_frames = sopt->noise_frames;
    } else if (total_lat > 0) {
        size_t n_elems = (size_t)total_lat * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
        st->noise_tape = malloc(n_elems * sizeof(float));
        pixr_randn_fill(&st->rng_state, st->noise_tape, n_elems);
        st->noise_frames = (uint32_t)total_lat;
    }
    if (sopt->structure_noise && sopt->structure_noise_frames > 0) {
        size_t n_elems = (size_t)sopt->structure_noise_frames * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
        st->struct_noise_tape = malloc(n_elems * sizeof(float));
        memcpy(st->struct_noise_tape, sopt->structure_noise, n_elems * sizeof(float));
        st->struct_noise_frames = sopt->structure_noise_frames;
    } else if (st->relax > 0.0f && total_lat > 0) {
        size_t n_elems = (size_t)total_lat * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
        st->struct_noise_tape = malloc(n_elems * sizeof(float));
        pixr_randn_fill(&st->rng_state, st->struct_noise_tape, n_elems);
        st->struct_noise_frames = (uint32_t)total_lat;
    }

    uint32_t T_txt = cfg->text_tokens;
    uint32_t n_valid = (sopt->text && sopt->text_len > 0)
        ? (sopt->text_len < T_txt ? sopt->text_len : T_txt) : 0u;
    uint32_t n_rows = (n_valid < T_txt) ? (n_valid + 1u) : T_txt;
    float *txt_h0 = malloc((size_t)n_rows * D * sizeof(float));
    float *txt_h2 = malloc((size_t)n_rows * D * sizeof(float));
    for (uint32_t r = 0; r < n_rows; r++) {
        memcpy(txt_h0 + (size_t)r * D, eng->text_b0, D * sizeof(float));
        memcpy(txt_h2 + (size_t)r * D, eng->text_b2, D * sizeof(float));
    }
    if (n_valid > 0u) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)n_valid, (int)D, (int)cfg->text_dim,
                    1.0f, sopt->text, (int)cfg->text_dim,
                    eng->text_w0, (int)cfg->text_dim,
                    1.0f, txt_h0, (int)D);
    }
    for (size_t i = 0; i < (size_t)n_rows * D; i++) {
        float acc = txt_h0[i];
        float c = 0.7978845608028654f * (acc + 0.044715f * acc * acc * acc);
        txt_h0[i] = (acc > 10.0f) ? acc : (acc < -10.0f ? 0.0f : 0.5f * acc * (1.0f + tanhf(c)));
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)n_rows, (int)D, (int)D,
                1.0f, txt_h0, (int)D,
                eng->text_w2, (int)D,
                1.0f, txt_h2, (int)D);
    uint16_t *tx_dst = (uint16_t *)[st->b_y contents];
    for (uint32_t r = 0; r < n_rows; r++) {
        const float *sr = txt_h2 + (size_t)r * D;
        uint16_t *dr = tx_dst + (size_t)r * D;
        if (eng->act_is_bf16) {
            for (uint32_t i = 0; i < D; i++) dr[i] = f32_to_bf16(sr[i]);
        } else {
            for (uint32_t i = 0; i < D; i++) dr[i] = f32_to_f16(sr[i]);
        }
    }
    for (uint32_t r = n_rows; r < T_txt; r++) {
        memcpy(tx_dst + (size_t)r * D, tx_dst + (size_t)(n_rows - 1u) * D, D * sizeof(uint16_t));
    }
    free(txt_h0);
    free(txt_h2);

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    uint32_t crcfg[2] = {D, 0u};
    for (uint32_t l = 0; l < L; l++) {
        encode_gemm(eng, enc, &eng->blocks[l].cross_k, st->b_y, T_txt, D, 0u, 1u, D, nil, nil, 0, st->b_kvq);
        [enc setComputePipelineState:eng->p_rms_rope_heads];
        [enc setBytes:crcfg length:8 atIndex:0];
        [enc setBuffer:st->b_kvq offset:0 atIndex:1];
        [enc setBuffer:eng->blocks[l].cross_norm_k offset:0 atIndex:2];
        [enc setBuffer:st->b_cos[0] offset:0 atIndex:3];
        [enc setBuffer:st->b_sin[0] offset:0 atIndex:4];
        [enc setBuffer:st->text_k[l] offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(T_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        encode_gemm(eng, enc, &eng->blocks[l].cross_v, st->b_y, T_txt, D, 0u, 1u, D, nil, nil, 0, st->b_kvq);
        [enc setComputePipelineState:eng->p_split_heads];
        [enc setBytes:&D length:4 atIndex:0];
        [enc setBuffer:st->b_kvq offset:0 atIndex:1];
        [enc setBuffer:st->text_v[l] offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(T_txt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    uint32_t role = PIXR_ROLE_NO_REFERENCE;
    id<MTLBuffer> ref_lat = eng->no_reference;
    const uint8_t *ref_rgb = NULL;
    if (sopt->first_frame_rgb) {
        role = PIXR_ROLE_FIRST_FRAME;
        ref_rgb = sopt->first_frame_rgb;
        st->has_anchor = 1;
    } else if (sopt->reference_image_rgb) {
        role = PIXR_ROLE_REFERENCE_IMAGE;
        ref_rgb = sopt->reference_image_rgb;
    }
    if (ref_rgb) {
        memcpy([st->b_rgb_in contents], ref_rgb, (size_t)H_rgb * W_rgb * 3u);
        id<MTLCommandBuffer> acb = [eng->queue commandBuffer];
        run_pixel_encoder(eng, &eng->appear_enc, acb, st->b_rgb_in, 1u, H_rgb, W_rgb,
                          st->enc_slots, 1, st->enc_tmp, st->b_anchor);
        [acb commit];
        [acb waitUntilCompleted];
        ref_lat = st->b_anchor;
    }

    pixr_mem_plan_reference(&st->mem);
    float t0 = 0.0f;
    fill_time_buffers(st, 0u, &t0, 1u);
    uint32_t ref_pos = PIXR_REF_POSITION;
    pixr_rotary_frames(cfg->head_dim, cfg->grid_h, cfg->grid_w, &ref_pos, 1u,
                       (float *)[st->b_cos[0] contents], (float *)[st->b_sin[0] contents]);
    id<MTLCommandBuffer> rcb = [eng->queue commandBuffer];
    encode_dit_pass(st, rcb, ref_lat, role, 1u, 0u, 0u, 1);
    [rcb commit];
    [rcb waitUntilCompleted];

    uint64_t cur_alloc = (uint64_t)[eng->dev currentAllocatedSize];
    if (cur_alloc > st->peak_bytes) st->peak_bytes = cur_alloc;
    return st;
}

void pixr_stream_close(pixr_stream_t *st)
{
    if (!st) return;
    pixr_engine_t *eng = st->eng;
    uint32_t L = eng->cfg.num_layers;
    for (uint32_t l = 0; l < L; l++) {
        pixr_residency_remove(eng, st->k_ring[l]);
        pixr_residency_remove(eng, st->v_ring[l]);
        pixr_residency_remove(eng, st->k_scales[l]);
        pixr_residency_remove(eng, st->v_scales[l]);
        pixr_residency_remove(eng, st->prefix_orig[l]);
        pixr_residency_remove(eng, st->text_k[l]);
        pixr_residency_remove(eng, st->text_v[l]);
        st->k_ring[l] = nil;
        st->v_ring[l] = nil;
        st->k_scales[l] = nil;
        st->v_scales[l] = nil;
        st->prefix_orig[l] = nil;
        st->text_k[l] = nil;
        st->text_v[l] = nil;
    }
    id<MTLBuffer> scratch[] = {
        st->b_anchor, st->b_unsaved_lat, st->b_cur_lat, st->b_struct_lat, st->b_noise_tmp,
        st->b_x[0], st->b_x[1], st->b_y, st->b_kvq, st->b_q_heads, st->b_attn_out,
        st->b_proj_out, st->b_ffn_mid, st->b_mod_buf, st->b_head_y,
        st->b_cos[0], st->b_cos[1], st->b_sin[0], st->b_sin[1],
        st->b_turn_cos, st->b_turn_sin, st->b_last_hidden, st->b_rgb_in,
        st->ro_prev, st->ro_ln_out, st->ro_proj_out, st->ro_unfold, st->ro_cur,
        st->ro_cat, st->ro_mot_mid, st->ro_mot_out, st->ro_warp, st->ro_tmp_a,
        st->ro_tmp_b, st->ro_half_a, st->ro_half_b, st->ro_nat_a, st->ro_nat_b,
        st->ro_up_tmp, st->ro_rgb_f32, st->ro_rgb_u8
    };
    for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); i++) {
        pixr_residency_remove(eng, scratch[i]);
    }
    for (int i = 0; i < 8; i++) {
        pixr_residency_remove(eng, st->b_tmod[i]);
        pixr_residency_remove(eng, st->b_temb[i]);
        pixr_residency_remove(eng, st->enc_slots[i]);
    }
    for (int i = 0; i < 4; i++) pixr_residency_remove(eng, st->enc_tmp[i]);
    pixr_residency_commit(eng);
    st->b_anchor = nil; st->b_unsaved_lat = nil; st->b_cur_lat = nil;
    st->b_struct_lat = nil; st->b_noise_tmp = nil;
    st->b_x[0] = nil; st->b_x[1] = nil; st->b_y = nil; st->b_kvq = nil;
    st->b_q_heads = nil; st->b_attn_out = nil; st->b_proj_out = nil;
    st->b_ffn_mid = nil; st->b_mod_buf = nil;
    for (int i = 0; i < 8; i++) { st->b_tmod[i] = nil; st->b_temb[i] = nil; }
    st->b_head_y = nil;
    for (int i = 0; i < 2; i++) { st->b_cos[i] = nil; st->b_sin[i] = nil; }
    st->b_turn_cos = nil; st->b_turn_sin = nil; st->b_last_hidden = nil;
    st->b_rgb_in = nil;
    for (int i = 0; i < 8; i++) st->enc_slots[i] = nil;
    for (int i = 0; i < 4; i++) st->enc_tmp[i] = nil;
    st->ro_prev = nil; st->ro_ln_out = nil; st->ro_proj_out = nil;
    st->ro_unfold = nil; st->ro_cur = nil; st->ro_cat = nil;
    st->ro_mot_mid = nil; st->ro_mot_out = nil; st->ro_warp = nil;
    st->ro_tmp_a = nil; st->ro_tmp_b = nil; st->ro_half_a = nil;
    st->ro_half_b = nil; st->ro_nat_a = nil; st->ro_nat_b = nil;
    st->ro_up_tmp = nil; st->ro_rgb_f32 = nil; st->ro_rgb_u8 = nil;
    free(st->noise_tape);
    free(st->struct_noise_tape);
    free(st);
}

uint32_t pixr_stream_next_frames(const pixr_stream_t *st)
{
    return 4u * st->eng->cfg.block_frames - (st->block == 0u ? 3u : 0u);
}

double pixr_stream_memory_gb(const pixr_stream_t *st)
{
    return (double)st->stream_bytes / 1e9;
}

double pixr_stream_peak_gb(const pixr_stream_t *st)
{
    return (double)st->peak_bytes / 1e9;
}

int pixr_stream_last_latent(const pixr_stream_t *st, float *out_f32)
{
    if (!st->has_unsaved) return -1;
    const pixr_config_t *cfg = &st->eng->cfg;
    size_t n = (size_t)st->unsaved_n * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
    memcpy(out_f32, [st->b_unsaved_lat contents], n * sizeof(float));
    return 0;
}

int pixr_stream_last_hidden(const pixr_stream_t *st, float *out_f32)
{
    const pixr_config_t *cfg = &st->eng->cfg;
    size_t n = (size_t)st->unsaved_n * cfg->frame_tokens * cfg->dim;
    const uint16_t *src = (const uint16_t *)[st->b_last_hidden contents];
    if (st->eng->act_is_bf16) {
        for (size_t i = 0; i < n; i++) out_f32[i] = bf16_to_f32(src[i]);
    } else {
        for (size_t i = 0; i < n; i++) out_f32[i] = f16_to_f32(src[i]);
    }
    return 0;
}

int pixr_stream_render_block(pixr_stream_t *st, const uint8_t *structure_rgb, uint32_t n_frames,
                             float *out_f32, uint8_t *out_u8, pixr_block_stats_t *stats)
{
    if (st->ended) return -1;
    pixr_engine_t *eng = st->eng;
    const pixr_config_t *cfg = &eng->cfg;
    uint32_t expected = pixr_stream_next_frames(st);
    if (n_frames == 0u || n_frames > expected || (expected - n_frames) % 4u != 0u) return -1;

    double t_block0 = pixr_now_sec();
    double t_save = 0.0, t_senc = 0.0, t_sdit = 0.0, t_den = 0.0, t_ro = 0.0;
    int prof = eng->opt.profile_passes;
    uint32_t n = (n_frames + 3u) / 4u;
    uint32_t H_rgb = cfg->latent_h * 16u, W_rgb = cfg->latent_w * 16u;
    size_t lat_frame_elems = (size_t)cfg->latent_h * cfg->latent_w * cfg->latent_dim;

    if (st->has_unsaved) {
        double ts0 = pixr_now_sec();
        float zeros[8] = {0};
        fill_time_buffers(st, 0u, zeros, st->unsaved_n);
        uint32_t pos_save[8];
        for (uint32_t i = 0; i < st->unsaved_n; i++) pos_save[i] = st->unsaved_first + i + PIXR_VIDEO_POSITION;
        pixr_rotary_frames(cfg->head_dim, cfg->grid_h, cfg->grid_w, pos_save, st->unsaved_n,
                           (float *)[st->b_cos[0] contents], (float *)[st->b_sin[0] contents]);
        pixr_mem_plan_video(&st->mem, st->unsaved_block, st->unsaved_n);
        id<MTLCommandBuffer> scb = [eng->queue commandBuffer];
        encode_dit_pass(st, scb, st->b_unsaved_lat, PIXR_ROLE_VIDEO, st->unsaved_n, 0u, 0u, 1);
        [scb commit];
        if (prof) {
            [scb waitUntilCompleted];
            t_save = (pixr_now_sec() - ts0) * 1e3;
        }
        st->has_unsaved = 0;
    }

    uint32_t role = PIXR_ROLE_NO_STRUCTURE;
    if (st->use_structure) {
        double te0 = pixr_now_sec();
        role = PIXR_ROLE_STRUCTURE;
        memcpy([st->b_rgb_in contents], structure_rgb, (size_t)n_frames * H_rgb * W_rgb * 3u);
        id<MTLCommandBuffer> ecb = [eng->queue commandBuffer];
        run_pixel_encoder(eng, &eng->struct_enc, ecb, st->b_rgb_in, n_frames, H_rgb, W_rgb,
                          st->enc_slots, !st->enc_has_cache, st->enc_tmp, st->b_struct_lat);
        st->enc_has_cache = 1;
        if (st->relax > 0.0f) {
            size_t tot = (size_t)n * lat_frame_elems;
            if (st->struct_noise_tape && st->latents + n <= st->struct_noise_frames) {
                memcpy([st->b_noise_tmp contents], st->struct_noise_tape + (size_t)st->latents * lat_frame_elems,
                       tot * sizeof(float));
            } else {
                pixr_randn_fill(&st->rng_state, (float *)[st->b_noise_tmp contents], tot);
            }
            id<MTLComputeCommandEncoder> renc = [ecb computeCommandEncoder];
            uint32_t ne = (uint32_t)tot;
            [renc setComputePipelineState:eng->p_relax];
            [renc setBytes:&ne length:4 atIndex:0];
            [renc setBytes:&st->relax length:4 atIndex:1];
            [renc setBuffer:st->b_noise_tmp offset:0 atIndex:2];
            [renc setBuffer:st->b_struct_lat offset:0 atIndex:3];
            [renc dispatchThreads:MTLSizeMake(ne, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [renc endEncoding];
        }
        [ecb commit];
        if (prof) {
            [ecb waitUntilCompleted];
            t_senc = (pixr_now_sec() - te0) * 1e3;
        }
    } else {
        float *dst = (float *)[st->b_struct_lat contents];
        const float *ns = (const float *)[eng->no_structure contents];
        for (uint32_t f = 0; f < n; f++) memcpy(dst + (size_t)f * lat_frame_elems, ns, lat_frame_elems * sizeof(float));
    }

    double tsd0 = pixr_now_sec();
    uint32_t new_off = 0;
    if (pixr_mem_plan_structure(&st->mem, st->block, n, &new_off)) {
        handle_follow_rotation(st, new_off);
    }
    float stimes[8];
    for (uint32_t i = 0; i < n; i++) stimes[i] = pixr_model_time(st->relax);
    fill_time_buffers(st, 1u, stimes, n);
    uint32_t pos[8];
    for (uint32_t i = 0; i < n; i++) pos[i] = st->latents + i + PIXR_VIDEO_POSITION;
    pixr_rotary_frames(cfg->head_dim, cfg->grid_h, cfg->grid_w, pos, n,
                       (float *)[st->b_cos[1] contents], (float *)[st->b_sin[1] contents]);
    id<MTLCommandBuffer> sdcb = [eng->queue commandBuffer];
    encode_dit_pass(st, sdcb, st->b_struct_lat, role, n, 1u, 1u, 1);
    [sdcb commit];
    if (prof) {
        [sdcb waitUntilCompleted];
        t_sdit = (pixr_now_sec() - tsd0) * 1e3;
    }

    double td0 = pixr_now_sec();
    size_t tot_lat = (size_t)n * lat_frame_elems;
    if (st->noise_tape && st->latents + n <= st->noise_frames) {
        memcpy([st->b_cur_lat contents], st->noise_tape + (size_t)st->latents * lat_frame_elems,
               tot_lat * sizeof(float));
    } else {
        pixr_randn_fill(&st->rng_state, (float *)[st->b_cur_lat contents], tot_lat);
    }
    int pin0 = (st->has_anchor && st->block == 0u);
    if (pin0) {
        memcpy([st->b_cur_lat contents], [st->b_anchor contents], lat_frame_elems * sizeof(float));
    }

    uint32_t sched_idx = (st->block == 0u) ? 0u : 1u;
    uint32_t n_ts = st->n_times[sched_idx];
    pixr_mem_plan_video(&st->mem, st->block, n);

    id<MTLCommandBuffer> last_dcb = nil;
    for (uint32_t si = 0; si + 1u < n_ts; si++) {
        float t_start = st->times[sched_idx][si];
        float t_end = st->times[sched_idx][si + 1u];
        float begins[8], ends[8];
        for (uint32_t f = 0; f < n; f++) {
            begins[f] = (pin0 && f == 0u) ? 0.0f : pixr_model_time(t_start);
            ends[f] = (pin0 && f == 0u) ? 0.0f : pixr_model_time(t_end);
        }
        uint32_t tslot = 2u + si;
        fill_time_buffers(st, tslot, begins, n);

        id<MTLCommandBuffer> dcb = [eng->queue commandBuffer];
        encode_dit_pass(st, dcb, st->b_cur_lat, PIXR_ROLE_VIDEO, n, tslot, 1u, 0);

        id<MTLComputeCommandEncoder> henc = [dcb computeCommandEncoder];
        uint32_t hcfg[2] = {cfg->frame_tokens, cfg->dim};
        [henc setComputePipelineState:eng->p_head_adaln];
        [henc setBytes:hcfg length:8 atIndex:0];
        [henc setBuffer:st->b_x[0] offset:0 atIndex:1];
        [henc setBuffer:eng->head_mod offset:0 atIndex:2];
        [henc setBuffer:st->b_temb[tslot] offset:0 atIndex:3];
        [henc setBuffer:st->b_head_y offset:0 atIndex:4];
        [henc dispatchThreadgroups:MTLSizeMake(n * cfg->frame_tokens, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t ecfg[16];
        memset(ecfg, 0, sizeof(ecfg));
        ecfg[0] = n;
        ecfg[1] = cfg->grid_h;
        ecfg[2] = cfg->grid_w;
        ecfg[3] = cfg->latent_dim;
        ecfg[4] = cfg->dim;
        ecfg[5] = pin0 ? 1u : 0u;
        for (uint32_t f = 0; f < n; f++) ecfg[6u + f] = find_map_index(eng, begins[f], ends[f]);
        float dt = t_end - t_start;
        [henc setComputePipelineState:eng->p_interval_euler];
        [henc setBytes:ecfg length:sizeof(ecfg) atIndex:0];
        [henc setBytes:&dt length:4 atIndex:1];
        [henc setBuffer:st->b_head_y offset:0 atIndex:2];
        [henc setBuffer:eng->map_w offset:0 atIndex:3];
        [henc setBuffer:eng->map_b offset:0 atIndex:4];
        [henc setBuffer:st->b_anchor offset:0 atIndex:5];
        [henc setBuffer:st->b_cur_lat offset:0 atIndex:6];
        [henc dispatchThreadgroups:MTLSizeMake((4u * cfg->latent_dim + 31u) / 32u, (cfg->frame_tokens + 31u) / 32u, n)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [henc endEncoding];

        if (si + 2u == n_ts) {
            id<MTLBlitCommandEncoder> blit = [dcb blitCommandEncoder];
            [blit copyFromBuffer:st->b_x[0] sourceOffset:0 toBuffer:st->b_last_hidden destinationOffset:0
                            size:(size_t)n * cfg->frame_tokens * cfg->dim * 2u];
            [blit copyFromBuffer:st->b_cur_lat sourceOffset:0 toBuffer:st->b_unsaved_lat destinationOffset:0
                            size:tot_lat * sizeof(float)];
            [blit endEncoding];
        }
        [dcb commit];
        last_dcb = dcb;
    }
    if (prof && last_dcb) {
        [last_dcb waitUntilCompleted];
        t_den = (pixr_now_sec() - td0) * 1e3;
    }

    double tro0 = pixr_now_sec();
    run_readout_decode(st, st->b_last_hidden, n, out_f32, out_u8);
    if (prof) t_ro = (pixr_now_sec() - tro0) * 1e3;

    st->has_unsaved = 1;
    st->unsaved_block = st->block;
    st->unsaved_first = st->latents;
    st->unsaved_n = n;
    st->ended = (n_frames < expected);
    st->block += 1u;
    st->latents += n;

    uint64_t cur_alloc = (uint64_t)[eng->dev currentAllocatedSize];
    if (cur_alloc > st->peak_bytes) st->peak_bytes = cur_alloc;

    if (stats) {
        stats->total_ms = (pixr_now_sec() - t_block0) * 1e3;
        stats->save_ms = t_save;
        stats->structure_enc_ms = t_senc;
        stats->structure_dit_ms = t_sdit;
        stats->denoise_ms = t_den;
        stats->readout_ms = t_ro;
        stats->out_frames = n_frames;
    }
    return 0;
}

int pixr_engine_bench_kernels(pixr_engine_t *eng)
{
    uint32_t M = 2640u, KT = 27280u, H = 24u;
    uint32_t shapes[4][3] = {
        {M, 3072u, 3072u},
        {M, 9216u, 3072u},
        {M, 14336u, 3072u},
        {M, 3072u, 14336u}
    };
    const char *snames[4] = {"3072x3072", "9216x3072(QKV)", "14336x3072(FFN_up)", "3072x14336(FFN_dn)"};
    id<MTLBuffer> A = [eng->dev newBufferWithLength:(size_t)M * 14336u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> C = [eng->dev newBufferWithLength:(size_t)M * 14336u * 2u options:MTLResourceStorageModeShared];
    pixr_lin_t *lins[4] = {
        &eng->blocks[0].self_o,
        &eng->blocks[0].self_kvq,
        &eng->blocks[0].ffn_up,
        &eng->blocks[0].ffn_dn
    };

    printf("=== GEMM Microbenchmarks (mode=%d, metal4=%d) ===\n", eng->opt.weight_mode, eng->metal4_active);
    int orig_var = eng->opt.gemm_variant;
    int max_var = (eng->opt.weight_mode == PIXR_W_FP16 || eng->opt.weight_mode == PIXR_W_BF16) ? 2 : 1;
    for (int v = 0; v < max_var; v++) {
        eng->opt.gemm_variant = v;
        for (int s = 0; s < 4; s++) {
            uint32_t m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
            for (int w = 0; w < 2; w++) {
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_gemm(eng, enc, lins[s], A, m, n, 0u, 880u, n, nil, nil, 0, C);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
            int iters = 8;
            double t0 = pixr_now_sec();
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            for (int i = 0; i < iters; i++) encode_gemm(eng, enc, lins[s], A, m, n, 0u, 880u, n, nil, nil, 0, C);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            double dt = (pixr_now_sec() - t0) / iters;
            double gpu = (cb.GPUEndTime - cb.GPUStartTime) / iters;
            printf("  var=%d %-20s : wall=%6.2f ms  gpu=%6.2f ms  (%5.2f TFLOP/s)\n",
                   v, snames[s], dt * 1e3, gpu * 1e3, (2.0 * m * n * k) / (gpu * 1e12));
        }
    }
    eng->opt.gemm_variant = orig_var;

    printf("=== FlashAttention-2 Microbenchmarks (S=%u, KV=%u, H=%u, D=128) ===\n", M, KT, H);
    id<MTLBuffer> Q = [eng->dev newBufferWithLength:(size_t)H * M * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> Kd = [eng->dev newBufferWithLength:(size_t)H * KT * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> Vd = [eng->dev newBufferWithLength:(size_t)H * KT * 128u * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> Kq = [eng->dev newBufferWithLength:(size_t)H * KT * 128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> Vq = [eng->dev newBufferWithLength:(size_t)H * KT * 128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> Ks = [eng->dev newBufferWithLength:(size_t)H * KT * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> Vs = [eng->dev newBufferWithLength:(size_t)H * KT * 2u options:MTLResourceStorageModeShared];
    uint32_t facfg[4] = {M, KT, 1u, H};
    uint32_t rngs[16] = {0u, KT};
    id<MTLComputePipelineState> fa_psos[4] = {
        eng->p_fa_dense_bc32, eng->p_fa_dense_bc16, eng->p_fa_int8_bc32, eng->p_fa_int8_bc16
    };
    const char *fa_names[4] = {"dense_bc32", "dense_bc16", "int8_bc32", "int8_bc16"};
    for (int fi = 0; fi < 4; fi++) {
        int is_q8 = (fi >= 2);
        uint32_t f_br = (fi % 2 == 1) ? 64u : 32u;
        uint32_t f_thr = (fi % 2 == 1) ? 256u : 128u;
        for (int w = 0; w < 2; w++) {
            id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:fa_psos[fi]];
            [enc setBytes:facfg length:16 atIndex:0];
            [enc setBuffer:Q offset:0 atIndex:1];
            [enc setBuffer:(is_q8 ? Kq : Kd) offset:0 atIndex:2];
            [enc setBuffer:(is_q8 ? Vq : Vd) offset:0 atIndex:3];
            if (is_q8) {
                [enc setBuffer:Ks offset:0 atIndex:4];
                [enc setBuffer:Vs offset:0 atIndex:5];
                [enc setBytes:rngs length:sizeof(rngs) atIndex:6];
                [enc setBuffer:C offset:0 atIndex:7];
            } else {
                [enc setBytes:rngs length:sizeof(rngs) atIndex:4];
                [enc setBuffer:C offset:0 atIndex:5];
            }
            [enc dispatchThreadgroups:MTLSizeMake((M + f_br - 1u) / f_br, H, 1) threadsPerThreadgroup:MTLSizeMake(f_thr, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        int iters = 4;
        double t0 = pixr_now_sec();
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:fa_psos[fi]];
        [enc setBytes:facfg length:16 atIndex:0];
        [enc setBuffer:Q offset:0 atIndex:1];
        [enc setBuffer:(is_q8 ? Kq : Kd) offset:0 atIndex:2];
        [enc setBuffer:(is_q8 ? Vq : Vd) offset:0 atIndex:3];
        if (is_q8) {
            [enc setBuffer:Ks offset:0 atIndex:4];
            [enc setBuffer:Vs offset:0 atIndex:5];
            [enc setBytes:rngs length:sizeof(rngs) atIndex:6];
            [enc setBuffer:C offset:0 atIndex:7];
        } else {
            [enc setBytes:rngs length:sizeof(rngs) atIndex:4];
            [enc setBuffer:C offset:0 atIndex:5];
        }
        for (int i = 0; i < iters; i++) {
            [enc dispatchThreadgroups:MTLSizeMake((M + f_br - 1u) / f_br, H, 1) threadsPerThreadgroup:MTLSizeMake(f_thr, 1, 1)];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        double dt = (pixr_now_sec() - t0) / iters;
        double gpu = (cb.GPUEndTime - cb.GPUStartTime) / iters;
        printf("  %-14s : wall=%6.2f ms  gpu=%6.2f ms  (%5.2f TFLOP/s)\n",
               fa_names[fi], dt * 1e3, gpu * 1e3, (4.0 * M * KT * 3072.0) / (gpu * 1e12));
    }
    return 0;
}

static void permute_ncthw_to_thwc(const float *src, float *dst, uint32_t C, uint32_t T, uint32_t H, uint32_t W)
{
    for (uint32_t c = 0; c < C; c++) {
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    dst[(((size_t)t * H + y) * W + x) * C + c] = src[(((size_t)c * T + t) * H + y) * W + x];
                }
            }
        }
    }
}

static void permute_nchw_to_nhwc(const float *src, float *dst, uint32_t N, uint32_t C, uint32_t H, uint32_t W)
{
    for (uint32_t n = 0; n < N; n++) {
        for (uint32_t c = 0; c < C; c++) {
            for (uint32_t y = 0; y < H; y++) {
                for (uint32_t x = 0; x < W; x++) {
                    dst[(((size_t)n * H + y) * W + x) * C + c] = src[(((size_t)n * C + c) * H + y) * W + x];
                }
            }
        }
    }
}

int pixr_engine_verify_ref(pixr_engine_t *eng, const char *ref_stream_npz,
                           const char *ref_text_npz, int max_blocks)
{
    const pixr_config_t *cfg = &eng->cfg;
    pixr_array_t a_struct, a_img, a_noise, a_text, a_slat, a_alat, a_ro_tok, a_ro_f32;
    if (pixr_npz_load(ref_stream_npz, "structure", &a_struct) != 0 ||
        pixr_npz_load(ref_stream_npz, "image", &a_img) != 0 ||
        pixr_npz_load(ref_stream_npz, "noise", &a_noise) != 0 ||
        pixr_npz_load(ref_text_npz, "text", &a_text) != 0) {
        fprintf(stderr, "pixrenderer: failed to load reference npz files\n");
        return 1;
    }

    uint32_t total_frames = (uint32_t)a_struct.shape[0];
    uint32_t noise_T = (uint32_t)a_noise.shape[2];
    size_t noise_elems = (size_t)noise_T * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
    float *noise_thwc = malloc(noise_elems * sizeof(float));
    permute_ncthw_to_thwc((const float *)a_noise.data, noise_thwc, cfg->latent_dim, noise_T, cfg->latent_h, cfg->latent_w);

    pixr_stream_opts_t sopt;
    memset(&sopt, 0, sizeof(sopt));
    sopt.text = (const float *)a_text.data;
    sopt.text_len = (uint32_t)a_text.shape[0];
    sopt.first_frame_rgb = (const uint8_t *)a_img.data;
    sopt.strength = 1.0f;
    sopt.num_frames = (int32_t)total_frames;
    sopt.noise = noise_thwc;
    sopt.noise_frames = noise_T;

    pixr_stream_t *st = pixr_stream_open(eng, &sopt);
    if (!st) { free(noise_thwc); return 1; }

    if (pixr_npz_load(ref_stream_npz, "appearance_latent_f32", &a_alat) == 0) {
        size_t ne = (size_t)cfg->latent_h * cfg->latent_w * cfg->latent_dim;
        float *want = malloc(ne * sizeof(float));
        permute_ncthw_to_thwc((const float *)a_alat.data, want, cfg->latent_dim, 1u, cfg->latent_h, cfg->latent_w);
        const float *got = (const float *)[st->b_anchor contents];
        printf("{\"check\": \"appearance_encoder\", \"max_abs\": %.6f, \"cosine\": %.7f}\n",
               pixr_max_abs_f32(got, want, ne), pixr_cosine_f32(got, want, ne));
        free(want);
        pixr_array_free(&a_alat);
    }

    if (pixr_npz_load(ref_stream_npz, "readout_tokens", &a_ro_tok) == 0 &&
        pixr_npz_load(ref_stream_npz, "readout_f32", &a_ro_f32) == 0) {
        uint32_t H_rgb = cfg->latent_h * 16u, W_rgb = cfg->latent_w * 16u;
        size_t tok_elems = (size_t)2u * cfg->frame_tokens * cfg->dim;
        id<MTLBuffer> tb = [eng->dev newBufferWithLength:tok_elems * 2u options:MTLResourceStorageModeShared];
        uint16_t *td = (uint16_t *)[tb contents];
        const float *ts = (const float *)a_ro_tok.data;
        for (size_t i = 0; i < tok_elems; i++) td[i] = eng->act_is_bf16 ? f32_to_bf16(ts[i]) : f32_to_f16(ts[i]);
        size_t f5 = (size_t)5u * H_rgb * W_rgb * 3u;
        float *got_ro = malloc(f5 * sizeof(float));
        float *want_ro = malloc(f5 * sizeof(float));
        st->ro_has_prev = 0;
        run_readout_decode(st, tb, 2u, got_ro, NULL);
        st->ro_has_prev = 0;
        permute_nchw_to_nhwc((const float *)a_ro_f32.data, want_ro, 5u, 3u, H_rgb, W_rgb);
        printf("{\"check\": \"readout\", \"max_abs\": %.6f, \"cosine\": %.7f, \"psnr\": %.2f}\n",
               pixr_max_abs_f32(got_ro, want_ro, f5), pixr_cosine_f32(got_ro, want_ro, f5),
               pixr_psnr_f32(got_ro, want_ro, f5));
        free(got_ro);
        free(want_ro);
        pixr_array_free(&a_ro_tok);
        pixr_array_free(&a_ro_f32);
    }

    uint32_t H_rgb = cfg->latent_h * 16u, W_rgb = cfg->latent_w * 16u;
    size_t frame_bytes = (size_t)H_rgb * W_rgb * 3u;
    uint32_t done = 0;
    int blk = 0;
    while (done < total_frames && blk < max_blocks) {
        uint32_t nf = pixr_stream_next_frames(st);
        float *got_frames = malloc((size_t)nf * frame_bytes * sizeof(float));
        pixr_block_stats_t bs;
        double t0 = pixr_now_sec();
        pixr_stream_render_block(st, ((const uint8_t *)a_struct.data) + (size_t)done * frame_bytes,
                                 nf, got_frames, NULL, &bs);
        double sec = pixr_now_sec() - t0;

        if (blk == 0 && pixr_npz_load(ref_stream_npz, "structure_latent_f32", &a_slat) == 0) {
            size_t ne = (size_t)3u * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
            float *want = malloc(ne * sizeof(float));
            permute_ncthw_to_thwc((const float *)a_slat.data, want, cfg->latent_dim, 3u, cfg->latent_h, cfg->latent_w);
            const float *got = (const float *)[st->b_struct_lat contents];
            printf("{\"check\": \"structure_encoder\", \"max_abs\": %.6f, \"cosine\": %.7f}\n",
                   pixr_max_abs_f32(got, want, ne), pixr_cosine_f32(got, want, ne));
            free(want);
            pixr_array_free(&a_slat);
        }

        char kl[32], kf[32];
        snprintf(kl, sizeof(kl), "latent_%d", blk);
        snprintf(kf, sizeof(kf), "frames_%d", blk);
        pixr_array_t al, af;
        if (pixr_npz_load(ref_stream_npz, kl, &al) == 0 && pixr_npz_load(ref_stream_npz, kf, &af) == 0) {
            size_t lne = (size_t)3u * cfg->latent_h * cfg->latent_w * cfg->latent_dim;
            float *got_lat = malloc(lne * sizeof(float));
            float *want_lat = malloc(lne * sizeof(float));
            pixr_stream_last_latent(st, got_lat);
            permute_ncthw_to_thwc((const float *)al.data, want_lat, cfg->latent_dim, 3u, cfg->latent_h, cfg->latent_w);
            float *want_f = malloc((size_t)nf * frame_bytes * sizeof(float));
            permute_nchw_to_nhwc((const float *)af.data, want_f, nf, 3u, H_rgb, W_rgb);
            printf("{\"check\": \"block_%d\", \"latent_max\": %.6f, \"latent_cos\": %.7f, "
                   "\"frames_max\": %.6f, \"frames_cos\": %.7f, \"psnr\": %.2f, "
                   "\"seconds\": %.2f, \"memory_gb\": %.2f, \"peak_gb\": %.2f}\n",
                   blk,
                   pixr_max_abs_f32(got_lat, want_lat, lne), pixr_cosine_f32(got_lat, want_lat, lne),
                   pixr_max_abs_f32(got_frames, want_f, (size_t)nf * frame_bytes),
                   pixr_cosine_f32(got_frames, want_f, (size_t)nf * frame_bytes),
                   pixr_psnr_f32(got_frames, want_f, (size_t)nf * frame_bytes),
                   sec, pixr_stream_memory_gb(st), pixr_stream_peak_gb(st));
            free(got_lat);
            free(want_lat);
            free(want_f);
            pixr_array_free(&al);
            pixr_array_free(&af);
        }
        free(got_frames);
        done += nf;
        blk++;
    }

    pixr_stream_close(st);
    free(noise_thwc);
    pixr_array_free(&a_struct);
    pixr_array_free(&a_img);
    pixr_array_free(&a_noise);
    pixr_array_free(&a_text);
    return 0;
}
