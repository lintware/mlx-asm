#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdlib.h>
#include "../src/metal/qwen4_q4a_interleave.h"

enum { MAX_ROWS = 16, SLOTS = 9, HC_STRIDE = 268, PF_ROWS = 96, EXPERTS = 256, EXPERT_BYTES = 589824 };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> spec_lib, prefill_lib, metal4_lib;
static int failures = 0;

typedef struct { __unsafe_unretained id<MTLBuffer> buf; size_t off; } arg_t;
typedef struct { MTLSize grid; NSUInteger threads; } dispatch_t;

static float uniform(void) { return (float)rand() / (float)RAND_MAX; }

static id<MTLBuffer> buffer(size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    memset([b contents], 0, bytes);
    return b;
}

static id<MTLBuffer> random_floats(size_t n, float lo, float hi)
{
    id<MTLBuffer> b = buffer(n * 4);
    float *p = [b contents];
    for (size_t i = 0; i < n; i++) p[i] = lo + (hi - lo) * uniform();
    return b;
}

static id<MTLBuffer> random_matrices(size_t count, size_t n, size_t k)
{
    const size_t stride = q4a_matrix_bytes(n, k);
    id<MTLBuffer> b = buffer(count * stride);
    for (size_t m = 0; m < count; m++) {
        uint8_t *w = (uint8_t *)[b contents] + m * stride;
        for (size_t i = 0; i < n * k / 2; i++) w[i] = (uint8_t)(rand() >> 7);
        __fp16 *dm = (__fp16 *)(w + n * k / 2);
        for (size_t i = 0; i < n * k / 64; i++) {
            float d = 0.001f + 0.004f * uniform();
            dm[2 * i] = (__fp16)d;
            dm[2 * i + 1] = (__fp16)(-d * (6.5f + 2.0f * uniform()));
        }
    }
    return b;
}

static id<MTLBuffer> interleaved(id<MTLBuffer> src, size_t count, size_t n, size_t k)
{
    const size_t stride = q4a_matrix_bytes(n, k);
    id<MTLBuffer> b = buffer([src length]);
    memcpy([b contents], [src contents], [src length]);
    for (size_t m = 0; m < count; m++) q4a_interleave_matrix((uint8_t *)[b contents] + m * stride, n, k);
    return b;
}

static id<MTLComputePipelineState> pipeline(id<MTLLibrary> lib, const char *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) { fprintf(stderr, "missing %s: %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return p;
}

static id<MTLComputePipelineState> pipeline_f32(id<MTLLibrary> lib, const char *name)
{
    NSError *err = nil;
    const bool full_precision = true;
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    [values setConstantValue:&full_precision type:MTLDataTypeBool atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:values error:&err];
    id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!p) { fprintf(stderr, "missing %s: %s\n", name, [[err localizedDescription] UTF8String]); exit(1); }
    return p;
}

static double run_command(id<MTLComputePipelineState> p, const uint32_t *cfg, size_t cfg_bytes, const arg_t *args, int n_args,
                       dispatch_t d, int repeats)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    int base = 0;
    if (cfg) { [e setBytes:cfg length:cfg_bytes atIndex:0]; base = 1; }
    for (int i = 0; i < n_args; i++) [e setBuffer:args[i].buf offset:args[i].off atIndex:base + i];
    for (int r = 0; r < repeats; r++)
        [e dispatchThreadgroups:d.grid threadsPerThreadgroup:MTLSizeMake(d.threads, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "command failed: %s\n", [[cb.error localizedDescription] UTF8String]);
        exit(1);
    }
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3 / repeats;
}

static double dispatch(id<MTLComputePipelineState> p, const uint32_t *cfg, size_t cfg_bytes, const arg_t *args, int n_args,
                       dispatch_t d, int repeats)
{
    double best = 1e9;
    for (int i = 0; i < (repeats > 1 ? 8 : 1); i++) best = fmin(best, run_command(p, cfg, cfg_bytes, args, n_args, d, repeats));
    return best;
}

typedef struct { double max_err, max_ref, cosine; } diff_t;

static diff_t diff(const float *ref, const float *got, size_t n)
{
    diff_t d = {0};
    double dot = 0, rr = 0, gg = 0;
    for (size_t i = 0; i < n; i++) {
        double a = ref[i], b = got[i], err = fabs(a - b);
        if (!(err <= d.max_err)) d.max_err = err;
        d.max_ref = fmax(d.max_ref, fabs(a));
        dot += a * b; rr += a * a; gg += b * b;
    }
    d.cosine = dot / sqrt(rr * gg);
    return d;
}

static void report(const char *name, const float *exact, const float *msl32, const float *metal4, size_t n, double ms_old, double ms_new)
{
    const diff_t o = diff(exact, msl32, n), m = diff(exact, metal4, n), x = diff(msl32, metal4, n);
    const double fp16_input_rounding = ldexp(1.0, -11) * m.max_ref;
    const int ok = m.max_ref > 0 && m.max_err <= fmax(1.05 * o.max_err, fp16_input_rounding) && m.max_err <= 3e-3 * m.max_ref &&
                   m.cosine > 0.999999 && x.cosine > 0.999995;
    if (!ok) failures++;
    printf("%-26s %s | vs f64: msl32 err=%.2e cos=%.9f, metal4 err=%.2e cos=%.9f | metal4 vs msl32 err=%.2e cos=%.9f | max=%.2f | %.3f -> %.3f ms\n",
           name, ok ? "PASS" : "FAIL", o.max_err, o.cosine, m.max_err, m.cosine, x.max_err, x.cosine, m.max_ref, ms_old, ms_new);
}

static double silu(double v) { return v / (1.0 + exp(-v)); }

static double q4a_dot(const uint8_t *w, size_t n, size_t k, size_t r, const float *x, const double *scale)
{
    const __fp16 *dm = (const __fp16 *)(w + n * k / 2) + r * (k / 64) * 2;
    double acc = 0;
    for (size_t i = 0; i < k; i++) {
        const uint8_t byte = w[(r * k + i) / 2];
        const double q = (i & 1) ? byte >> 4 : byte & 15;
        acc += (q * (double)dm[i / 64 * 2] + (double)dm[i / 64 * 2 + 1]) * x[i] * (scale ? scale[i / 128] : 1.0);
    }
    return acc;
}

static void parallel(size_t n, void (^body)(size_t)) { dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), body); }

static void test_gemm(uint32_t k, uint32_t n, uint32_t nt)
{
    id<MTLBuffer> w = random_matrices(1, n, k), wi = interleaved(w, 1, n, k);
    id<MTLBuffer> x = random_floats((size_t)nt * k, -1, 1), a = buffer((size_t)nt * n * 4), b = buffer((size_t)nt * n * 4), f = buffer((size_t)nt * n * 4);
    const uint32_t cfg[4] = {k, n, nt, n};
    const int prefill = nt > MAX_ROWS;
    dispatch_t od = {prefill ? MTLSizeMake((n + 63) / 64, (nt + 63) / 64, 1) : MTLSizeMake(n / 32, (nt + 7) / 8, 1), 128};
    dispatch_t nd = {MTLSizeMake(n / 32, (nt + 15) / 16, 1), 128};
    double mo = dispatch(pipeline(prefill ? prefill_lib : spec_lib, prefill ? "q4_pf_gemm_q4a" : "q4_mm_q4p_nt4_32r"), cfg, 12, (arg_t[]){{w, 0}, {x, 0}, {a, 0}}, 3, od, 10);
    double mn = dispatch(pipeline(metal4_lib, "m4_gemm"), cfg, 16, (arg_t[]){{wi, 0}, {x, 0}, {b, 0}}, 3, nd, 10);
    float *ref = [f contents];
    parallel(n, ^(size_t r) {
        for (uint32_t t = 0; t < nt; t++) ref[(size_t)t * n + r] = (float)q4a_dot([w contents], n, k, r, (const float *)[x contents] + (size_t)t * k, NULL);
    });
    char name[64];
    snprintf(name, sizeof name, "gemm %ux%u nt=%u", n, k, nt);
    report(name, ref, [a contents], [b contents], (size_t)nt * n, mo, mn);
}

static void test_ssm_out(uint32_t nt)
{
    const uint32_t k = 4096, n = 2048, cfg[3] = {k, n, nt};
    id<MTLBuffer> w = random_matrices(1, n, k), wi = interleaved(w, 1, n, k);
    id<MTLBuffer> raw = random_floats((size_t)MAX_ROWS * k, -3, 3), rms = random_floats((size_t)MAX_ROWS * 512, 1, 90);
    id<MTLBuffer> parts = buffer((size_t)8 * MAX_ROWS * n * 4), a = buffer((size_t)MAX_ROWS * n * 4), b = buffer((size_t)MAX_ROWS * n * 4), f = buffer((size_t)MAX_ROWS * n * 4);
    double mo = dispatch(pipeline(spec_lib, "q4_mm_q4p_ssm_out_sk4_nt"), cfg, 12, (arg_t[]){{w, 0}, {raw, 0}, {rms, 0}, {parts, 0}}, 4, (dispatch_t){MTLSizeMake(64, 8, (nt + 7) / 8), 128}, 10);
    double mn = dispatch(pipeline(metal4_lib, "m4_ssm_out"), cfg, 12, (arg_t[]){{wi, 0}, {raw, 0}, {rms, 0}, {b, 0}}, 4, (dispatch_t){MTLSizeMake(64, 1, 1), 128}, 10);
    const float *p = [parts contents], *g = [rms contents];
    float *sum = [a contents], *ref = [f contents];
    for (size_t s = 0; s < 8; s++)
        for (size_t i = 0; i < (size_t)nt * n; i++) sum[i] += p[s * MAX_ROWS * n + i];
    parallel(nt, ^(size_t t) {
        double inv[32];
        for (int h = 0; h < 32; h++) {
            double s = 0;
            for (int i = 0; i < 16; i++) s += g[(t * 32 + h) * 16 + i];
            inv[h] = 1.0 / sqrt(s / 128.0 + 1e-6);
        }
        for (size_t r = 0; r < n; r++) ref[t * n + r] = (float)q4a_dot([w contents], n, k, r, (const float *)[raw contents] + t * k, inv);
    });
    char name[64];
    snprintf(name, sizeof name, "ssm_out nt=%u", nt);
    report(name, ref, sum, [b contents], (size_t)nt * n, mo, mn);
}

static void test_swiglu(uint32_t nt)
{
    const uint32_t k = 2048, n = 6144, cfg[5] = {k, n, nt, n, 0};
    id<MTLBuffer> g = random_matrices(1, n, k), u = random_matrices(1, n, k), gi = interleaved(g, 1, n, k), ui = interleaved(u, 1, n, k);
    id<MTLBuffer> x = random_floats((size_t)nt * k, -3, 3), a = buffer((size_t)nt * n * 4), b = buffer((size_t)nt * n * 4), f = buffer((size_t)nt * n * 4);
    dispatch_t d = {MTLSizeMake(n / 32, 1, 1), 128};
    double mo = dispatch(pipeline(spec_lib, "q4_mm_q4p_swiglu_nt"), cfg, 12, (arg_t[]){{g, 0}, {u, 0}, {x, 0}, {a, 0}}, 4, d, 10);
    double mn = dispatch(pipeline(metal4_lib, "m4_swiglu"), cfg, 20, (arg_t[]){{gi, 0}, {ui, 0}, {x, 0}, {b, 0}}, 4, d, 10);
    float *ref = [f contents];
    parallel(n, ^(size_t r) {
        for (uint32_t t = 0; t < nt; t++) {
            const float *xt = (const float *)[x contents] + (size_t)t * k;
            ref[(size_t)t * n + r] = (float)(silu(q4a_dot([g contents], n, k, r, xt, NULL)) * q4a_dot([u contents], n, k, r, xt, NULL));
        }
    });
    char name[64];
    snprintf(name, sizeof name, "draft swiglu nt=%u", nt);
    report(name, ref, [a contents], [b contents], (size_t)nt * n, mo, mn);
}

static float bf16_to_float(uint16_t v)
{
    uint32_t bits = (uint32_t)v << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static id<MTLBuffer> random_bf16(size_t n)
{
    id<MTLBuffer> b = buffer(n * 2);
    uint16_t *p = [b contents];
    for (size_t i = 0; i < n; i++) {
        float f = 0.04f * (uniform() - 0.5f);
        uint32_t bits;
        memcpy(&bits, &f, 4);
        p[i] = (uint16_t)(bits >> 16);
    }
    return b;
}

static id<MTLBuffer> interleaved_bf16(id<MTLBuffer> src, size_t n, size_t k)
{
    id<MTLBuffer> b = buffer(n * k * 2);
    memcpy([b contents], [src contents], n * k * 2);
    uint8_t *tmp = malloc(Q4A_ILV_ROWS * k * 2);
    bf16_interleave_matrix([b contents], n, k, tmp);
    free(tmp);
    return b;
}

static void test_hyper_connection(uint32_t n_rows, uint32_t nt)
{
    const uint32_t k = 8192, prefill = nt > MAX_ROWS, stride = prefill ? nt : MAX_ROWS;
    id<MTLBuffer> wd = random_bf16((size_t)n_rows * k), wu = random_bf16((size_t)k * 256);
    id<MTLBuffer> wdi = interleaved_bf16(wd, n_rows, k), wui = interleaved_bf16(wu, k, 256), x = random_floats((size_t)nt * k, -2, 2);
    id<MTLBuffer> part_a = buffer((size_t)8 * MAX_ROWS * HC_STRIDE * 4), part_b = buffer((size_t)4 * stride * HC_STRIDE * 4), lo = buffer((size_t)nt * 256 * 4);
    id<MTLBuffer> down_a = buffer((size_t)nt * HC_STRIDE * 4), down_b = buffer((size_t)nt * HC_STRIDE * 4), f = buffer((size_t)nt * 2048 * 4);
    id<MTLBuffer> cur_a = buffer((size_t)nt * 2048 * 4), cur_b = buffer((size_t)nt * 2048 * 4);
    double mo, mn;
    if (prefill) {
        const uint32_t dcfg[2] = {n_rows, nt};
        mo = dispatch(pipeline_f32(prefill_lib, "q4_pf_hc_down_bf16"), dcfg, 8, (arg_t[]){{wd, 0}, {x, 0}, {down_a, 0}, {lo, 0}}, 4, (dispatch_t){MTLSizeMake((n_rows + 63) / 64, (nt + 31) / 32, 1), 128}, 10);
        mo += dispatch(pipeline_f32(prefill_lib, "q4_pf_hc_up_pre_bf16"), &nt, 4, (arg_t[]){{wu, 0}, {lo, 0}, {x, 0}, {cur_a, 0}}, 4, (dispatch_t){MTLSizeMake(32, (nt + 31) / 32, 1), 128}, 10);
    } else {
        const uint32_t dcfg[3] = {n_rows, k, nt}, ucfg[3] = {n_rows, nt, 8};
        mo = dispatch(pipeline(spec_lib, "q4_mm_bf16_hc_down_s8_nt"), dcfg, 12, (arg_t[]){{wd, 0}, {x, 0}, {part_a, 0}}, 3, (dispatch_t){MTLSizeMake((n_rows + 7) / 8, 8, (nt + 7) / 8), 128}, 10);
        mo += dispatch(pipeline(spec_lib, "q4_mm_bf16_hc_up_pre_nt"), ucfg, 12, (arg_t[]){{x, 0}, {part_a, 0}, {wu, 0}, {down_a, 0}, {cur_a, 0}}, 5, (dispatch_t){MTLSizeMake(256, (nt + 7) / 8, 1), 128}, 10);
    }
    const uint32_t cfg[3] = {n_rows, nt, stride};
    mn = dispatch(pipeline(metal4_lib, "m4_hc_down"), cfg, 12, (arg_t[]){{wdi, 0}, {x, 0}, {part_b, 0}}, 3, (dispatch_t){MTLSizeMake((n_rows + 31) / 32, (nt + 15) / 16, 4), 128}, 10);
    mn += dispatch(pipeline(metal4_lib, "m4_hc_up_mix"), cfg, 12, (arg_t[]){{wui, 0}, {part_b, 0}, {x, 0}, {down_b, 0}, {cur_b, 0}}, 5, (dispatch_t){MTLSizeMake(64, (nt + 15) / 16, 1), 128}, 10);

    const uint16_t *d = [wd contents], *u = [wu contents];
    const float *xs = [x contents];
    float *ref = [f contents];
    float *inject = calloc((size_t)nt * 4, 4), *ia = calloc((size_t)nt * 4, 4), *ib = calloc((size_t)nt * 4, 4);
    parallel(nt, ^(size_t t) {
        double h[260];
        for (uint32_t r = 0; r < n_rows; r++) {
            double s = 0;
            for (uint32_t i = 0; i < k; i++) s += (double)bf16_to_float(d[(size_t)r * k + i]) * xs[t * k + i];
            h[r] = 0.25 * s;
            if (r < 256) h[r] = silu(h[r]);
            else inject[t * 4 + r - 256] = (float)h[r];
        }
        for (uint32_t c = 0; c < 2048; c++) {
            double out = 0;
            for (uint32_t st = 0; st < 4; st++) {
                double g = 0;
                for (uint32_t i = 0; i < 256; i++) g += (double)bf16_to_float(u[((size_t)st * 2048 + c) * 256 + i]) * h[i];
                out += xs[t * k + st * 2048 + c] / (1.0 + exp(-g));
            }
            ref[t * 2048 + c] = (float)(0.25 * out);
        }
    });
    char name[64];
    snprintf(name, sizeof name, "hc rows=%u nt=%u", n_rows, nt);
    report(name, ref, [cur_a contents], [cur_b contents], (size_t)nt * 2048, mo, mn);
    if (n_rows > 256) {
        for (size_t t = 0; t < nt; t++)
            for (size_t c = 0; c < 4; c++) {
                ia[t * 4 + c] = ((const float *)[down_a contents])[t * HC_STRIDE + 256 + c];
                ib[t * 4 + c] = ((const float *)[down_b contents])[t * HC_STRIDE + 256 + c];
            }
        snprintf(name, sizeof name, "hc inject nt=%u", nt);
        report(name, inject, ia, ib, (size_t)nt * 4, mo, mn);
    }
    free(inject); free(ia); free(ib);
}

typedef struct { id<MTLBuffer> gate, up, down, sgate, sup, sdown; } moe_weights_t;

static moe_weights_t moe_random(void)
{
    return (moe_weights_t){random_matrices(EXPERTS, 512, 2048), random_matrices(EXPERTS, 512, 2048), random_matrices(EXPERTS, 2048, 512),
                           random_matrices(1, 512, 2048), random_matrices(1, 512, 2048), random_matrices(1, 2048, 512)};
}

static moe_weights_t moe_interleaved(moe_weights_t w)
{
    return (moe_weights_t){interleaved(w.gate, EXPERTS, 512, 2048), interleaved(w.up, EXPERTS, 512, 2048), interleaved(w.down, EXPERTS, 2048, 512),
                           interleaved(w.sgate, 1, 512, 2048), interleaved(w.sup, 1, 512, 2048), interleaved(w.sdown, 1, 2048, 512)};
}

static void cpu_moe(moe_weights_t w, uint32_t nt, const int32_t *ids, const float *cur, const float *act_in, const float *top_w, float *act, float *out)
{
    parallel((size_t)nt * SLOTS, ^(size_t i) {
        const size_t t = i / SLOTS, s = i % SLOTS;
        const size_t off = s < 8 ? (size_t)ids[t * 8 + s] * EXPERT_BYTES : 0;
        const uint8_t *g = (const uint8_t *)[(s < 8 ? w.gate : w.sgate) contents] + off, *u = (const uint8_t *)[(s < 8 ? w.up : w.sup) contents] + off;
        const uint8_t *d = (const uint8_t *)[(s < 8 ? w.down : w.sdown) contents] + off;
        for (size_t r = 0; r < 512; r++)
            act[i * 512 + r] = (float)(silu(q4a_dot(g, 512, 2048, r, cur + t * 2048, NULL)) * q4a_dot(u, 512, 2048, r, cur + t * 2048, NULL));
        for (size_t r = 0; r < 2048; r++) out[i * 2048 + r] = (float)(q4a_dot(d, 2048, 512, r, act_in + i * 512, NULL) * top_w[i]);
    });
}

static void pick_experts(uint32_t pool, int32_t *ids)
{
    for (int s = 0; s < 8; s++) {
        int dup;
        do {
            ids[s] = (int32_t)((uint32_t)rand() % pool * (EXPERTS / pool));
            dup = 0;
            for (int j = 0; j < s; j++) dup |= ids[j] == ids[s];
        } while (dup);
    }
}

typedef struct { id<MTLBuffer> cur, top_w, act[2], out[2]; int32_t *ids; double ms[2][2]; } moe_run_t;

static moe_run_t moe_begin(uint32_t nt, uint32_t pool)
{
    const size_t act_n = (size_t)nt * SLOTS * 512, out_n = (size_t)nt * SLOTS * 2048;
    moe_run_t m = {random_floats((size_t)nt * 2048, -3, 3), random_floats((size_t)nt * SLOTS, 0.05f, 0.4f),
                   {buffer(act_n * 4), buffer(act_n * 4)}, {buffer(out_n * 4), buffer(out_n * 4)}, malloc((size_t)nt * 8 * sizeof(int32_t)), {{0}}};
    for (uint32_t t = 0; t < nt; t++) pick_experts(pool, m.ids + t * 8);
    return m;
}

static void moe_end(moe_run_t m, moe_weights_t w, uint32_t nt, const char *kind, uint32_t experts)
{
    const size_t act_n = (size_t)nt * SLOTS * 512, out_n = (size_t)nt * SLOTS * 2048;
    float *act = malloc(act_n * 4), *out = malloc(out_n * 4);
    cpu_moe(w, nt, m.ids, [m.cur contents], [m.act[0] contents], [m.top_w contents], act, out);
    char name[64];
    snprintf(name, sizeof name, "%s gate/up nt=%u e=%u", kind, nt, experts);
    report(name, act, [m.act[0] contents], [m.act[1] contents], act_n, m.ms[0][0], m.ms[0][1]);
    snprintf(name, sizeof name, "%s down nt=%u e=%u", kind, nt, experts);
    report(name, out, [m.out[0] contents], [m.out[1] contents], out_n, m.ms[1][0], m.ms[1][1]);
    free(act); free(out); free(m.ids);
}

static void test_moe_decode(moe_weights_t w, moe_weights_t wi, uint32_t nt)
{
    moe_run_t m = moe_begin(nt, 64);
    id<MTLBuffer> n_uniq = buffer(16), u_exp = buffer(4096), u_mask = buffer(4096), u_slot = buffer(1024 * MAX_ROWS * 4);
    uint32_t *mask = [u_mask contents], *slot = [u_slot contents], count = 0;
    int32_t *expert = [u_exp contents], index[EXPERTS];
    memset(index, 0xff, sizeof index);
    for (uint32_t t = 0; t < nt; t++)
        for (uint32_t s = 0; s < 8; s++) {
            const int32_t e = m.ids[t * 8 + s];
            if (index[e] < 0) { index[e] = (int32_t)count; expert[count++] = e; }
            mask[index[e]] |= 1u << t;
            slot[index[e] * MAX_ROWS + t] = s;
        }
    expert[count] = -1;
    mask[count] = (1u << nt) - 1u;
    for (uint32_t t = 0; t < nt; t++) slot[count * MAX_ROWS + t] = 8;
    *(uint32_t *)[n_uniq contents] = ++count;
    for (int v = 0; v < 2; v++) {
        const moe_weights_t ww = v ? wi : w;
        id<MTLLibrary> lib = v ? metal4_lib : spec_lib;
        m.ms[0][v] = dispatch(pipeline(lib, v ? "m4_moe_gate_up" : "q4_moe_gate_up_dedup_q4"), NULL, 0,
            (arg_t[]){{ww.gate, 0}, {ww.up, 0}, {ww.sgate, 0}, {ww.sup, 0}, {m.cur, 0}, {n_uniq, 0}, {u_exp, 0}, {u_mask, 0}, {u_slot, 0}, {m.act[v], 0}}, 10, (dispatch_t){MTLSizeMake(16, count, 1), 128}, 10);
        m.ms[1][v] = dispatch(pipeline(lib, v ? "m4_moe_down" : "q4_moe_down_dedup_par_q4"), NULL, 0,
            (arg_t[]){{ww.down, 0}, {ww.sdown, 0}, {m.act[0], 0}, {n_uniq, 0}, {u_exp, 0}, {u_mask, 0}, {u_slot, 0}, {m.top_w, 0}, {m.out[v], 0}}, 9, (dispatch_t){MTLSizeMake(32, count, 1), 128}, 10);
    }
    moe_end(m, w, nt, "moe", count);
}

static void test_moe_prefill(moe_weights_t w, moe_weights_t wi, uint32_t nt)
{
    moe_run_t m = moe_begin(nt, 64);
    id<MTLBuffer> tok = buffer(nt * 32), slot = buffer(nt * 32), tiles = buffer((EXPERTS + nt) * 16);
    uint32_t *tp = [tok contents], *sp = [slot contents], *wp = [tiles contents], n_tiles = 0, off = 0;
    for (uint32_t e = 0; e < EXPERTS; e++) {
        const uint32_t start = off;
        for (uint32_t i = 0; i < nt * 8; i++)
            if (m.ids[i] == (int32_t)e) { tp[off] = i / 8; sp[off++] = i % 8; }
        for (uint32_t b = start; b < off; b += 64, n_tiles++) {
            wp[n_tiles * 4] = e;
            wp[n_tiles * 4 + 1] = b;
            wp[n_tiles * 4 + 2] = off - b < 64 ? off - b : 64;
        }
    }
    const uint32_t shexp_cfg[5] = {2048, 512, nt, 9 * 512, 8 * 512};
    for (int v = 0; v < 2; v++) {
        const moe_weights_t ww = v ? wi : w;
        id<MTLLibrary> lib = v ? metal4_lib : prefill_lib;
        m.ms[0][v] = dispatch(pipeline(lib, v ? "m4_pf_moe_gate_up" : "q4_pf_moe_gu_q4a"), NULL, 0,
            (arg_t[]){{ww.gate, 0}, {ww.up, 0}, {m.cur, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {m.act[v], 0}}, 7, (dispatch_t){MTLSizeMake(16, n_tiles, 1), 128}, 10);
        m.ms[0][v] += dispatch(pipeline(lib, v ? "m4_swiglu" : "q4_pf_shexp_gu_q4a"), v ? shexp_cfg : &nt, v ? 20 : 4,
            (arg_t[]){{ww.sgate, 0}, {ww.sup, 0}, {m.cur, 0}, {m.act[v], 0}}, 4, (dispatch_t){MTLSizeMake(16, v ? (nt + 15) / 16 : (nt + 63) / 64, 1), 128}, 10);
        m.ms[1][v] = dispatch(pipeline(lib, v ? "m4_pf_moe_down" : "q4_pf_moe_dn_q4a"), NULL, 0,
            (arg_t[]){{ww.down, 0}, {m.act[0], 0}, {m.top_w, 0}, {tok, 0}, {slot, 0}, {tiles, 0}, {m.out[v], 0}}, 7, (dispatch_t){MTLSizeMake(32, n_tiles, 1), v ? 64 : 128}, 10);
        m.ms[1][v] += dispatch(pipeline(lib, v ? "m4_pf_shexp_down" : "q4_pf_shexp_dn_q4a"), &nt, 4,
            (arg_t[]){{ww.sdown, 0}, {m.act[0], 0}, {m.top_w, 0}, {m.out[v], 0}}, 4, (dispatch_t){MTLSizeMake(32, v ? (nt + 15) / 16 : (nt + 31) / 32, 1), v ? 64 : 128}, 10);
    }
    moe_end(m, w, nt, "pf moe", n_tiles);
}

static id<MTLLibrary> library(const char *path, MTLLanguageVersion version)
{
    NSError *err = nil;
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.mathMode = MTLMathModeFast;
    opts.languageVersion = version;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path] encoding:NSUTF8StringEncoding error:&err];
    id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:opts error:&err] : nil;
    if (!lib) { fprintf(stderr, "%s: %s\n", path, [[err localizedDescription] UTF8String]); exit(1); }
    return lib;
}

int main(void)
{
    @autoreleasepool {
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        if (@available(macOS 26.0, *)) {
            metal4_lib = library("src/metal/qwen4_metal4.metal", (MTLLanguageVersion)(4 << 16));
        } else {
            printf("SKIP: Metal 4 needs macOS 26\n");
            return 0;
        }
        spec_lib = library("src/metal/qwen4_spec.metal", MTLLanguageVersion3_2);
        prefill_lib = library("src/metal/qwen4_prefill.metal", MTLLanguageVersion3_2);
        srand(7);
        id<MTLBuffer> bad = buffer(128);
        dispatch(pipeline(metal4_lib, "m4_layout_probe"), NULL, 0, (arg_t[]){{bad, 0}}, 1, (dispatch_t){MTLSizeMake(1, 1, 1), 32}, 1);
        uint32_t mismatches = 0;
        for (int i = 0; i < 32; i++) mismatches += ((uint32_t *)[bad contents])[i];
        printf("layout probe mismatches: %u\n", mismatches);
        failures += mismatches != 0;

        const uint32_t rows[] = {1, 3, 8, 13, 16};
        for (int i = 0; i < 5; i++) test_gemm(2048, 12288, rows[i]);
        test_gemm(10240, 2048, 8);
        test_gemm(6144, 2048, 8);
        test_gemm(2048, 12288, 48);
        test_gemm(2048, 512, 90);
        for (int i = 0; i < 5; i++) test_ssm_out(rows[i]);
        test_swiglu(8);
        test_swiglu(5);
        for (int i = 0; i < 5; i++) test_hyper_connection(260, rows[i]);
        test_hyper_connection(256, 8);
        test_hyper_connection(260, 57);
        const moe_weights_t w = moe_random(), wi = moe_interleaved(w);
        for (int i = 0; i < 5; i++) test_moe_decode(w, wi, rows[i]);
        test_moe_prefill(w, wi, 48);
        test_moe_prefill(w, wi, 300);
        printf("%s (%d failures)\n", failures ? "FAILED" : "ALL PASS", failures);
    }
    return failures != 0;
}
