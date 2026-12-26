#import "glimmer_ane.h"
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
    int      oom;
} ane_pb_t;

static void ane_pb_init(ane_pb_t *b, size_t cap)
{
    b->cap = cap ? cap : 1024;
    b->data = (uint8_t *)malloc(b->cap);
    b->len = 0;
    b->oom = (b->data == NULL);
}

static void ane_pb_free(ane_pb_t *b)
{
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
    b->oom = 0;
}

static void ane_pb_ensure(ane_pb_t *b, size_t extra)
{
    if (b->oom || b->len + extra <= b->cap) return;
    size_t ncap = b->cap ? b->cap : 1024;
    while (ncap < b->len + extra) ncap *= 2;
    uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
    if (!nd) { b->oom = 1; return; }
    b->data = nd;
    b->cap = ncap;
}

static void ane_pb_raw(ane_pb_t *b, const void *p, size_t n)
{
    ane_pb_ensure(b, n);
    if (b->oom) return;
    memcpy(b->data + b->len, p, n);
    b->len += n;
}

static void ane_pb_varint(ane_pb_t *b, uint64_t v)
{
    ane_pb_ensure(b, 10);
    if (b->oom) return;
    while (v >= 0x80) {
        b->data[b->len++] = (uint8_t)((v & 0x7F) | 0x80);
        v >>= 7;
    }
    b->data[b->len++] = (uint8_t)v;
}

static void ane_pb_tag(ane_pb_t *b, uint32_t f, uint32_t w)
{
    ane_pb_varint(b, ((uint64_t)f << 3) | (w & 7u));
}

static void ane_pb_bytes(ane_pb_t *b, uint32_t f, const void *p, size_t n)
{
    ane_pb_tag(b, f, 2);
    ane_pb_varint(b, n);
    if (n > 0) ane_pb_raw(b, p, n);
}

static void ane_pb_str(ane_pb_t *b, uint32_t f, const char *s)
{
    ane_pb_bytes(b, f, s, strlen(s));
}

static void ane_pb_msg(ane_pb_t *b, uint32_t f, const ane_pb_t *sub)
{
    ane_pb_bytes(b, f, sub->data, sub->len);
}

static void ane_pb_u64(ane_pb_t *b, uint32_t f, uint64_t v)
{
    ane_pb_tag(b, f, 0);
    ane_pb_varint(b, v);
}

static void ane_pb_bool(ane_pb_t *b, uint32_t f, int v)
{
    ane_pb_tag(b, f, 0);
    ane_pb_varint(b, v ? 1u : 0u);
}

enum {
    ANE_MIL_BOOL   = 1,
    ANE_MIL_STRING = 2,
    ANE_MIL_FP16   = 10,
    ANE_MIL_INT8   = 21
};

enum {
    ANE_FT_FP16 = 65552,
    ANE_FT_INT8 = 131080
};

static void ane_enc_tt(ane_pb_t *out, int dt, const int64_t *d, int nd)
{
    ane_pb_u64(out, 1, (uint64_t)dt);
    ane_pb_u64(out, 2, (uint64_t)nd);
    for (int i = 0; i < nd; i++) {
        ane_pb_t dim, cd;
        ane_pb_init(&dim, 32);
        ane_pb_init(&cd, 16);
        ane_pb_u64(&cd, 1, (uint64_t)d[i]);
        ane_pb_msg(&dim, 1, &cd);
        ane_pb_msg(out, 3, &dim);
        ane_pb_free(&cd);
        ane_pb_free(&dim);
    }
}

static void ane_enc_vt(ane_pb_t *out, int dt, const int64_t *d, int nd)
{
    ane_pb_t tt;
    ane_pb_init(&tt, 64);
    ane_enc_tt(&tt, dt, d, nd);
    ane_pb_msg(out, 1, &tt);
    ane_pb_free(&tt);
}

static void ane_enc_nvt(ane_pb_t *out, const char *nm, int dt, const int64_t *d, int nd)
{
    ane_pb_str(out, 1, nm);
    ane_pb_t vt;
    ane_pb_init(&vt, 64);
    ane_enc_vt(&vt, dt, d, nd);
    ane_pb_msg(out, 2, &vt);
    ane_pb_free(&vt);
}

static void ane_enc_vstr(ane_pb_t *out, const char *s)
{
    ane_pb_t vt, iv, tv, rs;
    ane_pb_init(&vt, 32);
    ane_pb_init(&iv, 64);
    ane_pb_init(&tv, 64);
    ane_pb_init(&rs, 64);
    ane_enc_vt(&vt, ANE_MIL_STRING, NULL, 0);
    ane_pb_str(&rs, 1, s);
    ane_pb_msg(&tv, 4, &rs);
    ane_pb_msg(&iv, 1, &tv);
    ane_pb_msg(out, 2, &vt);
    ane_pb_msg(out, 3, &iv);
    ane_pb_free(&vt);
    ane_pb_free(&iv);
    ane_pb_free(&tv);
    ane_pb_free(&rs);
}

static void ane_enc_vbool(ane_pb_t *out, int bv)
{
    ane_pb_t vt, iv, tv, rb;
    ane_pb_init(&vt, 32);
    ane_pb_init(&iv, 32);
    ane_pb_init(&tv, 32);
    ane_pb_init(&rb, 16);
    ane_enc_vt(&vt, ANE_MIL_BOOL, NULL, 0);
    ane_pb_bool(&rb, 1, bv);
    ane_pb_msg(&tv, 3, &rb);
    ane_pb_msg(&iv, 1, &tv);
    ane_pb_msg(out, 2, &vt);
    ane_pb_msg(out, 3, &iv);
    ane_pb_free(&vt);
    ane_pb_free(&iv);
    ane_pb_free(&tv);
    ane_pb_free(&rb);
}

static void ane_enc_in(ane_pb_t *op, const char *p, const char *v)
{
    ane_pb_t e, a, b;
    ane_pb_init(&e, 64);
    ane_pb_init(&a, 64);
    ane_pb_init(&b, 32);
    ane_pb_str(&b, 1, v);
    ane_pb_msg(&a, 1, &b);
    ane_pb_str(&e, 1, p);
    ane_pb_msg(&e, 2, &a);
    ane_pb_msg(op, 2, &e);
    ane_pb_free(&e);
    ane_pb_free(&a);
    ane_pb_free(&b);
}

static void ane_enc_nm(ane_pb_t *op, const char *nm)
{
    ane_pb_t a, vs;
    ane_pb_init(&a, 64);
    ane_pb_init(&vs, 64);
    ane_enc_vstr(&vs, nm);
    ane_pb_str(&a, 1, "name");
    ane_pb_msg(&a, 2, &vs);
    ane_pb_msg(op, 5, &a);
    ane_pb_free(&a);
    ane_pb_free(&vs);
}

static void ane_op_cstr(ane_pb_t *blk, const char *nm, const char *s)
{
    ane_pb_t op, a1, a2, vs, vv, nvt;
    ane_pb_init(&op, 128);
    ane_pb_init(&a1, 64);
    ane_pb_init(&a2, 64);
    ane_pb_init(&vs, 64);
    ane_pb_init(&vv, 64);
    ane_pb_init(&nvt, 64);
    ane_pb_str(&op, 1, "const");
    ane_enc_nvt(&nvt, nm, ANE_MIL_STRING, NULL, 0);
    ane_pb_msg(&op, 3, &nvt);
    ane_enc_vstr(&vs, nm);
    ane_pb_str(&a1, 1, "name");
    ane_pb_msg(&a1, 2, &vs);
    ane_pb_msg(&op, 5, &a1);
    ane_enc_vstr(&vv, s);
    ane_pb_str(&a2, 1, "val");
    ane_pb_msg(&a2, 2, &vv);
    ane_pb_msg(&op, 5, &a2);
    ane_pb_msg(blk, 3, &op);
    ane_pb_free(&op);
    ane_pb_free(&a1);
    ane_pb_free(&a2);
    ane_pb_free(&vs);
    ane_pb_free(&vv);
    ane_pb_free(&nvt);
}

static void ane_op_cbool(ane_pb_t *blk, const char *nm, int bv)
{
    ane_pb_t op, a1, a2, vs, vv, nvt;
    ane_pb_init(&op, 128);
    ane_pb_init(&a1, 64);
    ane_pb_init(&a2, 64);
    ane_pb_init(&vs, 64);
    ane_pb_init(&vv, 64);
    ane_pb_init(&nvt, 64);
    ane_pb_str(&op, 1, "const");
    ane_enc_nvt(&nvt, nm, ANE_MIL_BOOL, NULL, 0);
    ane_pb_msg(&op, 3, &nvt);
    ane_enc_vstr(&vs, nm);
    ane_pb_str(&a1, 1, "name");
    ane_pb_msg(&a1, 2, &vs);
    ane_pb_msg(&op, 5, &a1);
    ane_enc_vbool(&vv, bv);
    ane_pb_str(&a2, 1, "val");
    ane_pb_msg(&a2, 2, &vv);
    ane_pb_msg(&op, 5, &a2);
    ane_pb_msg(blk, 3, &op);
    ane_pb_free(&op);
    ane_pb_free(&a1);
    ane_pb_free(&a2);
    ane_pb_free(&vs);
    ane_pb_free(&vv);
    ane_pb_free(&nvt);
}

static void ane_enc_fd(ane_pb_t *out, const char *nm, int ft_dt, const int64_t *d, int nd)
{
    ane_pb_t ft, ma;
    ane_pb_init(&ft, 64);
    ane_pb_init(&ma, 64);
    for (int i = 0; i < nd; i++) ane_pb_u64(&ma, 1, (uint64_t)d[i]);
    ane_pb_u64(&ma, 2, (uint64_t)ft_dt);
    ane_pb_msg(&ft, 5, &ma);
    ane_pb_str(out, 1, nm);
    ane_pb_msg(out, 3, &ft);
    ane_pb_free(&ft);
    ane_pb_free(&ma);
}

static void ane_add_io(ane_pb_t *fn, ane_pb_t *desc, const char *nm,
                       int mdt, int fdt, const int64_t *d, int nd, int is_out)
{
    if (!is_out) {
        ane_pb_t nvt;
        ane_pb_init(&nvt, 64);
        ane_enc_nvt(&nvt, nm, mdt, d, nd);
        ane_pb_msg(fn, 1, &nvt);
        ane_pb_free(&nvt);
    }
    ane_pb_t fd;
    ane_pb_init(&fd, 64);
    ane_enc_fd(&fd, nm, fdt, d, nd);
    ane_pb_msg(desc, is_out ? 10 : 1, &fd);
    ane_pb_free(&fd);
}

static NSData *ane_build_tiled_ffn_spec(uint32_t T, uint32_t H, uint32_t FF_tile, uint32_t n_tiles)
{
    const char *opset = "CoreML9";
    ane_pb_t blk, fn, prog, desc;
    ane_pb_init(&blk, 8192);
    ane_pb_init(&fn, 1024);
    ane_pb_init(&prog, 8192);
    ane_pb_init(&desc, 1024);

    ane_op_cbool(&blk, "c_false", 0);
    ane_op_cstr(&blk, "c_fp16", "fp16");

    int64_t d_x[4]  = {1, 1, (int64_t)T, (int64_t)H};
    int64_t d_h[4]  = {1, 1, (int64_t)T, (int64_t)FF_tile};
    int64_t d_wg[4] = {1, 1, (int64_t)H, (int64_t)FF_tile};
    int64_t d_wd[4] = {1, 1, (int64_t)FF_tile, (int64_t)H};
    int64_t d_sg[4] = {1, 1, 1, (int64_t)FF_tile};
    int64_t d_sd[4] = {1, 1, 1, (int64_t)H};

    ane_add_io(&fn, &desc, "x", ANE_MIL_FP16, ANE_FT_FP16, d_x, 4, 0);

    char acc_name[32] = "";
    for (uint32_t t = 0; t < n_tiles; t++) {
        char wgn[16], wun[16], wdn[16], sgn[16], sun[16], sdn[16];
        snprintf(wgn, sizeof(wgn), "wg%u", t);
        snprintf(wun, sizeof(wun), "wu%u", t);
        snprintf(wdn, sizeof(wdn), "wd%u", t);
        snprintf(sgn, sizeof(sgn), "sg%u", t);
        snprintf(sun, sizeof(sun), "su%u", t);
        snprintf(sdn, sizeof(sdn), "sd%u", t);

        ane_add_io(&fn, &desc, wgn, ANE_MIL_INT8, ANE_FT_INT8, d_wg, 4, 0);
        ane_add_io(&fn, &desc, wun, ANE_MIL_INT8, ANE_FT_INT8, d_wg, 4, 0);
        ane_add_io(&fn, &desc, wdn, ANE_MIL_INT8, ANE_FT_INT8, d_wd, 4, 0);
        ane_add_io(&fn, &desc, sgn, ANE_MIL_FP16, ANE_FT_FP16, d_sg, 4, 0);
        ane_add_io(&fn, &desc, sun, ANE_MIL_FP16, ANE_FT_FP16, d_sg, 4, 0);
        ane_add_io(&fn, &desc, sdn, ANE_MIL_FP16, ANE_FT_FP16, d_sd, 4, 0);

        const char *wn[3] = {wgn, wun, wdn};
        const char *sn[3] = {sgn, sun, sdn};
        const int64_t *wd[3] = {d_wg, d_wg, d_wd};
        char wgd[24], wud[24], wdd[24];
        char *outn[3] = {wgd, wud, wdd};

        for (int i = 0; i < 3; i++) {
            char cf[24], cm[24];
            snprintf(cf, sizeof(cf), "%s_f", wn[i]);
            snprintf(cm, sizeof(cm), "%s_d", wn[i]);
            snprintf(outn[i], 24, "%s", cm);

            ane_pb_t op, nvt;
            ane_pb_init(&op, 128); ane_pb_init(&nvt, 64);
            ane_pb_str(&op, 1, "cast");
            ane_enc_in(&op, "x", wn[i]);
            ane_enc_in(&op, "dtype", "c_fp16");
            ane_enc_nvt(&nvt, cf, ANE_MIL_FP16, wd[i], 4);
            ane_pb_msg(&op, 3, &nvt);
            ane_enc_nm(&op, cf);
            ane_pb_msg(&blk, 3, &op);
            ane_pb_free(&op); ane_pb_free(&nvt);

            ane_pb_init(&op, 128); ane_pb_init(&nvt, 64);
            ane_pb_str(&op, 1, "mul");
            ane_enc_in(&op, "x", cf);
            ane_enc_in(&op, "y", sn[i]);
            ane_enc_nvt(&nvt, cm, ANE_MIL_FP16, wd[i], 4);
            ane_pb_msg(&op, 3, &nvt);
            ane_enc_nm(&op, cm);
            ane_pb_msg(&blk, 3, &op);
            ane_pb_free(&op); ane_pb_free(&nvt);
        }

        char gn[16], un[16], sgn2[16], an[16], yn[16];
        snprintf(gn, sizeof(gn), "g%u", t);
        snprintf(un, sizeof(un), "u%u", t);
        snprintf(sgn2, sizeof(sgn2), "s%u", t);
        snprintf(an, sizeof(an), "a%u", t);
        snprintf(yn, sizeof(yn), (t == n_tiles - 1u && n_tiles == 1u) ? "y" : "y%u", t);

        ane_pb_t op, nvt;
        ane_pb_init(&op, 256); ane_pb_init(&nvt, 64);
        ane_pb_str(&op, 1, "matmul");
        ane_enc_in(&op, "x", "x"); ane_enc_in(&op, "y", wgd);
        ane_enc_in(&op, "transpose_x", "c_false"); ane_enc_in(&op, "transpose_y", "c_false");
        ane_enc_nvt(&nvt, gn, ANE_MIL_FP16, d_h, 4);
        ane_pb_msg(&op, 3, &nvt); ane_enc_nm(&op, gn); ane_pb_msg(&blk, 3, &op);
        ane_pb_free(&op); ane_pb_free(&nvt);

        ane_pb_init(&op, 256); ane_pb_init(&nvt, 64);
        ane_pb_str(&op, 1, "matmul");
        ane_enc_in(&op, "x", "x"); ane_enc_in(&op, "y", wud);
        ane_enc_in(&op, "transpose_x", "c_false"); ane_enc_in(&op, "transpose_y", "c_false");
        ane_enc_nvt(&nvt, un, ANE_MIL_FP16, d_h, 4);
        ane_pb_msg(&op, 3, &nvt); ane_enc_nm(&op, un); ane_pb_msg(&blk, 3, &op);
        ane_pb_free(&op); ane_pb_free(&nvt);

        ane_pb_init(&op, 128); ane_pb_init(&nvt, 64);
        ane_pb_str(&op, 1, "silu");
        ane_enc_in(&op, "x", gn);
        ane_enc_nvt(&nvt, sgn2, ANE_MIL_FP16, d_h, 4);
        ane_pb_msg(&op, 3, &nvt); ane_enc_nm(&op, sgn2); ane_pb_msg(&blk, 3, &op);
        ane_pb_free(&op); ane_pb_free(&nvt);

        ane_pb_init(&op, 128); ane_pb_init(&nvt, 64);
        ane_pb_str(&op, 1, "mul");
        ane_enc_in(&op, "x", sgn2); ane_enc_in(&op, "y", un);
        ane_enc_nvt(&nvt, an, ANE_MIL_FP16, d_h, 4);
        ane_pb_msg(&op, 3, &nvt); ane_enc_nm(&op, an); ane_pb_msg(&blk, 3, &op);
        ane_pb_free(&op); ane_pb_free(&nvt);

        ane_pb_init(&op, 256); ane_pb_init(&nvt, 64);
        ane_pb_str(&op, 1, "matmul");
        ane_enc_in(&op, "x", an); ane_enc_in(&op, "y", wdd);
        ane_enc_in(&op, "transpose_x", "c_false"); ane_enc_in(&op, "transpose_y", "c_false");
        ane_enc_nvt(&nvt, yn, ANE_MIL_FP16, d_x, 4);
        ane_pb_msg(&op, 3, &nvt); ane_enc_nm(&op, yn); ane_pb_msg(&blk, 3, &op);
        ane_pb_free(&op); ane_pb_free(&nvt);

        if (t == 0u) {
            snprintf(acc_name, sizeof(acc_name), "%s", yn);
        } else {
            char sum_n[16];
            snprintf(sum_n, sizeof(sum_n), (t == n_tiles - 1u) ? "y" : "acc%u", t);
            ane_pb_init(&op, 128); ane_pb_init(&nvt, 64);
            ane_pb_str(&op, 1, "add");
            ane_enc_in(&op, "x", acc_name); ane_enc_in(&op, "y", yn);
            ane_enc_nvt(&nvt, sum_n, ANE_MIL_FP16, d_x, 4);
            ane_pb_msg(&op, 3, &nvt); ane_enc_nm(&op, sum_n); ane_pb_msg(&blk, 3, &op);
            ane_pb_free(&op); ane_pb_free(&nvt);
            snprintf(acc_name, sizeof(acc_name), "%s", sum_n);
        }
    }

    ane_add_io(&fn, &desc, "y", ANE_MIL_FP16, ANE_FT_FP16, d_x, 4, 1);
    ane_pb_str(&blk, 2, "y");

    ane_pb_str(&fn, 2, opset);
    {
        ane_pb_t bs;
        ane_pb_init(&bs, blk.len + 32);
        ane_pb_str(&bs, 1, opset);
        ane_pb_msg(&bs, 2, &blk);
        ane_pb_msg(&fn, 3, &bs);
        ane_pb_free(&bs);
    }
    ane_pb_u64(&prog, 1, 1);
    {
        ane_pb_t fe;
        ane_pb_init(&fe, fn.len + 32);
        ane_pb_str(&fe, 1, "main");
        ane_pb_msg(&fe, 2, &fn);
        ane_pb_msg(&prog, 2, &fe);
        ane_pb_free(&fe);
    }
    ane_pb_t model;
    ane_pb_init(&model, prog.len + desc.len + 64);
    ane_pb_u64(&model, 1, 10);
    ane_pb_msg(&model, 2, &desc);
    ane_pb_msg(&model, 502, &prog);

    NSData *res = (blk.oom || fn.oom || prog.oom || desc.oom || model.oom)
        ? nil
        : [NSData dataWithBytes:model.data length:model.len];
    ane_pb_free(&blk);
    ane_pb_free(&fn);
    ane_pb_free(&prog);
    ane_pb_free(&desc);
    ane_pb_free(&model);
    return res;
}

@interface GlimmerAneBuf : NSObject
@property (nonatomic, strong) MLMultiArray *arr;
@property (nonatomic, strong) id<MTLBuffer> mtl;
@end
@implementation GlimmerAneBuf
@end

static GlimmerAneBuf *ane_make_buf(id<MTLDevice> dev, NSArray<NSNumber *> *shape, int is_int8)
{
    NSInteger n = shape.count;
    NSInteger w = shape[n - 1].integerValue;
    NSInteger h = 1;
    for (NSInteger i = 0; i < n - 1; i++) h *= shape[i].integerValue;

    CVPixelBufferRef pb = NULL;
    OSType fmt = is_int8 ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half;
    CVReturn cr = CVPixelBufferCreate(kCFAllocatorDefault, (size_t)w, (size_t)h, fmt,
        (__bridge CFDictionaryRef)@{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{} }, &pb);
    if (cr != kCVReturnSuccess || !pb) return nil;

    IOSurfaceRef surf = CVPixelBufferGetIOSurface(pb);
    if (!surf) {
        CVPixelBufferRelease(pb);
        return nil;
    }
    size_t bpr = IOSurfaceGetBytesPerRow(surf);
    size_t exp_bpr = (size_t)w * (is_int8 ? 1u : 2u);
    void *base = IOSurfaceGetBaseAddress(surf);
    size_t alloc_sz = IOSurfaceGetAllocSize(surf);
    size_t pg = (size_t)sysconf(_SC_PAGESIZE);
    if (pg == 0) pg = 16384;
    if (!base || bpr != exp_bpr || alloc_sz < bpr * (size_t)h ||
        ((uintptr_t)base & (pg - 1u)) != 0u || (alloc_sz & (pg - 1u)) != 0u) {
        CVPixelBufferRelease(pb);
        return nil;
    }

    CVPixelBufferRetain(pb);
    id<MTLBuffer> mtl = [dev newBufferWithBytesNoCopy:base
                                               length:(NSUInteger)alloc_sz
                                              options:MTLResourceStorageModeShared
                                          deallocator:^(void *ptr, NSUInteger len) {
                                              (void)ptr;
                                              (void)len;
                                              CVPixelBufferRelease(pb);
                                          }];
    if (!mtl) {
        CVPixelBufferRelease(pb);
        CVPixelBufferRelease(pb);
        return nil;
    }

    MLMultiArray *arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:shape];
    CVPixelBufferRelease(pb);
    if (!arr) return nil;

    GlimmerAneBuf *ab = [GlimmerAneBuf new];
    ab.arr = arr;
    ab.mtl = mtl;
    return ab;
}

static MLModel *ane_compile_or_load(uint32_t T, uint32_t H, uint32_t FF_tile, uint32_t n_tiles)
{
    NSString *cacheDir = [NSString stringWithFormat:@"/tmp/mlx-asm-ane-cache-%u", (unsigned)getuid()];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:cacheDir withIntermediateDirectories:YES attributes:nil error:nil];

    NSString *compiledPath = [NSString stringWithFormat:@"%@/ffn_i8_v1_H%u_FF%ux%u_T%u.mlmodelc",
                              cacheDir, H, FF_tile, n_tiles, T];
    NSURL *compiledURL = [NSURL fileURLWithPath:compiledPath];
    MLModelConfiguration *cfg = [MLModelConfiguration new];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

    NSError *err = nil;
    if ([fm fileExistsAtPath:compiledPath]) {
        MLModel *cached = [MLModel modelWithContentsOfURL:compiledURL configuration:cfg error:&err];
        if (cached) return cached;
        [fm removeItemAtPath:compiledPath error:nil];
    }

    NSString *specPath = [NSString stringWithFormat:@"%@/ffn_i8_v1_H%u_FF%ux%u_T%u_%d.mlmodel",
                          cacheDir, H, FF_tile, n_tiles, T, (int)getpid()];
    NSData *spec = ane_build_tiled_ffn_spec(T, H, FF_tile, n_tiles);
    if (!spec || ![spec writeToFile:specPath atomically:YES]) return nil;

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSURL *tmpCompiled = [MLModel compileModelAtURL:[NSURL fileURLWithPath:specPath] error:&err];
#pragma clang diagnostic pop
    [fm removeItemAtPath:specPath error:nil];
    if (!tmpCompiled) {
        fprintf(stderr, "glimmer_ane: compile T=%u failed: %s\n", T,
                err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    [fm moveItemAtURL:tmpCompiled toURL:compiledURL error:nil];
    NSURL *loadURL = [fm fileExistsAtPath:compiledPath] ? compiledURL : tmpCompiled;
    MLModel *m = [MLModel modelWithContentsOfURL:loadURL configuration:cfg error:&err];
    if (!m) {
        fprintf(stderr, "glimmer_ane: load T=%u failed: %s\n", T,
                err ? err.localizedDescription.UTF8String : "unknown");
    }
    return m;
}

@interface GlimmerAneCtx () {
    MLModel *_m256;
    MLModel *_m512;
    GlimmerAneBuf *_x256;
    GlimmerAneBuf *_y256;
    GlimmerAneBuf *_x512;
    GlimmerAneBuf *_y512;
    GlimmerAneBuf *_wg[2][GL_ANE_MAX_TILES];
    GlimmerAneBuf *_wu[2][GL_ANE_MAX_TILES];
    GlimmerAneBuf *_wd[2][GL_ANE_MAX_TILES];
    GlimmerAneBuf *_sg[2][GL_ANE_MAX_TILES];
    GlimmerAneBuf *_su[2][GL_ANE_MAX_TILES];
    GlimmerAneBuf *_sd[2][GL_ANE_MAX_TILES];
    MLDictionaryFeatureProvider *_fp256[2];
    MLDictionaryFeatureProvider *_fp512[2];
    MLPredictionOptions *_opts256;
    MLPredictionOptions *_opts512;
    dispatch_queue_t _queue;
}
@end

@implementation GlimmerAneCtx

+ (nullable instancetype)createWithDevice:(id<MTLDevice>)dev H:(uint32_t)H FF:(uint32_t)FF
{
    const char *en = getenv("MLXASM_ENABLE_ANE");
    if (!en || atoi(en) <= 0) return nil;
    const char *dis = getenv("MLXASM_DISABLE_ANE");
    if (dis && atoi(dis) > 0) return nil;
    if (@available(macOS 26.0, *)) {
    } else {
        return nil;
    }
    if (!dev || H < 256u || (H & 63u) != 0u || FF < 2048u || (FF & 63u) != 0u) return nil;

    double share = 0.385;
    const char *sh_env = getenv("MLXASM_ANE_SHARE");
    if (sh_env && sh_env[0]) {
        double v = atof(sh_env);
        if (v <= 0.0) return nil;
        if (v >= 0.1 && v <= 0.6) share = v;
    }

    uint32_t target_ane = (uint32_t)lrint((double)FF * share);
    /* Align to 128 so both n_tiles=2 and 64-col groups are exact */
    target_ane = (target_ane + 64u) & ~127u;
    if (target_ane < 1024u || target_ane >= FF - 512u) return nil;

    uint32_t n_tiles = 2u;
    if (target_ane > 8192u) n_tiles = 3u;
    if (n_tiles > GL_ANE_MAX_TILES) return nil;
    uint32_t step = n_tiles * 64u;
    uint32_t ff_ane = ((target_ane + step / 2u) / step) * step;
    if (ff_ane == 0u || ff_ane >= FF) return nil;
    uint32_t ff_tile = ff_ane / n_tiles;
    uint32_t ff_gpu = FF - ff_ane;
    if ((ff_gpu & 63u) != 0u || (ff_tile & 63u) != 0u) return nil;

    uint32_t min_t = 256u;
    const char *mt_env = getenv("MLXASM_ANE_MIN_T");
    if (mt_env && atoi(mt_env) >= 64) min_t = (uint32_t)atoi(mt_env);

    MLModel *m256 = ane_compile_or_load(256u, H, ff_tile, n_tiles);
    MLModel *m512 = ane_compile_or_load(512u, H, ff_tile, n_tiles);
    if (!m256 || !m512) return nil;

    GlimmerAneCtx *ac = [GlimmerAneCtx new];
    ac->enabled = 1;
    ac->H = H;
    ac->FF_total = FF;
    ac->FF_gpu = ff_gpu;
    ac->FF_ane = ff_ane;
    ac->FF_tile = ff_tile;
    ac->n_tiles = n_tiles;
    ac->min_T = min_t;
    ac->_m256 = m256;
    ac->_m512 = m512;
    ac->_queue = dispatch_queue_create("mlxasm.glimmer.ane", DISPATCH_QUEUE_SERIAL);

    ac->_x256 = ane_make_buf(dev, @[@1, @1, @256, @(H)], 0);
    ac->_y256 = ane_make_buf(dev, @[@1, @1, @256, @(H)], 0);
    ac->_x512 = ane_make_buf(dev, @[@1, @1, @512, @(H)], 0);
    ac->_y512 = ane_make_buf(dev, @[@1, @1, @512, @(H)], 0);
    if (!ac->_x256 || !ac->_y256 || !ac->_x512 || !ac->_y512) return nil;

    for (uint32_t s = 0; s < 2u; s++) {
        NSMutableDictionary *d256 = [NSMutableDictionary dictionary];
        NSMutableDictionary *d512 = [NSMutableDictionary dictionary];
        d256[@"x"] = ac->_x256.arr;
        d512[@"x"] = ac->_x512.arr;
        for (uint32_t t = 0; t < n_tiles; t++) {
            ac->_wg[s][t] = ane_make_buf(dev, @[@1, @1, @(H), @(ff_tile)], 1);
            ac->_wu[s][t] = ane_make_buf(dev, @[@1, @1, @(H), @(ff_tile)], 1);
            ac->_wd[s][t] = ane_make_buf(dev, @[@1, @1, @(ff_tile), @(H)], 1);
            ac->_sg[s][t] = ane_make_buf(dev, @[@1, @1, @1, @(ff_tile)], 0);
            ac->_su[s][t] = ane_make_buf(dev, @[@1, @1, @1, @(ff_tile)], 0);
            ac->_sd[s][t] = ane_make_buf(dev, @[@1, @1, @1, @(H)], 0);
            if (!ac->_wg[s][t] || !ac->_wu[s][t] || !ac->_wd[s][t] ||
                !ac->_sg[s][t] || !ac->_su[s][t] || !ac->_sd[s][t]) {
                return nil;
            }
            NSString *k_wg = [NSString stringWithFormat:@"wg%u", t];
            NSString *k_wu = [NSString stringWithFormat:@"wu%u", t];
            NSString *k_wd = [NSString stringWithFormat:@"wd%u", t];
            NSString *k_sg = [NSString stringWithFormat:@"sg%u", t];
            NSString *k_su = [NSString stringWithFormat:@"su%u", t];
            NSString *k_sd = [NSString stringWithFormat:@"sd%u", t];
            d256[k_wg] = d512[k_wg] = ac->_wg[s][t].arr;
            d256[k_wu] = d512[k_wu] = ac->_wu[s][t].arr;
            d256[k_wd] = d512[k_wd] = ac->_wd[s][t].arr;
            d256[k_sg] = d512[k_sg] = ac->_sg[s][t].arr;
            d256[k_su] = d512[k_su] = ac->_su[s][t].arr;
            d256[k_sd] = d512[k_sd] = ac->_sd[s][t].arr;
        }
        NSError *err = nil;
        ac->_fp256[s] = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d256 error:&err];
        ac->_fp512[s] = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d512 error:&err];
        if (!ac->_fp256[s] || !ac->_fp512[s]) return nil;
    }

    ac->_opts256 = [MLPredictionOptions new];
    ac->_opts256.outputBackings = @{ @"y": ac->_y256.arr };
    ac->_opts512 = [MLPredictionOptions new];
    ac->_opts512.outputBackings = @{ @"y": ac->_y512.arr };

    NSError *werr = nil;
    id<MLFeatureProvider> w512 = [ac->_m512 predictionFromFeatures:ac->_fp512[0] options:ac->_opts512 error:&werr];
    if (!w512 || werr) {
        fprintf(stderr, "glimmer_ane: warmup T=512 failed: %s\n",
                werr ? werr.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    werr = nil;
    id<MLFeatureProvider> w256 = [ac->_m256 predictionFromFeatures:ac->_fp256[0] options:ac->_opts256 error:&werr];
    if (!w256 || werr) {
        fprintf(stderr, "glimmer_ane: warmup T=256 failed: %s\n",
                werr ? werr.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    return ac;
}

- (BOOL)supportsT:(uint32_t)T
{
    return (enabled && T >= min_T && T <= 512u);
}

- (uint32_t)modelTForT:(uint32_t)T
{
    return (T <= 256u) ? 256u : 512u;
}

- (id<MTLBuffer>)xBufForT:(uint32_t)T { return (T <= 256u) ? _x256.mtl : _x512.mtl; }
- (id<MTLBuffer>)yBufForT:(uint32_t)T { return (T <= 256u) ? _y256.mtl : _y512.mtl; }

- (id<MTLBuffer>)wgBufForSlot:(uint32_t)slot tile:(uint32_t)tile { return (tile < n_tiles) ? _wg[slot & 1u][tile].mtl : nil; }
- (id<MTLBuffer>)wuBufForSlot:(uint32_t)slot tile:(uint32_t)tile { return (tile < n_tiles) ? _wu[slot & 1u][tile].mtl : nil; }
- (id<MTLBuffer>)wdBufForSlot:(uint32_t)slot tile:(uint32_t)tile { return (tile < n_tiles) ? _wd[slot & 1u][tile].mtl : nil; }
- (id<MTLBuffer>)sgBufForSlot:(uint32_t)slot tile:(uint32_t)tile { return (tile < n_tiles) ? _sg[slot & 1u][tile].mtl : nil; }
- (id<MTLBuffer>)suBufForSlot:(uint32_t)slot tile:(uint32_t)tile { return (tile < n_tiles) ? _su[slot & 1u][tile].mtl : nil; }
- (id<MTLBuffer>)sdBufForSlot:(uint32_t)slot tile:(uint32_t)tile { return (tile < n_tiles) ? _sd[slot & 1u][tile].mtl : nil; }

- (void)evalAsyncForT:(uint32_t)T slot:(uint32_t)slot group:(dispatch_group_t)grp ok:(int *)outOk
{
    uint32_t s = slot & 1u;
    MLModel *m = (T <= 256u) ? _m256 : _m512;
    MLDictionaryFeatureProvider *fp = (T <= 256u) ? _fp256[s] : _fp512[s];
    MLPredictionOptions *opts = (T <= 256u) ? _opts256 : _opts512;
    dispatch_group_async(grp, _queue, ^{
        @autoreleasepool {
            NSError *err = nil;
            id<MLFeatureProvider> res = [m predictionFromFeatures:fp options:opts error:&err];
            if (!res || err) {
                if (outOk) *outOk = 0;
            }
        }
    });
}

@end
