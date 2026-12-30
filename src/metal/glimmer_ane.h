#ifndef MLX_ASM_GLIMMER_ANE_H
#define MLX_ASM_GLIMMER_ANE_H

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

NS_ASSUME_NONNULL_BEGIN

#define GL_ANE_MAX_TILES 4

@interface GlimmerAneCtx : NSObject {
@public
    int      enabled;
    uint32_t H;
    uint32_t FF_total;
    uint32_t FF_gpu;
    uint32_t FF_ane;
    uint32_t FF_tile;
    uint32_t n_tiles;
    uint32_t min_T;
}

+ (nullable instancetype)createWithDevice:(id<MTLDevice>)dev H:(uint32_t)H FF:(uint32_t)FF;

- (BOOL)supportsT:(uint32_t)T;
- (uint32_t)modelTForT:(uint32_t)T;

- (id<MTLBuffer>)xBufForT:(uint32_t)T;
- (id<MTLBuffer>)yBufForT:(uint32_t)T;

- (id<MTLBuffer>)wgBufForSlot:(uint32_t)slot tile:(uint32_t)tile;
- (id<MTLBuffer>)wuBufForSlot:(uint32_t)slot tile:(uint32_t)tile;
- (id<MTLBuffer>)wdBufForSlot:(uint32_t)slot tile:(uint32_t)tile;
- (id<MTLBuffer>)sgBufForSlot:(uint32_t)slot tile:(uint32_t)tile;
- (id<MTLBuffer>)suBufForSlot:(uint32_t)slot tile:(uint32_t)tile;
- (id<MTLBuffer>)sdBufForSlot:(uint32_t)slot tile:(uint32_t)tile;

- (void)evalAsyncForT:(uint32_t)T slot:(uint32_t)slot group:(dispatch_group_t)grp ok:(int *)outOk;

@end

NS_ASSUME_NONNULL_END
#endif

#endif
