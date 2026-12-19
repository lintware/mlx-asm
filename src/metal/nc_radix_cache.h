#ifndef MLX_ASM_NC_RADIX_CACHE_H
#define MLX_ASM_NC_RADIX_CACHE_H

#include <stddef.h>
#include <stdint.h>

#define NC_RADIX_MAX_KV_BUFS 48
#define NC_RADIX_MAX_GDP     32

#define NC_RADIX_PRIO_STRIDE 0
#define NC_RADIX_PRIO_DECODE 1
#define NC_RADIX_PRIO_BRANCH 2
#define NC_RADIX_PRIO_PROMPT 3
#define NC_RADIX_PRIO_SYSTEM 4

typedef struct {
    void  *ptr;
    size_t stride;
    int    is_mtp;
} nc_radix_kv_desc_t;

typedef struct {
    uint32_t           max_ctx;
    int                n_kv_bufs;
    nc_radix_kv_desc_t kv_bufs[NC_RADIX_MAX_KV_BUFS];
    int                n_gdp;
    void              *gdp_S[NC_RADIX_MAX_GDP];
    void              *gdp_conv[NC_RADIX_MAX_GDP];
    size_t             gdp_s_bytes;
    size_t             gdp_c_bytes;
    size_t             h_final_bytes;
    size_t             max_kv_bytes;
    int                max_gdn_slots;
} nc_radix_hw_t;

typedef struct nc_radix_node nc_radix_node_t;
typedef struct nc_radix_cache nc_radix_cache_t;

typedef struct {
    nc_radix_node_t *best_node;
    size_t           cached_len;
    size_t           lcp_len;
} nc_radix_match_t;

typedef struct {
    size_t copied_kv_tokens;
    size_t skipped_kv_tokens;
    int    copied_gdn;
    double restore_sec;
} nc_radix_restore_stats_t;

typedef struct {
    size_t   total_nodes;
    size_t   used_kv_pages;
    size_t   total_kv_pages;
    size_t   used_gdn_slots;
    size_t   max_gdn_slots;
    size_t   cached_unique_tokens;
    uint64_t evict_leaves;
    uint64_t evict_gdn;
} nc_radix_info_t;

nc_radix_cache_t *nc_radix_create(const nc_radix_hw_t *hw);
void              nc_radix_destroy(nc_radix_cache_t *rc);

nc_radix_match_t  nc_radix_match(nc_radix_cache_t *rc, const int32_t *tokens, size_t n_tokens);
void              nc_radix_pin_path(nc_radix_node_t *node);
void              nc_radix_unpin_path(nc_radix_node_t *node);

int               nc_radix_restore(nc_radix_cache_t *rc, nc_radix_node_t *node,
                                   float *out_h_final, nc_radix_restore_stats_t *out_stats);

void              nc_radix_mark_dirty_main(nc_radix_cache_t *rc, size_t pos0, size_t count);
void              nc_radix_mark_dirty_mtp(nc_radix_cache_t *rc, size_t pos0, size_t count);
void              nc_radix_mark_gdn_dirty(nc_radix_cache_t *rc);

nc_radix_node_t  *nc_radix_insert(nc_radix_cache_t *rc, const int32_t *tokens, size_t len,
                                  const float *h_final_last, int prio);

void              nc_radix_get_info(const nc_radix_cache_t *rc, nc_radix_info_t *out_info);

#endif
