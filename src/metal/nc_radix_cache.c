#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "nc_radix_cache.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#define NC_RADIX_PAGE_TOKENS 64
#define NC_RADIX_SLAB_PAGES  32

typedef struct {
    int      page_id;
    uint16_t off;
    uint16_t len;
} nc_kv_slice_t;

typedef struct {
    int      slab_idx;
    size_t   slab_off;
    uint64_t uid;
    int      refcount;
    uint16_t used;
    int      next_free;
} nc_kv_page_t;

typedef struct {
    void            *gdp_S;
    void            *gdp_conv;
    float           *h_final;
    nc_radix_node_t *owner;
    int              prio;
    uint64_t         stamp;
    int              in_use;
} nc_gdn_slot_t;

typedef struct {
    int      page_id;
    uint16_t page_off;
    uint32_t gpu_pos;
    uint16_t len;
} nc_kv_copy_op_t;

struct nc_radix_node {
    nc_radix_node_t  *parent;
    nc_radix_node_t **children;
    int               n_children;
    int               cap_children;
    int32_t          *tokens;
    size_t            edge_len;
    size_t            start_pos;
    size_t            depth;
    nc_kv_slice_t    *slices;
    int               n_slices;
    int               cap_slices;
    int               gdn_slot;
    uint64_t          last_access;
    int               pin_count;
};

struct nc_radix_cache {
    nc_radix_hw_t     hw;
    nc_radix_node_t  *root;
    size_t            buf_page_off[NC_RADIX_MAX_KV_BUFS];
    size_t            page_bytes;
    uint8_t         **slabs;
    int               n_slabs;
    int               max_slabs;
    nc_kv_page_t     *pages;
    int               n_alloc_pages;
    int               max_pages;
    int               used_pages;
    int               free_head;
    nc_gdn_slot_t    *gdn_slots;
    int               max_gdn_slots;
    int               used_gdn_slots;
    uint64_t         *live_tok_uid;
    nc_radix_node_t  *live_gdn_node;
    int               live_gdn_valid;
    uint64_t          clock;
    uint64_t          page_uid_clock;
    size_t            total_nodes;
    size_t            cached_unique_tokens;
    uint64_t          evict_leaves;
    uint64_t          evict_gdn;
};

static double nc_radix_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *nc_aligned_alloc(size_t align, size_t size)
{
    void *p = NULL;
    if (size == 0) return NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    return p;
}

static size_t nc_align64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

static inline uint64_t nc_make_tok_uid(uint64_t page_uid, uint16_t off)
{
    return (page_uid << 16) | (uint64_t)off;
}

static nc_radix_node_t *nc_node_alloc(void)
{
    nc_radix_node_t *n = calloc(1, sizeof(nc_radix_node_t));
    if (n) n->gdn_slot = -1;
    return n;
}

static nc_radix_node_t *nc_node_find_child(const nc_radix_node_t *n, int32_t tok)
{
    for (int i = 0; i < n->n_children; i++) {
        if (n->children[i]->tokens[0] == tok) return n->children[i];
    }
    return NULL;
}

static int nc_node_add_child(nc_radix_node_t *parent, nc_radix_node_t *child)
{
    if (parent->n_children >= parent->cap_children) {
        int nc = parent->cap_children ? parent->cap_children * 2 : 4;
        nc_radix_node_t **arr = realloc(parent->children, (size_t)nc * sizeof(nc_radix_node_t *));
        if (!arr) return -1;
        parent->children = arr;
        parent->cap_children = nc;
    }
    parent->children[parent->n_children++] = child;
    child->parent = parent;
    return 0;
}

static void nc_node_remove_child(nc_radix_node_t *parent, nc_radix_node_t *child)
{
    for (int i = 0; i < parent->n_children; i++) {
        if (parent->children[i] == child) {
            parent->children[i] = parent->children[--parent->n_children];
            return;
        }
    }
}

static void nc_node_replace_child(nc_radix_node_t *parent, nc_radix_node_t *old_c, nc_radix_node_t *new_c)
{
    for (int i = 0; i < parent->n_children; i++) {
        if (parent->children[i] == old_c) {
            parent->children[i] = new_c;
            new_c->parent = parent;
            return;
        }
    }
}

static void nc_radix_release_page(nc_radix_cache_t *rc, int pid)
{
    if (pid < 0 || pid >= rc->n_alloc_pages) return;
    nc_kv_page_t *pg = &rc->pages[pid];
    if (pg->refcount > 0) pg->refcount--;
    if (pg->refcount == 0) {
        pg->uid = 0;
        pg->used = 0;
        pg->next_free = rc->free_head;
        rc->free_head = pid;
        if (rc->used_pages > 0) rc->used_pages--;
    }
}

static void nc_radix_release_gdn(nc_radix_cache_t *rc, int sid)
{
    if (sid < 0 || sid >= rc->max_gdn_slots) return;
    nc_gdn_slot_t *sl = &rc->gdn_slots[sid];
    if (!sl->in_use) return;
    if (sl->owner) {
        if (rc->live_gdn_node == sl->owner) {
            rc->live_gdn_node = NULL;
            rc->live_gdn_valid = 0;
        }
        sl->owner->gdn_slot = -1;
        sl->owner = NULL;
    }
    sl->in_use = 0;
    sl->prio = 0;
    sl->stamp = 0;
    if (rc->used_gdn_slots > 0) rc->used_gdn_slots--;
}

static void nc_radix_free_node_self(nc_radix_cache_t *rc, nc_radix_node_t *n)
{
    if (!n) return;
    if (n->gdn_slot >= 0) {
        nc_radix_release_gdn(rc, n->gdn_slot);
    }
    for (int i = 0; i < n->n_slices; i++) {
        nc_radix_release_page(rc, n->slices[i].page_id);
    }
    if (rc->cached_unique_tokens >= n->edge_len) {
        rc->cached_unique_tokens -= n->edge_len;
    } else {
        rc->cached_unique_tokens = 0;
    }
    if (rc->live_gdn_node == n) {
        rc->live_gdn_node = NULL;
        rc->live_gdn_valid = 0;
    }
    free(n->tokens);
    free(n->slices);
    free(n->children);
    free(n);
    if (rc->total_nodes > 0) rc->total_nodes--;
}

static void nc_radix_destroy_subtree(nc_radix_cache_t *rc, nc_radix_node_t *n)
{
    if (!n) return;
    for (int i = 0; i < n->n_children; i++) {
        nc_radix_destroy_subtree(rc, n->children[i]);
    }
    n->n_children = 0;
    nc_radix_free_node_self(rc, n);
}

static void nc_radix_prune_empty_ancestors(nc_radix_cache_t *rc, nc_radix_node_t *n)
{
    while (n && n != rc->root && n->n_children == 0 && n->gdn_slot < 0 && n->pin_count == 0) {
        nc_radix_node_t *p = n->parent;
        if (p) nc_node_remove_child(p, n);
        nc_radix_free_node_self(rc, n);
        n = p;
    }
}

static void nc_radix_find_lru_leaf_rec(nc_radix_node_t *n, nc_radix_node_t **best_out)
{
    if (n->n_children == 0) {
        if (n->pin_count > 0) return;
        if (!*best_out) {
            *best_out = n;
        } else {
            int n_dead = (n->gdn_slot < 0);
            int b_dead = ((*best_out)->gdn_slot < 0);
            if ((n_dead && !b_dead) ||
                (n_dead == b_dead && n->last_access < (*best_out)->last_access)) {
                *best_out = n;
            }
        }
        return;
    }
    for (int i = 0; i < n->n_children; i++) {
        nc_radix_find_lru_leaf_rec(n->children[i], best_out);
    }
}

static int nc_radix_evict_one_leaf(nc_radix_cache_t *rc)
{
    nc_radix_node_t *victim = NULL;
    for (int i = 0; i < rc->root->n_children; i++) {
        nc_radix_find_lru_leaf_rec(rc->root->children[i], &victim);
    }
    if (!victim) return 0;
    nc_radix_node_t *parent = victim->parent;
    if (parent) nc_node_remove_child(parent, victim);
    nc_radix_free_node_self(rc, victim);
    rc->evict_leaves++;
    nc_radix_prune_empty_ancestors(rc, parent);
    return 1;
}

static int nc_radix_grow_slab(nc_radix_cache_t *rc)
{
    if (rc->n_alloc_pages >= rc->max_pages || rc->n_slabs >= rc->max_slabs) return 0;
    int take = rc->max_pages - rc->n_alloc_pages;
    if (take > NC_RADIX_SLAB_PAGES) take = NC_RADIX_SLAB_PAGES;
    uint8_t *slab = (uint8_t *)nc_aligned_alloc(64, (size_t)take * rc->page_bytes);
    if (!slab) return 0;
    int sidx = rc->n_slabs++;
    rc->slabs[sidx] = slab;
    int base_pid = rc->n_alloc_pages;
    for (int i = take - 1; i >= 0; i--) {
        int pid = base_pid + i;
        rc->pages[pid].slab_idx = sidx;
        rc->pages[pid].slab_off = (size_t)i * rc->page_bytes;
        rc->pages[pid].uid = 0;
        rc->pages[pid].refcount = 0;
        rc->pages[pid].used = 0;
        rc->pages[pid].next_free = rc->free_head;
        rc->free_head = pid;
    }
    rc->n_alloc_pages += take;
    return 1;
}

static int nc_radix_alloc_page(nc_radix_cache_t *rc)
{
    while (rc->free_head < 0) {
        if (nc_radix_grow_slab(rc)) break;
        if (!nc_radix_evict_one_leaf(rc)) return -1;
    }
    int pid = rc->free_head;
    rc->free_head = rc->pages[pid].next_free;
    rc->pages[pid].next_free = -1;
    rc->pages[pid].uid = ++rc->page_uid_clock;
    rc->pages[pid].refcount = 1;
    rc->pages[pid].used = 0;
    rc->used_pages++;
    return pid;
}

static int nc_radix_ensure_gdn_bufs(nc_radix_cache_t *rc, int sid)
{
    nc_gdn_slot_t *sl = &rc->gdn_slots[sid];
    if (sl->gdp_S || rc->hw.n_gdp <= 0) {
        if (!sl->h_final && rc->hw.h_final_bytes > 0) {
            sl->h_final = (float *)nc_aligned_alloc(64, rc->hw.h_final_bytes);
            if (!sl->h_final) return -1;
        }
        return 0;
    }
    size_t s_tot = (size_t)rc->hw.n_gdp * rc->hw.gdp_s_bytes;
    size_t c_tot = (size_t)rc->hw.n_gdp * rc->hw.gdp_c_bytes;
    sl->gdp_S = nc_aligned_alloc(64, s_tot);
    sl->gdp_conv = nc_aligned_alloc(64, c_tot);
    if (rc->hw.h_final_bytes > 0) {
        sl->h_final = (float *)nc_aligned_alloc(64, rc->hw.h_final_bytes);
    }
    if (!sl->gdp_S || !sl->gdp_conv || (rc->hw.h_final_bytes > 0 && !sl->h_final)) {
        free(sl->gdp_S);
        free(sl->gdp_conv);
        free(sl->h_final);
        sl->gdp_S = NULL;
        sl->gdp_conv = NULL;
        sl->h_final = NULL;
        return -1;
    }
    return 0;
}

static int nc_radix_alloc_gdn_slot(nc_radix_cache_t *rc, int prio)
{
    int reuse_sid = -1;
    int fresh_sid = -1;
    for (int i = 0; i < rc->max_gdn_slots; i++) {
        if (!rc->gdn_slots[i].in_use) {
            if (rc->gdn_slots[i].gdp_S || rc->gdn_slots[i].h_final) {
                reuse_sid = i;
                break;
            }
            if (fresh_sid < 0) fresh_sid = i;
        }
    }
    int sid = (reuse_sid >= 0) ? reuse_sid : fresh_sid;
    if (sid >= 0) {
        if (nc_radix_ensure_gdn_bufs(rc, sid) != 0) return -1;
        return sid;
    }

    int victim = -1;
    for (int i = 0; i < rc->max_gdn_slots; i++) {
        nc_gdn_slot_t *sl = &rc->gdn_slots[i];
        if (!sl->in_use) continue;
        if (sl->owner && sl->owner->pin_count > 0) continue;
        if (victim < 0 ||
            sl->prio < rc->gdn_slots[victim].prio ||
            (sl->prio == rc->gdn_slots[victim].prio && sl->stamp < rc->gdn_slots[victim].stamp)) {
            victim = i;
        }
    }
    if (victim < 0) return -1;
    if (prio == NC_RADIX_PRIO_STRIDE && rc->gdn_slots[victim].prio >= NC_RADIX_PRIO_PROMPT) {
        return -1;
    }
    nc_radix_node_t *old_owner = rc->gdn_slots[victim].owner;
    nc_radix_release_gdn(rc, victim);
    rc->evict_gdn++;
    if (old_owner) {
        nc_radix_prune_empty_ancestors(rc, old_owner);
    }
    if (nc_radix_ensure_gdn_bufs(rc, victim) != 0) return -1;
    return victim;
}

static void nc_radix_copy_kv_buf(const nc_radix_cache_t *rc, size_t b,
                                 const nc_kv_copy_op_t *ops, size_t n_ops, int to_gpu)
{
    uint8_t *gpu_base = (uint8_t *)rc->hw.kv_bufs[b].ptr;
    size_t stride = rc->hw.kv_bufs[b].stride;
    int is_mtp = rc->hw.kv_bufs[b].is_mtp;
    size_t boff = rc->buf_page_off[b];
    for (size_t i = 0; i < n_ops; i++) {
        const nc_kv_copy_op_t *op = &ops[i];
        const nc_kv_page_t *pg = &rc->pages[op->page_id];
        uint8_t *pbase = rc->slabs[pg->slab_idx] + pg->slab_off + boff;
        uint8_t *pptr;
        uint8_t *gptr;
        size_t nb;
        if (!is_mtp) {
            pptr = pbase + (size_t)op->page_off * stride;
            gptr = gpu_base + (size_t)op->gpu_pos * stride;
            nb = (size_t)op->len * stride;
        } else if (op->gpu_pos == 0) {
            if (op->len <= 1) continue;
            pptr = pbase + (size_t)(op->page_off + 1) * stride;
            gptr = gpu_base;
            nb = (size_t)(op->len - 1) * stride;
        } else {
            pptr = pbase + (size_t)op->page_off * stride;
            gptr = gpu_base + (size_t)(op->gpu_pos - 1) * stride;
            nb = (size_t)op->len * stride;
        }
        if (to_gpu) memcpy(gptr, pptr, nb);
        else memcpy(pptr, gptr, nb);
    }
}

static void nc_radix_copy_gdn_layer(const nc_radix_cache_t *rc, const nc_gdn_slot_t *sl,
                                    size_t g, int to_gpu)
{
    size_t sb = rc->hw.gdp_s_bytes;
    size_t cb = rc->hw.gdp_c_bytes;
    uint8_t *s_pool = (uint8_t *)sl->gdp_S;
    uint8_t *c_pool = (uint8_t *)sl->gdp_conv;
    if (to_gpu) {
        memcpy(rc->hw.gdp_S[g], s_pool + g * sb, sb);
        memcpy(rc->hw.gdp_conv[g], c_pool + g * cb, cb);
    } else {
        memcpy(s_pool + g * sb, rc->hw.gdp_S[g], sb);
        memcpy(c_pool + g * cb, rc->hw.gdp_conv[g], cb);
    }
}

static void nc_radix_exec_xfer(const nc_radix_cache_t *rc, const nc_kv_copy_op_t *ops,
                               size_t n_ops, size_t total_kv_tokens,
                               const nc_gdn_slot_t *gdn_sl, int to_gpu)
{
    size_t kv_tasks = (n_ops > 0 && rc->hw.n_kv_bufs > 0) ? (size_t)rc->hw.n_kv_bufs : 0;
    size_t gdn_tasks = (gdn_sl && rc->hw.n_gdp > 0) ? (size_t)rc->hw.n_gdp : 0;
    size_t total_tasks = kv_tasks + gdn_tasks;
    if (total_tasks == 0) return;

#ifdef __APPLE__
    if (total_tasks > 1 && (gdn_tasks > 0 || total_kv_tokens > 16)) {
        dispatch_apply(total_tasks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t idx) {
            if (idx < kv_tasks) {
                nc_radix_copy_kv_buf(rc, idx, ops, n_ops, to_gpu);
            } else {
                nc_radix_copy_gdn_layer(rc, gdn_sl, idx - kv_tasks, to_gpu);
            }
        });
        return;
    }
#endif
    (void)total_kv_tokens;
    for (size_t b = 0; b < kv_tasks; b++) {
        nc_radix_copy_kv_buf(rc, b, ops, n_ops, to_gpu);
    }
    for (size_t g = 0; g < gdn_tasks; g++) {
        nc_radix_copy_gdn_layer(rc, gdn_sl, g, to_gpu);
    }
}

static nc_radix_node_t *nc_radix_split_node(nc_radix_cache_t *rc, nc_radix_node_t *child, size_t split_off)
{
    nc_radix_node_t *parent = child->parent;
    nc_radix_node_t *mid = nc_node_alloc();
    if (!mid) return NULL;

    size_t rem_len = child->edge_len - split_off;
    int32_t *mid_toks = (int32_t *)malloc(split_off * sizeof(int32_t));
    int32_t *suf_toks = (int32_t *)malloc(rem_len * sizeof(int32_t));
    nc_kv_slice_t *mid_sl = (nc_kv_slice_t *)malloc((size_t)(child->n_slices + 1) * sizeof(nc_kv_slice_t));
    nc_kv_slice_t *suf_sl = (nc_kv_slice_t *)malloc((size_t)(child->n_slices + 1) * sizeof(nc_kv_slice_t));
    if (!mid_toks || !suf_toks || !mid_sl || !suf_sl) {
        free(mid_toks);
        free(suf_toks);
        free(mid_sl);
        free(suf_sl);
        free(mid);
        return NULL;
    }

    memcpy(mid_toks, child->tokens, split_off * sizeof(int32_t));
    memcpy(suf_toks, child->tokens + split_off, rem_len * sizeof(int32_t));

    int n_mid = 0, n_suf = 0;
    size_t acc = 0;
    for (int i = 0; i < child->n_slices; i++) {
        nc_kv_slice_t s = child->slices[i];
        if (acc + s.len <= split_off) {
            mid_sl[n_mid++] = s;
        } else if (acc >= split_off) {
            suf_sl[n_suf++] = s;
        } else {
            uint16_t left_len = (uint16_t)(split_off - acc);
            uint16_t right_len = (uint16_t)(s.len - left_len);
            nc_kv_slice_t sl_l = { s.page_id, s.off, left_len };
            nc_kv_slice_t sl_r = { s.page_id, (uint16_t)(s.off + left_len), right_len };
            mid_sl[n_mid++] = sl_l;
            suf_sl[n_suf++] = sl_r;
            rc->pages[s.page_id].refcount++;
        }
        acc += s.len;
    }

    mid->tokens = mid_toks;
    mid->edge_len = split_off;
    mid->start_pos = child->start_pos;
    mid->depth = child->start_pos + split_off;
    mid->slices = mid_sl;
    mid->n_slices = n_mid;
    mid->cap_slices = child->n_slices + 1;
    mid->last_access = child->last_access;
    mid->pin_count = child->pin_count;

    if (nc_node_add_child(mid, child) != 0) {
        for (int i = 0; i < n_mid; i++) {
            if (i == n_mid - 1 && n_suf > 0 && mid_sl[i].page_id == suf_sl[0].page_id) {
                rc->pages[mid_sl[i].page_id].refcount--;
            }
        }
        free(mid_toks);
        free(suf_toks);
        free(mid_sl);
        free(suf_sl);
        free(mid->children);
        free(mid);
        return NULL;
    }

    free(child->tokens);
    child->tokens = suf_toks;
    child->start_pos += split_off;
    child->edge_len = rem_len;
    free(child->slices);
    child->slices = suf_sl;
    child->n_slices = n_suf;
    child->cap_slices = child->n_slices + 1;

    nc_node_replace_child(parent, child, mid);
    rc->total_nodes++;
    return mid;
}

static void nc_radix_stamp_node_live(nc_radix_cache_t *rc, const nc_radix_node_t *n)
{
    size_t pos = n->start_pos;
    for (int i = 0; i < n->n_slices; i++) {
        const nc_kv_slice_t *s = &n->slices[i];
        uint64_t puid = rc->pages[s->page_id].uid;
        for (uint16_t j = 0; j < s->len; j++) {
            if (pos + j < rc->hw.max_ctx) {
                rc->live_tok_uid[pos + j] = nc_make_tok_uid(puid, (uint16_t)(s->off + j));
            }
        }
        pos += s->len;
    }
}

static void nc_radix_touch_path(nc_radix_cache_t *rc, nc_radix_node_t *n)
{
    uint64_t t = ++rc->clock;
    while (n && n != rc->root) {
        n->last_access = t;
        n = n->parent;
    }
}

nc_radix_cache_t *nc_radix_create(const nc_radix_hw_t *hw)
{
    if (!hw || hw->max_ctx == 0) return NULL;
    if (hw->n_kv_bufs < 0 || hw->n_kv_bufs > NC_RADIX_MAX_KV_BUFS) return NULL;
    if (hw->n_gdp < 0 || hw->n_gdp > NC_RADIX_MAX_GDP) return NULL;
    nc_radix_cache_t *rc = (nc_radix_cache_t *)calloc(1, sizeof(nc_radix_cache_t));
    if (!rc) return NULL;
    rc->hw = *hw;

    size_t pbytes = 0;
    for (int b = 0; b < hw->n_kv_bufs; b++) {
        size_t stride = hw->kv_bufs[b].stride;
        if (stride > (SIZE_MAX - 64) / (size_t)NC_RADIX_PAGE_TOKENS) {
            nc_radix_destroy(rc);
            return NULL;
        }
        size_t add = nc_align64((size_t)NC_RADIX_PAGE_TOKENS * stride);
        if (pbytes > SIZE_MAX - add) {
            nc_radix_destroy(rc);
            return NULL;
        }
        rc->buf_page_off[b] = pbytes;
        pbytes += add;
    }
    rc->page_bytes = pbytes;

    size_t max_kv = hw->max_kv_bytes ? hw->max_kv_bytes : (1024ULL * 1024ULL * 1024ULL);
    size_t max_pages_sz = (pbytes > 0) ? (max_kv / pbytes) : 0;
    if (max_pages_sz > (size_t)INT32_MAX) max_pages_sz = (size_t)INT32_MAX;
    int max_pages = (int)max_pages_sz;
    if (pbytes > 0 && max_pages < 16) max_pages = 16;
    rc->max_pages = max_pages;
    rc->max_slabs = (max_pages + NC_RADIX_SLAB_PAGES - 1) / NC_RADIX_SLAB_PAGES;
    rc->free_head = -1;

    if (max_pages > 0) {
        rc->pages = (nc_kv_page_t *)calloc((size_t)max_pages, sizeof(nc_kv_page_t));
        rc->slabs = (uint8_t **)calloc((size_t)rc->max_slabs, sizeof(uint8_t *));
        if (!rc->pages || !rc->slabs) {
            nc_radix_destroy(rc);
            return NULL;
        }
    }

    rc->max_gdn_slots = hw->max_gdn_slots > 0 ? hw->max_gdn_slots : 32;
    rc->gdn_slots = (nc_gdn_slot_t *)calloc((size_t)rc->max_gdn_slots, sizeof(nc_gdn_slot_t));
    rc->live_tok_uid = (uint64_t *)calloc((size_t)hw->max_ctx, sizeof(uint64_t));
    rc->root = nc_node_alloc();
    if (!rc->gdn_slots || !rc->live_tok_uid || !rc->root) {
        nc_radix_destroy(rc);
        return NULL;
    }
    rc->total_nodes = 1;
    return rc;
}

void nc_radix_destroy(nc_radix_cache_t *rc)
{
    if (!rc) return;
    if (rc->root) {
        nc_radix_destroy_subtree(rc, rc->root);
        rc->root = NULL;
    }
    if (rc->gdn_slots) {
        for (int i = 0; i < rc->max_gdn_slots; i++) {
            free(rc->gdn_slots[i].gdp_S);
            free(rc->gdn_slots[i].gdp_conv);
            free(rc->gdn_slots[i].h_final);
        }
        free(rc->gdn_slots);
    }
    if (rc->slabs) {
        for (int i = 0; i < rc->n_slabs; i++) {
            free(rc->slabs[i]);
        }
        free(rc->slabs);
    }
    free(rc->pages);
    free(rc->live_tok_uid);
    free(rc);
}

nc_radix_match_t nc_radix_match(nc_radix_cache_t *rc, const int32_t *tokens, size_t n_tokens)
{
    nc_radix_match_t res = { NULL, 0, 0 };
    if (!rc || !rc->root || !tokens || n_tokens == 0) return res;

    nc_radix_node_t *cur = rc->root;
    size_t pos = 0;
    while (pos < n_tokens) {
        nc_radix_node_t *ch = nc_node_find_child(cur, tokens[pos]);
        if (!ch) break;
        size_t lim = ch->edge_len;
        if (pos + lim > n_tokens) lim = n_tokens - pos;
        size_t m = 0;
        while (m < lim && ch->tokens[m] == tokens[pos + m]) m++;
        pos += m;
        if (m < ch->edge_len) break;
        cur = ch;
        if (cur->gdn_slot >= 0) {
            res.best_node = cur;
            res.cached_len = cur->depth;
        }
    }
    res.lcp_len = pos;
    if (res.best_node) {
        nc_radix_touch_path(rc, res.best_node);
        rc->gdn_slots[res.best_node->gdn_slot].stamp = rc->clock;
    }
    return res;
}

void nc_radix_pin_path(nc_radix_node_t *node)
{
    while (node) {
        node->pin_count++;
        node = node->parent;
    }
}

void nc_radix_unpin_path(nc_radix_node_t *node)
{
    while (node) {
        if (node->pin_count > 0) node->pin_count--;
        node = node->parent;
    }
}

int nc_radix_restore(nc_radix_cache_t *rc, nc_radix_node_t *node,
                     float *out_h_final, nc_radix_restore_stats_t *out_stats)
{
    if (!rc || !node || node->gdn_slot < 0) return -1;
    double t0 = nc_radix_now();

    size_t path_cap = 64, path_len = 0;
    nc_radix_node_t **path = (nc_radix_node_t **)malloc(path_cap * sizeof(nc_radix_node_t *));
    if (!path) return -1;
    for (nc_radix_node_t *cur = node; cur && cur != rc->root; cur = cur->parent) {
        if (path_len >= path_cap) {
            path_cap *= 2;
            nc_radix_node_t **np = (nc_radix_node_t **)realloc(path, path_cap * sizeof(nc_radix_node_t *));
            if (!np) { free(path); return -1; }
            path = np;
        }
        path[path_len++] = cur;
    }

    size_t ops_cap = 256, n_ops = 0;
    nc_kv_copy_op_t *ops = (nc_kv_copy_op_t *)malloc(ops_cap * sizeof(nc_kv_copy_op_t));
    if (!ops) { free(path); return -1; }

    size_t copied_toks = 0;
    size_t skipped_toks = 0;
    for (size_t pi = path_len; pi > 0; pi--) {
        nc_radix_node_t *n = path[pi - 1];
        size_t pos = n->start_pos;
        for (int si = 0; si < n->n_slices; si++) {
            const nc_kv_slice_t *s = &n->slices[si];
            uint64_t puid = rc->pages[s->page_id].uid;
            uint16_t j = 0;
            while (j < s->len) {
                while (j < s->len &&
                       rc->live_tok_uid[pos + j] == nc_make_tok_uid(puid, (uint16_t)(s->off + j))) {
                    j++;
                    skipped_toks++;
                }
                if (j >= s->len) break;
                uint16_t j0 = j;
                while (j < s->len &&
                       rc->live_tok_uid[pos + j] != nc_make_tok_uid(puid, (uint16_t)(s->off + j))) {
                    j++;
                }
                uint16_t rlen = (uint16_t)(j - j0);
                if (n_ops >= ops_cap) {
                    ops_cap *= 2;
                    nc_kv_copy_op_t *no = (nc_kv_copy_op_t *)realloc(ops, ops_cap * sizeof(nc_kv_copy_op_t));
                    if (!no) { free(ops); free(path); return -1; }
                    ops = no;
                }
                ops[n_ops].page_id = s->page_id;
                ops[n_ops].page_off = (uint16_t)(s->off + j0);
                ops[n_ops].gpu_pos = (uint32_t)(pos + j0);
                ops[n_ops].len = rlen;
                n_ops++;
                copied_toks += rlen;
                for (uint16_t k = j0; k < j; k++) {
                    rc->live_tok_uid[pos + k] = nc_make_tok_uid(puid, (uint16_t)(s->off + k));
                }
            }
            pos += s->len;
        }
    }

    nc_gdn_slot_t *sl = &rc->gdn_slots[node->gdn_slot];
    int need_gdn = !(rc->live_gdn_valid && rc->live_gdn_node == node);
    nc_radix_exec_xfer(rc, ops, n_ops, copied_toks, need_gdn ? sl : NULL, 1);
    free(ops);
    free(path);

    int copied_gdn = 0;
    if (need_gdn) {
        rc->live_gdn_node = node;
        rc->live_gdn_valid = 1;
        copied_gdn = 1;
    }
    if (out_h_final && sl->h_final && rc->hw.h_final_bytes > 0) {
        memcpy(out_h_final, sl->h_final, rc->hw.h_final_bytes);
    }

    nc_radix_touch_path(rc, node);
    sl->stamp = rc->clock;

    if (out_stats) {
        out_stats->copied_kv_tokens = copied_toks;
        out_stats->skipped_kv_tokens = skipped_toks;
        out_stats->copied_gdn = copied_gdn;
        out_stats->restore_sec = nc_radix_now() - t0;
    }
    return 0;
}

void nc_radix_mark_dirty_main(nc_radix_cache_t *rc, size_t pos0, size_t count)
{
    if (!rc) return;
    if (pos0 < rc->hw.max_ctx && count > 0) {
        size_t end = pos0 + count;
        if (end > rc->hw.max_ctx) end = rc->hw.max_ctx;
        memset(&rc->live_tok_uid[pos0], 0, (end - pos0) * sizeof(uint64_t));
    }
    rc->live_gdn_valid = 0;
    rc->live_gdn_node = NULL;
}

void nc_radix_mark_dirty_mtp(nc_radix_cache_t *rc, size_t pos0, size_t count)
{
    if (!rc || count == 0) return;
    size_t start = pos0 + 1;
    if (start >= rc->hw.max_ctx) return;
    size_t end = start + count;
    if (end > rc->hw.max_ctx) end = rc->hw.max_ctx;
    memset(&rc->live_tok_uid[start], 0, (end - start) * sizeof(uint64_t));
}

void nc_radix_mark_gdn_dirty(nc_radix_cache_t *rc)
{
    if (!rc) return;
    rc->live_gdn_valid = 0;
    rc->live_gdn_node = NULL;
}

nc_radix_node_t *nc_radix_insert(nc_radix_cache_t *rc, const int32_t *tokens, size_t len,
                                 const float *h_final_last, int prio)
{
    if (!rc || !rc->root || !tokens || len == 0 || len > rc->hw.max_ctx) return NULL;

    nc_radix_node_t *cur = rc->root;
    size_t pos = 0;
    while (pos < len) {
        nc_radix_node_t *ch = nc_node_find_child(cur, tokens[pos]);
        if (!ch) break;
        size_t lim = ch->edge_len;
        if (pos + lim > len) lim = len - pos;
        size_t m = 0;
        while (m < lim && ch->tokens[m] == tokens[pos + m]) m++;
        if (m < ch->edge_len) {
            nc_radix_node_t *mid = nc_radix_split_node(rc, ch, m);
            if (!mid) return NULL;
            nc_radix_stamp_node_live(rc, mid);
            cur = mid;
            pos += m;
            break;
        }
        nc_radix_stamp_node_live(rc, ch);
        cur = ch;
        pos += m;
    }

    nc_kv_copy_op_t *kv_ops = NULL;
    size_t kv_n_ops = 0;
    size_t kv_rem = 0;
    if (pos < len) {
        size_t rem = len - pos;
        size_t need_pages = (rem + NC_RADIX_PAGE_TOKENS - 1) / NC_RADIX_PAGE_TOKENS;
        if (rc->page_bytes > 0 && need_pages > (size_t)rc->max_pages) {
            return NULL;
        }
        nc_radix_pin_path(cur);

        nc_radix_node_t *leaf = nc_node_alloc();
        int32_t *ltoks = (int32_t *)malloc(rem * sizeof(int32_t));
        nc_kv_slice_t *lslices = (rc->page_bytes > 0)
            ? (nc_kv_slice_t *)malloc(need_pages * sizeof(nc_kv_slice_t))
            : NULL;
        nc_kv_copy_op_t *ops = (rc->page_bytes > 0)
            ? (nc_kv_copy_op_t *)malloc(need_pages * sizeof(nc_kv_copy_op_t))
            : NULL;
        if (!leaf || !ltoks || (rc->page_bytes > 0 && (!lslices || !ops))) {
            free(leaf);
            free(ltoks);
            free(lslices);
            free(ops);
            nc_radix_unpin_path(cur);
            return NULL;
        }

        memcpy(ltoks, tokens + pos, rem * sizeof(int32_t));
        leaf->tokens = ltoks;
        leaf->edge_len = rem;
        leaf->start_pos = pos;
        leaf->depth = len;
        leaf->slices = lslices;
        leaf->cap_slices = (int)need_pages;

        int alloc_ok = 1;
        size_t n_ops = 0;
        if (rc->page_bytes > 0) {
            size_t cur_pos = pos;
            size_t left = rem;
            while (left > 0) {
                int pid = nc_radix_alloc_page(rc);
                if (pid < 0) {
                    alloc_ok = 0;
                    break;
                }
                uint16_t take = (left > NC_RADIX_PAGE_TOKENS) ? NC_RADIX_PAGE_TOKENS : (uint16_t)left;
                rc->pages[pid].used = take;
                lslices[leaf->n_slices].page_id = pid;
                lslices[leaf->n_slices].off = 0;
                lslices[leaf->n_slices].len = take;
                leaf->n_slices++;
                ops[n_ops].page_id = pid;
                ops[n_ops].page_off = 0;
                ops[n_ops].gpu_pos = (uint32_t)cur_pos;
                ops[n_ops].len = take;
                n_ops++;
                cur_pos += take;
                left -= take;
            }
        }

        if (!alloc_ok || nc_node_add_child(cur, leaf) != 0) {
            for (int i = 0; i < leaf->n_slices; i++) {
                nc_radix_release_page(rc, leaf->slices[i].page_id);
            }
            free(leaf->tokens);
            free(leaf->slices);
            free(leaf);
            free(ops);
            nc_radix_unpin_path(cur);
            return NULL;
        }

        if (n_ops > 0) {
            nc_radix_stamp_node_live(rc, leaf);
        }
        kv_ops = ops;
        kv_n_ops = n_ops;
        kv_rem = rem;
        rc->total_nodes++;
        rc->cached_unique_tokens += rem;
        nc_radix_unpin_path(cur);
        cur = leaf;
    }

    if (cur->gdn_slot >= 0) {
        if (kv_n_ops > 0) {
            nc_radix_exec_xfer(rc, kv_ops, kv_n_ops, kv_rem, NULL, 0);
        }
        free(kv_ops);
        nc_gdn_slot_t *sl = &rc->gdn_slots[cur->gdn_slot];
        if (prio > sl->prio) sl->prio = prio;
        if (h_final_last && sl->h_final && rc->hw.h_final_bytes > 0) {
            memcpy(sl->h_final, h_final_last, rc->hw.h_final_bytes);
        }
        nc_radix_touch_path(rc, cur);
        sl->stamp = rc->clock;
        rc->live_gdn_node = cur;
        rc->live_gdn_valid = 1;
        return cur;
    }

    nc_radix_pin_path(cur);
    int sid = nc_radix_alloc_gdn_slot(rc, prio);
    nc_radix_unpin_path(cur);
    if (sid >= 0) {
        nc_gdn_slot_t *sl = &rc->gdn_slots[sid];
        nc_radix_exec_xfer(rc, kv_ops, kv_n_ops, kv_rem, sl, 0);
        free(kv_ops);
        if (h_final_last && sl->h_final && rc->hw.h_final_bytes > 0) {
            memcpy(sl->h_final, h_final_last, rc->hw.h_final_bytes);
        }
        sl->owner = cur;
        sl->prio = prio;
        sl->in_use = 1;
        cur->gdn_slot = sid;
        rc->used_gdn_slots++;
        nc_radix_touch_path(rc, cur);
        sl->stamp = rc->clock;
        rc->live_gdn_node = cur;
        rc->live_gdn_valid = 1;
    } else {
        if (kv_n_ops > 0) {
            nc_radix_exec_xfer(rc, kv_ops, kv_n_ops, kv_rem, NULL, 0);
        }
        free(kv_ops);
        nc_radix_touch_path(rc, cur);
    }
    return cur;
}

void nc_radix_get_info(const nc_radix_cache_t *rc, nc_radix_info_t *out_info)
{
    if (!rc || !out_info) return;
    out_info->total_nodes = rc->total_nodes;
    out_info->used_kv_pages = (size_t)rc->used_pages;
    out_info->total_kv_pages = (size_t)rc->max_pages;
    out_info->used_gdn_slots = (size_t)rc->used_gdn_slots;
    out_info->max_gdn_slots = (size_t)rc->max_gdn_slots;
    out_info->cached_unique_tokens = rc->cached_unique_tokens;
    out_info->evict_leaves = rc->evict_leaves;
    out_info->evict_gdn = rc->evict_gdn;
}
